"""Recorded Hayes experiments, with a read-only viewer and real trial playback.

The replay is an audit reader, not an optimizer. It never infers a decision from
costs and never changes a source image, annotation, or G2 configuration.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
import hashlib
import math
from pathlib import Path
import threading
from typing import Callable
import weakref

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

TRACE_SCHEMA = "celluniverse_hayes_demo_v1"
ROLE_COLORS = {"previous": "#42c9ea", "proposed": "#ffaf38", "accepted": "#59dc91"}


@dataclass(frozen=True)
class HayesRunRequest:
    config_path: Path
    input_dir: Path
    start_frame: int
    end_frame: int
    output_dir: Path


@dataclass(frozen=True)
class HayesCommand:
    program: str
    args: list[str]
    cwd: str | None = None
    environment: dict[str, str] | None = None


@dataclass(frozen=True)
class EventOffset:
    offset: int
    seq: int
    frame: int
    cell_ids: frozenset[str]
    cost_after: float | None = None
    residual: float | None = None
    primary_cell_id: str = ""
    exact_full_roi: bool = False


def _finite_number(value, field: str, *, nullable=False):
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return value


def validate_geometry(geometry: dict) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(geometry.get("center_xyz"), dtype=float)
    tensor = np.asarray(geometry.get("shape_matrix"), dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Replay geometry needs a finite center_xyz")
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
        raise ValueError("Replay geometry needs a finite 3 by 3 shape_matrix")
    if not np.allclose(tensor, tensor.T, rtol=1e-6, atol=1e-8):
        raise ValueError("Replay shape_matrix must be symmetric")
    if np.linalg.eigvalsh(tensor).min() <= 0:
        raise ValueError("Replay shape_matrix must be positive definite")
    return center, tensor


def geometry_rings(geometry: dict, samples: int = 48) -> list[np.ndarray]:
    """Use the raw XYZ shape tensor directly, then permute to napari ZYX."""
    center, tensor = validate_geometry(geometry)
    values, axes = np.linalg.eigh(tensor)
    basis = axes @ np.diag(np.sqrt(values))
    angles = np.linspace(0, 2 * np.pi, samples + 1)
    rings = []
    for first, second in ((0, 1), (0, 2), (1, 2)):
        local = np.zeros((len(angles), 3))
        local[:, first], local[:, second] = np.cos(angles), np.sin(angles)
        rings.append((local @ basis.T + center)[:, ::-1].astype(np.float32))
    return rings


class TraceIndex:
    """An offset index keeps long traces out of RAM and preserves real order."""
    def __init__(self, manifest_path: Path, manifest: dict, events: list[EventOffset], hypothesis_rois=None):
        self.path, self.manifest, self.events = manifest_path, manifest, events
        self.events_path = self.resolve(manifest["events_file"])
        self._event_stat = self.events_path.stat()
        self.hypothesis_rois = hypothesis_rois or {}
        self.frames = {int(row["frame"]): row for row in manifest["frames"]}
        self.scale_zyx = tuple(reversed(manifest["coordinate_system"]["spacing_xyz"]))
        self.lineage_frames = {}
        if manifest.get("lineage_file"):
            lineage_path = self.resolve(manifest["lineage_file"])
            if lineage_path.is_file():
                lineage_bytes = lineage_path.read_bytes()
                expected = manifest.get("lineage_sha256")
                if expected and hashlib.sha256(lineage_bytes).hexdigest() != expected:
                    raise ValueError("Lineage file SHA256 does not match the run manifest")
                lineage = json.loads(lineage_bytes)
                for frame in lineage.get("frames", []):
                    cells = frame.get("cells", [])
                    for cell in cells:
                        validate_geometry(cell)
                    self.lineage_frames[int(frame["frame"])] = cells
            elif manifest.get("lineage_sha256"):
                raise ValueError("The manifest's hashed lineage file is missing")

    def resolve(self, reference: str) -> Path:
        path = Path(reference).expanduser()
        return path if path.is_absolute() else self.path.parent / path

    @classmethod
    def load(cls, path: Path, cancelled: threading.Event | None = None):
        path = Path(path).expanduser().resolve()
        if path.is_dir():
            path = path / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("schema") != TRACE_SCHEMA:
            raise ValueError(f"Expected {TRACE_SCHEMA}, received {manifest.get('schema')!r}")
        coordinate = manifest.get("coordinate_system", {})
        if coordinate.get("order") != "xyz" or coordinate.get("units") != "raw_voxel":
            raise ValueError("Replay requires explicit raw_voxel XYZ coordinates")
        scale = np.asarray(coordinate.get("spacing_xyz"), dtype=float)
        if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Replay spacing_xyz must contain three positive values")
        frames = manifest.get("frames", [])
        frame_ids = [int(row["frame"]) for row in frames]
        if not frames or len(frame_ids) != len(set(frame_ids)):
            raise ValueError("Replay must have unique frame records")
        events_path = Path(manifest["events_file"])
        if not events_path.is_absolute():
            events_path = path.parent / events_path
        events = []
        hypothesis_rois = {}
        previous_seq = None
        digest = hashlib.sha256()
        with events_path.open("rb") as handle:
            while True:
                if cancelled is not None and cancelled.is_set():
                    raise InterruptedError("Replay loading cancelled")
                offset, line = handle.tell(), handle.readline()
                if not line:
                    break
                digest.update(line)
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    seq, frame = int(event["seq"]), int(event["frame"])
                    if previous_seq is not None and seq <= previous_seq:
                        raise ValueError("Event seq must strictly increase; playback cannot reorder trials")
                    if frame not in frame_ids:
                        raise ValueError(f"Unknown frame {frame}")
                    _finite_number(event.get("cost_before"), "cost_before", nullable=True)
                    _finite_number(event.get("cost_after"), "cost_after", nullable=True)
                    cell_ids = {str(event["cell_id"])} if event.get("cell_id") else set()
                    for role in ROLE_COLORS:
                        for geometry in event.get(role, []):
                            validate_geometry(geometry)
                            if geometry.get("cell_id"):
                                cell_ids.add(str(geometry["cell_id"]))
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"Invalid replay event at byte {offset}: {error}") from error
                terms = event.get("terms", {})
                residual = terms.get("residual") if isinstance(terms, dict) else None
                if not isinstance(residual, (float, int)) or not math.isfinite(residual):
                    residual = None
                events.append(EventOffset(offset, seq, frame, frozenset(cell_ids), event.get("cost_after"), residual,
                                          str(event.get("cell_id", "")), terms.get("exact_full_roi") is True))
                if isinstance(event.get("roi"), dict):
                    key = (frame, event.get("hypothesis_id"))
                    if key in hypothesis_rois and hypothesis_rois[key] != event["roi"]:
                        raise ValueError("A hypothesis changed its fixed ROI; cannot reconstruct its residual safely")
                    hypothesis_rois[key] = event["roi"]
                previous_seq = seq
        if not events:
            raise ValueError("This replay has no recorded events yet")
        expected = manifest.get("events_sha256")
        if expected and digest.hexdigest() != expected:
            raise ValueError("Event file SHA256 does not match the run manifest")
        return cls(path, manifest, events, hypothesis_rois)

    def event(self, index: int) -> dict:
        stat = self.events_path.stat()
        if (stat.st_size, stat.st_mtime_ns, stat.st_ino) != (self._event_stat.st_size,
                                                          self._event_stat.st_mtime_ns,
                                                          self._event_stat.st_ino):
            raise ValueError("Recorded events changed after opening; reopen the trace before playback")
        with self.events_path.open("rb") as handle:
            handle.seek(self.events[index].offset)
            return json.loads(handle.readline())

    def filter(self, frame: int | None, cell_id: str | None) -> list[int]:
        # A daughter ID does not exist when its parent's alternatives are tested.
        # Include those alternatives at the daughter's birth, not only the final
        # decision that first assigns her ID.
        parents = {(number, str(cell["parent_id"]))
                   for number, cells in self.lineage_frames.items() for cell in cells
                   if cell.get("cell_id") == cell_id and cell.get("parent_id")
                   and cell["parent_id"] != cell_id}
        return [index for index, event in enumerate(self.events)
                if (frame is None or event.frame == frame)
                and (cell_id is None or cell_id in event.cell_ids
                     or (event.frame, event.primary_cell_id) in parents)]


def event_description(event: dict) -> str:
    """Display logged quantities verbatim, including intermediate decisions."""
    lines = [f"Event {event['seq']} | frame {event['frame']} | cell {event.get('cell_id', '(none)')}",
             f"Stage: {event.get('kind', '')}",
             f"Hypothesis: {event.get('hypothesis_id', '(none)')}",
             f"Decision: {event.get('decision', '(not supplied)')}",
             f"Reason: {event.get('reason', '(not supplied)')}", ""]
    if event.get("operation"):
        axis = event.get("axis")
        axis_name = "xyz"[axis] if isinstance(axis, int) and 0 <= axis < 3 else str(axis)
        operation = event["operation"]
        if operation == "axis_scale":
            axis_name = f"principal axis {axis + 1} (shortest first)" if isinstance(axis, int) else str(axis)
            units = "log radius multiplier"
        else:
            units = "radians" if operation == "rotation" else "calibrated coordinate units"
        lines += [f"Perturbation: {operation}, {axis_name}, amount {event.get('amount')} {units}",
                  f"Search round: {event.get('search_round')}; residual evaluated: {event.get('evaluated')}", ""]
    before, after = event.get("cost_before"), event.get("cost_after")
    lines += [f"Cost before: {before if before is not None else 'not defined'}",
              f"Cost after: {after if after is not None else 'not defined'}"]
    if before is not None and after is not None:
        lines.append(f"Change (after minus before): {after - before:.12g}")
    lines += ["", "Exact recorded cost components:", json.dumps(event.get("terms", {}), indent=2,
                                                                                ensure_ascii=False)]
    for key in ("roi", "roi_zyx", "source_candidate_ids", "global_score", "global_assignment",
                "raw_residual_winner", "decision_kind", "hypothesis_type"):
        if key in event:
            lines += ["", f"{key}: {json.dumps(event[key], ensure_ascii=False)}"]
    shown = {"seq", "frame", "cell_id", "kind", "hypothesis_id", "previous", "proposed", "accepted",
             "cost_before", "cost_after", "terms", "decision", "reason", "operation", "axis", "amount",
             "search_round", "evaluated", "roi", "roi_zyx", "source_candidate_ids", "global_score",
             "global_assignment", "raw_residual_winner", "decision_kind", "hypothesis_type"}
    extras = {key: value for key, value in event.items() if key not in shown}
    if extras:
        lines += ["", "Other recorded decision evidence:", json.dumps(extras, indent=2, ensure_ascii=False)]
    lines += ["", "Cyan: previous frame. Orange: evaluated proposal.",
              "Green: locally retained state; a decision event records final assignment.",
              "A local improvement is not a confirmed division."]
    terms = event.get("terms", {})
    if "normalized_residual" in terms:
        lines += ["", "How this objective was calculated:",
                  "1. Raw ROI intensity is centered on its median and divided by its p99.5 minus median (floor 1).",
                  "2. A fitted background level fills outside the trial mask; a fitted foreground level fills its inside.",
                  "3. Residual = mean((normalized intensity - fitted image)^2).",
                  "4. Normalized residual = residual / max(null ROI variance, 1e-12).",
                  "5. Total = normalized residual + complexity + motion + shape.",
                  "The sampling flag and voxel count above distinguish trial sampling from full ROI scoring.",
                  "Costs from different ROIs are not automatically comparable."]
    return "\n".join(lines)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def reconstruct_residual(volume: np.ndarray, event: dict, roi: dict) -> dict:
    """Rebuild the logged image model, without fitting, pulling or optimizing.

    Only full ROI scores are eligible: painting all voxels for a sampled trial
    would misrepresent the evidence that produced its recorded decision.
    """
    terms = event.get("terms", {})
    if terms.get("exact_full_roi") is not True:
        raise ValueError("Choose a full ROI score; sampled search trials are not painted as full voxel evidence")
    lo, hi = np.asarray(roi.get("low_xyz"), dtype=int), np.asarray(roi.get("high_xyz_exclusive"), dtype=int)
    if (lo.shape != (3,) or hi.shape != (3,) or np.any(lo < 0) or np.any(hi <= lo)
            or np.any(hi > np.asarray(volume.shape[::-1]))):
        raise ValueError("Recorded ROI is outside this TIFF")
    amplitude = _finite_number(roi.get("intensity_scale"), "ROI intensity_scale")
    background = _finite_number(roi.get("background"), "ROI background")
    low = _finite_number(terms.get("background_level"), "fitted background_level")
    high = _finite_number(terms.get("foreground_level"), "fitted foreground_level")
    if amplitude <= 0:
        raise ValueError("Recorded intensity scale must be positive")
    observed = (volume[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]].astype(np.float64) - background) / amplitude
    if observed.size != terms.get("evaluated_voxels") or observed.size != roi.get("full_voxels"):
        raise ValueError("Recorded full ROI voxel count does not match its bounds")
    zz, yy, xx = np.ogrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    inside = np.zeros(observed.shape, dtype=bool)
    for geometry in event.get("proposed", []):
        center, tensor = validate_geometry(geometry)
        inverse = np.linalg.inv(tensor)
        dx, dy, dz = xx - center[0], yy - center[1], zz - center[2]
        rho = (inverse[0, 0] * dx * dx + inverse[1, 1] * dy * dy + inverse[2, 2] * dz * dz
               + 2 * inverse[0, 1] * dx * dy + 2 * inverse[0, 2] * dx * dz + 2 * inverse[1, 2] * dy * dz)
        inside |= rho <= 1
    model = np.where(inside, high, low)
    residual = observed - model
    mse = float(np.mean(residual * residual))
    expected = _finite_number(terms.get("residual"), "logged residual")
    if not np.isclose(mse, expected, rtol=1e-7, atol=1e-10):
        raise ValueError(f"Reconstructed residual {mse:.12g} differs from logged {expected:.12g}; "
                         "diagnostic will not be shown as verified")
    return {"observed": observed.astype(np.float32), "modeled": model.astype(np.float32),
            "signed": residual.astype(np.float32), "low_xyz": lo, "mse": mse,
            "recorded_mse": expected, "seq": event["seq"], "voxel_count": observed.size}


class _WorkerSignals(QtCore.QObject):
    ready = QtCore.Signal(str, int, object)
    failed = QtCore.Signal(str, int, str)


class CostHistoryPlot(QtWidgets.QWidget):
    """Two small curves from recorded numbers; no rerun or rescoring."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.records = []
        self._curve_cache = {}
        self.current = 0
        self.setMinimumHeight(175)
        self.setToolTip("Recorded objective and residual at each actual event. Costs from different "
                        "cells or ROIs may not be directly comparable. No value is recomputed here.")

    def set_events(self, records):
        self.records = records
        self._curve_cache.clear()
        self.current = 0
        self.update()

    def set_current(self, index):
        self.current = index
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(), self.palette().base())
        text_color = self.palette().text().color()
        if not self.records:
            painter.setPen(text_color)
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "Recorded costs appear after opening a replay")
            return
        first, last = self.records[0].seq, self.records[-1].seq
        for lane, (field, title, color) in enumerate((("cost_after", "Total objective", "#eaaa49"),
                                                     ("residual", "Residual term", "#53bfdc"))):
            rectangle = QtCore.QRectF(46, 22 + lane * 78, max(10, self.width() - 58), 48)
            painter.setPen(text_color)
            painter.drawText(5, int(rectangle.top() - 5), title)
            cache_key = (field, self.width())
            cached = self._curve_cache.get(cache_key)
            if cached is None:
                values = [getattr(row, field) for row in self.records if getattr(row, field) is not None]
                path, started = QtGui.QPainterPath(), False
                low, high = (min(values), max(values)) if values else (None, None)
                if values:
                    span = high - low or max(abs(low) * 0.05, 1e-8)
                    for index, row in enumerate(self.records):
                        value = getattr(row, field)
                        if value is None:
                            started = False
                            continue
                        point = QtCore.QPointF(
                            rectangle.left() + index / max(len(self.records) - 1, 1) * rectangle.width(),
                            rectangle.bottom() - (value - low) / span * rectangle.height())
                        if started:
                            path.lineTo(point)
                        else:
                            path.moveTo(point)
                        started = True
                cached = (path, low, high)
                # One compiled path per curve and widget width, not per step.
                if len(self._curve_cache) > 6:
                    self._curve_cache.clear()
                self._curve_cache[cache_key] = cached
            path, low, high = cached
            if low is None:
                painter.drawText(rectangle, QtCore.Qt.AlignCenter, "Not recorded for these events")
                continue
            painter.drawText(2, int(rectangle.top() + 10), f"{high:.3g}")
            painter.drawText(2, int(rectangle.bottom()), f"{low:.3g}")
            painter.setPen(QtGui.QPen(QtGui.QColor(color), 1.5))
            painter.drawPath(path)
            x = rectangle.left() + min(self.current, len(self.records) - 1) / max(len(self.records) - 1, 1) * rectangle.width()
            painter.setPen(QtGui.QPen(text_color, 1, QtCore.Qt.DashLine))
            painter.drawLine(QtCore.QPointF(x, rectangle.top()), QtCore.QPointF(x, rectangle.bottom()))
        painter.setPen(text_color)
        painter.drawText(46, 171, f"Recorded order: {len(self.records)} selected events")


class HayesReplayWindow(QtWidgets.QDialog):
    """Independent viewer opened by Cell Initializer; no editor state writes.

    ``context_provider`` returns input_dir, config_path, current_frame and an
    optional output_dir. ``command_builder(request)`` resolves a verified
    runtime and returns HayesCommand. Neither callback is used when opening an
    existing trace. ``viewer_factory`` is injectable for headless UI tests.
    """
    def __init__(self, parent=None, context_provider: Callable[[], dict] | None = None,
                 command_builder: Callable[[HayesRunRequest], HayesCommand] | None = None,
                 viewer_factory=None):
        super().__init__(parent)
        self.setWindowTitle("Perturb & Residual Cost")
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.resize(1370, 850)
        self.context_provider = context_provider or (lambda: {})
        self.command_builder = command_builder
        self.trace: TraceIndex | None = None
        self.filtered: list[int] = []
        self.cursor = 0
        self.layers = {}
        self._center_ids: list[str] = []
        self._tracked_ids: list[str] = []
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="HayesReplay")
        self._signals = _WorkerSignals(self)
        self._signals.ready.connect(self._worker_ready)
        self._signals.failed.connect(self._worker_failed)
        self._generation = {"trace": 0, "image": 0, "residual": 0}
        self._pending_futures = {}
        self._cancelled = threading.Event()
        self._image_cache = OrderedDict()
        self._image_frame = None
        self._requested_image_frame = None
        self._image_root: Path | None = None
        self._image_verified = False
        self._residual_data = None
        self.process: QtCore.QProcess | None = None
        self._run_request = None
        self._progress = None
        self._stdout_buffer = ""
        self._cancel_run = False
        self._closing_after_process = False
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._build_ui(viewer_factory)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)

    def _build_ui(self, viewer_factory):
        layout = QtWidgets.QVBoxLayout(self)
        introduction = QtWidgets.QLabel(
            "Replay the actual evaluated trials in order. Open a saved run to play it again without inference.")
        introduction.setWordWrap(True)
        layout.addWidget(introduction)
        files = QtWidgets.QHBoxLayout()
        self.run_button = QtWidgets.QPushButton("Run sequence...")
        self.run_button.clicked.connect(self.show_run_dialog)
        self.run_button.setEnabled(self.command_builder is not None)
        files.addWidget(self.run_button)
        self.open_button = QtWidgets.QPushButton("Open saved replay...")
        self.open_button.clicked.connect(self.choose_trace)
        files.addWidget(self.open_button)
        relink = QtWidgets.QPushButton("Locate TIFF folder...")
        relink.clicked.connect(self.relink_images)
        files.addWidget(relink)
        self.trace_label = QtWidgets.QLabel("No replay loaded")
        self.trace_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.trace_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        files.addWidget(self.trace_label, 1)
        layout.addLayout(files)
        filters = QtWidgets.QHBoxLayout()
        self.frame_filter, self.cell_filter = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.frame_filter.addItem("All frames", None)
        self.cell_filter.addItem("All cells", None)
        self.frame_filter.currentIndexChanged.connect(self._frame_changed)
        self.cell_filter.currentIndexChanged.connect(self._filter_changed)
        for title, widget in (("Frame", self.frame_filter), ("Cell", self.cell_filter)):
            filters.addWidget(QtWidgets.QLabel(title))
            filters.addWidget(widget, 1)
        self.frame_filter.setToolTip("Use TIFF frame numbers from the recorded run")
        self.cell_filter.setToolTip("Choose a cell, or click a center in the 3D replay")
        self.speed = QtWidgets.QDoubleSpinBox()
        self.speed.setRange(0.25, 30)
        self.speed.setValue(2)
        self.speed.setSuffix(" events/s")
        self.speed.setToolTip("Target playback speed. TIFF loading may pause playback; recorded events are never skipped.")
        self.speed.valueChanged.connect(self._speed_changed)
        filters.addWidget(self.speed)
        layout.addLayout(filters)
        splitter = QtWidgets.QSplitter()
        if viewer_factory is None:
            from .synced_review import _create_viewer
            viewer_factory = _create_viewer
        self.viewer, self.viewer_widget = viewer_factory()
        from .replay_view_sync import ReplayViewSync
        self._view_sync = ReplayViewSync(self.viewer, self.viewer_widget, self)
        self.viewer.mouse_drag_callbacks.append(self._scene_clicked)
        from .replay_display import ReplayDisplay
        self.display = ReplayDisplay(self)
        splitter.addWidget(self.display.host)
        side = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side)
        self.cost_plot = CostHistoryPlot()
        side_layout.addWidget(self.cost_plot)
        self.cost_table = QtWidgets.QTableWidget(0, 2)
        self.cost_table.setHorizontalHeaderLabels(["Recorded term", "Value"])
        self.cost_table.horizontalHeader().setStretchLastSection(True)
        self.cost_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.cost_table.setWordWrap(False)
        self.cost_table.setMaximumHeight(165)
        side_layout.addWidget(self.cost_table)
        residual_controls = QtWidgets.QHBoxLayout()
        self.residual_button = QtWidgets.QPushButton("Inspect pixel residual")
        self.residual_button.setEnabled(False)
        self.residual_button.clicked.connect(self.inspect_residual)
        residual_controls.addWidget(self.residual_button)
        self.next_full_button = QtWidgets.QPushButton("Next full ROI")
        self.next_full_button.clicked.connect(self.next_full_roi)
        residual_controls.addWidget(self.next_full_button)
        side_layout.addLayout(residual_controls)
        diagnostic_controls = QtWidgets.QHBoxLayout()
        self.residual_visible = QtWidgets.QCheckBox("Show pixel diagnostic")
        self.residual_visible.setEnabled(False)
        self.residual_visible.toggled.connect(self._show_residual_layer)
        diagnostic_controls.addWidget(self.residual_visible)
        self.residual_mode = QtWidgets.QComboBox()
        for label, value in (("Absolute residual", "absolute"), ("Signed residual", "signed"),
                             ("Observed ROI", "observed"), ("Fitted image", "modeled")):
            self.residual_mode.addItem(label, value)
        self.residual_mode.currentIndexChanged.connect(self._show_residual_layer)
        diagnostic_controls.addWidget(self.residual_mode)
        side_layout.addLayout(diagnostic_controls)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumWidth(340)
        side_layout.addWidget(self.details, 3)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(1500)
        self.log.setPlaceholderText("Run progress and replay loading messages")
        side_layout.addWidget(self.log, 1)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        timeline = QtWidgets.QHBoxLayout()
        self.back_button = QtWidgets.QPushButton("Back")
        self.back_button.clicked.connect(lambda: self.step(-1))
        timeline.addWidget(self.back_button)
        self.play_button = QtWidgets.QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        timeline.addWidget(self.play_button)
        self.next_button = QtWidgets.QPushButton("Step")
        self.next_button.clicked.connect(lambda: self.step(1))
        timeline.addWidget(self.next_button)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._seek)
        timeline.addWidget(self.slider, 1)
        self.event_label = QtWidgets.QLabel("0 / 0")
        timeline.addWidget(self.event_label)
        layout.addLayout(timeline)
        self.status = QtWidgets.QLabel("The editor's TIFF, manual cells and annotations stay unchanged.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._set_playback_enabled(False)

    def _set_playback_enabled(self, enabled):
        for widget in (self.play_button, self.back_button, self.next_button, self.slider):
            widget.setEnabled(enabled)

    def _submit(self, kind: str, function):
        self._generation[kind] += 1
        generation = self._generation[kind]
        previous = self._pending_futures.get(kind)
        if previous is not None:
            previous.cancel()  # A slider drag must not queue many obsolete TIFF reads.
        signals = weakref.ref(self._signals)
        future = self._executor.submit(function)
        self._pending_futures[kind] = future
        def completed(result):
            emitter = signals()
            if emitter is None:
                return
            try:
                value = result.result()
            except Exception as error:
                try:
                    emitter.failed.emit(kind, generation, str(error))
                except RuntimeError:
                    pass  # The user closed the Qt window while a read completed.
            else:
                try:
                    emitter.ready.emit(kind, generation, value)
                except RuntimeError:
                    pass
        future.add_done_callback(completed)

    def choose_trace(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open recorded Hayes run", "",
                                                       "Replay manifest (manifest.json);;JSON (*.json)")
        if path:
            self.load_trace(Path(path))

    def load_trace(self, path: Path):
        self.pause()
        self._cancelled.set()
        self._cancelled = threading.Event()
        cancelled = self._cancelled
        self.status.setText("Reading the saved event index...")
        self._set_playback_enabled(False)
        self._submit("trace", lambda: TraceIndex.load(path, cancelled))

    def _worker_ready(self, kind, generation, result):
        if self._closed or generation != self._generation[kind]:
            return
        if kind == "trace":
            self._install_trace(result)
        elif kind == "image":
            frame, volume, context, verified = result
            if self.trace is None or frame != self._requested_image_frame:
                return
            self._image_cache[frame] = (volume, context, verified)
            while len(self._image_cache) > 2:
                self._image_cache.popitem(last=False)
            self._apply_image(frame, volume, context, verified)
        else:
            self._residual_data = result
            self.residual_visible.setEnabled(True)
            self.residual_visible.setChecked(True)
            self._show_residual_layer()
            self.status.setText(f"Verified {result['voxel_count']} ROI voxels: reconstructed MSE "
                                f"{result['mse']:.12g}, logged {result['recorded_mse']:.12g}. "
                                "Switch between observed ROI, fitted image and residual.")
            self._sync_residual_button()

    def _worker_failed(self, kind, generation, message):
        if self._closed or generation != self._generation[kind]:
            return
        self.pause()
        self.status.setText(f"Cannot load {kind}: {message}")
        self.log.appendPlainText(self.status.text())
        if kind == "trace":
            self._set_playback_enabled(bool(self.filtered))
        elif kind == "image":
            self._requested_image_frame = None
        else:
            self._sync_residual_button()

    def _install_trace(self, trace):
        self.trace = trace
        self._generation["image"] += 1
        self._image_cache.clear()
        self._image_frame = self._requested_image_frame = None
        self._image_verified = False
        self._image_root = None
        self.trace_label.setText(str(trace.path))
        self.trace_label.setToolTip(str(trace.path))
        self.frame_filter.blockSignals(True)
        self.frame_filter.clear()
        self.frame_filter.addItem("All frames", None)
        for frame in sorted(trace.frames):
            self.frame_filter.addItem(str(frame), frame)
        self.frame_filter.blockSignals(False)
        self._frame_changed()
        self.log.appendPlainText(f"Opened {len(trace.events)} recorded events, status={trace.manifest.get('status')}")
        self.log.appendPlainText("Event SHA256 verified against manifest." if trace.manifest.get("events_sha256") else
                                 "No event hash supplied; this replay has not been integrity verified.")
        self.status.setText("Click a replay center to play that cell. Green local states are confirmed only by decision events.")

    def _frame_changed(self, *_):
        previous = self.cell_filter.currentData()
        frame = self.frame_filter.currentData()
        ids = sorted({cell for event in self.trace.events for cell in event.cell_ids
                      if frame is None or event.frame == frame}) if self.trace else []
        if self.trace:
            ids = sorted(set(ids) | {str(cell["cell_id"]) for number, cells in self.trace.lineage_frames.items()
                                     for cell in cells if frame is None or number == frame})
        self.cell_filter.blockSignals(True)
        self.cell_filter.clear()
        self.cell_filter.addItem("All cells", None)
        for cell in ids:
            self.cell_filter.addItem(cell, cell)
        match = self.cell_filter.findData(previous)
        self.cell_filter.setCurrentIndex(max(0, match))
        self.cell_filter.blockSignals(False)
        self._filter_changed()

    def _filter_changed(self, *_):
        self.pause()
        self.filtered = (self.trace.filter(self.frame_filter.currentData(), self.cell_filter.currentData())
                         if self.trace else [])
        self.cost_plot.set_events([self.trace.events[index] for index in self.filtered] if self.trace else [])
        self.cursor = 0
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, len(self.filtered) - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._set_playback_enabled(bool(self.filtered))
        if self.filtered:
            self.render_event()
        else:
            self.event_label.setText("0 / 0")

    def select_cell(self, cell_id: str):
        index = self.cell_filter.findData(str(cell_id))
        if index >= 0:
            self.cell_filter.setCurrentIndex(index)

    def _center_clicked(self, layer, event):
        value = layer.get_value(event.position, view_direction=event.view_direction,
                                dims_displayed=event.dims_displayed, world=True)
        if value is not None and isinstance(value, (int, np.integer)) and 0 <= value < len(self._center_ids):
            self.select_cell(self._center_ids[value])

    def _tracked_clicked(self, layer, event):
        value = layer.get_value(event.position, view_direction=event.view_direction,
                                dims_displayed=event.dims_displayed, world=True)
        if value is not None and isinstance(value, (int, np.integer)) and 0 <= value < len(self._tracked_ids):
            self.select_cell(self._tracked_ids[value])

    def _scene_clicked(self, viewer, event):
        # Picking belongs to the replay scene, so a tracked center remains
        # selectable even when another napari layer is currently active.
        if getattr(event, "button", 1) != 1:
            return
        for key, ids in (("centers", self._center_ids), ("tracked", self._tracked_ids)):
            layer = self.layers.get(key)
            if layer is None or not layer.visible:
                continue
            value = layer.get_value(event.position, view_direction=event.view_direction,
                                    dims_displayed=event.dims_displayed, world=True)
            if isinstance(value, (int, np.integer)) and 0 <= value < len(ids):
                self.select_cell(ids[value])
                return

    def _seek(self, value):
        self.pause()
        self.cursor = value
        self.render_event()

    def step(self, direction=1):
        self.pause()
        if not self.filtered:
            return
        self.cursor = min(max(0, self.cursor + direction), len(self.filtered) - 1)
        self._sync_slider()
        self.render_event()

    def _sync_slider(self):
        self.slider.blockSignals(True)
        self.slider.setValue(self.cursor)
        self.slider.blockSignals(False)

    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
        elif self.filtered:
            if self.cursor == len(self.filtered) - 1:
                self.cursor = 0
                self._sync_slider()
                self.render_event()
            self.timer.start(round(1000 / self.speed.value()))
            self.play_button.setText("Pause")

    def pause(self):
        self.timer.stop()
        self.play_button.setText("Play")

    def _speed_changed(self, *_):
        if self.timer.isActive():
            self.timer.setInterval(round(1000 / self.speed.value()))

    def _tick(self):
        # Never consume recorded events while the next raw frame is loading.
        if self._requested_image_frame is not None and self._requested_image_frame != self._image_frame:
            return
        if self.cursor + 1 >= len(self.filtered):
            self.pause()
            return
        self.cursor += 1
        self._sync_slider()
        self.render_event()

    def render_event(self):
        if not self.trace or not self.filtered:
            return
        try:
            self._generation["residual"] += 1
            self._residual_data = None
            self.residual_visible.setChecked(False)
            self.residual_visible.setEnabled(False)
            if "residual" in self.layers:
                self.layers["residual"].visible = False
            event = self.trace.event(self.filtered[self.cursor])
            self._draw_event(event)
            self._ensure_image(int(event["frame"]))
            self.details.setPlainText(event_description(event))
            terms = event.get("terms", {})
            values = [(key, value) for key, value in terms.items() if isinstance(value, (int, float, bool, str))]
            self.cost_table.setRowCount(len(values))
            for row, (key, value) in enumerate(values):
                self.cost_table.setItem(row, 0, QtWidgets.QTableWidgetItem(key.replace("_", " ")))
                item = QtWidgets.QTableWidgetItem(f"{value:.10g}" if isinstance(value, float) else str(value))
                item.setToolTip(str(value))  # Full precision also remains in the event detail text.
                self.cost_table.setItem(row, 1, item)
            self.cost_table.resizeColumnToContents(0)
            self.cost_plot.set_current(self.cursor)
            self.event_label.setText(f"{self.cursor + 1} / {len(self.filtered)}")
            self._sync_residual_button()
        except Exception as error:
            self.pause()
            self.status.setText(f"Cannot replay event: {error}")
            self.log.appendPlainText(self.status.text())

    def _draw_event(self, event):
        centers, ids, colors = [], [], []
        for role, color in ROLE_COLORS.items():
            geometries = event.get(role, [])
            rings = [ring for geometry in geometries for ring in geometry_rings(geometry)]
            if role not in self.layers:
                self.layers[role] = self.viewer.add_shapes(
                    rings, ndim=3, shape_type="path", edge_color=color, face_color="transparent",
                    edge_width=1.4, scale=self.trace.scale_zyx,
                    name={"previous": "Previous cell", "proposed": "Evaluated perturbation",
                          "accepted": "Retained local state"}[role])
                self.layers[role].editable = False
            else:
                self.layers[role].data = rings
                self.layers[role].scale = self.trace.scale_zyx
            self.layers[role].visible = bool(rings)
            for geometry in geometries:
                centers.append(geometry["center_xyz"][::-1])
                ids.append(str(geometry.get("cell_id", event.get("cell_id", ""))))
                colors.append(color)
        data = np.asarray(centers, dtype=float).reshape(-1, 3)
        self._center_ids = ids
        if "centers" not in self.layers:
            layer = self.viewer.add_points(data, name="Replay cell centers", ndim=3, size=7,
                                           scale=self.trace.scale_zyx,
                                           face_color=colors or "white")
            layer.editable = False
            self.layers["centers"] = layer
        else:
            layer = self.layers["centers"]
            layer.data = data
            layer.scale = self.trace.scale_zyx
            if colors:
                layer.face_color = colors
        layer.visible = len(data) > 0
        self.display.apply()
        # Napari only dispatches point picking to the active layer.
        if hasattr(self.viewer.layers, "selection"):
            self.viewer.layers.selection.active = layer

    def _ensure_image(self, frame):
        if frame == self._image_frame:
            return
        if frame in self._image_cache:
            self._apply_image(frame, *self._image_cache[frame])
            self._requested_image_frame = frame
            return
        if frame == self._requested_image_frame:
            return
        self._requested_image_frame = frame
        # A new geometry must never be shown over the previous frame's image.
        for name in ("raw", "context", "tracked"):
            if name in self.layers:
                self.layers[name].visible = False
        trace, root = self.trace, self._image_root
        def read():
            import tifffile
            record = trace.frames[frame]
            path = trace.resolve(record["image_path"])
            if root is not None:
                path = root / path.name
            stat = path.stat()
            verified = bool(record.get("image_sha256"))
            if verified and file_sha256(path) != record["image_sha256"]:
                raise ValueError("TIFF SHA256 differs from the recorded input; choose the original TIFF folder")
            volume = tifffile.imread(path)
            after = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("TIFF changed while it was read")
            if volume.ndim != 3:
                raise ValueError(f"Expected one 3D TIFF, received shape {volume.shape}")
            context = []
            if record.get("detections_path"):
                detection_path = trace.resolve(record["detections_path"])
                if record.get("detection_sha256") and file_sha256(detection_path) != record["detection_sha256"]:
                    raise ValueError("Cell Lumen detection hash differs from the recorded run")
                detection = json.loads(detection_path.read_text(encoding="utf-8"))
                context = detection.get("cells", [])
            return frame, volume, context, verified
        self._submit("image", read)

    def _apply_image(self, frame, volume, context, verified=False):
        if "raw" not in self.layers:
            self.layers["raw"] = self.viewer.add_image(volume, name="Recorded TIFF", scale=self.trace.scale_zyx,
                                                        rendering="mip", colormap="viridis")
            # Put the volume behind the persistent trial layers in the layer list.
            self.viewer.layers.move(self.viewer.layers.index(self.layers["raw"]), 0)
        else:
            self.layers["raw"].data = volume
            self.layers["raw"].scale = self.trace.scale_zyx
        self.layers["raw"].visible = True
        rings = [ring for geometry in context for ring in geometry_rings(geometry)]
        if "context" not in self.layers:
            self.layers["context"] = self.viewer.add_shapes(
                rings, ndim=3, shape_type="path", edge_color="#9b9bad", edge_width=0.5,
                face_color="transparent", scale=self.trace.scale_zyx, opacity=0.28,
                name="Cell Lumen detections")
            self.layers["context"].editable = False
        else:
            self.layers["context"].data = rings
            self.layers["context"].scale = self.trace.scale_zyx
        self.layers["context"].visible = bool(rings)
        tracked = self.trace.lineage_frames.get(frame, [])
        points = np.asarray([cell["center_xyz"][::-1] for cell in tracked], dtype=float).reshape(-1, 3)
        self._tracked_ids = [str(cell["cell_id"]) for cell in tracked]
        if "tracked" not in self.layers:
            layer = self.viewer.add_points(points, name="Tracked cell centers", ndim=3, size=6,
                                           face_color="#eeeeee", scale=self.trace.scale_zyx)
            layer.editable = False
            self.layers["tracked"] = layer
        else:
            self.layers["tracked"].data = points
            self.layers["tracked"].scale = self.trace.scale_zyx
        self.layers["tracked"].visible = bool(tracked)
        self.display.load_image(self.trace.frames[frame]["image_path"], volume, self.trace.scale_zyx)
        self._image_frame = frame
        self._image_verified = verified
        self._sync_residual_button()
        if "centers" in self.layers and hasattr(self.viewer.layers, "selection"):
            self.viewer.layers.selection.active = self.layers["centers"]
        if not getattr(self, "_camera_fitted", False):
            self.viewer.reset_view()
            self._camera_fitted = True

    def _sync_residual_button(self):
        available = False
        reason = "Choose a recorded full ROI score to inspect its exact pixel residual"
        if self.trace and self.filtered:
            item = self.trace.events[self.filtered[self.cursor]]
            available = item.exact_full_roi and self._image_frame == item.frame and self._image_verified
            if not self._image_verified:
                reason = "Pixel reconstruction requires the TIFF hash stored by the run"
            elif not item.exact_full_roi:
                reason = "This event used sampled voxels or has no pixel score. Use Next full ROI."
        self.residual_button.setEnabled(available)
        self.display.buttons[2].setEnabled(available)
        self.display.buttons[2].setToolTip(reason)
        self.residual_button.setToolTip(reason)

    def next_full_roi(self):
        if not self.trace:
            return
        for cursor in range(self.cursor + 1, len(self.filtered)):
            if self.trace.events[self.filtered[cursor]].exact_full_roi:
                self.pause()
                self.cursor = cursor
                self._sync_slider()
                self.render_event()
                return
        self.status.setText("No later full ROI score in this frame and cell selection.")

    def inspect_residual(self):
        if not self.trace or not self.filtered:
            return
        self.pause()
        event = self.trace.event(self.filtered[self.cursor])
        if not self._image_verified or self._image_frame != event["frame"]:
            self.status.setText("Load the original TIFF and verify its recorded hash before pixel inspection.")
            return
        roi = event.get("roi") or self.trace.hypothesis_rois.get((event["frame"], event.get("hypothesis_id")))
        if not roi:
            self.status.setText("This event has no recorded ROI; a pixel residual cannot be reconstructed.")
            return
        volume = self.layers["raw"].data
        self.residual_button.setEnabled(False)
        self.status.setText("Reconstructing recorded image model and checking its MSE...")
        self._submit("residual", lambda: reconstruct_residual(volume, event, roi))

    def _show_residual_layer(self, *_):
        visible = self.residual_visible.isChecked() and self._residual_data is not None
        if "raw" in self.layers:
            self.layers["raw"].visible = not visible and self._image_frame == self._requested_image_frame
        if not visible:
            if "residual" in self.layers:
                self.layers["residual"].visible = False
            return
        result, mode = self._residual_data, self.residual_mode.currentData()
        data = np.abs(result["signed"]) if mode == "absolute" else result[mode]
        scale = np.asarray(self.trace.scale_zyx)
        translate = np.asarray(result["low_xyz"])[::-1] * scale
        if mode == "signed":
            bound = max(float(np.max(np.abs(data))), 1e-8)
            limits, colormap = (-bound, bound), "bwr"
        else:
            low, high = float(np.min(data)), float(np.max(data))
            limits = (low, high if high > low else low + 1e-8)
            colormap = "magma" if mode == "absolute" else "gray"
        if "residual" not in self.layers:
            self.layers["residual"] = self.viewer.add_image(
                data, name="Recorded pixel diagnostic", scale=scale, translate=translate,
                rendering="mip", colormap=colormap, contrast_limits=limits)
        else:
            layer = self.layers["residual"]
            layer.data = data
            layer.scale, layer.translate = scale, translate
            layer.colormap, layer.contrast_limits = colormap, limits
        self.layers["residual"].visible = True
        if "centers" in self.layers and hasattr(self.viewer.layers, "selection"):
            self.viewer.layers.selection.active = self.layers["centers"]

    def relink_images(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Locate the recorded TIFF sequence")
        if folder:
            self._image_root = Path(folder)
            self._generation["image"] += 1
            self._image_cache.clear()
            self._image_frame = self._requested_image_frame = None
            self.render_event()

    def show_run_dialog(self):
        if self.process is not None:
            if self._progress:
                self._progress.show()
            return
        context = self.context_provider()
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Run Perturb & Residual Cost")
        form = QtWidgets.QFormLayout(dialog)
        config = QtWidgets.QLineEdit(str(context.get("config_path", "")))
        folder = QtWidgets.QLineEdit(str(context.get("input_dir", "")))
        default_output = context.get("output_dir") or Path.home() / "Documents" / "Cell Genesis Studio" / "Hayes runs"
        output = QtWidgets.QLineEdit(str(Path(default_output) / datetime.now().strftime("run_%Y%m%d_%H%M%S")))
        for label, field, is_file in (("Hayes YAML", config, True), ("TIFF folder", folder, False),
                                       ("Save replay in", output, False)):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(field, 1)
            button = QtWidgets.QPushButton("Choose...")
            def choose(checked=False, field=field, is_file=is_file):
                value = (QtWidgets.QFileDialog.getOpenFileName(dialog, "Choose Hayes YAML", field.text(),
                                                               "YAML (*.yaml *.yml)")[0] if is_file else
                         QtWidgets.QFileDialog.getExistingDirectory(dialog, "Choose folder", field.text()))
                if value:
                    field.setText(value)
            button.clicked.connect(choose)
            row.addWidget(button)
            form.addRow(label, row)
        start, end = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for spin in (start, end):
            spin.setRange(0, 1000000)
        first = int(context.get("current_frame", 1))
        start.setValue(first)
        end.setValue(first + 9)
        form.addRow("First TIFF frame", start)
        form.addRow("Last TIFF frame", end)
        note = QtWidgets.QLabel("This sequence run records every evaluated perturbation and cost. "
                                "Saved replay can be opened later without running the algorithm again.")
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Run and record")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            request = HayesRunRequest(Path(config.text()).expanduser(), Path(folder.text()).expanduser(),
                                      start.value(), end.value(), Path(output.text()).expanduser())
            try:
                self.start_run(request)
            except Exception as error:
                QtWidgets.QMessageBox.warning(self, "Cannot start Hayes run", str(error))

    def start_run(self, request: HayesRunRequest):
        if self.process is not None:
            raise ValueError("A recorded run is already active")
        if self.command_builder is None:
            raise ValueError("No Hayes runtime resolver was provided")
        if request.end_frame <= request.start_frame:
            raise ValueError("Choose at least two consecutive frames")
        if not request.config_path.is_file() or not request.input_dir.is_dir():
            raise ValueError("Choose a readable Hayes YAML and TIFF folder")
        if request.output_dir.exists() and any(request.output_dir.iterdir()):
            raise ValueError("Choose a new empty output folder so a previous run cannot be overwritten")
        command = self.command_builder(request)
        self.pause()
        self._run_request, self._cancel_run = request, False
        self._stdout_buffer = ""
        process = QtCore.QProcess(self)
        self.process = process
        if command.cwd:
            process.setWorkingDirectory(command.cwd)
        if command.environment:
            environment = QtCore.QProcessEnvironment.systemEnvironment()
            for key, value in command.environment.items():
                environment.insert(key, value)
            process.setProcessEnvironment(environment)
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self._read_stdout)
        process.finished.connect(self._run_finished)
        process.errorOccurred.connect(self._run_error)
        self._progress = QtWidgets.QProgressDialog("Starting sequence run...", "Cancel run", 0, 0, self)
        self._progress.setWindowTitle("Recording perturbations")
        self._progress.setAutoClose(False)
        self._progress.setAutoReset(False)
        self._progress.setMinimumDuration(0)
        self._progress.canceled.connect(self.cancel_run)
        self._progress.show()
        self.run_button.setEnabled(False)
        self.status.setText(f"Recording frames {request.start_frame} to {request.end_frame}")
        self.log.appendPlainText(f"Replay folder: {request.output_dir}")
        process.start(command.program, command.args)

    def _read_stdout(self):
        if self.process is None:
            return
        self._stdout_buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        while "\n" in self._stdout_buffer:
            line, self._stdout_buffer = self._stdout_buffer.split("\n", 1)
            self._record_output_line(line)

    def _record_output_line(self, line):
        self.log.appendPlainText(line)
        if self._run_request and self._run_request.output_dir.is_dir():
            try:
                with (self._run_request.output_dir / "studio_stdout.log").open("a", encoding="utf-8") as log:
                    log.write(line + "\n")
            except OSError:
                pass  # Runner evidence is authoritative even if the UI log cannot be copied.
        try:
            record = json.loads(line)
        except (ValueError, TypeError):
            return
        if not isinstance(record, dict) or not self._progress:
            return
        message = record.get("message") or record.get("stage") or record.get("status")
        if message:
            self._progress.setLabelText(str(message))
        done, total = record.get("completed", record.get("current")), record.get("total")
        if isinstance(done, (int, float)) and isinstance(total, (int, float)) and total > 0:
            self._progress.setRange(0, int(total))
            self._progress.setValue(int(done))
        elif isinstance(record.get("frame"), int):
            request = self._run_request
            self._progress.setRange(request.start_frame - 1, request.end_frame)
            self._progress.setValue(record["frame"])

    def cancel_run(self):
        process = self.process
        if process is None or process.state() == QtCore.QProcess.NotRunning:
            return
        self._cancel_run = True
        self.status.setText("Stopping the sequence run; keeping its recorded evidence...")
        process.terminate()
        # Give the runner time to stop its native child and flush its manifest.
        reference = weakref.ref(process)
        def force_stop():
            target = reference()
            try:
                if target is not None and target.state() != QtCore.QProcess.NotRunning:
                    target.kill()
            except RuntimeError:
                pass
        QtCore.QTimer.singleShot(5000, force_stop)

    def _run_error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            message = self.process.errorString() if self.process else "Process failed to start"
            self.log.appendPlainText(message)
            self._finish_process_ui(f"Could not start run: {message}")

    def _run_finished(self, exit_code, exit_status):
        self._read_stdout()
        if self._stdout_buffer:
            self._record_output_line(self._stdout_buffer)
            self._stdout_buffer = ""
        request = self._run_request
        cancelled = self._cancel_run
        success = exit_code == 0 and exit_status == QtCore.QProcess.NormalExit and not cancelled
        self._finish_process_ui("Run complete; opening saved replay..." if success else
                                ("Run cancelled. Saved evidence is retained." if cancelled else
                                 f"Run failed (exit {exit_code}). See the run log above."))
        if success and not self._closing_after_process:
            manifest = request.output_dir / "manifest.json"
            if manifest.is_file():
                self.load_trace(manifest)
            else:
                self.status.setText("Run exited successfully but did not write manifest.json")

    def _finish_process_ui(self, message):
        if self._progress:
            self._progress.close()
            self._progress.deleteLater()
            self._progress = None
        if self.process:
            self.process.deleteLater()
            self.process = None
        self.run_button.setEnabled(self.command_builder is not None)
        self.status.setText(message)
        if self._closing_after_process:
            QtCore.QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        if self.process is not None and self.process.state() != QtCore.QProcess.NotRunning:
            self._closing_after_process = True
            self.cancel_run()
            event.ignore()
            return
        self.pause()
        self._closed = True
        self._view_sync.close()
        self._cancelled.set()
        self._generation = {key: value + 1 for key, value in self._generation.items()}
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._scene_clicked in self.viewer.mouse_drag_callbacks:
            self.viewer.mouse_drag_callbacks.remove(self._scene_clicked)
        if hasattr(self.viewer_widget, "close"):
            self.viewer_widget.close()
        event.accept()

    def reject(self):
        # Escape must follow the same cancellation path as the close button.
        self.close()

    def shutdown(self):
        """Parent/application shutdown hook: reap the runner before Qt teardown."""
        self._view_sync.close()
        self.pause()
        self._cancelled.set()
        if self.process is not None and self.process.state() != QtCore.QProcess.NotRunning:
            self._cancel_run = True
            process = self.process
            process.terminate()
            if not process.waitForFinished(5000):
                process.kill()
                process.waitForFinished(1000)
        self._executor.shutdown(wait=False, cancel_futures=True)
