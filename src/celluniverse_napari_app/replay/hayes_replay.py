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
from .replay_explain import term_info, summary
from .replay_review import GTReview, COLORS
from .replay_display import set_if_changed
from ..ui.loading_indicators import LoadingIndicator, OrbProgressDialog
from ..ui.native_glass import prepare_canvas_overlay
from ..ui.sequence_controls import SequenceTimelineSlider

TRACE_SCHEMA = "celluniverse_hayes_demo_v1"
ROLE_COLORS = {"previous": "#94a3b8", "proposed": "#42c9ea", "accepted": "#54d7c2"}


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
    hypothesis_id: str = ""
    kind: str = ""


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
        self.aliases = {}
        alias_targets = {}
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
                    for cell in cells:
                        for candidate in cell.get("source_candidate_ids", []):
                            alias_targets.setdefault((int(frame["frame"]), str(candidate)), set()).add(str(cell["cell_id"]))
            elif manifest.get("lineage_sha256"):
                raise ValueError("The manifest's hashed lineage file is missing")

        self.aliases = {key: next(iter(values)) for key, values in alias_targets.items() if len(values) == 1}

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
                                          str(event.get("cell_id", "")), terms.get("exact_full_roi") is True,
                                          str(event.get("hypothesis_id", "")), str(event.get("kind", ""))))
                if isinstance(event.get("roi"), dict):
                    key = (frame, event.get("cell_id"), event.get("hypothesis_id"))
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

    def canonical_cell(self, cell_id, frame=None):
        if frame is not None and (frame, cell_id) in self.aliases:
            return self.aliases[(frame, cell_id)]
        candidates = {v for (f, k), v in self.aliases.items() if k == cell_id}
        return next(iter(candidates)) if len(candidates) == 1 else cell_id

    def filter(self, frame: int | None, cell_id: str | None) -> list[int]:
        cell_id = self.canonical_cell(cell_id, frame)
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
    lines += ["", "Gray: previous frame. Cyan: trial. Yellow: two-body trial.",
              "Purple: retained but unverified. GT review adds red mismatches, green matches, orange related trials.",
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
    seekRequested = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_color = COLORS["unverified"]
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

    def set_current(self, index, color=None):
        self.current_color = color or COLORS["unverified"]
        self.current = index
        self.update()

    def mousePressEvent(self, event):
        if self.records and event.button() == QtCore.Qt.LeftButton:
            fraction = min(1., max(0., (event.pos().x() - 46) / max(10, self.width() - 58)))
            self.seekRequested.emit(round(fraction * (len(self.records) - 1)))

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        text_color = self.palette().text().color()
        if not self.records:
            painter.setPen(text_color)
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "Recorded costs appear after opening a replay")
            return
        painter.fillRect(self.rect(), self.palette().base())
        first, last = self.records[0].seq, self.records[-1].seq
        for lane, (field, title, color) in enumerate((("cost_after", "Decision score (lower preferred)", "#9ca3af"),
                                                     ("residual", "Pixel mismatch (MSE)", "#9ca3af"))):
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
                        if index and (row.frame, row.primary_cell_id, row.hypothesis_id) != (self.records[index-1].frame, self.records[index-1].primary_cell_id, self.records[index-1].hypothesis_id):
                            started = False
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
            value = getattr(self.records[min(self.current, len(self.records)-1)], field)
            if value is not None:
                span = high - low or max(abs(low) * .05, 1e-8)
                point = QtCore.QPointF(x, rectangle.bottom() - (value-low)/span * rectangle.height())
                painter.setBrush(QtGui.QColor(self.current_color))
                painter.setPen(QtCore.Qt.NoPen)
                painter.drawEllipse(point, 4, 4)
        painter.setPen(text_color)
        painter.drawText(46, 171, f"Trial order: {self.current+1} of {len(self.records)} records")


class HayesReplayWindow(QtWidgets.QDialog):
    """Independent viewer opened by Cell Initializer; no editor state writes.

    ``context_provider`` returns input_dir, config_path, current_frame and an
    optional output_dir. ``command_builder(request)`` resolves a verified
    runtime and returns HayesCommand. Neither callback is used when opening an
    existing trace. ``viewer_factory`` is injectable for headless UI tests.
    """
    def __init__(self, parent=None, context_provider: Callable[[], dict] | None = None,
                 command_builder: Callable[[HayesRunRequest], HayesCommand] | None = None,
                 viewer_factory=None, embedded=False):
        super().__init__(parent)
        self._embedded = bool(embedded)
        if embedded:
            self.setObjectName("EmbeddedReplayPage")
            self.setWindowFlags(QtCore.Qt.Widget)
        self.setWindowTitle("Perturb & Residual Cost")
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, not embedded)
        self.resize(1500, 950)
        self.context_provider = context_provider or (lambda: {})
        self.command_builder = command_builder
        self.trace: TraceIndex | None = None
        self.filtered: list[int] = []
        self.cursor = 0
        self.review = None
        self.layers = {}
        self._geometry_keys = {}
        self._gt_geometry_key = None
        self._navigating = False
        self._playing = False
        self._center_ids: list[str] = []
        self._tracked_ids: list[str] = []
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="HayesReplay")
        self._signals = _WorkerSignals(self)
        self._signals.ready.connect(self._worker_ready)
        self._signals.failed.connect(self._worker_failed)
        self._generation = {"trace": 0, "image": 0, "residual": 0, "review": 0, "reference": 0, "catalog": 0}
        self._pending_futures = {}
        self._loading_jobs = {}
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
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._tick)
        self._render_timer = QtCore.QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self.render_event)
        self._reference_note = ""
        self._build_ui(viewer_factory)
        self.refresh_catalog()
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)

    def _build_ui(self, viewer_factory):
        layout = QtWidgets.QVBoxLayout(self)
        introduction = QtWidgets.QLabel(
            "Replay the actual evaluated trials in order. Open a saved run to play it again without inference.")
        introduction.setWordWrap(True)
        layout.addWidget(introduction)
        self.scope_notice = QtWidgets.QLabel()
        self.scope_notice.setWordWrap(True)
        self.scope_notice.setStyleSheet("color: #ffbf69; padding: 4px;")
        self.scope_notice.hide()
        layout.addWidget(self.scope_notice)
        files = QtWidgets.QHBoxLayout()
        self.run_button = QtWidgets.QPushButton("Run sequence...")
        self.run_button.clicked.connect(self.show_run_dialog)
        self.run_button.setEnabled(self.command_builder is not None)
        files.addWidget(self.run_button)
        from ..ui.auto_detect_controls import make_open_algorithm_demo_button
        self.open_button = make_open_algorithm_demo_button(self.choose_trace)
        files.addWidget(self.open_button)
        relink = QtWidgets.QPushButton("Locate TIFF folder...")
        relink.clicked.connect(self.relink_images)
        files.addWidget(relink)
        self.trace_label = QtWidgets.QLabel("No replay loaded")
        self.trace_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.trace_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        files.addWidget(self.trace_label, 1)
        layout.addLayout(files)
        library = QtWidgets.QHBoxLayout()
        library.addWidget(QtWidgets.QLabel("Saved replays"))
        self.replay_picker = QtWidgets.QComboBox()
        self.replay_picker.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.replay_picker.addItem("Choose dataset, frames and recording type…", None)
        self.replay_picker.activated.connect(self._catalog_selected)
        library.addWidget(self.replay_picker, 1)
        self.catalog_refresh = QtWidgets.QPushButton("Refresh list")
        self.catalog_refresh.clicked.connect(self.refresh_catalog)
        library.addWidget(self.catalog_refresh)
        layout.addLayout(library)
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
        layers_row = QtWidgets.QHBoxLayout()
        self.show_input = QtWidgets.QCheckBox("Blue: Cell Lumen input")
        self.show_input.setChecked(True)
        self.show_output = QtWidgets.QCheckBox("Purple: final output")
        self.show_output.setChecked(True)
        self.show_previous = QtWidgets.QCheckBox("Gray: previous frame")
        self.show_previous.setChecked(False)
        for control in (self.show_input, self.show_output, self.show_previous):
            control.toggled.connect(lambda: self.render_event())
            layers_row.addWidget(control)
        layers_row.addStretch()
        layout.addLayout(layers_row)
        splitter = QtWidgets.QSplitter()
        if viewer_factory is None:
            from ..editor.synced_review import _create_viewer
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
        self.event_summary = QtWidgets.QLabel("Open a replay, then choose a cell or the first GT error.")
        self.event_summary.setWordWrap(True)
        self.event_summary.setTextFormat(QtCore.Qt.PlainText)
        side_layout.addWidget(self.event_summary)
        self.legend = QtWidgets.QLabel('<span style="color:#ff5263">Red: center unmatched</span> | <span style="color:#f472d0">Pink: center matched, lineage wrong</span><br><span style="color:#59dc91">Green: matched, no scored link error</span><br><span style="color:#5b9dff">Blue: Cell Lumen input</span> | <span style="color:#b79bff">Purple: final output (unverified)</span><br><span style="color:#94a3b8">Gray: previous frame, NOT GT</span><br><span style="color:#ffee45">Yellow: two-body trial</span> | <span style="color:#42c9ea">Cyan: trial</span><br><span style="color:#54d7c2">Teal: retained local trial, not final</span> | <span style="color:#ffaf38">Orange: related trial or missing GT</span>')
        self.legend.setWordWrap(True)
        side_layout.addWidget(self.legend)
        tabs = QtWidgets.QTabWidget()
        tabs.setObjectName("ReplayInspectorPanel")
        self.review_tab = QtWidgets.QWidget()
        review_layout = QtWidgets.QVBoxLayout(self.review_tab)
        compare = QtWidgets.QPushButton("Compare lineage GT CSV...")
        compare.clicked.connect(self.choose_gt)
        review_layout.addWidget(compare)
        self.review_mode = QtWidgets.QComboBox()
        for label, mode in (("Center inside GT ellipsoid", "gt_ellipsoid"), ("Center distance <= 18", "fixed18"), ("Neighbor distance criterion", "neighbor")):
            self.review_mode.addItem(label, mode)
        self.review_mode.currentIndexChanged.connect(self.review_mode_changed)
        self.review_mode.setToolTip("One-to-one center matching. Distances use x,y,4z, in XY pixels. Does not measure shape overlap.")
        review_layout.addWidget(self.review_mode)
        self.review_status = QtWidgets.QLabel("No GT loaded. No cell is marked correct or wrong.")
        self.review_status.setWordWrap(True)
        review_layout.addWidget(self.review_status)
        self.show_final_review = QtWidgets.QCheckBox("Show final algorithm output (GT assessed)")
        self.show_final_review.setToolTip("Color saved final output by reference comparison. Blue Cell Lumen input remains independently selectable.")
        self.show_final_review.toggled.connect(lambda: self.render_event())
        review_layout.addWidget(self.show_final_review)
        self.show_trial_overlay = QtWidgets.QCheckBox("Overlay previous frame and current trial")
        self.show_trial_overlay.setToolTip("Off: hide intermediate trials during reference review. Previous-frame outlines have their own toggle; gray is never manual GT.")
        self.show_trial_overlay.toggled.connect(lambda: self.render_event())
        review_layout.addWidget(self.show_trial_overlay)
        self.error_list = QtWidgets.QListWidget()
        self.error_list.currentRowChanged.connect(self.select_finding)
        self.findings_stack = QtWidgets.QStackedWidget()
        self.findings_stack.addWidget(QtWidgets.QWidget())
        self.findings_stack.addWidget(self.error_list)
        review_layout.addWidget(self.findings_stack, 1)
        jumps = QtWidgets.QHBoxLayout()
        for label, callback in (("First mismatch", self.first_error), ("Related trials", self.jump_trial), ("Final decision", self.jump_decision)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(callback)
            jumps.addWidget(button)
        review_layout.addLayout(jumps)
        self.finding_text = QtWidgets.QLabel("GT is used only after inference. Orange marks a related hypothesis, not a proven causal perturbation.")
        self.finding_text.setWordWrap(True)
        review_layout.addWidget(self.finding_text)
        tabs.addTab(self.review_tab, "Reference checks")
        cost_tab = QtWidgets.QWidget()
        cost_layout = QtWidgets.QVBoxLayout(cost_tab)
        self.cost_plot = CostHistoryPlot()
        self.cost_plot.seekRequested.connect(self._seek)
        cost_layout.addWidget(self.cost_plot)
        plot_help = QtWidgets.QLabel("X: actual trial order. Y: recorded score. Gaps separate hypotheses. Lower cost is not proof of a correct cell. Click a curve to inspect that event.")
        plot_help.setWordWrap(True)
        cost_layout.addWidget(plot_help)
        self.cost_table = QtWidgets.QTableWidget(0, 3)
        self.cost_table.setHorizontalHeaderLabels(["Meaning", "Value", "Explanation"])
        self.cost_table.horizontalHeader().setStretchLastSection(True)
        self.cost_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.cost_table.setWordWrap(False)
        self.cost_table.setMaximumHeight(165)
        self.cost_table.hide()
        cost_layout.addWidget(self.cost_table)
        residual_controls = QtWidgets.QHBoxLayout()
        self.residual_button = QtWidgets.QPushButton("Inspect pixel residual")
        self.residual_button.setEnabled(False)
        self.residual_button.clicked.connect(self.inspect_residual)
        residual_controls.addWidget(self.residual_button)
        self.next_full_button = QtWidgets.QPushButton("Next complete pixel score")
        self.next_full_button.clicked.connect(self.next_full_roi)
        residual_controls.addWidget(self.next_full_button)
        cost_layout.addLayout(residual_controls)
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
        cost_layout.addLayout(diagnostic_controls)
        region_help = QtWidgets.QLabel("ROI means region of interest: the fixed 3D box used to score this hypothesis. Complete pixel scores evaluate every voxel in that box; perturbation search can use sampled voxels.")
        region_help.setWordWrap(True)
        cost_layout.addWidget(region_help)
        cost_layout.addStretch(1)
        tabs.addTab(cost_tab, "Costs")
        technical = QtWidgets.QWidget()
        technical_layout = QtWidgets.QVBoxLayout(technical)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumWidth(340)
        technical_layout.addWidget(self.details, 3)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(1500)
        self.log.setPlaceholderText("Run progress and replay loading messages")
        technical_layout.addWidget(self.log, 1)
        tabs.addTab(technical, "Record")
        side_layout.addWidget(tabs, 1)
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
        history_button = QtWidgets.QPushButton("Play cell history")
        history_button.setToolTip("Keep this cell selected and include all recorded frames")
        history_button.clicked.connect(self.play_cell_history)
        timeline.addWidget(history_button)
        self.next_button = QtWidgets.QPushButton("Step")
        self.next_button.clicked.connect(lambda: self.step(1))
        timeline.addWidget(self.next_button)
        self.slider = SequenceTimelineSlider(playback_shortcuts=False)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._seek)
        timeline.addWidget(self.slider, 1)
        self.event_label = QtWidgets.QLabel("0 / 0")
        timeline.addWidget(self.event_label)
        layout.addLayout(timeline)
        self.status = QtWidgets.QLabel("The editor's TIFF, manual cells and annotations stay unchanged.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        # Overlay the scene instead of growing/shrinking its layout on every
        # asynchronous TIFF read during playback.
        self.loading_indicator = LoadingIndicator(self.display.host, compact=True)
        prepare_canvas_overlay(self.loading_indicator)
        self.loading_indicator.setFixedSize(240, 154)
        self.display.host.resized.connect(self._position_loading)
        self._set_playback_enabled(False)

    def _set_playback_enabled(self, enabled):
        for widget in (self.play_button, self.back_button, self.next_button, self.slider):
            widget.setEnabled(enabled)

    def _sync_loading_jobs(self):
        labels = {"trace": "Reading saved replay", "image": "Loading TIFF", "review": "Comparing GT",
                  "residual": "Reconstructing pixel residual", "reference": "Finding dataset reference", "catalog": "Reading replay list"}
        self.loading_indicator.setRange(0, 0)
        self.loading_indicator.setLabelText(" · ".join(labels[kind] for kind in self._loading_jobs))
        self._position_loading()
        self.loading_indicator.setBusy(bool(self._loading_jobs) and not self._closed)

    def _position_loading(self):
        self.loading_indicator.move(
            max(0, (self.display.host.width() - self.loading_indicator.width()) // 2),
            max(0, (self.display.host.height() - self.loading_indicator.height()) // 2),
        )
        self.loading_indicator.raise_()

    def _finish_loading_job(self, kind, generation=None):
        if kind not in self._loading_jobs:
            return
        if generation is None or self._loading_jobs.get(kind) == generation:
            self._loading_jobs.pop(kind, None)
            self._sync_loading_jobs()

    def _submit(self, kind: str, function):
        self._generation[kind] += 1
        generation = self._generation[kind]
        previous = self._pending_futures.get(kind)
        if previous is not None:
            previous.cancel()  # A slider drag must not queue many obsolete TIFF reads.
        signals = weakref.ref(self._signals)
        self._loading_jobs[kind] = generation
        self._sync_loading_jobs()
        try:
            future = self._executor.submit(function)
        except Exception:
            self._finish_loading_job(kind, generation)
            raise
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

    def refresh_catalog(self):
        from .replay_catalog import catalog_location, read_catalog, RECENT_KEY
        settings = QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        try:
            recents = json.loads(str(settings.value(RECENT_KEY, "[]")))
            if not isinstance(recents, list):
                recents = []
        except (ValueError, TypeError):
            recents = []
        path, missing_ok = catalog_location(settings)
        self.replay_picker.setToolTip(str(path))
        self._submit("catalog", lambda: read_catalog(path, recents, missing_ok=missing_ok))

    def _catalog_selected(self, index):
        path = self.replay_picker.itemData(index)
        if path:
            self.pause()
            self.load_trace(Path(path))

    def _install_catalog(self, result):
        from .replay_catalog import entry_label
        rows, note = result
        selected = str(self.trace.path) if self.trace else None
        self.replay_picker.blockSignals(True)
        self.replay_picker.clear()
        prompt = "Choose dataset, frames and recording type…" if rows else (
            "Replay catalog unavailable" if note else "No saved replays yet")
        self.replay_picker.addItem(prompt, None)
        for row in rows:
            self.replay_picker.addItem(entry_label(row), row['manifest_path'])
            self.replay_picker.setItemData(self.replay_picker.count() - 1, row['manifest_path'], QtCore.Qt.ToolTipRole)
        if selected:
            self.replay_picker.setCurrentIndex(max(0, self.replay_picker.findData(selected)))
        self.replay_picker.blockSignals(False)
        if note:
            self.replay_picker.setToolTip(note)

    def _remember_replay(self, trace):
        from .replay_catalog import RECENT_KEY, trace_entry
        settings = QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        try:
            rows = json.loads(str(settings.value(RECENT_KEY, "[]")))
            if not isinstance(rows, list):
                rows = []
        except (ValueError, TypeError):
            rows = []
        entry = trace_entry(trace)
        rows = [entry] + [row for row in rows if isinstance(row, dict) and row.get('manifest_path') != entry['manifest_path']]
        settings.setValue(RECENT_KEY, json.dumps(rows[:20]))
        self.refresh_catalog()

    def choose_trace(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open recorded Hayes run", "",
                                                       "Replay manifest (manifest.json);;JSON (*.json)")
        if path:
            self.load_trace(Path(path))

    def load_trace(self, path: Path):
        self.pause()
        self._cancelled.set()
        for kind in ("reference", "review"):
            self._generation[kind] += 1
            self._finish_loading_job(kind)
        self._cancelled = threading.Event()
        cancelled = self._cancelled
        self.status.setText("Reading the saved event index...")
        self._set_playback_enabled(False)
        self._submit("trace", lambda: TraceIndex.load(path, cancelled))

    def _worker_ready(self, kind, generation, result):
        if self._closed or generation != self._generation[kind]:
            return
        self._finish_loading_job(kind, generation)
        if kind == "catalog":
            self._install_catalog(result)
        elif kind == "reference":
            if result is not None:
                path, note = result
                self._reference_note = note
                self.log.appendPlainText(f"Automatic reference: {path}\n{note}")
                self.load_gt(path)
            else:
                self.review_status.setText("No matching lineage reference found. Choose a GT CSV to compare.")
        elif kind == "review":
            self.review = result
            self.review_mode_changed()
        elif kind == "trace":
            self._install_trace(result)
        elif kind == "image":
            frame, volume, context, verified = result
            if self.trace is None or frame != self._requested_image_frame:
                return
            self._image_cache[frame] = (volume, context, verified)
            while len(self._image_cache) > 2:
                self._image_cache.popitem(last=False)
            self._apply_image(frame, volume, context, verified)
            self._schedule_tick()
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
        self._finish_loading_job(kind, generation)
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
        self.display.scene_stack.setCurrentWidget(self.viewer_widget)
        self._remember_replay(trace)
        limitation = trace.manifest.get("limitation", "")
        if trace.manifest.get("replay_scope") == "recorded_final_decisions_only":
            limitation = limitation or "Final decisions only. Original perturbation history was not recorded."
        self.scope_notice.setText(str(limitation))
        self.scope_notice.setVisible(bool(limitation))
        self._geometry_keys.clear()
        self._gt_geometry_key = None
        self.review = None
        self._generation["review"] += 1
        self._generation["reference"] += 1
        self._reference_note = ""
        self._finish_loading_job("review")
        self.error_list.clear()
        self.findings_stack.setCurrentIndex(0)
        self.review_status.setText("No GT loaded. No cell is marked correct or wrong.")
        self._generation["image"] += 1
        self._finish_loading_job("image")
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
        self.status.setText("Click a center to select its tracked cell. Purple is saved final output; teal is local retained state. Neither means GT verified.")
        loaded_reference = False
        review_path = trace.path.parent / "evaluation" / "evaluation.json"
        if review_path.is_file():
            try:
                saved = json.loads(review_path.read_text())
                gt = Path(saved["gt_path"])
                if saved.get("prediction_sha256") == trace.manifest.get("lineage_sha256") and gt.is_file() and file_sha256(gt) == saved.get("gt_sha256"):
                    self.load_gt(gt)
                    loaded_reference = True
            except (ValueError, KeyError, OSError):
                self.review_status.setText("Saved GT reference unavailable. Choose a GT CSV to compare.")

        if not loaded_reference:
            from .replay_reference import discover_reference
            self._submit("reference", lambda: discover_reference(trace))

    def choose_gt(self):
        if not self.trace:
            self.status.setText("Open a recorded replay first.")
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Compare recorded output with lineage GT", "", "Studio lineage CSV (*.csv)")
        if path:
            self._reference_note = ""
            self.load_gt(Path(path))

    def load_gt(self, path):
        # Explicit selection wins over discovery already running in a worker.
        self._generation["reference"] += 1
        self._finish_loading_job("reference")
        trace = self.trace
        if "needsreview" in Path(path).name.lower():
            self._reference_note = "Provisional reference (NeedsReview): discrepancies require manual confirmation."
        self.review_status.setText("Comparing saved predictions with GT; inference is unchanged...")
        self._submit("review", lambda: GTReview(trace, path))

    def review_mode_changed(self, *_):
        if not self.review:
            return
        self.review.set_mode(self.review_mode.currentData())
        totals = self.review.results[self.review.mode]['totals']
        first = self.review.findings[0].frame if self.review.findings else None
        self.review_status.setText(f"All {len(self.trace.frames)} frames: {totals['matched']} matched | {totals['missing']} missing | {totals['extra']} extra\n"
                                   f"First reference mismatch: {'frame ' + str(first) if first is not None else 'none under this criterion'}. Unknown objects excluded.")
        if self._reference_note:
            self.review_status.setText(self.review_status.text() + "\n" + self._reference_note)
        self.review_status.setToolTip(f"GT: {self.review.gt_path}\nSHA256: {self.review.gt_hash}\nCenter and explicit link checks only; shape accuracy is not verified.")
        self.error_list.blockSignals(True)
        self.error_list.clear()
        for finding in self.review.findings:
            item = QtWidgets.QListWidgetItem(f"f{finding.frame} | {finding.cell or finding.gt_cell} | {finding.title}" + (f" | GT {finding.gt_cell}" if finding.gt_cell else ""))
            item.setToolTip(finding.explanation + (f"\nGT: {finding.gt_cell}" if finding.gt_cell else ""))
            item.setForeground(QtGui.QColor(COLORS['lineage'] if 'link' in finding.title.lower() else COLORS['wrong']))
            self.error_list.addItem(item)
        self.findings_stack.setCurrentIndex(int(bool(self.error_list.count())))
        self.error_list.blockSignals(False)
        self.render_event()

    def first_error(self):
        self.pause()
        if not self.review or not self.review.findings:
            self.status.setText("No reference mismatch under the selected criterion." if self.review else "Choose a lineage reference to locate its first discrepancy.")
            return
        self.error_list.blockSignals(True)
        self.error_list.setCurrentRow(0)
        self.error_list.blockSignals(False)
        self.select_finding(0)

    def selected_finding(self):
        row = self.error_list.currentRow()
        return self.review.findings[row] if self.review and 0 <= row < len(self.review.findings) else None

    def select_finding(self, row):
        finding = self.selected_finding()
        if not finding:
            return
        self.describe_finding(finding)
        self.jump_to_finding(finding, trial=False)

    def describe_finding(self, finding):
        later = self.review.descendants(finding)
        native = self.review.baseline.get(finding.frame, {}).get(self.review.mode)
        baseline = (f"\nCell Lumen input: {native['missing']} missing, {native['extra']} extra in this frame." if native else '')
        result = next((row for row in self.review.results[self.review.mode]['frames']
                       if row['frame'] == finding.frame), {})
        evidence = (f"Frame {finding.frame}: {len(result.get('pairs', []))} matched, "
                    f"{len(result.get('missing_gt', []))} missing, {len(result.get('extra_predictions', []))} extra.\n")
        pair = self.review.matched.get((finding.frame, finding.cell))
        if pair:
            evidence += f"Center distance: {pair['center_distance']:.3f} calibrated units; GT ellipsoid radius ratio: {pair['ellipsoid_rho']:.3f}.\n"
        evidence += f"Matching criterion: {self.review_mode.currentText()}.\n"
        incoming = [edge for edge in self.review.edges if edge[1] == (finding.frame, finding.cell)]
        if incoming:
            evidence += "Predicted incoming: " + "; ".join(
                f"f{edge[0][0]} {edge[0][1]} ({edge[2]})" for edge in sorted(incoming)) + "\n"
        gt_id = pair['gt']['cell_id'] if pair else finding.gt_cell
        if gt_id:
            expected = [edge for edge in self.review.gt_edges if edge[1] == (finding.frame, gt_id)]
            evidence += "Reference incoming: " + ("; ".join(
                f"f{edge[0][0]} {edge[0][1]} ({edge[2]})" for edge in sorted(expected)) or "none annotated") + "\n"
        if finding.event_index is not None:
            recorded = self.trace.event(finding.event_index)
            evidence += f"Final decision event {recorded['seq']}: {recorded.get('reason', 'No reason recorded')}\n"
        self.finding_text.setText(evidence + finding.explanation + baseline +
            f"\nLater errors on this predicted branch: {len(later)}. Shared ancestry is evidence of a possible cascade, not proof of cause." +
            ("\n" + "; ".join(f"f{f.frame} {f.cell}: {f.title}" for f in later[:4]) if later else '') +
            "\nRed means unmatched center. Pink means matched center with wrong lineage. Neither is a shape overlap test. Gray is previous algorithm geometry, not GT.")


    def jump_trial(self):
        finding = self.selected_finding()
        if finding:
            self.jump_to_finding(finding, trial=True)

    def jump_decision(self):
        finding = self.selected_finding()
        if finding:
            self.jump_to_finding(finding, trial=False)

    def jump_to_finding(self, finding, *, trial):
        self.pause()
        index = finding.trial_index if trial else finding.event_index
        linked = index is not None
        if index is None:
            if trial:
                self.status.setText("No recorded perturbation for this finding. It may originate in initialization or an absent candidate.")
                return
            index = next((i for i, r in enumerate(self.trace.events) if r.frame == finding.frame), None)
        if index is None:
            return
        # Changing the checkbox, frame and cell used to draw several intermediate
        # scenes. Apply navigation as one transaction and draw only its target.
        self._navigating = True
        try:
            self.show_final_review.setChecked(not trial)
            self.frame_filter.setCurrentIndex(self.frame_filter.findData(finding.frame))
            self.select_cell(finding.cell)
            if index not in self.filtered:
                self.cell_filter.setCurrentIndex(0)
            self.cursor = self.filtered.index(index)
            self._sync_slider()
        finally:
            self._navigating = False
        self.render_event()
        self.status.setText("Related hypothesis begins here; this does not prove its first trial caused the error." if trial else ("Final recorded decision for the selected GT finding." if linked else "No decision could be linked to this missing output. Showing the frame and GT location."))

    def refresh_gt_layers(self, frame):
        if not self.review or not self.show_final_review.isChecked():
            self._gt_geometry_key = None
            for key in ('gt_final', 'gt_missing'):
                if key in self.layers:
                    self.layers[key].visible = False
            if 'tracked' in self.layers and self.review:
                set_if_changed(self.layers['tracked'], 'face_color', (183/255, 155/255, 1., 1.))
            return
        key = (id(self.review), self.review.mode, frame)
        if self._gt_geometry_key == key:
            return
        cells = self.trace.lineage_frames.get(frame, [])
        tracked = self.layers.get('tracked')
        if tracked is not None and self._image_frame == frame and len(tracked.data) == len(cells):
            tracked.face_color = [COLORS[self.review.states.get((frame, c['cell_id']), 'unverified')] for c in cells] or 'white'
        final, colors = [], []
        for cell in cells:
            rings = geometry_rings(cell)
            final.extend(rings)
            colors.extend([COLORS[self.review.states.get((frame, cell['cell_id']), 'unverified')]] * len(rings))
        missing = []
        keys = {f.gt_cell for f in self.review.findings if f.frame == frame and f.title == 'Missing GT cell'}
        for key in keys:
            row = self.review.gt[(frame, key)]
            missing.extend(geometry_rings(dict(center_xyz=row['center'], shape_matrix=row['tensor'])))
        for key, rings, color in (('gt_final', final, colors or 'white'), ('gt_missing', missing, COLORS['review'])):
            if key not in self.layers:
                self.layers[key] = self.viewer.add_shapes(rings, ndim=3, shape_type='path', edge_color=color,
                    edge_width=self.display.shell_width.value() / 100., face_color='transparent', scale=self.trace.scale_zyx,
                    name='GT checked final cells' if key == 'gt_final' else 'Missing GT cell location')
                self.layers[key].editable = False
            else:
                self.layers[key].data = rings
                self.layers[key].edge_color = color
                set_if_changed(self.layers[key], 'scale', self.trace.scale_zyx)
        self._gt_geometry_key = (id(self.review), self.review.mode, frame)

    def _frame_changed(self, *_):
        previous = self.cell_filter.currentData()
        frame = self.frame_filter.currentData()
        ids = sorted({event.primary_cell_id for event in self.trace.events
                      if event.primary_cell_id and (frame is None or event.frame == frame)}) if self.trace else []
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
        self._render_timer.stop()
        self.filtered = (self.trace.filter(self.frame_filter.currentData(), self.cell_filter.currentData())
                         if self.trace else [])
        self.cost_plot.set_events([self.trace.events[index] for index in self.filtered] if self.trace else [])
        self.cursor = 0
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, len(self.filtered) - 1))
        self.slider.set_frame_numbers([self.trace.events[index].frame for index in self.filtered])
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._set_playback_enabled(bool(self.filtered))
        self.play_button.setEnabled(len(self.filtered) > 1)
        self.play_button.setToolTip("Play this cell's recorded trials" if len(self.filtered) > 1 else
                                   "Only one record in this selection. Choose All frames for later perturbations.")
        if self.filtered:
            self.render_event()
        else:
            self.event_label.setText("0 / 0")

    def select_cell(self, cell_id: str):
        self.pause()
        cell_id = self.trace.canonical_cell(str(cell_id), self._image_frame) if self.trace else str(cell_id)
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
        if not self.filtered:
            return
        self.cursor = min(max(0, value), len(self.filtered) - 1)
        self._sync_slider()
        # Coalesce rapid slider events. The latest request replaces older ones.
        self._render_timer.start(0)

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

    def play_cell_history(self):
        cell = self.cell_filter.currentData()
        if cell is None:
            self.status.setText("Select a cell center or choose a cell first.")
            return
        self.frame_filter.setCurrentIndex(0)
        self.select_cell(cell)
        if len(self.filtered) < 2:
            self.status.setText("This cell has no later recorded trial. Only its initialization or final state was saved.")
            return
        self.cursor = 0
        self._sync_slider()
        self.render_event()
        if not self._playing:
            self.toggle_play()

    def toggle_play(self):
        if self._playing:
            self.pause()
        elif len(self.filtered) > 1:
            if self._render_timer.isActive():
                self.render_event()
            if self.cursor == len(self.filtered) - 1:
                self.cursor = 0
                self._sync_slider()
                self.render_event()
            self._playing = True
            self._schedule_tick()
            self.play_button.setText("Pause")

    def pause(self):
        self._playing = False
        self.timer.stop()
        self.play_button.setText("Play")

    def _speed_changed(self, *_):
        self._schedule_tick()

    def _schedule_tick(self):
        if self._playing and not self._closed:
            # A completed draw schedules one future step. No catch-up queue can
            # starve Pause or navigation when rendering is slower than requested.
            self.timer.start(max(16, round(1000 / self.speed.value())))

    def _tick(self):
        if not self._playing:
            return
        # Never consume recorded events while the next raw frame is loading.
        if self._requested_image_frame is not None and self._requested_image_frame != self._image_frame:
            return
        if self.cursor + 1 >= len(self.filtered):
            self.pause()
            return
        self.cursor += 1
        self._sync_slider()
        self.render_event()
        self._schedule_tick()

    def render_event(self):
        if self._navigating or self._closed:
            return
        self._render_timer.stop()
        if not self.trace or not self.filtered:
            return
        try:
            self._generation["residual"] += 1
            self._finish_loading_job("residual")
            self._residual_data = None
            self.residual_visible.setChecked(False)
            self.residual_visible.setEnabled(False)
            if "residual" in self.layers:
                self.layers["residual"].visible = False
            event = self.trace.event(self.filtered[self.cursor])
            self._ensure_image(int(event["frame"]))
            self._draw_event(event)
            self.details.setPlainText(event_description(event))
            view = ("VIEW: Final output for frame " + str(event['frame']) + ". Recorded trial below is separate." if self.review and self.show_final_review.isChecked() else "VIEW: Recorded algorithm step, not necessarily final output.")
            self.event_summary.setText(view + "\n" + summary(event, self.review is not None))
            self.status.setText(view)
            if self.review:
                ids = {event.get('cell_id')} | {g.get('cell_id') for g in event.get('accepted', [])}
                row = next((i for i,f in enumerate(self.review.findings) if f.frame == event['frame'] and (f.cell in ids or (f.hypothesis and f.hypothesis == event.get('hypothesis_id')))), -1)
                current = self.error_list.currentRow()
                if 0 <= current < len(self.review.findings):
                    selected = self.review.findings[current]
                    if selected.frame == event['frame'] and (selected.cell in ids or (selected.hypothesis and selected.hypothesis == event.get('hypothesis_id'))):
                        row = current
                self.error_list.blockSignals(True)
                self.error_list.setCurrentRow(row)
                self.error_list.blockSignals(False)
                if row >= 0:
                    self.describe_finding(self.review.findings[row])
                else:
                    self.finding_text.setText("No finding attached to this trial ID. Final output colors assess final cell IDs, independently of this trial. Use Final decision from a selected finding.")
            color = self.review.event_color(event, "proposed" if event.get("kind") == "perturb" else "accepted") if self.review else (COLORS["division"] if len(event.get("proposed", [])) == 2 else COLORS["unverified"])
            self.event_summary.setStyleSheet(f"border-left: 4px solid {color}; padding-left: 8px;")
            if len(self.filtered) == 1:
                self.status.setText("Only one record in this selection. Choose All frames to see this cell's later perturbations.")
            terms = event.get("terms", {})
            values = [(key, value) for key, value in terms.items() if isinstance(value, (int, float, bool, str))]
            self.cost_table.setVisible(bool(values))
            self.cost_table.setRowCount(len(values))
            for row, (key, value) in enumerate(values):
                self.cost_table.setItem(row, 0, QtWidgets.QTableWidgetItem(term_info(key)[0]))
                item = QtWidgets.QTableWidgetItem(f"{value:.10g}" if isinstance(value, float) else str(value))
                item.setToolTip(str(value))  # Full precision also remains in the event detail text.
                self.cost_table.setItem(row, 1, item)
                explanation = QtWidgets.QTableWidgetItem(term_info(key)[1])
                explanation.setToolTip(term_info(key)[1])
                self.cost_table.setItem(row, 2, explanation)
            self.cost_table.resizeColumnToContents(0)
            self.cost_plot.set_current(self.cursor, color)
            self.event_label.setText(f"{self.cursor + 1} / {len(self.filtered)}")
            self._sync_residual_button()
        except Exception as error:
            self.pause()
            self.status.setText(f"Cannot replay event: {error}")
            self.log.appendPlainText(self.status.text())

    def _draw_event(self, event):
        self._event_is_final = (event.get("kind") in ("decision", "initialization", "birth")
                                and event.get("decision") == "accepted")
        has_final_frame = self._event_is_final and event['frame'] in self.trace.lineage_frames
        centers, ids, colors = [], [], []
        for role, color in ROLE_COLORS.items():
            if self.review and role != "accepted":
                color = self.review.event_color(event, role)
            elif role == "proposed" and len(event.get(role, [])) == 2:
                color = COLORS['division']
            geometries = event.get(role, [])
            if has_final_frame and role in ("proposed", "accepted"):
                geometries = []  # Saved final output already draws these states once.
            elif self._event_is_final and role == "accepted":
                color = COLORS['unverified']  # Preserve a recorded final state if lineage is absent.
            geometry_key = tuple((tuple(g['center_xyz']), tuple(tuple(row) for row in g['shape_matrix']))
                                 for g in geometries)
            changed = role not in self.layers or self._geometry_keys.get(role) != geometry_key
            rings = [ring for geometry in geometries for ring in geometry_rings(geometry)] if changed else None
            if role not in self.layers:
                self.layers[role] = self.viewer.add_shapes(
                    rings, ndim=3, shape_type="path", edge_color=color, face_color="transparent",
                    edge_width=self.display.shell_width.value() / 100., scale=self.trace.scale_zyx,
                    name={"previous": "Previous cell", "proposed": "Evaluated perturbation",
                          "accepted": "Retained local state"}[role])
                self.layers[role].editable = False
            elif changed:
                self.layers[role].data = rings
            self._geometry_keys[role] = geometry_key
            if role == "accepted":
                self.layers[role].name = "Recorded final state" if self._event_is_final else "Retained local state"
            set_if_changed(self.layers[role], 'scale', self.trace.scale_zyx)
            set_if_changed(self.layers[role], 'edge_color', QtGui.QColor(color).getRgbF())
            for geometry in geometries:
                if role == "previous" and not self.show_previous.isChecked():
                    continue
                if role == "accepted" and self._event_is_final and not self.show_output.isChecked():
                    continue
                centers.append(geometry["center_xyz"][::-1])
                ids.append(str(geometry.get("cell_id")) if not (str(geometry.get("cell_id", "")).startswith("d") and str(geometry.get("cell_id", ""))[1:2].isdigit()) else str(event.get("cell_id", geometry.get("cell_id", ""))))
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
            if not np.array_equal(layer.data, data):
                layer.data = data
            set_if_changed(layer, 'scale', self.trace.scale_zyx)
            if colors:
                set_if_changed(layer, 'face_color', [QtGui.QColor(c).getRgbF() for c in colors])
        self.refresh_gt_layers(event["frame"])
        self.display.apply_overlays()
        self._activate_pick_layer()

    def _activate_pick_layer(self):
        # Final decisions have no duplicate event points; select saved final centers.
        if hasattr(self.viewer.layers, "selection"):
            for key in ("centers", "tracked"):
                layer = self.layers.get(key)
                if layer is not None and layer.visible and len(layer.data):
                    self.viewer.layers.selection.active = layer
                    return

    def _ensure_image(self, frame):
        if frame == self._image_frame:
            if self._requested_image_frame != frame:
                self._generation['image'] += 1
                self._finish_loading_job("image")
                self._requested_image_frame = frame
            if 'raw' in self.layers:
                set_if_changed(self.layers['raw'], 'visible', True)
            return
        if frame in self._image_cache:
            self._generation['image'] += 1
            self._finish_loading_job("image")
            self._requested_image_frame = frame
            self._apply_image(frame, *self._image_cache[frame])
            return
        if frame == self._requested_image_frame:
            return
        self._requested_image_frame = frame
        # A new geometry must never be shown over the previous frame's image.
        for name in ("raw", "context", "final_output", "tracked", "gt_final", "gt_missing"):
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
                rings, ndim=3, shape_type="path", edge_color="#5b9dff", edge_width=self.display.shell_width.value() / 100.,
                face_color="transparent", scale=self.trace.scale_zyx, opacity=0.28,
                name="Cell Lumen input (blue)")
            self.layers["context"].editable = False
        else:
            self.layers["context"].data = rings
            self.layers["context"].scale = self.trace.scale_zyx
        self.layers["context"].visible = bool(rings)
        tracked = self.trace.lineage_frames.get(frame, [])
        final_rings = [ring for cell in tracked for ring in geometry_rings(cell)]
        if "final_output" not in self.layers:
            self.layers["final_output"] = self.viewer.add_shapes(final_rings, ndim=3,
                shape_type="path", edge_color="#b79bff", face_color="transparent",
                edge_width=self.display.shell_width.value() / 100., scale=self.trace.scale_zyx,
                name="Final algorithm output (purple, not GT)")
            self.layers["final_output"].editable = False
        else:
            self.layers["final_output"].data = final_rings
            self.layers["final_output"].scale = self.trace.scale_zyx
        points = np.asarray([cell["center_xyz"][::-1] for cell in tracked], dtype=float).reshape(-1, 3)
        self._tracked_ids = [str(cell["cell_id"]) for cell in tracked]
        if "tracked" not in self.layers:
            layer = self.viewer.add_points(points, name="Tracked cell centers", ndim=3, size=6,
                                           face_color="#b79bff", scale=self.trace.scale_zyx)
            layer.editable = False
            self.layers["tracked"] = layer
        else:
            self.layers["tracked"].data = points
            self.layers["tracked"].scale = self.trace.scale_zyx
        self.layers["tracked"].visible = bool(tracked)
        self._image_frame = frame
        self._image_verified = verified
        self._gt_geometry_key = None
        self.display.load_image(self.trace.frames[frame]["image_path"], volume, self.trace.scale_zyx)
        self.refresh_gt_layers(frame)
        self.display.apply_overlays()
        self._sync_residual_button()
        self._activate_pick_layer()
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
        roi = event.get("roi") or self.trace.hypothesis_rois.get((event["frame"], event.get("cell_id"), event.get("hypothesis_id")))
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
            self._finish_loading_job("image")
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
        self._progress = OrbProgressDialog("Starting sequence run...", "Cancel run", 0, 0, self)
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

    def hideEvent(self, event):
        self.pause()
        super().hideEvent(event)

    def closeEvent(self, event):
        if self.process is not None and self.process.state() != QtCore.QProcess.NotRunning:
            self._closing_after_process = True
            self.cancel_run()
            event.ignore()
            return
        self.pause()
        self._render_timer.stop()
        self._closed = True
        self._loading_jobs.clear()
        self._sync_loading_jobs()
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
        # Escape pauses an embedded page; it must not destroy its reusable viewer.
        if self._embedded:
            self.pause()
            return
        self.close()

    def shutdown(self):
        """Parent/application shutdown hook: reap the runner before Qt teardown."""
        self._view_sync.close()
        self._loading_jobs.clear()
        self.loading_indicator.setBusy(False)
        self.pause()
        self._render_timer.stop()
        self._cancelled.set()
        if self.process is not None and self.process.state() != QtCore.QProcess.NotRunning:
            self._cancel_run = True
            process = self.process
            process.terminate()
            if not process.waitForFinished(5000):
                process.kill()
                process.waitForFinished(1000)
        self._executor.shutdown(wait=False, cancel_futures=True)
