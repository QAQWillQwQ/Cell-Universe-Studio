"""A private editing workspace for an algorithm's suspended frame.

The run owns the candidate and the accepted history.  This window only edits a
copy and returns a new CSV; acceptance and continuation stay with the engine.
"""
from __future__ import annotations

from ..runtime.run_layout import run_path
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import uuid

from PyQt5 import QtCore, QtWidgets


@dataclass(frozen=True)
class ReviewDraft:
    request_id: str
    frame: int
    session: Path
    folder: Path
    source: Path
    draft: Path
    source_sha256: str
    input_dir: Path
    dataset: str
    suspect_ids: frozenset[str]


def prepare_review_draft(request: dict) -> ReviewDraft:
    """Snapshot the pending CSV; never edit an algorithm result or user GT."""
    token = str(request.get("request_id", ""))
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", token) or token in {".", ".."}:
        raise ValueError("The review request has no safe request identifier.")
    frame = int(request["frame"])
    if frame < 0:
        raise ValueError("The review frame must not be negative.")
    session = Path(request["session_dir"]).expanduser().resolve(strict=True)
    source = Path(request["draft_csv"]).expanduser().resolve(strict=True)
    input_dir = Path(request["input_dir"]).expanduser().resolve(strict=True)
    if not session.is_dir() or not input_dir.is_dir() or not source.is_file():
        raise ValueError("The run, TIFF folder or pending CSV is unavailable.")
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = (request.get("draft_sha256") or request.get("draft_csv_sha256")
                or request.get("source_sha256"))
    if expected and expected != digest:
        raise ValueError("The pending CSV changed. Reload the review request before editing.")
    # Each opening is independent. Reopening a request cannot overwrite a
    # saved correction or the recovery data of an earlier editing window.
    folder = run_path(session, 'editor_drafts') / token / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=False)
    draft = folder / "candidate_copy.csv"
    draft.write_bytes(raw)
    if hashlib.sha256(draft.read_bytes()).hexdigest() != digest:
        raise OSError("The review copy could not be verified.")
    (folder / "origin.json").write_text(json.dumps({
        "request_id": token, "frame": frame, "source": str(source),
        "source_sha256": digest, "request_source_sha256": request.get("source_sha256"),
        "state": "editable_copy_not_accepted",
    }, indent=2) + "\n", encoding="utf-8")
    ids = frozenset(str(value) for issue in request.get("issues", [])
                    for value in issue.get("cell_ids", []) if str(value))
    return ReviewDraft(token, frame, session, folder, source, draft, digest,
                       input_dir, str(request.get("dataset", "Dataset")), ids)


def review_tiff_paths(input_dir: Path, frame: int) -> tuple[list[Path], int]:
    """Include history for lineage editing, but never open later TIFF frames."""
    from .initial_state_tool import discover_tiff_sequence, infer_tiff_frame_number
    indexed = [(infer_tiff_frame_number(path), path)
               for path in discover_tiff_sequence(input_dir)]
    selected = [(number, path) for number, path in indexed
                if number is not None and number <= frame]
    targets = [i for i, (number, _path) in enumerate(selected) if number == frame]
    if len(targets) != 1:
        raise ValueError(f"Need exactly one TIFF for review frame {frame}; found {len(targets)}.")
    return [path for _number, path in selected], targets[0]


class _LoadSignals(QtCore.QObject):
    ready = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)


class _LoadTask(QtCore.QRunnable):
    def __init__(self, draft: ReviewDraft):
        super().__init__()
        self.draft = draft
        self.signals = _LoadSignals()

    def run(self):
        try:
            from ..core.io import load_tif
            paths, index = review_tiff_paths(self.draft.input_dir, self.draft.frame)
            first = load_tif(paths[0])
            self.signals.ready.emit((paths, index, first))
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class AlgorithmReviewWindow(QtWidgets.QMainWindow):
    correctionSaved = QtCore.pyqtSignal(str)

    def __init__(self, owner, request: dict):
        super().__init__(owner)
        self.owner = owner
        self.request = dict(request)
        self.draft = prepare_review_draft(request)
        from .initial_state_tool import InitialStateBuilder
        # Separate settings avoid importing a remembered GT or writing this
        # temporary candidate into the main editor's remembered source path.
        settings = QtCore.QSettings(str(self.draft.folder / "editor.ini"), QtCore.QSettings.IniFormat)
        self.builder = InitialStateBuilder(settings=settings,
            workspace_id="algorithm_review_" + self.draft.folder.name)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        self.setWindowTitle(f"Review {self.draft.dataset} - frame {self.draft.frame}")
        self.resize(1640, 1000)
        self._loaded = False
        self._closed = False
        self._overlay_signature = None
        self._target_index = -1
        panel = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(panel)
        self.notice = QtWidgets.QLabel(
            f"Frame {self.draft.frame} is paused. Red outlines mean uncertain, not confirmed wrong. "
            "Edit this frame's geometry and incoming lineage; earlier accepted frames stay fixed.")
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self.notice)
        controls = QtWidgets.QHBoxLayout()
        self.frame_button = QtWidgets.QPushButton(f"Go to frame {self.draft.frame}")
        self.tree_button = QtWidgets.QPushButton("Open lineage tree")
        self.save_button = QtWidgets.QPushButton("Save correction for Monitor")
        self.frame_button.clicked.connect(self._go_to_frame)
        self.tree_button.clicked.connect(self.builder.open_lineage_tree_from_button)
        self.save_button.clicked.connect(self.save_correction)
        for button in (self.frame_button, self.tree_button, self.save_button):
            button.setEnabled(False)
            controls.addWidget(button)
        layout.addLayout(controls)
        layout.addWidget(self.builder, 1)
        self.setCentralWidget(panel)
        self.statusBar().showMessage("Reading TIFF sequence...")
        self._overlay_timer = QtCore.QTimer(self)
        self._overlay_timer.setInterval(350)
        self._overlay_timer.timeout.connect(self._sync_suspects)
        self._load_task = _LoadTask(self.draft)
        self._load_task.signals.ready.connect(self._load_ready)
        self._load_task.signals.failed.connect(self._load_failed)
        QtCore.QThreadPool.globalInstance().start(self._load_task)

    def _load_ready(self, payload):
        if self._closed:
            return
        paths, index, first = payload
        try:
            loaded = self.builder.open_gallery_dataset(self.draft.input_dir,
                prepared_paths=paths, prepared_first_volume=first, autoplay=False,
                dataset_reference_hint=self.draft.dataset)
            if not loaded:
                raise ValueError("The review TIFF sequence could not be opened.")
            self.builder.load_gallery_result_cells_csv(self.draft.draft, allow_empty=True)
            self._target_index = index
            self.builder.set_sequence_index(index)
            self._loaded = True
            for button in (self.frame_button, self.tree_button, self.save_button):
                button.setEnabled(True)
            self._overlay_timer.start()
            self.statusBar().showMessage("Edit the red suspects, then save a correction. The algorithm stays paused.")
        except Exception as exc:
            self._load_failed(str(exc))

    def _load_failed(self, message):
        if self._closed:
            return
        self.statusBar().showMessage("Could not open review: " + message)
        QtWidgets.QMessageBox.warning(self, "Cannot open algorithm review", message)

    def _go_to_frame(self):
        if self._loaded:
            self.builder.set_sequence_index(self._target_index)

    def _sync_suspects(self):
        if not self._loaded or self._closed:
            return
        builder = self.builder
        if builder.napari_viewer is None:
            return
        name = "Algorithm uncertainty - inspect before continuing"
        current = builder.current_volume_index
        suspects = [cell for cell in builder.cells
                    if current == self._target_index and
                    ({str(cell.name), str(cell.source_node_id)} & self.draft.suspect_ids)]
        scale = tuple(builder._layer_scale())
        signature = (current, scale, tuple((cell.name,
            builder._gallery_ring_fingerprint(cell)) for cell in suspects))
        if signature == self._overlay_signature:
            return
        self._overlay_signature = signature
        if not suspects:
            builder._clear_napari_edit_layer(name)
            return
        from ..core.geometry import make_cell_rings
        rings = [ring for cell in suspects for ring in make_cell_rings(
            cell, segments=48, rings_per_axis=1, layer_scale_zyx=scale)]
        builder._replace_contour_layer(name, rings, [(1.0, 0.18, 0.22, 1.0)] * len(rings),
                                      scale, opacity=1.0)

    def save_correction(self):
        if not self._loaded:
            return
        try:
            # A new destination each time preserves every human revision.
            target = self.draft.folder / ("correction_" + uuid.uuid4().hex + ".csv")
            saved = self.builder.export_merged_lineage_csv(target, adopt=True)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Correction was not saved", str(exc))
            return
        self.correctionSaved.emit(str(saved))
        self.statusBar().showMessage("Correction saved. Return to Algorithm Monitor and choose Confirm & resume.")
        tabs = self.owner.open_page("monitor")
        if hasattr(self, "monitor_page"):
            tabs.setCurrentWidget(self.monitor_page)

    def closeEvent(self, event):
        if not self.builder.prepare_for_application_close():
            event.ignore()
            return
        # Closing the container alone deletes the child QWidget without its
        # closeEvent. Let the editor stop frame loaders and recovery callbacks.
        if not self.builder.close():
            event.ignore()
            return
        self._closed = True
        self._overlay_timer.stop()
        self.owner._initializer_windows.discard(self)
        super().closeEvent(event)
