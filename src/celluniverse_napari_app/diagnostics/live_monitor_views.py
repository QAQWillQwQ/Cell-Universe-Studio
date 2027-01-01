"""Original lineage and synchronized editors attached to a live algorithm run.

Algorithm snapshots are immutable. Paused reviews edit private copies and save
new files for the next user-initiated run.
"""
from __future__ import annotations

from ..runtime.run_layout import run_path
from pathlib import Path
from dataclasses import dataclass
import uuid

from PyQt5 import QtCore, QtWidgets


class _SnapshotSignals(QtCore.QObject):
    ready = QtCore.pyqtSignal(int, object)
    failed = QtCore.pyqtSignal(int, str)


@dataclass
class _AcceptedFrames:
    paths: list
    index: int
    images: dict
    table: tuple
    rings: dict
    draft: object


class _SnapshotTask(QtCore.QRunnable):
    def __init__(self, generation, csv_path, input_dir, frame, request, *, detailed=True, revision=None,
                 live_store=None, z_scale=1., layer_scale=None, visible_images=None):
        super().__init__()
        self.generation = generation
        self.csv_path, self.input_dir = Path(csv_path), Path(input_dir)
        self.frame, self.request = int(frame), request
        self.detailed, self.revision = detailed, revision
        self.live_store, self.z_scale = live_store, z_scale
        self.layer_scale = layer_scale
        self.visible_images = visible_images or {}
        self.signals = _SnapshotSignals()

    def run(self):
        try:
            from ..editor.algorithm_review import review_tiff_paths, prepare_review_draft
            from ..core.io import load_tif
            paths, index = review_tiff_paths(self.input_dir, self.frame)
            if not self.detailed:
                from ..editor.initial_state_tool import prepare_gallery_result_csv
                cells, _, _ = prepare_gallery_result_csv(self.csv_path, paths, 1., allow_empty=True)
                grouped = {}
                for frame_index, cell in cells:
                    grouped.setdefault(frame_index, []).append(cell)
                self.signals.ready.emit(self.generation, (paths, index, grouped))
                return
            # A paused candidate is always copied before it becomes editable.
            draft = prepare_review_draft(self.request) if self.request else None
            source = self.revision or (draft.draft if draft else self.csv_path)
            store = self.live_store
            if store is not None and tuple(paths[:len(store.paths)]) == store.paths:
                from ..editor.initial_state_tool import InitialStateBuilder, prepare_gallery_result_csv, _read_compatible_sequence_frame
                from ..editor.synced_review import canonical_review_indices
                indices = canonical_review_indices(paths)
                position = indices.index(index)
                images = {}
                for i in indices[max(0, position - 1):position + 1]:
                    if i in self.visible_images:
                        images[i] = self.visible_images[i]
                    elif i < len(store.paths):
                        images[i] = store.load(i)
                    else:
                        images[i] = _read_compatible_sequence_frame(paths[i], store.shape, store.dtype.name)
                table = prepare_gallery_result_csv(source, paths, self.z_scale, allow_empty=True)
                grouped = {i: [] for i in images}
                for i, cell in table[0]:
                    if i in grouped:
                        grouped[i].append(cell)
                rings = {i: (self.layer_scale,
                             tuple(InitialStateBuilder._gallery_ring_fingerprint(cell) for cell in cells),
                             InitialStateBuilder._build_gallery_rings(cells, self.layer_scale))
                         for i, cells in grouped.items()}
                self.signals.ready.emit(self.generation, _AcceptedFrames(paths, index, images, (source, *table), rings, draft))
                return
            volume = load_tif(paths[0])
            self.signals.ready.emit(self.generation, (source, paths, index, volume, draft))
        except Exception as exc:
            self.signals.failed.emit(self.generation, str(exc))


class _AnnotationTask(QtCore.QRunnable):
    def __init__(self, generation, source, paths, z_scale, index, draft):
        super().__init__()
        self.generation, self.source = generation, Path(source).resolve()
        self.paths, self.z_scale = paths, z_scale
        self.index, self.draft = index, draft
        self.signals = _SnapshotSignals()

    def run(self):
        try:
            from ..editor.initial_state_tool import prepare_gallery_result_csv
            table = prepare_gallery_result_csv(self.source, self.paths, self.z_scale, allow_empty=True)
            self.signals.ready.emit(self.generation, (self.source, *table))
        except Exception as exc:
            self.signals.failed.emit(self.generation, str(exc))


def _slot(parent, text):
    widget = QtWidgets.QWidget(parent)
    widget.setMinimumSize(0, 0)
    widget.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
    layout = QtWidgets.QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    label = QtWidgets.QLabel(text, widget)
    label.setObjectName("StandbyPanel")
    label.setAlignment(QtCore.Qt.AlignCenter)
    label.setWordWrap(True)
    layout.addWidget(label)
    return widget


class _LineageSource(QtWidgets.QWidget):
    """Read-only tree data. TIFFs and editing controls belong to the fullscreen view."""

    def __init__(self, bridge):
        super().__init__(bridge.lineage_widget)
        self.hide()
        self.bridge = bridge
        self._sequence_store = object()
        self.volume_paths = []
        self._sequence_editable_cells_by_index = {}
        self._gallery_csv_sources = []

    def _store_sequence_editable_cells(self):
        pass

    def show_lineage_record(self, frame, index):
        self.bridge._open_navigation("record", frame, index)

    def show_monitor_connection(self, mother, successors):
        self.bridge._open_navigation("event", mother, successors)


class LiveMonitorViews(QtCore.QObject):
    fullscreen_changed = QtCore.pyqtSignal(bool)
    correction_saved = QtCore.pyqtSignal(str)
    correction_saved_for_request = QtCore.pyqtSignal(str, str, str)
    reviewed_prefix_saved = QtCore.pyqtSignal(str, int, str, str)
    failed = QtCore.pyqtSignal(str)
    loaded = QtCore.pyqtSignal(int)
    loading = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lineage_widget = _slot(parent, "Lineage appears after a frame finishes")
        self.sync_widget = _slot(parent, "Drop a lineage CSV, TIFF, or acquisition folder here, then click Run.")
        self.builder = self.tree = self.sync = None
        self.lineage_source = _LineageSource(self)
        self._tree_visible = True
        self._pending_tree_owner = None
        sync_layout = self.sync_widget.layout()
        open_button = QtWidgets.QPushButton("Open synchronized 3D views", self.sync_widget)
        open_button.clicked.connect(self.open_sync)
        sync_layout.insertStretch(0, 1)
        sync_layout.addWidget(open_button, alignment=QtCore.Qt.AlignHCenter)
        sync_layout.addStretch(1)
        self._window = None
        self._return_timer = QtCore.QTimer(self)
        self._return_timer.setSingleShot(True)
        self._return_timer.timeout.connect(self._show_monitor)
        self._latest = None
        self._revision = None
        self._navigation = None
        self._generation = 0
        self._signature = None
        self._detail_signature = None
        self._pending_signature = None
        self._queued_snapshot = None
        self._locked = True
        self._request = None
        self._draft = None
        self._frame = None
        self._index = None
        self._closed = False
        self._tasks = {}
        self._fullscreen = {}
        self._disposing_views = False
        self._overlay_timer = QtCore.QTimer(self)
        self._overlay_timer.setInterval(300)
        self._overlay_timer.timeout.connect(self._sync_suspects)
        self._overlay_signature = None

    def set_snapshot(self, csv_path, input_dir, frame, request=None):
        if self._closed or not csv_path or not input_dir:
            return
        request = dict(request) if request else None
        # The monitor timeline can point at an older record when Pause arrives.
        # Load the entire completed history so both panes can edit any frame.
        frame = int(request["frame"] if request and request.get("manual_pause") else frame)
        token = str(request.get("request_id", "")) if request else ""
        source = Path(csv_path).expanduser()
        try:
            from ..core.io import CellSequenceReader
            stamp = CellSequenceReader.signature(source)
        except OSError as exc:
            self.failed.emit(str(exc))
            return
        signature = (str(source), str(input_dir), int(frame), stamp, token)
        latest = (csv_path, input_dir, int(frame), request)
        if self._latest and (self._latest[0] != csv_path or self._latest[3] != request):
            self._navigation = None
        if signature == self._pending_signature:
            return
        pending = self._pending_signature
        if (pending and not token and not pending[4] and signature[1] == pending[1]
                and (frame > pending[2] or frame == pending[2] and signature[0] == pending[0])):
            # Finish even the first read during a burst. Otherwise repeatedly
            # invalidating a slow first TIFF can prevent the window from opening.
            if self._queued_snapshot is None or frame >= self._queued_snapshot[2]:
                self._latest = self._queued_snapshot = latest
            return
        self._queued_snapshot = None
        if signature == self._signature:
            if self._pending_signature is not None:
                self._generation += 1
                self._pending_signature = None
            self._latest = latest
            self.loaded.emit(int(frame))
            return
        # A polling refresh must not discard a human's unsaved correction.
        if (self._request and request and token == self._request.get("request_id")
                and request.get("session_dir") == self._request.get("session_dir")
                and self._draft is not None):
            return
        if not self.prepare_for_snapshot_change():
            return
        self._latest = latest
        revision = None
        if request and self._revision and self._revision[:2] == (request.get("session_dir"), token):
            revision = self._revision[2]
        if self._window is None:
            self._generation += 1
            self._pending_signature = signature
            # Pause changes the review token, not the accepted CSV. Keep the
            # existing read-only tree and its zoom. Opening the editor later
            # still uses _latest and prepares a separate editable draft.
            if (self._signature and self._signature[:4] == signature[:4]
                    and self.lineage_source.volume_paths and self._revision is None
                    and (not request or request.get("manual_pause"))
                    and (not self._request or self._request.get("manual_pause"))):
                self._signature, self._pending_signature = signature, None
                self._request = request
                self.loaded.emit(frame)
                return
            if (self._signature and self._signature[:2] == signature[:2]
                    and self._signature[3:] == signature[3:] and int(frame) <= self._signature[2]
                    and self.lineage_source.volume_paths):
                self._pending_signature = None
                self.loaded.emit(int(frame))
                return
            self.loading.emit("Reading lineage CSV…")
            task = _SnapshotTask(self._generation, revision or source, input_dir, frame, request, detailed=False)
            self._tasks[self._generation] = (task, request, signature)
            task.signals.ready.connect(self._lineage_ready)
            task.signals.failed.connect(self._snapshot_failed)
            QtCore.QThreadPool.globalInstance().start(task)
            return
        # Keep both renderers and the full lineage model when browsing an
        # immutable snapshot already loaded through a later frame.
        if (not request and self._request is None and self.sync is not None
                and self._pending_signature is None and self._signature is not None
                and signature[:2] == self._signature[:2] and stamp == self._signature[3]
                and frame in self.sync._frame_numbers_by_index):
            index = self.sync._frame_numbers_by_index.index(frame)
            if index in self.sync.sequence_indices:
                self._index, self._frame = index, int(frame)
                self.builder.set_sequence_index(index)
                position = self.sync.sequence_indices.index(index)
                start = max(0, position - 1)
                self.sync.show_range(start, frame_indices=self.sync.sequence_indices[start:position + 1])
                self._signature = signature
                self.loaded.emit(int(frame))
                return
        self._generation += 1
        self.loading.emit(f"Reading TIFF data for frame {frame}…")
        self._pending_signature = signature
        reuse = (self.sync is not None and self._detail_signature is not None
                 and signature[1] == self._detail_signature[1] and frame >= self._detail_signature[2])
        live_inputs = {}
        if reuse:
            visible = {p._image_frame_index: p.image.data for p in self.sync.panes if p.image is not None}
            live_inputs = dict(live_store=self.sync.store, z_scale=self.builder.z_display_scale(),
                               layer_scale=tuple(self.builder._layer_scale()), visible_images=visible)
        task = _SnapshotTask(self._generation, source, input_dir, frame, request, revision=revision, **live_inputs)
        self._tasks[self._generation] = (task, request, signature)
        task.signals.ready.connect(self._snapshot_ready)
        task.signals.failed.connect(self._snapshot_failed)
        QtCore.QThreadPool.globalInstance().start(task)

    def _lineage_ready(self, generation, data):
        info = self._tasks.pop(generation, None)
        if not info or self._closed or generation != self._generation:
            return
        _, request, signature = info
        try:
            paths, index, grouped = data
            owner = self.lineage_source
            owner.volume_paths, owner._sequence_editable_cells_by_index = paths, grouped
            owner._gallery_csv_sources = [Path(signature[0])]
            self._update_tree(owner)
            self._frame, self._index = signature[2], index
            self._signature, self._pending_signature = signature, None
            self._request = request
            self.loaded.emit(self._frame)
            self._start_queued_snapshot()
        except Exception as exc:
            self._snapshot_failed(generation, str(exc))

    def set_tree_visible(self, visible):
        self._tree_visible = bool(visible)
        if visible and self._pending_tree_owner is not None:
            self._update_tree(self._pending_tree_owner)

    def _update_tree(self, owner, *, force=False):
        if not force and not self._tree_visible and self.tree not in self._fullscreen:
            self._pending_tree_owner = owner
            return
        from ..editor.lineage_tree import LineageTreeWindow
        if self.tree is None:
            self.tree = LineageTreeWindow(owner, embedded=True)
            self.tree.monitor_button.clicked.connect(self.return_to_monitor)
            self.tree.installEventFilter(self)
            self._replace(self.lineage_widget, self.tree)
        else:
            self.tree.owner = owner
            self.tree.refresh_from_model()
        self._pending_tree_owner = None
        if owner is self.builder:
            owner._lineage_tree_window = self.tree

    def _snapshot_failed(self, generation, message):
        self._tasks.pop(generation, None)
        if self._closed or generation != self._generation:
            return
        self._pending_signature = None
        message = "Could not load completed frame: " + message
        if self.sync is not None:
            self.sync.show_frame_notice(message)
        self.failed.emit(message)
        self._start_queued_snapshot()

    def _start_queued_snapshot(self):
        latest, self._queued_snapshot = self._queued_snapshot, None
        if latest and not self._closed:
            self.set_snapshot(*latest)

    def _create_builder(self, settings_file):
        from ..editor.initial_state_tool import InitialStateBuilder

        display_settings = getattr(self.parent(), "settings", None)
        if display_settings is None:
            display_settings = QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")

        class MonitorEditor(InitialStateBuilder):
            _algorithm_managed = True

            # The two original synchronized editors own the GPU canvases. The
            # data owner must not create a third hidden renderer or read GT.
            def _dataset_display_settings(self):
                return display_settings

            def open_napari_adjuster(self):
                return None

            def _build_sequence_volume(self, store, first_volume):
                # The owner has no canvas. Each visible pane uses one decoded 3D frame.
                return None

            def _queue_annotation_views_refresh(self, source=None):
                if not getattr(self, "_algorithm_internal_load", False):
                    super()._queue_annotation_views_refresh(source)

            def _configure_annotation_source_for_dataset(self, _path):
                return None

            def _warm_gallery_playback_cache(self):
                return None

            def _prefetch_sequence_previews(self, *_args, **_kwargs):
                return None

            def _offer_initializer_recovery(self):
                self._recovery_prompt_handled = True

        settings = QtCore.QSettings(str(settings_file), QtCore.QSettings.IniFormat)
        builder = MonitorEditor(settings=settings, workspace_id="algorithm_live_" + uuid.uuid4().hex)
        builder._algorithm_running_locked = True
        builder._algorithm_review_frame = None
        builder._algorithm_save_callback = self.save_correction
        builder.open_lineage_tree = lambda: self._open_original_tree()
        builder.open_synced_review = lambda _count=2: self.open_sync()
        builder.resume_synced_review = self.open_sync
        builder._recovery_prompt_handled = True
        builder.hide()
        return builder

    def has_unsaved_correction(self):
        return bool(self._draft is not None and self.builder is not None
                    and self.builder._has_unsaved_initializer_changes())

    def preparing_draft_folders(self):
        return {Path(request['session_dir']) for task, request, _ in self._tasks.values()
                if request and request.get('session_dir') and isinstance(task, _SnapshotTask) and task.detailed}

    has_unsaved_review = has_unsaved_correction

    def _choose_snapshot_action(self, *, resume_frame=None):
        dialog = QtWidgets.QMessageBox(self._window or self.sync_widget)
        dialog.setWindowTitle("Unsaved correction")
        resuming = resume_frame is not None
        dialog.setText(f"Save your edits through frame {resume_frame} and continue from that CSV?"
                       if resuming else "Save this correction before changing views?")
        if resuming:
            dialog.setInformativeText("Discard uses the previously saved starting point. Keep editing leaves the run paused.")
        save = dialog.addButton("Save and continue" if resuming else "Save correction", QtWidgets.QMessageBox.AcceptRole)
        discard = dialog.addButton("Discard and continue" if resuming else "Discard changes", QtWidgets.QMessageBox.DestructiveRole)
        cancel = dialog.addButton("Keep editing", QtWidgets.QMessageBox.RejectRole)
        dialog.setEscapeButton(cancel)
        dialog.exec_()
        return "save" if dialog.clickedButton() is save else "discard" if dialog.clickedButton() is discard else "cancel"

    def prepare_for_snapshot_change(self):
        if not self.has_unsaved_correction():
            return True
        action = self._choose_snapshot_action()
        if action == "save":
            return bool(self.save_correction())
        if action != "discard":
            return False
        return self.discard_correction()

    def discard_correction(self):
        builder = self.builder
        revision = self._revision
        source = (revision[2] if revision and revision[:2] == (self._request["session_dir"], self._draft.request_id)
                  else builder._gallery_result_source or self._draft.draft)
        builder._algorithm_internal_load = True
        try:
            builder.load_gallery_result_cells_csv(source, allow_empty=True)
            builder._mark_initializer_saved(clear_recovery_draft=False)
            if self.sync is not None:
                self.sync.refresh_cells()
        finally:
            builder._algorithm_internal_load = False
        return True

    @staticmethod
    def _replace(slot, widget):
        layout = slot.layout()
        while layout.count():
            old = layout.takeAt(0).widget()
            if old is not None and old is not widget:
                old.hide()
                old.setParent(None)
                old.deleteLater()
        if widget.parentWidget() is not slot or widget.isWindow():
            widget.setParent(slot, QtCore.Qt.Widget)
        widget.setMinimumSize(0, 0)
        widget.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        layout.addWidget(widget)
        widget.show()

    def _close_views(self, *, keep_tree=False):
        self._disposing_views = True
        self._detail_signature = None
        self._overlay_timer.stop()
        for widget in tuple(self._fullscreen):
            if not (keep_tree and widget is self.tree):
                self._restore_fullscreen(widget)
        if self.sync is not None:
            self.sync.removeEventFilter(self)
            self.sync.close()
            self.sync = None
            if self.builder is not None:
                self.builder._synced_review_window = None
        if self.tree is not None and not keep_tree:
            self.tree.removeEventFilter(self)
            self.tree.close()
            self.tree = None
            if self.builder is not None:
                self.builder._lineage_tree_window = None
        self._disposing_views = False

    def _snapshot_ready(self, generation, payload):
        task_info = self._tasks.pop(generation, None)
        if self._closed or generation != self._generation or task_info is None:
            return
        _task, request, signature = task_info
        if isinstance(payload, _AcceptedFrames):
            self._install_accepted_frames(generation, signature, payload, request)
            return
        source, paths, index, volume, draft = payload
        try:
            if self.has_unsaved_correction():
                raise ValueError("The correction changed while a new view was loading. Save it before switching.")
            if self.builder is None:
                self.loading.emit("Opening Monitor editing controls…")
                if generation != self._generation:
                    return
                # Keep run settings inside its own output folder. A standalone
                # CSV preview can also be opened before a session exists.
                if draft:
                    settings_root = draft.folder
                else:
                    from ..runtime.assisted_run_controller import default_output_root, _require_external
                    session = next((parent for parent in Path(source).parents
                                    if run_path(parent, 'studio_session_input.json').is_file()), None)
                    panel = getattr(self.parent(), 'assisted_panel', None)
                    output = session or Path(panel.output_root.text() if panel else default_output_root())
                    settings_root = run_path(output, "view_settings") / uuid.uuid4().hex
                    _require_external(settings_root)
                    settings_root.mkdir(parents=True, exist_ok=False)
                self.builder = self._create_builder(settings_root / "monitor_view.ini")
            self.loading.emit("Preparing calibrated annotations…")
            if generation != self._generation:
                return
            self._signature = None
            self._close_views(keep_tree=True)
            builder = self.builder
            builder._algorithm_internal_load = True
            try:
                # Completed snapshots are immutable; a prior review revision
                # was saved separately before an approval advanced this run.
                builder._mark_initializer_saved(clear_recovery_draft=False)
                builder._close_approved = False
                if not builder.load_tiff_paths(paths, source_path=Path(signature[1]),
                        reset_voxel_calibration=True, prepared_first_volume=volume,
                        paths_prevalidated=True,
                        dataset_reference_hint=str((request or {}).get("dataset", ""))):
                    raise ValueError("The TIFF sequence could not be opened.")
            finally:
                builder._algorithm_internal_load = False
            if generation != self._generation:
                return
            self._request = self._draft = None
            builder._algorithm_review_frame = None
            self._read_annotations(generation, source, paths, index, draft, request, signature)
        except Exception as exc:
            self._snapshot_failed(generation, str(exc))

    def _read_annotations(self, generation, source, paths, index, draft, request, signature):
        task = _AnnotationTask(generation, source, paths, self.builder.z_display_scale(), index, draft)
        self._tasks[generation] = (task, request, signature)
        task.signals.ready.connect(self._annotations_ready)
        task.signals.failed.connect(self._snapshot_failed)
        QtCore.QThreadPool.globalInstance().start(task)

    def _install_accepted_frames(self, generation, signature, update, request):
        builder = self.builder
        try:
            if self.has_unsaved_correction():
                raise ValueError("Save the current correction before loading a new frame.")
            builder._algorithm_internal_load = True
            builder._validate_annotation_node_sources([update.table], retain=False)
            self.sync.store.extend_paths(update.paths, update.images)
            builder.volume_paths = update.paths
            builder._configure_sequence_controls()
            builder._install_gallery_result_tables([update.table], restoring=True)
            for pane in self.sync.panes:
                cache = pane.editor._gallery_ring_cache_by_index
                cache.clear()
                cache.update(update.rings)
            self._request, self._draft = request, update.draft
            builder._algorithm_review_frame = update.index if request else None
            builder._algorithm_review_history = bool(request and request.get("manual_pause"))
            builder.apply_algorithm_access()
            self.sync.apply_algorithm_access()
            builder.set_sequence_index(update.index)
            self._detail_signature = signature
        except Exception as exc:
            self._snapshot_failed(generation, str(exc))
            return
        finally:
            builder._algorithm_internal_load = False

        def displayed(error):
            if generation != self._generation or self._closed:
                return
            if error:
                self._signature = None
                self._snapshot_failed(generation, error)
                return
            self._index, self._frame = update.index, signature[2]
            self._overlay_signature = None
            self._sync_suspects()
            self._signature, self._pending_signature = signature, None
            self.loaded.emit(self._frame)
            self._apply_navigation()
            self._start_queued_snapshot()

        try:
            self._update_tree(builder)
            self.sync.show_accepted_frames(update.index, update.images, displayed)
        except Exception as exc:
            displayed(str(exc))

    def _annotations_ready(self, generation, table):
        task_info = self._tasks.pop(generation, None)
        if self._closed or generation != self._generation or task_info is None:
            return
        task, request, signature = task_info
        index, draft = task.index, task.draft
        builder = self.builder
        try:
            from ..editor.synced_review import SynchronizedReviewWindow
            builder._algorithm_internal_load = True
            try:
                # Reuse the rows parsed off the UI thread. Older annotations can
                # require a second geometry conversion after restoring their scale.
                restored = builder.restore_csv_voxel_size(table[0], rows=table[3])
                if restored and builder.z_display_scale() != task.z_scale:
                    self._read_annotations(generation, table[0], task.paths, index, draft, request, signature)
                    return
                builder._install_gallery_result_tables([table])
                builder.set_sequence_index(index)
                builder._algorithm_running_locked = self._locked
                builder._algorithm_review_frame = index if request else None
                builder._algorithm_review_history = bool(request and request.get("manual_pause"))
                self._request, self._draft = request, draft
                self._frame, self._index = int(signature[2]), index
                self.loading.emit("Building lineage tree…")
                if generation != self._generation:
                    return
                self._update_tree(builder)
                sync = SynchronizedReviewWindow(builder, 2, parent=self._detail_slot, embedded=True,
                                                progress=self.loading.emit)
                if generation != self._generation:
                    sync.close()
                    return
                self.sync = sync
                builder._synced_review_window = self.sync
                self._replace(self._detail_slot, self.sync)
                self.sync.installEventFilter(self)
            finally:
                builder._algorithm_internal_load = False
            builder.apply_algorithm_access()
            self.sync.apply_algorithm_access()
            self._detail_signature = signature
            self._signature, self._pending_signature = signature, None
            self._overlay_signature = None
            self._overlay_timer.start()
            self._sync_suspects()
            self.loaded.emit(self._frame)
            self._apply_navigation()
            self._start_queued_snapshot()
        except Exception as exc:
            self._snapshot_failed(generation, str(exc))

    def set_running_locked(self, locked):
        self._locked = bool(locked)
        if self.builder is None:
            return
        self.builder._algorithm_running_locked = self._locked
        self.builder.apply_algorithm_access()
        if self.sync is not None:
            self.sync.apply_algorithm_access()

    def _sync_suspects(self):
        if self.sync is None or self._closed:
            return
        from ..core.geometry import make_cell_rings
        issues = (self._request or {}).get("issues", [])
        ids = {str(value) for issue in issues for value in issue.get("cell_ids", [])}
        previous = {str(value) for issue in issues for value in issue.get("previous_cell_ids", [])}
        # No IDs means whole-frame review; never invent red labels for every cell.
        for pane in self.sync.panes:
            editor = getattr(pane, "editor", None)
            if editor is None or editor.napari_viewer is None:
                continue
            current = pane.frame_index
            selected_ids = ids if current == self._index else previous if current == self._index - 1 else set()
            suspects = [cell for cell in editor.cells
                        if {str(cell.name), str(cell.source_node_id)} & selected_ids]
            scale = tuple(editor._layer_scale())
            signature = (current, scale, tuple((cell.name, editor._gallery_ring_fingerprint(cell)) for cell in suspects))
            if getattr(pane, "_algorithm_suspect_signature", None) == signature:
                continue
            pane._algorithm_suspect_signature = signature
            name = "Algorithm uncertainty - inspect before continuing"
            if not suspects:
                editor._clear_napari_edit_layer(name)
                continue
            rings = [ring for cell in suspects for ring in make_cell_rings(
                cell, segments=48, rings_per_axis=1, layer_scale_zyx=scale)]
            layer = editor._replace_contour_layer(name, rings, [(1., .12, .16, 1.)] * len(rings), scale, opacity=1.)
            if layer is not None and hasattr(layer, "edge_width"):
                layer.edge_width = max(.6, editor._ellipsoid_line_width_value() * 2.5)

    def focus_issue(self, issue):
        if self.sync is None or self._index is None:
            self._open_navigation("issue", issue)
            return
        self.sync.show_range(max(0, self._index - 1))
        self._sync_suspects()
        ids = set(map(str, issue.get("cell_ids", [])))
        for index, cell in enumerate(self.builder._review_cells_by_index().get(self._index, [])):
            if {str(cell.name), str(cell.source_node_id)} & ids:
                if self.tree is not None and self._pending_tree_owner is None:
                    self.tree.focus_record(self._index, index)
                for pane in self.sync.panes:
                    if pane.frame_index == self._index:
                        pane.editor._select_existing_cell(index)
                        scale = pane.editor._layer_scale()
                        pane.viewer.camera.center = (cell.z * scale[0], cell.y * scale[1], cell.x * scale[2])
                break

    def _save_reviewed_prefix(self, cutoff=None):
        from hashlib import sha256

        builder, draft, sync = self.builder, self._draft, self.sync
        numbers = sync._frame_numbers_by_index
        indices = [i for i in sync.sequence_indices if builder._sequence_editable_cells_by_index.get(i)]
        if not indices:
            raise ValueError("The paused snapshot has no cells to start the next run.")
        first, last = numbers[indices[0]], numbers[indices[-1]]
        visible = [numbers[p.frame_index] for p in sync.panes if not p.isHidden() and p.frame_index in indices]
        if cutoff is None:
            cutoff, ok = QtWidgets.QInputDialog.getInt(self._window, "Save reviewed frames",
                "Last frame you verified. The new CSV includes the history through this frame. "
                "Run will compute the frames that follow.", max(visible, default=last), first, last)
            if not ok:
                return False
        elif cutoff != last:
            raise ValueError("The edited snapshot does not reach the last accepted frame. Reopen the paused frame.")
        selected = [i for i in indices if numbers[i] <= cutoff]
        if [numbers[i] for i in selected] != list(range(first, cutoff + 1)):
            raise ValueError("The reviewed range must contain cells in every frame through the selected starting frame.")
        # Keep full working revisions private when the human confirms an earlier
        # boundary. Subsequent edits and discards can still recover the later work.
        partial = cutoff < last
        from ..runtime.run_layout import dataset_file_tag
        stem = f"{first}~{cutoff}✅{dataset_file_tag(draft.dataset)}_{builder._multi_frame_save_timestamp()}"
        target = draft.folder / (stem + ".csv")
        suffix = 2
        while target.exists():
            target = draft.folder / f"{stem}_{suffix}.csv"
            suffix += 1
        # The generic export intentionally preserves unmatched source rows. A
        # restart boundary must prove each output row belongs to this prefix.
        fields, records = builder._merged_lineage_records(selected)
        from ..editor.initial_state_tool import infer_tiff_frame_number
        rows = [row for row, _, _ in records]
        frame_by_file = {row["file"]: infer_tiff_frame_number(Path(row["file"])) for row in rows}
        if set(frame_by_file.values()) != set(range(first, cutoff + 1)):
            raise ValueError("Could not match every saved observation to the reviewed frame range.")
        prefix_sources = builder._merged_lineage_expected_sources
        revision = target
        if partial:
            revision = draft.folder / ("working_" + uuid.uuid4().hex + ".csv")
            draft_fields, draft_records = builder._merged_lineage_records(working_copy=True)
            builder._persist_gt_csv_rows(revision, draft_fields, [r for r, _, _ in draft_records],
                                         expected=builder._merged_lineage_expected_sources)
        builder._persist_gt_csv_rows(target, fields, rows, expected=prefix_sources)
        digest = sha256(target.read_bytes()).hexdigest()
        self._revision = (self._request["session_dir"], draft.request_id, revision)
        builder._mark_initializer_saved(clear_recovery_draft=False)
        self.reviewed_prefix_saved.emit(str(target), cutoff, digest, str(draft.session))
        self.correction_saved.emit(str(target))
        sync.show_frame_notice(f"Saved through frame {cutoff}: {target.name}. Click Run in Monitor to continue.")
        return True

    def save_correction(self, *, cutoff=None):
        if self._locked or self._draft is None or self.builder is None:
            return False
        try:
            for pane in self.sync.panes if self.sync else []:
                editor = getattr(pane, "editor", None)
                if editor is not None:
                    editor._store_sequence_editable_cells()
            if self._request.get("manual_pause"):
                return self._save_reviewed_prefix(cutoff)
            target = self._draft.folder / ("correction_" + uuid.uuid4().hex + ".csv")
            saved = self.builder.export_merged_lineage_csv(target, adopt=True)
            self._revision = (self._request.get("session_dir"), self._draft.request_id, Path(saved))
            self.correction_saved_for_request.emit(str(saved), self._draft.request_id, str(self._draft.session))
            self.correction_saved.emit(str(saved))
            return True
        except Exception as exc:
            if self.sync is not None:
                self.sync.show_frame_notice("Correction was not saved: " + str(exc))
            self.failed.emit("Correction was not saved: " + str(exc))
            return False

    def _open_fullscreen(self, widget, slot):
        if widget is None:
            return
        if widget in self._fullscreen:
            widget.raise_()
            widget.activateWindow()
            return
        slot.layout().removeWidget(widget)
        self._fullscreen[widget] = slot
        widget.setParent(None, QtCore.Qt.Window)
        widget.setAttribute(QtCore.Qt.WA_DeleteOnClose, False)
        from ..ui.window_dock import WindowDock
        tree = widget is self.tree
        if tree:
            widget.monitor_button.show()
        widget._window_dock = WindowDock(widget, "GT Lineage Tree" if tree else "Synchronized Views",
            "point.3.connected.trianglepath.dotted" if tree else "rectangle.split.2x1")
        # Keep the detached tree on the same macOS desktop as Monitor. Native
        # full screen puts it in a separate Space and can hide the other windows.
        widget.showMaximized()

    def _restore_fullscreen(self, widget):
        slot = self._fullscreen.pop(widget, None)
        if slot is None:
            return
        dock = getattr(widget, "_window_dock", None)
        if dock is not None:
            widget.removeEventFilter(dock)
            dock.stop()
            dock.deleteLater()
            widget._window_dock = None
        widget.hide()
        if widget is self.tree:
            widget.monitor_button.hide()
        widget.setParent(slot, QtCore.Qt.Widget)
        widget.setWindowState(QtCore.Qt.WindowNoState)
        slot.layout().addWidget(widget)
        widget.show()

    def begin_review(self, request):
        if not request or self._locked:
            return
        self.set_snapshot(request["draft_csv"], request["input_dir"], request["frame"], request)
        if request.get("manual_pause"):
            self.open_sync()
        else:
            self._open_navigation("issue", next(iter(request.get("issues", [])), {}))

    def _open_navigation(self, action, *args):
        self._navigation = (action, args)
        self.open_sync()
        self._apply_navigation()

    def _apply_navigation(self):
        if self.sync is None or self._pending_signature is not None or not self._navigation:
            return
        action, args = self._navigation
        self._navigation = None
        if action == "record":
            self.sync.show_lineage_record(*args)
        elif action == "event":
            self.sync.show_lineage_event(*args)
        else:
            self.focus_issue(*args)

    def _open_original_tree(self):
        self.open_lineage()
        return self.tree

    def open_lineage(self):
        if self._pending_tree_owner is not None:
            self._update_tree(self._pending_tree_owner, force=True)
        if self.tree is not None and self.builder is not None and self._index is not None:
            cells = self.builder._review_cells_by_index().get(self._index, [])
            if cells:
                self.tree.focus_record(self._index, 0)
        self._open_fullscreen(self.tree, self.lineage_widget)

    def sync_is_open(self):
        return self._window is not None

    def close_sync(self):
        if self._window is not None:
            self._window.close()

    def return_to_monitor(self):
        if self.sync_is_open():
            self.close_sync()
        else:
            self._show_monitor()

    def open_sync(self):
        self._return_timer.stop()
        if self._window is not None:
            if self._window.isMinimized():
                self._window.showMaximized()
            self._window.raise_()
            self._window.activateWindow()
            return
        # This is a viewer workspace, not a glass dialog. Restyling a QDialog's
        # entire napari widget tree during its native close can stall the return.
        window = QtWidgets.QWidget(self.sync_widget.window(), QtCore.Qt.Window)
        window.setWindowTitle("Cell Universe Studio · Synchronized lineage review")
        window.setMinimumSize(760, 520)
        window.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self._window = window
        drop_target = getattr(self.parent(), "continuation_drop", None)
        if drop_target is not None:
            from .continuation_drop import ContinuationDrop
            window._csv_drop = ContinuationDrop(window, window)
            window._csv_drop.dropped.connect(drop_target.dropped)
            window._csv_drop.rejected.connect(drop_target.rejected)
        layout = QtWidgets.QVBoxLayout(window)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._detail_slot = _slot(window, "Waiting for a frame")
        status = self._detail_slot.findChild(QtWidgets.QLabel)
        status.setTextFormat(QtCore.Qt.PlainText)
        self.loading.connect(status.setText)
        self.failed.connect(status.setText)
        layout.addWidget(self._detail_slot)
        from ..ui.window_dock import WindowDock
        window._window_dock = WindowDock(window, "Synchronized Views", "rectangle.split.2x1")
        window.installEventFilter(self)
        window.setGeometry(self.sync_widget.screen().availableGeometry())
        window.showMaximized()
        self.fullscreen_changed.emit(True)
        if self._latest:
            self._generation += 1
            self._signature = self._pending_signature = None
            self._queued_snapshot = None
            self.set_snapshot(*self._latest)

    def prepare_for_detail_change(self):
        if self.sync is not None and not self.sync.prepare_for_close():
            return False
        return self.prepare_for_snapshot_change()

    def _leave_detail(self, *, shutting_down=False):
        if not shutting_down and not self.prepare_for_detail_change():
            return False
        self._generation += 1
        self._pending_signature = self._signature = None
        self._queued_snapshot = None
        if not shutting_down and self.builder is not None and self.builder.volume_paths:
            owner = self.lineage_source
            owner.volume_paths = list(self.builder.volume_paths)
            owner._gallery_csv_sources = list(self.builder._gallery_csv_sources)
            owner._sequence_editable_cells_by_index = dict(self.builder._sequence_editable_cells_by_index)
            if self.tree is not None:
                self.tree.owner = owner
            self._update_tree(owner)
        self._close_views(keep_tree=True)
        if self.builder is not None:
            self.builder._lineage_tree_window = None
            self.builder._close_approved = True
            self.builder.close()
            self.builder.deleteLater()
            self.builder = None
        self._draft = None
        self._navigation = None
        self._window = None
        self._detail_slot = None
        self.fullscreen_changed.emit(False)
        if self._latest and not shutting_down:
            self.set_snapshot(*self._latest)
        return True

    def _show_monitor(self):
        if self._closed or self._window is not None:
            return
        studio = self.sync_widget.window()
        if hasattr(studio, "open_page"):
            tabs = studio.open_page("monitor")
            if isinstance(tabs, QtWidgets.QTabWidget):
                tabs.setCurrentWidget(self.parent())
        if studio.isMinimized():
            studio.setWindowState(studio.windowState() & ~QtCore.Qt.WindowMinimized)
        studio.show()
        studio.raise_()
        studio.activateWindow()

    def eventFilter(self, watched, event):
        if self._window is not None and watched is self._window:
            if event.type() == QtCore.QEvent.Close:
                if not self._leave_detail():
                    event.ignore()
                    return True
                # The native close chooses another key window (often the tree).
                # Bring Studio forward once that close has completed.
                self._return_timer.start(0)
            elif event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Escape:
                watched.close()
                return True
        if (event.type() == QtCore.QEvent.Close and not self._disposing_views
                and watched in (self.tree, self.sync) and watched not in self._fullscreen):
            event.ignore()
            return True
        if watched in self._fullscreen and event.type() == QtCore.QEvent.Close:
            self._restore_fullscreen(watched)
            event.ignore()
            return True
        if (watched in self._fullscreen and event.type() == QtCore.QEvent.KeyPress
                and event.key() == QtCore.Qt.Key_Escape):
            self._restore_fullscreen(watched)
            return True
        return super().eventFilter(watched, event)

    def prepare_for_application_close(self):
        return self.builder is None or self.builder.prepare_for_application_close()

    def clear_session(self, *, return_to_monitor=False):
        self._return_timer.stop()
        self._latest = self._revision = self._navigation = None
        if self._window is not None:
            window = self._window
            self._leave_detail(shutting_down=True)
            window.close()
        if return_to_monitor:
            self._return_timer.start(0)
        self._generation += 1
        self._close_views()
        if self.builder is not None:
            self.builder.close()
            self.builder.deleteLater()
            self.builder = None
        self._pending_tree_owner = self._frame = self._index = None
        self._request = self._draft = self._pending_signature = self._signature = None
        self._queued_snapshot = self._overlay_signature = None
        self.lineage_source.volume_paths = []
        self.lineage_source._gallery_csv_sources = []
        self.lineage_source._sequence_editable_cells_by_index = {}
        if not self._closed:
            label = QtWidgets.QLabel("Lineage appears after a frame finishes", self.lineage_widget)
            label.setObjectName("StandbyPanel")
            label.setAlignment(QtCore.Qt.AlignCenter)
            self._replace(self.lineage_widget, label)

    def shutdown(self):
        self._closed = True
        self.clear_session()
