"""Original lineage and synchronized editors attached to a live algorithm run.

The algorithm owns accepted files. Only an independently copied pending frame
can be edited; saving emits a correction path and never resumes the worker.
"""
from __future__ import annotations

from pathlib import Path
import uuid

from PyQt5 import QtCore, QtWidgets


class _SnapshotSignals(QtCore.QObject):
    ready = QtCore.pyqtSignal(int, object)
    failed = QtCore.pyqtSignal(int, str)


class _SnapshotTask(QtCore.QRunnable):
    def __init__(self, generation, csv_path, input_dir, frame, request):
        super().__init__()
        self.generation = generation
        self.csv_path, self.input_dir = Path(csv_path), Path(input_dir)
        self.frame, self.request = int(frame), request
        self.signals = _SnapshotSignals()

    def run(self):
        try:
            from ..editor.algorithm_review import review_tiff_paths, prepare_review_draft
            from ..core.io import load_tif
            # A paused candidate is always copied before it becomes editable.
            draft = prepare_review_draft(self.request) if self.request else None
            source = draft.draft if draft else self.csv_path
            paths, index = review_tiff_paths(self.input_dir, self.frame)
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


class LiveMonitorViews(QtCore.QObject):
    correction_saved = QtCore.pyqtSignal(str)
    correction_saved_for_request = QtCore.pyqtSignal(str, str, str)
    failed = QtCore.pyqtSignal(str)
    loaded = QtCore.pyqtSignal(int)
    loading = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lineage_widget = _slot(parent, "Lineage appears after a frame finishes")
        self.sync_widget = _slot(parent, "Drop a saved lineage CSV here to continue automatically.\nYour saved frames appear before new frames are computed.")
        self.controls_widget = _slot(parent, "Frame tools appear with the result")
        self.builder = self.tree = self.sync = None
        self._generation = 0
        self._signature = None
        self._pending_signature = None
        self._locked = True
        self._request = None
        self._draft = None
        self._frame = None
        self._index = None
        self._closed = False
        self._tasks = {}
        self._fullscreen = {}
        self._disposing_views = False
        self._bound_editor = None
        self._overlay_timer = QtCore.QTimer(self)
        self._overlay_timer.setInterval(300)
        self._overlay_timer.timeout.connect(self._sync_suspects)
        self._overlay_signature = None

    def set_snapshot(self, csv_path, input_dir, frame, request=None):
        if self._closed or not csv_path or not input_dir:
            return
        request = dict(request) if request else None
        token = str(request.get("request_id", "")) if request else ""
        source = Path(csv_path).expanduser()
        try:
            from ..core.io import CellSequenceReader
            stamp = CellSequenceReader.signature(source)
        except OSError as exc:
            self.failed.emit(str(exc))
            return
        signature = (str(source), str(input_dir), int(frame), stamp, token)
        if signature == self._pending_signature:
            return
        if signature == self._signature:
            if self._pending_signature is not None:
                self._generation += 1
                self._pending_signature = None
            self.loaded.emit(int(frame))
            return
        # A polling refresh must not discard a human's unsaved correction.
        if (self._request and request and token == self._request.get("request_id")
                and self._draft is not None):
            return
        if not self.prepare_for_snapshot_change():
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
        task = _SnapshotTask(self._generation, source, input_dir, frame, request)
        self._tasks[self._generation] = (task, request, signature)
        task.signals.ready.connect(self._snapshot_ready)
        task.signals.failed.connect(self._snapshot_failed)
        QtCore.QThreadPool.globalInstance().start(task)

    def _snapshot_failed(self, generation, message):
        self._tasks.pop(generation, None)
        if self._closed or generation != self._generation:
            return
        self._pending_signature = None
        self.failed.emit("Could not load completed frame: " + message)

    def _create_builder(self, settings_file):
        from ..editor.initial_state_tool import InitialStateBuilder

        class MonitorEditor(InitialStateBuilder):
            _algorithm_managed = True

            # The two original synchronized editors own the GPU canvases. The
            # data owner must not create a third hidden renderer or read GT.
            def open_napari_adjuster(self):
                return None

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
        builder._algorithm_selection_callback = self._bind_controls
        builder._algorithm_expand_callback = lambda: self._open_fullscreen(self.sync, self.sync_widget)
        builder.open_lineage_tree = lambda: self._open_original_tree()
        builder.open_synced_review = lambda _count=2: self.open_sync()
        builder.resume_synced_review = self.open_sync
        builder._recovery_prompt_handled = True
        builder.hide()
        self._bind_controls(builder)
        return builder

    def _bind_controls(self, editor):
        """Show the selected pane's real controls, never a stale hidden owner."""
        if self._bound_editor is editor:
            editor.apply_algorithm_access()
            return
        previous = self._bound_editor
        layout = self.controls_widget.layout()
        while layout.count():
            old = layout.takeAt(0).widget()
            if old is None:
                continue
            if previous is not None and old is previous.control_panel:
                old.setParent(previous)
                old.hide()
            else:
                old.hide()
                old.setParent(None)
                old.deleteLater()
        self._bound_editor = editor
        panel = editor.control_panel
        panel.setParent(self.controls_widget)
        panel.setMinimumWidth(460)
        panel.setMaximumWidth(16777215)
        panel.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        self.controls_widget.setMinimumWidth(480)
        self.controls_widget.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        # One outer Monitor scroller owns the original sections.
        if not getattr(editor, "_algorithm_controls_unwrapped", False):
            contents = editor.controls_scroll.takeWidget()
            editor.controls_scroll.hide()
            panel.layout().addWidget(contents)
            contents.show()
            editor._algorithm_controls_unwrapped = True
        layout.addWidget(panel)
        panel.show()
        editor.control_panel_toggle_button.hide()
        editor.apply_algorithm_access()

    def has_unsaved_correction(self):
        return bool(self._draft is not None and self.builder is not None
                    and self.builder._has_unsaved_initializer_changes())

    has_unsaved_review = has_unsaved_correction

    def _choose_snapshot_action(self):
        dialog = QtWidgets.QMessageBox(self.controls_widget)
        dialog.setWindowTitle("Unsaved correction")
        dialog.setText("Save this correction before changing views?")
        save = dialog.addButton("Save correction", QtWidgets.QMessageBox.AcceptRole)
        discard = dialog.addButton("Discard changes", QtWidgets.QMessageBox.DestructiveRole)
        dialog.addButton("Keep editing", QtWidgets.QMessageBox.RejectRole)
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
        builder = self.builder
        source = builder._gallery_result_source or self._draft.draft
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
        widget.setParent(slot)
        widget.setWindowFlags(QtCore.Qt.Widget)
        widget.setMinimumSize(0, 0)
        widget.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        layout.addWidget(widget)
        widget.show()

    def _close_views(self):
        self._disposing_views = True
        self._overlay_timer.stop()
        if self._bound_editor is not None and self._bound_editor is not self.builder:
            panel = self._bound_editor.control_panel
            self.controls_widget.layout().removeWidget(panel)
            panel.setParent(self._bound_editor)
            panel.hide()
            self._bound_editor = None
        for widget in tuple(self._fullscreen):
            self._restore_fullscreen(widget)
        if self.sync is not None:
            self.sync.removeEventFilter(self)
            self.sync.close()
            self.sync = None
            if self.builder is not None:
                self.builder._synced_review_window = None
        if self.tree is not None:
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
        source, paths, index, volume, draft = payload
        try:
            if self.has_unsaved_correction():
                raise ValueError("The correction changed while a new view was loading. Save it before switching.")
            if self.builder is None:
                self.loading.emit("Opening Monitor editing controls…")
                # Preview settings live beside the external run, never in the
                # repository or a raw TIFF directory.
                if draft:
                    settings_root = draft.folder
                else:
                    from ..runtime.assisted_run_controller import default_output_root, _require_external
                    settings_root = Path(default_output_root()) / "view_settings" / uuid.uuid4().hex
                    _require_external(settings_root)
                    settings_root.mkdir(parents=True, exist_ok=False)
                self.builder = self._create_builder(settings_root / "monitor_view.ini")
            self.loading.emit("Preparing calibrated annotations…")
            self._signature = None
            self._close_views()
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
            self._request = self._draft = None
            builder._algorithm_review_frame = None
            task = _AnnotationTask(generation, source, paths, builder.z_display_scale(), index, draft)
            self._tasks[generation] = (task, request, signature)
            task.signals.ready.connect(self._annotations_ready)
            task.signals.failed.connect(self._snapshot_failed)
            QtCore.QThreadPool.globalInstance().start(task)
        except Exception as exc:
            self._snapshot_failed(generation, str(exc))

    def _annotations_ready(self, generation, table):
        task_info = self._tasks.pop(generation, None)
        if self._closed or generation != self._generation or task_info is None:
            return
        task, request, signature = task_info
        index, draft = task.index, task.draft
        builder = self.builder
        try:
            from ..editor.synced_review import SynchronizedReviewWindow
            from ..editor.lineage_tree import LineageTreeWindow
            builder._algorithm_internal_load = True
            try:
                builder._install_gallery_result_tables([table])
                builder.set_sequence_index(index)
                builder._algorithm_running_locked = self._locked
                builder._algorithm_review_frame = index if request else None
                self._request, self._draft = request, draft
                self._frame, self._index = int(signature[2]), index
                self.loading.emit("Building lineage tree…")
                self.tree = LineageTreeWindow(builder, embedded=True)
                builder._lineage_tree_window = self.tree
                self._replace(self.lineage_widget, self.tree)
                self.sync = SynchronizedReviewWindow(builder, 2, embedded=True, progress=self.loading.emit)
                builder._synced_review_window = self.sync
                self._replace(self.sync_widget, self.sync)
                self.tree.installEventFilter(self)
                self.sync.installEventFilter(self)
            finally:
                builder._algorithm_internal_load = False
            builder.apply_algorithm_access()
            self.sync.apply_algorithm_access()
            target_pane = next((p for p in self.sync.panes if p.frame_index == index), self.sync.panes[-1])
            self._bind_controls(target_pane.editor)
            self._signature, self._pending_signature = signature, None
            self._overlay_signature = None
            self._overlay_timer.start()
            self._sync_suspects()
            self.loaded.emit(self._frame)
        except Exception as exc:
            self._pending_signature = None
            self.failed.emit("Could not open original review views: " + str(exc))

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
            return
        self.sync.show_range(max(0, self._index - 1))
        self._sync_suspects()
        ids = set(map(str, issue.get("cell_ids", [])))
        for index, cell in enumerate(self.builder._review_cells_by_index().get(self._index, [])):
            if {str(cell.name), str(cell.source_node_id)} & ids:
                self.tree.focus_record(self._index, index)
                for pane in self.sync.panes:
                    if pane.frame_index == self._index:
                        pane.editor._select_existing_cell(index)
                        scale = pane.editor._layer_scale()
                        pane.viewer.camera.center = (cell.z * scale[0], cell.y * scale[1], cell.x * scale[2])
                break

    def save_correction(self):
        if self._locked or self._draft is None or self.builder is None:
            return False
        try:
            for pane in self.sync.panes if self.sync else []:
                editor = getattr(pane, "editor", None)
                if editor is not None:
                    editor._store_sequence_editable_cells()
            target = self._draft.folder / ("correction_" + uuid.uuid4().hex + ".csv")
            saved = self.builder.export_merged_lineage_csv(target, adopt=True)
            self.correction_saved_for_request.emit(str(saved), self._draft.request_id, str(self._draft.session))
            self.correction_saved.emit(str(saved))
            return True
        except Exception as exc:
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
        widget._window_dock = WindowDock(widget, "GT Lineage Tree" if tree else "Synchronized Views",
            "point.3.connected.trianglepath.dotted" if tree else "rectangle.split.2x1")
        widget.showFullScreen()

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
        widget.showNormal()
        widget.setParent(slot, QtCore.Qt.Widget)
        slot.layout().addWidget(widget)
        widget.show()

    def begin_review(self, request):
        if not request or self._locked:
            return
        if self._request and self._request.get("request_id") == request.get("request_id"):
            self.focus_issue(next(iter(request.get("issues", [])), {}))
            if self.sync is not None:
                for pane in self.sync.panes:
                    if pane.frame_index == self._index:
                        pane.editor.set_control_panel_visible(True)
            return
        self.set_snapshot(request.get("draft_csv"), request.get("input_dir"), request["frame"], request)

    def _open_original_tree(self):
        self.open_lineage()
        return self.tree

    def open_lineage(self):
        if self.tree is not None and self.builder is not None and self._index is not None:
            cells = self.builder._review_cells_by_index().get(self._index, [])
            if cells:
                self.tree.focus_record(self._index, 0)
        self._open_fullscreen(self.tree, self.lineage_widget)

    def open_sync(self):
        if self.sync is not None and self._index is not None:
            self.sync.show_range(max(0, self._index - 1))
        self._open_fullscreen(self.sync, self.sync_widget)

    def eventFilter(self, watched, event):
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

    def shutdown(self):
        self._closed = True
        self._generation += 1
        self._overlay_timer.stop()
        self._close_views()
        if self.builder is not None:
            self.builder.close()
            self.builder.deleteLater()
            self.builder = None
