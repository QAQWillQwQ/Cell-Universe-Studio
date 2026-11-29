"""Independent lineage creation and editable, recoverable TIFF review workspace."""
from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime
import copy
import json
from pathlib import Path
import time
import uuid

from PyQt5 import QtCore, QtWidgets

from .auto_lineage_dialog import AutoLineageDialog, _values
from ..editor.initial_state_tool import InitialStateBuilder


def _save_json(path, value):
    """Keep the previous valid checkpoint until the new JSON is committed."""
    path = Path(path)
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = QtCore.QSaveFile(str(path))
    if not writer.open(QtCore.QIODevice.WriteOnly):
        raise OSError(writer.errorString())
    if writer.write(encoded) != len(encoded) or not writer.commit():
        writer.cancelWriting()
        raise OSError(writer.errorString())


def _proposal_options_from_report(report):
    """Resume the recorded engine, including reviews made before this update."""
    options = dict(report["parameters"])
    options["scale_zyx"] = tuple(options["scale_zyx"])
    if report.get("summary", {}).get("algorithm_id") == "fixed_geometry_main_v1":
        from .fixed_geometry_lineage import FixedLineageOptions
        return FixedLineageOptions(**options)
    from .auto_lineage import LineageOptions
    return LineageOptions(**options)


class LineageWorkspaceEditor(InitialStateBuilder):
    """The normal 3D editor, with an isolated namespace and immediate recovery."""
    recoveryStatus = QtCore.pyqtSignal(bool, str)
    workspaceChanged = QtCore.pyqtSignal()
    supports_review_center_drag = True

    def __init__(self, *args, **kwargs):
        self._lineage_ready = False
        self.private_root = None
        super().__init__(*args, **kwargs)
        # The page offers one combined session recovery, not two competing prompts.
        self._recovery_prompt_handled = True
        self._lineage_ready = True

    def _mark_initializer_dirty(self, *, immediate=False, _source=None):
        # Synchronous after each accepted geometry/link edit, including live
        # drag updates. No two-second debounce window in this workspace.
        self._close_approved = False
        super()._mark_initializer_dirty(immediate=True, _source=_source)

    def _flush_initializer_recovery_draft(self, *, force=False):
        previous = getattr(self, "_last_recovery_draft_fingerprint", "")
        result = super()._flush_initializer_recovery_draft(force=force)
        if not self._lineage_ready or self._recovery_restore_in_progress:
            return result
        if self._recovery_write_error_fingerprint:
            # The legacy writer suppresses repeat error logs. Keep this edit
            # pending and retry instead of treating a failed write as saved.
            self._last_recovery_draft_fingerprint = previous
            self._initializer_dirty_pending = True
            self._recovery_autosave_timer.start(1000)
            self.recoveryStatus.emit(False, "Recovery write failed. Edits remain in memory; check disk space and save a CSV now.")
        else:
            self.recoveryStatus.emit(True, "Recovery checkpoint saved after the latest accepted edit")
            self.workspaceChanged.emit()
        return result

    def _mark_initializer_saved(self, *, clear_recovery_draft=False, _source=None):
        super()._mark_initializer_saved(clear_recovery_draft=clear_recovery_draft, _source=_source)
        if self._lineage_ready:
            self.workspaceChanged.emit()

    def _confirm_workspace_replacement(self, **kwargs):
        dirty = self._has_unsaved_initializer_changes()
        allowed = super()._confirm_workspace_replacement(**kwargs)
        if allowed and dirty:
            self.archive_current_draft()
        return allowed

    def archive_current_draft(self):
        source = self._initializer_recovery_path()
        if source.is_file():
            payload = json.loads(source.read_text(encoding="utf-8"))
            if self._recovery_change_summary(payload):
                _save_json(source.with_name(source.stem + "_history_" + uuid.uuid4().hex[:12] + ".json"), payload)

    def _gt_path_read_only(self, path):
        private = self.private_root is not None and Path(path).resolve().is_relative_to(self.private_root.resolve())
        return private or super()._gt_path_read_only(path)

    def _read_only_gt_sources(self, frame_source=None):
        protected = set(super()._read_only_gt_sources(frame_source))
        sources = (frame_source,) if frame_source is not None else self._gallery_csv_sources
        protected.update(path for path in sources if self._gt_path_read_only(path))
        return tuple(protected)

    def _rgba_for_cell(self, cell, *, alpha):
        # Unmatched candidate observations have their own root colors too;
        # this does not falsely mark them as confirmed biological links.
        color = cell.lineage_color_rgb
        if color is not None and len(color) == 3:
            return (*color, alpha)
        return super()._rgba_for_cell(cell, alpha=alpha)

    def prepare_for_application_close(self):
        self._flush_initializer_recovery_draft(force=True)
        if self._recovery_write_error_fingerprint:
            QtWidgets.QMessageBox.warning(self, "Latest edits are not recoverable yet",
                "Recovery could not be written. Fix the storage problem or save the edited CSV before closing. This workspace stays open.")
            return False
        return super().prepare_for_application_close()

    def move_review_center(self, frame, index, center_zyx, begin=False):
        """Move the shared cell, not a temporary copy in a review pane."""
        import numpy as np
        self._store_sequence_editable_cells()
        cells = self._sequence_editable_cells_by_index.get(frame, ())
        center = np.asarray(center_zyx, dtype=float)
        if not 0 <= index < len(cells) or center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Select an existing ellipsoid with a finite 3D position")
        center = np.clip(center, 0, np.asarray(self._sequence_store.shape) - 1)
        if begin:
            self._lineage_repair_undo_stack.append({"frame_only": frame, "cells": copy.deepcopy(cells),
                "selected": index, "deleted": set(self._gallery_deleted_source_rows)})
            del self._lineage_repair_undo_stack[:-12]
        cell = cells[index]
        cell.z, cell.y, cell.x = map(float, center)
        # Write before repainting: a renderer failure cannot lose this edit.
        self._mark_initializer_dirty(immediate=True)
        self._refresh_synced_lineage_state()


class _BuildFlow(AutoLineageDialog):
    """Reuse the tested generator without exposing its old multi-tab wizard."""
    jobFinished = QtCore.pyqtSignal()
    jobFailed = QtCore.pyqtSignal(str)

    def _job_finished(self):
        super()._job_finished()
        self.jobFinished.emit()

    def _failed(self, message):
        self.status.setText("Lineage generation stopped")
        self._append_log(message)
        self.jobFailed.emit(message)


class _BuildProgress(QtWidgets.QDialog):
    """One modal surface for real progress, cancellation and elapsed time."""
    def __init__(self, flow, parent):
        super().__init__(parent)
        self.flow = flow
        self.finished_ok = False
        self.setWindowTitle("Generate Lineage")
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.resize(720, 520)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        title = QtWidgets.QLabel("Building lineage")
        title.setObjectName("AutoDetectDialogTitle")
        layout.addWidget(title)
        flow.status.setWordWrap(True)
        layout.addWidget(flow.status)
        layout.addWidget(flow.indicator)
        flow.log.setMaximumHeight(16777215)
        layout.addWidget(flow.log, 1)
        footer = QtWidgets.QHBoxLayout()
        self.elapsed = QtWidgets.QLabel("Elapsed: 0.0 s")
        footer.addWidget(self.elapsed)
        footer.addStretch()
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        footer.addWidget(self.cancel_button)
        layout.addLayout(footer)
        self.started = time.monotonic()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(lambda: self.elapsed.setText(f"Elapsed: {time.monotonic()-self.started:.1f} s"))
        self.timer.start(100)

    def reject(self):
        if not self.finished_ok:
            self.parent().cancel_generation()
            self.cancel_button.setEnabled(False)
            self.flow.status.setText("Cancelling safely...")
            return
        super().reject()

    def closeEvent(self, event):
        if not self.finished_ok:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)

    def finish(self):
        self.finished_ok = True
        self.timer.stop()
        self.accept()


class LineageCreatorPage(QtWidgets.QWidget):
    """Setup and full-size Napari editing share one persistent main-page tab."""

    def __init__(self, *, settings, workspace_id="main", initializer=None, parent=None):
        super().__init__(parent)
        self.initializer = initializer
        self._suspend = True
        self._recovery_offered = False
        self._baseline = self._report = None
        self._session = None
        self._flow = None
        self._checkpoint_error = ""
        self._settings = settings
        self._selection = None
        self._matches = ()
        self._building = False
        self._cancelled = False
        self._next_job = None
        self._progress_dialog = None
        self._editor = None
        self._workspace_id = InitialStateBuilder.normalized_workspace_id(workspace_id + "_lineage_creator")
        self._draft_path = InitialStateBuilder.recovery_path_for_workspace(self._workspace_id)
        self._root = self._draft_path.parent / ("lineage_creator_" + self._workspace_id)
        self._manifest = self._root / "session.json"
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 12)
        self.stack = QtWidgets.QStackedWidget()
        self.setup_host = QtWidgets.QWidget()
        self.setup_layout = QtWidgets.QVBoxLayout(self.setup_host)
        self.setup_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        canvas = QtWidgets.QWidget()
        center = QtWidgets.QVBoxLayout(canvas)
        center.setContentsMargins(16, 22, 16, 22)
        center.addStretch(1)
        self.card = QtWidgets.QFrame()
        self.card.setObjectName("LineageWorkflowCard")
        self.card.setMaximumWidth(960)
        card = QtWidgets.QVBoxLayout(self.card)
        card.setContentsMargins(32, 28, 32, 28)
        card.setSpacing(16)
        title = QtWidgets.QLabel("Lineage Creator")
        title.setStyleSheet("font-size:28px; font-weight:700; background:transparent;")
        card.addWidget(title)
        subtitle = QtWidgets.QLabel("Keep your checked 3D shapes. Build the missing lineage, then review it in two linked 3D views.")
        subtitle.setObjectName("MutedLabel")
        subtitle.setWordWrap(True)
        card.addWidget(subtitle)
        steps = QtWidgets.QLabel("1  Choose CSVs    →    2  Generate    →    3  Review & save")
        steps.setWordWrap(True)
        steps.setContentsMargins(0, 6, 0, 10)
        card.addWidget(steps)
        self.choose_button = QtWidgets.QPushButton("Choose Files to Build Lineage")
        self.choose_button.setMinimumHeight(44)
        self.choose_button.clicked.connect(self.choose_files)
        card.addWidget(self.choose_button)
        self.selection_hint = QtWidgets.QLabel("Select the existing lineage CSV and all following single-frame or multi-frame GT CSVs together.")
        self.selection_hint.setWordWrap(True)
        self.selection_hint.setObjectName("MutedLabel")
        card.addWidget(self.selection_hint)
        self.method_hint = QtWidgets.QLabel(
            "Centers, shapes and checked connections stay fixed. New connections need your review. "
            "Marked abnormal object labels can also follow matched observations, including unlabeled rows in the earlier frames. "
            "Source CSVs stay unchanged.")
        self.method_hint.setWordWrap(True)
        self.method_hint.setObjectName("MutedLabel")
        card.addWidget(self.method_hint)
        self.file_list = QtWidgets.QTreeWidget()
        self.file_list.setHeaderLabels(("Frames", "GT CSV file"))
        self.file_list.setRootIsDecorated(False)
        self.file_list.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.file_list.setMinimumHeight(72)
        self.file_list.setMaximumHeight(190)
        self.file_list.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.file_list.header().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.file_list.hide()
        card.addWidget(self.file_list)
        self.selection_summary = QtWidgets.QLabel()
        self.selection_summary.setWordWrap(True)
        self.selection_summary.hide()
        card.addWidget(self.selection_summary)
        self.confirm_prefix = QtWidgets.QCheckBox()
        self.confirm_prefix.setToolTip("Use this only after checking the existing lineage. It does not mark new predictions as reviewed or change any source CSV.")
        self.confirm_prefix.toggled.connect(self._confirm_prefix_changed)
        self.confirm_prefix.hide()
        card.addWidget(self.confirm_prefix)
        self.dataset_label = QtWidgets.QLabel()
        self.dataset_label.setWordWrap(True)
        self.dataset_label.setObjectName("MutedLabel")
        self.dataset_label.hide()
        card.addWidget(self.dataset_label)
        self.locate_button = QtWidgets.QPushButton("Locate matching TIFF folder...")
        self.locate_button.clicked.connect(self.locate_tiffs)
        self.locate_button.hide()
        card.addWidget(self.locate_button)
        self.advanced_button = QtWidgets.QToolButton()
        self.advanced_button.setText("Image evidence and solver settings")
        self.advanced_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.advanced_button.setCheckable(True)
        self.advanced_button.setArrowType(QtCore.Qt.RightArrow)
        self.advanced_button.toggled.connect(self._toggle_parameters)
        card.addWidget(self.advanced_button, 0, QtCore.Qt.AlignLeft)
        self.parameters_host = QtWidgets.QWidget()
        self.parameters_layout = QtWidgets.QVBoxLayout(self.parameters_host)
        self.parameters_layout.setContentsMargins(0, 0, 0, 0)
        self.parameters_host.hide()
        card.addWidget(self.parameters_host)
        action_row = QtWidgets.QHBoxLayout()
        self.ready_hint = QtWidgets.QLabel("Choose your GT CSVs to begin.")
        self.ready_hint.setWordWrap(True)
        action_row.addWidget(self.ready_hint, 1)
        self.generate_button = QtWidgets.QPushButton("Generate Lineage")
        self.generate_button.setMinimumHeight(44)
        self.generate_button.setEnabled(False)
        self.generate_button.clicked.connect(self.generate_lineage)
        action_row.addWidget(self.generate_button)
        card.addLayout(action_row)
        self.restore_button = QtWidgets.QPushButton("Resume unfinished review")
        self.restore_button.clicked.connect(self.resume_review)
        self.restore_button.hide()
        card.addWidget(self.restore_button)
        card_row = QtWidgets.QHBoxLayout()
        card_row.addStretch()
        card_row.addWidget(self.card, 1)
        card_row.addStretch()
        center.addLayout(card_row)
        center.addStretch(2)
        scroll.setWidget(canvas)
        self.setup_layout.addWidget(scroll)
        self.stack.addWidget(self.setup_host)
        edit_host = QtWidgets.QWidget()
        edit_layout = QtWidgets.QVBoxLayout(edit_host)
        edit_layout.setContentsMargins(0, 0, 0, 0)
        review_row = QtWidgets.QHBoxLayout()
        self.pairs = QtWidgets.QComboBox()
        self.pairs.setMinimumWidth(150)
        self.pairs.currentIndexChanged.connect(self._pair_changed)
        # Pair navigation remains in the existing 2 Sync timeline. Keep only
        # its state here, rather than duplicating six navigation buttons.
        self.pairs.setParent(self)
        self.pairs.hide()
        self.setup_button = QtWidgets.QPushButton("Back to files")
        self.setup_button.clicked.connect(lambda: self.show_mode(0))
        self.review_summary = QtWidgets.QLabel("Proposed lineage. Check each adjacent frame before saving.")
        self.review_summary.setWordWrap(True)
        self.two_views = QtWidgets.QPushButton("Return to 2 Sync Window")
        self.two_views.clicked.connect(lambda: self.open_pair_review())
        self.save_button = QtWidgets.QPushButton("Save Lineage...")
        self.save_button.clicked.connect(lambda: self.editor.show_save_confirmation(parent=self))
        review_row.addWidget(self.setup_button)
        review_row.addWidget(self.review_summary, 1)
        review_row.addWidget(self.two_views)
        review_row.addWidget(self.save_button)
        edit_layout.addLayout(review_row)
        self._edit_layout = edit_layout
        self.stack.addWidget(edit_host)
        layout.addWidget(self.stack, 1)
        self.recovery_label = QtWidgets.QLabel()
        self.recovery_label.setWordWrap(True)
        self.recovery_label.hide()
        layout.addWidget(self.recovery_label)
        from ..ui.theme import theme_notifier
        notifier = theme_notifier()
        if notifier is not None:
            notifier.changed.connect(self._style_workflow)
        self._style_workflow()
        self._suspend = False

    def _ensure_workspace(self):
        if self._editor is not None:
            return
        from ..ui.loading_indicators import page_loading
        with page_loading(self, "Preparing lineage tools…"):
            editor = LineageWorkspaceEditor(settings=self._settings, workspace_id=self._workspace_id)
            editor.private_root = self._root
            editor.newViewerRequested.connect(lambda: editor.open_synced_review(2))
            editor.lineageCreatorRequested.connect(lambda: self.show_mode(0))
            editor.recoveryStatus.connect(self._recovery_status)
            editor.workspaceChanged.connect(self._checkpoint)
            editor.sequence_slider.valueChanged.connect(self._checkpoint)
            self._edit_layout.addWidget(editor, 1)
            self._editor = editor
            self._make_flow()

    @property
    def editor(self):
        self._ensure_workspace()
        return self._editor

    @property
    def flow(self):
        self._ensure_workspace()
        return self._flow

    def close_editor(self):
        if self._editor is not None:
            self._editor.close()

    def _recovery_status(self, success, message):
        self.recovery_label.setText(message)
        self.recovery_label.setVisible(not success or self.stack.currentIndex() == 1)
        self.recovery_label.setProperty("themeTextRole", "" if success else "warning")
        self.recovery_label.style().unpolish(self.recovery_label)
        self.recovery_label.style().polish(self.recovery_label)

    def _make_flow(self):
        if self._flow is not None:
            if self._flow.running:
                raise RuntimeError("Wait for the current lineage job, or cancel it before changing datasets")
            if hasattr(self, "_parameters"):
                self.parameters_layout.removeWidget(self._parameters)
                self._parameters.deleteLater()
            self._flow.deleteLater()
        self._flow = _BuildFlow(self.editor, parent=self.setup_host, embedded=True)
        self._flow.hide()
        self._parameters = self._flow.tabs.widget(1)
        self._flow.tabs.removeTab(1)
        self._parameters.setMinimumHeight(240)
        self._parameters.setMaximumHeight(360)
        self.parameters_layout.addWidget(self._parameters)
        # Removing a page from QTabWidget leaves it explicitly hidden. The
        # outer host owns expansion now; its child must be shown to render.
        self._parameters.show()
        self._flow.candidateReady.connect(self.accept_candidate)
        self._flow.pairRequested.connect(self.show_pair)
        self._flow.saveRequested.connect(lambda: self.editor.show_save_confirmation(parent=self))
        self._flow.stateChanged.connect(self._checkpoint)
        self._flow.jobFinished.connect(self._job_finished)
        self._flow.jobFailed.connect(self._job_failed)

    def _style_workflow(self, *_args):
        from ..ui.theme import current_theme
        theme = current_theme()
        self.card.setStyleSheet(f"QFrame#LineageWorkflowCard {{ background:{theme.panel}; "
            f"border:1px solid {theme.border}; border-radius:14px; }}")
        self.generate_button.setStyleSheet(f"QPushButton {{ background:#087f8c; color:white; "
            f"font-weight:600; padding:10px 24px; border-radius:7px; }} "
            f"QPushButton:disabled {{ background:{theme.button}; color:{theme.faint}; }} "
            "QPushButton:hover:enabled { background:#0994a3; }")

    def _toggle_parameters(self, opened):
        if opened and self._flow is None:
            self._ensure_workspace()
        self.parameters_host.setVisible(opened)
        self.advanced_button.setArrowType(QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow)

    def choose_files(self):
        from ..runtime.file_dialog_history import choose_open_files
        paths = choose_open_files(self, "Choose Files to Build Lineage", "lineage_creator_csvs",
                                  self._editor.output_dir.text() if self._editor is not None else "", "GT CSV (*.csv)")
        if paths:
            self.select_files(paths)

    def select_files(self, paths):
        """CSV selection is the first step; no TIFF viewer is required."""
        if not self._can_replace():
            return
        from .lineage_selection import inspect_csv_selection
        self._selection = None
        self._matches = ()
        self.file_list.clear()
        self.file_list.hide()
        self.selection_summary.show()
        self.selection_summary.setText("Checking frame coverage and existing lineage...")
        with QtCore.QSignalBlocker(self.confirm_prefix):
            self.confirm_prefix.setChecked(False)
        self.confirm_prefix.hide()
        self.dataset_label.hide()
        self.locate_button.hide()
        self.ready_hint.setText("Checking selected CSVs...")
        self.choose_button.setEnabled(False)
        self.generate_button.setEnabled(False)
        self.flow._start_job(lambda _job: inspect_csv_selection(paths), self._selection_ready)

    def _selection_ready(self, selection):
        from .lineage_selection import resolve_tiffs
        self._selection = selection
        self.file_list.clear()
        for path in selection.paths:
            frames = selection.frames_by_source[path]
            span = str(frames[0]) if len(frames) == 1 else f"{frames[0]}–{frames[-1]}"
            item = QtWidgets.QTreeWidgetItem((span, path.name))
            item.setToolTip(1, str(path))
            self.file_list.addTopLevelItem(item)
        self.file_list.setFixedHeight(min(190, max(72,
            self.file_list.header().sizeHint().height() + 26 * len(selection.paths) + 8)))
        self.file_list.show()
        self.selection_summary.show()
        extension = (f"Infer connections from f{selection.anchor_frame} → f{selection.anchor_frame + 1}, "
            f"through f{selection.frames[-1]}." if selection.anchor_frame < selection.frames[-1]
            else "No later unlinked frames selected.")
        prefix_text = (f"Existing lineage found through f{selection.anchor_frame}." if selection.anchor_confirmation_required
                       else f"Preserve trusted lineage through f{selection.anchor_frame}.")
        self.selection_summary.setText(f"{selection.dataset_name} · {len(selection.frames)} frames · {len(selection.paths)} files\n"
            f"{prefix_text} {extension}")
        if selection.warnings:
            self.selection_summary.setText(self.selection_summary.text() + "\n" + "\n".join(selection.warnings))
        self.confirm_prefix.setText(f"I checked the lineage through f{selection.anchor_frame}. Keep these connections.")
        self.confirm_prefix.setVisible(selection.anchor_confirmation_required)
        source = self.initializer() if callable(self.initializer) else self.initializer
        try:
            self._matches = resolve_tiffs(selection, self._settings, known_editors=(source, self.editor))
        except (OSError, ValueError, RuntimeError) as exc:
            self._matches = ()
            self.flow._append_log("Automatic image matching: " + str(exc))
        self._show_dataset_match()
        self._update_actions()

    def _confirm_prefix_changed(self, checked):
        if self._selection is not None and self._selection.anchor_confirmation_required:
            self._selection = replace(self._selection, trusted_prefix_confirmed=bool(checked))
        self._update_actions()

    def _show_dataset_match(self):
        self.dataset_label.show()
        self.locate_button.setVisible(len(self._matches) != 1)
        if len(self._matches) == 1:
            match = self._matches[0]
            self.dataset_label.setText(f"3D image data: {match.title}\n{match.source_path}")
            self.dataset_label.setToolTip(match.reason)
        elif self._matches:
            self.dataset_label.setText("Several image sequences match these CSVs. Choose the correct TIFF folder before generating.")
        else:
            self.dataset_label.setText("The original image data was not found in saved datasets. Locate its TIFF folder once to continue.")

    def locate_tiffs(self):
        if self._selection is None or not self._can_replace():
            return
        from ..runtime.file_dialog_history import choose_directory
        from ..datasets.dataset_ground_truth import direct_tiff_files
        from ..editor.initial_state_tool import infer_tiff_frame_number, natural_tiff_sort_key
        from .lineage_selection import TiffMatch
        folder = choose_directory(self, "Choose the original TIFF folder for " + self._selection.dataset_name,
                                  "lineage_creator_tiffs")
        if not folder:
            return
        paths = tuple(sorted(direct_tiff_files(Path(folder)), key=natural_tiff_sort_key))
        missing = sorted(set(self._selection.frames) - {infer_tiff_frame_number(path) for path in paths})
        if not paths or missing:
            QtWidgets.QMessageBox.warning(self, "TIFF frames are missing", "This folder does not contain all selected frames. Missing: " + ", ".join(map(str, missing)))
            return
        self._matches = (TiffMatch(paths, Path(folder), Path(folder).name, "Chosen for these CSVs"),)
        self._show_dataset_match()
        self._update_actions()

    def _update_actions(self):
        busy = self._building or (self._flow is not None and self._flow.running)
        self.choose_button.setEnabled(not busy)
        self.advanced_button.setEnabled(not busy)
        self.locate_button.setEnabled(not busy)
        self.confirm_prefix.setEnabled(not busy)
        valid = (self._selection is not None and not self._selection.gaps and len(self._matches) == 1
                 and self._selection.anchor_frame < self._selection.frames[-1]
                 and (not self._selection.anchor_confirmation_required or self._selection.trusted_prefix_confirmed))
        self.generate_button.setEnabled(bool(valid and not busy))
        if busy:
            return
        if self._selection is None:
            return
        if self._selection.gaps:
            self.ready_hint.setText("Missing GT frames: " + ", ".join(map(str, self._selection.gaps)) + ". Select a complete sequence to continue.")
        elif self._selection.anchor_frame == self._selection.frames[-1]:
            self.ready_hint.setText("Existing lineage already covers every selected frame. Include later GT CSVs to build new connections.")
        elif self._selection.anchor_confirmation_required and not self._selection.trusted_prefix_confirmed:
            self.ready_hint.setText("Confirm which existing lineage you have checked before continuing.")
        elif len(self._matches) != 1:
            self.ready_hint.setText("Choose the matching image data to continue.")
        else:
            self.ready_hint.setText("Continuous frames and matching images found. Ready to connect cells.")

    def generate_lineage(self):
        if (self._building or self._selection is None or self.flow.running or self._selection.gaps
                or len(self._matches) != 1 or self._selection.anchor_frame == self._selection.frames[-1]):
            return
        if self._selection.anchor_confirmation_required and not self._selection.trusted_prefix_confirmed:
            return
        if self.editor._has_unsaved_initializer_changes():
            QtWidgets.QMessageBox.information(self, "Save your review first", "Save the current edited lineage before generating another result.")
            return
        self._building = True
        self._cancelled = False
        self._checkpoint_blocked = True
        self._update_actions()
        self.flow.log.clear()
        self.flow.status.setText("Opening the matched image sequence...")
        self.flow.indicator.setRange(0, 0)
        if self._progress_dialog is not None:
            self._progress_dialog.deleteLater()
        self._progress_dialog = _BuildProgress(self.flow, self)
        self._progress_dialog.show()
        match = self._matches[0]
        from ..editor.initial_state_tool import read_volume
        def open_volume(_job):
            from .lineage_selection import assert_selection_unchanged
            assert_selection_unchanged(self._selection)
            return read_volume(match.volume_paths[0])
        self.flow._start_job(open_volume, self._first_volume_ready)

    def _first_volume_ready(self, volume):
        if self._cancelled:
            return
        try:
            self._archive_manifest()
            self.editor.archive_current_draft()
            match, selection = self._matches[0], self._selection
            if not self.editor.load_tiff_paths(list(match.volume_paths), source_path=match.source_path,
                                               prepared_first_volume=volume):
                self.cancel_generation()
                return
            if selection.scale_zyx is not None:
                for spin, value in zip((self.editor.voxel_z, self.editor.voxel_y, self.editor.voxel_x), selection.scale_zyx):
                    spin.setValue(value)
            self.editor._lineage_dataset_name = selection.dataset_name
            self.editor.output_dir.setText(str(selection.paths[0].parent))
            self.flow.volume_paths = tuple(self.editor.volume_paths)
            self.flow.z_scale = self.editor.z_display_scale()
            self.flow.scale_zyx = tuple(self.editor._layer_scale())
            self.flow.dataset_name = selection.dataset_name
            self.flow.seed_path.setText(str(selection.paths[0]))
            self.flow.later_files.clear()
            for path in selection.paths[1:]:
                item = QtWidgets.QListWidgetItem(path.name)
                item.setData(QtCore.Qt.UserRole, str(path))
                self.flow.later_files.addItem(item)
            self._next_job = self._prepare_generation
        except (OSError, ValueError, RuntimeError) as exc:
            self._job_failed(str(exc))

    def _prepare_generation(self):
        if self._cancelled or not self._building:
            return
        from .auto_lineage_io import load_selection
        self.flow.status.setText("Preparing cell shapes and preserving existing lineage...")
        self.flow._start_job(lambda _job: load_selection(self._selection.paths, self.flow.volume_paths,
            self.flow.z_scale, self.flow.scale_zyx, self.flow.dataset_name), self._prepared_ready)

    def _prepared_ready(self, prepared):
        if self._cancelled:
            return
        if prepared.source_hashes != self._selection.source_hashes:
            self._job_failed("A selected CSV changed after checking. Choose the files again to refresh frame coverage and trusted lineage.")
            return
        if prepared.gaps:
            self._job_failed("GT frames changed or are missing: " + ", ".join(map(str, prepared.gaps)))
            return
        self.flow.prepared = prepared
        self.flow.trusted_prefix_confirmed = self._selection.trusted_prefix_confirmed
        self.flow.prepared_for_review_only = False
        with QtCore.QSignalBlocker(self.flow.anchor):
            self.flow.anchor.setRange(self._selection.anchor_frame, self._selection.anchor_frame)
            self.flow.anchor.setValue(self._selection.anchor_frame)
        self.flow._append_log(f"{self._selection.dataset_name}: keep f{prepared.frames[0]}–f{self._selection.anchor_frame}; build to f{prepared.frames[-1]}")
        self._next_job = self._run_generation

    def _run_generation(self):
        if self._building and not self._cancelled:
            self.flow.generate()

    def cancel_generation(self):
        self._cancelled = True
        self._next_job = None
        if self.flow.running:
            self.flow._thread.requestInterruption()
        else:
            self._finish_generation()

    def _job_failed(self, message):
        self._next_job = None
        self._cancelled = True
        self.selection_summary.show()
        self.selection_summary.setText(message)
        self.ready_hint.setText("Resolve the issue above, then try again.")
        if self._building:
            self.flow._append_log(message)

    def _job_finished(self):
        if self._building and not self._cancelled and self._next_job is not None:
            job, self._next_job = self._next_job, None
            QtCore.QTimer.singleShot(0, job)
        elif self._building:
            self._finish_generation()
        self._update_actions()

    def _finish_generation(self):
        self._building = False
        if self._progress_dialog is not None:
            self._progress_dialog.finish()
        self._update_actions()

    def resume_review(self):
        if self._baseline and self.editor._gallery_result_source and not getattr(self, "_checkpoint_blocked", False):
            self.show_mode(1)
            self.open_pair_review()
        else:
            self.restore_session()

    def _archive_manifest(self):
        if self._manifest.is_file():
            previous = json.loads(self._manifest.read_text(encoding="utf-8"))
            _save_json(self._root / ("history_session_" + uuid.uuid4().hex + ".json"), previous)

    def _can_replace(self):
        if self._building or (self._flow is not None and self._flow.running):
            QtWidgets.QMessageBox.information(self, "Lineage job is running", "Finish or cancel the running job before changing files.")
            return False
        return True

    def use_initializer_dataset(self):
        source = self.initializer() if callable(self.initializer) else self.initializer
        if source is None or not getattr(source, "volume_paths", ()):
            QtWidgets.QMessageBox.information(self, "Choose TIFF data", "Open a dataset in Cell Initializer first, or use Open TIFF folder here.")
            return
        if not self._can_replace():
            return
        try:
            self._suspend = True
            self._archive_manifest()
            first = source._sequence_store.peek(0) if source._sequence_store is not None else None
            loaded = self.editor.load_tiff_paths(list(source.volume_paths), source_path=source.volume_source_path,
                                                prepared_first_volume=first, paths_prevalidated=True)
            if not loaded:
                return
            for spin, value in zip((self.editor.voxel_z, self.editor.voxel_y, self.editor.voxel_x), source._layer_scale()):
                spin.setValue(value)
            self.editor.output_dir.setText(source.output_dir.text())
            self._baseline = self._report = self._session = None
            self._make_flow()
            self.show_mode(0)
        except (ValueError, OSError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot open lineage dataset", str(exc))
        finally:
            self._suspend = False
            self._checkpoint()

    def open_dataset(self):
        if not self._can_replace():
            return
        from ..runtime.file_dialog_history import choose_directory
        directory = choose_directory(self, "Choose TIFF sequence for Lineage Creator", "lineage_creator_tiffs")
        if not directory:
            return
        try:
            self._suspend = True
            self._archive_manifest()
            if self.editor.load_tiff_folder(Path(directory)):
                self._baseline = self._report = self._session = None
                self._make_flow()
                self.show_mode(0)
        except (ValueError, OSError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot open TIFF sequence", str(exc))
        finally:
            self._suspend = False
            self._checkpoint()

    def accept_candidate(self, prepared, proposal):
        if self._suspend or self._cancelled:
            return
        from .auto_lineage_io import export_proposal
        if self.editor._has_unsaved_initializer_changes():
            QtWidgets.QMessageBox.warning(self, "Keep existing edits", "Save the current edited lineage before replacing it with a regenerated candidate. The new proposal remains in Generation setup.")
            return
        try:
            self._suspend = True
            self._archive_manifest()
            self.editor.archive_current_draft()
            session = self._root / ("session_" + uuid.uuid4().hex)
            session.mkdir(parents=True, exist_ok=False)
            baseline, report = export_proposal(prepared, proposal, session)
            self._session, self._baseline, self._report = session, baseline, report
            self.editor.load_gallery_result_cells_csv(baseline)
            self.editor._manual_lineage_mode = self.editor._gallery_lineage_editable = True
            self.editor._ellipsoid_shell_color_hex = None
            self.editor._center_point_color_hex = None
            self.editor.set_interaction_mode("edit")
            self.editor._refresh_lineage_repair_ui()
            self._fill_pairs(proposal)
            self.flow.exported = (baseline, report)
            self.flow._opened_review = True
            self.flow.receipt_button.setEnabled(True)
            self.flow.review_note.setText("A private recovery candidate is retained. Review directly in Napari 3D and save an edited CSV to your chosen folder.")
            # Publish the small manifest before opening the viewport. A crash
            # before the first manual edit still leaves the generated result.
            self._suspend = False
            self._checkpoint_blocked = False
            self._checkpoint()
            self.review_summary.setText(
                f"Proposed connections · f{proposal.anchor_frame}–{prepared.frames[-1]} · 3D shapes preserved. "
                "Family colors show ancestry, not approval. Check each pair and any suggested object labels, then Save.")
            self._finish_generation()
            self.restore_button.setText("Continue 3D review")
            self.restore_button.show()
            self.show_mode(1)
            if self.pairs.count():
                self.show_pair(self.pairs.itemData(0))
            else:
                self.open_pair_review()
        except (ValueError, OSError, RuntimeError) as exc:
            self._recovery_status(False, "Candidate is still in memory; recovery preparation failed: " + str(exc))
            QtWidgets.QMessageBox.warning(self, "Cannot open recoverable 3D candidate", str(exc))
            self._finish_generation()
        finally:
            self._suspend = False

    def _fill_pairs(self, proposal):
        self.pairs.blockSignals(True)
        self.pairs.clear()
        seen = set()
        for event in proposal.events:
            pair = (event.frame_from, event.frame_to)
            if pair not in seen:
                self.pairs.addItem(f"f{pair[0]} -> f{pair[1]}", pair)
                seen.add(pair)
        self.pairs.blockSignals(False)

    def show_pair(self, pair):
        if not pair or self.flow is None or self.flow.prepared is None:
            return
        for index in range(self.pairs.count()):
            if tuple(self.pairs.itemData(index)) == tuple(pair):
                with QtCore.QSignalBlocker(self.pairs):
                    self.pairs.setCurrentIndex(index)
                break
        self.show_mode(1)
        self._show_pair_frame(0)
        self.open_pair_review(seek_pair=True)

    def open_pair_review(self, *, seek_pair=False):
        if not self.editor.volume_paths:
            return
        review = self.editor._synced_review_window
        if review is None:
            self.editor.open_synced_review(2)
            review = self.editor._synced_review_window
            if review is not None:
                review.timeline.valueChanged.connect(self._checkpoint)
        else:
            pair = self.pairs.currentData()
            if seek_pair and pair and self.flow is not None and self.flow.prepared is not None:
                index = self.flow.prepared.frame_indices[pair[0]]
                review.show_range(review.sequence_indices.index(index))
            review.show()
            review.raise_()
            review.activateWindow()
        self._checkpoint()

    def _show_pair_frame(self, which):
        pair = self.pairs.currentData()
        if pair is None or self.flow is None or self.flow.prepared is None:
            return
        index = self.flow.prepared.frame_indices[pair[which]]
        self.editor.set_sequence_index(index)
        if self.editor.current_volume_index == index:
            self.flow._viewed_pairs.add(tuple(pair))
            self.editor.set_interaction_mode("edit")
            self.editor._schedule_display_refresh()
            self._checkpoint()

    def _pair_changed(self, *_args):
        self._show_pair_frame(0)
        self.open_pair_review(seek_pair=True)

    def _step_pair(self, delta):
        if self.pairs.count():
            self.pairs.setCurrentIndex(max(0, min(self.pairs.count()-1, self.pairs.currentIndex()+delta)))

    def show_mode(self, index):
        self.stack.setCurrentIndex(index)
        self.recovery_label.setVisible(index == 1 or bool(self._checkpoint_error))
        if index == 1:
            self.editor.prepare_native_glass_before_show()
            QtCore.QTimer.singleShot(0, self.editor._schedule_display_refresh)
        self._checkpoint()

    def open_existing_csv(self):
        from ..runtime.file_dialog_history import choose_open_file
        if not self.editor.volume_paths:
            QtWidgets.QMessageBox.information(self, "Open real TIFF data first", "Open the TIFF sequence or use the Initializer dataset, then choose its lineage CSV.")
            return
        if not self._can_replace():
            return
        source = choose_open_file(self, "Open an existing lineage CSV for 3D editing", "lineage_creator_csv",
                                  self.editor.output_dir.text(), "GT CSV (*.csv)")
        if not source:
            return
        if not self.editor._confirm_workspace_replacement(replacement_name="Opening another lineage CSV"):
            return
        try:
            self._suspend = True
            self._archive_manifest()
            self.editor.load_gallery_result_cells_csv(Path(source))
            self.editor._manual_lineage_mode = self.editor._gallery_lineage_editable = True
            self.editor._ellipsoid_shell_color_hex = None
            self.editor._center_point_color_hex = None
            self.editor.set_interaction_mode("edit")
            self.editor._refresh_lineage_repair_ui()
            self._baseline = self._report = self._session = None
            self.pairs.clear()
            self.show_mode(1)
        except (ValueError, OSError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot open lineage CSV", str(exc))
        finally:
            self._suspend = False
            self._checkpoint()

    def _ui_state(self):
        if self._flow is None:
            return {}
        return {"seed": self.flow.seed_path.text(),
                "later": [self.flow.later_files.item(i).data(QtCore.Qt.UserRole) for i in range(self.flow.later_files.count())],
                "options": _values(self.flow.option_widgets), "valley": _values(self.flow.valley_widgets),
                "use_images": self.flow.use_images.isChecked(),
                "follow_abnormal_objects": self.flow.follow_abnormal_objects.isChecked(),
                "trusted_prefix_confirmed": bool(getattr(self.flow, "trusted_prefix_confirmed", False)),
                "reviewed": sorted(self.flow.reviewed_frames), "viewed": sorted(self.flow._viewed_pairs),
                "log": self.flow.log.toPlainText()}

    def _checkpoint(self, *_args):
        if self._suspend or self._editor is None or getattr(self, "_checkpoint_blocked", False) or not self.editor.volume_paths:
            return
        try:
            payload = {"schema": "studio_lineage_creator_session_v1", "saved_at": datetime.now().astimezone().isoformat(),
                "volume_paths": [str(path) for path in self.editor.volume_paths],
                "source_path": str(self.editor.volume_source_path or ""),
                "scale_zyx": self.editor._layer_scale(), "output_dir": self.editor.output_dir.text(),
                "dataset_name": getattr(self.editor, "_lineage_dataset_name", ""),
                "baseline": str(self._baseline or ""), "report": str(self._report or ""),
                "current_csv": str(self.editor._gallery_result_source or ""),
                "current_frame_index": self.editor.current_volume_index, "pair_index": self.pairs.currentIndex(),
                "mode": self.stack.currentIndex(), "flow": self._ui_state()}
            review = self.editor._synced_review_window
            payload["sync_start"] = review.timeline.value() if review is not None else None
            _save_json(self._manifest, payload)
            self._checkpoint_error = ""
            return True
        except (ValueError, OSError, RuntimeError) as exc:
            self._checkpoint_error = str(exc)
            self._recovery_status(False, "Session checkpoint failed; keep this window open and save: " + str(exc))
            return False

    def restore_session(self):
        if self._flow is not None and self._flow.running:
            return
        if self.editor._has_unsaved_initializer_changes():
            QtWidgets.QMessageBox.information(self, "Keep current edits", "Save current lineage edits before restoring an earlier session.")
            return
        try:
            self._suspend = True
            self._cancelled = False
            payload = json.loads(self._manifest.read_text(encoding="utf-8"))
            if payload.get("schema") != "studio_lineage_creator_session_v1":
                raise ValueError("Unknown Lineage Creator recovery version")
            files = [Path(path) for path in payload["volume_paths"]]
            if not files or any(not path.is_file() for path in files):
                raise ValueError("Reconnect the original TIFF storage first. All recovery files remain untouched.")
            draft_path = self.editor._initializer_recovery_path()
            draft = json.loads(draft_path.read_text(encoding="utf-8")) if draft_path.is_file() else None
            matching_draft = (draft is not None and tuple(draft.get("volume_paths", ())) == tuple(str(p) for p in files)
                              and draft.get("gallery_result_source", "") == payload.get("current_csv", ""))
            if matching_draft and self.editor._recovery_change_summary(draft):
                self.editor._restore_initializer_recovery(draft)
            else:
                if not self.editor.load_tiff_paths(files, source_path=Path(payload["source_path"])):
                    return
                for spin, value in zip((self.editor.voxel_z, self.editor.voxel_y, self.editor.voxel_x), payload["scale_zyx"]):
                    spin.setValue(value)
                source = payload.get("current_csv") or payload.get("baseline")
                if source:
                    self.editor.load_gallery_result_cells_csv(Path(source))
                saved_index = int(payload["current_frame_index"])
                saved_path = files[min(max(0, saved_index), len(files) - 1)]
                if saved_path in self.editor.volume_paths:
                    self.editor.set_sequence_index(self.editor.volume_paths.index(saved_path))
            self.editor.output_dir.setText(payload["output_dir"])
            self.editor._lineage_dataset_name = payload.get("dataset_name", "")
            self._baseline = Path(payload["baseline"]) if payload.get("baseline") else None
            self._report = Path(payload["report"]) if payload.get("report") else None
            self._session = self._baseline.parent if self._baseline else None
            self._make_flow()
            state = payload.get("flow", {})
            self.flow.seed_path.setText(state.get("seed", ""))
            for path in state.get("later", ()):
                item = QtWidgets.QListWidgetItem(Path(path).name)
                item.setData(QtCore.Qt.UserRole, path)
                item.setToolTip(path)
                self.flow.later_files.addItem(item)
            for widgets, values in ((self.flow.option_widgets, state.get("options", {})), (self.flow.valley_widgets, state.get("valley", {}))):
                for key, value in values.items():
                    if key in widgets:
                        with QtCore.QSignalBlocker(widgets[key]):
                            if isinstance(widgets[key], QtWidgets.QCheckBox):
                                widgets[key].setChecked(bool(value))
                            else:
                                widgets[key].setValue(value)
            self.flow.use_images.setChecked(bool(state.get("use_images")))
            self.flow.follow_abnormal_objects.setChecked(bool(state.get("follow_abnormal_objects", True)))
            self.flow.trusted_prefix_confirmed = bool(state.get("trusted_prefix_confirmed", False))
            if self._baseline and self._report:
                from .auto_lineage import LineageEvent, LineageProposal
                from .auto_lineage_io import load_selection
                report = json.loads(self._report.read_text(encoding="utf-8"))
                prepared = load_selection([self._baseline], self.editor.volume_paths, self.editor.z_display_scale(), self.editor._layer_scale(), report["dataset"])
                options = _proposal_options_from_report(report)
                allowed = {item.name for item in fields(LineageEvent)}
                events = tuple(LineageEvent(**{key: value for key, value in event.items() if key in allowed}) for event in report["events"])
                proposal = LineageProposal(prepared.cells_by_frame, events, report["summary"], options, report["anchor_frame"])
                self.flow.prepared = prepared
                with QtCore.QSignalBlocker(self.flow.anchor):
                    self.flow.anchor.setRange(report["anchor_frame"], report["anchor_frame"])
                    self.flow.anchor.setValue(report["anchor_frame"])
                self.flow._candidate_ready(proposal)
                # The private candidate is a recovery source, not new GT
                # input. Regeneration must recheck the selected originals.
                self.flow.prepared_for_review_only = True
                self.flow.generate_button.setEnabled(False)
                self.flow.exported = (self.editor._gallery_result_source or self._baseline, self._report)
                self.flow._opened_review = True
                self.flow.receipt_button.setEnabled(True)
                self.flow._viewed_pairs = {tuple(pair) for pair in state.get("viewed", ())}
                self._fill_pairs(proposal)
                for i in range(self.flow.review_tree.topLevelItemCount()):
                    item = self.flow.review_tree.topLevelItem(i)
                    pair = item.data(0, QtCore.Qt.UserRole)
                    if pair[1] in state.get("reviewed", ()):
                        item.setCheckState(0, QtCore.Qt.Checked)
                with QtCore.QSignalBlocker(self.pairs):
                    self.pairs.setCurrentIndex(int(payload.get("pair_index", 0)))
            self.flow.log.setPlainText(state.get("log", ""))
            self.show_mode(int(payload.get("mode", 1)))
            self.editor.set_interaction_mode("edit")
            self._recovery_status(True, "Lineage session restored, including recovery edits when present. Original CSVs were not overwritten.")
            self._recovery_offered = True
            self._checkpoint_blocked = False
            if int(payload.get("mode", 1)) == 1:
                self.open_pair_review()
                review = self.editor._synced_review_window
                if review is not None and payload.get("sync_start") is not None:
                    review.show_range(int(payload["sync_start"]))
        except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Lineage session not restored", str(exc))
            self._recovery_status(False, "Recovery files kept. Restore failed: " + str(exc))
        finally:
            self._suspend = False

    def showEvent(self, event):
        super().showEvent(event)
        if not self._recovery_offered:
            self._recovery_offered = True
            # Recovery appears only when there is actual work to resume.
            # Merely opening this tab never loads a TIFF or interrupts the user.
            try:
                payload = json.loads(self._manifest.read_text(encoding="utf-8"))
                current = payload.get("current_csv", "")
                draft = self._draft_path
                unfinished = (current == payload.get("baseline") and bool(current)) or draft.is_file()
                self.restore_button.setVisible(unfinished)
            except (OSError, ValueError, TypeError):
                pass

    def _offer_restore(self):
        answer = QtWidgets.QMessageBox.question(self, "Restore Lineage Creator?",
            "A previous lineage workspace was saved. Restore it, including unsaved editing checkpoints?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
        if answer == QtWidgets.QMessageBox.Yes:
            self.restore_session()

    def prepare_for_application_close(self):
        if self._editor is None:
            return True
        if self._building or (self._flow is not None and self._flow.running):
            self.show_mode(0)
            QtWidgets.QMessageBox.information(self, "Lineage job is running", "Finish or cancel generation before closing Studio.")
            return False
        self.editor._flush_initializer_recovery_draft(force=True)
        self._checkpoint()
        if self._checkpoint_error:
            QtWidgets.QMessageBox.warning(self, "Session checkpoint failed", self._checkpoint_error + "\nSave the edited CSV and resolve storage access before closing.")
            return False
        return self.editor.prepare_for_application_close()

    def prepare_native_glass_before_show(self):
        if self.stack.currentIndex() == 1:
            self.editor.prepare_native_glass_before_show()

    def synchronize_native_glass_after_show(self):
        if self.stack.currentIndex() == 1:
            self.editor.synchronize_native_glass_after_show()
            self.editor._schedule_display_refresh()

    def _schedule_display_refresh(self):
        if self.stack.currentIndex() == 1:
            self.editor._schedule_display_refresh()
