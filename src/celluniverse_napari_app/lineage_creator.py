"""Independent lineage creation and editable, recoverable TIFF review workspace."""
from __future__ import annotations

from dataclasses import fields
from datetime import datetime
import copy
import json
from pathlib import Path
import uuid

from PyQt5 import QtCore, QtWidgets

from .auto_lineage_dialog import AutoLineageDialog, _values
from .initial_state_tool import InitialStateBuilder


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

    def _mark_initializer_dirty(self, *, immediate=False):
        # Synchronous after each accepted geometry/link edit, including live
        # drag updates. No two-second debounce window in this workspace.
        self._close_approved = False
        super()._mark_initializer_dirty(immediate=True)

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

    def _mark_initializer_saved(self, *, clear_recovery_draft=False):
        super()._mark_initializer_saved(clear_recovery_draft=clear_recovery_draft)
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
        self.editor = LineageWorkspaceEditor(settings=settings, workspace_id=workspace_id + "_lineage_creator")
        self.editor.newViewerRequested.connect(lambda: self.editor.open_synced_review(2))
        self._root = self.editor._initializer_recovery_path().parent / ("lineage_creator_" + self.editor._workspace_id)
        self._manifest = self._root / "session.json"
        self.editor.private_root = self._root
        self.editor.recoveryStatus.connect(self._recovery_status)
        self.editor.workspaceChanged.connect(self._checkpoint)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Lineage Creator")
        title.setStyleSheet("font-weight:700; font-size:18px;")
        header.addWidget(title)
        self.dataset_label = QtWidgets.QLabel("Choose TIFF data or copy the Initializer dataset; its edits stay separate")
        self.dataset_label.setMinimumWidth(0)
        self.dataset_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        header.addWidget(self.dataset_label, 1)
        self.use_initializer_button = QtWidgets.QPushButton("Use Initializer dataset")
        self.use_initializer_button.clicked.connect(self.use_initializer_dataset)
        self.open_button = QtWidgets.QPushButton("Open TIFF folder...")
        self.open_button.clicked.connect(self.open_dataset)
        self.restore_button = QtWidgets.QPushButton("Restore session")
        self.restore_button.clicked.connect(self.restore_session)
        for button in (self.use_initializer_button, self.open_button, self.restore_button):
            header.addWidget(button)
        layout.addLayout(header)
        modes = QtWidgets.QHBoxLayout()
        self.setup_button = QtWidgets.QPushButton("1. Generation setup")
        self.setup_button.clicked.connect(lambda: self.show_mode(0))
        self.edit_button = QtWidgets.QPushButton("2. Napari 3D review and edit")
        self.edit_button.clicked.connect(lambda: self.show_mode(1))
        self.save_button = QtWidgets.QPushButton("Save edited CSV (Ctrl/Command+S)")
        self.save_button.clicked.connect(lambda: self.editor.show_save_confirmation(parent=self))
        modes.addWidget(self.setup_button)
        modes.addWidget(self.edit_button)
        self.import_button = QtWidgets.QPushButton("Open lineage CSV...")
        self.import_button.clicked.connect(self.open_existing_csv)
        modes.addWidget(self.import_button)
        modes.addStretch(1)
        modes.addWidget(self.save_button)
        layout.addLayout(modes)
        self.stack = QtWidgets.QStackedWidget()
        self.setup_host = QtWidgets.QWidget()
        self.setup_layout = QtWidgets.QVBoxLayout(self.setup_host)
        self.setup_layout.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QtWidgets.QLabel("Open the real TIFF sequence first. Then choose trusted lineage and later GT CSVs here.")
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.setup_layout.addWidget(self.placeholder)
        self.stack.addWidget(self.setup_host)
        edit_host = QtWidgets.QWidget()
        edit_layout = QtWidgets.QVBoxLayout(edit_host)
        edit_layout.setContentsMargins(0, 0, 0, 0)
        review_row = QtWidgets.QHBoxLayout()
        self.pairs = QtWidgets.QComboBox()
        self.pairs.setMinimumWidth(150)
        self.pairs.currentIndexChanged.connect(self._pair_changed)
        self.previous = QtWidgets.QPushButton("Previous pair")
        self.previous.clicked.connect(lambda: self._step_pair(-1))
        self.next = QtWidgets.QPushButton("Next pair")
        self.next.clicked.connect(lambda: self._step_pair(1))
        self.mother_button = QtWidgets.QPushButton("Show mother frame")
        self.mother_button.clicked.connect(lambda: self._show_pair_frame(0))
        self.child_button = QtWidgets.QPushButton("Show next frame")
        self.child_button.clicked.connect(lambda: self._show_pair_frame(1))
        self.two_views = QtWidgets.QPushButton("2 synchronized views")
        self.two_views.clicked.connect(self.open_pair_review)
        for widget in (self.previous, self.pairs, self.next, self.mother_button, self.child_button, self.two_views):
            review_row.addWidget(widget)
        edit_layout.addLayout(review_row)
        hint = QtWidgets.QLabel("Drag the selected ellipsoid's center or XYZ handles to adjust its shape. Use the Initializer lineage controls to repair links; all frames remain editable.")
        hint.setWordWrap(True)
        edit_layout.addWidget(hint)
        edit_layout.addWidget(self.editor, 1)
        self.stack.addWidget(edit_host)
        self.editor.lineageCreatorRequested.connect(lambda: self.show_mode(0))
        layout.addWidget(self.stack, 1)
        self.recovery_label = QtWidgets.QLabel("Recovery is separate from Cell Initializer. Keep TIFF storage connected.")
        self.recovery_label.setWordWrap(True)
        layout.addWidget(self.recovery_label)
        self._suspend = False
        self.editor.sequence_slider.valueChanged.connect(self._checkpoint)

    @property
    def flow(self):
        return self._flow

    def _recovery_status(self, success, message):
        self.recovery_label.setText(message)
        self.recovery_label.setProperty("themeTextRole", "" if success else "warning")
        self.recovery_label.style().unpolish(self.recovery_label)
        self.recovery_label.style().polish(self.recovery_label)

    def _make_flow(self):
        if self._flow is not None:
            if self._flow.running:
                raise RuntimeError("Wait for the current lineage job, or cancel it before changing datasets")
            self.setup_layout.removeWidget(self._flow)
            self._flow.deleteLater()
        self.placeholder.hide()
        self._flow = AutoLineageDialog(self.editor, parent=self.setup_host, embedded=True)
        self.setup_layout.addWidget(self._flow)
        self._flow.candidateReady.connect(self.accept_candidate)
        self._flow.pairRequested.connect(self.show_pair)
        self._flow.saveRequested.connect(lambda: self.editor.show_save_confirmation(parent=self))
        self._flow.stateChanged.connect(self._checkpoint)
        self.dataset_label.setText(str(self.editor.volume_source_path or self.editor.volume_paths[0]))
        self.dataset_label.setToolTip(self.dataset_label.text())

    def _archive_manifest(self):
        if self._manifest.is_file():
            previous = json.loads(self._manifest.read_text(encoding="utf-8"))
            _save_json(self._root / ("history_session_" + uuid.uuid4().hex + ".json"), previous)

    def _can_replace(self):
        if self.flow is not None and self.flow.running:
            QtWidgets.QMessageBox.information(self, "Lineage job is running", "Finish or cancel it in Generation setup before changing datasets.")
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
        from .file_dialog_history import choose_directory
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
        if self._suspend:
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
            self._checkpoint()
            self.show_mode(1)
            if self.pairs.count():
                self.show_pair(self.pairs.itemData(0))
            else:
                self.open_pair_review()
        except (ValueError, OSError, RuntimeError) as exc:
            self._recovery_status(False, "Candidate is still in memory; recovery preparation failed: " + str(exc))
            QtWidgets.QMessageBox.warning(self, "Cannot open recoverable 3D candidate", str(exc))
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
        self.open_pair_review()

    def open_pair_review(self):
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
            if pair and self.flow is not None and self.flow.prepared is not None:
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
        self.open_pair_review()

    def _step_pair(self, delta):
        if self.pairs.count():
            self.pairs.setCurrentIndex(max(0, min(self.pairs.count()-1, self.pairs.currentIndex()+delta)))

    def show_mode(self, index):
        self.stack.setCurrentIndex(index)
        if index == 1:
            self.editor.prepare_native_glass_before_show()
            QtCore.QTimer.singleShot(0, self.editor._schedule_display_refresh)
        self._checkpoint()

    def open_existing_csv(self):
        from .file_dialog_history import choose_open_file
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
        if self.flow is None:
            return {}
        return {"seed": self.flow.seed_path.text(),
                "later": [self.flow.later_files.item(i).data(QtCore.Qt.UserRole) for i in range(self.flow.later_files.count())],
                "options": _values(self.flow.option_widgets), "valley": _values(self.flow.valley_widgets),
                "use_images": self.flow.use_images.isChecked(),
                "reviewed": sorted(self.flow.reviewed_frames), "viewed": sorted(self.flow._viewed_pairs),
                "log": self.flow.log.toPlainText()}

    def _checkpoint(self, *_args):
        if self._suspend or not self.editor.volume_paths:
            return
        try:
            payload = {"schema": "studio_lineage_creator_session_v1", "saved_at": datetime.now().astimezone().isoformat(),
                "volume_paths": [str(path) for path in self.editor.volume_paths],
                "source_path": str(self.editor.volume_source_path or ""),
                "scale_zyx": self.editor._layer_scale(), "output_dir": self.editor.output_dir.text(),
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
        if self.flow is not None and self.flow.running:
            return
        if self.editor._has_unsaved_initializer_changes():
            QtWidgets.QMessageBox.information(self, "Keep current edits", "Save current lineage edits before restoring an earlier session.")
            return
        try:
            self._suspend = True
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
                self.editor.set_sequence_index(int(payload["current_frame_index"]))
            self.editor.output_dir.setText(payload["output_dir"])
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
            if self._baseline and self._report:
                from .auto_lineage import LineageEvent, LineageOptions, LineageProposal
                from .auto_lineage_io import load_selection
                report = json.loads(self._report.read_text(encoding="utf-8"))
                prepared = load_selection([self._baseline], files, self.editor.z_display_scale(), self.editor._layer_scale(), report["dataset"])
                options = dict(report["parameters"])
                options["scale_zyx"] = tuple(options["scale_zyx"])
                allowed = {item.name for item in fields(LineageEvent)}
                events = tuple(LineageEvent(**{key: value for key, value in event.items() if key in allowed}) for event in report["events"])
                proposal = LineageProposal(prepared.cells_by_frame, events, report["summary"], LineageOptions(**options), report["anchor_frame"])
                self.flow.prepared = prepared
                self.flow._candidate_ready(proposal)
                # The private candidate is a recovery source, not new GT
                # input. Regeneration must recheck the selected originals.
                self.flow.prepared_for_review_only = True
                self.flow.generate_button.setEnabled(False)
                self.flow.anchor.setRange(report["anchor_frame"], report["anchor_frame"])
                self.flow.anchor.setValue(report["anchor_frame"])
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
        if not self._recovery_offered and self._manifest.is_file():
            self._recovery_offered = True
            QtCore.QTimer.singleShot(0, self._offer_restore)
        elif not self.editor.volume_paths and not self._recovery_offered:
            self._recovery_offered = True
            source = self.initializer() if callable(self.initializer) else self.initializer
            if source is not None and getattr(source, "volume_paths", ()):
                QtCore.QTimer.singleShot(0, self.use_initializer_dataset)

    def _offer_restore(self):
        answer = QtWidgets.QMessageBox.question(self, "Restore Lineage Creator?",
            "A previous lineage workspace was saved. Restore it, including unsaved editing checkpoints?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
        if answer == QtWidgets.QMessageBox.Yes:
            self.restore_session()

    def prepare_for_application_close(self):
        if self.flow is not None and self.flow.running:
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
        self.editor.prepare_native_glass_before_show()

    def synchronize_native_glass_after_show(self):
        self.editor.synchronize_native_glass_after_show()
        if self.stack.currentIndex() == 1:
            self.editor._schedule_display_refresh()

    def _schedule_display_refresh(self):
        self.editor._schedule_display_refresh()
