"""Shortcut save sheet: preview first, write only after an explicit button action."""
from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
import re

from PyQt5 import QtCore, QtGui, QtWidgets

from ..runtime.file_dialog_history import choose_directory
from ..ui.glow_save_button import GlowSaveButton
from .gt_save_locations import SaveLocations
from ..ui.save_dialog_glass import SaveDialogGlass


def _review_name(first, last, reviewed, dataset, stamp):
    parts = []
    if reviewed >= first:
        parts.append(f"{first}~{reviewed}✅")
    if reviewed < last:
        parts.append(f"{max(first, reviewed + 1)}-{last}⚠️")
    return f"{''.join(parts)}{dataset}_{stamp}.csv"


def _available_path(proposed):
    stem = proposed.stem
    number = 2
    while proposed.exists():
        proposed = proposed.with_name(f"{stem}_{number}.csv")
        number += 1
    return proposed


class CsvSaveConfirmation(QtWidgets.QDialog):
    def __init__(self, editor, parent=None):
        super().__init__(parent or editor.window())
        from ..editor.initial_state_tool import _frame_number_from_path, infer_tiff_frame_number

        self.editor = editor
        self.annotations = editor._editing_annotations()
        editor._store_sequence_editable_cells()
        self.details = editor._gt_component_save_details() if self.annotations else None
        if self.annotations and self.details is None:
            raise ValueError("Move to a frame with imported GT or a linked lineage before saving.")
        self.indices = set(self.details[0]) if self.details else {editor.current_volume_index}
        if self.details and len(editor._gallery_csv_sources) == 1:
            # One imported document may contain separated ranges of annotated frames.
            self.indices.update(editor._gallery_source_row_frame_index.values())
            self.details = editor._gt_component_save_details(self.indices)
        self.primary = self.details[1] if self.details else None
        try:
            self.read_only = bool(editor._read_only_gt_sources()) if self.annotations else False
        except ValueError:
            self.read_only = self.annotations  # The editable locations section repairs invalid settings.
        self.independent = editor._independent_gt_sources() if self.annotations else None
        frame_numbers = {i: _frame_number_from_path(editor.volume_paths[i], i)
                         if i < len(editor.volume_paths) else editor.frame_spin.value()
                         for i in self.indices}
        frames = set(frame_numbers.values())
        unmatched_count = 0
        if self.details:
            sources = {source for row, (source, _) in editor._gallery_row_sources.items()
                       if editor._gallery_source_row_frame_index.get(row) in self.indices}
            for row, (source, local) in editor._gallery_row_sources.items():
                if source in sources and row not in editor._gallery_source_row_frame_index:
                    unmatched_count += 1
                    raw = editor._gallery_csv_sources[source][1][local]
                    number = infer_tiff_frame_number(Path(raw.get("file") or ""))
                    if number is not None:
                        frames.add(number)
        self.frames = sorted(frames)
        self.cells = [cell for i in sorted(self.indices) for cell in
                      (editor._sequence_editable_cells_by_index.get(i, []) if self.annotations else editor.cells)]
        self.stamp = editor._multi_frame_save_timestamp()
        self.dataset = re.sub(r"^pos[ _-]?(\d+)$", r"Pos\1", editor._output_dataset_short_name(), flags=re.I)
        self.review_end = None
        self.suggested_name = None
        if self.primary and len(self.frames) > 1:
            first, last = self.frames[0], self.frames[-1]
            changed = editor._modified_gallery_cells_by_index(review_progress=True)
            reviewed = max((frame_numbers[i] for i in changed if i in frame_numbers), default=first - 1)
            previous = re.match(r"^(\d+)~(\d+)✅", self.primary.name)
            if previous and int(previous[1]) == first and first <= int(previous[2]) <= last:
                reviewed = max(reviewed, int(previous[2]))
            proposed = self.primary.with_name(_review_name(first, last, reviewed, self.dataset, self.stamp))
            self.review_end = QtWidgets.QSpinBox()
            self.review_end.setAccessibleName("Reviewed through frame")
            self.review_end.setToolTip("Suggested from your edits and previously saved review progress. Adjust before saving.")
            self.review_end.setRange(first - 1, last)
            self.review_end.setSpecialValueText("None")
            self.review_end.setKeyboardTracking(False)
            self.review_end.setValue(reviewed)
        else:
            folder = self.primary.parent if self.primary else Path(editor.output_dir.text()).expanduser()
            proposed = folder / editor._single_frame_csv_name(self.frames[0], self.cells, self.stamp)
        if self.read_only:
            proposed = Path(editor.output_dir.text()).expanduser() / proposed.name
        proposed = _available_path(proposed)
        self.new_target = proposed
        self.single_source = self.annotations and len(self.frames) == 1
        self._snapshot = self._context()
        self.setWindowTitle("Save CSV")
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.setMinimumWidth(440)
        self.setObjectName("CsvSaveConfirmation")
        self.glass_surface = SaveDialogGlass(self)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("CsvSaveScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        body = QtWidgets.QWidget()
        body.setObjectName("CsvSaveBody")
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(10)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        self.scroll_area = scroll
        title = self._label("Save")
        title.setStyleSheet("font-size: 20px; font-weight: 700;")
        layout.addWidget(title)
        frame_text = ", ".join(map(str, self.frames)) if len(self.frames) <= 3 else f"{self.frames[0]}–{self.frames[-1]}"
        self.summary = self._label(
            f"{self.dataset}  ·  Frames {frame_text}  ·  {len(self.cells) + unmatched_count} cell records")
        layout.addWidget(self.summary)
        if self.review_end is not None:
            panel = QtWidgets.QFrame()
            panel.setObjectName("CsvReviewRange")
            panel_layout = QtWidgets.QVBoxLayout(panel)
            panel_layout.setContentsMargins(12, 9, 12, 9)
            panel_layout.setSpacing(4)
            review_row = QtWidgets.QHBoxLayout()
            review_label = self._label("Reviewed through frame")
            review_label.setWordWrap(False)
            review_label.setBuddy(self.review_end)
            review_row.addWidget(review_label)
            review_row.addWidget(self.review_end)
            review_row.addStretch()
            panel_layout.addLayout(review_row)
            self.review_note = self._label("")
            panel_layout.addWidget(self.review_note)
            layout.addWidget(panel)
        self.filename_edit = QtWidgets.QLineEdit(proposed.name)
        self.filename_edit.setAccessibleName("CSV filename")
        layout.addWidget(self._label("CSV filename"))
        name_row = QtWidgets.QHBoxLayout()
        name_row.addWidget(self.filename_edit, 1)
        if self.review_end is not None:
            self.use_suggestion = QtWidgets.QPushButton("Use suggested name")
            self.use_suggestion.setAutoDefault(False)
            self.use_suggestion.clicked.connect(lambda: self.filename_edit.setText(self.suggested_name))
            self.filename_edit.textChanged.connect(lambda text: self.use_suggestion.setVisible(text != self.suggested_name))
            name_row.addWidget(self.use_suggestion)
        layout.addLayout(name_row)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("Save a new CSV", "new")
        if self.annotations:
            self.mode.addItem("Overwrite source and update filename" if self.single_source else "Overwrite source CSV", "overwrite")
            if self.read_only:
                self.mode.model().item(1).setEnabled(False)
                self.mode.setToolTip("This source is read only. Use Save New to save your edits.")
        # Operation state only. Two explicit action buttons replace the picker.
        self.mode.setParent(self)
        self.mode.hide()
        self.locations = SaveLocations(editor, self)
        layout.addWidget(self.locations)
        folder_row = QtWidgets.QHBoxLayout()
        self.folder_edit = QtWidgets.QLineEdit(str(proposed.parent))
        self.folder_edit.setAccessibleName("Save folder")
        self.folder_edit.setToolTip("Folder for Save New. Overwrite keeps the original source folder.")
        self.folder_edit.setMinimumWidth(0)
        self.choose_folder_button = QtWidgets.QPushButton("Choose folder")
        self.choose_folder_button.setAutoDefault(False)
        self.choose_folder_button.clicked.connect(self._choose_folder)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(self.choose_folder_button)
        layout.addLayout(folder_row)
        self.target_label = self._label("")
        self.target_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.target_label)
        self.note = self._label("")
        layout.addWidget(self.note)
        self.save_button = GlowSaveButton("Save New CSV")
        self.save_button.setAutoDefault(False)
        self.save_button.setDefault(False)
        self.save_button.clicked.connect(lambda: self._save_action(False))
        self.overwrite_button = GlowSaveButton("Overwrite & Rename", self, glow_colors=("#a855f7", "#6bff45"))
        self.overwrite_button.setAutoDefault(False)
        self.overwrite_button.setDefault(False)
        self.overwrite_button.setVisible(self.annotations)
        self.overwrite_button.clicked.connect(lambda: self._save_action(True))
        actions = QtWidgets.QHBoxLayout()
        actions.setSpacing(10)
        actions.addWidget(self.save_button, 1)
        if self.annotations:
            actions.addWidget(self.overwrite_button, 1)
        else:
            self.overwrite_button.setParent(self)
        outer.addLayout(actions)
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        cancel_row = QtWidgets.QHBoxLayout()
        cancel_row.addStretch(1)
        cancel_row.addWidget(self.cancel_button)
        outer.addLayout(cancel_row)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.folder_edit.textChanged.connect(self._refresh_preview)
        self.filename_edit.textChanged.connect(self._refresh_preview)
        self.locations.changed.connect(self._locations_changed)
        if self.review_end is not None:
            self.review_end.valueChanged.connect(self._update_review)
            self._update_review(self.review_end.value())
        self._mode_changed()
        screen = QtWidgets.QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 1000, 900)
        self.resize(min(760, max(440, available.width() - 80)), min(820, max(360, available.height() - 100)))
        self.glass_surface.refresh()

    def _update_review(self, reviewed):
        first, last = self.frames[0], self.frames[-1]
        status = f"Pending review: {max(first, reviewed + 1)}–{last}" if reviewed < last else "All frames reviewed"
        self.review_note.setText(f"{status}  ·  Saving all {len(self.frames)} frames")
        use_suggestion = self.suggested_name is None or self.filename_edit.text() == self.suggested_name
        folder = Path(self.folder_edit.text()).expanduser()
        name = _review_name(first, last, reviewed, self.dataset, self.stamp)
        self.suggested_name = _available_path(folder / name).name
        self.use_suggestion.setToolTip(self.suggested_name)
        if use_suggestion:
            self.filename_edit.setText(self.suggested_name)
        self.use_suggestion.setVisible(self.filename_edit.text() != self.suggested_name)

    def showEvent(self, event):
        self.glass_surface.capture()
        super().showEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        self.glass_surface.paint(painter)
        painter.end()

    @staticmethod
    def _label(text):
        label = QtWidgets.QLabel(text)
        label.setTextFormat(QtCore.Qt.PlainText)
        label.setWordWrap(True)
        label.setMinimumWidth(0)
        return label

    def _context(self):
        e = self.editor
        e._store_sequence_editable_cells()
        cells = [cell for i in sorted(self.indices) for cell in
                 (e._sequence_editable_cells_by_index.get(i, []) if self.annotations else e.cells)]
        return (tuple(e.volume_paths), e.volume_source_path, e.current_volume_index,
                e._editing_annotations(), tuple(e._gallery_csv_sources),
                tuple(sorted(e._gallery_deleted_source_rows)), e._working_frame_fingerprint(cells))

    def _mode_changed(self):
        self._refresh_preview()

    def _target(self, *, overwrite=None):
        name = self.filename_edit.text().strip()
        if not name or name in (".", "..") or any(character in name for character in ("/", "\\")):
            raise ValueError("Enter a filename only; select the folder above.")
        if not name.lower().endswith(".csv"):
            raise ValueError("The filename must end with .csv.")
        if (re.search(r'[<>:"|?*\x00-\x1f]', name) or name.endswith((".", " "))
                or re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", name, re.I)):
            raise ValueError("Choose a CSV filename that works on both Mac and Windows (no reserved names or punctuation).")
        overwrite = self.mode.currentData() == "overwrite" if overwrite is None else overwrite
        directories = self.locations.directories()
        folder = (str(self.primary.parent) if overwrite and self.primary is not None else
                  str(directories[0]) if directories else self.folder_edit.text().strip())
        if not folder:
            raise ValueError("Choose a save folder.")
        return (Path(folder).expanduser() / name).resolve(strict=False)

    @contextmanager
    def _location_scope(self):
        e = self.editor
        names = ("_pending_gt_save_roots", "_pending_gt_save_relative", "_approved_gt_save_targets")
        missing = object()
        previous = {name: getattr(e, name, missing) for name in names}
        e._pending_gt_save_roots = self.locations.selected_roots()
        e._pending_gt_save_relative = self.locations.relative.text().strip()
        try:
            yield
        finally:
            for name, value in previous.items():
                if value is missing:
                    if hasattr(e, name):
                        delattr(e, name)
                else:
                    setattr(e, name, value)

    def _locations_changed(self):
        try:
            with self._location_scope():
                self.read_only = bool(self.editor._read_only_gt_sources()) if self.annotations else False
            if self.annotations:
                self.mode.model().item(1).setEnabled(not self.read_only)
        except ValueError:
            pass
        self._refresh_preview()

    def _refresh_preview(self):
        previews, errors, synchronized = [], [], False
        sync = self.locations.enabled.isChecked()
        self.folder_edit.setEnabled(not sync)
        self.choose_folder_button.setEnabled(not sync)
        for overwrite, button, title in ((False, self.save_button, "Save New"),
                                         (True, self.overwrite_button, "Overwrite & Rename")):
            if overwrite and not self.annotations:
                button.setEnabled(False)
                continue
            try:
                if overwrite and self.read_only:
                    raise ValueError("This source is read only. Use Save New.")
                target = self._target(overwrite=overwrite)
                with self._location_scope():
                    targets = self.editor._gt_output_targets(target)
                    if any(self.editor._gt_path_read_only(path) for path in targets):
                        raise ValueError("This output is read only. Choose a different location.")
                saved_empty = self.editor._working_saved_fingerprints.get(self.editor.current_volume_index, "[]") != "[]"
                if not self.annotations and not self.cells and not saved_empty:
                    raise ValueError("No cells to save on this frame.")
                if sync and not overwrite and self.folder_edit.text() != str(target.parent):
                    with QtCore.QSignalBlocker(self.folder_edit):
                        self.folder_edit.setText(str(target.parent))
                text = f"{title} · {len(targets)} location(s):\n" + "\n".join(map(str, targets))
                previews.append(text)
                button.setToolTip(text)
                button.setEnabled(True)
                synchronized |= len(targets) > 1
            except (ValueError, OSError) as exc:
                errors.append(f"{title}: {exc}")
                button.setToolTip(str(exc))
                button.setEnabled(False)
        self.target_label.setText("\n\n".join(previews))
        self.target_label.setToolTip(self.target_label.text())
        note = (f"Save New keeps the original CSV. Overwrite updates {self.primary.name} and removes its old filename after a successful save."
                if self.annotations else "Nothing is written until you click Save New CSV.")
        if synchronized:
            note += "\nAll locations must succeed; a write failure rolls back the save and keeps edits open."
        self.note.setText("\n".join([note, *errors]))

    def _save_action(self, overwrite):
        # The clicked button defines the operation; no hidden selection decides
        # whether a destructive save happens.
        with QtCore.QSignalBlocker(self.mode):
            self.mode.setCurrentIndex(1 if overwrite else 0)
        self._save()

    def _choose_folder(self):
        selected = choose_directory(self, "Choose CSV save folder", "initializer_output", self.folder_edit.text())
        if selected:
            self.folder_edit.setText(selected)

    def _save(self):
        try:
            with self._location_scope():
                self._save_with_locations()
        except (OSError, ValueError, RuntimeError) as exc:
            self._report_save_error(exc)

    def _report_save_error(self, exc):
        editor = self.editor
        editor._mark_initializer_dirty(immediate=True)
        message = f"{exc}\n\nYour edits are still open."
        if editor._recovery_write_error_fingerprint:
            message += " The recovery copy also failed. Keep this window open and check disk space and permissions."
        elif editor._last_recovery_draft_fingerprint:
            path = editor._initializer_recovery_path()
            if path.is_file():
                message += f" A recovery draft was saved. You can reopen it from Recovery drafts.\n{path}"
        QtWidgets.QMessageBox.warning(self, "CSV not saved", message)

    def _save_with_locations(self):
        e = self.editor
        try:
            if self._context() != self._snapshot:
                raise ValueError("The dataset, frame or cells changed while this dialog was open. Close it and press Ctrl/Command+S again to review the new result.")
            target = self._target()
            overwrite = self.mode.currentData() == "overwrite"
            if e._gt_path_read_only(target) or (overwrite and self.read_only):
                raise ValueError("This source is read only. Use Save New to save your edits.")
            targets = e._gt_output_targets(target)
            existing = [path for path in targets if path.exists()]
            approved = {path: path.read_bytes() if path.is_file() else None for path in targets}
            if not overwrite and existing:
                if any(path in e._gallery_csv_sources for path in existing):
                    raise ValueError("This path is an imported GT source. Choose another filename or use Overwrite source CSV.")
                answer = QtWidgets.QMessageBox.warning(self, "Replace existing CSV?",
                    "Replace these existing CSVs?\n" + "\n".join(map(str, existing)), QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
                    QtWidgets.QMessageBox.Cancel)
                if answer != QtWidgets.QMessageBox.Yes:
                    return
            # A native replacement warning runs its own event loop. A detector
            # can finish there, so recheck the snapshot before the actual write.
            if self._context() != self._snapshot:
                raise ValueError("Cells changed while confirming replacement. Reopen Save and review the new result.")
            if not overwrite:
                e._approved_gt_save_targets = approved
            if self.annotations:
                if overwrite and e._gallery_source_restore_conflict:
                    raise ValueError("The original CSV changed since recovery. Use Save a new CSV.")
                independent = self.independent and len(self.indices) == 1
                if independent:
                    index = next(iter(self.indices))
                    source = next(path for path, frame in self.independent.items() if frame == index)
                    e._save_independent_gt_frame(source, index, target=target, replace_source=overwrite)
                elif overwrite:
                    e._overwrite_gt_component(e._modified_gallery_cells(), self.details, target=target)
                    e._finish_source_save("annotations", partial=True)
                else:
                    e.export_merged_lineage_csv(target, frame_indices=self.indices)
                QtWidgets.QMessageBox.information(self, "CSV saved", "Saved:\n" + "\n".join(map(str, targets)) + "\nOther frame edits are kept.")
            else:
                e._save_working_csv(target=target)
            if not overwrite:
                e.output_dir.setText(str(target.parent))
                e._remember_dataset_output_dir(str(target.parent))
            try:
                self.locations.remember()
            except (ValueError, OSError, RuntimeError) as exc:
                QtWidgets.QMessageBox.warning(self, "CSV saved; locations not remembered",
                    f"The CSV was saved successfully. Could not remember these locations:\n{exc}\nChoose them again next time.")
            e._gt_reference_flags = {}
            e._refresh_multi_frame_save_mode_ui()
            e._start_gt_inventory()
            e._append_auto_log(f"Confirmed CSV save: {target}")
            self.accept()
        except (OSError, ValueError, RuntimeError) as exc:
            self._report_save_error(exc)

    def keyPressEvent(self, event):
        # Return in a path field or another save chord must never write a CSV.
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)

    def event(self, event):
        if (event.type() in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress)
                and event.key() == QtCore.Qt.Key_S
                and event.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)):
            event.accept()
            return True
        return super().event(event)
