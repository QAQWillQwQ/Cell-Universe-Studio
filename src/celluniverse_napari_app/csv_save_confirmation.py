"""Shortcut save sheet: preview first, write only after an explicit button action."""
from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
import re

from PyQt5 import QtCore, QtWidgets

from .file_dialog_history import choose_directory
from .glow_save_button import GlowSaveButton
from .gt_save_locations import SaveLocations


class CsvSaveConfirmation(QtWidgets.QDialog):
    def __init__(self, editor, parent=None):
        super().__init__(parent or editor.window())
        from .initial_state_tool import _frame_number_from_path

        self.editor = editor
        self.annotations = editor._editing_annotations()
        editor._store_sequence_editable_cells()
        self.details = editor._gt_component_save_details() if self.annotations else None
        if self.annotations and self.details is None:
            raise ValueError("Move to a frame with imported GT or a linked lineage before saving.")
        self.indices = set(self.details[0]) if self.details else {editor.current_volume_index}
        self.primary = self.details[1] if self.details else None
        try:
            self.read_only = bool(editor._read_only_gt_sources()) if self.annotations else False
        except ValueError:
            self.read_only = self.annotations  # The editable locations section repairs invalid settings.
        self.independent = editor._independent_gt_sources() if self.annotations else None
        self.frames = sorted(_frame_number_from_path(editor.volume_paths[i], i)
                             if i < len(editor.volume_paths) else editor.frame_spin.value()
                             for i in self.indices)
        self.cells = [cell for i in sorted(self.indices) for cell in
                      (editor._sequence_editable_cells_by_index.get(i, []) if self.annotations else editor.cells)]
        stamp = editor._multi_frame_save_timestamp()
        if self.primary and len(self.indices) > 1:
            proposed = editor._lineage_component_save_path(self.indices, self.primary)
        else:
            folder = self.primary.parent if self.primary else Path(editor.output_dir.text()).expanduser()
            proposed = folder / editor._single_frame_csv_name(self.frames[0], self.cells, stamp)
        if self.read_only:
            proposed = Path(editor.output_dir.text()).expanduser() / proposed.name
        stem, number = proposed.stem, 2
        while proposed.exists():
            proposed = proposed.with_name(f"{stem}_{number}.csv")
            number += 1
        self.new_target = proposed
        self.overwrite_target = (editor._lineage_component_save_path(self.indices, self.primary)
                                 if self.details and self.details[2] else self.primary)
        self.single_source = self.annotations and len(self.indices) == 1
        if self.single_source:
            self.overwrite_target = editor._single_frame_overwrite_path(self.primary, next(iter(self.indices)))
        self._snapshot = self._context()
        self.setWindowTitle("Save CSV")
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.setMinimumWidth(440)
        self.setObjectName("CsvSaveConfirmation")
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        body = QtWidgets.QWidget()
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
            f"Dataset: {editor._output_dataset_short_name()} · Frame(s): {frame_text} · {len(self.cells)} cells\n"
            + ("Imported GT / connected lineage" if self.annotations else "Auto Detect / manual edits"))
        layout.addWidget(self.summary)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("Save a new CSV", "new")
        if self.annotations:
            self.mode.addItem("Overwrite source and update filename" if self.single_source else "Overwrite source CSV", "overwrite")
            if self.read_only:
                self.mode.model().item(1).setEnabled(False)
                self.mode.setToolTip("Built-in GT is read only. Save a new CSV outside the application.")
        self.mode.setVisible(self.annotations and not self.single_source)
        layout.addWidget(self.mode)
        if self.single_source:
            choices = QtWidgets.QHBoxLayout()
            self.overwrite_radio = QtWidgets.QRadioButton("Update imported CSV & rename")
            self.new_radio = QtWidgets.QRadioButton("Save a new copy")
            self.overwrite_radio.setEnabled(not self.read_only)
            self.overwrite_radio.clicked.connect(lambda: self.mode.setCurrentIndex(1))
            self.new_radio.clicked.connect(lambda: self.mode.setCurrentIndex(0))
            choices.addWidget(self.overwrite_radio)
            choices.addWidget(self.new_radio)
            layout.addLayout(choices)
        self.locations = SaveLocations(editor, self)
        layout.addWidget(self.locations)
        folder_row = QtWidgets.QHBoxLayout()
        self.folder_edit = QtWidgets.QLineEdit(str(proposed.parent))
        self.folder_edit.setAccessibleName("Save folder")
        self.folder_edit.setMinimumWidth(0)
        self.choose_folder_button = QtWidgets.QPushButton("Choose folder")
        self.choose_folder_button.setAutoDefault(False)
        self.choose_folder_button.clicked.connect(self._choose_folder)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(self.choose_folder_button)
        layout.addLayout(folder_row)
        self.filename_edit = QtWidgets.QLineEdit(proposed.name)
        self.filename_edit.setAccessibleName("CSV filename")
        layout.addWidget(self._label("CSV filename"))
        layout.addWidget(self.filename_edit)
        self.target_label = self._label("")
        self.target_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.target_label)
        self.note = self._label("")
        layout.addWidget(self.note)
        self.save_button = GlowSaveButton("Save Full Initial CSV")
        self.save_button.setAutoDefault(False)
        self.save_button.setDefault(False)
        self.save_button.clicked.connect(self._save)
        outer.addWidget(self.save_button)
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
        if self.single_source and not self.read_only:
            self.mode.setCurrentIndex(1)
        else:
            self._mode_changed()
        screen = QtWidgets.QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 1000, 900)
        self.resize(min(760, max(440, available.width() - 80)), min(820, max(360, available.height() - 100)))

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
        overwrite = self.mode.currentData() == "overwrite"
        if self.single_source:
            self.overwrite_radio.setChecked(overwrite)
            self.new_radio.setChecked(not overwrite)
        if overwrite:
            self.new_target = Path(self.folder_edit.text()).expanduser() / self.filename_edit.text()
        target = self.overwrite_target if overwrite else self.new_target
        if target is not None:
            self.folder_edit.setText(str(target.parent))
            self.filename_edit.setText(target.name)
        self.folder_edit.setEnabled(not overwrite)
        self.filename_edit.setEnabled(not overwrite or self.single_source)
        self.choose_folder_button.setEnabled(not overwrite)
        self._refresh_preview()

    def _target(self):
        name = self.filename_edit.text().strip()
        if not name or name in (".", "..") or any(character in name for character in ("/", "\\")):
            raise ValueError("Enter a filename only; select the folder above.")
        if not name.lower().endswith(".csv"):
            raise ValueError("The filename must end with .csv.")
        if (re.search(r'[<>:"|?*\x00-\x1f]', name) or name.endswith((".", " "))
                or re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", name, re.I)):
            raise ValueError("Choose a CSV filename that works on both Mac and Windows (no reserved names or punctuation).")
        directories = self.locations.directories()
        folder = str(directories[0]) if directories and self.mode.currentData() != "overwrite" else self.folder_edit.text().strip()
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
                if self.single_source:
                    self.overwrite_radio.setEnabled(not self.read_only)
        except ValueError:
            pass
        self._refresh_preview()

    def _refresh_preview(self):
        try:
            target = self._target()
            with self._location_scope():
                targets = self.editor._gt_output_targets(target)
                if any(self.editor._gt_path_read_only(path) for path in targets):
                    raise ValueError("Built-in GT is read only. Choose a folder outside the application.")
            sync = self.locations.enabled.isChecked()
            self.folder_edit.setEnabled(not sync and self.mode.currentData() != "overwrite")
            self.choose_folder_button.setEnabled(not sync and self.mode.currentData() != "overwrite")
            if sync and self.mode.currentData() != "overwrite" and self.folder_edit.text() != str(target.parent):
                self.folder_edit.blockSignals(True)
                self.folder_edit.setText(str(target.parent))
                self.folder_edit.blockSignals(False)
            self.target_label.setText(f"CSV path(s) · {len(targets)} location(s):\n" + "\n".join(map(str, targets)))
            self.target_label.setToolTip("\n".join(map(str, targets)))
            if self.mode.currentData() == "overwrite" and self.read_only:
                raise ValueError("Built-in GT cannot be overwritten.")
            saved_empty = self.editor._working_saved_fingerprints.get(self.editor.current_volume_index, "[]") != "[]"
            if not self.annotations and not self.cells and not saved_empty:
                raise ValueError("No cells to save on this frame.")
        except (ValueError, OSError) as exc:
            self.note.setText(str(exc))
            self.save_button.setEnabled(False)
            return
        self.save_button.setEnabled(True)
        self.save_button.setText(self.editor.multi_frame_save_button.text() if self.annotations
                                 else self.editor.normal_save_button.text())
        if self.mode.currentData() == "overwrite":
            self.save_button.setText("Overwrite & Rename GT CSV" if self.single_source else "Overwrite GT CSV")
            self.note.setText(f"Update source: {self.primary}\n"
                             + ("Save your edits using the filename shown above; the old source filename will be removed after a successful save."
                                if self.single_source else "Only this connected lineage group will be saved. Other original CSV files are kept."))
        else:
            self.note.setText("Save a new CSV here. Other frames and original CSV files stay unchanged.\n"
                             "Nothing is written until you click the save button.")
        if len(targets) > 1:
            self.note.setText(self.note.text() + "\nAll locations must succeed. On a write failure all changes are rolled back and edits remain unsaved.")

    def _choose_folder(self):
        selected = choose_directory(self, "Choose CSV save folder", "initializer_output", self.folder_edit.text())
        if selected:
            self.folder_edit.setText(selected)

    def _save(self):
        try:
            with self._location_scope():
                self._save_with_locations()
        except (OSError, ValueError, RuntimeError) as exc:
            self.editor._mark_initializer_dirty(immediate=True)
            QtWidgets.QMessageBox.warning(self, "CSV not saved", str(exc))

    def _save_with_locations(self):
        e = self.editor
        try:
            if self._context() != self._snapshot:
                raise ValueError("The dataset, frame or cells changed while this dialog was open. Close it and press Ctrl/Command+S again to review the new result.")
            target = self._target()
            overwrite = self.mode.currentData() == "overwrite"
            if e._gt_path_read_only(target) or (overwrite and self.read_only):
                raise ValueError("Built-in GT is read only. Save a new CSV outside the application.")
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
            e._mark_initializer_dirty(immediate=True)
            QtWidgets.QMessageBox.warning(self, "CSV not saved", str(exc))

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
