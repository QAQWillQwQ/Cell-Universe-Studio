"""Editable save roots, shared by the keyboard and button save sheet."""
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from ..runtime.file_dialog_history import choose_directory
from . import gt_save_roots


class SaveLocations(QtWidgets.QGroupBox):
    changed = QtCore.pyqtSignal()

    def __init__(self, editor, parent=None):
        super().__init__("Save locations", parent)
        self.editor = editor
        layout = QtWidgets.QVBoxLayout(self)
        self.enabled = QtWidgets.QCheckBox("Sync copies to other dataset folders")
        error = ""
        try:
            roots = gt_save_roots.load_roots(editor.settings)
        except ValueError as exc:
            roots, error = (), str(exc)
        self.enabled.setChecked(bool(roots) or bool(error))
        layout.addWidget(self.enabled)
        self.roots = QtWidgets.QListWidget()
        self.roots.setAccessibleName("GT save roots")
        self.roots.setMaximumHeight(94)
        for root in roots:
            self.roots.addItem(str(root))
        layout.addWidget(self.roots)
        row = QtWidgets.QHBoxLayout()
        self.add_button = QtWidgets.QPushButton("Add root folder…")
        self.remove_button = QtWidgets.QPushButton("Remove selected")
        for button in (self.add_button, self.remove_button):
            button.setAutoDefault(False)
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        self.relative = QtWidgets.QLineEdit()
        self.relative.setPlaceholderText("Automatic dataset folder (or enter a relative folder)")
        self.relative.setAccessibleName("Dataset subfolder override")
        source = editor.volume_source_path or editor.volume_path
        if source:
            try:
                self.relative.setText(gt_save_roots.load_relative_directory(editor.settings, source))
            except ValueError as exc:
                # Keep the invalid value visible. An empty field means an
                # automatic folder, which would silently change its meaning
                # and enable saving before the user repaired the setting.
                from .annotation_paths import dataset_output_key
                self.relative.setText(str(editor.settings.value(dataset_output_key(source) + "/sync_relative", "") or ""))
                error += "\n" + str(exc)
        layout.addWidget(self.relative)
        note = QtWidgets.QLabel("Choose the parent containing all datasets. A resources folder uses its ground_truth child. "
                                "The folder choice is remembered after a successful save; the App's built-in library stays read only.")
        note.setWordWrap(True)
        layout.addWidget(note)
        if error:
            warning = QtWidgets.QLabel(error + "\nChoose the roots and dataset folder again before saving.")
            warning.setWordWrap(True)
            warning.setProperty("themeTextRole", "warning")
            layout.addWidget(warning)
        for control in (self.roots, self.add_button, self.remove_button, self.relative, note):
            control.setVisible(self.enabled.isChecked())
            self.enabled.toggled.connect(control.setVisible)
        self.enabled.toggled.connect(self.changed)
        self.relative.textChanged.connect(self.changed)
        self.add_button.clicked.connect(self._add)
        self.remove_button.clicked.connect(self._remove)

    def _add(self):
        folder = choose_directory(self, "Choose top level GT folder", "gt_sync_root", str(Path.home()))
        if not folder:
            return
        try:
            root = gt_save_roots.normalize_root(Path(folder))
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot use this folder", str(exc))
            return
        if str(root) not in [self.roots.item(i).text() for i in range(self.roots.count())]:
            self.roots.addItem(str(root))
        self.enabled.setChecked(True)
        self.changed.emit()

    def _remove(self):
        row = self.roots.currentRow()
        if row >= 0:
            self.roots.takeItem(row)
            self.changed.emit()

    def selected_roots(self):
        if not self.enabled.isChecked():
            return ()
        roots = tuple(Path(self.roots.item(i).text()) for i in range(self.roots.count()))
        if not roots:
            raise ValueError("Add at least one top level GT folder, or turn off sync to use one save folder.")
        return roots

    def directories(self):
        roots = self.selected_roots()
        if not roots:
            return ()
        source = self.editor.volume_source_path or self.editor.volume_path
        if source is None:
            raise ValueError("Open a dataset before selecting its GT folder.")
        return gt_save_roots.resolve_directories(
            roots, source, reference=getattr(self.editor, "_reference_gt_dataset", None),
            relative_subdirectory=self.relative.text().strip() or None)

    def remember(self):
        selected = self.selected_roots()
        relative = self.relative.text().strip() if selected else ""
        # Validate the optional mapping before changing any persisted root.
        # When sync is turned off it must not block an ordinary folder save.
        if selected:
            self.directories()
        gt_save_roots.store_roots(self.editor.settings, selected)
        source = self.editor.volume_source_path or self.editor.volume_path
        if source:
            gt_save_roots.store_relative_directory(self.editor.settings, source, relative)
