"""The small dialog used to write one observation about selected cells."""

from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets

from .diagnostics import PRESET_OBSERVATIONS
from ..ui.liquid_glass import paint_liquid_glass, widget_uses_dark_glass


class PresetChip(QtWidgets.QPushButton):
    """One click shortcut for an observation people write over and over."""

    def __init__(self, text: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setCheckable(False)
        self.setAttribute(QtCore.Qt.WA_Hover, True)
        metrics = QtGui.QFontMetrics(self.font())
        self.setMinimumHeight(28)
        self.setMinimumWidth(min(320, metrics.horizontalAdvance(text) + 26))

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        dark = widget_uses_dark_glass(self)
        body = QtCore.QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        accent = self.palette().color(QtGui.QPalette.Highlight)
        tint = QtGui.QColor(accent)
        tint.setAlpha(120 if self.isDown() else (78 if self.underMouse() else 40))
        paint_liquid_glass(
            painter,
            body,
            body.height() / 2.0,
            dark=dark,
            tint=tint,
            pressed=self.isDown(),
        )
        painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
        painter.drawText(
            QtCore.QRectF(self.rect()).adjusted(10.0, 0.0, -10.0, 0.0),
            QtCore.Qt.AlignCenter,
            self.text(),
        )


class DiagnosticLabelDialog(QtWidgets.QDialog):
    """Write what was seen about the cells that are currently selected.

    The selected cells are listed by name and coordinate right in the dialog,
    because the whole point of the feature is that the person and the model
    agree on which cells are being discussed. Showing them here is the last
    chance to catch a mis-click before it is written down as fact.
    """

    def __init__(
        self,
        cell_summaries: list[str],
        parent: QtWidgets.QWidget | None = None,
        *,
        initial_text: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Describe what you see")
        self.setModal(True)
        self.setMinimumWidth(520)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(11)

        heading = QtWidgets.QLabel(
            f"{len(cell_summaries)} cell{'s' if len(cell_summaries) != 1 else ''} selected"
        )
        heading.setObjectName("DiagnosticHeading")
        layout.addWidget(heading)

        cells = QtWidgets.QPlainTextEdit("\n".join(cell_summaries))
        cells.setObjectName("DiagnosticCellList")
        cells.setReadOnly(True)
        cells.setMaximumHeight(96)
        cells.setToolTip("The cells this observation will be attached to")
        layout.addWidget(cells)

        presets_label = QtWidgets.QLabel("Common observations")
        presets_label.setObjectName("MutedLabel")
        layout.addWidget(presets_label)

        presets = QtWidgets.QWidget()
        preset_layout = QtWidgets.QGridLayout(presets)
        preset_layout.setContentsMargins(0, 0, 0, 0)
        preset_layout.setHorizontalSpacing(6)
        preset_layout.setVerticalSpacing(6)
        for position, text in enumerate(PRESET_OBSERVATIONS):
            chip = PresetChip(text, presets)
            chip.clicked.connect(
                lambda _checked=False, value=text: self._apply_preset(value)
            )
            preset_layout.addWidget(chip, position // 2, position % 2)
        layout.addWidget(presets)

        self.observation = QtWidgets.QPlainTextEdit(initial_text)
        self.observation.setObjectName("DiagnosticObservation")
        self.observation.setPlaceholderText(
            "What did you see? Plain words are fine, this goes straight to the model."
        )
        self.observation.setMinimumHeight(84)
        layout.addWidget(self.observation)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        self._save_button = buttons.button(QtWidgets.QDialogButtonBox.Save)
        self._save_button.setText("Add label")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.observation.textChanged.connect(self._sync_save_enabled)
        self._sync_save_enabled()
        self.observation.setFocus(QtCore.Qt.OtherFocusReason)

    def _apply_preset(self, value: str) -> None:
        existing = self.observation.toPlainText().strip()
        # Append rather than replace. Several presets often apply at once, and
        # silently discarding what was already typed would be worse than a
        # slightly long line.
        self.observation.setPlainText(f"{existing}\n{value}" if existing else value)
        self.observation.moveCursor(QtGui.QTextCursor.End)
        self.observation.setFocus(QtCore.Qt.OtherFocusReason)

    def _sync_save_enabled(self) -> None:
        self._save_button.setEnabled(bool(self.observation.toPlainText().strip()))

    def observation_text(self) -> str:
        return self.observation.toPlainText().strip()


class DiagnosticLabelManager(QtWidgets.QDialog):
    """Edit labels already written on this frame.

    Everything is done on a working copy and only handed back on accept, so
    cancelling leaves the session exactly as it was. Each row carries the same
    colour its cells are ringed with on the canvas, which is the whole point:
    a ring on screen and a row here are obviously the same label.
    """

    attachRequested = QtCore.pyqtSignal(int)

    def __init__(
        self,
        notes,
        *,
        selection_summary=None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        from copy import deepcopy

        from .diagnostics import note_color

        self._note_color = note_color
        self._notes = deepcopy(list(notes))
        self._selection_summary = list(selection_summary or [])
        self._loading = False

        self.setWindowTitle("Manage diagnostic labels")
        self.setModal(True)
        self.setMinimumSize(720, 460)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        left = QtWidgets.QVBoxLayout()
        left.setSpacing(8)
        left.addWidget(QtWidgets.QLabel("Labels on this frame"))
        self.note_list = QtWidgets.QListWidget()
        self.note_list.setObjectName("DiagnosticNoteList")
        self.note_list.setMinimumWidth(250)
        self.note_list.currentRowChanged.connect(self._load_note)
        left.addWidget(self.note_list, 1)
        self.delete_button = QtWidgets.QPushButton("Delete label")
        self.delete_button.setObjectName("DestructiveButton")
        self.delete_button.clicked.connect(self._delete_note)
        left.addWidget(self.delete_button)
        layout.addLayout(left, 0)

        right = QtWidgets.QVBoxLayout()
        right.setSpacing(8)
        self.heading = QtWidgets.QLabel()
        self.heading.setObjectName("DiagnosticHeading")
        right.addWidget(self.heading)

        right.addWidget(QtWidgets.QLabel("Observation"))
        self.observation = QtWidgets.QPlainTextEdit()
        self.observation.setObjectName("DiagnosticObservation")
        self.observation.setMinimumHeight(110)
        self.observation.textChanged.connect(self._store_observation)
        right.addWidget(self.observation)

        right.addWidget(QtWidgets.QLabel("Cells in this label"))
        self.cell_list = QtWidgets.QListWidget()
        self.cell_list.setObjectName("DiagnosticCellList")
        self.cell_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        right.addWidget(self.cell_list, 1)

        cell_buttons = QtWidgets.QHBoxLayout()
        self.remove_cell_button = QtWidgets.QPushButton("Remove selected cells")
        self.remove_cell_button.clicked.connect(self._remove_cells)
        cell_buttons.addWidget(self.remove_cell_button)
        self.attach_button = QtWidgets.QPushButton(
            f"Add the {len(self._selection_summary)} cell"
            f"{'s' if len(self._selection_summary) != 1 else ''} picked on canvas"
        )
        self.attach_button.setEnabled(bool(self._selection_summary))
        self.attach_button.clicked.connect(self._attach_selection)
        cell_buttons.addWidget(self.attach_button)
        cell_buttons.addStretch(1)
        right.addLayout(cell_buttons)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        right.addWidget(buttons)
        layout.addLayout(right, 1)

        self._reload_list()

    def result_notes(self):
        return self._notes

    def _swatch(self, index: int) -> QtGui.QIcon:
        pixmap = QtGui.QPixmap(14, 14)
        pixmap.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 150), 1.0))
        painter.setBrush(QtGui.QColor(self._note_color(index)))
        painter.drawEllipse(QtCore.QRectF(1.5, 1.5, 11.0, 11.0))
        painter.end()
        return QtGui.QIcon(pixmap)

    def _reload_list(self, *, select: int = 0) -> None:
        self._loading = True
        try:
            self.note_list.clear()
            for index, note in enumerate(self._notes):
                first_line = (note.observation or "").splitlines()[0] if note.observation else "(empty)"
                item = QtWidgets.QListWidgetItem(
                    self._swatch(index),
                    f"{first_line[:38]}   ·   {len(note.cells)} cell"
                    f"{'s' if len(note.cells) != 1 else ''}",
                )
                self.note_list.addItem(item)
        finally:
            self._loading = False
        if self._notes:
            self.note_list.setCurrentRow(min(max(0, select), len(self._notes) - 1))
        else:
            self._load_note(-1)

    def _current_note(self):
        row = self.note_list.currentRow()
        if 0 <= row < len(self._notes):
            return row, self._notes[row]
        return -1, None

    def _load_note(self, row: int) -> None:
        self._loading = True
        try:
            _index, note = self._current_note()
            has_note = note is not None
            self.observation.setEnabled(has_note)
            self.cell_list.setEnabled(has_note)
            self.remove_cell_button.setEnabled(has_note)
            self.delete_button.setEnabled(has_note)
            self.attach_button.setEnabled(has_note and bool(self._selection_summary))
            self.cell_list.clear()
            if not has_note:
                self.heading.setText("No labels")
                self.observation.setPlainText("")
                return
            self.heading.setText(
                f"Label {row + 1} of {len(self._notes)}   ·   "
                f"{len(note.cells)} cell{'s' if len(note.cells) != 1 else ''}"
            )
            self.observation.setPlainText(note.observation)
            for cell in note.cells:
                self.cell_list.addItem(
                    f"{cell.name}  ·  x {cell.x:.1f}  y {cell.y:.1f}  z {cell.z:.1f}"
                )
        finally:
            self._loading = False

    def _store_observation(self) -> None:
        if self._loading:
            return
        row, note = self._current_note()
        if note is None:
            return
        note.observation = self.observation.toPlainText()
        item = self.note_list.item(row)
        if item is not None:
            first_line = (note.observation or "").splitlines()[0] if note.observation else "(empty)"
            item.setText(
                f"{first_line[:38]}   ·   {len(note.cells)} cell"
                f"{'s' if len(note.cells) != 1 else ''}"
            )

    def _remove_cells(self) -> None:
        row, note = self._current_note()
        if note is None:
            return
        doomed = {index.row() for index in self.cell_list.selectedIndexes()}
        if not doomed:
            return
        note.cells = [
            cell for index, cell in enumerate(note.cells) if index not in doomed
        ]
        self._reload_list(select=row)

    def _delete_note(self) -> None:
        row, note = self._current_note()
        if note is None:
            return
        del self._notes[row]
        self._reload_list(select=max(0, row - 1))

    def _attach_selection(self) -> None:
        row, note = self._current_note()
        if note is None:
            return
        # The editor owns the live cell objects, so it does the appending and
        # this dialog is told to reread rather than inventing cells of its own.
        self.attachRequested.emit(row)
        self.accept()
