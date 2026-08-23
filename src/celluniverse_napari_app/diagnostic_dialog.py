"""The small dialog used to write one observation about selected cells."""

from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets

from .diagnostics import PRESET_OBSERVATIONS
from .liquid_glass import paint_liquid_glass, widget_uses_dark_glass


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
