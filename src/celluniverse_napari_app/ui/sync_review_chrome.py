"""Floating review controls: AppKit material, ordinary Qt input ownership."""
from PyQt5 import QtCore, QtGui, QtWidgets

from .native_glass import NativeGlassRegion
from .frame_number_input import FrameNumberInput
from .value_controls import MeasuredIntegerSlider


class ReviewGlassPanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._material = NativeGlassRegion(self, role="sync_toolbar")
        self.setAutoFillBackground(False)

    def paintEvent(self, event):
        if self._material.update(self.rect()):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(self.palette().color(QtGui.QPalette.Mid))
        painter.setBrush(self.palette().color(QtGui.QPalette.Window))
        painter.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 16, 16)


class ReviewGlassButton(QtWidgets.QPushButton):
    def __init__(self, text, symbol="", parent=None):
        super().__init__(text, parent)
        self.symbol = symbol
        self._material = NativeGlassRegion(self, role="sync_button")
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.setAttribute(QtCore.Qt.WA_Hover)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.pressed.connect(self.update)
        self.released.connect(self.update)
        self.toggled.connect(self.update)

    def sizeHint(self):
        width = self.fontMetrics().horizontalAdvance(self.text())
        return QtCore.QSize(int(width * 1.15) + (46 if self.symbol else 28), 36)

    def minimumSizeHint(self):
        return self.sizeHint()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event):
        if self._material.update(QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1),
                                 text=self.text(), symbol=self.symbol,
                                 active=self.isChecked(), pressed=self.isDown(),
                                 hovered=self.underMouse() or self.hasFocus(),
                                 details={"fontSize": 12}):
            return
        super().paintEvent(event)


class ReviewGlassLabel(QtWidgets.QLabel):
    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._material = NativeGlassRegion(self, role="sync_label")
        self.setTextFormat(QtCore.Qt.PlainText)
        self.setWordWrap(False)
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)

    def paintEvent(self, event):
        if self._material.update(self.rect(), text=self.text(),
                                 details={"fontSize": 12, "alignment": "left"}):
            return
        painter = QtGui.QPainter(self)
        painter.setFont(self.font())
        painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
        text = self.fontMetrics().elidedText(self.text(), QtCore.Qt.ElideRight, self.width())
        painter.drawText(self.rect(), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, text)


class ReviewGlassContourSlider(MeasuredIntegerSlider):
    """Keep the original hit geometry and measured value; replace paint only."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._track = NativeGlassRegion(self, role="timeline_track")
        self._handle = NativeGlassRegion(self, role="timeline_handle")
        self._value_label = NativeGlassRegion(self, role="sync_label")

    def paintEvent(self, event):
        left, right, y = self._track_geometry()
        x = self._position_for_value(self.value())
        fraction = (self.value() - self._minimum) / (self._maximum - self._minimum)
        track = self._track.update(QtCore.QRectF(left, y-2, right-left, 4), details={"fraction": fraction})
        handle = self._handle.update(QtCore.QRectF(x-8, y-8, 16, 16),
                                    active=True, pressed=self._dragging, hovered=self.underMouse())
        label = self._value_label.update(QtCore.QRectF(max(0, min(x-22, self.width()-44)), 23, 44, 18),
                                        text=self._format_value(), details={"fontSize": 10, "alignment": "center"})
        if track and handle and label:
            return
        self._track.hide()
        self._handle.hide()
        self._value_label.hide()
        super().paintEvent(event)


class ReviewGlassFrameInput(FrameNumberInput):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._material = NativeGlassRegion(self, role="sync_input")
        self.textChanged.connect(self.update)
        self.selectionChanged.connect(self.update)
        self.cursorPositionChanged.connect(self.update)

    def paintEvent(self, event):
        if self._material.update(self.rect(), text=self.text(), active=self.hasFocus(),
                                 details={"fontSize": 12, "inputFocused": self.hasFocus(),
                                          "selectionStart": self.selectionStart(),
                                          "selectionLength": len(self.selectedText()),
                                          "caretPosition": self.cursorPosition()}):
            return
        super().paintEvent(event)
