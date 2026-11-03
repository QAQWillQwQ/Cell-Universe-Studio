"""A bounded state switch with real AppKit track and thumb materials.

The Uiverse design's blue OFF and green ON identity remains. Qt retains the
same drag and click behavior; no luminous bead, scan line or fake glass is
painted. Attribution: resources/notices/UiverseHolographicToggle.txt.
"""
from __future__ import annotations

import os
from PyQt5 import QtCore, QtGui, QtWidgets
from .liquid_glass import widget_uses_dark_glass
from .visual_style import fancy_effects_enabled, visual_style_controller


class HolographicToggle(QtWidgets.QPushButton):
    def __init__(self, checked=True, parent=None):
        super().__init__(parent)
        self.setObjectName('LiquidDisplayToggle')
        self.setCheckable(True)
        super().setChecked(bool(checked))
        self._knob_position = float(bool(checked))
        self._hovered = False
        self._press_point = None
        self._dragging = False
        self._motion_enabled = os.environ.get('CELL_GENESIS_REDUCE_MOTION', '0') != '1'
        self._animation = QtCore.QPropertyAnimation(self, b'knobPosition', self)
        self._animation.setDuration(360)
        self._animation.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self.toggled.connect(self._state_changed)
        self.setFixedSize(78, 32)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setAccessibleDescription('Blue OFF, green ON. Click, drag, or press Space to toggle.')
        visual_style_controller().styleChanged.connect(self._visual_style_changed)
        self._visual_style_changed()

    def _visual_style_changed(self, *_args):
        if not fancy_effects_enabled():
            self._settle()
        self.setAccessibleDescription('Click, drag, or press Space to toggle ON or OFF.')
        self.update()

    def setFixedSize(self, *args):
        self._preferred_size = QtCore.QSize(args[0]) if len(args) == 1 else QtCore.QSize(*args)
        super().setFixedSize(*args)

    def sizeHint(self):
        # A generic QPushButton stylesheet can reset the minimum height during
        # polish; its text-derived size hint must not squash this painted ball.
        return QtCore.QSize(getattr(self, '_preferred_size', QtCore.QSize(78, 32)))

    def minimumSizeHint(self):
        return self.sizeHint()

    def _get_position(self):
        return self._knob_position

    def _set_position(self, value):
        self._knob_position = max(0., min(1., float(value)))
        self.update()

    knobPosition = QtCore.pyqtProperty(float, _get_position, _set_position)

    def setChecked(self, checked):
        changed = self.isChecked() != bool(checked)
        super().setChecked(bool(checked))
        # The editor intentionally blocks signals while synchronizing layers.
        # That must still update the visual position without emitting toggled.
        if hasattr(self, '_animation') and ((self.signalsBlocked() and changed) or not self.isVisible()):
            self._settle()

    def setMotionEnabled(self, enabled):
        self._motion_enabled = bool(enabled)
        if not enabled:
            self._settle()

    def _settle(self):
        self._animation.stop()
        self.knobPosition = float(self.isChecked())

    def _state_changed(self, checked):
        self._animation.stop()
        if fancy_effects_enabled() and self._motion_enabled and self.isVisible() and self.isEnabled():
            self._animation.setStartValue(self._knob_position)
            self._animation.setEndValue(float(checked))
            self._animation.start()
        else:
            self._settle()

    def enterEvent(self, event):
        self._hovered = True
        if self._animation.state() != QtCore.QAbstractAnimation.Running:
            self._state_changed(self.isChecked())
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def hideEvent(self, event):
        self._hovered = False
        self._press_point = None
        self._dragging = False
        self._settle()
        super().hideEvent(event)

    def changeEvent(self, event):
        if event.type() == QtCore.QEvent.EnabledChange and not self.isEnabled():
            self._press_point = None
            self._dragging = False
            self._settle()
        super().changeEvent(event)

    def event(self, event):
        if event.type() == QtCore.QEvent.WindowDeactivate and hasattr(self, '_animation'):
            self._settle()
        return super().event(event)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.isEnabled():
            self._press_point = event.pos()
            self._dragging = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press_point is not None and event.buttons() & QtCore.Qt.LeftButton:
            if (event.pos() - self._press_point).manhattanLength() >= QtWidgets.QApplication.startDragDistance():
                self._dragging = True
            if self._dragging:
                self._animation.stop()
                diameter = self.height() - 6.
                self.knobPosition = (event.pos().x() - 3. - diameter / 2) / max(1., self.width() - 6. - diameter)
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._dragging:
            self._press_point = None
            self._dragging = False
            self.setDown(False)
            inside = self.rect().contains(event.pos())
            if inside:
                self.setChecked(self._knob_position >= .5)
            self._state_changed(self.isChecked())
            self.released.emit()
            if inside:
                self.clicked.emit(self.isChecked())
            event.accept()
            return
        self._press_point = None
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        from .native_glass import NativeGlassRegion
        region = getattr(self, "_native_material", None)
        if region is None:
            region = self._native_material = NativeGlassRegion(self)
            self._native_thumb = NativeGlassRegion(self)
        track = QtCore.QRectF(2., 2., self.width() - 4., self.height() - 4.)
        color = QtGui.QColor("#22c55e" if self.isChecked() else "#38bdf8")
        diameter = self.height() - 10.
        x = 5. + self._knob_position * (self.width() - 10. - diameter)
        thumb = QtCore.QRectF(x, 5., diameter, diameter)
        native_track = region.update(track, color=color, active=self.isChecked(),
                                     hovered=self._hovered, pressed=self.isDown())
        native_thumb = self._native_thumb.update(thumb, symbol="checkmark" if self.isChecked() else "minus",
                                                color=color, active=self.isChecked(),
                                                hovered=self._hovered, pressed=self.isDown())
        if native_track and native_thumb:
            return
        region.hide()
        self._native_thumb.hide()
        self._paint_minimal()

    def _paint_minimal(self):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        dark = widget_uses_dark_glass(self)
        if not self.isEnabled():
            painter.setOpacity(.48)
        track = QtCore.QRectF(2, 2, self.width() - 4, self.height() - 4)
        checked = self.isChecked()
        fill = QtGui.QColor(('#245e48' if dark else '#d9ece2') if checked
                           else ('#34373d' if dark else '#e3e7ed'))
        if self.isDown():
            fill = fill.darker(115)
        elif self._hovered:
            fill = fill.lighter(110)
        border = QtGui.QColor('#94a3b8' if dark else '#68778b')
        painter.setPen(QtGui.QPen(border, 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        diameter = self.height() - 10
        x = 5 + self._knob_position * (self.width() - 10 - diameter)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor('#f5f7fa' if dark else '#3d4a5d'))
        painter.drawEllipse(QtCore.QRectF(x, 5, diameter, diameter))
        text_rect = QtCore.QRectF(track)
        if checked:
            text_rect.setRight(self.width() - diameter - 8)
        else:
            text_rect.setLeft(diameter + 8)
        font = QtGui.QFont(self.font())
        font.setBold(True)
        font.setPixelSize(max(9, min(12, round(self.height() * .32))))
        painter.setFont(font)
        painter.setPen(QtGui.QColor('#f3f5f7' if dark else '#182033'))
        painter.drawText(text_rect, QtCore.Qt.AlignCenter, 'ON' if checked else 'OFF')
        if self.hasFocus():
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(border, 1, QtCore.Qt.DotLine))
            painter.drawRoundedRect(track.adjusted(2, 2, -2, -2), 10, 10)
