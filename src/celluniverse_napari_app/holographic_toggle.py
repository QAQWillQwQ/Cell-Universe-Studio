"""Native, bounded-motion adaptation of the Uiverse switch by reglobby.

The supplied design's blue OFF / green ON track, luminous core and scan line
are painted locally, never through a web view or a GL graphics effect.
Attribution: resources/notices/UiverseHolographicToggle.txt.
"""
from __future__ import annotations

import os
from PyQt5 import QtCore, QtGui, QtWidgets
from .liquid_glass import widget_uses_dark_glass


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
        if self._motion_enabled and self.isVisible() and self.isEnabled():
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
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        dark = widget_uses_dark_glass(self)
        position = self._knob_position
        accent = QtGui.QColor(0, round(150 + 70 * position), round(255 - 115 * position))
        if not self.isEnabled():
            painter.setOpacity(.52)
        track = QtCore.QRectF(2., 2., self.width() - 4., self.height() - 4.)
        radius = track.height() / 2
        painter.setBrush(QtCore.Qt.NoBrush)
        for width, alpha in ((4., 12), (2., 30)):
            halo = QtGui.QColor(accent)
            halo.setAlpha(alpha + (8 if self._hovered else 0))
            painter.setPen(QtGui.QPen(halo, width))
            painter.drawRoundedRect(track, radius, radius)
        fill = QtGui.QLinearGradient(track.topLeft(), track.bottomLeft())
        if dark:
            fill.setColorAt(0., QtGui.QColor(7, round(22 + 9 * position), round(40 - 15 * position)))
            fill.setColorAt(.48, QtGui.QColor(17, round(42 + 7 * position), round(62 - 20 * position)))
            fill.setColorAt(1., QtGui.QColor(4, round(15 + 9 * position), round(25 - 11 * position)))
        else:
            fill.setColorAt(0., QtGui.QColor(89, round(116 + 12 * position), round(138 - 20 * position)))
            fill.setColorAt(.48, QtGui.QColor(145, round(167 + 7 * position), round(184 - 21 * position)))
            fill.setColorAt(1., QtGui.QColor(83, round(111 + 11 * position), round(130 - 22 * position)))
        rim = QtGui.QColor(accent)
        rim.setAlpha(135)
        painter.setPen(QtGui.QPen(rim, .8))
        painter.setBrush(fill)
        painter.drawRoundedRect(track, radius, radius)
        # Recessed upper rim and the dashed energy track.
        inset = track.adjusted(1.2, 1.2, -1.2, -1.2)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(QtGui.QColor(0, 10, 25, 55), 1.5))
        painter.drawRoundedRect(inset, radius - 1, radius - 1)
        line = QtGui.QColor(accent)
        line.setAlpha(105)
        pen = QtGui.QPen(line, .7, QtCore.Qt.DashLine)
        pen.setDashPattern([3, 7])
        painter.setPen(pen)
        painter.drawLine(QtCore.QPointF(track.left() + 5, track.center().y()),
                         QtCore.QPointF(track.right() - 5, track.center().y()))
        diameter = self.height() - 6.
        center = QtCore.QPointF(3. + diameter / 2 + position * (self.width() - 6. - diameter), self.height() / 2)
        font = QtGui.QFont(self.font())
        font.setBold(True)
        font.setPixelSize(max(9, min(12, round(self.height() * .32))))
        font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, .7)
        painter.setFont(font)
        text_rect = QtCore.QRectF(track)
        if self.isChecked():
            text_rect.setLeft(track.left() + 5)
            text_rect.setRight(self.width() - diameter - 6)
            label = 'ON'
        else:
            text_rect.setLeft(diameter + 6)
            text_rect.setRight(track.right() - 5)
            label = 'OFF'
        ink = QtGui.QColor(('#6af5b9' if dark else '#034e2d') if self.isChecked()
                           else ('#65beff' if dark else '#064c80'))
        painter.setPen(ink)
        painter.drawText(text_rect, QtCore.Qt.AlignCenter, label)
        ball = QtCore.QRectF(center.x() - diameter / 2, center.y() - diameter / 2, diameter, diameter)
        gradient = QtGui.QRadialGradient(center, diameter * .58)
        gradient.setColorAt(0., QtGui.QColor(3, round(46 + 41 * position), round(92 - 50 * position)))
        gradient.setColorAt(.72, QtGui.QColor(0, round(49 + 49 * position), round(96 - 55 * position)))
        gradient.setColorAt(.96, accent.darker(110))
        gradient.setColorAt(1., accent)
        painter.setBrush(gradient)
        painter.setPen(QtGui.QPen(accent.lighter(115), .7))
        painter.drawEllipse(ball)
        painter.save()
        clip = QtGui.QPainterPath()
        clip.addEllipse(ball.adjusted(.5, .5, -.5, -.5))
        painter.setClipPath(clip)
        core = QtGui.QRadialGradient(center, diameter * .41)
        core.setColorAt(0., QtGui.QColor(225, 255, 255, 200))
        core.setColorAt(.42, QtGui.QColor(147, 232, 255, 145) if position < .5 else QtGui.QColor(142, 255, 208, 145))
        glow = QtGui.QColor(accent)
        glow.setAlpha(0)
        core.setColorAt(1., glow)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(core)
        painter.drawEllipse(center, diameter * .43, diameter * .43)
        phase = self._animation.currentTime() / self._animation.duration() if self._animation.state() == QtCore.QAbstractAnimation.Running else .78
        scan_y = ball.top() + diameter * (.15 + .72 * phase)
        scan = QtGui.QLinearGradient(ball.left(), 0, ball.right(), 0)
        scan.setColorAt(0., glow)
        scan.setColorAt(.5, QtGui.QColor(190, 250, 255, 150))
        scan.setColorAt(1., glow)
        painter.fillRect(QtCore.QRectF(ball.left(), scan_y, diameter, 1.4), scan)
        for x, y in ((.29, .23), (.63, .18), (.77, .56)):
            painter.setBrush(QtGui.QColor(180, 245, 255, 85))
            painter.drawEllipse(QtCore.QPointF(ball.left() + diameter * x, ball.top() + diameter * y), .35, .35)
        painter.restore()
        if self.hasFocus():
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(accent.lighter(140), 1., QtCore.Qt.DotLine))
            painter.drawRoundedRect(track.adjusted(2., 2., -2., -2.), radius - 2, radius - 2)
        painter.end()
