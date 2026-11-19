"""Native Qt version of the Uiverse button reference by Javierrocadev.

Soft violet and rose lights move on hover, without a web view, blur effect,
layout animation or volume redraw. See resources/notices/UiverseSaveButton.txt.
"""
from __future__ import annotations

import os

from PyQt5 import QtCore, QtGui, QtWidgets
from .native_glass import NativeGlassRegion
from .visual_style import fancy_effects_enabled, visual_style_controller


class GlowSaveButton(QtWidgets.QPushButton):
    """Keep native button actions and accessibility; animate only this face."""

    def __init__(self, text="", parent=None, *, glow_colors=("#a855f7", "#fda4af")):
        super().__init__(text, parent)
        if len(glow_colors) != 2 or not all(QtGui.QColor(color).isValid() for color in glow_colors):
            raise ValueError("A glow button needs two valid colors")
        self._glow_colors = tuple(QtGui.QColor(color).name() for color in glow_colors)
        self._material = NativeGlassRegion(self, role="sync_button")
        self._progress = 0.0
        self._hovered = False
        self._keyboard_focus = False
        self._motion_enabled = os.environ.get("CELL_GENESIS_REDUCE_MOTION", "0") != "1"
        self._animation = QtCore.QPropertyAnimation(self, b"hoverProgress", self)
        self._animation.setEasingCurve(QtCore.QEasingCurve.InOutCubic)
        self.setMinimumHeight(54)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        # Global QPushButton styles must not paint a square behind our corners.
        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0; }")
        visual_style_controller().styleChanged.connect(self._visual_style_changed)

    def _visual_style_changed(self, *_args):
        self._animate_to_target()
        self.update()

    @QtCore.pyqtProperty(float)
    def hoverProgress(self):
        return self._progress

    @hoverProgress.setter
    def hoverProgress(self, value):
        self._progress = max(0.0, min(1.0, float(value)))
        self.update()

    def setMotionEnabled(self, enabled):
        self._motion_enabled = bool(enabled)
        self._animate_to_target()

    def _animate_to_target(self):
        target = float(self.isEnabled() and (self._hovered or self._keyboard_focus))
        self._animation.stop()
        if not fancy_effects_enabled():
            self.hoverProgress = 0.0
            return
        if not self._motion_enabled or not self.isVisible():
            self.hoverProgress = target
            return
        self._animation.setDuration(max(1, round(300 * abs(target - self._progress))))
        self._animation.setStartValue(self._progress)
        self._animation.setEndValue(target)
        self._animation.start()

    def _reset_motion(self):
        self._hovered = self._keyboard_focus = False
        self._animation.stop()
        self.hoverProgress = 0.0

    def enterEvent(self, event):
        self._hovered = True
        self._animate_to_target()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self._animate_to_target()
        super().leaveEvent(event)

    def focusInEvent(self, event):
        self._keyboard_focus = event.reason() in (QtCore.Qt.TabFocusReason, QtCore.Qt.BacktabFocusReason)
        self._animate_to_target()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self._keyboard_focus = False
        self._animate_to_target()
        super().focusOutEvent(event)

    def hideEvent(self, event):
        self._reset_motion()
        super().hideEvent(event)

    def changeEvent(self, event):
        if event.type() == QtCore.QEvent.EnabledChange and not self.isEnabled():
            self._reset_motion()
        super().changeEvent(event)

    def event(self, event):
        if event.type() == QtCore.QEvent.WindowDeactivate:
            self._reset_motion()
        return super().event(event)

    def sizeHint(self):
        return QtCore.QSize(super().sizeHint().width() + 32, 54)

    def minimumSizeHint(self):
        # Long lineage labels must not force the floating panel off the canvas.
        return QtCore.QSize(140, 54)

    @staticmethod
    def _mix(first, second, amount):
        a, b = QtGui.QColor(first), QtGui.QColor(second)
        return QtGui.QColor(*(round(x + (y - x) * amount) for x, y in zip(a.getRgb(), b.getRgb())))

    @staticmethod
    def _light(painter, center, radius, color):
        gradient = QtGui.QRadialGradient(center, radius)
        tint = QtGui.QColor(color)
        for position, opacity in ((0.0, 0.96), (0.3, 0.80), (0.58, 0.35), (1.0, 0.0)):
            tint.setAlphaF(opacity)
            gradient.setColorAt(position, tint)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(gradient)
        painter.drawEllipse(center, radius, radius)

    def paintEvent(self, event):
        if not fancy_effects_enabled():
            self._paint_minimal()
            return
        if self._material.update(QtCore.QRectF(self.rect()).adjusted(3, 3, -3, -3),
                                 text=self.text(), color=QtGui.QColor("#d9b0ff"),
                                 hovered=self._hovered or self._keyboard_focus, pressed=self.isDown(),
                                 details={"saveGlow": True, "fontSize": 15, "glowProgress": self._progress}):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        path = QtGui.QPainterPath()
        path.addRoundedRect(rect, 9, 9)
        progress = self._progress
        painter.save()
        painter.setClipPath(path)
        painter.fillPath(path, QtGui.QColor("#262626"))
        if not self.isEnabled():
            painter.setOpacity(0.30)
        height, right = rect.height(), rect.right()
        light_size = min(max(height, rect.width() * 0.20), height * 1.8)
        self._light(painter, QtCore.QPointF(right - light_size * (0.35 + 1.00 * progress),
                                          rect.top() + height * (0.23 + 0.35 * progress)),
                    light_size * (1.25 + 0.12 * progress), self._glow_colors[0])
        self._light(painter, QtCore.QPointF(right - light_size * (0.95 - 0.99 * progress),
                                          rect.top() + height * (0.84 - 0.04 * progress)),
                    light_size * 1.22, self._glow_colors[1])
        if self.isDown():
            painter.fillPath(path, QtGui.QColor(0, 0, 0, 40))
        painter.restore()
        border = self._mix("#d4d4d4", self._glow_colors[1], progress)
        text_color = self._mix("#fafafa", self._glow_colors[1], progress)
        if not self.isEnabled():
            border, text_color = QtGui.QColor("#68656d"), QtGui.QColor("#99969e")
        painter.setPen(QtGui.QPen(border, 1.1))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawPath(path)
        if self.hasFocus():
            painter.setPen(QtGui.QPen(text_color, 1, QtCore.Qt.DotLine))
            painter.drawRoundedRect(rect.adjusted(4, 4, -4, -4), 6, 6)
        font = QtGui.QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        metrics = QtGui.QFontMetricsF(font)
        label = metrics.elidedText(self.text(), QtCore.Qt.ElideRight, int(rect.width() - 30))
        baseline = (rect.top() + rect.bottom() - metrics.height()) / 2 + metrics.ascent() - 2
        left = rect.left() + 14
        if self.isDown():
            baseline += 1
        painter.setPen(text_color)
        painter.drawText(QtCore.QPointF(left, baseline), label)
        painter.setPen(QtGui.QPen(text_color, 1.2 + 0.8 * progress))
        underline_y = baseline + 2.5 + 2 * progress
        painter.drawLine(QtCore.QPointF(left, underline_y),
                         QtCore.QPointF(left + metrics.horizontalAdvance(label), underline_y))

    def _paint_minimal(self):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        group = QtGui.QPalette.Active if self.isEnabled() else QtGui.QPalette.Disabled
        # Inline Fancy QSS can override a widget's text palette; the app's
        # theme palette remains the source of truth for Minimal contrast.
        palette = QtWidgets.QApplication.palette()
        fill = palette.color(group, QtGui.QPalette.Button)
        ink = palette.color(group, QtGui.QPalette.ButtonText)
        if self.isDown() or self.isChecked():
            fill = palette.color(group, QtGui.QPalette.Highlight)
            ink = palette.color(group, QtGui.QPalette.HighlightedText)
        elif self.isEnabled() and (self._hovered or self._keyboard_focus):
            fill = fill.lighter(112) if fill.lightness() < 128 else fill.darker(104)
        rect = QtCore.QRectF(self.rect()).adjusted(.75, .75, -.75, -.75)
        painter.setPen(QtGui.QPen(palette.color(group, QtGui.QPalette.Mid), 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, 6, 6)
        font = QtGui.QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(ink)
        label = QtGui.QFontMetrics(font).elidedText(self.text(), QtCore.Qt.ElideRight, max(0, int(rect.width() - 28)))
        painter.drawText(rect.adjusted(14, 0, -14, 0), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, label)
        if self.hasFocus():
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(ink, 1, QtCore.Qt.DotLine))
            painter.drawRoundedRect(rect.adjusted(4, 4, -4, -4), 4, 4)
