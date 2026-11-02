"""Native Qt adaptation of the Uiverse cyan/magenta card treatment.

Only the light rotates: rotating a wide preview itself would obscure nearby
cards. A reserved transparent gutter keeps the halo inside Qt's paint bounds.
No web renderer, native blur surface, or effect on the image subtree is needed.
"""

from __future__ import annotations

import math

from PyQt5 import QtCore, QtGui, QtWidgets

from .visual_style import fancy_effects_enabled, visual_style_controller


class GradientCardSurface(QtWidgets.QFrame):
    HALO_MARGIN = 18
    CONTENT_MARGIN = 24

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_Hover)
        self.setAutoFillBackground(False)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self._glow_progress = 0.0
        self._glow_hovered = False
        self._glow_motion_enabled = True
        self._glow_cache_key = None
        self._glow_cache = None
        self._glow_animation = QtCore.QVariantAnimation(self)
        self._glow_animation.setDuration(600)
        easing = QtCore.QEasingCurve(QtCore.QEasingCurve.BezierSpline)
        easing.addCubicBezierSegment(
            QtCore.QPointF(.175, .885), QtCore.QPointF(.32, 1.275),
            QtCore.QPointF(1, 1),
        )
        self._glow_animation.setEasingCurve(easing)
        self._glow_animation.valueChanged.connect(self._set_glow_progress)
        visual_style_controller().styleChanged.connect(self._visual_style_changed)

    @QtCore.pyqtSlot(str)
    def _visual_style_changed(self, _style):
        self._glow_animation.stop()
        self._glow_cache_key = None
        self._set_glow_progress(0.0)
        if fancy_effects_enabled():
            self._animate_glow()

    def changeEvent(self, event):
        if event.type() in (QtCore.QEvent.PaletteChange, QtCore.QEvent.StyleChange):
            self._glow_cache_key = None
            self.update()
        super().changeEvent(event)

    def set_native_glass_active(self, active):
        # Gallery's viewport lifecycle also manages these cards. The title
        # capsule still uses native glass, but the halo must remain Qt painted.
        pass

    def setMotionEnabled(self, enabled):
        if self._glow_motion_enabled == bool(enabled):
            return
        self._glow_motion_enabled = bool(enabled)
        if not enabled:
            self._glow_animation.stop()
            self._glow_hovered = False
            self._set_glow_progress(0.0)

    def _set_glow_progress(self, value):
        self._glow_progress = float(value)
        self.update()

    def _animate_glow(self):
        if not fancy_effects_enabled():
            self._glow_animation.stop()
            self._set_glow_progress(0.0)
            return
        target = float(self.isEnabled() and (self._glow_hovered or self.hasFocus()))
        if not self._glow_motion_enabled or not self.isVisible():
            target = 0.0
        self._glow_animation.stop()
        if abs(target - self._glow_progress) < .001:
            return
        self._glow_animation.setStartValue(self._glow_progress)
        self._glow_animation.setEndValue(target)
        self._glow_animation.start()

    def enterEvent(self, event):
        self._glow_hovered = True
        self._animate_glow()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._glow_hovered = False
        self._animate_glow()
        super().leaveEvent(event)

    def focusInEvent(self, event):
        self._animate_glow()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self._animate_glow()
        super().focusOutEvent(event)

    def hideEvent(self, event):
        self._glow_animation.stop()
        self._glow_hovered = False
        self._set_glow_progress(0.0)
        super().hideEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter, QtCore.Qt.Key_Space):
            if not event.isAutoRepeat() and getattr(self, "path_available", True):
                self.activated.emit(self.record)
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        del event
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), dpr, round(self._glow_progress, 4),
               self.isEnabled(), fancy_effects_enabled(), self.palette().cacheKey(), self.hasFocus())
        if key != self._glow_cache_key:
            self._glow_cache = self._render_surface(dpr)
            self._glow_cache_key = key
        painter = QtGui.QPainter(self)
        painter.drawPixmap(0, 0, self._glow_cache)
        painter.end()

    def _render_surface(self, dpr):
        canvas = QtGui.QPixmap(max(1, math.ceil(self.width() * dpr)),
                               max(1, math.ceil(self.height() * dpr)))
        canvas.setDevicePixelRatio(dpr)
        canvas.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(canvas)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(.45)
        inset = self.HALO_MARGIN
        rect = QtCore.QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        if not fancy_effects_enabled():
            painter.setBrush(self.palette().color(QtGui.QPalette.Window))
            border_role = QtGui.QPalette.Highlight if self.hasFocus() else QtGui.QPalette.Mid
            painter.setPen(QtGui.QPen(self.palette().color(border_role), 1.0))
            painter.drawRoundedRect(rect, 6, 6)
            painter.end()
            return canvas
        progress = self._glow_progress
        # Rotate in normalized card coordinates so a landscape card has the
        # same balanced cyan-to-magenta sweep as the portrait CSS reference.
        angle = math.radians(45 - 90 * progress)
        dx, dy = math.cos(angle) * .5, math.sin(angle) * .5
        center = QtCore.QPointF(.5, .5)
        gradient = QtGui.QLinearGradient(center - QtCore.QPointF(dx, dy),
                                         center + QtCore.QPointF(dx, dy))
        gradient.setCoordinateMode(QtGui.QGradient.ObjectBoundingMode)
        gradient.setColorAt(0, QtGui.QColor("#40c9ff"))
        gradient.setColorAt(.48, QtGui.QColor("#9470ff"))
        gradient.setColorAt(1, QtGui.QColor("#e81cff"))
        path = QtGui.QPainterPath()
        path.addRoundedRect(rect, 13, 13)
        painter.setBrush(QtCore.Qt.NoBrush)
        # Layered translucent strokes approximate a Gaussian halo without
        # QGraphicsEffect, which can interfere with native GIF child windows.
        strength = .55 + .35 * max(0, min(1, progress))
        for width in range(34, 2, -2):
            glow = QtGui.QLinearGradient(gradient)
            alpha = int(255 * .055 * strength * math.exp(-.5 * (width / (12 + 6 * progress)) ** 2))
            for stop, color in gradient.stops():
                color.setAlpha(max(0, min(255, alpha)))
                glow.setColorAt(stop, color)
            painter.setPen(QtGui.QPen(QtGui.QBrush(glow), width))
            painter.drawPath(path)
        painter.fillPath(path, QtGui.QColor("#05070b"))
        painter.setPen(QtGui.QPen(QtGui.QBrush(gradient), 2.6 + .6 * progress))
        painter.drawPath(path)
        painter.end()
        return canvas
