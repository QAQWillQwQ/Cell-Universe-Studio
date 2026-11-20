"""Config action inspired by cssbuttons-io's Uiverse purple glow reference.

The face alone participates in layout. Native light extends into the parent
without changing the hit target or creating another native window.
"""
from PyQt5 import QtCore, QtGui
from .glow_save_button import GlowSaveButton
from .native_glass import NativeGlassRegion, measure_native_button_width
from .visual_style import fancy_effects_enabled


class ConfigGlowButton(GlowSaveButton):
    def __init__(self, text="Choose config", parent=None):
        super().__init__(text, parent)
        self._material = NativeGlassRegion(self, role="config_glow")
        self.setMinimumHeight(36)
        self.setSizePolicy(self.sizePolicy().Fixed, self.sizePolicy().Fixed)
        self._material.allow_parent_overflow = True
        self.pressed.connect(self.update)
        self.released.connect(self.update)

    def _animate_to_target(self):
        target = float(self.isEnabled() and (self._hovered or self._keyboard_focus))
        self._animation.stop()
        if not fancy_effects_enabled() or not self._motion_enabled or not self.isVisible():
            self.hoverProgress = target if fancy_effects_enabled() else 0.
            return
        self._animation.setDuration(max(1, round(300 * abs(target - self._progress))))
        self._animation.setStartValue(self._progress)
        self._animation.setEndValue(target)
        self._animation.start()

    def sizeHint(self):
        native = measure_native_button_width(self, self.text(), "", 13.) or 0
        return QtCore.QSize(max(int(native + 16), QtGui.QFontMetrics(self.font()).horizontalAdvance(self.text()) + 24), 36)

    def minimumSizeHint(self):
        return self.sizeHint()

    def faceRect(self):
        return QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)

    def hitButton(self, point):
        return self.faceRect().contains(QtCore.QPointF(point))

    def paintEvent(self, event):
        if not fancy_effects_enabled():
            self._material.hide()
            return super().paintEvent(event)
        if self._material.update(QtCore.QRectF(self.rect()).adjusted(-24, -22, 24, 34), text=self.text(), color=QtGui.QColor('#d9b0ff'),
                                 hovered=self._hovered, pressed=self.isDown(),
                                 details={'glowProgress': self._progress, 'fontSize': 13}):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self.paintGlow(painter)

    def paintGlow(self, painter):
        """Same padded composition for non-AppKit rendering and preview."""
        rect = self.faceRect()
        progress = self._progress
        if not self.isEnabled():
            painter.setOpacity(.3)
        spread = 12 if self.isDown() else 18 + 4 * progress
        # Broad exterior light and a separate flattened reflection below.
        painter.setBrush(QtCore.Qt.NoBrush)
        for i in range(int(spread), 0, -1):
            color = QtGui.QColor('#bf7bff'); color.setAlphaF(.018 + .035 * (1-i/spread))
            painter.setPen(QtGui.QPen(color, 2*i))
            painter.drawRoundedRect(rect, 12, 12)
        glow = QtGui.QRadialGradient(QtCore.QPointF(rect.center().x(), rect.bottom()+15), rect.width()*.55)
        glow.setColorAt(0, QtGui.QColor(191,123,255,70)); glow.setColorAt(1, QtGui.QColor(191,123,255,0))
        painter.save(); painter.translate(0, rect.bottom()+15); painter.scale(1,.22)
        painter.translate(0,-(rect.bottom()+15)); painter.setPen(QtCore.Qt.NoPen); painter.setBrush(glow)
        painter.drawEllipse(QtCore.QPointF(rect.center().x(),rect.bottom()+15),rect.width()*.55,rect.width()*.55); painter.restore()
        painter.setPen(QtGui.QPen(QtGui.QColor('#d9b0ff'), 3))
        painter.setBrush(self._mix('#643d88','#d9b0ff',progress))
        painter.drawRoundedRect(rect,12,12)
        painter.setBrush(QtCore.Qt.NoBrush)
        for i in range(1,11):
            color=QtGui.QColor('#e7ceff'); color.setAlphaF(.15*(1-i/11)*(1-progress))
            painter.setPen(QtGui.QPen(color,2)); painter.drawRoundedRect(rect.adjusted(i,i,-i,-i),max(2,12-i),max(2,12-i))
        painter.setPen(self._mix('#d9b0ff','#643d88',progress)); painter.setFont(self.font())
        painter.drawText(rect,QtCore.Qt.AlignCenter,self.text())
