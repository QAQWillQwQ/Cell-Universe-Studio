"""AppKit material with the actions from Marcelo Dolza's Uiverse Join Button.

Reference: https://uiverse.io/marcelodolza/stupid-vampirebat-24
MIT attribution is bundled in resources/notices/UiverseJoinButton.txt.
No web view, graphics effect, layout animation or volume redraw is involved.
"""
from __future__ import annotations

import math
import os

from PyQt5 import QtCore, QtGui, QtWidgets
from .visual_style import fancy_effects_enabled, visual_style_controller


PALETTES = {
    'purple': ('#f4b1fd', '#c389f2', '#8e26e2', '#5e2b83', '#ffe7ff'),
    'cyan': ('#a2f6ff', '#39bcd5', '#076887', '#063c59', '#effdff'),
    'amber': ('#ffe6aa', '#ffca68', '#f29916', '#945014', '#382008'),
}


class _SculptedMotion:
    """Finite interaction animation; idle, hidden and disabled widgets have no timer."""

    def _init_sculpted(self, tone, glyph):
        self.tone = tone
        self.glyph = glyph
        self.split_edge = ''
        self._hovered = False
        self._motion_enabled = os.environ.get('CELL_GENESIS_REDUCE_MOTION', '0') != '1'
        self._effect = ''
        self._clock = QtCore.QElapsedTimer()
        self._motion_timer = QtCore.QTimer(self)
        self._motion_timer.setInterval(33)
        self._motion_timer.timeout.connect(self._motion_tick)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMinimumHeight(46)
        self.pressed.connect(lambda: self._start_motion('click'))
        visual_style_controller().styleChanged.connect(self._visual_style_changed)

    def _visual_style_changed(self, *_args):
        if not fancy_effects_enabled():
            self._stop_motion()
        self.update()

    def setMotionEnabled(self, enabled):
        self._motion_enabled = bool(enabled)
        if not enabled:
            self._stop_motion()

    def _start_motion(self, effect):
        if not fancy_effects_enabled() or not self._motion_enabled or not self.isEnabled() or not self.isVisible():
            return
        self._effect = effect
        self._clock.start()
        self._motion_timer.start()
        self.update()

    def _stop_motion(self):
        self._motion_timer.stop()
        self._effect = ''
        self.update()

    def _motion_tick(self):
        if not fancy_effects_enabled() or not self.isVisible() or not self.isEnabled() or self._clock.elapsed() >= 850:
            self._stop_motion()
        else:
            self.update()  # Only this small QWidget is invalidated.

    def enterEvent(self, event):
        self._hovered = True
        self._start_motion('hover')
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self._stop_motion()
        super().leaveEvent(event)

    def hideEvent(self, event):
        self._hovered = False
        self._stop_motion()
        super().hideEvent(event)

    def changeEvent(self, event):
        if event.type() == QtCore.QEvent.EnabledChange and not self.isEnabled():
            self._hovered = False
            self._stop_motion()
        super().changeEvent(event)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if event.reason() in (QtCore.Qt.TabFocusReason, QtCore.Qt.BacktabFocusReason):
            self._start_motion('hover')
        self.update()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.update()

    def event(self, event):
        if event.type() == QtCore.QEvent.WindowDeactivate:
            self._hovered = False
            self._stop_motion()
        return super().event(event)

    def sizeHint(self):
        hint = super().sizeHint()
        return QtCore.QSize(max(hint.width(), self.fontMetrics().horizontalAdvance(self.text()) + 48),
                            max(46, hint.height()))

    def _face_path(self, rect):
        path = QtGui.QPainterPath()
        path.setFillRule(QtCore.Qt.WindingFill)
        path.addRoundedRect(rect, 11, 11)
        # Shared seam has square corners; outside corners stay rounded.
        if self.split_edge == 'left':
            path.addRect(QtCore.QRectF(rect.right() - 11, rect.top(), 11, rect.height()))
        elif self.split_edge == 'right':
            path.addRect(QtCore.QRectF(rect.left(), rect.top(), 11, rect.height()))
        return path.simplified()

    def paintEvent(self, event):
        from .native_glass import NativeGlassRegion
        region = getattr(self, "_native_material", None)
        if region is None:
            region = self._native_material = NativeGlassRegion(self)
        face = QtCore.QRectF(self.rect()).adjusted(1., 4., -1., -4.)
        color = QtGui.QColor(PALETTES[self.tone][2])
        symbol = "chevron.down" if self.glyph == "menu" else "arrow.right" if self.glyph == "arrow" else ""
        if region.update(face, text=self.text().replace("&", ""), symbol=symbol,
                         color=color, active=self.isChecked(), hovered=self._hovered,
                         pressed=self.isDown()):
            return
        self._paint_minimal()

    def _paint_minimal(self):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        # Fancy split-button QSS intentionally fixes white text. Use the app's
        # semantic palette here so that old inline styles cannot make the
        # professional light theme draw white text on a white face.
        palette = QtWidgets.QApplication.palette()
        group = QtGui.QPalette.Active if self.isEnabled() else QtGui.QPalette.Disabled
        fill = palette.color(group, QtGui.QPalette.Button)
        ink = palette.color(group, QtGui.QPalette.ButtonText)
        border = palette.color(group, QtGui.QPalette.Mid)
        if self.isDown() or self.isChecked():
            fill = palette.color(group, QtGui.QPalette.Highlight)
            ink = palette.color(group, QtGui.QPalette.HighlightedText)
        elif self._hovered and self.isEnabled():
            fill = fill.lighter(112) if fill.lightness() < 128 else fill.darker(104)
        face = QtCore.QRectF(self.rect()).adjusted(.75, 3.75, -.75, -3.75)
        painter.setPen(QtGui.QPen(border, 1))
        painter.setBrush(fill)
        painter.drawPath(self._face_path(face))
        self._paint_content(painter, face, ink, 0)
        if self.hasFocus():
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(ink, 1, QtCore.Qt.DotLine))
            painter.drawPath(self._face_path(face.adjusted(3, 3, -3, -3)))

    def _paint_content(self, painter, face, ink, progress):
        if self.glyph == 'menu':
            center = face.center()
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(ink)
            painter.drawPolygon(QtGui.QPolygonF([
                center + QtCore.QPointF(-4, -2), center + QtCore.QPointF(4, -2),
                center + QtCore.QPointF(0, 3)]))
            return
        area = face.adjusted(12, 2, -12, -2)
        icon_width = self.iconSize().width() + 5 if not self.icon().isNull() else 0
        glyph_width = 18 if self.glyph == 'arrow' else 0
        font = QtGui.QFont(self.font())
        font.setWeight(QtGui.QFont.DemiBold)
        metrics = QtGui.QFontMetricsF(font)
        text = self.text().replace('&&', '\0').replace('&', '').replace('\0', '&')
        text = metrics.elidedText(text, QtCore.Qt.ElideRight, max(0, int(area.width() - icon_width - glyph_width)))
        width = metrics.horizontalAdvance(text)
        x = area.center().x() - (width + icon_width + glyph_width) / 2
        if icon_width:
            icon_rect = QtCore.QRect(int(x), int(area.center().y() - self.iconSize().height() / 2),
                                    self.iconSize().width(), self.iconSize().height())
            mode = QtGui.QIcon.Normal if self.isEnabled() else QtGui.QIcon.Disabled
            if fancy_effects_enabled():
                self.icon().paint(painter, icon_rect, QtCore.Qt.AlignCenter, mode)
            else:
                # The bundled replay icon is pale cyan for its Fancy face.
                # Keep its alpha/shape but use the same readable ink as text.
                icon = self.icon().pixmap(self.iconSize(), mode).copy()
                tint = QtGui.QPainter(icon)
                tint.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
                tint.fillRect(icon.rect(), ink)
                tint.end()
                painter.drawPixmap(icon_rect, icon)
            x += icon_width
        painter.save()
        painter.setClipRect(area)
        painter.setFont(font)
        baseline = area.center().y() + (metrics.ascent() - metrics.descent()) / 2
        for i, character in enumerate(text):
            # A small bounded wave preserves the actual label, including Running...
            phase = max(0., min(1., (progress - i / max(1, len(text)) * .30) / .45))
            bounce = -2.2 * math.sin(phase * math.pi) if self._effect else 0.
            point = QtCore.QPointF(x + metrics.horizontalAdvance(text[:i]), baseline + bounce)
            shadow = QtGui.QColor(PALETTES[self.tone][3])
            shadow.setAlpha(120 if self.isEnabled() else 0)
            if fancy_effects_enabled():
                painter.setPen(shadow)
                painter.drawText(point + QtCore.QPointF(0, 1), character)
            painter.setPen(ink)
            painter.drawText(point, character)
        if glyph_width:
            x += width + 8
            travel = 3 * math.sin(progress * math.pi) if self._effect else 0
            y = area.center().y()
            painter.setPen(QtGui.QPen(ink, 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
            painter.drawLine(QtCore.QPointF(x + travel, y), QtCore.QPointF(x + 9 + travel, y))
            painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x + 5 + travel, y - 4),
                QtCore.QPointF(x + 9 + travel, y), QtCore.QPointF(x + 5 + travel, y + 4)]))
        painter.restore()


class SculptedActionButton(_SculptedMotion, QtWidgets.QPushButton):
    def __init__(self, text='', parent=None, *, tone='purple', glyph='arrow'):
        super().__init__(text, parent)
        self._init_sculpted(tone, glyph)


class SculptedMenuButton(_SculptedMotion, QtWidgets.QToolButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_sculpted('purple', 'menu')

