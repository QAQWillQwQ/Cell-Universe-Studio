"""Rotating conic gradients along the live panel, with no backing over the glass."""
from functools import lru_cache
import os

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from ..ui.visual_style import fancy_effects_enabled, visual_style_controller


# Each layer retains the angles and color stops of the search field. Transparent
# gaps let the Studio material through; the light streak uses its CSS brightness.
_CLEAR = QtGui.QColor(QtCore.Qt.transparent)
_DARK_EDGE = QtGui.QColor(28, 25, 28, 105)
_BLUE = QtGui.QColor("#402fb5")
_PINK = QtGui.QColor("#cf30aa")


def _bright(color):
    rgb = QtGui.QColor(color).getRgb()[:3]
    return QtGui.QColor(*(min(255, round(1.4 * channel)) for channel in rgb))


_BORDER_LAYERS = (
    # Multiple translucent strokes approximate each blur only on the thin rim.
    (60, ((0, _CLEAR), (.05, _BLUE), (.38, _CLEAR), (.50, _CLEAR), (.60, _PINK),
          (.87, _CLEAR), (1, _CLEAR)), ((60, .025), (40, .045), (24, .085), (12, .16), (6, .09))),
    (82, ((0, _CLEAR), (.05, QtGui.QColor("#18116a")), (.10, _CLEAR), (.50, _CLEAR),
          (.55, QtGui.QColor("#6e1b60")), (.60, _CLEAR), (1, _CLEAR)), ((9, .18), (5, .44))),
    (70, ((0, _DARK_EDGE), (.05, _BLUE), (.14, _DARK_EDGE), (.50, _DARK_EDGE),
          (.60, _PINK), (.64, _DARK_EDGE), (1, _DARK_EDGE)), ((3.6, .30), (2, 1))),
    (83, ((0, _CLEAR), (.04, _bright("#a099d8")), (.08, _CLEAR), (.50, _CLEAR),
          (.54, _bright("#dfa2da")), (.58, _CLEAR), (1, _CLEAR)), ((5, .12), (2.8, .30), (1.15, 1))),
)


_TURN = 2048  # Angular samples for one full revolution.
_RIM = 33     # 3 px inset plus the widest stroke's 30 px half width.


@lru_cache(maxsize=1)
def _rim_colors():
    """Unroll the conic gradients once. Each row is one pixel further from the line."""
    image = QtGui.QImage(_TURN, _RIM, QtGui.QImage.Format_ARGB32_Premultiplied)
    image.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(image)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    for angle, stops, strokes in _BORDER_LAYERS:
        start = angle * _TURN / 360
        gradient = QtGui.QLinearGradient(start, 0, start + _TURN, 0)
        gradient.setSpread(QtGui.QGradient.RepeatSpread)
        gradient.setStops(list(stops))
        for width, opacity in strokes:
            painter.setPen(QtGui.QPen(QtGui.QBrush(gradient), width))
            painter.setOpacity(opacity)
            painter.drawLine(0, 0, _TURN, 0)
    painter.end()
    # A second copy makes wraparound a simple offset for every pixel.
    pixels = np.frombuffer(image.constBits().asstring(image.sizeInBytes()), np.uint32)
    return np.tile(pixels.reshape(_RIM, _TURN), (1, 2)).ravel()


def _rim_indices(rect, width, height):
    """Precompute heading from twelve o'clock and distance to the rounded outline."""
    x = np.arange(rect.x(), rect.x() + rect.width(), dtype=np.float32) + .5 - width / 2
    y = np.arange(rect.y(), rect.y() + rect.height(), dtype=np.float32)[:, None] + .5 - height / 2
    heading = np.arctan2(x, -y) * (_TURN / (2 * np.pi))
    radius = min(12, (width - 6) / 2, (height - 6) / 2)
    dx = np.abs(x) - (width / 2 - 3 - radius)
    dy = np.abs(y) - (height / 2 - 3 - radius)
    # Straight sides inside the corner centres, circular arcs beyond them.
    distance = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)
    row = np.minimum(np.abs(distance - radius), _RIM - 1).astype(np.int32)
    return row * (2 * _TURN) + np.floor(heading).astype(np.int32) % _TURN


class RunBorder(QtWidgets.QWidget):

    def __init__(self, panel):
        super().__init__(panel)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self._running = False
        self._motion = os.environ.get("CELL_GENESIS_REDUCE_MOTION") != "1"
        self._clock = QtCore.QElapsedTimer()
        self._phase = 0
        self._strips = []
        self._rim = QtGui.QRegion()
        self._timer = QtCore.QTimer(self)
        self._timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._advance)
        self.hide()
        panel.installEventFilter(self)
        visual_style_controller().styleChanged.connect(self._sync_style)
        app = QtWidgets.QApplication.instance()
        app.focusWindowChanged.connect(self._sync_motion)
        app.applicationStateChanged.connect(self._sync_motion)

    def set_running(self, running):
        if self._running != running:
            self._running = running
            self._sync_style()

    def _sync_style(self):
        self.setVisible(self._running and fancy_effects_enabled())
        if self.isVisible():
            self.lower()

    def eventFilter(self, watched, event):
        if event.type() in (QtCore.QEvent.Show, QtCore.QEvent.Resize):
            self.setGeometry(watched.rect())
        return False

    def showEvent(self, event):
        self._clock.start()
        self._advance()
        super().showEvent(event)
        self._sync_motion()

    def _sync_motion(self, *_args):
        # A separate synchronized review window can cover the visible Monitor
        # for an entire run. Avoid repainting its background border.
        app = QtWidgets.QApplication.instance()
        window = self.window()
        active = (self._motion and self.isVisible() and not window.isMinimized()
                  and app.applicationState() == QtCore.Qt.ApplicationActive
                  and app.focusWindow() is window.windowHandle()
                  and self.visibleRegion().intersects(self._rim))
        if active and not self._timer.isActive():
            self._timer.start()
        elif not active:
            self._timer.stop()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def resizeEvent(self, event):
        # No backing or per-frame clear for the panel interior, even on Retina.
        self._rim = QtGui.QRegion(self.rect()) - QtGui.QRegion(self.rect().adjusted(_RIM, _RIM, -_RIM, -_RIM))
        self._strips.clear()
        if min(self.width(), self.height()) > 6:
            for rect in self._rim.rects():
                indices = _rim_indices(rect, self.width(), self.height())
                image = QtGui.QImage(rect.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
                self._strips.append((rect, indices, image))
        super().resizeEvent(event)

    def _advance(self):
        if not self.visibleRegion().intersects(self._rim):
            self._timer.stop()  # Scrolled offscreen. The next exposure restarts it.
            return
        elapsed = self._clock.elapsed() if self._motion and self._clock.isValid() else 0
        self._phase = _TURN - (elapsed % 4000) * _TURN // 4000
        self.update(self._rim)

    def paintEvent(self, event):
        if not event.region().intersects(self._rim):
            return
        if not self._timer.isActive():
            self._sync_motion()
        colors = _rim_colors()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        for rect, indices, image in self._strips:
            if event.region().intersects(rect):
                data = image.bits()
                data.setsize(image.sizeInBytes())
                pixels = np.frombuffer(data, np.uint32).reshape(indices.shape)
                pixels[:] = colors[indices + self._phase]
                painter.drawImage(rect.topLeft(), image)
