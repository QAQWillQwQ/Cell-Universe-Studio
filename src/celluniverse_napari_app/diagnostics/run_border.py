"""Rotating conic gradients along the live panel, with no backing over the glass."""
import os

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


class RunBorder(QtWidgets.QWidget):

    def __init__(self, panel):
        super().__init__(panel)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self._running = False
        self._motion = os.environ.get("CELL_GENESIS_REDUCE_MOTION") != "1"
        self._clock = QtCore.QElapsedTimer()
        self._track = QtGui.QPainterPath()
        self._rotation = 0.0
        self._painted_rotation = None
        self._surface = QtGui.QImage()
        self._rim = QtGui.QRegion()
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(40)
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
        # for an entire run. Avoid repainting its background border at 25 Hz.
        app = QtWidgets.QApplication.instance()
        window = self.window()
        active = (self._motion and self.isVisible() and not window.isMinimized()
                  and app.applicationState() == QtCore.Qt.ApplicationActive
                  and app.focusWindow() is window.windowHandle())
        if active and not self._timer.isActive():
            self._timer.start()
        elif not active:
            self._timer.stop()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def resizeEvent(self, event):
        self._track = QtGui.QPainterPath()
        edge = QtCore.QRectF(self.rect()).adjusted(3, 3, -3, -3)
        if not edge.isEmpty():
            self._track.addRoundedRect(edge, 12, 12)
        # Keep the running log and the rest of the panel out of repaint requests.
        self._rim = QtGui.QRegion(self.rect()) - QtGui.QRegion(self.rect().adjusted(36, 36, -36, -36))
        # The glow is soft. Paint it once at logical resolution even on Retina
        # displays; Qt still paints the adjacent text and controls at full resolution.
        self._surface = QtGui.QImage(self.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
        self._painted_rotation = None
        super().resizeEvent(event)

    def _advance(self):
        elapsed = self._clock.elapsed() if self._motion and self._clock.isValid() else 0
        self._rotation = (elapsed % 4000) * 360 / 4000
        self.update(self._rim)

    def paintEvent(self, event):
        if self._surface.isNull():
            return
        if self._rotation != self._painted_rotation:
            self._draw_rim()
            self._painted_rotation = self._rotation
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        painter.setClipRegion(self._rim)
        painter.drawImage(0, 0, self._surface)

    def _draw_rim(self):
        self._surface.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(self._surface)
        painter.setClipRegion(self._rim)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setBrush(QtCore.Qt.NoBrush)
        center = QtCore.QRectF(self.rect()).center()
        for angle, stops, strokes in _BORDER_LAYERS:
            # CSS angles start at twelve o'clock and increase clockwise. Qt
            # starts at three o'clock and progresses counterclockwise.
            gradient = QtGui.QConicalGradient(center, (90 - angle - self._rotation) % 360)
            gradient.setStops([(1 - pos, color) for pos, color in reversed(stops)])
            brush = QtGui.QBrush(gradient)
            for width, opacity in strokes:
                painter.setPen(QtGui.QPen(brush, width))
                painter.setOpacity(opacity)
                painter.drawPath(self._track)
