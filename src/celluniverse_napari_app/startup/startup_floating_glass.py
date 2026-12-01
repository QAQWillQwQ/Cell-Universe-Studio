"""Assemble the three words from individually refracting, floating letters."""
import ctypes
from dataclasses import dataclass
import json
import math
import random
import time

from PyQt5 import QtCore, QtGui, QtWidgets

from ..ui import native_growing_glass
from ..ui.native_glass import _has_cocoa_window, glass_effects_enabled
from .startup_clear_glass import StartupSplash as GlassSplash, _diagnostic


WIDTH, HEIGHT = 1000, 510
ASSEMBLY_SECONDS = 2.35


@dataclass
class Letter:
    path: QtGui.QPainterPath
    x: float
    y: float
    dx: float
    dy: float
    angle: float
    delay: float

    def pose(self, seconds):
        t = min(1., max(0., (seconds - self.delay) / 1.52))
        rest = (1. - t) ** 3
        arc = math.sin(math.pi * t) * rest
        return (self.x + self.dx * rest + self.dy * .34 * arc,
                self.y + self.dy * rest - self.dx * .22 * arc,
                self.angle * rest, 1. + .32 * rest, min(1., t * 3.6))


def _wordmark():
    """Set type on shared baselines before assigning each letter a flight."""
    rng = random.Random(501)
    letters = []
    for text, size, baseline, tracking in (("Cell Universe", 114, 265, .4),
                                           ("Studio", 54, 347, 9.)):
        font = QtGui.QFont("Baskerville")
        font.setStyleHint(QtGui.QFont.Serif)
        font.setPixelSize(size)
        font.setWeight(QtGui.QFont.DemiBold)
        metrics = QtGui.QFontMetricsF(font)
        row = []
        for i, char in enumerate(text):
            if char.isspace():
                continue
            path = QtGui.QPainterPath()
            path.addText(0, 0, font, char)
            # Start at the character advance on the shaped baseline (includes kerning).
            x = metrics.horizontalAdvance(text[:i + 1]) - metrics.horizontalAdvance(char) + i * tracking
            row.append(path.translated(x, baseline))
        bounds = row[0].boundingRect()
        for path in row[1:]:
            bounds = bounds.united(path.boundingRect())
        for i, path in enumerate(row):
            center = path.boundingRect().center()
            word = (0 if i < 4 else 1) if size == 114 else 2
            direction = (-1., 1., (-1.) ** i)[word]
            dx = direction * rng.uniform(50, 128)
            dy = (-1.) ** (i + word) * rng.uniform(48, 124)
            delay = (.03, .17, .39)[word] + rng.uniform(0., .31)
            letters.append(Letter(path.translated(-center), WIDTH / 2 + center.x() - bounds.center().x(),
                                  center.y(), dx, dy, rng.uniform(-35, 35), delay))
    return letters


def _commands(path):
    commands = []
    i = 0
    while i < path.elementCount():
        point = path.elementAt(i)
        if point.type == QtGui.QPainterPath.CurveToElement:
            second, end = path.elementAt(i + 1), path.elementAt(i + 2)
            commands.append([2, point.x, point.y, second.x, second.y, end.x, end.y])
            i += 3
        else:
            commands.append([int(point.type), point.x, point.y])
            i += 1
    return commands


def _install(surface, letters):
    if not _has_cocoa_window() or not glass_effects_enabled():
        return None
    lib = native_growing_glass._load_bridge(surface)
    if lib is None:
        return None
    try:
        lib.CGSInstallFloatingGlass.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.CGSInstallFloatingGlass.restype = ctypes.c_int32
        lib.CGSUpdateFloatingGlass.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int32]
        lib.CGSUpdateFloatingGlass.restype = None
        lib.CGSRemoveFloatingGlass.argtypes = [ctypes.c_void_p]
        lib.CGSRemoveFloatingGlass.restype = None
        paths = json.dumps([_commands(letter.path) for letter in letters]).encode()
        if lib.CGSInstallFloatingGlass(int(surface.winId()), paths) == 2:
            return lib
    except (AttributeError, OSError) as error:
        _diagnostic("floating_bridge_unavailable", detail=str(error))
    return None


class StartupSplash(GlassSplash):
    def __init__(self, icon_path=None, *, style=None, theme=None):
        app = QtWidgets.QApplication.instance()
        style = style or app.property("cellGenesisVisualStyle") or "fancy"
        super().__init__(icon_path, style="minimal", theme=theme)
        self.style = style
        self._native = None
        self._last_native_poses = None
        self._letters = _wordmark()
        self._surface.setObjectName("startupFloatingLetterSurface")
        screen = app.screenAt(QtGui.QCursor.pos()) or app.primaryScreen()
        available = screen.availableGeometry() if screen else QtCore.QRect(0, 0, 1440, 900)
        width = min(1100, int(.83 * available.width()), int(.82 * available.height() * WIDTH / HEIGHT))
        self.setFixedSize(width, round(width * HEIGHT / WIDTH))
        self.move(available.center() - self.rect().center())
        self._surface.setGeometry(self.rect())
        self._timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._timer.setInterval(16)
        rng = random.Random(430)
        self._dust = [(rng.uniform(115, 885), rng.uniform(98, 410), rng.random() * 6.3)
                      for _ in range(38)]
        self._poses = [letter.pose(0.) for letter in self._letters]

    def _attach_material(self):
        if self.isVisible() and self._native is None:
            self._native = _install(self._surface, self._letters)
            self._last_native_poses = None
            self.native_glass_result = 2 if self._native else 0
            self.setProperty("nativeGlyphGlassResult", self.native_glass_result)
            _diagnostic("floating_material", material="native per letter" if self._native else "vector")
            self._tick()

    def hideEvent(self, event):
        if self._native is not None:
            self._native.CGSRemoveFloatingGlass(int(self._surface.winId()))
            self._native = None
            self.native_glass_result = 0
        super().hideEvent(event)

    def _tick(self):
        elapsed = max(0., time.monotonic() - self._started)
        self.visual_progress = min(100., 100. * elapsed / ASSEMBLY_SECONDS)
        self._poses = [letter.pose(elapsed) for letter in self._letters]
        if self._native is not None and self._poses != self._last_native_poses:
            values = (ctypes.c_double * (len(self._letters) * 5))(
                *(v for pose in self._poses for v in pose))
            self._native.CGSUpdateFloatingGlass(int(self._surface.winId()), values, len(self._letters))
            self._last_native_poses = self._poses
        if self.visual_progress == 100. and self._timer.interval() != 40:
            self._timer.setInterval(40)  # Only the slow ambient light still moves.
        self._surface.update()
        if self._complete and elapsed >= ASSEMBLY_SECONDS + .2:
            self.close()

    def _paint_scene(self, p, rect, progress, seconds):
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        scale = min(rect.width() / WIDTH, rect.height() / HEIGHT)
        p.translate(rect.center())
        p.scale(scale, scale)
        p.translate(-WIDTH / 2, -HEIGHT / 2)
        pulse = .5 + .5 * math.sin(1.9 * seconds)
        # The outer canvas is transparent. Two very soft pools of light pick
        # up the wallpaper around the moving type without drawing a panel.
        p.setPen(QtCore.Qt.NoPen)
        for x, y, hue in ((420, 254, (9, 85, 131)), (604, 265, (17, 132, 128))):
            haze = QtGui.QRadialGradient(x, y, 222.)
            haze.setColorAt(0, QtGui.QColor(*hue, int(50 + 8 * pulse)))
            haze.setColorAt(1, QtGui.QColor(*hue, 0))
            p.setBrush(haze)
            p.drawEllipse(QtCore.QPointF(x, y), 222, 222)
        for x, y, phase in self._dust:
            p.setBrush(QtGui.QColor(135, 255, 244, int(44 + 25 * math.sin(seconds + phase))))
            p.drawEllipse(QtCore.QPointF(x + 5 * math.sin(seconds * .24 + phase),
                                         y + 8 * math.cos(seconds * .34 + phase)), .9, .9)
        reveal = min(1., max(0., (seconds - .19) / 1.48))
        span = 320 * (1. - (1. - reveal) ** 3)
        p.setBrush(QtCore.Qt.NoBrush)
        if span > .1:
            for y, width in ((146, span), (373, span * .60)):
                line = QtGui.QLinearGradient(500 - width, y, 500 + width, y)
                for pos, alpha in ((0, 0), (.07, 174), (.5, 215), (.93, 174), (1, 0)):
                    line.setColorAt(pos, QtGui.QColor(108, 250, 232, alpha))
                p.setPen(QtGui.QPen(QtGui.QBrush(line), 1.4))
                p.drawLine(QtCore.QLineF(500 - width, y, 500 + width, y))
        for letter, pose in zip(self._letters, self._poses):
            x, y, angle, magnification, opacity = pose
            if opacity <= 0.:
                continue
            p.save()
            p.translate(x, y)
            p.rotate(angle)
            p.scale(magnification, magnification)
            p.setOpacity(opacity)
            p.setBrush(QtCore.Qt.NoBrush)
            for width, glow in ((9., 10), (5., 22), (2.6, 65)):
                p.setPen(QtGui.QPen(QtGui.QColor(36, 255, 222, glow), width))
                p.drawPath(letter.path)
            bounds = letter.path.boundingRect()
            if self.native_glass_result != 2:
                ink = QtGui.QLinearGradient(bounds.topLeft(), bounds.bottomRight())
                for stop, color in ((0., '#e1fff9'), (.38, '#befff5'), (.47, '#62bfae'),
                                    (.53, '#e7fffe'), (.62, '#94e8e0'), (1., '#399fba')):
                    ink.setColorAt(stop, QtGui.QColor(color))
                p.setBrush(ink)
            edge = QtGui.QLinearGradient(bounds.topLeft(), bounds.bottomRight())
            edge.setColorAt(0., QtGui.QColor(232, 255, 250, 247))
            edge.setColorAt(.45, QtGui.QColor(84, 236, 221, 205))
            edge.setColorAt(1., QtGui.QColor(27, 104, 137, 226))
            p.setPen(QtGui.QPen(QtGui.QBrush(edge), 1.2))
            p.drawPath(letter.path)
            p.restore()
        p.restore()


def run_splash_process(arguments=None):
    from .startup_growing_glass import run_splash_process as run
    return run(arguments, splash_factory=StartupSplash, design="floating")
