"""A live liquid fill inside supplied glass artwork, using only Qt at startup.

The PNGs are unchanged art layers, not progress frames. Qt draws the liquid,
meniscus, currents and bubbles through the title's alpha silhouette each frame.
This module intentionally does not import Napari, NumPy or algorithm runtimes.
"""
from __future__ import annotations

from .._locations import RESOURCE_ROOT

import argparse
import json
import math
from pathlib import Path
import queue
import random
import sys
import threading
import time

from PyQt5 import QtCore, QtGui, QtWidgets


ART_SIZE = QtCore.QSize(1672, 941)
ART_ROOT = RESOURCE_ROOT / "startup"
TITLE = "Cell Universe Studio"
# Coordinates refer to the supplied transparent asset. One independent liquid
# surface per text row makes both lines fill together instead of serially.
CHAMBERS = (QtCore.QRectF(35, 240, 1600, 259), QtCore.QRectF(390, 512, 900, 265))


def _fill_silhouette(image):
    """Derive the containment mask from real alpha, preserving letter counters.

    Low-alpha colored glow is not a vessel. A 3px inset keeps liquid behind the
    glass rim. No font substitution, automatic tracing or flood-fill closes the
    holes in e/o/d, and the user's original PNG is never rewritten.
    """
    alpha = image.convertToFormat(QtGui.QImage.Format_Alpha8)
    bits = alpha.constBits()
    bits.setsize(alpha.sizeInBytes())
    threshold = bytes(max(0, min(255, round((x - 155) * 255 / 65))) for x in range(256))
    data = bytes(bits).translate(threshold)
    mask_alpha = QtGui.QImage(data, alpha.width(), alpha.height(), alpha.bytesPerLine(),
                             QtGui.QImage.Format_Alpha8).copy()
    mask = QtGui.QImage(image.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
    mask.fill(QtCore.Qt.white)
    painter = QtGui.QPainter(mask)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_DestinationIn)
    painter.drawImage(0, 0, mask_alpha)
    painter.end()
    inset = mask.copy()
    painter = QtGui.QPainter(inset)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_DestinationIn)
    for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
        painter.drawImage(dx, dy, mask)
    painter.end()
    return inset


def _glass_highlights(image):
    """Keep strong source reflections while letting the empty vessel transmit.

    This is a presentation material, not a rewritten asset. The supplied art
    has silver midtones; drawing it opaque would hide the moving liquid.
    """
    source = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
    bits = source.constBits()
    bits.setsize(source.sizeInBytes())
    data = bytearray(bits)
    strength = [max(0., (x - 142) / 113) ** 2 for x in range(256)]
    for offset in range(0, len(data), 4):
        data[offset + 3] = round(data[offset + 3] * strength[max(data[offset:offset + 3])])
    return QtGui.QImage(data, source.width(), source.height(), source.bytesPerLine(),
                        QtGui.QImage.Format_RGBA8888).copy()


class StartupSplash(QtWidgets.QWidget):
    """Presentation only. Milestones come from the real editor process."""

    closed = QtCore.pyqtSignal()

    def __init__(self, icon_path=None, *, style=None, theme=None):
        flags = (QtCore.Qt.SplashScreen | QtCore.Qt.FramelessWindowHint
                 | QtCore.Qt.WindowStaysOnTopHint)
        super().__init__(None, flags)
        app = QtWidgets.QApplication.instance()
        self.style = str(style or app.property("cellGenesisVisualStyle") or "fancy")
        self.theme = str(theme or app.property("cellGenesisTheme") or "dark")
        if self.theme == "system":
            self.theme = "dark" if app.palette().color(QtGui.QPalette.Window).lightness() < 128 else "light"
        self.progress = 0
        self.visual_progress = 0.0
        self.stage = "Starting Studio"
        self._complete = False
        self._completion_time = None
        self._started = time.monotonic()
        self._last_tick = self._started
        self._phase_from = 0.0
        self._phase_started = self._started
        self._phase_duration = 0.45
        self.asset_error = ""
        self._glass = QtGui.QImage()
        self._background = QtGui.QImage()
        self._fill_mask = QtGui.QImage()
        self._highlights = QtGui.QImage()
        if self.style != "minimal":
            self._glass = QtGui.QImage(str(ART_ROOT / "glass_title.png"))
            self._background = QtGui.QImage(str(ART_ROOT / "background.png"))
            if self._glass.isNull() or self._background.isNull():
                self.asset_error = "Startup artwork is missing; using the readable minimal presentation"
                self.style = "minimal"
            else:
                self._fill_mask = _fill_silhouette(self._glass)
                self._highlights = _glass_highlights(self._glass)
        self._liquid = QtGui.QImage(ART_SIZE, QtGui.QImage.Format_ARGB32_Premultiplied)
        rng = random.Random(23)
        self._bubbles = [(rng.uniform(40, 1630), rng.random(), rng.uniform(1.6, 4.0),
                          rng.uniform(9, 19)) for _ in range(110)]
        self._stars = [(rng.random() * math.tau, rng.uniform(.86, 1.06), rng.uniform(.8, 1.8))
                       for _ in range(28)]
        self.setWindowTitle(TITLE)
        self.setAccessibleName(TITLE + " startup")
        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating)
        if icon_path is None:
            icon_path = ART_ROOT.parent / "CellGenesisStudio.png"
        if Path(icon_path).is_file():
            self.setWindowIcon(QtGui.QIcon(str(icon_path)))
        screen = app.primaryScreen()
        available = screen.availableGeometry() if screen else QtCore.QRect(0, 0, 1440, 900)
        width = min(1040, int(available.width() * .78), int(available.height() * .78 * 16 / 9))
        if self.style == "minimal":
            width = min(580, width)
        self.setFixedSize(width, round(width * 9 / 16))
        self.move(available.center() - self.rect().center())
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def set_progress(self, value, stage=""):
        if self._complete:
            return
        target = max(self.progress, min(99, max(0, int(value))))
        if target != self.progress:
            self._phase_from = self.visual_progress
            self._phase_started = time.monotonic()
            self.progress = target
        if stage:
            self.stage = str(stage)
        self.setAccessibleDescription(f"Startup {self.progress} percent. {self.stage}")
        self.update()

    def complete(self):
        if self._complete:
            return
        self._complete = True
        self.progress = 100
        self.stage = "Ready"
        self._phase_from = self.visual_progress
        self._phase_started = time.monotonic()
        self._phase_duration = .3
        self._completion_time = self._phase_started + .65
        self.setAccessibleDescription("Startup 100 percent. Ready")

    def abort(self):
        self.close()

    def showEvent(self, event):
        self._timer.start()
        super().showEvent(event)

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event):
        self._timer.stop()
        super().closeEvent(event)
        self.closed.emit()

    def _tick(self):
        now = time.monotonic()
        fraction = min(1.0, (now - self._phase_started) / self._phase_duration)
        eased = fraction * fraction * (3.0 - 2.0 * fraction)
        self.visual_progress = self._phase_from + (self.progress - self._phase_from) * eased
        self._last_tick = now
        self.update()
        if self._completion_time is not None and now >= self._completion_time:
            self.close()

    @staticmethod
    def _surface_y(chamber, value, x, seconds):
        fraction = max(0., min(1., value / 100.))
        # At the two endpoints the whole chamber is strictly empty/full.
        amplitude = 3.2 * min(1., fraction * 12, (1 - fraction) * 12)
        return (chamber.bottom() + 4 - (chamber.height() + 8) * fraction
                + amplitude * math.sin(x * .023 + seconds * 2.4)
                + amplitude * .4 * math.sin(x * .049 - seconds * 1.5))

    def _paint_liquid(self, value, seconds):
        self._liquid.fill(QtCore.Qt.transparent)
        if value <= 0:
            return self._liquid
        p = QtGui.QPainter(self._liquid)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        for chamber in CHAMBERS:
            wave = QtGui.QPainterPath()
            surface = QtGui.QPainterPath()
            for i, x in enumerate(range(int(chamber.left()), int(chamber.right()) + 5, 4)):
                y = self._surface_y(chamber, value, x, seconds)
                (surface.moveTo if i == 0 else surface.lineTo)(x, y)
            wave.addPath(surface)
            wave.lineTo(chamber.right() + 4, chamber.bottom() + 8)
            wave.lineTo(chamber.left(), chamber.bottom() + 8)
            wave.closeSubpath()
            # Each pigment band drifts slowly through the liquid, not through
            # the glass letter geometry. Every glyph shares the same progress.
            pigment = QtGui.QLinearGradient(chamber.left(), chamber.top(), chamber.right(), chamber.bottom())
            pigment.setColorAt(0, QtGui.QColor("#7806fa"))
            pigment.setColorAt(.25, QtGui.QColor("#ba36ff"))
            pigment.setColorAt(.52 + .06 * math.sin(seconds * .65), QtGui.QColor("#4710cc"))
            pigment.setColorAt(.76, QtGui.QColor("#17e964"))
            pigment.setColorAt(1, QtGui.QColor("#88ff36"))
            p.fillPath(wave, pigment)
            p.save()
            p.setClipPath(wave)
            # Light travelling through the lower pigment gives depth rather
            # than an opaque flat paint bucket over the artwork.
            depth = QtGui.QLinearGradient(chamber.topLeft(), chamber.bottomLeft())
            depth.setColorAt(0, QtGui.QColor(1, 1, 12, 0))
            depth.setColorAt(.65, QtGui.QColor(1, 1, 12, 95))
            depth.setColorAt(1, QtGui.QColor(18, 255, 100, 55))
            p.fillRect(chamber, depth)
            for j in range(7):
                current = QtGui.QPainterPath()
                x = chamber.left() + (j + .3) * chamber.width() / 7
                current.moveTo(x, chamber.bottom())
                current.cubicTo(x + 36 * math.sin(seconds + j), chamber.center().y(),
                                x - 34 * math.cos(seconds * .7 + j), chamber.center().y(),
                                x + 18, chamber.top())
                p.setPen(QtGui.QPen(QtGui.QColor(150, 255, 202, 22), 9.0))
                p.drawPath(current)
            for x, phase, radius, speed in self._bubbles:
                if not chamber.left() < x < chamber.right():
                    continue
                y = chamber.bottom() - (phase * chamber.height() + seconds * speed) % chamber.height()
                if y < self._surface_y(chamber, value, x, seconds) + radius * 2:
                    continue
                cx = x + 2.5 * math.sin(seconds * .9 + phase * 8)
                bubble = QtCore.QRectF(cx - radius, y - radius, radius * 2, radius * 2)
                p.setBrush(QtGui.QColor(0, 15, 30, 80))
                p.setPen(QtGui.QPen(QtGui.QColor(211, 255, 241, 170), .8))
                p.drawEllipse(bubble)
                p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 215), 1.0))
                p.drawArc(bubble.adjusted(.8, .8, -.8, -.8), 60 * 16, 75 * 16)
            p.restore()
            if 0 < value < 100:
                p.setPen(QtGui.QPen(QtGui.QColor(204, 165, 255, 62), 7))
                p.drawPath(surface)
                p.setPen(QtGui.QPen(QtGui.QColor(237, 255, 246, 235), 1.5))
                p.drawPath(surface)
        p.setCompositionMode(QtGui.QPainter.CompositionMode_DestinationIn)
        p.drawImage(0, 0, self._fill_mask)
        p.end()
        return self._liquid

    def _paint_scene(self, painter, rect, progress, seconds):
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        painter.translate(rect.topLeft())
        painter.scale(rect.width() / ART_SIZE.width(), rect.height() / ART_SIZE.height())
        canvas = QtCore.QRectF(0, 0, ART_SIZE.width(), ART_SIZE.height())
        if self.style == "minimal":
            self._paint_minimal(painter, canvas, progress)
            painter.restore()
            return
        painter.fillRect(canvas, QtGui.QColor("#020409"))
        painter.setOpacity(.48 + .025 * math.sin(seconds * .6))
        painter.drawImage(canvas, self._background)
        painter.setOpacity(1)
        # A restrained vignette lets the transparent artwork remain legible.
        shade = QtGui.QRadialGradient(QtCore.QPointF(836, 458), 810)
        shade.setColorAt(0, QtGui.QColor(0, 2, 7, 0))
        shade.setColorAt(.55, QtGui.QColor(0, 2, 7, 30))
        shade.setColorAt(1, QtGui.QColor(0, 2, 7, 150))
        painter.fillRect(canvas, shade)
        painter.save()
        painter.translate(83.6, -5)
        painter.scale(.90, .90)
        # Empty vessel remains translucent; the fill is drawn behind the
        # original highlights so it keeps glass texture instead of flattening.
        painter.setOpacity(.26)
        painter.drawImage(0, 0, self._glass)
        painter.setOpacity(.90)
        painter.drawImage(0, 0, self._paint_liquid(progress, seconds))
        painter.setOpacity(.23)
        painter.setCompositionMode(QtGui.QPainter.CompositionMode_Screen)
        painter.drawImage(0, 0, self._glass)
        painter.setOpacity(.92)
        painter.drawImage(0, 0, self._highlights)
        painter.restore()
        # Small moving glints live on the background ring, never over labels.
        for angle, radius, size in self._stars:
            a = angle + seconds * .025
            x, y = 836 + 715 * radius * math.cos(a), 465 + 404 * radius * math.sin(a)
            opacity = int(70 + 70 * (math.sin(seconds * 1.2 + angle * 4) + 1) / 2)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(188, 154, 255, opacity) if x < 836 else QtGui.QColor(140, 255, 186, opacity))
            painter.drawEllipse(QtCore.QPointF(x, y), size, size)
        painter.setPen(QtGui.QColor("#ddcef7"))
        font = QtGui.QFont("Avenir Next")
        font.setPixelSize(30)
        font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 3.0)
        painter.setFont(font)
        painter.drawText(QtCore.QRectF(400, 755, 872, 50), QtCore.Qt.AlignCenter,
                         f"Loading…  {int(progress)}%" if progress < 100 else "Ready  100%")
        font.setPixelSize(19)
        font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, .8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#a9b6bf"))
        painter.drawText(QtCore.QRectF(300, 815, 1072, 40), QtCore.Qt.AlignCenter, self.stage)
        painter.restore()

    def _paint_minimal(self, painter, canvas, progress):
        light = self.theme == "light"
        painter.fillRect(canvas, QtGui.QColor("#f7f8fa" if light else "#101216"))
        painter.setPen(QtGui.QColor("#182033" if light else "#f2f4f8"))
        font = QtGui.QFont()
        font.setPixelSize(68)
        font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(font)
        painter.drawText(QtCore.QRectF(100, 280, 1472, 120), QtCore.Qt.AlignCenter, TITLE)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor("#d9dce2" if light else "#343943"))
        track = QtCore.QRectF(360, 465, 952, 8)
        painter.drawRoundedRect(track, 4, 4)
        painter.setBrush(QtGui.QColor("#4e38b9" if light else "#b6a3ee"))
        painter.drawRoundedRect(QtCore.QRectF(track.left(), track.top(), track.width() * progress / 100, 8), 4, 4)
        font.setPixelSize(32)
        font.setWeight(QtGui.QFont.Normal)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#4d5868" if light else "#b8c1cd"))
        painter.drawText(QtCore.QRectF(100, 530, 1472, 60), QtCore.Qt.AlignCenter,
                         f"{self.stage} · {int(progress)}%")

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        self._paint_scene(painter, QtCore.QRectF(self.rect()), self.visual_progress,
                          time.monotonic() - self._started)
        painter.end()


def run_splash_process(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio-startup-screen", action="store_true")
    parser.add_argument("--style", choices=("fancy", "minimal"), default="fancy")
    parser.add_argument("--theme", choices=("dark", "light", "system"), default="system")
    args = parser.parse_args(arguments)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([TITLE + " startup"])
    app.setQuitOnLastWindowClosed(True)
    splash = StartupSplash(style=args.style, theme=args.theme)
    # Qt does not count a SplashScreen as the last primary application window.
    # Only this dedicated helper's controller owns its event-loop shutdown.
    splash.closed.connect(app.quit)
    if splash.asset_error and sys.stderr is not None:
        print("[startup] " + splash.asset_error, file=sys.stderr, flush=True)
    messages = queue.Queue()

    def read_input():
        try:
            for line in sys.stdin or ():
                try:
                    message = json.loads(line)
                    if isinstance(message, dict):
                        messages.put(message)
                except (ValueError, TypeError):
                    continue
        finally:
            messages.put({"eof": True})

    def drain():
        while True:
            try:
                message = messages.get_nowait()
            except queue.Empty:
                break
            if message.get("abort") or (message.get("eof") and not splash._complete):
                splash.abort()
            elif message.get("complete"):
                splash.complete()
            elif "progress" in message:
                try:
                    splash.set_progress(message["progress"], message.get("stage", ""))
                except (TypeError, ValueError, OverflowError):
                    continue

    reader = threading.Thread(target=read_input, name="studio-startup-input", daemon=True)
    splash.show()
    reader.start()
    receiver = QtCore.QTimer(splash)
    receiver.setInterval(20)
    receiver.timeout.connect(drain)
    receiver.start()
    return int(app.exec_())


if __name__ == "__main__":
    raise SystemExit(run_splash_process())
