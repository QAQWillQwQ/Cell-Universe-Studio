"""Handwritten native glass grows left to right, one row at a time.

SwiftUI receives the actual changing outline via glassEffect(in: Shape).
No reflection bitmap, filled liquid, screenshot or background plate is drawn.
Without native support a neutral vector outline is a clearly logged fallback.
The earlier liquid design remains available through startup_entry --design liquid.
"""

from .._locations import RESOURCE_ROOT
import argparse
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

from PyQt5 import QtCore, QtGui, QtWidgets

from ..ui import native_growing_glass
from .startup_clear_glass import (
    ART_SIZE, TITLE, StartupSplash as LiquidSplash, _diagnostic,
    _mac_accessory_application,
)

PATHS = RESOURCE_ROOT / 'startup_growing/glyph_paths.json'


def row_progress(progress):
    """The long top row uses 70% of the reveal, then the shorter bottom row."""
    fraction = max(0., min(1., float(progress) / 100.))
    return min(1., fraction / .7), max(0., (fraction - .7) / .3)


def glyph_path(rows, progress):
    """Portable geometry fallback, keeping counters and gaps transparent."""
    result = QtGui.QPainterPath()
    for row, fraction in zip(rows, row_progress(progress)):
        if fraction <= 0:
            continue
        shape = QtGui.QPainterPath()
        shape.setFillRule(QtCore.Qt.OddEvenFill)
        for points in row["contours"]:
            polygon = QtGui.QPolygonF([QtCore.QPointF(*xy) for xy in points])
            shape.addPolygon(polygon)
            shape.closeSubpath()
        x, y, w, h = row["bounds"]
        if fraction < 1:
            front = x + w * fraction
            envelope = QtGui.QPainterPath()
            envelope.addRoundedRect(QtCore.QRectF(x - h, y - 2, front - x + h, h + 4), 14, 14)
            shape = shape.intersected(envelope)
        result = result.united(shape)
    return result


class StartupSplash(LiquidSplash):
    def __init__(self, icon_path=None, *, style=None, theme=None):
        # Reuse the verified accessory window, focus policy and progress timing.
        # Minimal mode also keeps the same accessible presentation.
        app = QtWidgets.QApplication.instance()
        requested_style = str(style or app.property("cellGenesisVisualStyle") or "fancy")
        # Reuse the verified window lifecycle without decoding the old liquid
        # PNGs or computing their reflections. This design needs only curves.
        super().__init__(icon_path, style="minimal", theme=theme)
        self.style = requested_style
        if self.style != "minimal":
            screen = app.screenAt(QtGui.QCursor.pos()) or app.primaryScreen()
            available = screen.availableGeometry() if screen else QtCore.QRect(0, 0, 1440, 900)
            width = min(1100, int(available.width() * .78), int(available.height() * .78 * 16 / 9))
            self.setFixedSize(width, round(width * ART_SIZE.height() / ART_SIZE.width()))
            self.move(available.center() - self.rect().center())
            self._surface.setGeometry(self.rect())
            _diagnostic("growing_display_sized", width=self.width(), height=self.height())
        self._surface.setObjectName("startupGrowingGlyphSurface")
        self._rows = []
        self._native_complete_seen = None
        self._fallback_reported = False
        self.calibration = False
        if self.style != "minimal":
            self._timer.setTimerType(QtCore.Qt.PreciseTimer)
            self._timer.setInterval(16)  # Native drawing itself follows displayLink.
        if self.style != "minimal":
            try:
                document = json.loads(PATHS.read_text())
                if document["size"] != [1672, 941] or len(document["rows"]) != 2:
                    raise ValueError("Unexpected wordmark geometry")
                self._rows = document["rows"]
            except (OSError, KeyError, ValueError, TypeError) as error:
                self.asset_error = f"Growing wordmark unavailable: {error}"
                self.style = "minimal"

    def _attach_material(self):
        if self.style != "minimal" and self.isVisible():
            self.native_glass_result = native_growing_glass.install(self._surface, PATHS)
            self.setProperty("nativeGlyphGlassResult", self.native_glass_result)
            if self.native_glass_result == 2:
                native_growing_glass.update(self._surface, self.progress / 100.)
                if self.calibration:
                    native_growing_glass.set_calibration(self._surface, True)
                _diagnostic("growing_material_ready", native_result=2, calibration=self.calibration)
            elif not self._fallback_reported:
                self._fallback_reported = True
                _diagnostic("growing_fallback", material="neutral vector, not native refraction")
            self._surface.update()

    def set_progress(self, value, stage=""):
        previous = self.progress
        super().set_progress(value, stage)
        if self.native_glass_result == 2 and self.progress != previous:
            # Only true loading milestones cross the bridge. The native
            # display clock smooths them without a second Python animation.
            native_growing_glass.update(self._surface, self.progress / 100.)

    def complete(self):
        was_complete = self._complete
        super().complete()
        if not was_complete and self.native_glass_result == 2:
            native_growing_glass.update(self._surface, 1.)

    def _tick(self):
        if self.native_glass_result != 2:
            if self.style == "minimal":
                return super()._tick()
            # Portable vector presentation has the same independent reveal.
            # Do not set _complete: a full wordmark is not application readiness.
            elapsed = max(0., time.monotonic() - self._started)
            self.visual_progress = max(self.visual_progress, min(100., elapsed / 2.5 * 100.))
            self._surface.update()
            if self._complete and self.visual_progress >= 100.:
                self.close()
            return
        value = native_growing_glass.progress(self._surface)
        if value is not None:
            self.visual_progress = value * 100.
        if self._complete:
            now = time.monotonic()
            if value == 1.:
                if self._native_complete_seen is None:
                    self._native_complete_seen = now
                    _diagnostic("growing_final_path_submitted", visual_progress=100.)
                elif now - self._native_complete_seen >= .08:
                    self.close()
            elif now - self._phase_started >= 3.:
                _diagnostic("growing_completion_timeout", native_progress=value)
                self.close()

    def hideEvent(self, event):
        if self.native_glass_result:
            native_growing_glass.remove(self._surface)
            self.native_glass_result = 0
        super().hideEvent(event)

    def _paint_scene(self, painter, rect, progress, seconds):
        if self.style == "minimal":
            return super()._paint_scene(painter, rect, progress, seconds)
        if self.native_glass_result == 2:
            return  # System draws the shape and lens; Qt must not cover it.
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.translate(rect.topLeft())
        painter.scale(rect.width() / ART_SIZE.width(), rect.height() / ART_SIZE.height())
        shape = glyph_path(self._rows, progress)
        painter.setBrush(QtGui.QColor(150, 150, 150, 24))
        painter.setPen(QtGui.QPen(QtGui.QColor(220, 220, 220, 200), 1.5))
        painter.drawPath(shape)
        painter.restore()


def run_splash_process(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio-startup-screen", action="store_true")
    parser.add_argument("--style", choices=("fancy", "minimal"), default="fancy")
    parser.add_argument("--theme", choices=("dark", "light", "system"), default="system")
    parser.add_argument("--calibration-grid", action="store_true", help="Manual refraction check only; not normal startup")
    args = parser.parse_args(arguments)
    if sys.platform == "darwin":
        os.environ["QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM"] = "1"
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([TITLE + " startup"])
    _diagnostic("application_created", platform=app.platformName(), screens=len(app.screens()), design="growing")
    present_native = _mac_accessory_application(app)
    app.setQuitOnLastWindowClosed(True)
    splash = StartupSplash(style=args.style, theme=args.theme)
    splash.calibration = args.calibration_grid
    splash.closed.connect(app.quit)
    if splash.asset_error:
        _diagnostic("asset_error", message=splash.asset_error)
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

    splash.show()
    _diagnostic("show_requested", visible=splash.isVisible(), style=splash.style, design="growing")
    if present_native is not None:
        present_native(splash)
    threading.Thread(target=read_input, name="studio-startup-input", daemon=True).start()
    receiver = QtCore.QTimer(splash)
    receiver.setInterval(20)
    receiver.timeout.connect(drain)
    receiver.start()
    return int(app.exec_())


if __name__ == "__main__":
    raise SystemExit(run_splash_process())
