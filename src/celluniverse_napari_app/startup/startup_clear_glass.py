"""Transparent handwritten glass with a live, milestone-driven liquid fill.

macOS supplies background material through a glyph mask, without capturing the
screen. Source reflections are neutral; purple and green belong only to liquid.
The older, opaque particle composition remains intact in startup_splash.py.
"""
from __future__ import annotations

from .._locations import RESOURCE_ROOT

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time

from PyQt5 import QtCore, QtGui, QtWidgets

ART_SIZE = QtCore.QSize(1672, 941)
ART_ROOT = RESOURCE_ROOT / 'startup_clear'
TITLE = "Cell Universe Studio"


def _diagnostic(event, **details):
    if sys.stderr is not None:
        print("[startup-window] " + json.dumps({"event": event, "monotonic": time.monotonic(), **details}),
              file=sys.stderr, flush=True)


def _neutral_reflections(source, mask):
    """Transmit the background instead of painting the silver source opaque."""
    image = source.convertToFormat(QtGui.QImage.Format_RGBA8888)
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    data = bytearray(bits)
    # Monochrome highlights, even if an exported edge has stray colored pixels.
    # Keep dark refracted accents faint and bright rim reflections stronger.
    for i in range(0, len(data), 4):
        luminance = round(.2126 * data[i] + .7152 * data[i + 1] + .0722 * data[i + 2])
        strength = .035 + .53 * (luminance / 255.) ** 6
        data[i:i + 3] = bytes((luminance,)) * 3
        data[i + 3] = round(data[i + 3] * strength)
    result = QtGui.QImage(data, image.width(), image.height(), image.bytesPerLine(),
                         QtGui.QImage.Format_RGBA8888).copy()
    painter = QtGui.QPainter(result)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_DestinationIn)
    painter.drawImage(0, 0, mask)
    painter.end()
    return result


def _alpha_mask(path):
    gray = QtGui.QImage(str(path)).convertToFormat(QtGui.QImage.Format_Grayscale8)
    if gray.isNull():
        raise ValueError("Missing letter containment mask")
    bits = gray.constBits()
    bits.setsize(gray.sizeInBytes())
    alpha = QtGui.QImage(bytes(bits), gray.width(), gray.height(), gray.bytesPerLine(),
                        QtGui.QImage.Format_Alpha8).copy()
    result = QtGui.QImage(gray.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
    result.fill(QtCore.Qt.white)
    painter = QtGui.QPainter(result)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_DestinationIn)
    painter.drawImage(0, 0, alpha)
    painter.end()
    return result


class _ArtSurface(QtWidgets.QWidget):
    """Native material sits immediately below this transparent painted child."""
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.setObjectName("startupGlyphSurface")
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setAutoFillBackground(False)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        self.owner._paint_scene(painter, QtCore.QRectF(self.rect()),
                                self.owner.visual_progress,
                                time.monotonic() - self.owner._started)
        painter.end()
        if not getattr(self, "_reported_paint", False):
            self._reported_paint = True
            _diagnostic("first_paint", visible=self.isVisible(),
                        width=self.width(), height=self.height())


class StartupSplash(QtWidgets.QWidget):
    closed = QtCore.pyqtSignal()

    def __init__(self, icon_path=None, *, style=None, theme=None):
        super().__init__(None, QtCore.Qt.SplashScreen | QtCore.Qt.FramelessWindowHint
                         | QtCore.Qt.WindowStaysOnTopHint)
        app = QtWidgets.QApplication.instance()
        self.style = str(style or app.property("cellGenesisVisualStyle") or "fancy")
        self.theme = str(theme or app.property("cellGenesisTheme") or "dark")
        if self.theme == "system":
            self.theme = "dark" if app.palette().color(QtGui.QPalette.Window).lightness() < 128 else "light"
        self.progress = 0
        self.visual_progress = 0.
        self.stage = "Starting Studio"
        self.asset_error = ""
        self.native_glass_result = 0
        self._complete = False
        self._completion_time = None
        self._started = time.monotonic()
        self._phase_from = 0.
        self._phase_started = self._started
        self._phase_duration = .45
        self._mask = QtGui.QImage()
        self._reflections = QtGui.QImage()
        self._row_masks = []
        self._chambers = []
        if self.style != "minimal":
            try:
                source = QtGui.QImage(str(ART_ROOT / "glass_title.png"))
                self._mask = QtGui.QImage(str(ART_ROOT / "vessel_mask.png"))
                metadata = json.loads((ART_ROOT / "artwork.json").read_text())
                self._row_masks = [_alpha_mask(ART_ROOT / f"row_{row}_alpha.png") for row in range(2)]
                self._chambers = [QtCore.QRectF(*rect) for rect in metadata["chambers"]]
                if source.isNull() or self._mask.isNull() or source.size() != ART_SIZE:
                    raise ValueError("Glass artwork is missing or has unexpected dimensions")
                if len(self._chambers) != 2 or any(mask.size() != ART_SIZE for mask in self._row_masks):
                    raise ValueError("Glass containment metadata is incomplete")
                self._reflections = _neutral_reflections(source, self._mask)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.asset_error = f"Clear glass artwork unavailable: {error}; using minimal presentation"
                self.style = "minimal"
        if self.style != "minimal":
            self._liquid = QtGui.QImage(ART_SIZE, QtGui.QImage.Format_ARGB32_Premultiplied)
            self._row_liquid = QtGui.QImage(ART_SIZE, QtGui.QImage.Format_ARGB32_Premultiplied)
            self._shine = QtGui.QImage(ART_SIZE, QtGui.QImage.Format_ARGB32_Premultiplied)
            rng = random.Random(43)
            self._bubbles = [(rng.uniform(20, 1660), rng.random(), rng.uniform(1.4, 3.4),
                              rng.uniform(10, 20)) for _ in range(110)]
        self.setWindowTitle(TITLE)
        self.setAccessibleName(TITLE + " startup")
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating)
        # Qt 5 treats SplashScreen as a tool panel on Cocoa. Without this
        # attribute AppKit hides it when Studio takes focus, although Qt's
        # isVisible() and paint events still say it is shown. The accessory
        # helper deliberately never activates, so it must not auto-hide.
        self.setAttribute(QtCore.Qt.WA_MacAlwaysShowToolWindow)
        self.setWindowFlag(QtCore.Qt.WindowDoesNotAcceptFocus, True)
        self.setWindowFlag(QtCore.Qt.WindowTransparentForInput, True)
        self.setAutoFillBackground(False)
        if icon_path is None:
            icon_path = ART_ROOT.parent / "CellGenesisStudio.png"
        if Path(icon_path).is_file():
            self.setWindowIcon(QtGui.QIcon(str(icon_path)))
        # Launch where the user is working, rather than an unattended primary
        # display. Cursor coordinates and availableGeometry are both Qt units.
        screen = app.screenAt(QtGui.QCursor.pos()) or app.primaryScreen()
        available = screen.availableGeometry() if screen else QtCore.QRect(0, 0, 1440, 900)
        width = min(1100, int(available.width() * .78), int(available.height() * .78 * 16 / 9))
        if self.style == "minimal":
            width = min(width, 580)
        self.setFixedSize(width, round(width * ART_SIZE.height() / ART_SIZE.width()))
        self.move(available.center() - self.rect().center())
        _diagnostic("display_selected", screen=screen.name() if screen else "fallback",
                    x=self.x(), y=self.y(), width=self.width(), height=self.height())
        self._surface = _ArtSurface(self)
        self._surface.setGeometry(self.rect())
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
        self._surface.update()

    def complete(self):
        if self._complete:
            return
        _diagnostic("completion_received", visible=self.isVisible(),
                    first_paint=bool(getattr(self._surface, "_reported_paint", False)),
                    visual_progress=self.visual_progress)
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

    def _attach_material(self):
        if self.style != "minimal" and self.isVisible():
            from ..ui.native_glass import apply_macos_glyph_glass
            self.native_glass_result = apply_macos_glyph_glass(
                self._surface, ART_ROOT / "vessel_mask.png", dark_theme=self.theme == "dark")
            self.setProperty("nativeGlyphGlassResult", self.native_glass_result)

    def showEvent(self, event):
        super().showEvent(event)
        self._timer.start()
        QtCore.QTimer.singleShot(0, self._attach_material)

    def hideEvent(self, event):
        self._timer.stop()
        if self.native_glass_result:
            from ..ui.native_glass import remove_macos_vibrancy
            remove_macos_vibrancy(self._surface)
            self.native_glass_result = 0
        super().hideEvent(event)

    def closeEvent(self, event):
        _diagnostic("window_closed", visual_progress=self.visual_progress,
                    first_paint=bool(getattr(self._surface, "_reported_paint", False)))
        self._timer.stop()
        super().closeEvent(event)
        self.closed.emit()

    def _tick(self):
        now = time.monotonic()
        fraction = min(1., (now - self._phase_started) / self._phase_duration)
        eased = fraction * fraction * (3. - 2. * fraction)
        self.visual_progress = self._phase_from + (self.progress - self._phase_from) * eased
        self._surface.update()
        if self._completion_time is not None and now >= self._completion_time:
            self.close()

    @staticmethod
    def _surface_y(chamber, value, x, seconds):
        f = max(0., min(1., value / 100.))
        amplitude = 2.5 * min(1., f * 12, (1 - f) * 12)
        return (chamber.bottom() + 4 - (chamber.height() + 8) * f
                + amplitude * math.sin(x * .022 + seconds * 2.1)
                + amplitude * .35 * math.sin(x * .048 - seconds * 1.4))

    def _paint_liquid(self, value, seconds):
        self._liquid.fill(QtCore.Qt.transparent)
        if value <= 0:
            return self._liquid
        combined = QtGui.QPainter(self._liquid)
        for chamber, mask in zip(self._chambers, self._row_masks):
            self._row_liquid.fill(QtCore.Qt.transparent)
            p = QtGui.QPainter(self._row_liquid)
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            surface = QtGui.QPainterPath()
            for i, x in enumerate(range(int(chamber.left()), int(chamber.right()) + 5, 4)):
                (surface.moveTo if i == 0 else surface.lineTo)(x, self._surface_y(chamber, value, x, seconds))
            body = QtGui.QPainterPath(surface)
            body.lineTo(chamber.right() + 4, chamber.bottom() + 8)
            body.lineTo(chamber.left(), chamber.bottom() + 8)
            body.closeSubpath()
            color = QtGui.QLinearGradient(chamber.topLeft(), chamber.bottomRight())
            for position, rgba in ((0., (128, 28, 242, 195)), (.32, (146, 38, 235, 205)),
                                   (.53, (85, 38, 155, 166)), (.76, (15, 204, 99, 194)),
                                   (1., (112, 242, 133, 202))):
                color.setColorAt(position, QtGui.QColor(*rgba))
            p.fillPath(body, color)
            p.save()
            p.setClipPath(body)
            depth = QtGui.QLinearGradient(chamber.topLeft(), chamber.bottomLeft())
            depth.setColorAt(0., QtGui.QColor(0, 0, 0, 0))
            depth.setColorAt(.7, QtGui.QColor(2, 4, 10, 30))
            depth.setColorAt(1., QtGui.QColor(224, 255, 235, 32))
            p.fillRect(chamber, depth)
            for x, phase, radius, speed in self._bubbles:
                if not chamber.left() < x < chamber.right():
                    continue
                y = chamber.bottom() - (phase * chamber.height() + seconds * speed) % chamber.height()
                if y < self._surface_y(chamber, value, x, seconds) + radius * 2:
                    continue
                x += 2 * math.sin(seconds * .8 + phase * 8)
                bubble = QtCore.QRectF(x - radius, y - radius, radius * 2, radius * 2)
                p.setBrush(QtGui.QColor(0, 0, 0, 20))
                p.setPen(QtGui.QPen(QtGui.QColor(241, 255, 249, 110), .7))
                p.drawEllipse(bubble)
                p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 170), .8))
                p.drawArc(bubble, 55 * 16, 80 * 16)
            p.restore()
            if 0 < value < 100:
                p.setPen(QtGui.QPen(QtGui.QColor(245, 255, 248, 190), 1.5))
                p.drawPath(surface)
            p.setCompositionMode(QtGui.QPainter.CompositionMode_DestinationIn)
            p.drawImage(0, 0, mask)
            p.end()
            combined.drawImage(0, 0, self._row_liquid)
        combined.end()
        return self._liquid

    def _paint_scene(self, p, rect, progress, seconds):
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        p.translate(rect.topLeft())
        p.scale(rect.width() / ART_SIZE.width(), rect.height() / ART_SIZE.height())
        canvas = QtCore.QRectF(0, 0, ART_SIZE.width(), ART_SIZE.height())
        if self.style == "minimal":
            self._paint_minimal(p, canvas, progress)
        else:
            # No background, particles, drop shadow, plate or visible text.
            p.drawImage(0, 0, self._paint_liquid(progress, seconds))
            p.drawImage(0, 0, self._reflections)
            self._shine.fill(QtCore.Qt.transparent)
            shine = QtGui.QPainter(self._shine)
            x = (seconds * 110) % 2200 - 250
            gradient = QtGui.QLinearGradient(x, 0, x + 320, 941)
            gradient.setColorAt(0, QtGui.QColor(255, 255, 255, 0))
            gradient.setColorAt(.5, QtGui.QColor(255, 255, 255, 32))
            gradient.setColorAt(1, QtGui.QColor(255, 255, 255, 0))
            shine.fillRect(canvas, gradient)
            shine.setCompositionMode(QtGui.QPainter.CompositionMode_DestinationIn)
            shine.drawImage(0, 0, self._reflections)
            shine.end()
            p.drawImage(0, 0, self._shine)
        p.restore()

    def _paint_minimal(self, painter, canvas, progress):
        light = self.theme == "light"
        painter.fillRect(canvas, QtGui.QColor("#f7f8fa" if light else "#101216"))
        painter.setPen(QtGui.QColor("#182033" if light else "#f2f4f8"))
        font = QtGui.QFont()
        font.setPixelSize(68)
        font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(font)
        painter.drawText(QtCore.QRectF(100, 330, 1472, 120), QtCore.Qt.AlignCenter, TITLE)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor("#d9dce2" if light else "#343943"))
        track = QtCore.QRectF(360, 535, 952, 8)
        painter.drawRoundedRect(track, 4, 4)
        painter.setBrush(QtGui.QColor("#4d5868" if light else "#b8c1cd"))
        painter.drawRoundedRect(QtCore.QRectF(track.left(), track.top(), track.width() * progress / 100, 8), 4, 4)


def _mac_accessory_application(app):
    """Allow helper windows without registering a second Dock application.

    Qt's foreground-transform opt-out alone can leave a Python worker with the
    Prohibited activation policy. Accessory explicitly permits visible windows.
    This is called only in the dedicated startup process, never the editor.
    """
    if sys.platform != "darwin" or app.platformName().lower() != "cocoa":
        return None
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc))
    set_policy = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(
        ("objc_msgSend", objc))
    application = send(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
    policy = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc))
    before = policy(application, objc.sel_registerName(b"activationPolicy"))
    changed = set_policy(application, objc.sel_registerName(b"setActivationPolicy:"), 1)
    after = policy(application, objc.sel_registerName(b"activationPolicy"))
    _diagnostic("activation_policy", before=before, after=after, accepted=bool(changed))
    if not changed:
        raise RuntimeError("macOS refused the startup accessory application policy")

    def present(widget):
        # Accessory applications do not activate. Order the splash explicitly,
        # without stealing keyboard focus from the user's current application.
        window = send(int(widget.winId()), objc.sel_registerName(b"window"))
        if not window:
            raise RuntimeError("Startup view has no native macOS window")
        boolean = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        set_boolean = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)(("objc_msgSend", objc))
        integer = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        set_integer = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(("objc_msgSend", objc))
        selector = objc.sel_registerName

        def state():
            return {
                "native_visible": bool(boolean(window, selector(b"isVisible"))),
                "on_active_space": bool(boolean(window, selector(b"isOnActiveSpace"))),
                "hides_on_deactivate": bool(boolean(window, selector(b"hidesOnDeactivate"))),
                "occlusion_visible": bool(integer(window, selector(b"occlusionState")) & 2),
                "collection_behavior": int(integer(window, selector(b"collectionBehavior"))),
                "activation_policy": int(policy(application, selector(b"activationPolicy"))),
            }

        _diagnostic("native_before_presentation", **state())
        set_boolean(window, selector(b"setHidesOnDeactivate:"), False)
        # The animation is temporary and noninteractive. Let it accompany the
        # current desktop, including a fullscreen Space, without switching it.
        behavior = int(integer(window, selector(b"collectionBehavior")))
        behavior &= ~((1 << 1) | (1 << 7) | (1 << 9))  # MoveToActive / FullScreenPrimary / None
        behavior |= (1 << 0) | (1 << 8)  # CanJoinAllSpaces / FullScreenAuxiliary
        set_integer(window, selector(b"setCollectionBehavior:"), behavior)
        order_front = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        order_front(window, objc.sel_registerName(b"orderFrontRegardless"))
        # A Qt paint only proves backing-store drawing. Read AppKit visibility
        # after window ordering has reached the real desktop compositor.
        last_state = None
        def verify():
            nonlocal last_state
            if not widget.isVisible():
                return
            current = state()
            if current == last_state:
                return
            last_state = current
            _diagnostic("native_presentation_check", **current)
            if current["hides_on_deactivate"] or not current["native_visible"] or not current["on_active_space"]:
                _diagnostic("native_presentation_failed", **current)
        visibility_monitor = QtCore.QTimer(widget)
        visibility_monitor.setInterval(250)
        visibility_monitor.timeout.connect(verify)
        visibility_monitor.start()
    return present


def run_splash_process(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio-startup-screen", action="store_true")
    parser.add_argument("--style", choices=("fancy", "minimal"), default="fancy")
    parser.add_argument("--theme", choices=("dark", "light", "system"), default="system")
    args = parser.parse_args(arguments)
    if sys.platform == "darwin":
        # Also cover a directly invoked helper. Cocoa reads this at QApplication
        # construction; setting it after showing the splash causes a Dock flash.
        os.environ["QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM"] = "1"
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([TITLE + " startup"])
    _diagnostic("application_created", platform=app.platformName(),
                screens=len(app.screens()))
    present_native = _mac_accessory_application(app)
    app.setQuitOnLastWindowClosed(True)
    splash = StartupSplash(style=args.style, theme=args.theme)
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
    _diagnostic("show_requested", visible=splash.isVisible(),
                style=splash.style, asset_error=splash.asset_error)
    if present_native is not None:
        present_native(splash)
    reader.start()
    receiver = QtCore.QTimer(splash)
    receiver.setInterval(20)
    receiver.timeout.connect(drain)
    receiver.start()
    return int(app.exec_())


if __name__ == "__main__":
    raise SystemExit(run_splash_process())
