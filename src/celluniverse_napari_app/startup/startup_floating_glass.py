"""Play the reference CSS on the desktop with live, individual handwriting lenses."""
import ctypes
import math
import os
import time

from PyQt5 import QtCore, QtGui, QtWidgets

from .._locations import RESOURCE_ROOT
from ..ui.native_glass import _has_cocoa_window, glass_effects_enabled
from ..ui.native_growing_glass import _load_bridge
from .startup_clear_glass import StartupSplash as GlassSplash, _diagnostic


SCENE = RESOURCE_ROOT / "startup_floating" / "index.html"
CYCLE_SECONDS = 10.


def _install(surface):
    if not _has_cocoa_window() or not glass_effects_enabled():
        return None
    lib = _load_bridge(surface)
    if lib is None:
        return None
    try:
        lib.CGSInstallFloatingScene.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.CGSInstallFloatingScene.restype = ctypes.c_int32
        lib.CGSRemoveFloatingGlass.argtypes = [ctypes.c_void_p]
        lib.CGSRemoveFloatingGlass.restype = None
        lib.CGSFloatingSceneState.argtypes = [ctypes.c_void_p]
        lib.CGSFloatingSceneState.restype = ctypes.c_int32
        lib.CGSFloatingSceneTime.argtypes = [ctypes.c_void_p]
        lib.CGSFloatingSceneTime.restype = ctypes.c_double
        if lib.CGSInstallFloatingScene(int(surface.winId()), os.fsencode(SCENE)) == 2:
            return lib
    except (AttributeError, OSError) as error:
        _diagnostic("floating_bridge_unavailable", detail=str(error))
    return None


class StartupSplash(GlassSplash):
    def __init__(self, icon_path=None, *, style=None, theme=None):
        super().__init__(icon_path, style="minimal", theme=theme)
        self.style = "fancy"
        self._native = None
        self._web = None
        self._web_loaded = False
        self._web_query_pending = False
        self._hover = None
        self._scene_seconds = -1.
        self._close_at = None
        self._last_advance = time.monotonic()
        self._surface.setObjectName("startupFloatingLetterSurface")
        self.setWindowFlag(QtCore.Qt.NoDropShadowWindowHint)
        app = QtWidgets.QApplication.instance()
        screen = app.screenAt(QtGui.QCursor.pos()) or app.primaryScreen()
        available = screen.availableGeometry() if screen else QtCore.QRect(0, 0, 1440, 900)
        width = min(1100, int(.83 * available.width()), int(available.height() * .82 * 1.70))
        self.setFixedSize(width, round(width / 1.70))
        self.move(available.center() - self.rect().center())
        self._surface.setGeometry(self.rect())
        # WebKit drives every frame. Qt only watches for the end of a cycle.
        self._timer.setInterval(50)

    def _attach_material(self):
        if not self.isVisible() or self._native or self._web:
            return
        self._native = _install(self._surface)
        if self._native:
            return
        # Qt's offscreen plugin supplies no composited surface for WebEngine.
        if QtWidgets.QApplication.platformName() in ("offscreen", "minimal"):
            self._compact_fallback("no composited desktop")
            return
        self._start_web_scene()

    def _start_web_scene(self):
        try:
            from PyQt5.QtWebEngineWidgets import QWebEnginePage, QWebEngineProfile, QWebEngineView
            view = QWebEngineView(self._surface)
            profile = QWebEngineProfile(view)
            page = QWebEnginePage(profile, view)
            page.setBackgroundColor(QtCore.Qt.transparent)
            view.setPage(page)
            view.setAttribute(QtCore.Qt.WA_TranslucentBackground)
            view.setStyleSheet("background: transparent")
            view.setGeometry(self._surface.rect())
            self._web = view
            view.loadFinished.connect(self._page_loaded)
            page.renderProcessTerminated.connect(lambda *_: self._compact_fallback("web process stopped"))
            view.show()
            view.load(QtCore.QUrl.fromLocalFile(str(SCENE)))
        except (ImportError, RuntimeError) as error:
            self._compact_fallback(str(error))

    def _page_loaded(self, ok):
        if ok:
            self._web_loaded = True
        else:
            self._compact_fallback("could not load bundled artwork")

    def _compact_fallback(self, reason):
        _diagnostic("floating_fallback", detail=reason)
        self._remove_native()
        if self._web is not None:
            self._web.hide()
            self._web.deleteLater()
            self._web = None
        self.style = "minimal"
        self._surface.update()

    def _remove_native(self):
        if self._native is not None:
            self._native.CGSRemoveFloatingGlass(int(self._surface.winId()))
            self._native = None
            self.native_glass_result = 0

    def hideEvent(self, event):
        self._remove_native()
        super().hideEvent(event)

    def _register_time(self, value):
        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
            if value > self._scene_seconds:
                self._last_advance = time.monotonic()
            self._scene_seconds = value
            if not self.visual_progress:
                _diagnostic("floating_scene_started", material="macOS glass" if self._native else "web")
            self.visual_progress = min(100., value * 100. / CYCLE_SECONDS)
        self._web_query_pending = False

    def _sample_web(self):
        if not self._web_loaded or self._web_query_pending:
            return
        self._web_query_pending = True
        hovered = self.rect().contains(self.mapFromGlobal(QtGui.QCursor.pos()))
        change = ""
        if hovered != self._hover:
            self._hover = hovered
            change = "document.documentElement.classList.toggle('desktop-hover', " + str(hovered).lower() + ");"
        script = change + """
            (() => {
                const first = document.querySelector('.letter');
                const clock = first && first.getAnimations().find(a => a.animationName === 'neonFlicker');
                return clock ? clock.currentTime / 1000 : -1;
            })()
        """
        self._web.page().runJavaScript(script, self._register_time)

    def complete(self):
        if not self._complete:
            # Use the displayed page's clock, including the initial load time.
            self._close_at = CYCLE_SECONDS * max(1, math.ceil(self._scene_seconds / CYCLE_SECONDS))
        super().complete()

    def _tick(self):
        if self.style == "minimal":
            return super()._tick()
        if self._native:
            handle = int(self._surface.winId())
            state = self._native.CGSFloatingSceneState(handle)
            if state == 2:
                self.native_glass_result = 2
                self._register_time(self._native.CGSFloatingSceneTime(handle))
            elif state < 0:
                self._compact_fallback("native scene failed to load")
                return
        elif self._web is not None:
            self._sample_web()
        if self._close_at is not None and self._scene_seconds >= self._close_at:
            self.close()
        elif time.monotonic() - self._last_advance > 8.:
            self._compact_fallback("scene clock stopped")

    def _paint_scene(self, painter, rect, progress, seconds):
        if self.style == "minimal":
            super()._paint_scene(painter, rect, progress, seconds)
        # The entire foreground belongs to the local web scene. Keep Qt clear.


def run_splash_process(arguments=None):
    from .startup_growing_glass import run_splash_process as run
    if QtCore.QCoreApplication.instance() is None:
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)
    return run(arguments, splash_factory=StartupSplash, design="floating")
