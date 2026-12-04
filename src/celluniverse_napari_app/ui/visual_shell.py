from __future__ import annotations

from .._locations import RESOURCE_ROOT

import os
import weakref
import time
from .home_aurora import paint_aurora, paint_gradient
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets, sip

from .native_glass import (
    apply_macos_vibrancy,
    remove_macos_vibrancy,
    set_native_glass_state,
    synchronize_macos_vibrancy,
)
from .ui_activity import ui_activity_monitor
from .visual_style import fancy_effects_enabled, visual_style_controller


BACKGROUND_DIR = RESOURCE_ROOT / "cell_background"
BACKGROUND_VIDEO = BACKGROUND_DIR / "all_cells.mp4"
BACKGROUND_GIF = BACKGROUND_DIR / "all_cells.gif"


def _uses_dark_theme(widget: QtWidgets.QWidget) -> bool:
    app = QtWidgets.QApplication.instance()
    if app is not None:
        name = str(app.property("cellGenesisTheme") or "").strip().lower()
        if name in {"dark", "light"}:
            return name == "dark"
    return widget.palette().color(QtGui.QPalette.Window).lightness() < 128


def _backdrop_glass_tint(widget: QtWidgets.QWidget) -> tuple[float, float, float, float]:
    if _uses_dark_theme(widget):
        return (0.05, 0.07, 0.13, 0.32)
    # A bright milky base prevents the animated media's black letterbox from
    # leaking through Light mode while the native material still refracts it.
    return (0.94, 0.97, 1.00, 0.72)


def _page_glass_tint(widget: QtWidgets.QWidget) -> tuple[float, float, float, float]:
    if _uses_dark_theme(widget):
        return (0.13, 0.13, 0.24, 0.16)
    light_tints = {
        "HomeCard": (0.73, 0.84, 1.00, 0.28),
        "StorageManagerCard": (0.82, 0.74, 1.00, 0.28),
        "CreateDatasetCard": (0.76, 0.87, 1.00, 0.26),
        "AlgorithmControlsSurface": (0.77, 0.84, 1.00, 0.28),
        "AlgorithmWorkspaceSurface": (0.82, 0.76, 1.00, 0.25),
        "WebGLControlsSurface": (0.76, 0.89, 0.94, 0.28),
        "WebGLWorkspaceSurface": (0.75, 0.84, 1.00, 0.25),
        "VideoExportFormSurface": (0.84, 0.78, 1.00, 0.27),
        "VideoExportOutputSurface": (0.74, 0.86, 1.00, 0.25),
    }
    return light_tints.get(widget.objectName(), (0.80, 0.84, 1.00, 0.26))


class AnimatedCellBackdrop(QtWidgets.QWidget):
    """One shared animated background kept inside the normal Qt paint stack."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AnimatedCellBackdrop")
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.wallpaper = "cell_gif"
        self._flow = QtCore.QTimer(self)
        self._flow.setInterval(33)
        self._flow.timeout.connect(self.update)
        self._player = None
        self._video = None
        self._movie: QtGui.QMovie | None = None
        self._running_requested = True
        self._scroll_active = False
        self._activity_monitor = ui_activity_monitor()
        self._activity_monitor.activityChanged.connect(self._synchronize_playback)
        QtWidgets.QApplication.instance().applicationStateChanged.connect(self._synchronize_playback)
        self._fallback = QtWidgets.QLabel(self)
        self._fallback.setAlignment(QtCore.Qt.AlignCenter)
        self._fallback.setScaledContents(True)
        visual_style_controller().styleChanged.connect(self._style_changed)
        self._start_media()

    def _style_changed(self, *_args):
        self._fallback.setVisible(self.wallpaper == "cell_gif")
        self._synchronize_playback()

    def _start_media(self) -> None:
        # QVideoWidget becomes a separate native surface on macOS. That surface
        # can jump above the Qt wash/glass layers and expose its black letterbox
        # on Home and Gallery. One shared QMovie stays in the normal QWidget
        # stack, so page backgrounds and theme changes remain deterministic.
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return
        self._activate_gif_fallback()

    def _activate_gif_fallback(self, *_args) -> None:
        if self._movie is not None or not BACKGROUND_GIF.is_file():
            return
        if self._player is not None:
            player = self._player
            self._player = None
            player.stop()
        if self._video is not None:
            self._video.hide()
        self._fallback.show()
        if BACKGROUND_GIF.is_file():
            self._movie = QtGui.QMovie(str(BACKGROUND_GIF), b"gif", self)
            self._movie.setCacheMode(QtGui.QMovie.CacheNone)
            self._fallback.setMovie(self._movie)
            from ..runtime.runtime_diagnostics import record_event
            import time
            started = time.monotonic()
            self._movie.error.connect(lambda error: record_event(
                "backdrop_error", error=int(error), detail=self._movie.lastErrorString()))
            # Decode a poster even while startup/foreground gating pauses play.
            # Otherwise a visible, inactive window can remain entirely black.
            ready = self._movie.jumpToFrame(0)
            record_event("backdrop_first_frame", ready=ready,
                         seconds=time.monotonic() - started)
            self._synchronize_playback()

    def set_running(self, running: bool) -> None:
        """Run the backdrop only while a page that exposes it is current."""

        running = bool(running)
        if running == self._running_requested:
            return
        self._running_requested = running
        self._synchronize_playback()

    def set_scroll_active(self, active: bool) -> None:
        self._scroll_active = bool(active)
        self._synchronize_playback()

    def _synchronize_playback(self) -> None:
        should_run = (
            fancy_effects_enabled()
            and self._running_requested
            and not self._scroll_active
            and self.isVisible()
            and QtWidgets.QApplication.instance().applicationState() == QtCore.Qt.ApplicationActive
            and not self.window().isMinimized()
        )
        if should_run and self.wallpaper in ("aurora", "violet"):
            if not self._flow.isActive():
                self._flow.start()
        else:
            self._flow.stop()
        should_run = should_run and self.wallpaper == "cell_gif"
        if self._player is not None:
            if should_run:
                self._player.play()
            else:
                self._player.pause()
            return
        if self._movie is None:
            return
        state = (should_run, self._activity_monitor.active, self.isVisible(),
                 self._running_requested, self._scroll_active)
        if state != getattr(self, "_playback_diagnostic_state", None):
            self._playback_diagnostic_state = state
            from ..runtime.runtime_diagnostics import record_event
            record_event("backdrop_playback", running=should_run, active=state[1],
                         visible=state[2], page_enabled=state[3], scrolling=state[4])
        if should_run:
            if self._movie.state() == QtGui.QMovie.NotRunning:
                self._movie.start()
            else:
                self._movie.setPaused(False)
        elif self._movie.state() != QtGui.QMovie.NotRunning:
            self._movie.setPaused(True)

    def set_wallpaper(self, key):
        self.wallpaper = key
        self._fallback.setVisible(key == "cell_gif" and fancy_effects_enabled())
        self._synchronize_playback()
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.wallpaper != "cell_gif":
            painter = QtGui.QPainter(self)
            rect = QtCore.QRectF(self.rect())
            seconds = time.monotonic() if fancy_effects_enabled() else 0
            if self.wallpaper == "aurora":
                paint_aurora(painter, rect, seconds)
            else:
                paint_gradient(painter, rect, self.wallpaper, seconds)
            painter.end()

    def _media_status_changed(self, status) -> None:
        if self._player is None:
            return
        try:
            from PyQt5 import QtMultimedia

            if status == QtMultimedia.QMediaPlayer.EndOfMedia:
                self._player.setPosition(0)
                self._player.play()
            elif status == QtMultimedia.QMediaPlayer.InvalidMedia:
                self._activate_gif_fallback()
        except Exception:
            return

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fallback.setGeometry(self.rect())
        if self._video is not None:
            self._video.setGeometry(self.rect())

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._synchronize_playback()

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        if self._player is not None:
            self._player.pause()
        elif self._movie is not None and self._movie.state() != QtGui.QMovie.NotRunning:
            self._movie.setPaused(True)
        super().hideEvent(event)


class SharedWorkspaceSurface(QtWidgets.QWidget):
    """Background animation, one broad blur, then existing page stack."""

    _ANIMATED_PAGE_TYPES = frozenset({"HomePage", "DatasetGalleryPage"})

    def __init__(self, pages: QtWidgets.QStackedWidget, parent=None, *, navigation=None) -> None:
        super().__init__(parent)
        self.setObjectName("SharedWorkspaceSurface")
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.backdrop = AnimatedCellBackdrop(self)
        self.wash = QtWidgets.QFrame(self)
        self.wash.setObjectName("SharedBackdropWash")
        self.wash.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.glass = QtWidgets.QFrame(self)
        self.glass.setObjectName("SharedBackdropGlass")
        self.glass.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        if os.environ.get("CELL_GENESIS_APP_CONTENTS"):
            self.glass.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.glass.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.pages = pages
        self.pages.setParent(self)
        self.pages.setObjectName("MainPageStack")
        self.pages.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.pages.setAutoFillBackground(False)
        self.navigation = navigation
        if navigation is not None:
            navigation.setParent(self)
            navigation.installEventFilter(self)
            navigation.show()
        self.pages.currentChanged.connect(self._synchronize_backdrop_playback)
        for index in range(self.pages.count()):
            page = self.pages.widget(index)
            signal = getattr(page, "scrollingChanged", None)
            if signal is not None:
                signal.connect(lambda _active: self._synchronize_backdrop_playback(self.pages.currentIndex()))
            backdrop_changed = getattr(page, "backdropChanged", None)
            if backdrop_changed is not None:
                backdrop_changed.connect(lambda: self._synchronize_backdrop_playback(self.pages.currentIndex()))
        self._glass_result = 0
        visual_style_controller().styleChanged.connect(self._style_changed)
        self._style_changed()
        self._synchronize_backdrop_playback(self.pages.currentIndex())

    def _style_changed(self, *_args):
        fancy = fancy_effects_enabled()
        self.refresh_glass_material()
        self._synchronize_backdrop_playback(self.pages.currentIndex())
        self.update()

    def _synchronize_backdrop_playback(self, index: int) -> None:
        page = self.pages.widget(index) if index >= 0 else None
        explicit = page.property("animatedBackdropEnabled") if page is not None else None
        enabled = (
            bool(explicit)
            if explicit is not None
            else page is not None and type(page).__name__ in self._ANIMATED_PAGE_TYPES
        )
        selected = getattr(self, "explicit_wallpaper", False)
        fancy = fancy_effects_enabled()
        self.backdrop.setVisible(fancy or selected)
        self.wash.setVisible(fancy and not selected)
        self.glass.setVisible(fancy and not selected)
        self.backdrop.set_scroll_active(bool(getattr(page, "_scroll_active", False)))
        self.backdrop.set_running(enabled or (selected and explicit is not False))
        self._layout_pages()

    def _layout_pages(self):
        rect = self.rect()
        inset = 0
        if self.navigation is not None and not self.navigation.isHidden():
            margin = min(14, rect.width() // 80)
            width = min(1680, rect.width() - 2 * margin)
            self.navigation.setGeometry((rect.width() - width) // 2, 7, width, self.navigation.height())
            inset = min(rect.height(), self.navigation.geometry().bottom() + 8)
        page = self.pages.currentWidget()
        overlay = getattr(page, "navigation_overlay_content", None)
        self.pages.setGeometry(rect if overlay is not None else rect.adjusted(0, inset, 0, 0))
        reserve_navigation = getattr(overlay, "set_navigation_inset", None)
        if reserve_navigation is not None:
            reserve_navigation(inset)

    def eventFilter(self, watched, event):
        if watched is self.navigation and event.type() in (
            QtCore.QEvent.ShowToParent, QtCore.QEvent.HideToParent, QtCore.QEvent.Resize,
        ):
            self._layout_pages()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        rect = self.rect()
        self.backdrop.setGeometry(rect)
        self.wash.setGeometry(rect)
        self.glass.setGeometry(rect)
        self._layout_pages()
        if self._glass_result in (1, 2) and not synchronize_macos_vibrancy(self.glass):
            self._glass_result = 0
            set_native_glass_state(self.glass, 0)
            QtCore.QTimer.singleShot(0, self._install_glass)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._install_glass)

    def _install_glass(self) -> None:
        if (
            not fancy_effects_enabled()
            or self._glass_result in (1, 2)
            or not self.isVisible()
            or not os.environ.get("CELL_GENESIS_APP_CONTENTS")
        ):
            return
        tint = _backdrop_glass_tint(self.glass)
        self._glass_result = apply_macos_vibrancy(
            self.glass,
            corner_radius=0.0,
            tint_red=tint[0],
            tint_green=tint[1],
            tint_blue=tint[2],
            tint_alpha=tint[3],
        )
        set_native_glass_state(self.glass, self._glass_result)

    def refresh_glass_material(self) -> None:
        if self._glass_result in (1, 2):
            remove_macos_vibrancy(self.glass)
        self._glass_result = 0
        set_native_glass_state(self.glass, 0)
        self.glass.update()
        QtCore.QTimer.singleShot(0, self._install_glass)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._glass_result:
            remove_macos_vibrancy(self.glass)
            self._glass_result = 0
        super().closeEvent(event)


class PageGlassController(QtCore.QObject):
    """Apply native material to a few large functional surfaces per page."""

    SURFACE_NAMES = {
        "HomeCard",
        "StorageManagerCard",
        "CreateDatasetCard",
        "AlgorithmControlsSurface",
        "AlgorithmWorkspaceSurface",
        "WebGLControlsSurface",
        "WebGLWorkspaceSurface",
        "VideoExportFormSurface",
        "VideoExportOutputSurface",
        "ControlPanel",
        "LineageWorkflowCard",
    }

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._results: dict[QtWidgets.QWidget, int] = {}
        self._pending: set[QtWidgets.QWidget] = set()
        self._sync_timer = QtCore.QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.timeout.connect(self._flush_pending)
        visual_style_controller().styleChanged.connect(self._style_changed)

    def _style_changed(self, *_args):
        self.remove_all()
        for widget in tuple(self._results):
            if not sip.isdeleted(widget) and widget.isVisible():
                self._schedule_sync(widget)

    def prepare_page(self, page: QtWidgets.QWidget) -> None:
        for widget in (page, *page.findChildren(QtWidgets.QWidget)):
            if widget.objectName() not in self.SURFACE_NAMES:
                continue
            # This describes the panel's role, not whether Cocoa glass is on.
            # Fresh Minimal pages need the same opaque stylesheet surface.
            if not widget.property("pageGlassSurface"):
                widget.setProperty("pageGlassSurface", True)
                widget.installEventFilter(self)
                owner, target = weakref.ref(self), weakref.ref(widget)
                def forget(_=None, owner=owner, target=target):
                    controller, host = owner(), target()
                    if controller is not None and host is not None:
                        controller._forget(host)
                widget.destroyed.connect(forget)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
            self._results.setdefault(widget, 0)
            if not fancy_effects_enabled() or widget.property("studioPanelRevealActive"):
                continue
            if not widget.property("pageGlassPrepared"):
                if os.environ.get("CELL_GENESIS_APP_CONTENTS"):
                    widget.setAttribute(QtCore.Qt.WA_NativeWindow, True)
                    widget.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
                widget.setAutoFillBackground(False)
                widget.setProperty("pageGlassPrepared", True)
            if widget.isVisible() and self._results[widget] not in (1, 2):
                result = 0
                if os.environ.get("CELL_GENESIS_APP_CONTENTS"):
                    tint = _page_glass_tint(widget)
                    result = apply_macos_vibrancy(
                        widget,
                        corner_radius=14.0,
                        tint_red=tint[0],
                        tint_green=tint[1],
                        tint_blue=tint[2],
                        tint_alpha=tint[3],
                        dark_theme=_uses_dark_theme(widget),
                        clear_style=True,
                        behind_window=(widget.objectName() == "ControlPanel"
                                       and not widget.property("overlaySidebar")),
                    )
                self._results[widget] = result
                set_native_glass_state(widget, result)

    def remove_all(self) -> None:
        for widget, result in tuple(self._results.items()):
            if sip.isdeleted(widget):
                self._forget(widget)
                continue
            if result in (1, 2):
                remove_macos_vibrancy(widget)
            set_native_glass_state(widget, 0)
            self._results[widget] = 0

    def _forget(self, widget) -> None:
        self._results.pop(widget, None)
        self._pending.discard(widget)

    def _schedule_sync(self, widget) -> None:
        if widget in self._pending:
            return
        self._pending.add(widget)
        self._sync_timer.start(0)

    def _flush_pending(self) -> None:
        pending, self._pending = self._pending, set()
        for widget in pending:
            if not sip.isdeleted(widget) and widget.isVisible():
                self.synchronize_page(widget)

    def eventFilter(self, watched, event):
        if (event.type() == QtCore.QEvent.DynamicPropertyChange
                and event.propertyName() == b"studioPanelRevealActive"):
            # A native sibling cannot inherit the Qt widget's animated clip.
            if watched.property("studioPanelRevealActive"):
                if self._results.get(watched, 0) in (1, 2):
                    remove_macos_vibrancy(watched)
                    self._results[watched] = 0
                    set_native_glass_state(watched, 0)
            elif watched.isVisible():
                self._schedule_sync(watched)
        elif event.type() in (QtCore.QEvent.Show, QtCore.QEvent.Resize,
                            QtCore.QEvent.Move, QtCore.QEvent.ParentChange):
            self._schedule_sync(watched)
        elif event.type() in (QtCore.QEvent.Hide, QtCore.QEvent.Close):
            self._pending.discard(watched)
            if self._results.get(watched, 0) in (1, 2):
                remove_macos_vibrancy(watched)
                self._results[watched] = 0
                set_native_glass_state(watched, 0)
        return False

    def synchronize_page(self, page: QtWidgets.QWidget) -> None:
        for widget, result in tuple(self._results.items()):
            if sip.isdeleted(widget):
                self._forget(widget)
                continue
            if result in (1, 2) and (widget is page or page.isAncestorOf(widget)):
                if synchronize_macos_vibrancy(widget):
                    continue
                # Qt can replace a native NSView while keeping the same Python
                # widget. A cached success then points at a dead Cocoa host.
                self._results[widget] = 0
                set_native_glass_state(widget, 0)
        self.prepare_page(page)
