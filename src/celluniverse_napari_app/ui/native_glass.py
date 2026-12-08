from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import weakref
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets


GLASS_DISABLE_ENV = "CELL_GENESIS_DISABLE_GLASS"


def native_symbol_icon(symbol: str, color: QtGui.QColor) -> QtGui.QIcon:
    """Use the same macOS system glyph in Qt-painted navigation and AppKit controls."""
    if sys.platform != "darwin":
        return QtGui.QIcon()
    try:
        from AppKit import NSFontWeightRegular, NSImage, NSImageSymbolConfiguration
    except ImportError:
        return QtGui.QIcon()
    image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None)
    if image is None:
        return QtGui.QIcon()
    # Rasterize once at a Retina-friendly size and preserve the original alpha mask.
    config = NSImageSymbolConfiguration.configurationWithPointSize_weight_(44, NSFontWeightRegular)
    data = image.imageWithSymbolConfiguration_(config).TIFFRepresentation()
    pixmap = QtGui.QPixmap()
    if data is None or not pixmap.loadFromData(bytes(data)):
        return QtGui.QIcon()
    painter = QtGui.QPainter(pixmap)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
    painter.fillRect(pixmap.rect(), color)
    painter.end()
    return QtGui.QIcon(pixmap)


class NativeGlassRegion(QtCore.QObject):
    """Actual AppKit decoration over an existing Qt window, with native text.

    No native child QWidget is created. Qt continues receiving every pointer,
    keyboard, focus and accessibility action. The decorative Cocoa view has
    hitTest=nil and owns its sharp system symbol and text above live glass.
    Unavailable material means a plain caller supplied control, never a lens.
    """

    def __init__(self, widget, *, role="control"):
        super().__init__(widget)
        self._widget_ref = weakref.ref(widget)
        self.role = role
        self._rect = QtCore.QRectF()
        self._state = {}
        self._handle = 0
        self._bridge = None
        self._window_ref = None
        self._active = False
        self._shown = False
        self._last_payload = None
        self._watched = []
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._synchronize)
        self._watch_ancestors()
        widget.destroyed.connect(self.close)
        from .theme import theme_notifier
        from .visual_style import visual_style_controller
        theme_notifier().changed.connect(self._schedule)
        visual_style_controller().styleChanged.connect(self._schedule)

    @property
    def active(self):
        return self._active

    @property
    def widget(self):
        return self._widget_ref()

    def _watch_ancestors(self):
        from PyQt5 import sip
        for reference in self._watched:
            watched = reference()
            if watched is not None and not sip.isdeleted(watched):
                watched.removeEventFilter(self)
        self._watched = []
        watched = self.widget
        while watched is not None:
            watched.installEventFilter(self)
            self._watched.append(weakref.ref(watched))
            if watched.isWindow():
                break
            watched = watched.parentWidget()

    def update(self, rect, *, text="", symbol="", color=None,
               active=False, hovered=False, pressed=False, details=None):
        self._rect = QtCore.QRectF(rect)
        self._shown = not self._rect.isEmpty()
        color = QtGui.QColor(color) if color is not None else self.widget.palette().color(QtGui.QPalette.Highlight)
        self._state = dict(text=str(text), symbol=str(symbol), role=self.role,
                           red=color.redF(), green=color.greenF(), blue=color.blueF(),
                           active=bool(active), hovered=bool(hovered), pressed=bool(pressed))
        if details:
            self._state.update(details)
        self._synchronize()
        return self._active

    def hide(self):
        self._shown = False
        self._synchronize()

    def close(self, *_args):
        from PyQt5 import sip
        if not sip.isdeleted(self._timer):
            self._timer.stop()
        handle, self._handle = self._handle, 0
        if handle and self._bridge is not None:
            self._bridge.CGSRemoveGlassRegion(ctypes.c_void_p(handle))
        self._window_ref = None
        self._last_payload = None
        self._active = False
        if not _args and self.widget is not None and not sip.isdeleted(self.widget):
            self.widget.setProperty("nativeRegionActive", False)
            self.widget.update()

    def _schedule(self, *_args):
        self._timer.start(0)

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QtCore.QEvent.ParentAboutToChange and watched is self.widget:
            self.close()
        if kind == QtCore.QEvent.ParentChange and watched is self.widget:
            self._watch_ancestors()
        if kind in (QtCore.QEvent.Show, QtCore.QEvent.Hide,
                    QtCore.QEvent.ShowToParent, QtCore.QEvent.HideToParent,
                    QtCore.QEvent.Move, QtCore.QEvent.Resize,
                    QtCore.QEvent.LayoutRequest, QtCore.QEvent.ParentChange,
                    QtCore.QEvent.WindowStateChange, QtCore.QEvent.ZOrderChange,
                    QtCore.QEvent.ChildAdded, QtCore.QEvent.ChildRemoved):
            self._last_payload = None
            self._schedule()
        return False

    def _set_active(self, active):
        if self._active == active:
            return
        self._active = active
        self.widget.setProperty("nativeRegionActive", active)
        self.widget.update()

    def _synchronize(self):
        from PyQt5 import sip
        if self.widget is None or sip.isdeleted(self.widget):
            return
        requested = _has_cocoa_window() and glass_effects_enabled()
        visible = requested and self._shown and self.widget.isVisible() and not self.widget.window().isMinimized()
        window = self.widget.window()
        previous_window = self._window_ref() if self._window_ref is not None else None
        if previous_window is not None and previous_window is not window:
            self.close()
        if not self._handle and visible:
            bridge = _load_bridge(self.widget)
            if bridge is None or not _configure_region_bridge(bridge):
                self._set_active(False)
                return
            # Only the existing top-level window gets a native ID. Never ask
            # for the owner's winId, which would change the OpenGL hierarchy.
            handle = bridge.CGSCreateGlassRegion(ctypes.c_void_p(int(window.winId())))
            if not handle:
                self._set_active(False)
                return
            self._bridge, self._handle, self._window_ref = bridge, int(handle), weakref.ref(window)
        if not self._handle:
            self._set_active(False)
            return
        origin = self.widget.mapTo(window, QtCore.QPoint())
        rect = self._rect.translated(origin)
        state = dict(self._state, visible=visible, dark=_app_uses_dark_theme(self.widget), enabled=self.widget.isEnabled())
        state["hovered"] = bool(state.get("hovered")) and state["enabled"]
        # Qt clips non-native children to their ancestors. The top-level
        # decoration mirrors that clipping, including scrolling viewports.
        clip = (QtCore.QRectF(self._rect) if getattr(self, "allow_parent_overflow", False)
                else QtCore.QRectF(self.widget.rect()))
        # A parented dialog has its own native window and coordinate system.
        # Its owner and the owner's child widgets cannot clip its contents.
        ancestor = self.widget
        while ancestor is not window:
            ancestor = ancestor.parentWidget()
            pos = self.widget.mapFrom(ancestor, QtCore.QPoint())
            clip = clip.intersected(QtCore.QRectF(ancestor.rect()).translated(pos))
        clip = clip.intersected(self._rect)
        state["clip"] = [clip.x()-self._rect.x(), clip.y()-self._rect.y(), clip.width(), clip.height()]
        if clip.isEmpty():
            state["visible"] = False
        payload = (rect.x(), rect.y(), rect.width(), rect.height(), json.dumps(state).encode("utf-8"))
        if payload == self._last_payload:
            return
        result = self._bridge.CGSUpdateGlassRegion(ctypes.c_void_p(self._handle), *payload)
        if int(result) != 2:
            self.close()
            return
        self._last_payload = payload
        self._set_active(int(result) == 2 and bool(state["visible"]))


def _configure_region_bridge(bridge):
    if getattr(bridge, "_studio_regions_configured", False):
        return True
    try:
        bridge.CGSCreateGlassRegion.argtypes = [ctypes.c_void_p]
        bridge.CGSCreateGlassRegion.restype = ctypes.c_void_p
        bridge.CGSUpdateGlassRegion.argtypes = [ctypes.c_void_p, *([ctypes.c_double] * 4), ctypes.c_char_p]
        bridge.CGSUpdateGlassRegion.restype = ctypes.c_int
        bridge.CGSRemoveGlassRegion.argtypes = [ctypes.c_void_p]
        bridge.CGSRemoveGlassRegion.restype = None
        bridge._studio_regions_configured = True
        return True
    except AttributeError:
        return False


def measure_native_button_width(widget, text, symbol="", font_size=13.):
    """Measure the same AppKit cell that paints the complete button label.

    Return the native region width in logical points, or None for plain Qt.
    Callers add their own outer paint inset, never a device-pixel multiplier.
    """
    if not _has_cocoa_window() or not glass_effects_enabled():
        return None
    bridge = _load_bridge(widget)
    if bridge is None:
        return None
    try:
        measure = bridge.CGSMeasureGlassButtonWidth
        measure.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double]
        measure.restype = ctypes.c_double
        width = float(measure(str(text).encode("utf-8"), str(symbol).encode("utf-8"), float(font_size)))
        return width if math.isfinite(width) and width > 0 else None
    except (AttributeError, TypeError, ValueError, OSError):
        return None


class _NativeGlassLifetime(QtCore.QObject):
    """Follow a Qt host without creating new native views during teardown.

    A Cocoa material is a sibling of its Qt host, so hiding the Qt widget does
    not hide the sibling automatically. Geometry alone is not enough either:
    scrolling changes the host's visible rectangle and Qt can replace its
    native view during reparenting. Keep these changes on the UI event loop and
    remove the old attachment while that native pointer is still valid.
    """

    def __init__(self, widget: QtWidgets.QWidget) -> None:
        super().__init__(widget)
        self._native_view = 0
        self._bridge = None
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._synchronize)
        widget.installEventFilter(self)

    def bind(self, bridge, native_view: int) -> None:
        self._bridge = bridge
        self._native_view = native_view

    def detach(self) -> bool:
        self._timer.stop()
        native_view, self._native_view = self._native_view, 0
        if not native_view or self._bridge is None:
            return False
        self._bridge.CGSRemoveGlass(ctypes.c_void_p(native_view))
        return True

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        surface_destroyed = (
            kind == QtCore.QEvent.PlatformSurface
            and (not isinstance(event, QtGui.QPlatformSurfaceEvent)
                 or event.surfaceEventType() == QtGui.QPlatformSurfaceEvent.SurfaceAboutToBeDestroyed)
        )
        if kind == QtCore.QEvent.ParentAboutToChange or surface_destroyed:
            self.detach()
        elif kind in {
            QtCore.QEvent.Show, QtCore.QEvent.Hide,
            QtCore.QEvent.ShowToParent, QtCore.QEvent.HideToParent,
            QtCore.QEvent.Move, QtCore.QEvent.Resize,
            QtCore.QEvent.ParentChange, QtCore.QEvent.ZOrderChange,
        } and self._native_view:
            # Wait until Qt has finished changing its QNSView hierarchy. One
            # queued update also coalesces a resize or scroll burst.
            self._timer.start(0)
        return False

    def _synchronize(self) -> None:
        if self._native_view and self._bridge is not None:
            self._bridge.CGSSynchronizeGlass(ctypes.c_void_p(self._native_view))


def _track_native_host(widget: QtWidgets.QWidget, bridge, native_view: int) -> None:
    if not isinstance(widget, QtWidgets.QWidget):
        return
    tracker = getattr(widget, "_native_glass_lifetime", None)
    if tracker is None:
        tracker = _NativeGlassLifetime(widget)
        widget._native_glass_lifetime = tracker
    tracker.bind(bridge, native_view)


def _has_cocoa_window() -> bool:
    # Offscreen Qt IDs are integers too, but never AppKit NSView pointers.
    # Both package modes use this guard, including their acceptance runs.
    app = QtWidgets.QApplication.instance()
    return sys.platform == "darwin" and app is not None and app.platformName().lower() == "cocoa"


def prepare_canvas_overlay(widget: QtWidgets.QWidget) -> None:
    """Keep overlays in the QOpenGLWidget's Qt composition tree.

    Do this before showing the widget or asking for winId(): native siblings
    and translucent child windows bypass Qt's backing-store invalidation.
    The normal stylesheet supplies the panel tint without an AppKit surface.
    """
    from PyQt5 import QtCore

    widget.setProperty("qtCanvasOverlay", True)
    widget.setAttribute(QtCore.Qt.WA_StyledBackground, True)
    widget.setAutoFillBackground(False)
    widget.setProperty("nativeGlassActive", False)
    widget.setProperty("nativeGlassResult", 0)


def glass_effects_enabled() -> bool:
    """Allow deterministic A/B profiling without changing the shipped UI."""

    from .visual_style import fancy_effects_enabled
    return fancy_effects_enabled() and os.environ.get(GLASS_DISABLE_ENV, "").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }


def _report(widget: QtWidgets.QWidget, message: str) -> None:
    """Write native glass status into the packaged application log."""

    host_name = widget.objectName() or type(widget).__name__
    print(
        f"[native-glass] host={host_name} {message}",
        file=sys.stderr,
        flush=True,
    )


def _load_bridge(widget: QtWidgets.QWidget):
    if sys.platform != "darwin":
        return None

    contents = os.environ.get("CELL_GENESIS_APP_CONTENTS")
    if not contents:
        _report(widget, "result=0 CELL_GENESIS_APP_CONTENTS is not set")
        return None
    library_path = (
        Path(contents) / "Frameworks" / "libCellGenesisGlass.dylib"
    ).resolve(strict=False)
    if not library_path.is_file():
        _report(widget, f"result=0 bridge is missing: {library_path}")
        return None

    bridge = getattr(_load_bridge, "_bridge", None)
    loaded_path = getattr(_load_bridge, "_bridge_path", None)
    if bridge is not None and loaded_path == library_path:
        return bridge

    try:
        bridge = ctypes.CDLL(os.fspath(library_path))
        bridge.CGSGlassBridgeVersion.argtypes = []
        bridge.CGSGlassBridgeVersion.restype = ctypes.c_int
        bridge.CGSSystemUsesDarkAppearance.argtypes = []
        bridge.CGSSystemUsesDarkAppearance.restype = ctypes.c_int
        bridge.CGSInstallGlass.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        bridge.CGSInstallGlass.restype = ctypes.c_int
        bridge.CGSInstallGlyphGlass.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        bridge.CGSInstallGlyphGlass.restype = ctypes.c_int
        bridge.CGSRemoveGlass.argtypes = [ctypes.c_void_p]
        bridge.CGSRemoveGlass.restype = None
        bridge.CGSSynchronizeGlass.argtypes = [ctypes.c_void_p]
        bridge.CGSSynchronizeGlass.restype = ctypes.c_int
        bridge.CGSDumpGlassDiagnostics.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        bridge.CGSDumpGlassDiagnostics.restype = None
        version = int(bridge.CGSGlassBridgeVersion())
        if version != 10:
            raise RuntimeError(f"unsupported bridge ABI version {version}")
    except Exception as exc:
        _report(widget, f"result=0 {type(exc).__name__}: {exc}")
        return None

    _load_bridge._bridge = bridge
    _load_bridge._bridge_path = library_path
    return bridge


def system_uses_dark_appearance(widget: QtWidgets.QWidget) -> bool:
    """Read current macOS effective appearance without changing Qt palette."""

    bridge = (
        _load_bridge(widget)
        if _has_cocoa_window() and os.environ.get("CELL_GENESIS_APP_CONTENTS")
        else None
    )
    if bridge is not None:
        try:
            result = int(bridge.CGSSystemUsesDarkAppearance())
            if result in (0, 1):
                return bool(result)
        except Exception as exc:
            _report(widget, f"appearance query failed: {type(exc).__name__}: {exc}")
    # Non packaged and non macOS runs keep their current palette as fallback.
    color = widget.palette().color(QtGui.QPalette.Window)
    return color.lightness() < 128


def set_dialog_appearance(widget: QtWidgets.QDialog, theme) -> None:
    if not _has_cocoa_window() or not os.environ.get("CELL_GENESIS_APP_CONTENTS"):
        return
    bridge = _load_bridge(widget)
    if bridge is None or not hasattr(bridge, "CGSSetDialogAppearance"):
        return
    color = QtGui.QColor(theme.window)
    setter = bridge.CGSSetDialogAppearance
    setter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    setter.restype = None
    setter(int(widget.winId()), theme.name == "dark", color.redF(), color.greenF(), color.blueF())


def apply_macos_vibrancy(
    widget: QtWidgets.QWidget,
    *,
    corner_radius: float = 18.0,
    tint_red: float = 0.22,
    tint_green: float = 0.10,
    tint_blue: float = 0.36,
    tint_alpha: float = 0.16,
    dark_theme: bool | None = None,
    clear_style: bool = False,
    behind_window: bool = False,
    material_opacity: float = 1.0,
) -> int:
    """Install Cocoa glass and return 2=glass, 1=blur, or 0=failure.

    ``dark_theme`` should be the same boolean the caller already used to pick
    ``tint_*`` above. Left unset it falls back to ``_app_uses_dark_theme``,
    but that fallback reads ``widget.palette()`` while callers pick tints
    from ``app.property("cellGenesisTheme")`` (see initial_state_tool's
    ``_uses_dark_theme``); when those two disagree mid-theme-switch the
    native material ends up light while the tint stays dark-themed, painting
    surfaces like the sequence timeline a pale lavender instead of dark.
    Passing the caller's own value keeps material and tint in lockstep.
    """

    if (bool(widget.property("qtCanvasOverlay"))
            or not _has_cocoa_window() or not glass_effects_enabled()):
        return 0
    bridge = _load_bridge(widget)
    if bridge is None:
        return 0

    try:
        native_view = int(widget.winId())
        if native_view == 0:
            _report(widget, "result=0 Qt did not create a native panel view")
            return 0
        resolved_dark_theme = (
            _app_uses_dark_theme(widget) if dark_theme is None else bool(dark_theme)
        )
        result = int(
            bridge.CGSInstallGlass(
                ctypes.c_void_p(native_view),
                float(corner_radius),
                float(tint_red),
                float(tint_green),
                float(tint_blue),
                float(tint_alpha),
                int(resolved_dark_theme),
                int(bool(clear_style)),
                # The native tooltip has four rounded corners, including its
                # behind-window blur. Titled dialogs meet the titlebar flush.
                2 if behind_window and widget.inherits("QTipLabel") else int(bool(behind_window)),
            )
        )
        if result in (1, 2):
            if material_opacity != 1.0 and hasattr(bridge, "CGSSetGlassOpacity"):
                setter = bridge.CGSSetGlassOpacity
                setter.argtypes = [ctypes.c_void_p, ctypes.c_double]
                setter.restype = None
                setter(native_view, material_opacity)
            _track_native_host(widget, bridge, native_view)
        if result == 2:
            _report(widget, "result=2 NSGlassEffectView active")
        elif result == 1:
            _report(widget, "result=1 NSVisualEffectView fallback active")
        else:
            _report(widget, f"result=0 CGSInstallGlass returned {result}")
        return result if result in (1, 2) else 0
    except Exception as exc:
        _report(widget, f"result=0 {type(exc).__name__}: {exc}")
        return 0


def apply_macos_glyph_glass(
    widget: QtWidgets.QWidget,
    mask_png_path: str | Path,
    *,
    dark_theme: bool | None = None,
) -> int:
    """Clip live desktop material to a transparent PNG wordmark.

    The dedicated child ``widget`` must cover exactly the logo rectangle,
    inside a translucent top-level window. Its paint must leave the background
    clear. The PNG alpha supplies the shape, not a screenshot or a desktop
    texture. Return 2=system glass, 1=system blur, or 0=unavailable. A masked
    native material does not imply physically exact refraction at each glyph.
    Use ``remove_macos_vibrancy(widget)`` when hiding or closing this host.
    """

    if (bool(widget.property("qtCanvasOverlay"))
            or not _has_cocoa_window() or not glass_effects_enabled()):
        return 0
    mask_path = Path(mask_png_path).expanduser().resolve(strict=False)
    if not mask_path.is_file():
        _report(widget, f"glyph result=0 mask is missing: {mask_path}")
        return 0
    bridge = _load_bridge(widget)
    if bridge is None:
        return 0
    try:
        native_view = int(widget.winId())
        if native_view == 0:
            _report(widget, "glyph result=0 Qt did not create a native host")
            return 0
        resolved_dark_theme = (
            _app_uses_dark_theme(widget) if dark_theme is None else bool(dark_theme)
        )
        result = int(bridge.CGSInstallGlyphGlass(
            ctypes.c_void_p(native_view),
            os.fsencode(mask_path),
            int(resolved_dark_theme),
        ))
        if result in (1, 2):
            _track_native_host(widget, bridge, native_view)
        if result == 2:
            _report(widget, "glyph result=2 masked NSGlassEffectView active")
        elif result == 1:
            _report(widget, "glyph result=1 masked NSVisualEffectView active")
        else:
            _report(widget, f"glyph result=0 installation returned {result}")
        return result if result in (1, 2) else 0
    except Exception as exc:
        _report(widget, f"glyph result=0 {type(exc).__name__}: {exc}")
        return 0


def _app_uses_dark_theme(widget: QtWidgets.QWidget) -> bool:
    """Use Studio theme, including manual override, for native material."""

    app = QtWidgets.QApplication.instance()
    if app is not None:
        theme_name = str(app.property("cellGenesisTheme") or "").strip().lower()
        if theme_name in {"dark", "light"}:
            return theme_name == "dark"
    color = widget.palette().color(QtGui.QPalette.Window)
    return color.lightness() < 128


def set_native_glass_state(widget: QtWidgets.QWidget, result: int) -> None:
    """Expose native material state to Qt styling and repaint immediately."""

    active = int(result) in (1, 2)
    if (widget.property("nativeGlassResult") == (int(result) if active else 0)
            and widget.property("nativeGlassActive") == active):
        return
    widget.setProperty("nativeGlassActive", active)
    widget.setProperty("nativeGlassResult", int(result) if active else 0)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def remove_macos_vibrancy(widget: QtWidgets.QWidget) -> bool:
    """Remove a native glass sibling before its Qt host is hidden or deleted."""

    if not _has_cocoa_window():
        return False
    bridge = getattr(_load_bridge, "_bridge", None)
    if bridge is None:
        return False
    try:
        tracker = getattr(widget, "_native_glass_lifetime", None)
        if tracker is not None:
            removed = tracker.detach()
            if removed:
                _report(widget, "removed")
            return removed
        native_view = int(widget.winId())
        if native_view == 0:
            return False
        bridge.CGSRemoveGlass(ctypes.c_void_p(native_view))
        _report(widget, "removed")
        return True
    except Exception as exc:
        _report(widget, f"remove failed: {type(exc).__name__}: {exc}")
        return False


def synchronize_macos_vibrancy(widget: QtWidgets.QWidget) -> bool:
    """Reattach cached material after Qt changes a native page hierarchy."""

    if not _has_cocoa_window():
        return False
    bridge = getattr(_load_bridge, "_bridge", None)
    if bridge is None:
        return False
    try:
        native_view = int(widget.winId())
        if native_view == 0:
            return False
        synchronized = bool(
            bridge.CGSSynchronizeGlass(ctypes.c_void_p(native_view))
        )
        if not synchronized:
            _report(widget, "sync found stale native host")
        return synchronized
    except Exception as exc:
        _report(widget, f"sync failed: {type(exc).__name__}: {exc}")
        return False


def dump_macos_glass_diagnostics(
    widget: QtWidgets.QWidget,
    reason: str,
) -> bool:
    """Print native view, material and window state for one live glass host."""

    if widget.property("qtCanvasOverlay"):
        _report(widget, f"diagnostic reason={reason} composition=qt")
        return False
    if not _has_cocoa_window():
        return False
    bridge = _load_bridge(widget)
    if bridge is None:
        return False
    try:
        native_view = int(widget.winId())
        parent = widget.parentWidget()
        window = widget.window()
        _report(
            widget,
            "diagnostic "
            f"reason={reason} winId=0x{native_view:x} "
            f"visible={widget.isVisible()} hidden={widget.isHidden()} "
            f"geometry={widget.geometry().getRect()} size={widget.size().width()}x{widget.size().height()} "
            f"parent={parent.objectName() if parent is not None else '(none)'} "
            f"window={window.objectName() if window is not None else '(none)'} "
            f"dpr={widget.devicePixelRatioF():.3f}",
        )
        bridge.CGSDumpGlassDiagnostics(
            ctypes.c_void_p(native_view),
            reason.encode("utf-8", errors="replace"),
        )
        return True
    except Exception as exc:
        _report(widget, f"diagnostic failed: {type(exc).__name__}: {exc}")
        return False
