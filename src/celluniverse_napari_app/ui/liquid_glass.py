"""Plain compatibility controls; real glass is supplied by AppKit.

Kept out of initial_state_tool so the top navigation bar can use it without
importing that module, which pulls in napari and the whole editor.
"""

from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets



def refract_backdrop(backdrop, body, **kwargs):
    """Compatibility only: synthetic Qt refraction is intentionally removed."""
    return None


def widget_uses_dark_glass(widget: QtWidgets.QWidget) -> bool:
    app = QtWidgets.QApplication.instance()
    if app is not None:
        configured = str(app.property("cellGenesisTheme") or "").strip().lower()
        if configured in {"dark", "light"}:
            return configured == "dark"
    return widget.palette().color(QtGui.QPalette.Window).lightnessF() < 0.5


def paint_liquid_glass(
    painter: QtGui.QPainter,
    body: QtCore.QRectF,
    radius: float,
    *,
    dark: bool,
    backdrop: QtGui.QImage | None = None,
    tint: QtGui.QColor | None = None,
    pressed: bool = False,
) -> None:
    """Draw a plain fallback; actual material belongs exclusively to AppKit."""
    device = painter.device()
    if isinstance(device, QtWidgets.QWidget):
        host = device
        while host is not None:
            if bool(host.property("nativeGlassActive")):
                # A verified material already supplies this panel's backing.
                # Custom dialog painters must not cover it with fallback fill.
                return
            host = host.parentWidget()
    palette = QtWidgets.QApplication.palette()
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.setBrush(palette.color(QtGui.QPalette.Midlight if pressed else QtGui.QPalette.Button))
    painter.setPen(QtGui.QPen(palette.color(QtGui.QPalette.Mid), 1))
    painter.drawRoundedRect(body, min(4., radius), min(4., radius))
    painter.restore()


class GlassDragDeformation(QtCore.QObject):
    """Compatibility gesture interface; no simulated material deformation."""
    def __init__(self, owner):
        super().__init__(owner)
        self._timer = QtCore.QTimer(self)
        self._amount = 0.
    @property
    def amount(self):
        return 0.
    def begin(self, x):
        pass
    def track(self, x):
        pass
    def release(self):
        pass
    def apply(self, body):
        return QtCore.QRectF(body)


def paint_glass_tool_button(
    button: QtWidgets.QAbstractButton,
    painter: QtGui.QPainter,
    *,
    radius: float | None = None,
) -> bool:
    """Return True when AppKit owns the material and semantic icon."""
    body = QtCore.QRectF(button.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
    symbols = {
        "DimensionModeToolButton": "square.3.layers.3d" if button.isChecked() else "square.on.square",
        "FullscreenToolButton": "arrow.down.right.and.arrow.up.left" if getattr(button, "_exit_mode", False) else "arrow.up.left.and.arrow.down.right",
        "CameraViewToolButton": "globe",
        "NapariToolsButton": "wrench.and.screwdriver",
        "DiagnosticModeToolButton": "magnifyingglass",
        "OverlayVisibilityButton": "eye.slash" if getattr(button, "_observation_mode", "") else "eye",
    }
    symbol = symbols.get(type(button).__name__, "")
    if symbol:
        from .native_glass import NativeGlassRegion
        region = getattr(button, "_native_material", None)
        if region is None:
            region = button._native_material = NativeGlassRegion(button)
        accent = QtGui.QColor(button.property("toolAccent") or button.palette().color(QtGui.QPalette.Highlight))
        if region.update(body, symbol=symbol, color=accent, active=button.isChecked(),
                         hovered=button.underMouse(), pressed=button.isDown()):
            return True
    paint_liquid_glass(painter, body, radius or 4., dark=widget_uses_dark_glass(button), pressed=button.isDown())
    return False
