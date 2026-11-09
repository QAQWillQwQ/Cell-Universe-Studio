"""One live decoration preference, independent of color theme and data state."""

from PyQt5 import QtCore, QtWidgets, sip


VISUAL_STYLE_SETTING = "appearance/visual_style"


def normalize_visual_style(value):
    return "minimal" if str(value).strip().lower() == "minimal" else "fancy"


def fancy_effects_enabled():
    app = QtWidgets.QApplication.instance()
    return app is None or normalize_visual_style(app.property("cellGenesisVisualStyle")) == "fancy"


class VisualStyleController(QtCore.QObject):
    styleChanged = QtCore.pyqtSignal(str)

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        app.installEventFilter(self)

    def _update_shadow(self, widget):
        effect = widget.graphicsEffect()
        if not isinstance(effect, QtWidgets.QGraphicsDropShadowEffect):
            return
        previous = effect.property("studioFancyShadowEnabled")
        if not fancy_effects_enabled():
            if previous is None:
                effect.setProperty("studioFancyShadowEnabled", effect.isEnabled())
            effect.setEnabled(False)
        elif previous is not None:
            effect.setEnabled(bool(previous))
            effect.setProperty("studioFancyShadowEnabled", None)

    def eventFilter(self, watched, event):
        if (event.type() in (QtCore.QEvent.Show, QtCore.QEvent.Polish)
                and isinstance(watched, QtWidgets.QWidget)
                and not sip.isdeleted(watched)):
            self._update_shadow(watched)
        return False

    def set_style(self, value):
        style = normalize_visual_style(value)
        previous = self.app.property("cellGenesisVisualStyle")
        self.app.setProperty("cellGenesisVisualStyle", style)
        from .theme import apply_theme
        apply_theme(self.app, str(self.app.property("cellGenesisTheme") or "dark"))
        if previous != style:
            self.styleChanged.emit(style)
        for widget in self.app.allWidgets():
            self._update_shadow(widget)
            widget.update()
        return style


def visual_style_controller():
    app = QtWidgets.QApplication.instance()
    if app is None:
        raise RuntimeError("Visual style requires a QApplication")
    controller = getattr(app, "_studio_visual_style_controller", None)
    if controller is None:
        controller = VisualStyleController(app)
        app._studio_visual_style_controller = controller
    return controller


def apply_visual_style(app, style):
    """Apply without persistence; only an explicit UI choice writes settings."""
    if app is not QtWidgets.QApplication.instance():
        raise ValueError("Visual style must target the active QApplication")
    return visual_style_controller().set_style(style)
