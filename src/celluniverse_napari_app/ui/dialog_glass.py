from __future__ import annotations

from PyQt5 import QtCore, QtWidgets

from .native_glass import remove_macos_vibrancy, set_native_glass_state
from .theme import theme_notifier
from .visual_style import visual_style_controller


class DialogGlassManager(QtCore.QObject):
    """Keep popup text and opaque surfaces owned by the same Qt theme.

    The public name stays compatible with existing callers. Native transparent
    popup backgrounds used the macOS window appearance while Qt painted its own
    text, which could combine a light backing plate with dark-theme white text.
    Decorative effects belong inside an opaque, readable popup instead.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        visual_style_controller().styleChanged.connect(self._style_changed)
        theme_notifier().changed.connect(self._style_changed)

    def _style_changed(self, *_args):
        for popup in QtWidgets.QApplication.allWidgets():
            if (isinstance(popup, (QtWidgets.QDialog, QtWidgets.QMenu))
                    and not isinstance(popup, QtWidgets.QFileDialog)):
                self._remove(popup)
                self._prepare(popup)
                popup.update()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if not isinstance(watched, (QtWidgets.QDialog, QtWidgets.QMenu)):
            return False
        # Native file panels own security scoped access and should keep the
        # platform appearance expected by macOS and App Store review.
        if isinstance(watched, QtWidgets.QFileDialog):
            return False

        event_type = event.type()
        if event_type == QtCore.QEvent.Polish:
            self._prepare(watched)
        elif event_type == QtCore.QEvent.Show:
            self._prepare(watched)
            self._install(watched)
        elif event_type in (QtCore.QEvent.Hide, QtCore.QEvent.Close):
            self._remove(watched)
        return False

    @staticmethod
    def _prepare(popup: QtWidgets.QWidget) -> None:
        popup.setProperty("appLiquidGlass", False)
        popup.setProperty("themeOwnedPopup", True)
        popup.setAttribute(QtCore.Qt.WA_TranslucentBackground, False)
        popup.setAttribute(QtCore.Qt.WA_NoSystemBackground, False)
        popup.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        popup.setAutoFillBackground(True)
        popup.setPalette(QtWidgets.QApplication.instance().palette())
        # A popup can be created while the main window is inactive. Populate
        # every palette group, not just the active-window text colors.
        popup.style().unpolish(popup)
        popup.style().polish(popup)

    @staticmethod
    def _install(popup: QtWidgets.QWidget) -> None:
        DialogGlassManager._remove(popup)

    @staticmethod
    def _remove(popup: QtWidgets.QWidget) -> None:
        if int(popup.property("nativeGlassResult") or 0) not in (1, 2):
            return
        remove_macos_vibrancy(popup)
        set_native_glass_state(popup, 0)


def install_dialog_glass(app: QtWidgets.QApplication) -> DialogGlassManager:
    """Install once and retain the filter for the QApplication lifetime."""

    existing = app.property("dialogGlassManager")
    if isinstance(existing, DialogGlassManager):
        return existing
    manager = DialogGlassManager(app)
    app.installEventFilter(manager)
    app.setProperty("dialogGlassManager", manager)
    return manager
