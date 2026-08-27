from __future__ import annotations

from PyQt5 import QtCore, QtWidgets

from .native_glass import apply_macos_vibrancy, remove_macos_vibrancy, set_native_glass_state


class DialogGlassManager(QtCore.QObject):
    """Give application owned popups one consistent native glass surface.

    Covers menus as well as dialogs. A dropdown is a popup window of its own,
    so without this it stays a flat opaque plate sitting on top of a window
    that is otherwise all glass.
    """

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
        if popup.property("appLiquidGlass"):
            return
        popup.setProperty("appLiquidGlass", True)
        popup.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        popup.setAutoFillBackground(False)
        if isinstance(popup, QtWidgets.QMenu):
            # Qt drops a square platform shadow behind the popup, which frames
            # the rounded glass with a hard corner. The glass carries its own.
            popup.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
            popup.setWindowFlag(QtCore.Qt.NoDropShadowWindowHint, True)
            popup.setObjectName(popup.objectName() or "AppLiquidGlassMenu")
            return
        popup.setObjectName(popup.objectName() or "AppLiquidGlassDialog")

    @staticmethod
    def _install(popup: QtWidgets.QWidget) -> None:
        if int(popup.property("nativeGlassResult") or 0) in (1, 2):
            return
        menu = isinstance(popup, QtWidgets.QMenu)
        # Clear is the thinner of the two public glass styles and is what the
        # system volume and brightness HUDs read like. The tint is kept very
        # low as well: anything heavier turns the material into a plate and
        # the blurred backdrop stops showing through.
        result = apply_macos_vibrancy(
            popup,
            corner_radius=12.0 if menu else 16.0,
            tint_red=0.20,
            tint_green=0.10,
            tint_blue=0.30,
            tint_alpha=0.03 if menu else 0.04,
            clear_style=True,
            behind_window=True,
        )
        set_native_glass_state(popup, result)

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
