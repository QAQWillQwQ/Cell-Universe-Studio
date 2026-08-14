from __future__ import annotations

from PyQt5 import QtCore, QtWidgets

from .native_glass import apply_macos_vibrancy, remove_macos_vibrancy, set_native_glass_state


class DialogGlassManager(QtCore.QObject):
    """Give application owned popups one consistent native glass surface."""

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if not isinstance(watched, QtWidgets.QDialog):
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
    def _prepare(dialog: QtWidgets.QDialog) -> None:
        if dialog.property("appLiquidGlass"):
            return
        dialog.setProperty("appLiquidGlass", True)
        dialog.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        dialog.setAutoFillBackground(False)
        dialog.setObjectName(dialog.objectName() or "AppLiquidGlassDialog")

    @staticmethod
    def _install(dialog: QtWidgets.QDialog) -> None:
        if int(dialog.property("nativeGlassResult") or 0) in (1, 2):
            return
        result = apply_macos_vibrancy(
            dialog,
            corner_radius=16.0,
            tint_red=0.20,
            tint_green=0.10,
            tint_blue=0.30,
            tint_alpha=0.10,
        )
        set_native_glass_state(dialog, result)

    @staticmethod
    def _remove(dialog: QtWidgets.QDialog) -> None:
        if int(dialog.property("nativeGlassResult") or 0) not in (1, 2):
            return
        remove_macos_vibrancy(dialog)
        set_native_glass_state(dialog, 0)


def install_dialog_glass(app: QtWidgets.QApplication) -> DialogGlassManager:
    """Install once and retain the filter for the QApplication lifetime."""

    existing = app.property("dialogGlassManager")
    if isinstance(existing, DialogGlassManager):
        return existing
    manager = DialogGlassManager(app)
    app.installEventFilter(manager)
    app.setProperty("dialogGlassManager", manager)
    return manager
