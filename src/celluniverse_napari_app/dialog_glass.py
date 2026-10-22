from __future__ import annotations

import os

from PyQt5 import QtCore, QtWidgets

from .liquid_glass import widget_uses_dark_glass
from .native_glass import apply_macos_vibrancy, remove_macos_vibrancy, set_native_glass_state
from .visual_style import fancy_effects_enabled, visual_style_controller


class DialogGlassManager(QtCore.QObject):
    """Give application owned popups one consistent native glass surface.

    Covers menus as well as dialogs. A dropdown is a popup window of its own,
    so without this it stays a flat opaque plate sitting on top of a window
    that is otherwise all glass.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        visual_style_controller().styleChanged.connect(self._style_changed)

    def _style_changed(self, *_args):
        for popup in QtWidgets.QApplication.allWidgets():
            if (isinstance(popup, (QtWidgets.QDialog, QtWidgets.QMenu))
                    and not isinstance(popup, QtWidgets.QFileDialog)):
                self._remove(popup)
                if fancy_effects_enabled() and popup.isVisible():
                    self._prepare(popup)
                    self._install(popup)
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
        if not fancy_effects_enabled():
            return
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
    def _popup_tint_alpha(default: float) -> float:
        """How milky the glass reads. Tunable by eye without a rebuild.

        There is no public blur radius or thickness on NSGlassEffectView, so
        the tint is the only real lever for how substantial the material
        looks. The system HUDs carry a clear grey cast, and that cast is also
        what keeps their text legible over an arbitrary desktop. Too little
        and the glass looks thin and the label fights the backdrop, too much
        and it goes back to being a plate.
        """

        raw = os.environ.get("CELL_GENESIS_POPUP_TINT", "").strip()
        if not raw:
            return default
        try:
            return min(1.0, max(0.0, float(raw)))
        except ValueError:
            return default

    @staticmethod
    def _install(popup: QtWidgets.QWidget) -> None:
        if not fancy_effects_enabled():
            return
        if int(popup.property("nativeGlassResult") or 0) in (1, 2):
            return
        menu = isinstance(popup, QtWidgets.QMenu)
        dark = widget_uses_dark_glass(popup)
        # Neutral grey the way the system HUDs are tinted, not the purple the
        # in window panels use. A coloured cast reads as a filter laid over
        # the desktop rather than as glass sitting in front of it.
        tint = (0.10, 0.11, 0.13) if dark else (0.88, 0.90, 0.94)
        result = apply_macos_vibrancy(
            popup,
            corner_radius=12.0 if menu else 16.0,
            tint_red=tint[0],
            tint_green=tint[1],
            tint_blue=tint[2],
            tint_alpha=DialogGlassManager._popup_tint_alpha(0.14 if menu else 0.17),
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
