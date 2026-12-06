from __future__ import annotations

import weakref

from PyQt5 import QtCore, QtGui, QtWidgets, sip

from . import native_glass
from .theme import current_theme, theme_notifier
from .visual_style import visual_style_controller


class DialogGlassManager(QtCore.QObject):
    """One theme matched system material for each transient Qt surface.

    AppKit supplies the live material, while Qt retains all input, focus, text,
    menu selection and progress handling. Native file panels stay system owned.
    Without the Cocoa bridge, popups retain the readable opaque Qt surface.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tooltip_owner_ref = None
        visual_style_controller().styleChanged.connect(self._style_changed)
        theme_notifier().changed.connect(self._style_changed)

    @staticmethod
    def _uses_native_tooltip(widget) -> bool:
        while isinstance(widget, QtWidgets.QWidget) and not sip.isdeleted(widget):
            if widget.objectName() == "NavButton" or bool(widget.property("nativeGlassTooltips")):
                return True
            widget = widget.parentWidget()
        return False

    def _tooltip_owner(self):
        owner = QtWidgets.QApplication.widgetAt(QtGui.QCursor.pos())
        # The tooltip can overlap the pointer. Retain the widget that requested
        # it instead of mistaking QTipLabel itself for an unrelated owner.
        if owner is None or owner.inherits("QTipLabel"):
            owner = self._tooltip_owner_ref() if self._tooltip_owner_ref else None
            if owner is not None and (sip.isdeleted(owner) or not owner.isVisible()):
                owner = None
        return owner if self._uses_native_tooltip(owner) else None

    @staticmethod
    def _handles(widget: QtCore.QObject) -> bool:
        if (not isinstance(widget, QtWidgets.QWidget) or sip.isdeleted(widget)
                or isinstance(widget, QtWidgets.QFileDialog)):
            return False
        return (isinstance(widget, (QtWidgets.QDialog, QtWidgets.QMenu))
                or widget.inherits("QComboBoxPrivateContainer")
                or widget.inherits("QTipLabel"))

    def _style_changed(self, *_args):
        for popup in QtWidgets.QApplication.allWidgets():
            if self._handles(popup):
                self._remove(popup)
                self._prepare(popup)
                if popup.isVisible():
                    self._install(popup)
                popup.update()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        # Application filters also see construction/destruction and child
        # events. Do not call QWidget methods on those partially alive objects.
        event_type = event.type()
        if event_type == QtCore.QEvent.ToolTip:
            self._tooltip_owner_ref = weakref.ref(watched) if self._uses_native_tooltip(watched) else None
            return False
        if event_type not in (
            QtCore.QEvent.Polish, QtCore.QEvent.Show, QtCore.QEvent.Resize,
            QtCore.QEvent.Hide, QtCore.QEvent.Close, QtCore.QEvent.Paint,
        ):
            return False
        if not self._handles(watched):
            return False

        if watched.inherits("QTipLabel") and event_type == QtCore.QEvent.Paint:
            owner = self._tooltip_owner()
            region = getattr(watched, "_tooltip_native_region", None)
            if owner is None:
                if region is not None:
                    region.hide()
                return False
            if region is None:
                region = watched._tooltip_native_region = native_glass.NativeGlassRegion(watched, role="tooltip")
            document = QtGui.QTextDocument()
            document.setHtml(watched.text())
            if region.update(QtCore.QRectF(watched.rect()), text=document.toPlainText()):
                return True
        if event_type == QtCore.QEvent.Polish:
            self._prepare(watched)
        elif event_type == QtCore.QEvent.Show:
            self._prepare(watched)
            self._install(watched)
        elif event_type == QtCore.QEvent.Resize:
            if bool(watched.property("nativeGlassActive")):
                native_glass.synchronize_macos_vibrancy(watched)
        elif event_type in (QtCore.QEvent.Hide, QtCore.QEvent.Close):
            self._remove(watched)
        # Never consume a mouse/key/cancel event or change a popup's flags.
        return False

    @staticmethod
    def _native_requested() -> bool:
        return native_glass._has_cocoa_window() and native_glass.glass_effects_enabled()

    @staticmethod
    def _surface(popup: QtWidgets.QWidget, translucent: bool) -> None:
        popup.setProperty("appLiquidGlass", translucent)
        popup.setProperty("themeOwnedPopup", True)
        popup.setAttribute(QtCore.Qt.WA_TranslucentBackground, translucent)
        popup.setAttribute(QtCore.Qt.WA_NoSystemBackground, translucent)
        tooltip = popup.inherits("QTipLabel")
        # QWidget draws styled backgrounds before delivering Paint. Returning
        # True from the tooltip Paint filter alone therefore still left the
        # opaque QToolTip stylesheet rectangle beneath the AppKit material.
        # Remove that backing pass before Show; Qt keeps tooltip positioning
        # and timing, while the native window supplies its material and text.
        if tooltip:
            if translucent:
                if not hasattr(popup, "_studio_tooltip_stylesheet"):
                    popup._studio_tooltip_stylesheet = popup.styleSheet()
                popup.setStyleSheet("QToolTip { background: transparent; border: 0; }")
            elif hasattr(popup, "_studio_tooltip_stylesheet"):
                popup.setStyleSheet(popup._studio_tooltip_stylesheet)
                del popup._studio_tooltip_stylesheet
        popup.setAttribute(QtCore.Qt.WA_StyledBackground, not (tooltip and translucent))
        popup.setAutoFillBackground(not translucent)
        popup.setPalette(QtWidgets.QApplication.instance().palette())
        # A popup can be created while the main window is inactive. Populate
        # every palette group, not just the active-window text colors.
        popup.style().unpolish(popup)
        popup.style().polish(popup)
        if tooltip and translucent:
            # QStyleSheetStyle may set this attribute again while polishing.
            popup.setAttribute(QtCore.Qt.WA_StyledBackground, False)

    @staticmethod
    def _prepare(popup: QtWidgets.QWidget) -> None:
        DialogGlassManager._surface(popup, DialogGlassManager._native_requested())

    @staticmethod
    def _refresh_contents(popup: QtWidgets.QWidget) -> None:
        # Qt caches descendant selectors. A busy panel's own stylesheet must
        # also notice the dialog's new nativeGlassActive property.
        for child in popup.findChildren(QtWidgets.QWidget):
            child.style().unpolish(child)
            child.style().polish(child)
            child.update()

    @staticmethod
    def _install(popup: QtWidgets.QWidget) -> None:
        theme = current_theme()
        if isinstance(popup, QtWidgets.QDialog) and popup.isWindow():
            native_glass.set_dialog_appearance(popup, theme)
        if not DialogGlassManager._native_requested():
            return
        dark = theme.name == "dark"
        dark_loader = dark and isinstance(popup, QtWidgets.QProgressDialog)
        result = native_glass.apply_macos_vibrancy(
            popup,
            corner_radius=16 if isinstance(popup, QtWidgets.QMenu) or popup.inherits("QTipLabel") else 24,
            tint_red=.08 if dark else .96,
            tint_green=.10 if dark else .98,
            tint_blue=.16 if dark else 1.,
            tint_alpha=.38 if dark_loader else (.14 if dark else .18),
            dark_theme=dark,
            clear_style=popup.inherits("QTipLabel"),
            behind_window=True,
        )
        native_glass.set_native_glass_state(popup, result)
        if result in (1, 2) and popup.inherits("QTipLabel"):
            popup.setAttribute(QtCore.Qt.WA_StyledBackground, False)
            popup.setAutoFillBackground(False)
        DialogGlassManager._refresh_contents(popup)
        if result not in (1, 2):
            # A missing or rejected native surface must never expose white text
            # on an unpainted backing plate. Restore the complete Qt fallback.
            DialogGlassManager._surface(popup, False)

    @staticmethod
    def _remove(popup: QtWidgets.QWidget) -> None:
        if int(popup.property("nativeGlassResult") or 0) not in (1, 2):
            return
        native_glass.remove_macos_vibrancy(popup)
        native_glass.set_native_glass_state(popup, 0)
        DialogGlassManager._refresh_contents(popup)


def install_dialog_glass(app: QtWidgets.QApplication) -> DialogGlassManager:
    """Install once and retain the filter for the QApplication lifetime."""

    existing = app.property("dialogGlassManager")
    if isinstance(existing, DialogGlassManager):
        return existing
    manager = DialogGlassManager(app)
    app.installEventFilter(manager)
    app.setProperty("dialogGlassManager", manager)
    return manager
