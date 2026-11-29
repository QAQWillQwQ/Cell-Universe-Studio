import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.ui.dialog_glass import install_dialog_glass
from celluniverse_napari_app.ui.save_dialog_glass import SaveDialogGlass
from celluniverse_napari_app.ui.theme import apply_theme


class DialogGlassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.manager = install_dialog_glass(cls.app)

    def test_unrelated_and_lifetime_events_never_inspect_widget(self):
        widget = QtWidgets.QWidget()
        with patch.object(type(self.manager), "_handles", side_effect=AssertionError("unsafe inspection")):
            for kind in (QtCore.QEvent.ChildAdded, QtCore.QEvent.ChildRemoved,
                         QtCore.QEvent.DeferredDelete,
                         QtCore.QEvent.MouseMove, QtCore.QEvent.DynamicPropertyChange):
                self.assertFalse(self.manager.eventFilter(widget, QtCore.QEvent(kind)))

    def test_first_loader_show_uses_one_material_and_selected_window_theme(self):
        from celluniverse_napari_app.ui.loading_indicators import OrbProgressDialog
        for name in ("dark", "light"):
            apply_theme(self.app, name)
            dialog = OrbProgressDialog("Opening data", "", 0, 0)
            try:
                with patch.object(type(self.manager), "_native_requested", return_value=True), patch(
                    "celluniverse_napari_app.ui.native_glass.apply_macos_vibrancy", return_value=2,
                ) as material, patch("celluniverse_napari_app.ui.native_glass.set_dialog_appearance") as window:
                    dialog.show()
                    self.assertEqual(material.call_count, 1)
                    self.assertEqual(material.call_args.kwargs["dark_theme"], name == "dark")
                    self.assertEqual(material.call_args.kwargs["clear_style"], name == "light")
                    self.assertEqual(window.call_args.args[1].name, name)
            finally:
                dialog.close()
                dialog.deleteLater()

    def test_deleted_wrappers_are_ignored(self):
        from PyQt5 import sip
        from celluniverse_napari_app.ui.visual_style import visual_style_controller
        widget = QtWidgets.QWidget()
        sip.delete(widget)
        self.assertFalse(self.manager._handles(widget))
        for kind in (QtCore.QEvent.Show, QtCore.QEvent.Polish, QtCore.QEvent.Paint):
            self.assertFalse(self.manager.eventFilter(widget, QtCore.QEvent(kind)))
            self.assertFalse(visual_style_controller().eventFilter(widget, QtCore.QEvent(kind)))

    def test_message_box_retains_opaque_theme_surface_without_cocoa(self):
        dialog = QtWidgets.QMessageBox()
        with patch(
            "celluniverse_napari_app.ui.native_glass.apply_macos_vibrancy",
            return_value=2,
        ) as apply_glass:
            self.manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Polish))
            self.manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Show))
        self.assertFalse(dialog.property("appLiquidGlass"))
        self.assertFalse(dialog.testAttribute(QtCore.Qt.WA_TranslucentBackground))
        self.assertTrue(dialog.property("themeOwnedPopup"))
        self.assertTrue(dialog.testAttribute(QtCore.Qt.WA_StyledBackground))
        apply_glass.assert_not_called()

    def test_file_dialog_keeps_native_system_surface(self):
        dialog = QtWidgets.QFileDialog()
        with patch("celluniverse_napari_app.ui.native_glass.apply_macos_vibrancy") as apply_glass:
            self.manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Show))
        self.assertFalse(bool(dialog.property("appLiquidGlass")))
        apply_glass.assert_not_called()

    def test_native_dialog_preserves_input_and_matches_each_theme(self):
        dialog = QtWidgets.QInputDialog()
        dialog.setTextValue("frame 54 unsaved label")
        flags = dialog.windowFlags()
        try:
            for theme in ("dark", "light"):
                apply_theme(self.app, theme)
                with patch.object(type(self.manager), "_native_requested", return_value=True), patch(
                    "celluniverse_napari_app.ui.native_glass.apply_macos_vibrancy", return_value=2,
                ) as install:
                    self.manager._prepare(dialog)
                    self.manager._install(dialog)
                self.assertTrue(dialog.property("nativeGlassActive"))
                self.assertTrue(dialog.testAttribute(QtCore.Qt.WA_TranslucentBackground))
                self.assertEqual(install.call_args.kwargs["dark_theme"], theme == "dark")
                self.assertTrue(install.call_args.kwargs["behind_window"])
                self.assertEqual(dialog.textValue(), "frame 54 unsaved label")
                self.assertEqual(dialog.windowFlags(), flags)
        finally:
            self.manager._remove(dialog)
            dialog.deleteLater()

    def test_rejected_native_surface_restores_readable_opaque_base(self):
        dialog = QtWidgets.QMessageBox()
        try:
            with patch.object(type(self.manager), "_native_requested", return_value=True), patch(
                "celluniverse_napari_app.ui.native_glass.apply_macos_vibrancy", return_value=0,
            ):
                self.manager._prepare(dialog)
                self.manager._install(dialog)
            self.assertFalse(dialog.property("nativeGlassActive"))
            self.assertFalse(dialog.property("appLiquidGlass"))
            self.assertFalse(dialog.testAttribute(QtCore.Qt.WA_TranslucentBackground))
            for group in (QtGui.QPalette.Active, QtGui.QPalette.Inactive):
                self.assertEqual(dialog.palette().color(group, QtGui.QPalette.WindowText),
                                 self.app.palette().color(group, QtGui.QPalette.WindowText))
        finally:
            dialog.deleteLater()

    def test_hide_removes_native_backdrop_and_resize_keeps_it_aligned(self):
        dialog = QtWidgets.QDialog()
        try:
            dialog.setProperty("nativeGlassActive", True)
            dialog.setProperty("nativeGlassResult", 2)
            with patch("celluniverse_napari_app.ui.native_glass.synchronize_macos_vibrancy") as synchronize:
                self.manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Resize))
                synchronize.assert_called_once_with(dialog)
            with patch("celluniverse_napari_app.ui.native_glass.remove_macos_vibrancy") as remove:
                self.manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Hide))
                self.manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Close))
                remove.assert_called_once_with(dialog)
            self.assertFalse(dialog.property("nativeGlassActive"))
        finally:
            dialog.deleteLater()

    def test_combo_popup_is_included_but_regular_list_is_unchanged(self):
        combo = QtWidgets.QComboBox()
        combo.addItems(["Auto match", "Choose GT"])
        plain = QtWidgets.QListWidget()
        try:
            self.assertTrue(self.manager._handles(combo.view().window()))
            self.assertFalse(self.manager._handles(plain))
            self.assertEqual(combo.currentText(), "Auto match")
        finally:
            combo.deleteLater()
            plain.deleteLater()

    def test_save_sheet_does_not_cover_live_native_material_with_a_cached_image(self):
        parent = QtWidgets.QWidget()
        dialog = QtWidgets.QDialog(parent)
        surface = SaveDialogGlass(dialog)
        dialog.setProperty("nativeGlassActive", True)
        painter = Mock()
        try:
            with patch.object(parent, "grab") as capture:
                surface.capture()
                capture.assert_not_called()
            surface.paint(painter)
            self.assertFalse(painter.mock_calls)
        finally:
            dialog.setProperty("nativeGlassActive", False)
            dialog.deleteLater()
            parent.deleteLater()


if __name__ == "__main__":
    unittest.main()


class MenuGlassTests(unittest.TestCase):
    """Dropdowns must not mix native backing colors and Qt text colors."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_menu_without_cocoa_is_prepared_as_an_opaque_surface(self) -> None:
        manager = install_dialog_glass(self.app)
        menu = QtWidgets.QMenu()
        menu.addAction("Aqua")
        try:
            manager.eventFilter(menu, QtCore.QEvent(QtCore.QEvent.Polish))

            self.assertFalse(menu.property("appLiquidGlass"))
            self.assertFalse(menu.testAttribute(QtCore.Qt.WA_TranslucentBackground))
            self.assertTrue(menu.testAttribute(QtCore.Qt.WA_StyledBackground))
        finally:
            menu.deleteLater()

    def test_native_menu_keeps_action_enabled_state_and_shortcuts(self):
        manager = install_dialog_glass(self.app)
        menu = QtWidgets.QMenu()
        action = menu.addAction("Save edits")
        action.setShortcut("Ctrl+S")
        disabled = menu.addAction("Unavailable")
        disabled.setEnabled(False)
        try:
            with patch.object(type(manager), "_native_requested", return_value=True), patch(
                "celluniverse_napari_app.ui.native_glass.apply_macos_vibrancy", return_value=2,
            ):
                manager._prepare(menu)
                manager._install(menu)
            self.assertTrue(menu.property("nativeGlassActive"))
            self.assertTrue(action.isEnabled())
            self.assertEqual(action.shortcut().toString(), "Ctrl+S")
            self.assertFalse(disabled.isEnabled())
            self.assertFalse(manager.eventFilter(menu, QtCore.QEvent(QtCore.QEvent.KeyPress)))
        finally:
            manager._remove(menu)
            menu.deleteLater()

    def test_file_dialog_is_still_left_native(self) -> None:
        manager = install_dialog_glass(self.app)
        dialog = QtWidgets.QFileDialog()
        try:
            manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Polish))
            self.assertFalse(dialog.property("appLiquidGlass"))
        finally:
            dialog.deleteLater()
