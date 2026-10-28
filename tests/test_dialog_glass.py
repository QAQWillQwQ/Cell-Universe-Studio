import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.ui.dialog_glass import install_dialog_glass


class DialogGlassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.manager = install_dialog_glass(cls.app)

    def test_message_box_owns_an_opaque_theme_surface(self):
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


if __name__ == "__main__":
    unittest.main()


class MenuGlassTests(unittest.TestCase):
    """Dropdowns must not mix native backing colors and Qt text colors."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_menu_is_prepared_as_an_opaque_surface(self) -> None:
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

    def test_file_dialog_is_still_left_native(self) -> None:
        manager = install_dialog_glass(self.app)
        dialog = QtWidgets.QFileDialog()
        try:
            manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Polish))
            self.assertFalse(dialog.property("appLiquidGlass"))
        finally:
            dialog.deleteLater()
