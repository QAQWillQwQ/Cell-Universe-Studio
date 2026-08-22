import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.dialog_glass import install_dialog_glass


class DialogGlassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.manager = install_dialog_glass(cls.app)

    def test_message_box_is_prepared_and_glass_installed_on_show(self):
        dialog = QtWidgets.QMessageBox()
        with patch(
            "celluniverse_napari_app.dialog_glass.apply_macos_vibrancy",
            return_value=2,
        ) as apply_glass:
            self.manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Polish))
            self.manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Show))
        self.assertTrue(dialog.property("appLiquidGlass"))
        self.assertTrue(dialog.testAttribute(QtCore.Qt.WA_TranslucentBackground))
        self.assertEqual(dialog.property("nativeGlassResult"), 2)
        apply_glass.assert_called_once()

    def test_file_dialog_keeps_native_system_surface(self):
        dialog = QtWidgets.QFileDialog()
        with patch("celluniverse_napari_app.dialog_glass.apply_macos_vibrancy") as apply_glass:
            self.manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Show))
        self.assertFalse(bool(dialog.property("appLiquidGlass")))
        apply_glass.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class MenuGlassTests(unittest.TestCase):
    """A dropdown is its own popup window, so it needs the glass too.

    Without this the colour list stayed a flat opaque plate sitting on top of
    a window that is otherwise all glass.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_menu_is_prepared_as_a_glass_surface(self) -> None:
        manager = install_dialog_glass(self.app)
        menu = QtWidgets.QMenu()
        menu.addAction("Aqua")
        try:
            manager.eventFilter(menu, QtCore.QEvent(QtCore.QEvent.Polish))

            self.assertTrue(menu.property("appLiquidGlass"))
            self.assertTrue(menu.testAttribute(QtCore.Qt.WA_TranslucentBackground))
            self.assertFalse(menu.autoFillBackground())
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
