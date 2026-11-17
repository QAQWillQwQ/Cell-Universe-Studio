import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets, sip

from celluniverse_napari_app.ui.dialog_glass import DialogGlassManager


class TooltipLabel(QtWidgets.QLabel):
    def inherits(self, class_name):
        return class_name == "QTipLabel" or super().inherits(class_name)


class SyncGlassTooltipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.manager = DialogGlassManager()
        self.review = QtWidgets.QWidget()
        self.review.setProperty("nativeGlassTooltips", True)
        self.group = QtWidgets.QWidget(self.review)
        self.button = QtWidgets.QPushButton("Link", self.group)
        self.review.show()
        self.tooltip = TooltipLabel("<b>Link cells</b> (L)")
        self.tooltip.resize(150, 32)
        self.region = Mock()
        self.region.update.return_value = True

    def tearDown(self):
        self.review.close()
        self.tooltip.close()
        sip.delete(self.tooltip)
        sip.delete(self.review)
        sip.delete(self.manager)

    def paint_tooltip(self, pointer_widget):
        with patch.object(QtWidgets.QApplication, "widgetAt", return_value=pointer_widget), patch(
            "celluniverse_napari_app.ui.native_glass.NativeGlassRegion", return_value=self.region,
        ):
            return self.manager.eventFilter(self.tooltip, QtCore.QEvent(QtCore.QEvent.Paint))

    def test_nested_review_control_uses_native_text_and_suppresses_black_qt_paint(self):
        self.assertTrue(self.paint_tooltip(self.button))
        self.region.update.assert_called_once_with(
            QtCore.QRectF(self.tooltip.rect()), text="Link cells (L)",
        )
        self.assertFalse(self.manager.eventFilter(self.button, QtCore.QEvent(QtCore.QEvent.KeyPress)))

    def test_tooltip_covering_pointer_keeps_its_original_review_owner(self):
        self.assertFalse(self.manager.eventFilter(self.button, QtCore.QEvent(QtCore.QEvent.ToolTip)))
        self.assertTrue(self.paint_tooltip(self.tooltip))

    def test_unrelated_tooltip_clears_review_ownership_and_hides_old_region(self):
        self.manager.eventFilter(self.button, QtCore.QEvent(QtCore.QEvent.ToolTip))
        self.assertTrue(self.paint_tooltip(self.tooltip))
        unrelated = QtWidgets.QWidget()
        try:
            self.manager.eventFilter(unrelated, QtCore.QEvent(QtCore.QEvent.ToolTip))
            self.assertFalse(self.paint_tooltip(self.tooltip))
            self.region.hide.assert_called_once()
        finally:
            sip.delete(unrelated)

    def test_deleted_tooltip_source_is_ignored(self):
        self.manager.eventFilter(self.button, QtCore.QEvent(QtCore.QEvent.ToolTip))
        sip.delete(self.button)
        self.assertFalse(self.paint_tooltip(None))
        self.region.update.assert_not_called()

    def test_hidden_tooltip_source_is_ignored(self):
        self.manager.eventFilter(self.button, QtCore.QEvent(QtCore.QEvent.ToolTip))
        self.review.hide()
        self.assertFalse(self.paint_tooltip(None))

    def test_missing_native_region_retains_qt_paint_fallback(self):
        self.region.update.return_value = False
        self.assertFalse(self.paint_tooltip(self.button))

    def test_original_navigation_scope_is_preserved(self):
        self.review.setProperty("nativeGlassTooltips", False)
        self.assertFalse(self.paint_tooltip(self.button))
        self.button.setObjectName("NavButton")
        self.assertTrue(self.paint_tooltip(self.button))


if __name__ == "__main__":
    unittest.main()
