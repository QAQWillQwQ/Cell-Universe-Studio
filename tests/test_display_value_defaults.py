"""Display defaults persist only after the explicit context-menu action."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")
os.environ.setdefault("CELL_GENESIS_DISABLE_GLASS", "1")

from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
from celluniverse_napari_app.ui.theme import apply_theme
from celluniverse_napari_app.ui.visual_style import apply_visual_style
from celluniverse_napari_app.ui.dialog_glass import install_dialog_glass
from PyQt5 import QtCore, QtGui, QtWidgets


class DisplayValueDefaultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        install_dialog_glass(cls.app)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "settings.ini"
        self.settings = QtCore.QSettings(str(self.path), QtCore.QSettings.IniFormat)
        self.windows = []

    def editor(self, settings=None):
        editor = InitialStateBuilder(settings=settings or self.settings)
        editor._recovery_prompt_handled = True
        self.windows.append(editor)
        return editor

    def tearDown(self):
        for window in self.windows:
            window._close_approved = True
            window.close()
            window.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    @staticmethod
    def controls(editor):
        return (("shell_opacity", editor.ellipsoid_opacity_slider, 23),
                ("face_opacity", editor.fine_shape_opacity_slider, 0),
                ("edge_opacity", editor.segmentation_gt_opacity_slider, 67),
                ("center_size", editor.center_point_size_slider, 3))

    def test_explicit_save_restores_all_four_defaults_in_a_new_settings_session(self):
        editor = self.editor()
        self.assertEqual(editor.center_point_size.value(), 2)
        self.assertEqual(editor.center_point_size_slider.value(), 2)
        for kind, slider, value in self.controls(editor):
            slider.setValue(value, emit=True)
            menu = editor._display_value_default_menu(slider, kind)
            self.assertTrue(menu.actions()[0].text().startswith("Set Default"))
            menu.actions()[0].trigger()
            menu.deleteLater()
        fresh_settings = QtCore.QSettings(str(self.path), QtCore.QSettings.IniFormat)
        restored = self.editor(fresh_settings)
        for _kind, slider, value in self.controls(restored):
            self.assertEqual(slider.value(), value)
        self.assertEqual(restored.ellipsoid_opacity.value(), .23)
        self.assertEqual(restored.fine_shape_opacity.value(), 0)
        self.assertEqual(restored._segmentation_gt_opacity, .67)
        self.assertEqual(restored.center_point_size.value(), 3)
        self.assertFalse(editor._manual_cell_edits_pending)

    def test_right_click_and_cancel_preserve_value_and_do_not_save(self):
        editor = self.editor()
        slider = editor.center_point_size_slider
        slider.setValue(4, emit=True)
        point = QtCore.QPoint(round(slider._position_for_value(slider.value())), 12)
        event = QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Mouse, point, slider.mapToGlobal(point))
        QtWidgets.QApplication.sendEvent(slider, event)
        self.app.processEvents()
        menu = next(m for m in slider.findChildren(QtWidgets.QMenu) if m.objectName() == "DisplayValueDefaultMenu")
        self.assertTrue(menu.isVisible())
        self.assertEqual(slider.value(), 4)
        menu.close()
        self.assertFalse(self.settings.contains("initializer/display_default_center_size"))
        self.assertEqual(self.editor().center_point_size.value(), 2)

    def test_invalid_settings_fall_back_and_menu_paints_in_each_theme(self):
        for kind, value in (("center_size", 100), ("shell_opacity", "nan"),
                            ("face_opacity", "invalid"), ("edge_opacity", -1)):
            self.settings.setValue(f"initializer/display_default_{kind}", value)
        editor = self.editor()
        self.assertEqual(editor.center_point_size.value(), 2)
        self.assertEqual(editor.ellipsoid_opacity.value(), .15)
        self.assertEqual(editor.fine_shape_opacity.value(), .5)
        self.assertEqual(editor._segmentation_gt_opacity, .42)
        for style in ("fancy", "minimal"):
            for theme in ("dark", "light"):
                apply_visual_style(self.app, style)
                apply_theme(self.app, theme)
                menu = editor._display_value_default_menu(editor.center_point_size_slider, "center_size")
                menu.popup(QtCore.QPoint(20, 20))
                self.app.processEvents()
                self.assertFalse(menu.testAttribute(QtCore.Qt.WA_TranslucentBackground))
                self.assertEqual(bool(menu.styleSheet()), style == "fancy")
                image = menu.grab().toImage()
                self.assertFalse(image.isNull())
                output = os.environ.get("CELL_GENESIS_TEST_ROOT")
                if output:
                    image.save(str(Path(output) / f"default_menu_{style}_{theme}.png"))
                menu.close()
                menu.deleteLater()


if __name__ == "__main__":
    unittest.main()
