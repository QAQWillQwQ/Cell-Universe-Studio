import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtGui, QtWidgets
from celluniverse_napari_app.ui.theme import DARK_THEME, LIGHT_THEME, stylesheet
from celluniverse_napari_app.validation.theme_acceptance import contrast_ratio, popup_paint_acceptance


class PopupThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_four_live_theme_combinations_paint_readable_text(self):
        report = popup_paint_acceptance()
        self.assertEqual(report["status"], "passed")
        self.assertEqual(len(report["cases"]), 4)
        for case in report["cases"]:
            self.assertGreaterEqual(case["minimum_text_contrast"], 7)
            self.assertTrue(case["state_preserved"])

    def test_foreground_panels_cover_high_contrast_content(self):
        host = QtWidgets.QWidget()
        host.resize(200, 90)
        left = QtWidgets.QFrame(host)
        left.setGeometry(0, 0, 100, 90)
        left.setStyleSheet("background: black")
        right = QtWidgets.QFrame(host)
        right.setGeometry(100, 0, 100, 90)
        right.setStyleSheet("background: white")
        for theme in (LIGHT_THEME, DARK_THEME):
            for fancy in (True, False):
                with patch("celluniverse_napari_app.ui.visual_style.fancy_effects_enabled", return_value=fancy):
                    host.setStyleSheet(stylesheet(theme))
                for name in ("VoxelDisplayPanel", "DatasetDisplayPanel", "ControlPanel"):
                    for native in (False, True):
                        with self.subTest(theme=theme.name, fancy=fancy, name=name, native=native):
                            panel = QtWidgets.QFrame(host)
                            panel.setObjectName(name)
                            panel.setProperty("nativeGlassActive", native)
                            panel.setProperty("overlaySidebar", name == "ControlPanel")
                            panel.setGeometry(10, 10, 180, 70)
                            label = QtWidgets.QLabel("Shell", panel)
                            label.move(22, 12)
                            panel.show()
                            image = host.grab().toImage()
                            ratio = image.devicePixelRatio()
                            def sample(x, y):
                                return image.pixelColor(round(x * ratio), round(y * ratio))
                            self.assertEqual(sample(3, 45).name(), "#000000")
                            self.assertEqual(sample(196, 45).name(), "#ffffff")
                            dark, bright = sample(40, 63), sample(150, 63)
                            residual = max(abs(a - b) for a, b in zip(dark.getRgb(), bright.getRgb()))
                            self.assertLessEqual(residual, 20)
                            for face in (dark, bright):
                                self.assertGreaterEqual(contrast_ratio(label.palette().color(QtGui.QPalette.WindowText), face), 7)
                            self.assertTrue(any(contrast_ratio(sample(x, y), dark) >= 7
                                                for x in range(32, 70) for y in range(22, 45)))
                            panel.hide()
                            panel.deleteLater()
        host.close()

    def test_offscreen_native_ids_never_reach_appkit_in_either_build_mode(self):
        from celluniverse_napari_app.ui import native_glass
        widget = QtWidgets.QWidget()
        for mode in ("Local", "Standalone"):
            with patch.dict(os.environ, {"CELL_GENESIS_APP_CONTENTS": f"/{mode}.app/Contents"}), \
                    patch.object(native_glass, "_load_bridge") as bridge:
                self.assertEqual(native_glass.apply_macos_vibrancy(widget), 0)
                self.assertFalse(native_glass.remove_macos_vibrancy(widget))
                self.assertFalse(native_glass.synchronize_macos_vibrancy(widget))
                self.assertFalse(native_glass.dump_macos_glass_diagnostics(widget, "acceptance"))
                native_glass.system_uses_dark_appearance(widget)
                bridge.assert_not_called()
