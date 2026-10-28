import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtWidgets
from celluniverse_napari_app.validation.theme_acceptance import popup_paint_acceptance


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
