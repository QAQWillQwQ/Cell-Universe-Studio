from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from celluniverse_napari_app.ui import native_glass


class NativeGlyphGlassTests(unittest.TestCase):
    def setUp(self):
        self.host = Mock()
        self.host.property.return_value = False
        self.host.objectName.return_value = "startupGlyphArtwork"
        self.host.winId.return_value = 4096
        self.mask = Path(__file__).parent / "glass masks" / "透明字.png"

    def test_offscreen_numeric_window_id_never_reaches_appkit(self):
        app = SimpleNamespace(platformName=lambda: "offscreen")
        for mode in ("Local", "Standalone"):
            with self.subTest(mode=mode), \
                    patch.dict(os.environ, {"CELL_GENESIS_APP_CONTENTS": f"/{mode}.app/Contents"}), \
                    patch.object(native_glass.sys, "platform", "darwin"), \
                    patch.object(native_glass.QtWidgets.QApplication, "instance", return_value=app), \
                    patch.object(native_glass, "_load_bridge") as load:
                self.assertEqual(native_glass.apply_macos_glyph_glass(self.host, self.mask), 0)
                load.assert_not_called()
                self.host.winId.assert_not_called()

    def test_mask_path_and_native_arguments_preserve_unicode(self):
        bridge = SimpleNamespace(CGSInstallGlyphGlass=Mock(return_value=2))
        with patch.object(native_glass, "_has_cocoa_window", return_value=True), \
                patch.object(native_glass, "glass_effects_enabled", return_value=True), \
                patch.object(native_glass, "_load_bridge", return_value=bridge), \
                patch.object(Path, "is_file", return_value=True):
            self.assertEqual(native_glass.apply_macos_glyph_glass(
                self.host, self.mask, dark_theme=True,
            ), 2)
        pointer, mask_path, dark = bridge.CGSInstallGlyphGlass.call_args.args
        self.assertEqual(pointer.value, 4096)
        self.assertEqual(mask_path, os.fsencode(self.mask.resolve()))
        self.assertEqual(dark, 1)

    def test_native_result_codes_and_unknown_result_fallback(self):
        for native_result, expected in ((0, 0), (1, 1), (2, 2), (-1, 0), (9, 0)):
            bridge = SimpleNamespace(CGSInstallGlyphGlass=Mock(return_value=native_result))
            with self.subTest(native_result=native_result), \
                    patch.object(native_glass, "_has_cocoa_window", return_value=True), \
                    patch.object(native_glass, "glass_effects_enabled", return_value=True), \
                    patch.object(native_glass, "_load_bridge", return_value=bridge), \
                    patch.object(Path, "is_file", return_value=True):
                self.assertEqual(native_glass.apply_macos_glyph_glass(
                    self.host, self.mask, dark_theme=False,
                ), expected)
                self.assertEqual(bridge.CGSInstallGlyphGlass.call_args.args[2], 0)

    def test_native_exception_keeps_startup_available(self):
        bridge = SimpleNamespace(CGSInstallGlyphGlass=Mock(side_effect=RuntimeError("native failure")))
        with patch.object(native_glass, "_has_cocoa_window", return_value=True), \
                patch.object(native_glass, "glass_effects_enabled", return_value=True), \
                patch.object(native_glass, "_load_bridge", return_value=bridge), \
                patch.object(Path, "is_file", return_value=True), \
                patch.object(native_glass, "_report") as report:
            self.assertEqual(native_glass.apply_macos_glyph_glass(
                self.host, self.mask, dark_theme=False,
            ), 0)
        self.assertIn("RuntimeError: native failure", report.call_args.args[1])

    def test_missing_mask_and_disabled_effects_skip_native_loading(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled), \
                    patch.object(native_glass, "_has_cocoa_window", return_value=True), \
                    patch.object(native_glass, "glass_effects_enabled", return_value=enabled), \
                    patch.object(native_glass, "_load_bridge") as load, \
                    patch.object(Path, "is_file", return_value=False):
                self.assertEqual(native_glass.apply_macos_glyph_glass(self.host, self.mask), 0)
                load.assert_not_called()
                self.host.winId.assert_not_called()


if __name__ == "__main__":
    unittest.main()
