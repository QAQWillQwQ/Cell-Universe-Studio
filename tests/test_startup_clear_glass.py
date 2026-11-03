"""Clear startup art transmits outside its vessels and follows real readiness."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tomllib
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.ui import native_glass
from celluniverse_napari_app.startup import startup_clear_glass as module


ROOT = Path(__file__).resolve().parents[1]


def pixels(image):
    image = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
    data = image.constBits()
    data.setsize(image.sizeInBytes())
    return np.frombuffer(data, dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine() // 4, 4)[:, :image.width()].copy()


class ClearStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)
        # Artwork preparation is identical for the raster assertions below.
        cls.art = module.StartupSplash(style="fancy", theme="dark")
        if cls.art.asset_error:
            raise AssertionError(cls.art.asset_error)

    @classmethod
    def tearDownClass(cls):
        cls.art.close()
        cls.art.deleteLater()
        cls.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def render(self, value, seconds=0.):
        image = QtGui.QImage(module.ART_SIZE, QtGui.QImage.Format_ARGB32_Premultiplied)
        image.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(image)
        self.art._paint_scene(painter, QtCore.QRectF(image.rect()), value, seconds)
        painter.end()
        return image

    def test_empty_glass_is_neutral_and_everything_outside_letters_is_transparent(self):
        mask = pixels(self.art._mask)[:, :, 3]
        for value in (0, 50, 100):
            result = pixels(self.render(value))
            self.assertFalse(np.any(result[:, :, 3][mask == 0]), "A background plate or caption escaped the glyphs")
        empty = pixels(self.render(0))
        self.assertGreater(np.count_nonzero(empty[:, :, 3]), 1000)
        self.assertTrue(np.array_equal(empty[:, :, 0], empty[:, :, 1]))
        self.assertTrue(np.array_equal(empty[:, :, 1], empty[:, :, 2]))
        self.assertLess(int(empty[:, :, 3].max()), 200, "Empty glass should transmit its background")
        self.assertTrue(self.art.testAttribute(QtCore.Qt.WA_TranslucentBackground))
        self.assertFalse(self.art.autoFillBackground())

    def test_status_is_accessible_without_becoming_a_visible_caption(self):
        before = self.render(50, 1.25)
        self.art.set_progress(50, "Different internal loading stage")
        self.assertEqual(before, self.render(50, 1.25))
        self.assertIn("50 percent", self.art.accessibleDescription())
        self.assertIn("Different internal", self.art.accessibleDescription())

    def test_liquid_fills_both_rows_without_crossing_between_overlapping_bounds(self):
        source = pixels(QtGui.QImage(str(module.ART_ROOT / "glass_title.png")))
        row_support = [pixels(mask)[:, :, 3] > 0 for mask in self.art._row_masks]
        self.assertTrue(self.art._chambers[0].intersects(self.art._chambers[1]))
        self.assertFalse(np.any(row_support[0] & row_support[1]))
        areas = []
        for value in (0, 25, 50, 75, 100):
            liquid = pixels(self.art._paint_liquid(value, 1.25).copy())
            alpha = liquid[:, :, 3]
            self.assertFalse(np.any(alpha[source[:, :, 3] == 0]))
            areas.append(tuple(np.count_nonzero(alpha[support]) for support in row_support))
            # Bounding boxes overlap vertically. A full lower row must never
            # fill the upper row's descending strokes ahead of its own level.
            for chamber, support in zip(self.art._chambers, row_support):
                ys, xs = np.nonzero(support)
                if 0 < value < 100:
                    levels = np.array([self.art._surface_y(chamber, value, x, 1.25)
                                       for x in range(source.shape[1])])
                    level = levels[xs]
                    self.assertFalse(np.any(alpha[ys, xs][ys < level - 3]))
        self.assertEqual(areas[0], (0, 0))
        for before, after in zip(areas, areas[1:]):
            self.assertTrue(all(a > b for b, a in zip(before, after)), areas)
        rgb = liquid[:, :, :3].astype(np.int16)
        colored = liquid[:, :, 3] > 128
        purple = colored & (rgb[:, :, 2] > rgb[:, :, 1] + 40)
        green = colored & (rgb[:, :, 1] > rgb[:, :, 0] + 40) & (rgb[:, :, 1] > rgb[:, :, 2] + 40)
        self.assertGreater(np.count_nonzero(purple), 500)
        self.assertGreater(np.count_nonzero(green), 500)
        self.assertNotEqual(self.art._paint_liquid(50, 0.).copy(), self.art._paint_liquid(50, 1.25).copy())

    def test_time_does_not_invent_progress_and_only_ready_can_reach_full(self):
        widget = module.StartupSplash(style="minimal", theme="light")
        self.addCleanup(widget.deleteLater)
        self.addCleanup(widget.close)
        widget.set_progress(40, "Still loading")
        with patch.object(module.time, "monotonic", return_value=widget._phase_started + 100):
            widget._tick()
        self.assertEqual(widget.visual_progress, 40)
        widget.set_progress(10)
        self.assertEqual(widget.progress, 40)
        widget.set_progress(100)
        self.assertEqual(widget.progress, 99)
        widget.complete()
        self.assertEqual(widget.progress, 100)
        self.assertTrue(widget._complete)

    def test_first_show_preserves_visibility_without_taking_focus_or_input(self):
        widget = module.StartupSplash(style="minimal", theme="dark")
        self.addCleanup(widget.deleteLater)
        self.addCleanup(widget.close)
        # Cocoa consumes the Mac attribute when creating the native panel.
        # Offscreen verifies this contract, not actual AppKit visibility.
        self.assertFalse(widget.testAttribute(QtCore.Qt.WA_WState_Created))
        for shown in (False, True):
            if shown:
                widget.show()
                self.app.processEvents()
                self.assertTrue(widget.isVisible())
            self.assertTrue(widget.testAttribute(QtCore.Qt.WA_MacAlwaysShowToolWindow))
            self.assertTrue(widget.testAttribute(QtCore.Qt.WA_ShowWithoutActivating))
            self.assertTrue(widget.windowFlags() & QtCore.Qt.WindowDoesNotAcceptFocus)
            self.assertTrue(widget.windowFlags() & QtCore.Qt.WindowTransparentForInput)

    def test_startup_uses_cursor_display_and_falls_back_when_it_is_unavailable(self):
        primary_rect = QtCore.QRect(0, 0, 1440, 900)
        secondary_rect = QtCore.QRect(1440, 100, 1280, 800)
        primary = Mock()
        primary.name.return_value = "Primary"
        primary.availableGeometry.return_value = primary_rect
        secondary = Mock()
        secondary.name.return_value = "Secondary"
        secondary.availableGeometry.return_value = secondary_rect
        cursor = QtCore.QPoint(1700, 500)
        for current, fallback, expected in (
            (secondary, primary, secondary_rect),
            (None, primary, primary_rect),
            (None, None, QtCore.QRect(0, 0, 1440, 900)),
        ):
            with self.subTest(current=current, fallback=fallback), \
                 patch.object(QtGui.QCursor, "pos", return_value=cursor), \
                 patch.object(self.app, "screenAt", return_value=current) as screen_at, \
                 patch.object(self.app, "primaryScreen", return_value=fallback) as primary_screen:
                widget = module.StartupSplash(style="minimal", theme="dark")
                self.addCleanup(widget.deleteLater)
                self.addCleanup(widget.close)
                screen_at.assert_called_once_with(cursor)
                if current is None:
                    primary_screen.assert_called_once_with()
                else:
                    primary_screen.assert_not_called()
                self.assertEqual(widget.geometry().center(), expected.center())
                self.assertTrue(expected.contains(widget.geometry()))

    def test_native_material_is_guarded_offscreen_and_reinstalled_after_hide(self):
        with patch.object(native_glass, "_load_bridge", side_effect=AssertionError("Offscreen IDs are not NSViews")):
            self.assertEqual(native_glass.apply_macos_glyph_glass(
                self.art._surface, module.ART_ROOT / "vessel_mask.png"), 0)
        with patch.object(native_glass, "apply_macos_glyph_glass", return_value=2) as install, \
             patch.object(native_glass, "remove_macos_vibrancy", return_value=True) as remove:
            self.art.show()
            self.app.processEvents()
            self.assertEqual(self.art.native_glass_result, 2)
            self.art.hide()
            remove.assert_called_once_with(self.art._surface)
            self.assertEqual(self.art.native_glass_result, 0)
            self.art.show()
            self.app.processEvents()
            self.assertEqual(install.call_count, 2)
            self.art.hide()
            self.assertEqual(remove.call_count, 2)

    def test_new_artwork_and_masks_are_packaged(self):
        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        patterns = config["tool"]["setuptools"]["package-data"]["celluniverse_napari_app"]
        for filename in ("glass_title.png", "vessel_mask.png", "row_0_alpha.png", "row_1_alpha.png", "artwork.json"):
            asset = module.ART_ROOT / filename
            self.assertTrue(asset.is_file(), filename)
            self.assertTrue(any(asset.relative_to(ROOT / "src/celluniverse_napari_app").match(pattern)
                                for pattern in patterns), filename)

    def test_helper_exits_on_parent_eof(self):
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(ROOT / "src"))
        result = subprocess.run(
            [sys.executable, "-B", "-m", "celluniverse_napari_app.startup.startup_clear_glass",
             "--style", "minimal", "--theme", "dark"],
            input="", text=True, capture_output=True, timeout=15, env=env, cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
