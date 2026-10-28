"""The title is the progress indicator; completion requires readiness, not time."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
import numpy as np

from celluniverse_napari_app.startup.startup_splash import StartupSplash


ROOT = Path(__file__).resolve().parents[1]


class StartupSplashTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def splash(self, **kwargs):
        widget = StartupSplash(**kwargs)
        self.addCleanup(widget.deleteLater)
        self.addCleanup(widget.close)
        return widget

    @staticmethod
    def render(widget, value, seconds=0.0):
        image = QtGui.QImage(960, 540, QtGui.QImage.Format_ARGB32)
        image.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(image)
        widget._paint_scene(painter, QtCore.QRectF(0, 0, 960, 540), value, seconds)
        painter.end()
        return image

    def test_progress_is_monotonic_and_cannot_finish_without_ready(self):
        widget = self.splash(style="fancy", theme="dark")
        widget.show()
        widget.set_progress(48, "Loading scientific workspace")
        widget.set_progress(17, "An older update")
        self.assertEqual(widget.progress, 48)
        widget.set_progress(100, "Not yet ready")
        self.assertLess(widget.progress, 100)
        QtTest.QTest.qWait(120)
        self.assertLess(widget.visual_progress, 100)
        self.assertTrue(widget.isVisible())
        widget.complete()
        self.assertEqual(widget.progress, 100)

    def test_elapsed_time_does_not_invent_loading_progress(self):
        widget = self.splash(style="fancy", theme="dark")
        widget.show()
        widget.set_progress(25, "Waiting for imports")
        QtTest.QTest.qWait(150)
        self.assertEqual(widget.progress, 25)
        self.assertLessEqual(widget.visual_progress, 25)

    def test_title_fill_changes_and_has_live_motion_between_updates(self):
        widget = self.splash(style="fancy", theme="dark")
        empty, half, full = [self.render(widget, value) for value in (0, 50, 100)]
        # Compare only the title, not the percentage text or the background.
        title = QtCore.QRect(70, 140, 825, 250)
        self.assertNotEqual(empty.copy(title), half.copy(title))
        self.assertNotEqual(half.copy(title), full.copy(title))
        self.assertNotEqual(half, self.render(widget, 50, seconds=1.2))
        self.assertEqual(half, self.render(widget, 50, seconds=0.0))

    def test_liquid_stays_inside_real_letters_and_fills_both_rows(self):
        widget = self.splash(style="fancy", theme="dark")

        def pixels(image):
            rgba = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
            buffer = rgba.constBits()
            buffer.setsize(rgba.sizeInBytes())
            return np.frombuffer(buffer, dtype=np.uint8).reshape(
                rgba.height(), rgba.bytesPerLine() // 4, 4)[:, :rgba.width()].copy()

        original = pixels(QtGui.QImage(str(ROOT /
            "src/celluniverse_napari_app/resources/startup/glass_title.png")))
        empty_space = original[:, :, 3] == 0
        areas = []
        for value in (0, 25, 50, 75, 100):
            liquid = pixels(widget._paint_liquid(value, seconds=1.25).copy())
            alpha = liquid[:, :, 3]
            self.assertFalse(np.any(alpha[empty_space]), f"Pigment escaped a letter at {value}%")
            # Every connected text row must fill, with no opaque rectangle
            # leaking into the counters of e/o/d or the space between words.
            areas.append((np.count_nonzero(alpha[240:500]), np.count_nonzero(alpha[512:778])))
        self.assertEqual(areas[0], (0, 0))
        for before, after in zip(areas, areas[1:]):
            self.assertTrue(all(a > b for b, a in zip(before, after)), areas)
        colored = liquid[:, :, 3] > 128
        rgb = liquid[:, :, :3].astype(np.int16)
        purple = colored & (rgb[:, :, 2] > rgb[:, :, 1] + 40)
        green = colored & (rgb[:, :, 1] > rgb[:, :, 0] + 40) & (rgb[:, :, 1] > rgb[:, :, 2] + 40)
        self.assertGreater(np.count_nonzero(purple), 500)
        self.assertGreater(np.count_nonzero(green), 500)

    def test_minimal_has_theme_contrast_without_decorative_motion(self):
        for theme, expected_light in (("dark", False), ("light", True)):
            with self.subTest(theme=theme):
                widget = self.splash(style="minimal", theme=theme)
                image = self.render(widget, 50)
                self.assertEqual(image, self.render(widget, 50, seconds=3.0))
                backdrop = image.pixelColor(40, 40).lightness()
                self.assertEqual(backdrop > 128, expected_light)
                levels = [image.pixelColor(x, y).lightness()
                          for y in range(20, 520, 3) for x in range(20, 940, 3)]
                self.assertGreater(max(levels) - min(levels), 140)

    def test_transparent_glass_title_is_in_package_data(self):
        resources = ROOT / "src/celluniverse_napari_app/resources/startup"
        image = QtGui.QImage(str(resources / "glass_title.png"))
        self.assertFalse(image.isNull(), "Missing transparent title artwork")
        self.assertTrue(image.hasAlphaChannel())
        alpha = [image.pixelColor(x, y).alpha()
                 for y in range(0, image.height(), 7) for x in range(0, image.width(), 7)]
        self.assertEqual(min(alpha), 0)
        self.assertGreater(max(alpha), 240)
        self.assertTrue(any(0 < value < 240 for value in alpha))
        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        patterns = config["tool"]["setuptools"]["package-data"]["celluniverse_napari_app"]
        for filename in ("glass_title.png", "background.png"):
            asset = resources / filename
            self.assertFalse(QtGui.QImage(str(asset)).isNull())
            self.assertTrue(any(asset.relative_to(
                ROOT / "src/celluniverse_napari_app").match(pattern) for pattern in patterns))

    def test_splash_process_closes_on_eof_without_a_false_completion(self):
        # This subprocess is only the isolated splash, never an editor. Closing
        # stdin simulates startup failure or the parent being terminated.
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(ROOT / "src"))
        result = subprocess.run(
            [sys.executable, "-B", "-m", "celluniverse_napari_app.startup.startup_splash",
             "--style", "minimal", "--theme", "dark"],
            input='', text=True, capture_output=True, timeout=15, env=env, cwd=ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_complete_then_eof_keeps_the_final_frame_visible_briefly(self):
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(ROOT / "src"))
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-B", "-m", "celluniverse_napari_app.startup.startup_splash",
             "--style", "minimal", "--theme", "dark"],
            input='{"complete": true}\n', text=True, capture_output=True, timeout=15,
            env=env, cwd=ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreater(time.monotonic() - started, .5)


if __name__ == "__main__":
    unittest.main()
