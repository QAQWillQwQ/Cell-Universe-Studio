import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
from celluniverse_napari_app.ui.glow_save_button import GlowSaveButton


class GlowSaveButtonTests(unittest.TestCase):
    def test_overwrite_palette_has_green_light_without_changing_default_button(self):
        other = GlowSaveButton("Overwrite & Rename", glow_colors=("#a855f7", "#6bff45"))
        other.resize(280, 54)
        other.setMotionEnabled(False)
        other.show()
        self.app.processEvents()
        image = other.grab().toImage()
        green = sum(image.pixelColor(x, y).green() > image.pixelColor(x, y).red() + 35
                    and image.pixelColor(x, y).green() > image.pixelColor(x, y).blue() + 35
                    for y in range(image.height()) for x in range(image.width()))
        self.assertGreater(green, 100)
        self.assertEqual(self.button._glow_colors, ("#a855f7", "#fda4af"))
        other.close()
        other.deleteLater()
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.button = GlowSaveButton("Save Full Initial CSV")
        self.button.resize(440, 56)
        self.button.show()
        self.app.processEvents()
        self.button._reset_motion()

    def tearDown(self):
        self.button.close()
        self.button.deleteLater()
        self.app.processEvents()

    def test_hover_animates_for_300ms_then_stays_still_and_reverses(self):
        original = self.button.geometry()
        self.app.sendEvent(self.button, QtCore.QEvent(QtCore.QEvent.Enter))
        self.assertEqual(self.button._animation.duration(), 300)
        QtTest.QTest.qWait(240)
        self.assertGreater(self.button.hoverProgress, 0)
        self.assertLess(self.button.hoverProgress, 1)
        QtTest.QTest.qWait(320)
        self.assertEqual(self.button.hoverProgress, 1)
        self.assertEqual(self.button._animation.state(), QtCore.QAbstractAnimation.Stopped)
        self.assertIsNone(self.button.graphicsEffect())
        self.assertEqual(self.button.geometry(), original)
        self.app.sendEvent(self.button, QtCore.QEvent(QtCore.QEvent.Leave))
        QtTest.QTest.qWait(550)
        self.assertEqual(self.button.hoverProgress, 0)

    def test_mouse_keyboard_and_disabled_use_native_actions(self):
        clicks = []
        self.button.clicked.connect(lambda: clicks.append(True))
        QtTest.QTest.mouseClick(self.button, QtCore.Qt.LeftButton)
        self.button.setFocus()
        QtTest.QTest.keyClick(self.button, QtCore.Qt.Key_Space)
        self.assertEqual(len(clicks), 2)
        self.button.setEnabled(False)
        QtTest.QTest.mouseClick(self.button, QtCore.Qt.LeftButton)
        self.button.click()
        self.assertEqual(len(clicks), 2)

    def test_interrupted_motion_does_not_jump(self):
        self.button._hovered = True
        self.button.hoverProgress = 0.4
        self.app.sendEvent(self.button, QtCore.QEvent(QtCore.QEvent.Leave))
        self.assertAlmostEqual(self.button.hoverProgress, 0.4)
        self.assertEqual(self.button._animation.duration(), 120)

    def test_hide_disable_deactivate_stop_animation(self):
        for action in (lambda: self.button.hide(), lambda: self.button.setEnabled(False),
                       lambda: self.app.sendEvent(self.button, QtCore.QEvent(QtCore.QEvent.WindowDeactivate))):
            self.button.show()
            self.button.setEnabled(True)
            self.button._hovered = True
            self.button._animate_to_target()
            action()
            self.assertEqual(self.button.hoverProgress, 0)
            self.assertEqual(self.button._animation.state(), QtCore.QAbstractAnimation.Stopped)

    def test_reduced_motion_and_keyboard_focus(self):
        self.button.setMotionEnabled(False)
        self.app.sendEvent(self.button, QtGui.QFocusEvent(QtCore.QEvent.FocusIn, QtCore.Qt.TabFocusReason))
        self.assertEqual(self.button.hoverProgress, 1)
        self.assertEqual(self.button._animation.state(), QtCore.QAbstractAnimation.Stopped)
        with patch.dict(os.environ, {"CELL_GENESIS_REDUCE_MOTION": "1"}):
            other = GlowSaveButton()
            self.assertFalse(other._motion_enabled)

    def test_paint_all_states_at_retina_and_compact_widths(self):
        self.button.setText("Merge frames 1–149 & save…")
        for width in (180, 330, 480):
            self.button.resize(width, 54)
            for progress in (0, 0.5, 1):
                self.button.hoverProgress = progress
                pixmap = QtGui.QPixmap(width * 2, 108)
                pixmap.setDevicePixelRatio(2)
                pixmap.fill(QtCore.Qt.transparent)
                self.button.render(pixmap)
                self.assertFalse(pixmap.isNull())
        self.assertEqual(self.button.text(), "Merge frames 1–149 & save…")
        self.assertEqual(self.button.minimumSizeHint().width(), 140)
