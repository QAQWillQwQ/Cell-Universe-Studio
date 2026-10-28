import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5 import QtCore, QtGui, QtWidgets, QtTest
from celluniverse_napari_app.ui.holographic_toggle import HolographicToggle
from celluniverse_napari_app.ui.theme import apply_theme


class HolographicToggleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.toggle = HolographicToggle(False)
        self.toggle.show()
        self.app.processEvents()

    def tearDown(self):
        self.toggle.close()
        self.toggle.deleteLater()
        self.app.processEvents()

    def test_mouse_and_keyboard_emit_once_and_disabled_never_changes_state(self):
        states, clicks = [], []
        self.toggle.toggled.connect(states.append)
        self.toggle.clicked.connect(clicks.append)
        QtTest.QTest.mouseClick(self.toggle, QtCore.Qt.LeftButton)
        self.assertTrue(self.toggle.isChecked())
        QtTest.QTest.keyClick(self.toggle, QtCore.Qt.Key_Space)
        self.assertFalse(self.toggle.isChecked())
        self.assertEqual(states, [True, False])
        self.assertEqual(clicks, states)
        self.toggle.setEnabled(False)
        QtTest.QTest.mouseClick(self.toggle, QtCore.Qt.LeftButton)
        self.toggle.click()
        self.assertEqual(states, [True, False])
        self.assertEqual(self.toggle.knobPosition, 0.)

    def test_blocked_layer_sync_updates_position_without_emitting_or_animating(self):
        states = []
        self.toggle.toggled.connect(states.append)
        self.toggle.blockSignals(True)
        self.toggle.setChecked(True)
        self.toggle.blockSignals(False)
        self.assertEqual(states, [])
        self.assertEqual(self.toggle.knobPosition, 1.)
        self.assertEqual(self.toggle._animation.state(), QtCore.QAbstractAnimation.Stopped)

    def test_transition_rapid_reversal_settles_and_idle_has_no_animation(self):
        before = self.toggle.geometry()
        self.toggle.setChecked(True)
        self.assertEqual(self.toggle._animation.state(), QtCore.QAbstractAnimation.Running)
        QtTest.QTest.qWait(80)
        self.toggle.setChecked(False)
        QtTest.QTest.qWait(420)
        self.assertEqual(self.toggle.knobPosition, 0.)
        self.assertEqual(self.toggle._animation.state(), QtCore.QAbstractAnimation.Stopped)
        self.assertEqual(self.toggle.geometry(), before)
        self.assertIsNone(self.toggle.graphicsEffect())

    def test_readonly_controller_sync_does_not_cancel_user_slide(self):
        self.toggle.setChecked(True)
        QtTest.QTest.qWait(30)
        position = self.toggle.knobPosition
        self.toggle.blockSignals(True)
        self.toggle.setChecked(True)
        self.toggle.blockSignals(False)
        self.assertEqual(self.toggle.knobPosition, position)
        self.assertEqual(self.toggle._animation.state(), QtCore.QAbstractAnimation.Running)

    def test_hide_disable_and_reduced_motion_snap_to_real_state(self):
        for operation in ('hide', 'disable', 'reduce', 'deactivate'):
            with self.subTest(operation=operation):
                self.toggle.show()
                self.toggle.setEnabled(True)
                self.toggle.setMotionEnabled(True)
                self.toggle.setChecked(not self.toggle.isChecked())
                if operation == 'hide':
                    self.toggle.hide()
                elif operation == 'disable':
                    self.toggle.setEnabled(False)
                elif operation == 'reduce':
                    self.toggle.setMotionEnabled(False)
                else:
                    self.app.sendEvent(self.toggle, QtCore.QEvent(QtCore.QEvent.WindowDeactivate))
                self.assertEqual(self.toggle.knobPosition, float(self.toggle.isChecked()))
                self.assertEqual(self.toggle._animation.state(), QtCore.QAbstractAnimation.Stopped)
        with patch.dict(os.environ, {'CELL_GENESIS_REDUCE_MOTION': '1'}):
            reduced = HolographicToggle()
            self.assertFalse(reduced._motion_enabled)

    def _drag(self, start, end):
        QtTest.QTest.mousePress(self.toggle, QtCore.Qt.LeftButton, pos=start)
        event = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(end),
            QtCore.Qt.NoButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        self.app.sendEvent(self.toggle, event)
        QtTest.QTest.mouseRelease(self.toggle, QtCore.Qt.LeftButton, pos=end)

    def test_drag_both_directions_emits_once_and_drag_outside_cancels(self):
        states, clicks = [], []
        self.toggle.toggled.connect(states.append)
        self.toggle.clicked.connect(clicks.append)
        self._drag(QtCore.QPoint(16, 16), QtCore.QPoint(62, 16))
        self.assertTrue(self.toggle.isChecked())
        self._drag(QtCore.QPoint(62, 16), QtCore.QPoint(16, 16))
        self.assertFalse(self.toggle.isChecked())
        self.assertEqual(states, [True, False])
        self.assertEqual(clicks, states)
        self._drag(QtCore.QPoint(16, 16), QtCore.QPoint(100, 16))
        self.assertFalse(self.toggle.isChecked())
        self.assertEqual(states, [True, False])
        self.assertEqual(clicks, states)

    def test_light_dark_retina_on_off_disabled_and_focus_render(self):
        self.toggle.setMotionEnabled(False)
        for theme in ('dark', 'light'):
            apply_theme(self.app, theme)
            for enabled in (True, False):
                for checked in (True, False):
                    with self.subTest(theme=theme, enabled=enabled, checked=checked):
                        self.toggle.setEnabled(enabled)
                        self.toggle.setChecked(checked)
                        self.toggle.setFocus()
                        pixmap = QtGui.QPixmap(156, 64)
                        pixmap.setDevicePixelRatio(2)
                        pixmap.fill(QtCore.Qt.transparent)
                        self.toggle.render(pixmap)
                        self.assertGreater(pixmap.toImage().pixelColor(78, 32).alpha(), 0)

    def test_theme_polish_does_not_squash_the_switch_in_a_layout(self):
        host = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(host)
        layout.addWidget(self.toggle)
        try:
            for theme in ('dark', 'light'):
                apply_theme(self.app, theme)
                host.show()
                self.app.processEvents()
                self.assertEqual(self.toggle.size(), QtCore.QSize(78, 32))
                self.toggle.setFixedSize(150, 60)
                self.app.processEvents()
                self.assertEqual(self.toggle.sizeHint(), QtCore.QSize(150, 60))
                self.assertEqual(self.toggle.size(), QtCore.QSize(150, 60))
                self.toggle.setFixedSize(78, 32)
        finally:
            host.close()
            layout.removeWidget(self.toggle)
            self.toggle.setParent(None)
            host.deleteLater()


if __name__ == '__main__':
    unittest.main()
