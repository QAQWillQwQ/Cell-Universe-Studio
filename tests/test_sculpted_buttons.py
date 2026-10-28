import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5 import QtCore, QtGui, QtWidgets, QtTest
from celluniverse_napari_app.ui.sculpted_buttons import SculptedActionButton, SculptedMenuButton
from celluniverse_napari_app.ui.auto_detect_controls import make_auto_detect_split, make_open_algorithm_demo_button


class SculptedButtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.host = QtWidgets.QWidget()
        self.layout = QtWidgets.QVBoxLayout(self.host)
        self.button = SculptedActionButton('Auto Detect (Cell Lumen + ML)')
        self.layout.addWidget(self.button)
        self.host.resize(420, 90)
        self.host.show()
        self.app.processEvents()

    def tearDown(self):
        self.host.close()
        self.host.deleteLater()
        self.app.processEvents()

    def test_mouse_keyboard_and_disabled_keep_native_click_semantics(self):
        clicks = []
        self.button.clicked.connect(lambda: clicks.append(True))
        QtTest.QTest.mouseClick(self.button, QtCore.Qt.LeftButton)
        self.assertEqual(len(clicks), 1)
        self.button.setFocus()
        QtTest.QTest.keyClick(self.button, QtCore.Qt.Key_Space)
        self.assertEqual(len(clicks), 2)
        self.button.setEnabled(False)
        QtTest.QTest.mouseClick(self.button, QtCore.Qt.LeftButton)
        self.button.click()
        self.assertEqual(len(clicks), 2)
        self.assertFalse(self.button._motion_timer.isActive())

    def test_motion_ends_while_still_hovered_and_no_layout_changes(self):
        before = self.button.geometry()
        self.button._hovered = True
        self.button._start_motion('hover')
        self.assertTrue(self.button._motion_timer.isActive())
        QtTest.QTest.qWait(920)
        self.assertTrue(self.button._hovered)
        self.assertFalse(self.button._motion_timer.isActive())
        self.assertEqual(self.button.geometry(), before)
        self.assertIsNone(self.button.graphicsEffect())

    def test_hide_disable_and_window_deactivation_stop_motion(self):
        for operation in ('hide', 'disable', 'deactivate'):
            with self.subTest(operation=operation):
                self.button.show()
                self.button.setEnabled(True)
                self.button._start_motion('hover')
                self.assertTrue(self.button._motion_timer.isActive())
                if operation == 'hide':
                    self.button.hide()
                elif operation == 'disable':
                    self.button.setEnabled(False)
                else:
                    self.app.sendEvent(self.button, QtCore.QEvent(QtCore.QEvent.WindowDeactivate))
                self.assertFalse(self.button._motion_timer.isActive())

    def test_reduced_motion_and_text_changes_keep_static_label(self):
        self.button.setMotionEnabled(False)
        self.button._start_motion('click')
        self.assertFalse(self.button._motion_timer.isActive())
        self.button.setText('Running...')
        self.assertEqual(self.button.text(), 'Running...')
        with patch.dict(os.environ, {'CELL_GENESIS_REDUCE_MOTION': '1'}):
            other = SculptedActionButton('Clean Auto Detect', tone='amber', glyph='')
            self.assertFalse(other._motion_enabled)

    def test_demo_and_config_menu_are_independent_of_detection(self):
        calls = []
        demo = make_open_algorithm_demo_button(lambda: calls.append('demo'))
        self.layout.addWidget(demo)
        demo.click()
        self.assertEqual(calls, ['demo'])
        self.assertFalse(demo.icon().isNull())
        menu_button = SculptedMenuButton()
        menu = QtWidgets.QMenu(menu_button)
        choice = menu.addAction('Test config')
        choice.triggered.connect(lambda: calls.append('config'))
        menu_button.setMenu(menu)
        frame = make_auto_detect_split(self.button, menu_button)
        self.layout.addWidget(frame)
        self.app.processEvents()
        self.button.clicked.connect(lambda: calls.append('detect'))
        self.assertEqual(menu_button.popupMode(), QtWidgets.QToolButton.InstantPopup)
        self.assertEqual(menu_button.focusPolicy(), QtCore.Qt.StrongFocus)
        face = self.button._face_path(QtCore.QRectF(0, 0, 100, 32))
        self.assertTrue(face.contains(QtCore.QPointF(98, 16)))
        self.assertTrue(face.contains(QtCore.QPointF(95, 5)))
        # The real instant popup is closed by a finite callback, never a modal hang.
        QtCore.QTimer.singleShot(30, lambda: (choice.trigger(), menu.close()))
        QtTest.QTest.mouseClick(menu_button, QtCore.Qt.LeftButton)
        self.assertEqual(calls, ['demo', 'config'])
        self.button.click()
        self.assertEqual(calls, ['demo', 'config', 'detect'])

    def test_each_tone_paints_retina_compact_and_interaction_states(self):
        for tone in ('purple', 'cyan', 'amber'):
            self.button.tone = tone
            for width in (130, 360):
                self.button.resize(width, 46)
                for state in ('idle', 'hover', 'pressed', 'disabled', 'focus'):
                    with self.subTest(tone=tone, width=width, state=state):
                        self.button.setEnabled(state != 'disabled')
                        self.button.setDown(state == 'pressed')
                        self.button._hovered = state == 'hover'
                        if state == 'hover':
                            self.button._start_motion('hover')
                        pixmap = QtGui.QPixmap(width * 2, 92)
                        pixmap.setDevicePixelRatio(2)
                        pixmap.fill(QtCore.Qt.transparent)
                        self.button.render(pixmap)
                        image = pixmap.toImage()
                        self.assertGreater(image.pixelColor(width, 46).alpha(), 0)


if __name__ == '__main__':
    unittest.main()
