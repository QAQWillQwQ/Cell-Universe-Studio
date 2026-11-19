import os
import unittest
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5 import QtCore, QtWidgets, QtTest
from celluniverse_napari_app.ui.config_glow_button import ConfigGlowButton

class ConfigGlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_compact_layout_and_continuous_reversal(self):
        host = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(host)
        field = QtWidgets.QLineEdit(); button = ConfigGlowButton()
        layout.addWidget(field); layout.addWidget(button)
        host.show(); self.app.processEvents(); button._reset_motion()
        initial = button.geometry()
        self.assertEqual(button.height(), 36)
        self.assertLess(button.width(), 180)
        button._hovered = True; button._animate_to_target()
        self.assertEqual(button._animation.duration(), 300)
        samples = []
        for _ in range(5):
            QtTest.QTest.qWait(35); samples.append(button.hoverProgress)
        self.assertEqual(samples, sorted(samples))
        value = button.hoverProgress
        button._hovered = False; button._animate_to_target()
        self.assertAlmostEqual(button.hoverProgress, value)
        QtTest.QTest.qWait(350)
        self.assertEqual(button.hoverProgress, 0)
        self.assertEqual(button.geometry(), initial)
        clicks=[]; button.clicked.connect(lambda: clicks.append(1))
        QtTest.QTest.mouseClick(button,QtCore.Qt.LeftButton,pos=button.rect().center())
        self.assertEqual(clicks,[1])
        host.close(); host.deleteLater(); self.app.processEvents()
