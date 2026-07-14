from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.initial_state_tool import (
    InitialStateBuilder,
    WheelSafeDoubleSpinBox,
    WheelSafeSlider,
    WheelSafeSpinBox,
)


def wheel_event(delta: int = 120) -> QtGui.QWheelEvent:
    return QtGui.QWheelEvent(
        QtCore.QPointF(10, 10),
        QtCore.QPointF(10, 10),
        QtCore.QPoint(),
        QtCore.QPoint(0, delta),
        QtCore.Qt.NoButton,
        QtCore.Qt.NoModifier,
        QtCore.Qt.ScrollUpdate,
        False,
    )


class InitializerLayoutControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.editor = InitialStateBuilder()

    def tearDown(self) -> None:
        if self.editor._workspace_fullscreen:
            self.editor.set_workspace_fullscreen(False)
        self.editor.close()

    def test_left_numeric_controls_use_wheel_safe_widgets(self) -> None:
        self.assertIsInstance(self.editor.frame_spin, WheelSafeSpinBox)
        self.assertIsInstance(self.editor.center_point_size, WheelSafeSpinBox)
        for spin in (
            self.editor.voxel_x,
            self.editor.voxel_y,
            self.editor.voxel_z,
            self.editor.ellipsoid_opacity,
            self.editor.x_spin,
            self.editor.y_spin,
            self.editor.z_spin,
            self.editor.a_spin,
            self.editor.b_spin,
            self.editor.c_spin,
        ):
            self.assertIsInstance(spin, WheelSafeDoubleSpinBox)
        self.assertIsInstance(self.editor.ellipsoid_opacity_slider, WheelSafeSlider)
        self.assertIsInstance(self.editor.center_point_size_slider, WheelSafeSlider)

    def test_wheel_events_do_not_change_numeric_values(self) -> None:
        self.editor.resize(1100, 420)
        self.editor.show()
        self.app.processEvents()
        scroll_bar = self.editor.controls_scroll.verticalScrollBar()
        self.assertGreater(scroll_bar.maximum(), 0)
        scroll_bar.setValue(0)

        spin_value = self.editor.voxel_z.value()
        spin_event = wheel_event(-120)
        QtWidgets.QApplication.sendEvent(self.editor.voxel_z, spin_event)
        self.app.processEvents()
        self.assertEqual(self.editor.voxel_z.value(), spin_value)
        self.assertGreater(scroll_bar.value(), 0)

        slider_value = self.editor.center_point_size_slider.value()
        previous_scroll = scroll_bar.value()
        slider_event = wheel_event(-120)
        QtWidgets.QApplication.sendEvent(self.editor.center_point_size_slider, slider_event)
        self.app.processEvents()
        self.assertEqual(self.editor.center_point_size_slider.value(), slider_value)
        self.assertGreater(scroll_bar.value(), previous_scroll)

    def test_control_panel_can_be_hidden_and_restored(self) -> None:
        self.assertTrue(self.editor._control_panel_visible)
        self.editor.toggle_control_panel()
        self.assertFalse(self.editor._control_panel_visible)
        self.assertTrue(self.editor.controls_scroll.isHidden())
        self.assertEqual(self.editor.control_panel_toggle_button.text(), "▶")

        self.editor.toggle_control_panel()
        self.assertTrue(self.editor._control_panel_visible)
        self.assertFalse(self.editor.controls_scroll.isHidden())
        self.assertEqual(self.editor.control_panel_toggle_button.text(), "◀")

    def test_workspace_fullscreen_restores_previous_sidebar_state(self) -> None:
        self.editor.set_control_panel_visible(False)
        self.editor.set_workspace_fullscreen(True)
        self.assertTrue(self.editor._workspace_fullscreen)
        self.assertTrue(self.editor.controls_scroll.isHidden())
        self.assertTrue(self.editor.control_panel_toggle_button.isHidden())
        self.assertEqual(self.editor.workspace_fullscreen_button.text(), "Exit Full Screen")

        escape = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier)
        self.assertTrue(self.editor.eventFilter(self.editor, escape))
        self.assertFalse(self.editor._workspace_fullscreen)
        self.assertFalse(self.editor._control_panel_visible)
        self.assertTrue(self.editor.controls_scroll.isHidden())
        self.assertFalse(self.editor.control_panel_toggle_button.isHidden())
        self.assertEqual(self.editor.workspace_fullscreen_button.text(), "Full Screen 3D View")


if __name__ == "__main__":
    unittest.main()
