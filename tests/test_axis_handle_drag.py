"""Axis-tip intent is decided before mutating an editable ellipsoid."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
os.environ.setdefault('CELL_GENESIS_DISABLE_GLASS', '1')

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, ManualCell
from celluniverse_napari_app.core.geometry import make_cell_rings
from napari.components import ViewerModel
from napari.utils.interactions import mouse_move_callbacks, mouse_press_callbacks, mouse_release_callbacks
from test_3d_edit_performance import mouse_event


FIELDS = ('x', 'y', 'z', 'a', 'b', 'c', 'theta_x', 'theta_y', 'theta_z')


class AxisHandleDragTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get('CELL_GENESIS_TEST_ROOT'))
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {'CELL_GENESIS_RECOVERY_DIR': str(self.root / 'recovery')})
        self.env.start()
        self.editor = e = InitialStateBuilder(settings=QtCore.QSettings(str(self.root / 'ui.ini'), QtCore.QSettings.IniFormat))
        e._close_approved = True
        e._recovery_prompt_handled = True
        e._initializer_recovery_path = lambda: self.root / 'draft.json'
        e.volume = np.zeros((64, 128, 128), dtype=np.uint8)
        e._sequence_shape = e.volume.shape
        e.volume_path = self.root / 't1.tif'
        e.volume_source_path = e.volume_path
        e.volume_paths = [e.volume_path]
        e.cells = [ManualCell('A', 1, 'mature', 50., 50., 18., 12., 7., 4.,
                              theta_x=.3, theta_y=.4, theta_z=.7)]
        e.selected_index = 0
        e._interaction_mode = 'edit'
        e._layer_scale = lambda: (4., 1., 1.)
        e.napari_viewer = ViewerModel(ndisplay=3)
        e._sync_napari_volume(force=False)
        e._sync_napari_cells()
        e._camera_rotation_axes = lambda: (np.asarray([1., 0., 0.]), np.asarray([0., -1., 0.]))
        self.projection = patch.object(e._axis_handle_drag, 'project_controls', side_effect=self.screen_points)
        self.projection.start()
        e._working_undo_stack.clear()
        e._lineage_repair_undo_stack.clear()
        e._mark_initializer_saved()
        self.canvas = QtWidgets.QWidget(e.viewer_host)
        self.canvas.resize(600, 600)
        e._napari_rotation_canvas = self.canvas
        e._napari_rotation_canvas_bound = True

    def tearDown(self):
        self.editor._axis_handle_drag.finish()
        self.projection.stop()
        self.editor._napari_rotation_canvas = None
        self.editor.napari_viewer._layer_slicer.shutdown()
        self.editor.close()
        self.editor.deleteLater()
        self.app.processEvents()
        self.env.stop()
        self.temp.cleanup()

    def state(self, cell=None):
        return tuple(getattr(cell or self.editor.cells[0], field) for field in FIELDS)

    def screen_points(self):
        raw = np.asarray(self.editor._selected_control_points()[0])
        physical = raw[:, ::-1] * np.asarray(self.editor._layer_scale())[::-1]
        # Exact logical-pixel orthographic projection for this test camera.
        return (physical[:, :2] - physical[0, :2]) * 5 + [250., 250.]

    def begin(self, index=3):
        points = self.screen_points()
        self.assertTrue(self.editor._axis_handle_drag.begin(index, points[index]))
        axis = points[index] - points[0]
        unit = axis / np.linalg.norm(axis)
        sideways = np.asarray([-unit[1], unit[0]])
        return points[index], unit, sideways

    def assert_rigid(self, before, rings):
        e = self.editor
        self.assertEqual(self.state()[:6], before[:6])
        self.assertNotEqual(self.state()[6:], before[6:])
        after = np.concatenate(make_cell_rings(e.cells[0], segments=32, rings_per_axis=1,
                                               layer_scale_zyx=e._layer_scale())) * e._layer_scale()
        distances_before = np.linalg.norm(rings[:, None] - rings[None, :], axis=2)
        distances_after = np.linalg.norm(after[:, None] - after[None, :], axis=2)
        np.testing.assert_allclose(distances_after, distances_before, atol=2e-4, rtol=1e-5)

    def test_sideways_each_positive_and_negative_tip_rotates_rigidly(self):
        e = self.editor
        for index in range(1, 7):
            with self.subTest(index=index):
                before = self.state()
                rings = np.concatenate(make_cell_rings(e.cells[0], segments=32, rings_per_axis=1,
                                                       layer_scale_zyx=e._layer_scale())) * e._layer_scale()
                start, _unit, sideways = self.begin(index)
                self.assertTrue(e._axis_handle_drag.update(start + sideways * 30))
                self.assertEqual(e._axis_handle_drag.state['gesture'].mode, 'rotate')
                self.assert_rigid(before, rings)
                e._axis_handle_drag.finish()

    def test_rotation_near_tiff_boundary_never_clips_axis_geometry_or_volume(self):
        e = self.editor
        cell = e.cells[0]
        cell.x, cell.y, cell.z = .2, .3, .2
        e.update_napari_edit_layers()
        before = self.state()
        rings = np.concatenate(make_cell_rings(cell, segments=32, rings_per_axis=1,
                                               layer_scale_zyx=e._layer_scale())) * e._layer_scale()
        handles = np.asarray(e._selected_handle_points()[0])
        self.assertTrue(np.any(handles < 0), 'Axis tips remain geometrically valid outside the TIFF box')
        start, _unit, sideways = self.begin(3)
        e._axis_handle_drag.update(start + sideways * 30)
        self.assert_rigid(before, rings)
        e._axis_handle_drag.finish()

    def test_along_each_tip_changes_only_its_own_radius(self):
        e = self.editor
        for index in range(1, 7):
            with self.subTest(index=index):
                before = self.state()
                start, unit, _sideways = self.begin(index)
                e._axis_handle_drag.update(start + unit * 20)
                self.assertEqual(e._axis_handle_drag.state['gesture'].mode, 'resize')
                after = self.state()
                field = 3 + (index - 1) // 2
                self.assertGreater(after[field], before[field])
                self.assertEqual(tuple(v for i, v in enumerate(after) if i != field),
                                 tuple(v for i, v in enumerate(before) if i != field))
                e._axis_handle_drag.finish()

    def test_click_deadzone_and_neutral_diagonal_never_write_geometry_or_undo(self):
        e = self.editor
        before = self.state()
        start, unit, sideways = self.begin()
        for delta in (unit * 2, (unit + sideways) * 12):
            e._axis_handle_drag.update(start + delta)
            self.assertEqual(e._axis_handle_drag.state['gesture'].mode, 'pending')
            self.assertEqual(self.state(), before)
            self.assertEqual(e._working_undo_stack, [])
            self.assertFalse(e._manual_cell_edits_pending)
        e._axis_handle_drag.finish()
        self.assertEqual(e._working_undo_stack, [])
        self.assertFalse(e._manual_cell_edits_pending)

    def test_rotation_stays_locked_when_drag_curves_or_modifier_changes(self):
        e = self.editor
        before = self.state()
        start, unit, sideways = self.begin()
        e._axis_handle_drag.update(start + sideways * 20)
        for delta in (unit * 30, unit * 50 + sideways * 10):
            e._axis_handle_drag.update(start + delta, forced='resize')
            self.assertEqual(e._axis_handle_drag.state['gesture'].mode, 'rotate')
            self.assertEqual(self.state()[:6], before[:6])
        self.assertEqual(len(e._working_undo_stack), 1)
        e._axis_handle_drag.finish()
        self.assertEqual(len(e._working_undo_stack), 1)

    def test_cancel_restores_shape_orientation_and_removes_only_its_undo(self):
        e = self.editor
        before = self.state()
        start, _unit, sideways = self.begin()
        e._axis_handle_drag.update(start + sideways * 30)
        e._axis_handle_drag.finish(cancel=True)
        self.assertEqual(self.state(), before)
        self.assertIsNone(e._axis_handle_drag.state)
        self.assertEqual(e._working_undo_stack, [])
        self.assertIsNone(e._dragging_control_point)

    def test_release_saves_rotation_in_recovery_and_one_undo_restores_original(self):
        e = self.editor
        before = self.state()
        start, _unit, sideways = self.begin()
        e._axis_handle_drag.update(start + sideways * 25)
        e._axis_handle_drag.finish()
        changed = self.state()
        self.assertEqual(len(e._working_undo_stack), 1)
        self.assertTrue(e._flush_initializer_recovery_draft(force=True))
        recovered = json.loads(e._initializer_recovery_path().read_text())['working_cells_by_index']['0'][0]
        self.assertEqual(tuple(recovered[field] for field in FIELDS), changed)
        e.undo_last_lineage_repair()
        self.assertEqual(self.state(), before)

    def test_resize_back_to_start_replaces_intermediate_recovery_with_baseline(self):
        e = self.editor
        before = self.state()
        start, unit, _sideways = self.begin()
        e._axis_handle_drag.update(start + unit * 25)
        self.assertNotEqual(self.state(), before)
        self.assertTrue(e._flush_initializer_recovery_draft(force=True))
        intermediate = json.loads(e._initializer_recovery_path().read_text())['working_cells_by_index']['0'][0]
        self.assertNotEqual(tuple(intermediate[field] for field in FIELDS), before)
        e._axis_handle_drag.update(start)
        self.assertEqual(self.state(), before)
        self.assertTrue(e._axis_handle_drag.state['ever_changed'])
        e._axis_handle_drag.finish()
        # The gesture returned to the saved baseline. Recovery must drop its
        # stale intermediate draft rather than offer that resize on next launch.
        self.assertFalse(e._initializer_recovery_path().exists())
        self.assertFalse(e._has_unsaved_initializer_changes())
        self.assertEqual(e._working_undo_stack, [])
        self.assertIsNone(e._axis_handle_drag.state)

    def test_ctrl_z_during_drag_cancels_only_that_gesture_and_preserves_older_undo(self):
        e = self.editor
        original = self.state()
        e._push_geometry_undo()
        e.cells[0].x += 1
        e._mark_initializer_dirty(immediate=True)
        e.update_napari_edit_layers()
        before_drag = self.state()
        older_undo = e._working_undo_stack[0]
        start, _unit, sideways = self.begin()
        e._axis_handle_drag.update(start + sideways * 25)
        self.assertEqual(len(e._working_undo_stack), 2)
        event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
        self.assertTrue(e.eventFilter(self.canvas, event))
        self.assertEqual(self.state(), before_drag)
        self.assertIsNone(e._axis_handle_drag.state)
        self.assertIsNone(e._dragging_control_point)
        self.assertEqual(len(e._working_undo_stack), 1)
        self.assertIs(e._working_undo_stack[0], older_undo)
        e.undo_last_lineage_repair()
        self.assertEqual(self.state(), original)

    def qt_mouse(self, kind, position, modifiers=QtCore.Qt.NoModifier):
        button = QtCore.Qt.LeftButton if kind != QtCore.QEvent.MouseMove else QtCore.Qt.NoButton
        buttons = QtCore.Qt.NoButton if kind == QtCore.QEvent.MouseButtonRelease else QtCore.Qt.LeftButton
        event = QtGui.QMouseEvent(kind, QtCore.QPointF(*position), button, buttons, modifiers)
        self.assertTrue(self.editor.eventFilter(self.canvas, event))
        return event

    def test_real_qt_canvas_event_path_owns_axis_drag_and_modifier_lock(self):
        e = self.editor
        before = self.state()
        points = self.screen_points()
        start = points[3]
        axis = start - points[0]
        axis /= np.linalg.norm(axis)
        sideways = np.asarray([-axis[1], axis[0]])
        camera = (e.napari_viewer.camera.center, e.napari_viewer.camera.angles)
        self.qt_mouse(QtCore.QEvent.MouseButtonPress, start)
        self.qt_mouse(QtCore.QEvent.MouseMove, start + (axis + sideways) * 15, QtCore.Qt.AltModifier)
        self.assertEqual(e._axis_handle_drag.state['gesture'].mode, 'rotate')
        self.qt_mouse(QtCore.QEvent.MouseMove, start + axis * 25, QtCore.Qt.ShiftModifier)
        self.assertEqual(self.state()[:6], before[:6])
        self.qt_mouse(QtCore.QEvent.MouseButtonRelease, start + sideways * 30)
        self.assertIsNone(e._axis_handle_drag.state)
        self.assertEqual((e.napari_viewer.camera.center, e.napari_viewer.camera.angles), camera)
        self.assertEqual(len(e._working_undo_stack), 1)

    def test_escape_in_qt_canvas_cancels_without_leaving_a_drag(self):
        e = self.editor
        before = self.state()
        start, _unit, sideways = self.begin()
        e._axis_handle_drag.update(start + sideways * 25)
        event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier)
        self.assertTrue(e.eventFilter(self.canvas, event))
        self.assertEqual(self.state(), before)
        self.assertIsNone(e._dragging_control_point)
        self.assertIsNone(e._axis_handle_drag.state)

    def test_native_points_callback_does_not_turn_lateral_motion_into_resize(self):
        e = self.editor
        layer = e.napari_viewer.layers['selected 3D center and XYZ handles']
        before = self.state()
        points = self.screen_points()
        start = points[3]
        axis = start - points[0]
        axis /= np.linalg.norm(axis)
        sideways = np.asarray([-axis[1], axis[0]])
        world = tuple(np.asarray(layer.data[3]) * layer.scale)
        with patch.object(e, '_control_point_hit_index', return_value=3):
            mouse_press_callbacks(layer, mouse_event(type='mouse_press', position=world, pos=start))
            mouse_move_callbacks(layer, mouse_event(type='mouse_move', position=world,
                                                   pos=start + sideways * 30, is_dragging=True))
            mouse_release_callbacks(layer, mouse_event(type='mouse_release', position=world,
                                                      pos=start + sideways * 30))
        self.assertEqual(self.state()[:6], before[:6])
        self.assertNotEqual(self.state()[6:], before[6:])
        self.assertIsNone(e._axis_handle_drag.state)
        self.assertIsNone(e._dragging_control_point)

    def test_camera_button_can_toggle_off_and_explicit_handle_hit_leaves_orbit_mode(self):
        e = self.editor
        e.activate_camera_rotation_mode(True)
        self.assertTrue(e._camera_rotation_forced)
        e.activate_camera_rotation_mode(False)
        self.assertFalse(e._camera_rotation_forced)
        e.activate_camera_rotation_mode(True)
        world = tuple(np.asarray(e._selected_control_points()[0][3]) * e._layer_scale())
        with patch.object(e, '_control_point_hit_index', return_value=3):
            e._napari_auto_mouse_gate(e.napari_viewer, mouse_event(type='mouse_press', position=world))
        self.assertFalse(e._camera_rotation_forced)
        self.assertEqual(e._interaction_mode, 'edit')
        self.assertIs(e.napari_viewer.layers.selection.active,
                      e.napari_viewer.layers['selected 3D center and XYZ handles'])


if __name__ == '__main__':
    unittest.main()
