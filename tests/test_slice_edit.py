"""Planar edits must remain one coherent ellipsoid in CSV and recovery."""
import json
import unittest
from types import SimpleNamespace
import numpy as np
from unittest.mock import patch
from qtpy import QtCore
from napari.utils.interactions import mouse_move_callbacks, mouse_press_callbacks, mouse_release_callbacks
from test_3d_edit_performance import mouse_event

from celluniverse_napari_app.editor import slice_edit
from celluniverse_napari_app.core.geometry import make_cell_slice_contour
import test_axis_handle_drag as fixture


class SliceMathTests(unittest.TestCase):
    def test_planar_affine_matches_all_sections_and_keeps_z_extent(self):
        c = SimpleNamespace(x=30., y=40., z=12., a=12., b=8., c=5.,
                            theta_x=.5, theta_y=.7, theta_z=.2)
        for axis in range(3):
            for scale in ((1., 1., 1.), (4., .5, .5)):
                pos = (c.z, c.y, c.x)[axis] + .7
                points, tensor, center, plane = slice_edit.section(c, pos, axis, scale)
                angle = .6
                rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                for affine in (rot, rot @ np.diag([1.4, 1.1])):
                    translation = np.array([2., -3.])
                    fields = slice_edit.transformed_geometry(c, tensor, center, points[0], plane,
                                                             affine, translation, scale)
                    result = SimpleNamespace(**dict(zip(slice_edit.FIELDS, fields)))
                    after = slice_edit.section(result, pos, axis, scale)
                    self.assertAlmostEqual(after[1][axis, axis], tensor[axis, axis], places=8)
                    self.assertAlmostEqual(after[2][axis], center[axis], places=8)
                    matrix = np.eye(3)
                    matrix[np.ix_(plane, plane)] = affine
                    shift = np.zeros(3); shift[plane] = translation
                    for z in (pos - 1., pos, pos + 1.):
                        raw = make_cell_slice_contour(c, z, axis=axis, layer_scale_zyx=scale)
                        if raw is None:
                            continue
                        mapped = (raw * scale - points[0]) @ matrix.T + points[0] + shift
                        quadratic = np.linalg.inv(after[1])
                        delta = mapped - after[2]
                        np.testing.assert_allclose(np.einsum('ni,ij,nj->n', delta, quadratic, delta), 1., atol=3e-6)


class SliceEditorTests(unittest.TestCase):
    setUpClass = fixture.AxisHandleDragTests.__dict__['setUpClass']
    setUp = fixture.AxisHandleDragTests.setUp
    tearDown = fixture.AxisHandleDragTests.tearDown
    state = fixture.AxisHandleDragTests.state
    screen_points = fixture.AxisHandleDragTests.screen_points

    def prepare(self, axis=0):
        e = self.editor
        e.napari_viewer.dims.ndisplay = 2
        e.napari_viewer.dims.set_point(axis, (e.cells[0].z, e.cells[0].y, e.cells[0].x)[axis] * e._layer_scale()[axis])
        e._connect_napari_dimension_display()
        e._connect_napari_time_axis()
        e._sync_ellipsoid_slice_outlines()
        return e, e._axis_handle_drag

    def test_slice_handles_follow_slice_hide_outside_and_restore_in_3d(self):
        e, drag = self.prepare()
        layer = e.napari_viewer.layers['selected 3D center and XYZ handles']
        self.assertEqual(len(layer.data), 5)
        np.testing.assert_allclose(layer.data[:, 0], e.cells[0].z)
        e.napari_viewer.dims.set_point(0, 240.)
        self.assertFalse(layer.visible)
        e.napari_viewer.dims.set_point(0, e.cells[0].z * 4.)
        self.assertTrue(layer.visible)
        self.assertEqual(len(layer.data), 5)
        self.assertFalse(e.napari_viewer.layers['selected ellipsoid rings'].visible)
        e.napari_viewer.dims.ndisplay = 3
        self.assertEqual(len(layer.data), 7)
        self.assertTrue(e.napari_viewer.layers['selected ellipsoid rings'].visible)

    def test_move_resize_rotate_undo_and_recovery(self):
        e, drag = self.prepare()
        for index, mode in ((0, 'move'), (2, 'resize'), (4, 'rotate')):
            with self.subTest(mode=mode):
                e.select_cell(0)
                before = self.state()
                points = self.screen_points()
                start = points[index]
                self.assertTrue(drag.begin(index, start))
                s = drag.state
                old_tensor, old_center = s['tensor'].copy(), s['center'].copy()
                vector = points[index] - points[0]
                delta = np.array([15., 10.]) if index == 0 else (
                    vector * .25 if mode == 'resize' else np.array([-vector[1], vector[0]]) * .35)
                drag.update(start + delta, forced=None if index == 0 else mode)
                self.assertNotEqual(self.state(), before)
                after = slice_edit.section(e.cells[0], before[2], 0, e._layer_scale())
                self.assertAlmostEqual(after[1][0, 0], old_tensor[0, 0], places=7)
                self.assertAlmostEqual(after[2][0], old_center[0], places=7)
                if mode != 'resize':
                    np.testing.assert_allclose(np.linalg.eigvalsh(after[1]), np.linalg.eigvalsh(old_tensor), atol=1e-8)
                drag.finish()
                self.assertEqual(len(e._working_undo_stack), 1)
                self.assertTrue(e._flush_initializer_recovery_draft(force=True))
                saved = json.loads(e._initializer_recovery_path().read_text())['working_cells_by_index']['0'][0]
                for field in slice_edit.FIELDS:
                    self.assertAlmostEqual(saved[field], getattr(e.cells[0], field))
                e.undo_last_lineage_repair()
                np.testing.assert_allclose(self.state(), before)

    def test_slice_change_stops_drag_and_hover_cannot_change_geometry(self):
        e, drag = self.prepare()
        start = self.screen_points()[2]
        self.assertTrue(drag.begin(2, start))
        drag.update(start + (start - self.screen_points()[0]) * .2, forced='resize')
        accepted = self.state()
        e.napari_viewer.dims.set_point(0, 80.)
        self.assertIsNone(drag.state)
        self.assertFalse(drag.update(start + 200))
        self.assertEqual(self.state(), accepted)

    def test_cancel_restores_original_without_extra_undo(self):
        e, drag = self.prepare()
        before = self.state()
        start = self.screen_points()[0]
        self.assertTrue(drag.begin(0, start))
        drag.update(start + [20., 0.])
        drag.finish(cancel=True)
        np.testing.assert_allclose(self.state(), before)
        self.assertFalse(e._working_undo_stack)

    def test_native_slice_release_leaves_no_mover_and_preserves_labels(self):
        e, drag = self.prepare()
        c = e.cells[0]
        c.source_node_id, c.source_parent_id, c.lineage_root_id = 'child', 'mother', 'family'
        c.cell_labels, c.lineage_color_rgb = ('reviewed',), (.1, .8, .3)
        layer = e.napari_viewer.layers['selected 3D center and XYZ handles']
        start = self.screen_points()[2]
        vector = start - self.screen_points()[0]
        world = tuple(np.asarray(layer.data[2]) * layer.scale)
        with patch.object(e, '_control_point_hit_index', return_value=2):
            mouse_press_callbacks(layer, mouse_event(type='mouse_press', position=world, pos=start))
            mouse_move_callbacks(layer, mouse_event(type='mouse_move', position=world,
                pos=start + vector*.2, is_dragging=True, modifiers=['Shift']))
            mouse_release_callbacks(layer, mouse_event(type='mouse_release', position=world, pos=start+vector*.2))
        accepted = self.state()
        self.assertIsNone(drag.state)
        self.assertFalse(layer._mouse_drag_gen)
        mouse_move_callbacks(layer, mouse_event(type='mouse_move', position=world, pos=start+200, is_dragging=False))
        self.assertEqual(self.state(), accepted)
        self.assertEqual((c.source_node_id, c.source_parent_id, c.lineage_root_id), ('child', 'mother', 'family'))
        self.assertEqual((c.cell_labels, c.lineage_color_rgb), (('reviewed',), (.1, .8, .3)))

    def test_qt_slice_hit_and_lost_release(self):
        e, drag = self.prepare()
        start = self.screen_points()[2]
        self.assertEqual(drag.hit(start), 2)
        self.assertTrue(drag.begin(2, start))
        drag.update(start + (start-self.screen_points()[0])*.2, forced='resize')
        accepted = self.state()
        event = fixture.QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(*start),
            QtCore.Qt.NoButton, QtCore.Qt.NoButton, QtCore.Qt.NoModifier)
        drag.observe_event(self.canvas, event)
        self.assertIsNone(drag.state)
        self.assertEqual(self.state(), accepted)
