import os
os.environ.setdefault("CELL_GENESIS_DISABLE_GLASS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from celluniverse_napari_app.core.geometry import make_cell_slice_contour, rotate_local_raw_vectors_in_physical_space


def cell(**overrides):
    values = dict(x=20., y=25., z=10., a=8., b=6., c=4., theta_x=0., theta_y=0., theta_z=0.)
    values.update(overrides)
    return SimpleNamespace(**values)


class SliceGeometryTests(unittest.TestCase):
    def test_aligned_slice_matches_analytic_ellipse(self):
        points = make_cell_slice_contour(cell(), 12.)
        np.testing.assert_allclose(points[:, 0], 12.)
        error = ((points[:, 2]-20)/8)**2 + ((points[:, 1]-25)/6)**2
        np.testing.assert_allclose(error, .75, atol=1e-6)
        np.testing.assert_allclose(points[0], points[-1])
        self.assertIsNone(make_cell_slice_contour(cell(), 14.))
        self.assertIsNone(make_cell_slice_contour(cell(), 15.))

    def test_rotated_anisotropic_sections_stay_on_surface(self):
        obj = cell(theta_x=.6, theta_y=.8, theta_z=.4)
        scale = (4., .5, .5)
        transform = rotate_local_raw_vectors_in_physical_space(obj, np.diag([obj.a, obj.b, obj.c]), scale).T
        center = np.array([obj.x, obj.y, obj.z])
        for axis in range(3):
            position = [obj.z, obj.y, obj.x][axis] + .5
            points = make_cell_slice_contour(obj, position, axis=axis, layer_scale_zyx=scale)
            self.assertIsNotNone(points)
            np.testing.assert_allclose(points[:, axis], position)
            normalized = np.linalg.solve(transform, (points[:, ::-1]-center).T)
            np.testing.assert_allclose(np.sum(normalized**2, axis=0), 1., atol=2e-6)


class SliceDisplayTests(unittest.TestCase):
    def test_working_and_gt_slice_updates_reuse_layer_and_hide_in_3d(self):
        from test_synced_lineage_save import SyncedLineageSaveTests
        from napari.components import ViewerModel
        from celluniverse_napari_app.editor.initial_state_tool import ManualCell
        SyncedLineageSaveTests.setUpClass()
        fixture = SyncedLineageSaveTests()
        fixture.setUp()
        editor = fixture.editor
        try:
            viewer = ViewerModel(ndisplay=2)
            editor.napari_viewer = viewer
            viewer.add_image(np.zeros((50,16,16)), scale=editor._layer_scale())
            editor._connect_napari_dimension_display()
            editor._connect_napari_time_axis()
            editor.cells = [ManualCell(name="working", frame=1, category="mature", **vars(cell(x=8., y=8., z=10.)))]
            editor._sequence_editable_cells_by_index[0] = [ManualCell(name="gt", frame=1, category="mature", **vars(cell(x=4., y=4., z=10.)))]
            editor._gt_annotation_visible = True
            viewer.dims.set_point(0, 10. * editor._layer_scale()[0])
            editor._sync_ellipsoid_slice_outlines()
            layer = viewer.layers["ellipsoid slice outlines"]
            self.assertEqual(len(layer.data), 2)
            self.assertEqual(len(layer._indices_view), 2)
            with patch("celluniverse_napari_app.editor.initial_state_tool.make_cell_slice_contour") as compute:
                editor._sync_ellipsoid_slice_outlines()
                compute.assert_not_called()
            before = layer.data[0].copy()
            viewer.dims.set_point(0, 11. * editor._layer_scale()[0])
            editor._sync_ellipsoid_slice_outlines()
            self.assertIs(viewer.layers[layer.name], layer)
            self.assertFalse(np.array_equal(before, layer.data[0]))
            editor._gt_annotation_visible = False
            editor._sync_ellipsoid_slice_outlines()
            self.assertEqual(len(layer.data), 1)
            viewer.dims.set_point(0, 30. * editor._layer_scale()[0])
            self.assertFalse(layer.visible)
            viewer.dims.set_point(0, 10. * editor._layer_scale()[0])
            viewer.dims.ndisplay = 3
            self.assertFalse(layer.visible)
            viewer.dims.ndisplay = 2
            self.assertTrue(layer.visible)
        finally:
            editor.napari_viewer = None
            fixture.tearDown()
