"""Selection and display controls must not change ellipsoid contour topology."""
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
import numpy as np
from qtpy import QtCore, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, ManualCell
from napari.components import ViewerModel


class EllipsoidLineWidthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get('CELL_GENESIS_TEST_ROOT'))
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {'CELL_GENESIS_RECOVERY_DIR': str(self.root / 'recovery')})
        self.env.start()
        self.settings = QtCore.QSettings(str(self.root / 'ui.ini'), QtCore.QSettings.IniFormat)
        self.editor = InitialStateBuilder(settings=self.settings)
        self.editor._recovery_prompt_handled = True
        self.editor.napari_viewer = ViewerModel(ndisplay=3)
        self.editor.volume = np.zeros((16, 32, 32), dtype=np.uint8)
        self.editor.cells = [ManualCell('A', 1, 'mature', 12, 13, 4, 5, 4, 2),
                             ManualCell('B', 1, 'mature', 22, 23, 4, 5, 4, 2)]
        self.editor.selected_index = -1
        self.editor._layer_scale = lambda: (.65, .1625, .1625)

    def tearDown(self):
        self.editor.napari_viewer._layer_slicer.shutdown()
        self.editor._close_approved = True
        self.editor.close()
        self.editor.deleteLater()
        self.app.processEvents()
        self.env.stop()
        self.temp.cleanup()

    def test_selection_and_drag_keep_three_identical_contours(self):
        e = self.editor
        scale = e._layer_scale()
        original = [asdict(c) for c in e.cells]
        e._sync_background_ring_layer(scale, force=True)
        background = e.napari_viewer.layers['manual ellipsoid rings']
        expected = tuple(p.copy() for p in background._studio_contour_paths[:3])
        e.selected_index = 0
        e._sync_background_ring_layer(scale, force=True)
        self.assertEqual(e._background_ring_layer_cells['manual ellipsoid rings'], ['B'] * 3)
        e._sync_selected_ring_layer(scale)
        selected = e.napari_viewer.layers['selected ellipsoid rings']
        self.assertEqual(len(selected._studio_contour_paths), 3)
        for first, second in zip(expected, selected._studio_contour_paths):
            np.testing.assert_array_equal(first, second)
        mesh = selected.data[0].copy()
        e._refresh_selected_ellipsoid_feedback(fast=True)
        np.testing.assert_array_equal(selected.data[0], mesh)
        self.assertEqual([asdict(c) for c in e.cells], original)

    def test_width_changes_every_live_batch_without_mutating_cells_and_can_be_default(self):
        e = self.editor
        e.selected_index = 0
        scale = e._layer_scale()
        e._sync_background_ring_layer(scale, force=True)
        e._sync_selected_ring_layer(scale)
        e._sync_selected_axis_layer(scale)
        original = [asdict(c) for c in e.cells]
        layers = list(e.napari_viewer.layers)
        meshes = {layer.name: layer._studio_contour_geometry for layer in layers}
        e.ellipsoid_line_width_slider.setValue(45, emit=True)
        self.assertEqual(e._ellipsoid_line_width_value(), .45)
        for layer in layers:
            centers, offsets, faces, rgba = meshes[layer.name]
            self.assertIs(layer._studio_contour_geometry, meshes[layer.name])
            np.testing.assert_allclose(layer.data[0], centers + offsets * (.45 * .1625 / 2))
            np.testing.assert_array_equal(layer.data[1], faces)
            np.testing.assert_allclose(layer.vertex_colors, rgba)
        self.assertEqual([asdict(c) for c in e.cells], original)
        menu = e._display_value_default_menu(e.ellipsoid_line_width_slider, 'shell_width')
        menu.actions()[0].trigger()
        menu.deleteLater()
        self.assertAlmostEqual(e._saved_display_default_value('shell_width'), .45)
        self.assertFalse(e._manual_cell_edits_pending)

    def test_calibration_refresh_preserves_round_cross_sections(self):
        e = self.editor
        e._sync_background_ring_layer(e._layer_scale(), force=True)
        scale = (3., 1., .5)
        e._sync_background_ring_layer(scale, force=False)
        layer = e.napari_viewer.layers['manual ellipsoid rings']
        _centers, offsets, _faces, _colors = layer._studio_contour_geometry
        np.testing.assert_allclose(np.linalg.norm(offsets * scale, axis=1), 1., atol=1e-6)

    def test_main_surface_callbacks_resize_colors_together(self):
        from napari._vispy.layers.surface import VispySurfaceLayer
        e = self.editor
        e._sync_background_ring_layer(e._layer_scale(), force=True)
        layer = e.napari_viewer.layers['manual ellipsoid rings']
        with patch('napari._vispy.layers.base.get_max_texture_sizes', return_value=(16384, 2048)):
            visual = VispySurfaceLayer(layer)
            try:
                for count in (1, 2):
                    e.cells = e.cells[:count] if count == 1 else e.cells + [ManualCell('B', 1, 'mature', 22, 23, 4, 5, 4, 2)]
                    e._mark_background_rings_dirty()
                    e._sync_background_ring_layer(e._layer_scale(), force=True)
                    self.assertEqual(len(layer._view_vertex_colors), len(layer.data[0]))
                    e.ellipsoid_line_width_slider.setValue(25, emit=True)
                    self.assertEqual(len(layer._view_vertex_colors), len(layer.data[0]))
            finally:
                visual.close()

    def test_shared_width_updates_all_sync_panes_in_both_directions(self):
        from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow
        from test_synced_review import editor_fixture, stub_renderer
        e = self.editor
        fixture = editor_fixture()
        fixture._ellipsoid_line_width_value = e._ellipsoid_line_width_value
        fixture.set_ellipsoid_line_width = e.set_ellipsoid_line_width
        with patch('celluniverse_napari_app.editor.synced_review._create_viewer', stub_renderer):
            window = SynchronizedReviewWindow(fixture, 2)
        e._synced_review_window = window
        try:
            e.ellipsoid_line_width_slider.setValue(32, emit=True)
            for pane in window.panes:
                self.assertAlmostEqual(pane.display_controls['Shell width'][1].value(), .32)
            window.panes[0].display_controls['Shell width'][1].setValue(.62)
            self.assertEqual(e._ellipsoid_line_width_value(), .62)
            self.assertAlmostEqual(window.panes[1]._shell_width, .62)
        finally:
            e._synced_review_window = None
            window.close()
