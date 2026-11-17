"""Regression for Pos1 f12 -> f13 -> f14: two labels, hidden, one label."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
from celluniverse_napari_app.annotations.annotation_metadata import sync_abnormal_markers
from napari.components import ViewerModel
from napari._vispy.layers.points import VispyPointsLayer
import numpy as np
from qtpy import QtWidgets


class PointUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.viewer = ViewerModel(ndisplay=3)
        self.visuals = []
        self.gl_query = patch("napari._vispy.layers.base.get_max_texture_sizes", return_value=(16384, 2048))
        self.gl_query.start()

    def tearDown(self):
        for visual in self.visuals:
            visual.close()
        self.viewer.layers.clear()
        self.gl_query.stop()

    @staticmethod
    def cells(count):
        return [SimpleNamespace(z=3.+i, y=4.+i, x=5.+i,
                cell_labels=("Abnormal Spheroid",), object_category="") for i in range(count)]

    def attach(self, layer):
        visual = VispyPointsLayer(layer)
        self.visuals.append(visual)
        return visual

    def test_abnormal_text_survives_hidden_shrink_grow_and_empty_frames(self):
        scale = (.65, .1625, .1625)
        sync_abnormal_markers(self.viewer, self.cells(2), scale)
        layer = self.viewer.layers["Abnormal spheroid markers"]
        visual = self.attach(layer)
        for count in (0, 1, 0, 4, 1, 0, 2):
            sync_abnormal_markers(self.viewer, self.cells(count), scale)
            self.assertEqual(layer.visible, bool(count))
            if count:
                np.testing.assert_array_equal(layer._indices_view, np.arange(count))
                self.assertEqual(list(layer._view_text), ["?"] * count)
                self.assertEqual(len(layer._view_data), count)
                visual._on_data_change()
                visual._update_text()

    def test_hidden_manual_centers_change_count_without_old_color_indices(self):
        from celluniverse_napari_app.ui.napari_updates import update_points
        layer = self.viewer.add_points(np.ones((5, 3)), face_color=["red"]*5,
            properties={"name": list("abcde")}, text="{name}")
        visual = self.attach(layer)
        for count in (1, 8, 2):
            layer.visible = False
            update_points(layer, np.ones((count, 3)), face_color=["cyan"]*count,
                          size=np.arange(count)+4, properties={"name": [str(i) for i in range(count)]})
            self.assertEqual(len(layer._view_face_color), count)
            self.assertEqual(len(layer._view_size), count)
            self.assertEqual(len(layer._view_text), count)
            layer.visible = True
            visual._on_data_change()

    def test_atomic_point_updates_slice_once_after_all_attributes(self):
        from celluniverse_napari_app.ui.napari_updates import update_points
        layer = self.viewer.add_points(np.ones((5, 3)), face_color=["red"] * 5,
            properties={"name": list("abcde")}, text="{name}")
        self.attach(layer)
        for visible, count in ((True, 3), (False, 8), (True, 2)):
            layer.visible = visible
            with patch.object(layer, "set_view_slice", wraps=layer.set_view_slice) as sliced:
                update_points(layer, np.full((count, 3), 2.), size=np.arange(count) + 4,
                    face_color=["cyan"] * count,
                    properties={"name": [str(i) for i in range(count)]})
            self.assertEqual(sliced.call_count, 1, "Publish only the completed point state")
            self.assertEqual(list(layer._view_text), [str(i) for i in range(count)])
            np.testing.assert_array_equal(layer._view_size, np.arange(count) + 4)
            np.testing.assert_array_equal(layer._view_data, np.full((count, 3), 2.))

    def test_control_motion_publishes_once_without_rescanning_viewer_layers(self):
        layer = self.viewer.add_points(np.zeros((7, 3)),
            name="selected 3D center and XYZ handles")
        self.attach(layer)
        layer.selected_data = {0}
        editor = SimpleNamespace(napari_viewer=self.viewer, _syncing_napari=False)
        data_events = []
        publications = []
        layer.events.data.connect(lambda event: data_events.append(event))
        layer.events.set_data.connect(lambda event: publications.append(event))
        positions = np.arange(21, dtype=np.float32).reshape((7, 3))
        InitialStateBuilder._refresh_control_layer_data(editor, positions)
        self.assertEqual(len(data_events), 0, "Do not notify all viewer layers during a handle move")
        self.assertEqual(len(publications), 1)
        np.testing.assert_array_equal(layer._view_data, positions)
        self.assertEqual(layer.selected_data, {0})
        self.assertFalse(editor._syncing_napari)
        InitialStateBuilder._refresh_control_layer_data(editor, positions)
        self.assertEqual(len(publications), 1, "Unchanged coordinates must not republish")

    def test_drag_diagnostics_sample_counts_and_timings_without_per_move_writes(self):
        from celluniverse_napari_app.ui import napari_updates
        layer = self.viewer.add_points(np.ones((2, 3)))
        with patch.object(napari_updates, "perf_counter",
                          side_effect=(100., 100.01, 100.1, 100.11, 102.2, 102.21)), \
             patch.object(napari_updates, "record_event") as logged:
            for count in (3, 4, 5):
                napari_updates.update_points(layer, np.ones((count, 3)))
        self.assertEqual([call.args[0] for call in logged.call_args_list],
                         ["points_update_begin", "points_update_complete"] * 2)
        summaries = [call.kwargs for call in logged.call_args_list
                     if call.args[0] == "points_update_complete"]
        self.assertEqual([record["summary"]["calls"] for record in summaries], [1, 2])
        self.assertEqual((summaries[-1]["old_count"], summaries[-1]["new_count"]), (4, 5))
        self.assertAlmostEqual(summaries[-1]["summary"]["total_ms"], 20.)
        self.assertEqual(len(layer._view_data), 5)

    def test_failed_point_updates_always_keep_error_diagnostics(self):
        from celluniverse_napari_app.ui import napari_updates
        layer = self.viewer.add_points(np.ones((3, 3)))
        with patch.object(napari_updates, "record_exception") as errors:
            for _ in range(2):
                with self.assertRaises(ValueError):
                    napari_updates.update_points(layer, np.ones((3, 3)), size=np.ones(2))
        self.assertEqual(errors.call_count, 2)
        self.assertTrue(all("Size is not compatible" in call.args[1] for call in errors.call_args_list))

    def test_user_hiding_markers_does_not_leave_a_stale_slice_when_enabled(self):
        scale = (1., 1., 1.)
        sync_abnormal_markers(self.viewer, self.cells(3), scale)
        layer = self.viewer.layers["Abnormal spheroid markers"]
        self.attach(layer)
        sync_abnormal_markers(self.viewer, self.cells(1), scale, visible=False)
        self.assertFalse(layer.visible)
        sync_abnormal_markers(self.viewer, self.cells(1), scale, visible=True)
        self.assertEqual(list(layer._view_text), ["?"])
        self.assertEqual(len(layer._view_data), 1)


if __name__ == "__main__":
    unittest.main()
