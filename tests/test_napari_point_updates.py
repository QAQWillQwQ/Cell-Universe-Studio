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
