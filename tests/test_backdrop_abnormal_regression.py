import unittest
from unittest.mock import patch
import test_synced_workspace_parity as fixtures
import numpy as np
from qtpy import QtCore, QtWidgets
from celluniverse_napari_app.ui.visual_shell import AnimatedCellBackdrop


class BackdropAndMarkerTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedWorkspaceParityTests.setUpClass.__func__)
    setUp = fixtures.SyncedWorkspaceParityTests.setUp
    tearDown = fixtures.SyncedWorkspaceParityTests.tearDown
    _review_click = fixtures.SyncedWorkspaceParityTests._review_click
    _review_pointer = staticmethod(fixtures.SyncedWorkspaceParityTests._review_pointer)
    _review_projection = staticmethod(fixtures.SyncedWorkspaceParityTests._review_projection)

    def test_real_gif_has_first_frame_before_foreground_playback(self):
        backdrop = AnimatedCellBackdrop()
        try:
            with patch.object(QtWidgets.QApplication, 'applicationState', return_value=QtCore.Qt.ApplicationInactive):
                backdrop._activate_gif_fallback()
                self.assertFalse(backdrop._movie.currentPixmap().isNull())
                self.assertEqual(backdrop._movie.currentFrameNumber(), 0)
                backdrop.show()
                backdrop._synchronize_playback()
                self.assertFalse(backdrop._movie.currentPixmap().isNull())
        finally:
            backdrop.close()
            backdrop.deleteLater()

    def test_abnormal_question_replaces_disk_and_selection_border_but_stays_pickable(self):
        cell = self.owner.cells[0]
        cell.cell_labels = ('abnormal spheroid',)
        self.window = fixtures.SynchronizedReviewWindow(self.owner, 2)
        pane = self.window.panes[0]
        normal = pane.viewer.layers['manual cell centers']
        self.assertEqual(normal.face_color[0, 3], 0)
        self.assertEqual(normal.border_color[0, 3], 0)
        with patch.object(pane.editor._axis_handle_drag, 'project_controls',
                          side_effect=lambda: self._review_projection(pane.editor)):
            self._review_click(pane, 0)
            controls = pane.viewer.layers['selected 3D center and XYZ handles']
            self.assertEqual(self.window.selected_objects(), [(0, 0)])
            self.assertEqual(pane.editor.selected_index, 0)
            self.assertEqual(controls.face_color[0, 3], 0)
            self.assertEqual(controls.border_color[0, 3], 0)
            self.assertTrue(np.all(controls.face_color[1:, 3] > 0))
            self.assertTrue(pane.viewer.layers['Abnormal spheroid markers'].visible)
            self.assertTrue(pane._selection_layer.visible)
            self._review_click(pane, 0)
            self.assertEqual(controls.border_color[0, 3], 0)
            cell.x += 1
            pane.editor._refresh_control_layer_data(np.asarray(pane.editor._selected_control_points()[0]))
            np.testing.assert_allclose(pane.viewer.layers['Abnormal spheroid markers'].data[0],
                                       (cell.z, cell.y, cell.x))
            cell.cell_labels = ()
            pane.editor.update_napari_edit_layers()
            self.assertGreater(controls.face_color[0, 3], 0)
            self.assertGreater(controls.border_color[0, 3], 0)
            self.assertFalse(pane.viewer.layers['Abnormal spheroid markers'].visible)
