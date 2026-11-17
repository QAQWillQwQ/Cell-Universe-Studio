"""Live annotation refresh retains observations, view state and image textures."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

import test_synced_workspace_parity as fixtures
from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow, CameraSynchronizer


class SyncedLiveRefreshTests(TestCase):
    setUpClass = classmethod(fixtures.SyncedWorkspaceParityTests.setUpClass.__func__)
    setUp = fixtures.SyncedWorkspaceParityTests.setUp
    tearDown = fixtures.SyncedWorkspaceParityTests.tearDown

    def test_deletion_and_undo_keep_observation_picks_focus_and_camera(self):
        cells = self.owner._working_cells_by_index[1]
        cells.extend(deepcopy(cells[0]) for _ in range(2))
        for index, cell in enumerate(cells):
            cell.name = cell.source_node_id = f"child{index}"
            cell.source_csv_row = index
        self.window = SynchronizedReviewWindow(self.owner, 2)
        left, right = self.window.panes
        self.window.select_cell(0, 0)
        self.window.select_cell(1, 1)
        self.window.select_cell(1, 2)
        right.editor.focus_review_cell_for_edit(1)
        right.viewer.camera.angles = (12, 23, 34)
        before = [CameraSynchronizer.state(p.viewer) for p in self.window.panes]
        image_arrays = [p.image.data for p in self.window.panes]

        # Delete an unselected earlier row in place: both picks must move with
        # their actual observations, never with the old integer row positions.
        del cells[0]
        with patch.object(self.owner._sequence_store, "load") as load:
            self.window.refresh_from_model()
            load.assert_not_called()
        self.assertEqual(self.window.selected_objects(), [(0, 0), (1, 0), (1, 1)])
        self.assertEqual(right.editor.selected_cell.name, "child1")
        self.assertEqual(right.editor.selected_index, 0)
        self.assertTrue(self.window.link_button.isEnabled())

        # Undo may replace whole lists with copies. Preserve focus and reflect
        # the new geometry in the pane without changing TIFF or camera state.
        restored = deepcopy(cells)
        restored[0].x = 8
        self.owner._working_cells_by_index[1] = restored
        self.window.refresh_from_model()
        self.assertIs(right.cells, restored)
        self.assertEqual(right.editor.selected_cell.x, 8)
        self.assertEqual(self.window.selected_objects(), [(0, 0), (1, 0), (1, 1)])
        for pane, array, camera in zip(self.window.panes, image_arrays, before):
            self.assertIs(pane.image.data, array)
            self.assertEqual(CameraSynchronizer.state(pane.viewer), camera)

        # Removing the focused daughter drops exactly that observation.
        del restored[0]
        self.window.refresh_from_model()
        self.assertEqual(self.window.selected_objects(), [(0, 0), (1, 0)])
        self.assertEqual(right.editor.selected_index, -1)

    def test_live_drag_only_refreshes_affected_idle_panes(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        left, right = self.window.panes
        with patch.object(right.editor, "_review_geometry_drag_active", return_value=True), \
                patch.object(self.window, "_refresh_pane") as refresh:
            self.window.refresh_from_model(frames={1})
            refresh.assert_not_called()
            self.assertTrue(right.editor._review_shared_refresh_pending)
            self.window.refresh_from_model()
            refresh.assert_called_once_with(left)
        with patch.object(self.window, "_refresh_pane") as refresh:
            self.window.refresh_from_model(frames={1})
            refresh.assert_called_once_with(right)

    def test_pane_edit_and_release_notify_document_owner(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        pane = self.window.panes[0]
        with patch.object(self.owner, "_mark_initializer_dirty") as dirty:
            pane.editor._mark_initializer_dirty()
            dirty.assert_called_once_with(immediate=False, _source=pane.editor)
        with patch.object(self.owner, "_queue_annotation_views_refresh") as publish:
            self.window.queue_shared_refresh(source=pane.editor)
            publish.assert_called_once_with(source=pane.editor)
            publish.reset_mock()
            pane.editor._review_shared_refresh_pending = True
            pane.editor._flush_review_geometry_refresh()
            publish.assert_called_once_with(source=pane.editor)


class LineageLiveOriginTests(TestCase):
    setUpClass = classmethod(fixtures.SyncedWorkspaceParityTests.setUpClass.__func__)
    tearDown = fixtures.SyncedWorkspaceParityTests.tearDown

    def setUp(self):
        from celluniverse_napari_app.tracking.lineage_creator import LineageWorkspaceEditor
        # Exercise the actual specialized document owner with today's full
        # editing panes; the old _create_viewer stub only covered ReviewPane.
        with patch.object(fixtures, "InitialStateBuilder", LineageWorkspaceEditor):
            fixtures.SyncedWorkspaceParityTests.setUp(self)

    def test_lineage_document_preserves_pane_origin_for_dirty_and_saved(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.owner._synced_review_window = self.window
        pane = self.window.panes[1]
        pane.editor.focus_review_cell_for_edit(0)
        with patch.object(self.owner, "_queue_annotation_views_refresh",
                          wraps=self.owner._queue_annotation_views_refresh) as publish:
            pane.editor.nudge_selected(dx=2)
            publish.assert_called_with(source=pane.editor)
            self.app.processEvents()
            checkpoint = json.loads(self.owner._initializer_recovery_path().read_text())
            self.assertEqual(checkpoint["working_cells_by_index"]["1"][0]["x"], 8)
            self.owner._mark_initializer_saved(_source=pane.editor)
            publish.assert_called_with(source=pane.editor)
