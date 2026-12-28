"""End-to-end Sync pane transitions with real Qt events and Napari layer models."""
from concurrent.futures import Future
import unittest
from unittest.mock import patch

from qtpy import QtCore, QtTest, QtWidgets

import test_synced_workspace_parity as fixtures
from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow


class LineageNavigationTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedWorkspaceParityTests.setUpClass.__func__)
    tearDown = fixtures.SyncedWorkspaceParityTests.tearDown

    def setUp(self):
        fixtures.SyncedWorkspaceParityTests.setUp(self)
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.window.show()
        self.app.processEvents()

    def test_main_editor_defers_tree_jump_and_drops_it_after_review_selection_changes(self):
        owner, review = self.owner, self.window
        owner._synced_review_window = review
        owner._sequence_editable_cells_by_index = dict(owner._working_cells_by_index)
        with patch.object(owner, "set_sequence_index", wraps=owner.set_sequence_index) as load:
            owner.show_lineage_record(2, 0)
            load.assert_not_called()
            self.assertEqual(owner.current_volume_index, 0)
            self.assertIsNotNone(owner._lineage_return_target)
            self.assertEqual(review.selected_objects(), [(2, 0)])
            review.clear_selection()
            self.assertTrue(review.close())
            self.assertIsNone(owner._lineage_return_target)

    def test_cached_tree_jump_blocks_input_without_restyling_outgoing_editors(self):
        window = self.window
        self.assertTrue(window.property("lineageReviewWindow"))
        window.annotation_mode.setChecked(False)
        left, right = window.panes
        button = QtWidgets.QPushButton(left.editor)
        other_window = QtWidgets.QPushButton()
        other_clicks = []
        other_window.clicked.connect(lambda: other_clicks.append(True))
        clicks = []
        button.clicked.connect(lambda: clicks.append(left.frame_index))
        with patch.object(left.editor, "_queue_render_diagnostics",
                          wraps=left.editor._queue_render_diagnostics) as diagnostics, \
                patch.object(left.editor, "setEnabled", wraps=left.editor.setEnabled) as enabled, \
                patch.object(window, "refresh_selection", wraps=window.refresh_selection) as refresh:
            window.show_lineage_record(2, 0)
            refresh.assert_called_once()
            self.assertTrue(window.annotation_mode.isChecked())
            self.assertFalse(left.image.visible or right.image.visible)
            QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
            QtTest.QTest.keyClick(button, QtCore.Qt.Key_Space)
            self.assertEqual(clicks, [])
            QtTest.QTest.keyClick(other_window, QtCore.Qt.Key_Space)
            self.assertEqual(other_clicks, [True])
            for _ in range(60):
                if not window._lineage_input.waiting:
                    break
                QtTest.QTest.qWait(10)
            self.assertNotIn((False,), [call.args for call in enabled.call_args_list])
            diagnostics.assert_any_call(f"lineage-jump-{window._generation}-frame-3")
        self.assertEqual(window.selected_objects(), [(2, 0)])
        self.assertTrue(left.image.visible and right.image.visible)
        self.assertIs(left.image.data, self.owner._sequence_store.peek(2))
        self.assertIs(right.image.data, self.owner._sequence_store.peek(3))
        QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
        self.assertEqual(clicks, [2])

    def test_superseded_decode_cannot_unlock_pending_pane_or_select_wrong_image(self):
        w = self.window
        left, right = w.panes
        store = self.owner._sequence_store
        with patch.object(store, "peek", return_value=None), \
                patch.object(w._executor, "submit", side_effect=lambda *args: Future()), \
                patch.object(w, "_prefetch_range"):
            w.show_lineage_record(2, 0)
            stale = w._generation
            w.show_lineage_record(3, 0)
            self.assertFalse(w._loaded(stale, 3, store.arrays[3], ""))
            self.assertEqual(set(w._lineage_input.waiting), {left.editor, right.editor})
            self.assertTrue(w._loaded(w._generation, 3, store.arrays[3], ""))
            self.assertEqual(set(w._lineage_input.waiting), {right.editor})
            self.assertTrue(left.image.visible)
            self.assertFalse(w._loaded(w._generation, 4, None, "read failed"))
            self.assertFalse(w._lineage_input.waiting)
            self.assertFalse(right.editor.isEnabled())
            self.assertFalse(right.image.visible)
        w.show_range(1)
        self.assertTrue(right.editor.isEnabled())
        self.assertIs(right.image.data, store.arrays[2])

    def test_blocked_jump_keeps_selection_and_original_mode(self):
        w = self.window
        w.annotation_mode.setChecked(False)
        w.select_cell(0, 0)
        with patch.object(w.panes[1].editor, "_resolve_pending_auto_result", return_value=False):
            with self.assertRaisesRegex(ValueError, "pending edits"):
                w.show_lineage_record(1, 0)
        self.assertFalse(w.annotation_mode.isChecked())
        self.assertEqual(w.selected_objects(), [(0, 0)])
        self.assertFalse(w._lineage_input.waiting)
        self.assertEqual([p._image_frame_index for p in w.panes], [0, 1])
