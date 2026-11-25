"""Regression coverage for geometry focus and chronological lineage picks."""

from itertools import permutations
import unittest
from unittest.mock import patch

from qtpy import QtWidgets

from test_synced_review import editor_fixture, stub_renderer
from celluniverse_napari_app.editor.synced_review import (
    SynchronizedReviewWindow, _lineage_pick_state,
)


class SyncedSelectionOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.factory = patch("celluniverse_napari_app.editor.synced_review._create_viewer", stub_renderer)
        self.factory.start()
        self.editor = editor_fixture(8)
        self.window = SynchronizedReviewWindow(self.editor, 2)
        self.window.show_range(4)

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.factory.stop()

    def test_guide_follows_real_picks_and_requires_a_successful_link(self):
        window = self.window
        window.show()
        window.guide_button.click()
        guide = window.link_guide
        self.assertTrue(guide.isVisible())
        self.assertIn("earlier frame", guide.message)
        window.select_cell(4, 0)
        guide.refresh()
        self.assertIn("next frame", guide.message)
        window.select_cell(5, 1)
        guide.refresh()
        self.assertIn("press L", guide.message)
        with patch.object(self.editor, "synced_review_link", return_value=False):
            window.link_button.click()
        self.assertFalse(guide.completed)
        window.link_button.click()
        guide.refresh()
        self.assertIn("lineage tree", guide.message)
        window.escape()
        self.assertTrue(guide.isHidden())
        self.assertFalse(guide.timer.isActive())

    def test_every_division_pick_order_keeps_all_highlights_until_explicit_link(self):
        window = self.window
        picks = ((4, 0), (5, 1), (5, 2))
        for order in permutations(picks):
            with self.subTest(order=order):
                window.clear_selection()
                self.editor.calls.clear()
                for number, pick in enumerate(order):
                    window.select_cell(*pick)
                    self.assertEqual(set(window.selected_objects()), set(order[:number + 1]))
                    self.assertEqual(self.editor.calls, [])
                self.assertEqual(window.mother, (4, 0))
                self.assertEqual(set(window.children), {(5, 1), (5, 2)})
                self.assertTrue(window.link_button.isEnabled())
                self.assertEqual(window.selection_roles(4, [0]), ["Mother"])
                self.assertTrue(all(role.startswith("Child") for role in window.selection_roles(5, [1, 2])))
                self.assertEqual([len(pane.viewer.layers["Selection"].data) for pane in window.panes], [1, 2])
                window.link_selected()
                self.assertEqual(self.editor.calls[0][0], "link")
                self.assertEqual(self.editor.calls[0][1][:3], (4, 0, 5))
                self.assertEqual(set(self.editor.calls[0][1][3]), {1, 2})
                self.assertEqual(window.selected_objects(), [])

    def test_provisional_daughters_have_neutral_roles_and_guard_biological_actions(self):
        window = self.window
        for pick in ((5, 1), (5, 2)):
            window.select_cell(*pick)
        self.assertEqual(window.selection_roles(5, [1, 2]), ["Selected", "Selected"])
        self.assertFalse(window.link_button.isEnabled())
        self.assertIsNone(window._selected_link())
        with patch.object(QtWidgets.QMessageBox, "question") as question:
            window.link_selected()
            window.repair_earlier_division()
            window.detach_selected()
        question.assert_not_called()
        self.assertEqual(self.editor.calls, [])
        window.select_cell(4, 0)
        self.assertEqual(window._selected_link(), (4, 0, 5, [1, 2]))

    def test_removing_mother_keeps_both_daughters_and_undo_restores_roles(self):
        window = self.window
        for pick in ((5, 1), (5, 2), (4, 0)):
            window.select_cell(*pick)
        window.select_cell(4, 0, remove=True)
        self.assertEqual(window.selected_objects(), [(5, 1), (5, 2)])
        self.assertEqual(window.selection_roles(5, [1, 2]), ["Selected", "Selected"])
        self.assertFalse(window.link_button.isEnabled())
        window.undo_link()
        self.assertEqual(window._selected_link(), (4, 0, 5, [1, 2]))
        window.select_cell(4, 0, remove=True)
        window.select_cell(5, 1, remove=True)
        self.assertEqual(window.selected_objects(), [(5, 2)])
        window.select_cell(4, 2)
        self.assertEqual(window._selected_link(), (4, 2, 5, [2]))
        self.assertEqual(self.editor.calls, [])

    def test_new_mother_retains_daughters_and_repeated_focus_does_not_change_history(self):
        window = self.window
        for pick in ((4, 0), (5, 1), (5, 2)):
            window.select_cell(*pick)
        window.select_cell(4, 2)
        self.assertEqual(window._selected_link(), (4, 2, 5, [1, 2]))
        history = list(window._selection_history)
        for pick in ((5, 2), (4, 2), (5, 1), (5, 2)):
            window.select_cell(*pick)
        window.select_cell(4, 1, remove=True)
        self.assertEqual(window._selection_history, history)
        self.assertEqual(window._selected_link(), (4, 2, 5, [1, 2]))
        window.undo_link()
        self.assertEqual(window._selected_link(), (4, 0, 5, [1, 2]))
        window.select_cell(5, 1, remove=True)
        self.assertEqual(window._selected_link(), (4, 0, 5, [2]))

    def test_rejections_keep_existing_picks_and_log_reason_and_state(self):
        window = self.window
        for pick in ((4, 0), (5, 1), (5, 2)):
            window.select_cell(*pick)
        before = window.selected_objects()
        history = list(window._selection_history)
        for pick, reason in (((6, 0), "nonadjacent_frames"),
                             ((3, 1), "nonadjacent_frames"),
                             ((5, 0), "too_many_children"),
                             ((5, 99), "cell_unavailable")):
            with self.subTest(reason=reason), patch("celluniverse_napari_app.editor.synced_review.record_event") as events:
                window.select_cell(*pick)
                logs = [call.kwargs for call in events.call_args_list if call.args == ("sync_review_pick",)]
                self.assertEqual(logs[-1]["reason"], reason)
                self.assertFalse(logs[-1]["accepted"])
                self.assertEqual(logs[-1]["before"], logs[-1]["after"])
                self.assertEqual(window.selected_objects(), before)
                self.assertEqual(window._selection_history, history)
                self.assertTrue(window.link_button.isEnabled())

    def test_same_frame_pair_rejects_third_pick_and_two_mothers_without_discarding(self):
        window = self.window
        window.select_cell(4, 0)
        window.select_cell(4, 1)
        for pick in ((4, 2), (5, 1)):
            window.select_cell(*pick)
            self.assertEqual(window.selected_objects(), [(4, 0), (4, 1)])
            self.assertFalse(window.link_button.isEnabled())
        window.select_cell(4, 0, remove=True)
        window.select_cell(5, 1)
        self.assertEqual(window._selected_link(), (4, 1, 5, [1]))
        window.undo_link()
        window.undo_link()
        self.assertEqual(window.selected_objects(), [(4, 0), (4, 1)])
        self.assertIsNone(window._selected_link())

    def test_annotation_mode_keeps_batch_toggle_and_undo_behavior(self):
        window = self.window
        window.annotation_mode.setChecked(True)
        picks = [(5, 1), (5, 2), (4, 0), (6, 2)]
        for pick in picks:
            window.select_cell(*pick)
        self.assertEqual(window.selected_objects(), picks)
        self.assertFalse(window.link_button.isEnabled())
        window.select_cell(6, 2)
        self.assertTrue(window.link_button.isEnabled())
        window.undo_link()
        self.assertEqual(window.selected_objects(), picks)
        self.assertFalse(window.link_button.isEnabled())

    def test_sparse_sequence_order_uses_tiff_order_and_retains_survivors(self):
        state = (None, [])
        sequence = [7, 2, 9]
        for item in ((2, 1), (2, 2), (7, 0)):
            state, reason = _lineage_pick_state(*state, item, sequence)
            self.assertEqual(reason, "picked")
        self.assertEqual(state, ((7, 0), [(2, 1), (2, 2)]))
        state, reason = _lineage_pick_state(*state, (7, 0), sequence, remove=True)
        self.assertEqual(reason, "removed")
        self.assertEqual(state, ((2, 1), [(2, 2)]))


if __name__ == "__main__":
    unittest.main()
