"""Regression coverage for geometry focus and chronological lineage picks."""

from itertools import permutations
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from qtpy import QtCore, QtGui, QtTest, QtWidgets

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
        guide.refresh()
        self.assertFalse(guide.completed)
        self.assertIn("press L", guide.message)
        QtTest.QTest.keyClick(window.panes[0].viewer_widget, QtCore.Qt.Key_L)
        guide.refresh()
        self.assertIn("lineage tree", guide.message)
        window.escape()
        self.assertTrue(guide.isHidden())
        self.assertFalse(guide.timer.isActive())

    def test_guide_button_closes_during_a_step_and_reopens_with_the_same_pick(self):
        window = self.window
        window.show()
        guide = window.link_guide
        window.guide_button.click()
        window.select_cell(4, 0)
        guide.refresh()
        message = guide.message
        self.assertIn("next frame", message)
        window.guide_button.click()
        self.assertTrue(guide.isHidden())
        self.assertFalse(guide.timer.isActive())
        self.assertEqual(window.selected_objects(), [(4, 0)])
        window.guide_button.click()
        self.assertTrue(guide.isVisible())
        self.assertTrue(guide.timer.isActive())
        self.assertEqual(guide.message, message)
        self.assertEqual(self.editor.calls, [])

    def test_guide_points_to_earlier_pane_when_later_cell_is_picked_first(self):
        window = self.window
        window.show()
        guide = window.link_guide
        window.guide_button.click()
        with patch.object(guide, "center_examples", return_value=[]) as centers:
            window.select_cell(5, 1)
            guide.refresh()
            self.assertIn("earlier frame", guide.message)
            self.assertIs(centers.call_args.args[0], window.panes[0])
            window.select_cell(4, 99)
            guide.refresh()
            self.assertIn("earlier frame", guide.message)
            self.assertEqual(window.selected_objects(), [(5, 1)])
            self.assertIs(centers.call_args.args[0], window.panes[0])
            window.select_cell(4, 0)
            guide.refresh()
            self.assertIn("press L", guide.message)
        self.assertFalse(guide.completed)

    def test_guide_caption_has_no_qt_backplate_and_fits_above_timeline(self):
        window = self.window
        window.show()
        self.app.processEvents()
        guide = window.link_guide
        bar = window.navigation_widget
        bar.setGeometry(bar.geometry().adjusted(0, -48, 0, 0))
        with patch.object(guide.caption, "_active", True), \
                patch.object(guide.caption, "update", return_value=True) as present_caption:
            window.guide_button.click()
            image = QtGui.QImage(guide.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
            image.fill(QtCore.Qt.transparent)
            guide.render(image, QtCore.QPoint(), QtGui.QRegion(), QtWidgets.QWidget.DrawChildren)
        bounds = present_caption.call_args.args[0]
        self.assertGreater(bounds.width(), 0)
        self.assertGreaterEqual(bounds.top(), 0)
        self.assertLess(bounds.bottom(), bar.geometry().top())
        self.assertEqual(image.pixelColor(bounds.center().toPoint()).alpha(), 0)

    def test_guide_caption_uses_solid_system_type_and_a_contrasting_edge(self):
        window = self.window
        window.show()
        guide = window.link_guide
        window.guide_button.click()
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.GeneralFont)
        font.setWeight(QtGui.QFont.DemiBold)
        font.setPixelSize(24)
        expected = QtGui.QPainterPath()
        expected.addText(0, 0, font, guide.message)
        actual = guide._caption_path
        actual_bounds, expected_bounds = actual.boundingRect(), expected.boundingRect()
        self.assertEqual(actual.elementCount(), expected.elementCount())
        self.assertGreaterEqual(actual_bounds.height(), expected_bounds.height())
        for i in range(actual.elementCount()):
            a, e = actual.elementAt(i), expected.elementAt(i)
            self.assertAlmostEqual((a.x - actual_bounds.left()) / actual_bounds.width(),
                                   (e.x - expected_bounds.left()) / expected_bounds.width(),
                                   delta=0.003)

        image = QtGui.QImage(guide.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
        image.fill(QtCore.Qt.transparent)
        guide.render(image, QtCore.QPoint(), QtGui.QRegion(), QtWidgets.QWidget.DrawChildren)
        bounds = guide._caption_rect.toAlignedRect()
        ink = [image.pixelColor(x, y) for y in range(bounds.top(), bounds.bottom() + 1)
               for x in range(bounds.left(), bounds.right() + 1)]
        self.assertGreater(sum(p.alpha() > 245 and p.lightness() > 240 for p in ink), 80)
        self.assertGreater(sum(p.alpha() > 200 and p.lightness() < 60 for p in ink), 80)

    def test_guide_keeps_rings_hidden_while_dragging_and_cancels_pending_resume_on_exit(self):
        window = self.window
        window.show()
        self.app.processEvents()
        guide = window.link_guide
        canvas = window.panes[1].viewer_widget
        target = QtCore.QRectF(180, 250, 56, 56)
        with patch.object(guide, "center_examples", return_value=[target]) as project:
            window.guide_button.click()
            self.assertEqual(guide.targets, [target])
            QtTest.QTest.mouseClick(canvas, QtCore.Qt.LeftButton, pos=QtCore.QPoint(70, 80))
            self.assertEqual(guide.targets, [target])
            project.reset_mock()
            QtTest.QTest.mousePress(canvas, QtCore.Qt.LeftButton, pos=QtCore.QPoint(70, 80))
            move = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(110, 100),
                                     QtCore.Qt.NoButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            self.app.sendEvent(canvas, move)
            self.assertEqual(guide.targets, [])
            window.panes[1].viewer.camera.angles = (31., 42., 53.)
            self.assertEqual(guide.targets, [])
            QtTest.QTest.qWait(235)
            project.assert_not_called()
            self.assertEqual(guide.targets, [])
            QtTest.QTest.mouseRelease(canvas, QtCore.Qt.LeftButton, pos=QtCore.QPoint(110, 100))
            self.assertEqual(guide.targets, [])
            window.guide_button.click()
            QtTest.QTest.qWait(235)
            project.assert_not_called()
            self.assertTrue(guide.isHidden())
            window.guide_button.click()
            self.assertEqual(guide.targets, [target])

            # A release outside the original pane can get lost. Moving back
            # over the other pane with no button down also ends the gesture.
            self.app.sendEvent(canvas, move)
            self.assertEqual(guide.targets, [])
            other = window.panes[0].viewer_widget
            hover = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(80, 90),
                                      QtCore.Qt.NoButton, QtCore.Qt.NoButton, QtCore.Qt.NoModifier)
            other.setMouseTracking(True)
            self.app.sendEvent(other, hover)
            QtTest.QTest.qWait(235)
            self.assertEqual(guide.targets, [target])

    def test_guide_rings_follow_projected_centers_and_only_suggest_compatible_cells(self):
        from vispy.visuals.transforms import STTransform

        window = self.window
        window.resize(1440, 880)
        window.show()
        self.app.processEvents()
        left, right = window.panes
        left.cells[1].cell_labels = right.cells[1].cell_labels = ("Abnormal Spheroid",)
        canvas = right.viewer_widget
        transform = STTransform(scale=(72, 1, 1), translate=(-144, 160, 0))
        node = Mock()
        node.get_transform.return_value = transform
        guide = window.link_guide
        with patch.object(canvas, "canvas", SimpleNamespace(native=canvas), create=True), \
                patch.object(canvas, "layer_to_visual", {right.centers: SimpleNamespace(node=node)}, create=True):
            origin = QtCore.QPointF(canvas.mapTo(window, QtCore.QPoint()))
            window.guide_button.click()
            window.select_cell(left.frame_index, 0)
            guide.refresh()
            node.get_transform.assert_called_with("visual", "canvas")
            self.assertEqual([ring.center() - origin for ring in guide.targets],
                             [QtCore.QPointF(72, 164), QtCore.QPointF(216, 164)])
            # Moving the OTHER pane affects this pane's synchronized camera.
            # Projection must wait until the latest pan/rotation has settled.
            node.get_transform.reset_mock()
            left.viewer.camera.angles = (31., 42., 53.)
            self.assertEqual(guide.targets, [])
            QtTest.QTest.qWait(95)
            right.viewer.camera.center = (7., 8., 9.)
            transform.translate = (-120, 180, 0)
            QtTest.QTest.qWait(90)
            guide.refresh()
            node.get_transform.assert_not_called()
            self.assertEqual(guide.targets, [])
            QtTest.QTest.qWait(230)
            self.assertEqual([ring.center() - origin for ring in guide.targets],
                             [QtCore.QPointF(96, 184), QtCore.QPointF(240, 184)])
            window.clear_selection()
            window.select_cell(left.frame_index, 1)
            guide.refresh()
            self.assertEqual([ring.center() - origin for ring in guide.targets],
                             [QtCore.QPointF(x, 184) for x in (96, 168, 240)])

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
