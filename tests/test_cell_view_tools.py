from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import _redirect_napari_appdirs_to_tmp
_redirect_napari_appdirs_to_tmp()
from napari.components import ViewerModel

from celluniverse_napari_app.ui.cell_view_tools import CellViewTools


def cell(node, x=0, parent=""):
    return SimpleNamespace(source_node_id=node, source_parent_id=parent, lineage_root_id="root",
                           name=node, x=x, y=2, z=3, lineage_color_rgb=(0, 1, 0))


class CellViewToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.host = QtWidgets.QWidget()
        self.canvas_widget = QtWidgets.QWidget(self.host)
        self.host.show()
        self.host2 = QtWidgets.QWidget()
        self.host2.show()
        self.owner = SimpleNamespace()
        self.frames = {0: [cell("mother")], 1: [cell("daughter", 2, "mother")]}
        self.state = dict(frames=self.frames, current_frame=1, center_size=12,
                          source_key="a", identity_owner=self.owner)
        self.tools = CellViewTools(self.host, lambda: self.state)

    def tearDown(self):
        self.tools.close()
        self.host.close()
        self.host2.close()
        self.host.deleteLater()
        self.host2.deleteLater()
        self.app.processEvents()

    def test_shortcut_is_scoped_and_three_states_do_not_repeat(self):
        def event(kind=QtCore.QEvent.KeyPress, repeat=False):
            return QtGui.QKeyEvent(kind, QtCore.Qt.Key_P,
                QtCore.Qt.ControlModifier | QtCore.Qt.AltModifier, "", repeat)
        self.assertFalse(self.tools.eventFilter(self.host2, event()))
        self.assertEqual(self.tools.mode, 0)
        self.assertTrue(self.tools.eventFilter(self.canvas_widget, event(QtCore.QEvent.ShortcutOverride)))
        self.assertEqual(self.tools.mode, 0)
        for expected in (1, 2, 0):
            self.assertTrue(self.tools.eventFilter(self.canvas_widget, event()))
            self.assertEqual(self.tools.mode, expected)
            self.tools.eventFilter(self.canvas_widget, event(repeat=True))
            self.assertEqual(self.tools.mode, expected)
        self.tools.close()
        self.assertFalse(self.tools.eventFilter(self.canvas_widget, event()))

    def test_numbers_reuse_shared_identity_and_preserve_active_layer(self):
        viewer = ViewerModel(ndisplay=3)
        original = viewer.add_points([[3, 2, 2]], name="Editable centers")
        with patch.object(self.tools, "provider", wraps=self.tools.provider) as read_frames:
            self.tools.refresh(viewer)
            self.tools.refresh()
            read_frames.assert_not_called()
        self.assertIsNone(self.tools.numbers.layer)
        self.assertFalse(self.tools.numbers_button.isChecked())
        self.tools.numbers_button.click()
        identity = self.owner._cell_identity_index
        self.assertIs(viewer.layers.selection.active, original)
        self.assertEqual(list(self.tools.numbers.layer.text.values), ["1"])
        self.state["centers_visible"] = False
        self.tools.refresh()
        self.assertFalse(self.tools.numbers.layer.visible)
        self.assertIs(self.owner._cell_identity_index, identity)
        self.state["source_key"] = "new dataset"
        self.tools.refresh()
        self.assertIsNot(self.owner._cell_identity_index, identity)
        self.state["source_key"] = "a"
        self.tools.refresh()
        self.assertIs(self.owner._cell_identity_index, identity)

    def test_history_receives_current_frame_scale_selection_and_off(self):
        viewer = SimpleNamespace(window=SimpleNamespace(qt_viewer=SimpleNamespace(canvas="canvas")))
        self.state.update(scale=(7, 1, 1), selected_node_ids=["daughter"])
        with patch("celluniverse_napari_app.ui.cell_numbers.CellNumberOverlay"), patch(
            "celluniverse_napari_app.ui.cell_history.CellHistoryOverlay") as history:
            history.return_value.mode = 1
            history.return_value.status = "Movement trajectories"
            self.tools.refresh(viewer)
            history.assert_not_called()
            self.tools.cycle_history()
            history.assert_called_once_with(viewer, "canvas")
            history.return_value.update.assert_called_with(self.frames, 1,
                scale_zyx=(7, 1, 1), selected_node_ids=["daughter"], color_for_cell=None)
            self.tools.cycle_history()
            history.return_value.set_mode.assert_called_with(2)
            self.tools.cycle_history()
            history.return_value.set_mode.assert_called_with(0)

    def test_cancelled_review_keeps_dataset_and_existing_window(self):
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
        review = SimpleNamespace(_closed=False, pane_count=2, close=lambda: False, prepare_for_close=lambda: False)
        owner = self.host
        owner._synced_review_window = review
        owner._algorithm_source_allowed = lambda: True
        owner._confirm_workspace_replacement = lambda: True
        owner._resolve_pending_auto_result = lambda reason: True
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t001.tif"
            path.touch()
            self.assertFalse(InitialStateBuilder.load_tiff_paths(owner, [path]))
        self.assertIs(owner._synced_review_window, review)
        self.assertFalse(InitialStateBuilder.prepare_for_application_close(owner))
        owner.volume_paths = [Path("t001.tif")]
        owner._sequence_store = object()
        owner._stop_sequence_playback = lambda: None
        owner._store_sequence_editable_cells = lambda: None
        owner._gallery_result_source = None
        with patch("celluniverse_napari_app.editor.synced_review.SynchronizedReviewWindow") as create:
            InitialStateBuilder.open_synced_review(owner, 4)
            create.assert_not_called()
        self.assertIs(owner._synced_review_window, review)


if __name__ == "__main__":
    unittest.main()
