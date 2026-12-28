from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, ManualCell
from celluniverse_napari_app.editor.initial_state_tool import _redirect_napari_appdirs_to_tmp
_redirect_napari_appdirs_to_tmp()
from napari.components import ViewerModel
from vispy.scene import Node
from celluniverse_napari_app.editor.synced_review import EditorReviewPane, SynchronizedReviewWindow


class ModelViewer(ViewerModel):
    """Actual layer/camera model with a Qt host; no unavailable GL context."""
    def __init__(self, **kwargs):
        super().__init__(ndisplay=kwargs.get("ndisplay", 3))
        widget = QtWidgets.QWidget()
        widget.dims = QtWidgets.QWidget(widget)
        widget.canvas = SimpleNamespace(native=QtWidgets.QWidget(widget),
            view=SimpleNamespace(scene=Node()), update=lambda: None)
        object.__setattr__(self, "_test_window", SimpleNamespace(_qt_window=widget, qt_viewer=widget))

    @property
    def window(self):
        return self._test_window

    def close(self):
        self._layer_slicer.shutdown()
        self.layers.clear()
        self.window._qt_window.close()


class MemoryStore:
    preview_enabled = False
    shape = (8, 12, 14)
    dtype = np.dtype("uint8")

    def __init__(self):
        self.arrays = [np.full(self.shape, index + 1, dtype=self.dtype) for index in range(5)]

    def peek(self, index):
        return self.arrays[index]

    load = peek

    def set_idle(self, *args):
        pass


class SyncedWorkspaceParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")})
        self.env.start()
        self.viewer_factory = patch("napari.Viewer", ModelViewer)
        self.viewer_factory.start()
        owner_class = InitialStateBuilder
        if self._testMethodName == "test_four_panes_use_full_controls_and_one_camera_group":
            from celluniverse_napari_app.tracking.lineage_creator import LineageWorkspaceEditor
            owner_class = LineageWorkspaceEditor
        self.owner = owner_class(settings=QtCore.QSettings(str(self.root / "ui.ini"), QtCore.QSettings.IniFormat))
        self.owner._recovery_prompt_handled = True
        self.owner.volume_paths = [self.root / f"t{index + 1:03}.tif" for index in range(5)]
        self.owner._sequence_store = MemoryStore()
        self.owner._sequence_shape = MemoryStore.shape
        self.owner.volume = self.owner._sequence_store.peek(0)
        self.owner.volume_path = self.owner.volume_paths[0]
        self.owner._volume_contrast_limits = (0., 10.)
        self.owner._working_cells_by_index = {
            frame: [ManualCell(f"c{frame}", frame + 1, "mature", 6, 5, 3, a=2, b=2, c=1, finalized=True)]
            for frame in range(5)}
        self.owner.cells = self.owner._working_cells_by_index[0]
        self.window = None

    def tearDown(self):
        if self.window is not None:
            self.window.close()
            self.window.deleteLater()
        self.owner._close_approved = True
        self.owner.close()
        self.owner.deleteLater()
        self.app.processEvents()
        self.env.stop()
        self.viewer_factory.stop()
        self.temp.cleanup()

    def test_sync_uses_the_owner_display_ratio_for_images_annotations_and_focus(self):
        # The 488_1 CSV has a relative display ratio as well as the TIFF's
        # separate physical spacing. A camera center is only valid in one of them.
        self.owner.voxel_x.setValue(.1625)
        self.owner.voxel_y.setValue(.1625)
        self.owner.voxel_z.setValue(.65)
        self.owner._relative_voxel_xyz = (1., 1., 6.46)
        self.owner._voxel_scale_origin = "relative"
        scale = np.array(self.owner._layer_scale())
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.window.show_lineage_record(0, 0)
        cell = self.owner._working_cells_by_index[0][0]
        focus = scale * [cell.z, cell.y, cell.x]
        for pane in self.window.panes:
            np.testing.assert_allclose(pane.image.scale, scale)
            np.testing.assert_allclose(pane.editor._layer_scale(), scale)
            np.testing.assert_allclose(pane.viewer.camera.center, focus)
            np.testing.assert_allclose(pane.editor._napari_volume_world_center(),
                                       (np.array(MemoryStore.shape) - 1) * scale / 2)
        self.owner.voxel_ratio_edit.setText("1:1:4")
        self.owner._apply_voxel_ratio()
        for pane in self.window.panes:
            np.testing.assert_allclose(pane.image.scale, (4., 1., 1.))
            np.testing.assert_allclose(pane.centers.scale, pane.image.scale)
        self.window.panes[1].editor._confirm_voxel_sizes()
        for pane in self.window.panes:
            np.testing.assert_allclose(pane.image.scale, (.65, .1625, .1625))
        self.assertIsNone(self.owner._relative_voxel_xyz)

    def test_tree_record_navigation_highlights_last_frame_in_two_and_four_views(self):
        for count in (2, 4):
            self.window = SynchronizedReviewWindow(self.owner, count)
            self.window.show_lineage_record(4, 0)
            self.assertEqual(self.window.annotation_selection, [(4, 0)])
            pane = next(p for p in self.window.panes if p.frame_index == 4)
            self.assertTrue(pane._selection_layer.visible)
            self.assertEqual(self.window.selected_objects(), [(4, 0)])
            self.window.close()
            self.window.deleteLater()
            self.app.processEvents()
            self.window = None

    def test_paste_template_between_panes(self):
        for count in (2, 4):
            self.window = SynchronizedReviewWindow(self.owner, count)
            left, right = self.window.panes[0].editor, self.window.panes[-1].editor
            left.focus_review_cell_for_edit(0)
            self.assertTrue(left.copy_selected_cell())
            right._last_world_click_position = (2., 4., 5.)
            previous = len(right.cells)
            self.assertTrue(right.paste_copied_cell_at_last_click())
            self.assertEqual(len(right.cells), previous + 1)
            self.assertEqual(right.cells[-1].a, left.cells[0].a)
            self.assertEqual(right.cells[-1].frame, right.frame_spin.value())
            self.assertEqual(len(left.cells), 1)
            right.undo_last_lineage_repair()
            self.assertEqual(len(self.owner._working_cells_by_index[right.current_volume_index]), previous)
            self.window.close()
            self.window.deleteLater()
            self.app.processEvents()
            self.window = None

    def test_complete_controls_share_edits_and_keep_display_independent(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        left, right = self.window.panes
        self.assertTrue(self.window.move_mode.isHidden())
        self.assertNotIn("}QLabel {", self.window.styleSheet())
        self.assertIsNone(getattr(left.editor, "_segmentation_gt_source", None))
        self.assertIsInstance(left, EditorReviewPane)
        for pane in self.window.panes:
            self.assertNotIn("Display error", pane.label.text())
            for name in ("voxel_display_panel", "dataset_display_panel", "control_panel",
                         "workspace_camera_button", "workspace_overlay_button", "diagnostic_mode_button",
                         "workspace_napari_tools_button", "workspace_fullscreen_button",
                         "dimension_mode_button", "sequence_controls", "auto_detect_button"):
                self.assertIsNotNone(getattr(pane.editor, name), name)
            self.assertIs(pane.cells, self.owner._working_cells_by_index[pane.frame_index])
            self.assertIs(pane.image.data, self.owner._sequence_store.peek(pane.frame_index))
            self.assertFalse(pane.editor._control_panel_visible)
        left.editor.ellipsoid_opacity.setValue(.63)
        left.editor.center_point_size.setValue(6)
        self.assertNotEqual(right.editor.ellipsoid_opacity.value(), .63)
        self.assertEqual(left.editor.center_point_size.value(), 6)
        with patch.object(self.owner, "_mark_initializer_dirty") as dirty:
            left.editor.focus_review_cell_for_edit(0)
            left.editor.nudge_selected(dx=1)
            self.assertEqual(self.owner.cells[0].x, 7)
            dirty.assert_called()
        # Undo from another pane can replace the owner's current list.
        right.editor.undo_last_lineage_repair()
        self.assertIs(self.owner.cells, self.owner._working_cells_by_index[0])
        self.owner._store_sequence_editable_cells()
        self.assertTrue(self.owner._flush_initializer_recovery_draft(force=True))
        recovery = json.loads(self.owner._initializer_recovery_path().read_text())
        self.assertEqual(recovery["working_cells_by_index"]["0"][0]["x"], 6)
        self.assertEqual(recovery["cells"][0]["x"], 6)
        self.window.refresh_cells()
        self.assertEqual(self.owner._working_cells_by_index[0][0].x, 6)
        self.assertIs(left.cells, self.owner._working_cells_by_index[0])
        self.assertFalse(left.editor._belongs_to_initializer(right.editor.center_point_size_slider))
        self.assertTrue(left.editor._belongs_to_initializer(left.editor.center_point_size_slider))
        left.editor.set_interaction_mode("view")
        self.window.annotation_mode.setChecked(True)
        left.editor.select_cell(0)
        right.editor.select_cell(0)
        self.assertEqual(self.window.selected_objects(), [(0, 0), (1, 0)])
        # A second click on the same center must still toggle its batch pick.
        left.editor.select_cell(0)
        self.assertEqual(self.window.selected_objects(), [(1, 0)])
        left.editor.select_cell(0)
        with patch.object(right.editor, "_diagnostic_cell_under_cursor", return_value=(0, None)), \
                patch.object(QtWidgets.QMenu, "exec_", return_value=None) as menu:
            right.editor._cell_label_context_menu(QtCore.QPoint())
            menu.assert_called_once()
        self.assertEqual(set(self.window.selected_objects()), {(0, 0), (1, 0)})
        self.window.seek_from_pane(right, 3)
        self.window.show_range(self.window.timeline.value())
        self.assertEqual([pane.frame_index for pane in self.window.panes], [2, 3])
        self.assertEqual(left.editor.ellipsoid_opacity.value(), .63)
        self.assertTrue(right.editor.sequence_controls.isHidden())
        self.assertTrue(left.editor.sequence_controls.isHidden())
        self.assertTrue(right.editor.sequence_overlay_toggle.isHidden())
        right.editor.cell_view_tools.numbers_button.click()
        self.assertIsNotNone(right.editor.cell_view_tools.numbers.layer)
        for expected in (1, 2, 0):
            right.editor.cell_view_tools.cycle_history()
            self.assertEqual(right.editor.cell_view_tools.mode, expected)

    def test_mouse_picks_selected_centers_before_handles_and_links_working_division(self):
        import copy
        from celluniverse_napari_app.tracking.manual_lineage import initialize_roots
        frames = self.owner._working_cells_by_index
        for frame in range(1, 5):
            frames[frame] = [copy.deepcopy(frames[frame][0]), copy.deepcopy(frames[frame][0])]
            for i, cell in enumerate(frames[frame]):
                cell.name = cell.source_node_id = "daughter" + str(i)
                cell.x += i * 5
        frames[0][0].source_node_id = "mother"
        initialize_roots(frames)
        self.window = SynchronizedReviewWindow(self.owner, 2)
        left, right = self.window.panes
        self.window.annotation_mode.setChecked(False)
        event = SimpleNamespace(type="mouse_press", button=1)
        # Pending lineage picks coexist with focused geometry handles, and
        # stale native point selection must not change the accumulated picks.
        for pane, index in ((left, 0), (right, 0), (right, 1)):
            with patch.object(pane.editor, "_review_center_hit_index", return_value=index), \
                    patch.object(pane.editor, "_control_point_hit_index", return_value=0), \
                    patch.object(pane.editor, "_record_selected_cell_world_click"):
                pane.editor._napari_auto_mouse_gate(pane.viewer, event)
            # Vispy dispatches the native Points callback after the viewer press.
            # The points array has just changed: point 0 is now a different cell.
            from celluniverse_napari_app.editor.initial_state_tool import MANUAL_CENTER_LAYER_NAME
            if MANUAL_CENTER_LAYER_NAME in pane.viewer.layers:
                layer = pane.viewer.layers[MANUAL_CENTER_LAYER_NAME]
                before = list(self.window.selected_objects())
                layer.selected_data = set()
                layer.selected_data = {0}
                self.assertEqual(self.window.selected_objects(), before)
        self.assertEqual(self.window.selected_objects(), [(0, 0), (1, 0), (1, 1)])
        self.assertTrue(self.window.link_button.isEnabled())
        # Refocusing a daughter must keep both lineage picks. Explicit
        # Ctrl/Command-click removes one without affecting its sibling.
        with patch.object(right.editor, "_review_center_hit_index", return_value=1), \
                patch.object(right.editor, "_control_point_hit_index", return_value=0), \
                patch.object(right.editor, "_record_selected_cell_world_click"):
            right.editor._napari_auto_mouse_gate(right.viewer, event)
            self.assertEqual(self.window.children, [(1, 0), (1, 1)])
            event.modifiers = ("Control",)
            right.editor._napari_auto_mouse_gate(right.viewer, event)
            self.assertEqual(self.window.children, [(1, 0)])
            event.modifiers = ()
            right.editor._napari_auto_mouse_gate(right.viewer, event)
        self.window.link_selected()
        mother = frames[0][0]
        for frame in range(1, 5):
            for cell in frames[frame]:
                self.assertEqual(cell.lineage_root_id, mother.lineage_root_id)
                self.assertEqual(cell.lineage_color_rgb, mother.lineage_color_rgb)
        self.assertEqual({c.source_parent_id for c in frames[1]}, {mother.source_node_id})

    def test_pending_picks_undo_and_clear_leave_scientific_meshes_untouched(self):
        import copy
        frames = self.owner._working_cells_by_index
        frames[1].append(copy.deepcopy(frames[1][0]))
        frames[1][1].name = frames[1][1].source_node_id = "second daughter"
        frames[1][1].x += 5
        for count in (2, 4):
            with self.subTest(panes=count):
                self.window = SynchronizedReviewWindow(self.owner, count)
                self.window.annotation_mode.setChecked(False)
                snapshots = [[(layer, layer.data[0], layer.data[1])
                              for layer in pane.viewer.layers
                              if hasattr(layer, "_studio_contour_geometry")]
                             for pane in self.window.panes]
                self.assertTrue(all(snapshots))
                with ExitStack() as stack:
                    updates = []
                    for pane in self.window.panes:
                        updates.extend((
                            stack.enter_context(patch.object(pane, "set_cells", wraps=pane.set_cells)),
                            stack.enter_context(patch.object(pane.editor, "_sync_napari_cells", wraps=pane.editor._sync_napari_cells)),
                            stack.enter_context(patch.object(pane.editor, "_mark_background_rings_dirty", wraps=pane.editor._mark_background_rings_dirty)),
                        ))
                    self.window.select_cell(0, 0)
                    self.window.select_cell(1, 0)
                    self.window.select_cell(1, 1)
                    self.assertEqual(self.window.selected_objects(), [(0, 0), (1, 0), (1, 1)])
                    self.assertTrue(self.window.link_button.isEnabled())
                    right = self.window.panes[1]
                    feedback = []
                    callback = lambda event: feedback.append(event)
                    right._selection_layer.events.data.connect(callback)
                    self.window.select_cell(1, 1)
                    self.assertEqual(feedback, [])
                    self.window.undo_link()
                    self.assertEqual(self.window.children, [(1, 0)])
                    self.window.clear_selection()
                    self.assertEqual(self.window.selected_objects(), [])
                    for update in updates:
                        update.assert_not_called()
                for surfaces in snapshots:
                    for layer, vertices, faces in surfaces:
                        self.assertTrue(layer.visible)
                        self.assertIs(layer.data[0], vertices)
                        self.assertIs(layer.data[1], faces)
                self.window.close()
                self.window.deleteLater()
                self.window = None
                self.app.processEvents()

    def test_shape_edit_and_link_refresh_geometry_and_descendant_display_colors(self):
        import copy
        from celluniverse_napari_app.tracking.manual_lineage import initialize_roots
        frames = self.owner._working_cells_by_index
        for frame in range(1, 5):
            frames[frame] = [copy.deepcopy(frames[frame][0]), copy.deepcopy(frames[frame][0])]
            for index, cell in enumerate(frames[frame]):
                cell.name = cell.source_node_id = "daughter" + str(index)
                cell.x += index * 5
        frames[0][0].source_node_id = "mother"
        initialize_roots(frames)
        self.window = SynchronizedReviewWindow(self.owner, 4)
        self.owner._synced_review_window = self.window
        self.window.annotation_mode.setChecked(False)
        left, right = self.window.panes[:2]
        right.editor.focus_review_cell_for_edit(0)
        surface_name = "selected ellipsoid rings"
        old_vertices = right.viewer.layers[surface_name].data[0].copy()
        with patch.object(self.window, "refresh_from_model", wraps=self.window.refresh_from_model) as refresh:
            right.editor.nudge_selected(dx=2)
            # Production routes the accepted edit through the document owner.
            # Let its queued notification reach the panes without a manual refresh.
            self.app.processEvents()
            refresh.assert_called()
        self.assertEqual(frames[1][0].x, 8)
        self.assertFalse(np.array_equal(right.viewer.layers[surface_name].data[0], old_vertices))
        self.window.select_cell(0, 0)
        self.window.select_cell(1, 0)
        self.window.select_cell(1, 1)
        with patch.object(self.window, "refresh_cells", wraps=self.window.refresh_cells) as refresh:
            self.window.link_selected()
            refresh.assert_called()
        mother = frames[0][0]
        self.assertEqual({cell.source_parent_id for cell in frames[1]}, {mother.source_node_id})
        for frame, cells in frames.items():
            for cell in cells:
                self.assertEqual(cell.lineage_root_id, mother.lineage_root_id)
                self.assertEqual(cell.lineage_color_rgb, mother.lineage_color_rgb)
        for pane in self.window.panes:
            if pane.centers is not None:
                np.testing.assert_allclose(pane.centers.face_color[:, :3],
                    np.tile(mother.lineage_color_rgb, (len(pane.centers.data), 1)))
            for name in pane.editor._background_ring_layer_names():
                surface = pane.viewer.layers[name]
                self.assertTrue(surface.visible)
                np.testing.assert_allclose(surface.vertex_colors[:, :3],
                    np.tile(mother.lineage_color_rgb, (len(surface.vertex_colors), 1)))

    def test_seek_rebuilds_edit_layers_once_after_binding_the_image(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        pane = self.window.panes[0]
        editor = pane.editor
        editor.focus_review_cell_for_edit(0)
        with patch.object(editor, "_prepare_napari_edit_layers",
                          wraps=editor._prepare_napari_edit_layers) as prepare:
            self.window.show_range(2)
        self.assertEqual(prepare.call_count, 1)
        self.assertFalse(editor._syncing_napari)
        self.assertEqual(editor.selected_index, -1)
        self.assertIs(editor.cells, self.owner._working_cells_by_index[2])
        self.assertTrue(pane.image.visible)
        self.assertTrue(pane.centers.visible)
        np.testing.assert_array_equal(pane.image.data, self.owner._sequence_store.peek(2))

        with patch.object(editor, "set_review_frame", side_effect=RuntimeError("load failed")):
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                pane.set_volume(editor.volume, editor._layer_scale(), (0, 10), 1)
        self.assertFalse(editor._syncing_napari)

    def test_timeline_release_after_seek_keeps_maximized_and_loads_once(self):
        from qtpy import QtTest
        from celluniverse_napari_app.ui.loading_indicators import OrbProgressDialog

        self.owner.show()
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.window.open_maximized()
        self.app.processEvents()
        timeline = self.window.timeline
        target = QtCore.QPoint(timeline.width() - 2, timeline.height() // 2)
        store = self.owner._sequence_store
        with patch.object(store, "peek", return_value=None), patch.object(
            self.window, "show_range", wraps=self.window.show_range
        ) as render:
            QtTest.QTest.mousePress(timeline, QtCore.Qt.LeftButton, pos=target)
            QtTest.QTest.qWait(200)
            QtTest.QTest.mouseRelease(timeline, QtCore.Qt.LeftButton, pos=target)
            deadline = QtCore.QDeadlineTimer(5000)
            while [p.editor._loaded_volume_index for p in self.window.panes] != [3, 4]:
                self.assertFalse(deadline.hasExpired(), "Both requested TIFFs must finish loading")
                QtTest.QTest.qWait(10)
            self.assertEqual(render.call_count, 1)
        self.assertFalse(self.window.findChildren(OrbProgressDialog))
        self.assertIs(self.app.activeWindow(), self.window)
        self.assertTrue(self.window.isMaximized())
        self.assertFalse(self.window.isFullScreen())
        QtTest.QTest.keyClick(timeline, QtCore.Qt.Key_Left)
        self.assertEqual(timeline.value(), 2)
        self.assertEqual(self.owner.current_volume_index, 0)

    def test_arrow_lock_routes_full_editors_to_one_shared_timeline(self):
        from qtpy import QtTest
        for count in (2, 4):
            self.window = SynchronizedReviewWindow(self.owner, count)
            self.window.show()
            self.window.activateWindow()
            pane = self.window.panes[-1]
            # Reinstall a pane last, reproducing application filter priority
            # changing after a canvas/control is recreated.
            self.app.installEventFilter(pane.editor)
            with patch.object(pane.editor, "step_sequence_forward") as own_step:
                for widget in (self.window.link_button, pane.editor.frame_spin,
                               self.window.frame_input, pane.viewer_widget):
                    widget.setFocus()
                    for modifier in (QtCore.Qt.NoModifier, QtCore.Qt.KeypadModifier):
                        for forward, backward in ((QtCore.Qt.Key_Right, QtCore.Qt.Key_Left),
                                                  (QtCore.Qt.Key_Down, QtCore.Qt.Key_Up)):
                            before = self.window.timeline.value()
                            QtTest.QTest.keyClick(widget, forward, modifier)
                            self.assertEqual(self.window.timeline.value(), before + 1)
                            QtTest.QTest.keyClick(widget, backward, modifier)
                            self.assertEqual(self.window.timeline.value(), before)
                own_step.assert_not_called()
            self.window.close()
            self.window.deleteLater()
            self.window = None
            self.app.processEvents()

    def test_shells_stay_above_volume_in_two_and_four_panes_without_reordering_each_pick(self):
        from napari.layers import Image
        for count in (2, 4):
            with self.subTest(panes=count):
                self.window = SynchronizedReviewWindow(self.owner, count)
                for start in (0, 1):
                    if start:
                        self.window.show_range(start)
                    for pane in self.window.panes:
                        layers = list(pane.viewer.layers)
                        image_top = max(index for index, layer in enumerate(layers) if isinstance(layer, Image))
                        shells = [layer for layer in layers if hasattr(layer, "_studio_contour_geometry")]
                        self.assertTrue(shells)
                        for shell in shells:
                            self.assertTrue(shell.visible)
                            self.assertGreater(layers.index(shell), image_top)
                        with patch.object(pane.viewer.layers, "move", wraps=pane.viewer.layers.move) as move:
                            pane.editor._raise_interaction_point_layers()
                            move.assert_not_called()
                self.window.close()
                self.window.deleteLater()
                self.window = None
                self.app.processEvents()

    def test_untouched_centers_keep_their_colors_after_clicks_and_frame_changes(self):
        for count in (2, 4):
            self.window = SynchronizedReviewWindow(self.owner, count)
            for start in (0, 1):
                self.window.show_range(start)
                for pane in self.window.panes:
                    centers = pane.centers
                    self.assertEqual(centers.opacity, 1.)
                    colors = centers.face_color.copy()
                    sizes = centers.size.copy()
                    pane.editor._give_camera_mouse_control()
                    self.assertEqual(centers.opacity, 1.)
                    np.testing.assert_array_equal(centers.face_color, colors)
                    np.testing.assert_array_equal(centers.size, sizes)
            self.window.close()
            self.window.deleteLater()
            self.window = None
            self.app.processEvents()

    def test_native_window_arrows_control_only_the_shared_timeline(self):
        from qtpy import QtTest
        for count in (2, 4):
            self.window = SynchronizedReviewWindow(self.owner, count)
            self.window.show()
            self.window.winId()
            native = QtGui.QWindow(self.window.windowHandle())
            unrelated = QtGui.QWindow()
            try:
                for target in (self.window.windowHandle(), native):
                    for key, delta in ((QtCore.Qt.Key_Right, 1), (QtCore.Qt.Key_Left, -1),
                                       (QtCore.Qt.Key_Down, 1), (QtCore.Qt.Key_Up, -1)):
                        before = self.window.timeline.value()
                        QtTest.QTest.keyClick(target, key)
                        self.assertEqual(self.window.timeline.value(), before + delta)
                before = self.window.timeline.value()
                QtTest.QTest.keyClick(unrelated, QtCore.Qt.Key_Right)
                self.assertEqual(self.window.timeline.value(), before)
                dialog = QtWidgets.QDialog(self.window)
                dialog.setModal(True)
                dialog.show()
                QtTest.QTest.keyClick(dialog, QtCore.Qt.Key_Right)
                self.assertEqual(self.window.timeline.value(), before)
                dialog.close()
            finally:
                native.destroy()
                unrelated.destroy()
                self.window.close()
                self.window.deleteLater()
                self.window = None
                self.app.processEvents()

    def test_diagnostic_display_stays_separate_from_normal_review_colors(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        pane = self.window.panes[0]
        size = pane.centers.size.copy()
        pane.editor.set_diagnostic_mode(True)
        pane.editor.set_diagnostic_center_opacity(35)
        self.assertEqual(pane.centers.opacity, .35)
        self.assertFalse(pane.centers.visible)
        pane.editor.set_diagnostic_mode(False)
        self.assertEqual(pane.centers.opacity, 1.)
        self.assertTrue(pane.centers.visible)
        np.testing.assert_array_equal(pane.centers.size, size)
        pane.editor._give_camera_mouse_control()
        self.assertEqual(pane.centers.opacity, 1.)

    def test_contour_width_reaches_all_meshes_from_toolbar_pane_and_owner(self):
        for count in (2, 4):
            self.window = SynchronizedReviewWindow(self.owner, count)
            self.owner._synced_review_window = self.window
            self.window.annotation_mode.setChecked(False)
            self.window.select_cell(0, 0)
            for action, value in (
                    (lambda: self.window.shell_width_slider.setValue(73, emit=True), .73),
                    (lambda: self.window.panes[-1].editor.ellipsoid_line_width_slider.setValue(42, emit=True), .42),
                    (lambda: self.owner.set_ellipsoid_line_width(.61), .61)):
                action()
                self.assertEqual(self.owner._ellipsoid_line_width_value(), value)
                for pane in self.window.panes:
                    self.assertEqual(pane.editor._ellipsoid_line_width_value(), value)
                    self.assertEqual(pane.display_controls["Shell width"][1].value(), value)
                    meshes = [layer for layer in pane.viewer.layers
                              if getattr(layer, "_studio_contour_geometry", None) is not None]
                    self.assertTrue(meshes)
                    for layer in meshes:
                        centers, offsets, faces, _ = layer._studio_contour_geometry
                        radius = value * min(tuple(layer.scale)[-2:]) / 2
                        np.testing.assert_allclose(layer.data[0], centers + offsets * radius)
                self.assertAlmostEqual(self.window.panes[0]._selection_outline_key[-1], value * 2.4)
            self.window.close()
            self.window.deleteLater()
            self.window = None
            self.owner._synced_review_window = None
            self.app.processEvents()

    def test_selected_shell_reuses_identical_mesh_but_refreshes_shape_style_and_lifetime_changes(self):
        cell = self.owner._working_cells_by_index[1][0]
        cell.lineage_color_mode = "family"
        cell.lineage_color_rgb = (.9, .2, .1)
        self.window = SynchronizedReviewWindow(self.owner, 2)
        pane = self.window.panes[1]
        editor = pane.editor
        editor.focus_review_cell_for_edit(0)
        scale = editor._layer_scale()
        name = "selected ellipsoid rings"
        with patch.object(editor, "_replace_contour_layer", wraps=editor._replace_contour_layer) as replace:
            def unchanged():
                calls = replace.call_count
                layer = pane.viewer.layers[name]
                vertices = layer.data[0]
                editor._sync_selected_ring_layer(scale)
                self.assertEqual(replace.call_count, calls)
                self.assertIs(pane.viewer.layers[name], layer)
                self.assertIs(layer.data[0], vertices)

            def regenerated():
                calls = replace.call_count
                editor._sync_selected_ring_layer(scale)
                self.assertEqual(replace.call_count, calls + 1)
                self.assertTrue(pane.viewer.layers[name].visible)
                unchanged()

            unchanged()
            vertices = pane.viewer.layers[name].data[0].copy()
            cell.x += 1
            regenerated()
            self.assertFalse(np.array_equal(pane.viewer.layers[name].data[0], vertices))
            vertices = pane.viewer.layers[name].data[0].copy()
            cell.theta_x = .4
            regenerated()
            self.assertFalse(np.array_equal(pane.viewer.layers[name].data[0], vertices))
            cell.lineage_color_rgb = (.1, .8, .4)
            regenerated()
            colors = pane.viewer.layers[name].vertex_colors
            np.testing.assert_allclose(colors[:, :3], np.tile(cell.lineage_color_rgb, (len(colors), 1)))
            vertices = pane.viewer.layers[name].data[0].copy()
            with QtCore.QSignalBlocker(editor.ellipsoid_line_width_slider):
                editor.ellipsoid_line_width_slider.setValue(52)
            regenerated()
            self.assertFalse(np.array_equal(pane.viewer.layers[name].data[0], vertices))
            with QtCore.QSignalBlocker(editor.ellipsoid_opacity):
                editor.ellipsoid_opacity.setValue(.58)
            regenerated()
            self.assertAlmostEqual(pane.viewer.layers[name].opacity, .58)
            scale = tuple(value * 1.25 for value in scale)
            regenerated()
            np.testing.assert_allclose(pane.viewer.layers[name].scale, scale)
            pane.viewer.layers[name].visible = False
            regenerated()
            removed = pane.viewer.layers.pop(list(pane.viewer.layers).index(pane.viewer.layers[name]))
            regenerated()
            self.assertIsNot(pane.viewer.layers[name], removed)

    def _prepare_linkable_geometry(self):
        import copy
        from celluniverse_napari_app.tracking.manual_lineage import initialize_roots
        frames = self.owner._working_cells_by_index
        for frame in range(1, 5):
            frames[frame] = [copy.deepcopy(frames[frame][0]), copy.deepcopy(frames[frame][0])]
            for index, cell in enumerate(frames[frame]):
                cell.name = cell.source_node_id = f"daughter{index}"
                cell.x = 4 + index * 30
                cell.a, cell.b, cell.c = 8., 6., 4.
                cell.theta_x, cell.theta_y, cell.theta_z = .3, .4, .7
        frames[0][0].source_node_id = "mother"
        initialize_roots(frames)
        return frames

    @staticmethod
    def _review_pointer(kind, position, *, pos=None, modifiers=(), dragging=False):
        from test_3d_edit_performance import mouse_event
        if pos is None:
            pos = np.asarray(position)[[2, 1]] * 20
        return mouse_event(type=kind, position=tuple(position), pos=np.asarray(pos),
                           modifiers=list(modifiers), is_dragging=dragging)

    def _review_click(self, pane, index, *, modifiers=(), position=None):
        from napari.utils.interactions import mouse_press_callbacks, mouse_release_callbacks
        if position is None:
            cell = pane.cells[index]
            position = np.asarray((cell.z, cell.y, cell.x)) * pane.editor._layer_scale()
        event = self._review_pointer("mouse_press", position, modifiers=modifiers)
        mouse_press_callbacks(pane.viewer, event)
        active = pane.viewer.layers.selection.active
        if active is not None:
            mouse_press_callbacks(active, event)
            mouse_release_callbacks(active, self._review_pointer("mouse_release", position, modifiers=modifiers))
        mouse_release_callbacks(pane.viewer, self._review_pointer("mouse_release", position, modifiers=modifiers))
        return active

    @staticmethod
    def _review_projection(editor):
        raw = np.asarray(editor._selected_control_points()[0])
        physical = raw[:, ::-1] * np.asarray(editor._layer_scale())[::-1]
        return physical[:, :2] * 20

    def test_native_mouse_dispatch_combines_lineage_picks_and_geometry_controls(self):
        """Both 2/4 panes keep pending picks while focusing native handles."""
        from napari._vispy.layers.surface import VispySurfaceLayer
        from napari.layers import Surface
        frames = self._prepare_linkable_geometry()
        for count in (2, 4):
            with self.subTest(panes=count):
                self.window = SynchronizedReviewWindow(self.owner, count)
                left, right = self.window.panes[:2]
                self.window.annotation_mode.setChecked(False)
                geometry = {frame: [(c.x, c.y, c.z, c.a, c.b, c.c) for c in cells]
                            for frame, cells in frames.items()}
                with ExitStack() as stack:
                    volume_updates = []
                    for pane in (left, right):
                        stack.enter_context(patch.object(pane.editor._axis_handle_drag, "project_controls",
                            side_effect=lambda e=pane.editor: self._review_projection(e)))
                        volume_updates.append(stack.enter_context(patch.object(pane.editor, "_sync_napari_volume",
                            wraps=pane.editor._sync_napari_volume)))
                    self._review_click(left, 0)
                    self._review_click(right, 0)
                    self._review_click(right, 1)
                    pending = [(0, 0), (1, 0), (1, 1)]
                    self.assertEqual(self.window.selected_objects(), pending)
                    self.assertEqual(right.selection_badge.text(), "2 daughters selected")
                    self.assertEqual(left.selection_badge.text(), "Mother selected")
                    self.assertTrue(self.window.link_button.isEnabled())
                    for pane, focus in ((left, 0), (right, 1)):
                        self.assertEqual(pane.editor.selected_index, focus)
                        handles = pane.viewer.layers["selected 3D center and XYZ handles"]
                        self.assertTrue(handles.visible)
                        self.assertEqual(len(handles.data), 7)
                        np.testing.assert_allclose(handles.border_color[0], (1., .886, .42, 1.))
                        self.assertAlmostEqual(handles.border_width[0], .24)
                        self.assertTrue(pane._selection_layer.visible)
                        self.assertIsInstance(pane._selection_layer, Surface)
                        self.assertLess(list(pane.viewer.layers).index(pane._selection_layer),
                                        list(pane.viewer.layers).index(handles))
                    # Exercise the real Vispy feedback adapter without a GL context.
                    with patch("napari._vispy.layers.base.get_max_texture_sizes", return_value=(16384, 2048)):
                        visual = VispySurfaceLayer(right._selection_layer)
                        try:
                            count_after = len(right.viewer.layers)
                            for index in (0, 1, 0, 1):
                                self._review_click(right, index)
                                self.assertEqual(right.editor.selected_index, index)
                                self.assertEqual(self.window.selected_objects(), pending)
                            self.assertEqual(len(right.viewer.layers), count_after)
                            self._review_click(right, 0, modifiers=("Control",))
                            self.assertEqual(self.window.children, [(1, 1)])
                            self._review_click(right, 0)
                            self.assertEqual(self.window.children, [(1, 1), (1, 0)])
                            pending = self.window.selected_objects()
                            tips = np.asarray(right.editor._selected_control_points()[0])
                            self._review_click(right, 0, position=tips[2] * right.editor._layer_scale())
                            self.assertEqual(self.window.selected_objects(), pending)
                            self.assertEqual(right.viewer.layers["selected 3D center and XYZ handles"].selected_data, {2})
                            self._review_click(right, 0, position=(300., 300., 300.), modifiers=("Shift",))
                            self.assertIs(right.viewer.layers.selection.active, right.image)
                            self.assertEqual(self.window.selected_objects(), pending)
                        finally:
                            visual.close()
                    for update in volume_updates:
                        update.assert_not_called()
                self.window.link_button.click()
                mother = frames[0][0]
                self.assertEqual({cell.source_parent_id for cell in frames[1]}, {mother.source_node_id})
                for frame, cells in frames.items():
                    self.assertEqual([(c.x, c.y, c.z, c.a, c.b, c.c) for c in cells], geometry[frame])
                self.window.close()
                self.window.deleteLater()
                self.window = None
                self.app.processEvents()
                self.owner.undo_synced_review_link()
                frames = self.owner._working_cells_by_index

    def test_native_axis_drags_preserve_link_picks_shared_geometry_recovery_and_undo(self):
        from napari.utils.interactions import mouse_press_callbacks, mouse_move_callbacks, mouse_release_callbacks
        fields = ("x", "y", "z", "a", "b", "c", "theta_x", "theta_y", "theta_z")
        frames = self._prepare_linkable_geometry()
        self.window = SynchronizedReviewWindow(self.owner, 2)
        left, right = self.window.panes
        self.window.annotation_mode.setChecked(False)
        with ExitStack() as stack:
            for pane in (left, right):
                stack.enter_context(patch.object(pane.editor._axis_handle_drag, "project_controls",
                    side_effect=lambda e=pane.editor: self._review_projection(e)))
                stack.enter_context(patch.object(pane.editor, "_camera_rotation_axes",
                    return_value=(np.asarray([1., 0., 0.]), np.asarray([0., -1., 0.]))))
            self._review_click(left, 0)
            self._review_click(right, 0)
            self._review_click(right, 1)
            pending = self.window.selected_objects()
            editor = right.editor
            original = tuple(getattr(right.cells[1], field) for field in fields)
            volume_sync = stack.enter_context(patch.object(editor, "_sync_napari_volume", wraps=editor._sync_napari_volume))
            for handle in range(1, 7):
                for mode in ("resize", "rotate"):
                    with self.subTest(handle=handle, gesture=mode):
                        cell = editor.selected_cell
                        before = tuple(getattr(cell, field) for field in fields)
                        points = self._review_projection(editor)
                        start = points[handle]
                        axis = start - points[0]
                        unit = axis / np.linalg.norm(axis)
                        delta = unit * 20 if mode == "resize" else np.asarray([-unit[1], unit[0]]) * 20
                        position = np.asarray(editor._selected_control_points()[0][handle]) * editor._layer_scale()
                        press = self._review_pointer("mouse_press", position, pos=start)
                        mouse_press_callbacks(right.viewer, press)
                        layer = right.viewer.layers.selection.active
                        self.assertIs(layer, right.viewer.layers["selected 3D center and XYZ handles"])
                        mouse_press_callbacks(layer, press)
                        mouse_move_callbacks(layer, self._review_pointer("mouse_move", position,
                            pos=start + delta, dragging=True))
                        self.assertEqual(editor._axis_handle_drag.state["gesture"].mode, mode)
                        self.assertEqual(self.window.selected_objects(), pending)
                        # A queued shared refresh must not cancel the active drag.
                        with patch.object(self.window, "_refresh_pane", wraps=self.window._refresh_pane) as refresh:
                            self.window.queue_shared_refresh()
                            self.app.processEvents()
                            refresh.assert_not_called()
                        self.assertIsNotNone(editor._axis_handle_drag.state)
                        mouse_release_callbacks(layer, self._review_pointer("mouse_release", position,
                            pos=start + delta))
                        mouse_release_callbacks(right.viewer, self._review_pointer("mouse_release", position,
                            pos=start + delta))
                        self.assertIsNone(editor._axis_handle_drag.state)
                        after = tuple(getattr(cell, field) for field in fields)
                        if mode == "resize":
                            changed_field = 3 + (handle - 1) // 2
                            self.assertGreater(after[changed_field], before[changed_field])
                            self.assertEqual(tuple(v for i, v in enumerate(after) if i != changed_field),
                                             tuple(v for i, v in enumerate(before) if i != changed_field))
                        else:
                            self.assertEqual(after[:6], before[:6])
                            self.assertNotEqual(after[6:], before[6:])
                        self.assertIs(cell, self.owner._working_cells_by_index[1][1])
                        self.assertEqual(self.window.selected_objects(), pending)
                        self.window._shared_refresh_timer.stop()
                        self.window.refresh_cells()
                        self.assertEqual(editor.selected_index, 1)
                        self.assertTrue(right.viewer.layers["selected 3D center and XYZ handles"].visible)
                        self.assertTrue(right._selection_layer.visible)
            volume_sync.assert_not_called()
            self.assertTrue(self.owner._flush_initializer_recovery_draft(force=True))
            recovery = json.loads(self.owner._initializer_recovery_path().read_text())
            saved = recovery["working_cells_by_index"]["1"][1]
            final = tuple(getattr(editor.selected_cell, field) for field in fields)
            self.assertEqual(tuple(saved[field] for field in fields), final)
            self.assertNotEqual(final, original)
            self.assertEqual(len(self.owner._working_undo_stack), 12)
            self.window.undo_link()  # The toolbar's Undo action must prefer this geometry edit.
            self.window._shared_refresh_timer.stop()
            self.window.refresh_cells()
            self.assertEqual(tuple(getattr(editor.cells[1], field) for field in fields), before)
            self.assertEqual(editor.selected_index, 1)
            self.assertEqual(self.window.selected_objects(), pending)
            self.window.link_selected()
            self.assertEqual({cell.source_parent_id for cell in self.owner._working_cells_by_index[1]},
                             {self.owner._working_cells_by_index[0][0].source_node_id})

    def test_imported_csv_axis_resize_is_shared_recoverable_and_saved_with_links(self):
        from celluniverse_napari_app.editor.initial_state_tool import result_cells_from_csv_for_sequence
        from celluniverse_napari_app.tracking.manual_lineage import initialize_roots
        source = self.root / "gt.csv"
        source.write_text("file,name,x,y,z,aRadius,bRadius,cRadius\n"
                          "t001.tif,mother,6,5,3,4,3,2\n"
                          "t002.tif,child,6,5,3,4,3,2\n", encoding="utf-8")
        original_csv = source.read_bytes()
        # The fixture already holds decoded frames; it has no disk-cache API.
        with patch.object(self.owner, "_warm_gallery_playback_cache"):
            self.owner.load_gallery_result_cells_csv(source)
        initialize_roots(self.owner._sequence_editable_cells_by_index)
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.window.annotation_mode.setChecked(False)
        left, right = self.window.panes
        with ExitStack() as stack:
            for pane in (left, right):
                stack.enter_context(patch.object(pane.editor._axis_handle_drag, "project_controls",
                    side_effect=lambda e=pane.editor: self._review_projection(e)))
            self._review_click(left, 0)
            self._review_click(right, 0)
            pending = self.window.selected_objects()
            editor = right.editor
            self.assertTrue(editor._editing_annotations())
            points = self._review_projection(editor)
            start = points[2]
            axis = start - points[0]
            before = editor.selected_cell.a
            self.assertTrue(editor._axis_handle_drag.begin(2, start))
            editor._axis_handle_drag.update(start + axis / np.linalg.norm(axis) * 20)
            editor._axis_handle_drag.finish()
            self.window._shared_refresh_timer.stop()
            self.window.refresh_cells()
            cell = editor.selected_cell
            self.assertGreater(cell.a, before)
            self.assertIs(cell, self.owner._sequence_editable_cells_by_index[1][0])
            self.assertEqual(self.window.selected_objects(), pending)
            self.assertEqual(source.read_bytes(), original_csv)
            self.assertTrue(self.owner._flush_initializer_recovery_draft(force=True))
            recovery = json.loads(self.owner._initializer_recovery_path().read_text())
            self.assertEqual(recovery["sequence_cells_by_index"]["1"][0]["a"], cell.a)
            self.window.link_selected()
            changed = [c for cells in self.owner._modified_gallery_cells_by_index().values() for c in cells]
            self.owner._overwrite_multi_frame_source(changed)
            reloaded = dict(result_cells_from_csv_for_sequence(source, self.owner.volume_paths,
                                                               self.owner.z_display_scale()))
            self.assertAlmostEqual(reloaded[1].a, cell.a)
            self.assertEqual(reloaded[1].source_node_id, reloaded[0].source_node_id)

    def test_every_waiting_pane_has_a_centered_loader_after_resize(self):
        self.window = SynchronizedReviewWindow(self.owner, 4)
        for pane in self.window.panes:
            pane.editor.viewer_host.resize(700, 500)
            pane.set_loading(True)
            host, loader = pane.editor.viewer_host, pane.loading_indicator
            self.assertFalse(loader.isHidden())
            self.assertLessEqual(abs(loader.geometry().center().x()-host.rect().center().x()), 1)
            self.assertLessEqual(abs(loader.geometry().center().y()-host.rect().center().y()), 1)
            self.assertIsNotNone(loader.progress_bar._native_loader)
            pane.set_loading(False)
            self.assertTrue(loader.isHidden())

    def test_focused_center_highlight_survives_style_refresh_and_restores_current_baseline(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.window.annotation_mode.setChecked(False)
        pane = self.window.panes[0]
        editor = pane.editor
        name = "selected 3D center and XYZ handles"
        for audited, new_size in ((False, 8), (True, 12)):
            with self.subTest(audited=audited):
                self.window.clear_selection()
                editor.cells[0].cell_labels = ("GT audit: wrong lineage link",) if audited else ()
                self.window.refresh_cells()
                editor.focus_review_cell_for_edit(0)
                layer = pane.viewer.layers[name]
                baseline_border = layer.border_color[0].copy()
                baseline_width = layer.border_width[0]
                tip_styles = tuple(np.array(value[1:], copy=True) for value in (
                    layer.size, layer.face_color, layer.border_color, layer.border_width, layer.symbol))
                editor.select_cell(0)
                np.testing.assert_allclose(layer.border_color[0], (1., .886, .42, 1.))
                editor.center_point_size.setValue(new_size)
                expected_size = editor._center_point_size_value()
                self.assertEqual(layer.size[0], expected_size)
                np.testing.assert_allclose(layer.border_color[0], (1., .886, .42, 1.))
                self.assertAlmostEqual(layer.border_width[0], .24)
                # Same-frame loading and pane rebuild keep the focused control
                # and pending selection; neither may save yellow as its baseline.
                editor.set_review_frame(pane.frame_index, editor.volume)
                self.window.refresh_cells()
                self.assertEqual(editor.selected_index, 0)
                self.assertTrue(layer.visible)
                self.assertTrue(pane._selection_layer.visible)
                np.testing.assert_allclose(layer.border_color[0], (1., .886, .42, 1.))
                self.assertEqual(layer.size[0], expected_size)
                self.assertEqual(layer.symbol[0], "x" if audited else "disc")
                if audited:
                    np.testing.assert_allclose(layer.face_color[0, :3], (1., .05, .12))
                self.window.clear_selection()
                np.testing.assert_array_equal(layer.border_color[0], baseline_border)
                self.assertEqual(layer.border_width[0], baseline_width)
                self.assertEqual(layer.size[0], expected_size)
                self.assertFalse(pane._selection_layer.visible)
                self.assertTrue(layer.visible)
                for value, expected in zip((layer.size, layer.face_color, layer.border_color,
                                            layer.border_width, layer.symbol), tip_styles):
                    np.testing.assert_array_equal(value[1:], expected)

    def test_pending_highlights_follow_display_controls_and_restore_new_center_style(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        pane = self.window.panes[0]
        self.window.select_cell(0, 0)
        outlines = pane._selection_layer
        self.assertTrue(outlines.visible)
        pane.editor.center_point_size.setValue(8)
        self.assertFalse(pane.editor.diagnostic_mode_enabled())
        expected_size = pane.editor._center_point_size_value()
        self.assertGreater(float(pane.centers.size[0]), expected_size)
        pane.editor.ellipsoid_visibility_button.setChecked(False)
        pane.editor.toggle_ellipsoid_shells()
        self.assertFalse(outlines.visible)
        pane.editor.ellipsoid_visibility_button.setChecked(True)
        pane.editor.toggle_ellipsoid_shells()
        self.assertTrue(outlines.visible)
        pane.viewer.dims.ndisplay = 2
        self.assertFalse(outlines.visible)
        pane.viewer.dims.ndisplay = 3
        self.assertTrue(outlines.visible)
        self.window.clear_selection()
        np.testing.assert_array_equal(pane.centers.size, [expected_size])
        self.assertFalse(outlines.visible)

    def test_owner_save_calibration_pending_results_and_stale_views(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        left, right = self.window.panes
        right.editor.voxel_z.setValue(3.25)
        self.assertEqual((self.owner.voxel_z.value(), left.editor.voxel_z.value()), (3.25, 3.25))
        with patch.object(self.owner, "show_save_confirmation") as save:
            right.editor.show_save_confirmation()
            save.assert_called_once_with(parent=right.editor)
            self.assertEqual(self.owner.current_volume_index, 1)
            self.assertEqual(self.owner.frame_spin.value(), 2)
            self.assertEqual(self.owner.tif_path.text(), str(self.owner.volume_paths[1]))
            self.assertIs(self.owner.cells, right.cells)
        replacement = [ManualCell("replacement", 1, "mature", 2, 3, 4, a=1, b=1, c=1)]
        self.owner._working_cells_by_index[0] = replacement
        left.editor._store_sequence_editable_cells()
        self.assertIs(self.owner._working_cells_by_index[0], replacement)
        # Detection imports a new list, but intentionally does not mark it as
        # a manual edit. A later owner save must retain those detections too.
        imported = [ManualCell("detected", 2, "mature", 8, 4, 3, a=1, b=1, c=1)]
        right.editor.cells = imported
        right.editor._store_sequence_editable_cells()
        right.editor._mark_initializer_saved()
        self.owner._store_sequence_editable_cells()
        self.assertIs(self.owner.cells, imported)
        self.assertIs(self.owner._working_cells_by_index[1], imported)
        with patch.object(right.editor, "_resolve_pending_auto_result", return_value=False):
            event = QtGui.QCloseEvent()
            self.window.closeEvent(event)
            self.assertFalse(event.isAccepted())
            self.assertFalse(self.window._closed)
            self.assertTrue(right.editor._review_session_attached)
            with QtCore.QSignalBlocker(self.window.timeline):
                self.window.timeline.setValue(2)
            self.window.show_range(2)
            self.assertEqual(self.window.timeline.value(), 0)
            self.assertEqual([pane.frame_index for pane in self.window.panes], [0, 1])
        right.editor.auto_process = SimpleNamespace(state=lambda: QtCore.QProcess.Running)
        try:
            self.window.show_range(2)
            self.assertEqual([pane.frame_index for pane in self.window.panes], [0, 1])
        finally:
            right.editor.auto_process = None
        left.prepare_frame(0, "Loading")
        self.assertFalse(left.editor.isEnabled())
        left.set_volume(self.owner._sequence_store.peek(0), self.owner._layer_scale(), (0, 10), 1)
        self.assertTrue(left.editor.isEnabled())

    def test_four_panes_use_full_controls_and_one_camera_group(self):
        self.window = SynchronizedReviewWindow(self.owner, 4)
        self.assertEqual(len(self.window.panes), 4)
        for index, pane in enumerate(self.window.panes):
            self.assertIsInstance(pane.editor, InitialStateBuilder)
            self.assertEqual(pane.frame_index, index)
            self.assertIsNotNone(pane.image)
        pane = self.window.panes[2]
        pane.editor.center_point_size.setValue(7)
        pane.editor.ellipsoid_opacity.setValue(.44)
        # Normal review dots use the slider directly. The enlarged markers
        # belong to diagnostic mode, which this fixture has not enabled.
        self.assertFalse(pane.editor.diagnostic_mode_enabled())
        self.assertTrue(np.all(pane.centers.size == pane.editor._center_point_size_value()))
        shells = [layer for layer in pane.viewer.layers if hasattr(layer, "_studio_contour_geometry")]
        self.assertTrue(shells, [layer.name for layer in pane.viewer.layers])
        self.assertTrue(any(abs(layer.opacity - .44) < 1e-5 for layer in shells))
        self.window.panes[3].viewer.camera.zoom = 3.5
        self.assertEqual([pane.viewer.camera.zoom for pane in self.window.panes], [3.5] * 4)
        self.window.toggle_pane(self.window.panes[2])
        self.assertIs(self.window._expanded, self.window.panes[2])
        self.window.restore_grid()
        self.assertIsNone(self.window._expanded)
