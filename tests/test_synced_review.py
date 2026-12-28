from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from qtpy import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import ManualCell
from napari.components import ViewerModel
from celluniverse_napari_app.editor.synced_review import (
    CAMERA_FIELDS, CameraSynchronizer, FrameRangeSlider, ReviewPane, SynchronizedReviewWindow,
    canonical_review_indices, ReviewGeometryCache,
)


class MemoryStore:
    def __init__(self, size):
        self.arrays = [np.full((5, 9, 11), i, dtype=np.uint8) for i in range(size)]
        self.read_threads = []
        self.cached = True

    def peek(self, index):
        return self.arrays[index] if self.cached else None

    def load(self, index):
        self.read_threads.append(threading.get_ident())
        return self.arrays[index]


def editor_fixture(count=6):
    cells = {index: [ManualCell(f"cell{j}", index + 1, "mature", 3 + j, 4, 2,
                               a=2, b=1, c=1, lineage_color_rgb=(1, 0.2 * j, 0.1))
                     for j in range(3)] for index in range(count)}
    calls = []
    return SimpleNamespace(
        volume_paths=[Path(f"SPIMA_t{index + 1:03d}.tif") for index in range(count)],
        _sequence_store=MemoryStore(count), _sequence_editable_cells_by_index=cells,
        _layer_scale=lambda: (0.65, 0.1625, 0.1625), current_volume_index=0,
        _volume_contrast_limits=(0, 20), _volume_gamma=0.6, napari_viewer=None,
        synced_review_link=lambda *args: calls.append(("link", args)),
        undo_synced_review_link=lambda: calls.append(("undo",)),
        save_synced_review_csv=lambda: calls.append(("save",)), calls=calls,
        show_save_confirmation=lambda **kwargs: calls.append(("confirm_save",)),
        edit_synced_review_frame=lambda *args: calls.append(("edit", args)),
        synced_review_earlier_division=lambda *args: (calls.append(("earlier", args)), SimpleNamespace(message="Repaired"))[1],
        synced_review_detach=lambda *args: (calls.append(("detach", args)), SimpleNamespace(message="Detached"))[1],
    )


def stub_renderer():
    # Real napari layer/camera models, but no OpenGL surface in headless tests.
    return ViewerModel(ndisplay=3), QtWidgets.QWidget()


class CameraSyncTests(unittest.TestCase):
    def test_rotation_copies_only_angles_and_skips_unchanged_camera_values(self):
        viewers = [ViewerModel(ndisplay=3) for _ in range(4)]
        sync = CameraSynchronizer(viewers)
        seen = []
        callbacks = []
        for index, viewer in enumerate(viewers):
            for field in CAMERA_FIELDS:
                callback = lambda event, index=index, field=field: seen.append((index, field))
                getattr(viewer.camera.events, field).connect(callback)
                callbacks.append(callback)
        try:
            with patch.object(sync, "restore", wraps=sync.restore) as restore:
                viewers[2].camera.angles = (31., 42., 53.)
                self.assertEqual(restore.call_count, 3)
                self.assertTrue(all(tuple(call.args[1]) == ("angles",) for call in restore.call_args_list))
                self.assertEqual(sorted(seen), [(index, "angles") for index in range(4)])
                self.assertTrue(all(viewer.camera.angles == (31., 42., 53.) for viewer in viewers))
                # Restoring a full saved view should also avoid unchanged
                # setters; otherwise one rotation schedules redundant work.
                sync.copy_from(viewers[2])
                self.assertEqual(len(seen), 4)
        finally:
            sync.close()

    def test_every_camera_direction_and_property_is_bidirectional(self):
        viewers = [ViewerModel(ndisplay=3) for _ in range(4)]
        sync = CameraSynchronizer(viewers)
        try:
            for index, source in enumerate(viewers):
                source.camera.center = (index + 4, index + 8, index + 12)
                source.camera.angles = (index * 8, 45 + index, 20 - index)
                source.camera.zoom = index + 2.5
                source.camera.perspective = index + 12
                for destination in viewers:
                    for field in CAMERA_FIELDS:
                        self.assertEqual(getattr(source.camera, field), getattr(destination.camera, field))
        finally:
            sync.close()

    def test_no_feedback_and_disconnect_stops_sync(self):
        viewers = [ViewerModel(ndisplay=3) for _ in range(2)]
        sync = CameraSynchronizer(viewers)
        seen = []
        callbacks = []
        for index, viewer in enumerate(viewers):
            callback = lambda event, index=index: seen.append(index)
            viewer.camera.events.center.connect(callback)
            callbacks.append(callback)
        viewers[1].camera.center = (3, 4, 5)
        self.assertEqual(sorted(seen), [0, 1])
        sync.close()
        viewers[1].camera.center = (9, 8, 7)
        self.assertEqual(viewers[0].camera.center, (3, 4, 5))


class SyncedReviewTests(unittest.TestCase):
    def test_cached_shell_and_center_colors_follow_reparented_descendants(self):
        from celluniverse_napari_app.tracking.manual_lineage import replace_link_cells
        window, editor = self.window()
        pane = window.panes[0]
        orange, blue = (1., .5, .1), (.1, .2, 1.)
        def cell(node, color, parent=""):
            return ManualCell(node, 1, "mature", 1, 2, 3, a=2, b=1, c=1,
                              source_node_id=node, source_parent_id=parent,
                              lineage_color_rgb=color, manual_lineage_linked=True)
        cells = {0: [cell("A", orange), cell("B", blue)],
                 1: [cell("A", orange), cell("B", blue)],
                 2: [cell("B0", blue, "B"), cell("B1", blue, "B")]}
        pane.set_cells(cells[2], editor._layer_scale())
        before_key = pane._geometry_key
        replace_link_cells(cells, 0, 0, 1, [1])
        pane.set_cells(cells[2], editor._layer_scale())
        self.assertNotEqual(pane._geometry_key, before_key)
        self.assertEqual([c.source_node_id for c in cells[2]], ["A0", "A1"])
        for colors in (pane.viewer.layers["GT ellipsoids"].vertex_colors, pane.centers.face_color):
            np.testing.assert_allclose(colors[:, :3], np.tile(orange, (len(colors), 1)))

    def test_hidden_layers_resize_with_real_vispy_callbacks(self):
        from napari._vispy.layers.points import VispyPointsLayer
        from napari._vispy.layers.surface import VispySurfaceLayer
        window, editor = self.window()
        pane = window.panes[0]
        def cells(count):
            return [ManualCell(str(i), 1, "mature", i, 2, 3, a=2, b=2, c=2) for i in range(count)]
        pane.set_cells(cells(15), editor._layer_scale(), (0, 1))
        # Use actual render adapters, mocking only the unavailable GL hardware
        # capability query. Model-only tests cannot detect this callback race.
        with patch("napari._vispy.layers.base.get_max_texture_sizes", return_value=(16384, 2048)):
            visuals = [VispyPointsLayer(pane.centers), VispyPointsLayer(pane._selection_layer),
                       VispySurfaceLayer(pane.viewer.layers["GT ellipsoids"])]
            try:
                for count in (11, 15, 1, 0, 11, 9):
                    pane.prepare_frame(1, "Loading")
                    pane.set_cells(cells(count), editor._layer_scale(), (0,) if count else ())
                    if count:
                        np.testing.assert_array_equal(pane.centers._indices_view, np.arange(count))
                        self.assertEqual(len(pane.centers._view_face_color), count)
                        self.assertEqual(len(pane.viewer.layers["GT ellipsoids"]._view_vertex_colors), count * 3 * 39 * 12)
                    else:
                        self.assertFalse(pane.centers.visible)
            finally:
                for visual in visuals:
                    visual.close()

    def test_larger_centers_and_purple_selection_ring_in_two_and_four_panes(self):
        for count in (2, 4):
            window, _ = self.window(count=count)
            for pane in window.panes:
                np.testing.assert_allclose(pane.centers.size, 10)
            window.select_cell(0, 0)
            pane = window.panes[0]
            halo = pane.viewer.layers["Selection"]
            np.testing.assert_allclose(halo.size, 18)
            np.testing.assert_allclose(halo.border_color[0], [184 / 255, 77 / 255, 1, 1])
            np.testing.assert_allclose(halo.border_width, .35)
            pane.display_controls["Center size"][1].setValue(20)
            np.testing.assert_allclose(halo.size, 36)
            window.clear_selection()
            self.assertFalse(halo.visible)

    def test_scrubbing_coalesces_and_keeps_latest_frame_and_layers(self):
        window, editor = self.window(count=4, frames=12)
        layers = [(p.image, p.centers, p.viewer.layers["GT ellipsoids"]) for p in window.panes]
        with patch.object(window, "show_range", wraps=window.show_range) as render:
            for value in range(1, 8):
                window.timeline.setValue(value)
            self.assertEqual(render.call_count, 0)
            QtTest.QTest.qWait(150)
            self.assertEqual(render.call_count, 1)
        for pane, old in zip(window.panes, layers):
            self.assertIs(pane.image, old[0])
            self.assertIs(pane.centers, old[1])
            self.assertIs(pane.viewer.layers["GT ellipsoids"], old[2])
            self.assertIs(pane.image.data, editor._sequence_store.arrays[pane.frame_index])
        self.assertEqual([p.frame_index for p in window.panes], [7, 8, 9, 10])

    def test_mesh_cache_reuses_overlap_and_invalidates_changed_annotations(self):
        window, editor = self.window()
        geometry = window.panes[1]._shell_geometry
        window.show_range(1)
        self.assertIs(window.panes[0]._shell_geometry, geometry)
        cell = editor._sequence_editable_cells_by_index[1][0]
        cell.x += 5
        window.refresh_cells()
        self.assertIsNot(window.panes[0]._shell_geometry, geometry)
        np.testing.assert_allclose(window.panes[0].centers.data[0], [cell.z, cell.y, cell.x])
        editor._sequence_editable_cells_by_index[1] = []
        window.refresh_cells()
        window.refresh_cells()
        self.assertFalse(window.panes[0].viewer.layers["GT ellipsoids"].visible)

    def test_geometry_cache_has_byte_and_entry_limits(self):
        cache = ReviewGeometryCache(budget=64)
        for i in range(30):
            cache.put(i, (np.zeros(4, dtype=np.float32),))
        self.assertLessEqual(cache.bytes, 64)
        self.assertIsNone(cache.get(0))
        self.assertIsNotNone(cache.get(29))
        cache.put(31, (np.zeros(100, dtype=np.float32),))
        self.assertIsNone(cache.get(31))

    def test_arrow_navigation_without_timeline_focus(self):
        window, _ = self.window()
        window.show()
        window.activateWindow()
        button = window.panes[0].expand
        button.setFocus()
        self.app.processEvents()
        QtTest.QTest.keyClick(button, QtCore.Qt.Key_Right)
        self.assertEqual(window.timeline.value(), 1)
        QtTest.QTest.qWait(120)
        self.assertEqual(window.panes[0].frame_index, 1)
        QtTest.QTest.keyClick(button, QtCore.Qt.Key_Left)
        self.assertEqual(window.timeline.value(), 0)
        entry = QtWidgets.QLineEdit(window)
        entry.show()
        entry.setText("abc")
        entry.setFocus()
        QtTest.QTest.keyClick(entry, QtCore.Qt.Key_Right)
        self.assertEqual(window.timeline.value(), 1)
        QtTest.QTest.keyClick(entry, QtCore.Qt.Key_Up)
        self.assertEqual(window.timeline.value(), 0)
        QtTest.QTest.keyClick(button, QtCore.Qt.Key_Down)
        self.assertEqual(window.timeline.value(), 1)
        QtTest.QTest.keyClick(button, QtCore.Qt.Key_Up)
        self.assertEqual(window.timeline.value(), 0)

    def test_category_and_description_do_not_disable_pending_link(self):
        window, editor = self.window(frames=8)
        editor.annotate_review_objects = lambda *args, **kwargs: True
        window.select_cell(5, 0)
        window.annotate_selected(category="Unknown Spheroid")
        self.assertFalse(window.annotation_mode.isChecked())
        window.select_cell(6, 1)
        window.annotate_selected(description="floating")
        self.assertEqual(window.selected_objects(), [(5, 0), (6, 1)])
        self.assertTrue(window.link_button.isEnabled())
        window.link_button.click()
        self.assertEqual(editor.calls[-1], ("link", (5, 0, 6, [1])))

    def test_category_selection_supports_link_and_revalidates_on_undo(self):
        window, editor = self.window(count=4, frames=8)
        window.annotation_mode.setChecked(True)
        window.select_cell(6, 1)  # click order does not change temporal direction
        window.select_cell(5, 0)
        self.assertTrue(window.link_button.isEnabled())
        window.select_cell(6, 2)
        self.assertTrue(window.link_button.isEnabled())
        window.select_cell(7, 0)
        self.assertFalse(window.link_button.isEnabled())
        window.link_selected()  # guard direct calls too
        self.assertEqual(editor.calls, [])
        window.undo_link()
        self.assertTrue(window.link_button.isEnabled())
        window.link_button.click()
        self.assertEqual(editor.calls[-1], ("link", (5, 0, 6, [1, 2])))
        self.assertFalse(window.link_button.isEnabled())
        for selected in ([(5, 0), (7, 1)], [(5, 0), (5, 1), (6, 0)],
                         [(5, 0), (6, 0), (6, 1), (6, 2)]):
            window.clear_selection()
            for frame, index in selected:
                window.select_cell(frame, index)
            self.assertFalse(window.link_button.isEnabled())

    def test_independent_display_controls_survive_frame_changes(self):
        window, editor = self.window()
        left, right = window.panes
        shell = left.viewer.layers["GT ellipsoids"]
        self.assertEqual(shell.opacity, .15)
        self.assertEqual(left._shell_width, .16)
        left.display_controls["Shell"][1].setValue(.32)
        self.assertIs(left.viewer.layers["GT ellipsoids"], shell)
        self.assertEqual(right.viewer.layers["GT ellipsoids"].opacity, .15)
        left.display_controls["Faces"][0].setChecked(True)
        left.display_controls["Edges"][0].setChecked(True)
        self.assertEqual(left.viewer.layers["GT faces"].opacity, .5)
        self.assertEqual(left.viewer.layers["GT edges"].opacity, .25)
        self.assertNotIn("GT faces", right.viewer.layers)
        left.image_controls["Gamma"].setValue(.8)
        left.clear(2, "Loading")
        left.set_volume(editor._sequence_store.arrays[2], editor._layer_scale(), (0, 20), .6)
        left.set_cells(editor._sequence_editable_cells_by_index[2], editor._layer_scale())
        self.assertEqual(left.image.gamma, .8)
        self.assertEqual(left.viewer.layers["GT ellipsoids"].opacity, .32)
        self.assertTrue(left.viewer.layers["GT faces"].visible)
        self.assertEqual(right.image.gamma, .6)
        buttons = left.display_panel.findChildren(QtWidgets.QToolButton)
        self.assertTrue(buttons)
        self.assertTrue(all(not button.isEnabled() for button in buttons))

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.factory = patch("celluniverse_napari_app.editor.synced_review._create_viewer", stub_renderer)
        self.factory.start()
        self.windows = []

    def tearDown(self):
        for window in self.windows:
            window.close()
        self.app.processEvents()
        self.factory.stop()

    def window(self, count=2, frames=6):
        editor = editor_fixture(frames)
        window = SynchronizedReviewWindow(editor, count)
        self.windows.append(window)
        return window, editor

    def test_drop_tiff_folder_or_gt_csv_from_initializer_review_panes(self):
        editor = editor_fixture()
        paths = list(editor.volume_paths)
        routed = []
        editor.monitor_dataset_router = routed.append
        review = SynchronizedReviewWindow(editor, 2)
        self.windows.append(review)
        review.show()
        with tempfile.TemporaryDirectory() as folder:
            gt = Path(folder) / 'reviewed.CSV'
            gt.write_text('file,x,y,z\nt001.tif,1,2,3\n')
            for pane, source in zip(review.panes, (folder, str(gt))):
                child = QtWidgets.QLineEdit(pane)
                child.setAcceptDrops(True)
                mime = QtCore.QMimeData()
                mime.setUrls([QtCore.QUrl.fromLocalFile(source)])
                enter = QtGui.QDragEnterEvent(QtCore.QPoint(1, 1), QtCore.Qt.CopyAction, mime,
                                              QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
                self.app.sendEvent(child, enter)
                self.assertTrue(enter.isAccepted())
                drop = QtGui.QDropEvent(QtCore.QPointF(1, 1), QtCore.Qt.CopyAction, mime,
                                        QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
                self.app.sendEvent(child, drop)
                self.app.processEvents()
                self.assertTrue(drop.isAccepted())
                self.assertEqual(child.text(), '')
            self.assertEqual(routed, [folder, str(gt)])
        self.assertEqual(editor.volume_paths, paths)
        self.assertEqual(editor.calls, [])
        self.assertTrue(review.isVisible())

    def test_two_panes_share_arrays_scale_and_actual_napari_geometry(self):
        window, editor = self.window()
        self.assertEqual(len(window.rows), 1)
        self.assertEqual([pane.frame_index for pane in window.panes], [0, 1])
        for index, pane in enumerate(window.panes):
            self.assertIs(pane.image.data, editor._sequence_store.arrays[index])
            np.testing.assert_allclose(pane.image.scale, editor._layer_scale())
            np.testing.assert_allclose(pane.centers.scale, editor._layer_scale())
            np.testing.assert_allclose(pane.centers.data[0], (2, 4, 3))
            self.assertEqual(pane.image.gamma, 0.6)
            self.assertEqual(pane.viewer.dims.ndisplay, 3)
            self.assertFalse(pane.centers.editable)
            self.assertEqual(len(pane.viewer.layers["GT ellipsoids"].data[0]), 9 * 39 * 12)
        self.assertEqual(editor.calls, [])

    def test_conflicting_link_requires_explicit_replacement_and_cancel_keeps_selection(self):
        from celluniverse_napari_app.tracking.manual_lineage import LineageConflictError
        window, editor = self.window()
        attempts = []
        def link(*args, **kwargs):
            attempts.append(kwargs.get("replace_existing", False))
            if not kwargs.get("replace_existing"):
                raise LineageConflictError("Existing continuation conflicts with this division.")
        editor.synced_review_link = link
        window.select_cell(0, 0)
        window.select_cell(1, 0)
        window.select_cell(1, 1)
        selection = window.selected_objects()
        def cancel(dialog):
            self.assertIs(dialog.defaultButton(), dialog.button(QtWidgets.QMessageBox.Cancel))
            return 0
        with patch.object(QtWidgets.QMessageBox, "exec_", cancel), patch.object(
                QtWidgets.QMessageBox, "clickedButton", lambda dialog: dialog.button(QtWidgets.QMessageBox.Cancel)):
            window.link_selected()
        self.assertEqual(attempts, [False])
        self.assertEqual(window.selected_objects(), selection)
        with patch.object(QtWidgets.QMessageBox, "exec_", return_value=0), patch.object(
                QtWidgets.QMessageBox, "clickedButton", lambda dialog: next(b for b in dialog.buttons() if b.text() == "Replace connection")):
            window.link_selected()
        self.assertEqual(attempts, [False, False, True])
        self.assertEqual(window.selected_objects(), [])

    def test_labels_keep_pending_link_and_save_works_in_both_layouts(self):
        from celluniverse_napari_app.annotations.annotation_metadata import apply_cell_label
        for count in (2, 4):
            window, editor = self.window(count=count)
            def label(items, value, remove=False):
                return apply_cell_label([window.review_cells[f][i] for f, i in items], value, remove=remove)
            editor.label_review_objects = label
            window.select_cell(0, 0)
            window.select_cell(1, 0)
            window.label_selected('Abnormal Spheroid')
            self.assertTrue(window.link_button.isEnabled())
            self.assertEqual(window.selected_objects(), [(0, 0), (1, 0)])
            self.assertEqual(list(window.panes[0].viewer.layers['Abnormal spheroid markers'].text.values), ['?'])
            window.save()
            self.assertEqual(editor.calls, [('save',)])
            window.link_selected()
            self.assertEqual(editor.calls[-1], ('link', (0, (0,), 1, [0])))

    def test_abnormal_source_accepts_unlabelled_results_in_either_order(self):
        for count, reverse in ((2, False), (4, True)):
            window, editor = self.window(count=count)
            window.review_cells[0][0].cell_labels = ('Abnormal Spheroid',)
            picks = [(0, 0), (1, 0)]
            for pick in (picks[::-1] if reverse else picks):
                window.select_cell(*pick)
            self.assertTrue(window.link_button.isEnabled())
            for index in (1, 2):
                window.select_cell(1, index)
            self.assertTrue(window.link_button.isEnabled())
            self.assertFalse(any(c.cell_labels for c in window.review_cells[1]))
            self.assertEqual(editor.calls, [])
            window.link_selected()
            self.assertEqual(editor.calls, [('link', (0, (0,), 1, [0, 1, 2]))])

    def test_abnormal_sources_can_be_picked_after_the_result(self):
        window, editor = self.window()
        for frame, index in ((0, 0), (0, 1), (0, 2), (1, 0)):
            window.review_cells[frame][index].cell_labels = ('Abnormal Spheroid',)
        for pick in ((1, 0), (0, 0), (0, 2), (0, 1)):
            window.select_cell(*pick)
        self.assertTrue(window.link_button.isEnabled())
        window.link_selected()
        self.assertEqual(editor.calls[-1], ('link', (0, (0, 2, 1), 1, [0])))

    def test_working_source_stays_separate_and_pair_selection_is_available(self):
        from celluniverse_napari_app.annotations.annotation_metadata import apply_cell_label, PAIR_LABEL
        editor = editor_fixture(6)
        editor._editing_annotations = lambda: False
        working = {i: [ManualCell(f'auto{i}_{j}', i + 1, 'mature', j, 3, 2) for j in range(2)] for i in range(6)}
        editor._working_cells_by_index = working
        window = SynchronizedReviewWindow(editor, 4)
        self.windows.append(window)
        self.assertIs(window.review_cells, working)
        self.assertTrue(window.annotation_mode.isChecked())
        editor.label_review_objects = lambda items, value, remove=False: apply_cell_label([working[f][i] for f, i in items], value, remove=remove)
        window.select_cell(0, 0)
        window.select_cell(0, 1)
        window.label_selected(PAIR_LABEL)
        self.assertTrue(all(PAIR_LABEL in c.cell_labels for c in working[0]))
        self.assertTrue(all(not c.cell_labels for c in editor._sequence_editable_cells_by_index[0]))
        window.save()
        self.assertEqual(editor.calls, [('save',)])

    def test_four_panes_range_never_wraps_end_and_uses_one_slider(self):
        window, _ = self.window(count=4, frames=12)
        window.timeline.setValue(6)
        QtTest.QTest.qWait(120)
        self.assertEqual(window.timeline.range_text(), "7–10")
        self.assertEqual([pane.frame_index for pane in window.panes], [6, 7, 8, 9])
        window.timeline.setValue(99)
        QtTest.QTest.qWait(120)
        self.assertEqual(window.timeline.range_text(), "9–12")
        self.assertEqual([pane.frame_index for pane in window.panes], [8, 9, 10, 11])
        self.assertEqual(len(window.findChildren(FrameRangeSlider)), 1)
        self.assertEqual(len(window.rows), 2)

    def test_short_sequence_empty_panes_and_zero_frame_name(self):
        window, editor = self.window(count=4, frames=2)
        self.assertEqual(window.timeline.range_text(), "1–2")
        self.assertEqual([p.frame_index for p in window.panes], [0, 1, None, None])
        self.assertIsNone(window.panes[-1].image)
        other = editor_fixture(1)
        other.volume_paths = [Path("SPIMA_t000.tif")]
        zero = SynchronizedReviewWindow(other, 2)
        self.windows.append(zero)
        self.assertEqual(zero.timeline.range_text(), "0–0")

    def test_crop_duplicate_keeps_source_indices_and_never_guesses_unrelated_views(self):
        paths = [Path(name) for name in ("SPIMA_t001.tif", "SPIMA_t001_left_half.tif",
                                        "SPIMA_t002.tif", "SPIMA_t004.tif")]
        self.assertEqual(canonical_review_indices(paths), [0, 2, 3])
        alternatives = [Path("A_t001.tif"), Path("B_t001.tif"), Path("A_t002_crop.tif")]
        self.assertEqual(canonical_review_indices(alternatives), [0, 1, 2])
        editor = editor_fixture(4)
        editor.volume_paths = paths
        window = SynchronizedReviewWindow(editor, 2)
        self.windows.append(window)
        self.assertEqual([p.frame_index for p in window.panes], [0, 2])
        self.assertEqual(window.timeline.range_text(), "1–2")
        self.assertIs(window.panes[1].image.data, editor._sequence_store.arrays[2])
        window.select_cell(0, 0)
        window.select_cell(2, 1)
        window.link_selected()
        self.assertEqual(editor.calls, [("link", (0, 0, 2, [1]))])
        window.timeline.setValue(1)
        QtTest.QTest.qWait(120)
        self.assertEqual([p.frame_index for p in window.panes], [2, 3])
        self.assertEqual(window.timeline.range_text(), "2–4")

    def test_camera_survives_range_change_in_all_panes(self):
        window, _ = self.window(count=4)
        source = window.panes[2].viewer
        source.camera.center = (1.23, 2.34, 3.45)
        source.camera.angles = (77, 88, 22)
        source.camera.zoom = 2.75
        state = window.camera_sync.state(source)
        window.timeline.setValue(2)
        QtTest.QTest.qWait(120)
        for pane in window.panes:
            self.assertEqual(window.camera_sync.state(pane.viewer), state)

    def test_splitter_alignment_and_pane_expand_escape_restore(self):
        window, _ = self.window(count=4)
        window.show()
        self.app.processEvents()
        window.rows[0].setSizes([300, 700])
        window._align_columns(window.rows[0])
        self.assertEqual(window.rows[0].sizes(), window.rows[1].sizes())
        window.toggle_pane(window.panes[2])
        self.assertIs(window._expanded, window.panes[2])
        self.assertTrue(window.panes[0].isHidden())
        self.assertFalse(window.panes[2].isHidden())
        window.escape()
        self.assertIsNone(window._expanded)
        self.assertTrue(all(not pane.isHidden() for pane in window.panes))

    def test_selection_division_requires_explicit_link_and_can_undo(self):
        window, editor = self.window()
        original_rings = [pane.viewer.layers["GT ellipsoids"] for pane in window.panes]
        window.select_cell(0, 0)
        window.select_cell(1, 1)
        window.select_cell(1, 2)
        self.assertTrue(window.link_button.isEnabled())
        self.assertEqual(editor.calls, [])
        self.assertEqual(len(window.panes[0].viewer.layers["Selection"].data), 1)
        self.assertEqual(len(window.panes[1].viewer.layers["Selection"].data), 2)
        for pane, rings in zip(window.panes, original_rings):
            self.assertIs(pane.viewer.layers["GT ellipsoids"], rings)
        window.link_selected()
        self.assertEqual(editor.calls, [("link", (0, 0, 1, [1, 2]))])
        self.assertIsNone(window.mother)
        window.undo_link()
        self.assertEqual(editor.calls[-1], ("undo",))

    def test_category_batch_selection_spans_four_frames_and_saves_without_link(self):
        window, editor = self.window(count=4)
        window.annotation_mode.setChecked(True)
        selected = [(0, 0), (0, 1), (1, 2), (2, 0), (3, 1)]
        for frame, index in selected:
            window.select_cell(frame, index)
        self.assertEqual(window.selected_objects(), selected)
        self.assertFalse(window.link_button.isEnabled())
        def annotate(items, **values):
            for frame, index in items:
                cell = editor._sequence_editable_cells_by_index[frame][index]
                if values['category'] is not None:
                    cell.object_category = values['category']
                if values['description'] is not None:
                    cell.description = values['description']
            return True
        editor.annotate_review_objects = annotate
        window.annotate_selected(category='Unknown Spheroid')
        self.assertEqual(window.selected_objects(), selected)
        window.annotate_selected(description='漂浮光团')
        self.assertEqual(window.panes[3].centers.properties['description'][1], '漂浮光团')
        window.save()
        self.assertEqual(editor.calls, [('save',)])
        window.undo_link()
        self.assertEqual(editor.calls[-1], ('undo',))
        window.annotation_mode.setChecked(False)
        self.assertEqual(window.selected_objects(), [])

    def test_right_click_opens_annotations_without_link_or_drag(self):
        window, _ = self.window()
        pane = window.panes[0]
        event = SimpleNamespace(button=2, position=(1, 1, 1), view_direction=(1, 0, 0),
                                dims_displayed=(0, 1, 2), pos=(10, 10), type='mouse_press')
        with patch.object(type(pane.centers), '_get_value_', return_value=0), patch.object(QtWidgets.QMenu, 'exec_') as popup:
            callback = pane._shift_click(pane.viewer, event)
            next(callback)
            event.type = 'mouse_release'
            with self.assertRaises(StopIteration):
                next(callback)
            popup.assert_called_once()
        self.assertEqual(window.selected_objects(), [(0, 0)])
        self.assertFalse(window.link_button.isEnabled())

    def test_undo_first_cancels_wrong_click_and_then_reaches_committed_edits(self):
        window, editor = self.window()
        window.select_cell(0, 0)
        window.select_cell(1, 1)
        window.undo_link()
        self.assertEqual(window.mother, (0, 0))
        self.assertEqual(window.children, [])
        self.assertEqual(editor.calls, [])
        window.undo_link()
        self.assertIsNone(window.mother)
        window.undo_link()
        self.assertEqual(editor.calls, [("undo",)])

    def test_repair_confirmation_and_selected_frame_edit(self):
        window, editor = self.window()
        window.select_cell(0, 0)
        window.select_cell(1, 1)
        window.select_cell(1, 2)
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Cancel):
            window.repair_earlier_division()
        self.assertEqual(editor.calls, [])
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            window.repair_earlier_division()
        self.assertEqual(editor.calls, [("earlier", (0, 0, 1, [1, 2]))])
        self.assertIsNone(window.mother)
        window.select_cell(0, 2)
        window.edit_frame(0)
        self.assertEqual(editor.calls[-1], ("edit", (0, 2)))

    def test_save_and_undo_shortcuts_in_review(self):
        window, editor = self.window()
        window.show()
        child = window.panes[0].viewer_widget
        self.app.processEvents()
        for modifier in (QtCore.Qt.ControlModifier, QtCore.Qt.MetaModifier):
            for key, call in ((QtCore.Qt.Key_S, "confirm_save"), (QtCore.Qt.Key_Z, "undo")):
                event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, modifier)
                self.assertTrue(window.eventFilter(child, event))
                self.assertEqual(editor.calls[-1], (call,))

    def test_linked_cells_show_status_and_refresh_color_without_reloading_tiff(self):
        window, editor = self.window()
        pane = window.panes[0]
        window.show()
        self.app.processEvents()
        self.assertIs(pane.header_widget.parentWidget(), pane)
        self.assertTrue(pane.header_widget.geometry().intersects(pane.viewer_widget.geometry()))
        self.assertFalse(pane.label.wordWrap())
        data = pane.image.data
        editor._sequence_editable_cells_by_index[0][1].manual_lineage_linked = True
        editor._sequence_editable_cells_by_index[0][1].lineage_color_rgb = (0.1, 0.8, 0.5)
        window.refresh_cells()
        self.assertIs(pane.image.data, data)
        self.assertIn("1 reviewed", pane.label.toolTip())
        self.assertTrue(pane.centers.properties["linked"][1])
        np.testing.assert_allclose(pane.centers.face_color[1], (0.1, 0.8, 0.5, 1))
        # This case shows the floating chrome. Complete deferred QWidget
        # destruction while QApplication still exists, not at interpreter exit.
        window.close()
        self.windows.remove(window)
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()

    def test_selection_rejects_wrong_frame_or_third_child_and_removes_explicitly(self):
        window, _ = self.window(count=4)
        window.select_cell(0, 0)
        window.select_cell(2, 0)
        self.assertEqual(window.children, [])
        window.select_cell(1, 0)
        window.select_cell(1, 1)
        window.select_cell(1, 2)
        self.assertEqual(window.children, [(1, 0), (1, 1)])
        window.select_cell(1, 0)
        self.assertEqual(window.children, [(1, 0), (1, 1)])
        window.select_cell(1, 0, remove=True)
        self.assertEqual(window.children, [(1, 1)])
        window.timeline.setValue(1)
        # This check concerns selection bounds, not timer scheduling under
        # offscreen Qt while earlier renderer fixtures are being destroyed.
        window.show_range(window.timeline.value())
        self.assertIsNone(window.mother)

    def test_shift_drag_remains_pan_and_plain_click_does_not_link(self):
        window, _ = self.window()
        pane = window.panes[0]
        events = []
        pane.cellPicked.connect(lambda frame, cell: events.append((frame, cell)))
        def event(modifiers=("Shift",)):
            return SimpleNamespace(modifiers=modifiers, button=1, position=(1, 1, 1),
                                   view_direction=(1, 0, 0), dims_displayed=(0, 1, 2),
                                   pos=(10, 10), type="mouse_press")
        with patch.object(type(pane.centers), "_get_value_", return_value=0):
            press = event()
            callback = pane._shift_click(pane.viewer, press)
            next(callback)
            press.type, press.pos = "mouse_move", (40, 20)
            next(callback)
            press.type = "mouse_release"
            with self.assertRaises(StopIteration):
                next(callback)
            self.assertEqual(events, [])
            press = event()
            callback = pane._shift_click(pane.viewer, press)
            next(callback)
            press.type = "mouse_release"
            with self.assertRaises(StopIteration):
                next(callback)
            self.assertEqual(events, [(0, 0)])
            press = event(())
            callback = pane._shift_click(pane.viewer, press)
            next(callback)
            press.type = "mouse_release"
            with self.assertRaises(StopIteration):
                next(callback)
            self.assertEqual(events, [(0, 0), (0, 0)])

    def test_stale_load_and_dataset_switch_cannot_mutate_editor(self):
        window, editor = self.window()
        original = window.panes[0].image.data
        window._loaded(window._generation - 1, 0, np.zeros((3, 3, 3)), "")
        self.assertIs(window.panes[0].image.data, original)
        window.select_cell(0, 0)
        window.select_cell(1, 1)
        editor.volume_paths = [Path("other.tif")]
        window.link_selected()
        window.save()
        self.assertEqual(editor.calls, [])

    def test_uncached_reads_happen_off_gui_thread_and_close_disconnects(self):
        editor = editor_fixture(2)
        editor._sequence_store.cached = False
        window = SynchronizedReviewWindow(editor, 2)
        self.windows.append(window)
        deadline = time.monotonic() + 5
        while any(p.image is None for p in window.panes) and time.monotonic() < deadline:
            self.app.processEvents()
            QtTest.QTest.qWait(10)
        self.assertTrue(all(p.image is not None for p in window.panes))
        self.assertTrue(editor._sequence_store.read_threads)
        self.assertTrue(all(t != threading.get_ident() for t in editor._sequence_store.read_threads))
        window.close()
        self.assertTrue(window._closed)
        self.assertEqual(window.camera_sync._connections, [])
        self.assertTrue(all(len(p.viewer.layers) == 0 for p in window.panes))

    def test_save_delegates_and_pending_selection_does_not_silently_save(self):
        window, editor = self.window()
        window.save()
        self.assertEqual(editor.calls, [("save",)])
        window.select_cell(0, 0)
        with patch.object(QtWidgets.QMessageBox, "information") as warning:
            window.save()
        warning.assert_called_once()
        self.assertEqual(editor.calls, [("save",)])

    def test_slider_glass_paints_and_click_seeks_whole_range(self):
        slider = FrameRangeSlider(list(range(1, 21)), 4)
        slider.resize(600, 48)
        image = QtGui.QPixmap(slider.size())
        slider.render(image)
        self.assertFalse(image.isNull())
        QtTest.QTest.mouseClick(slider, QtCore.Qt.LeftButton, pos=QtCore.QPoint(599, 24))
        self.assertEqual(slider.value(), 16)
        self.assertEqual(slider.range_text(), "17–20")
        slider.close()

    def test_qt_shortcut_dispatch_cannot_create_clipboard_image_in_review_only(self):
        window, _ = self.window()
        review_child = window.panes[0].viewer_widget
        review_child.setFocusPolicy(QtCore.Qt.StrongFocus)
        review_calls, outside_calls = [], []
        review_action = QtWidgets.QAction(self.app)
        review_action.setShortcuts([QtGui.QKeySequence("Ctrl+N"), QtGui.QKeySequence("Meta+N")])
        review_action.triggered.connect(lambda: review_calls.append("clipboard image"))
        review_child.addAction(review_action)
        outside = QtWidgets.QWidget()
        outside.setFocusPolicy(QtCore.Qt.StrongFocus)
        outside_action = QtWidgets.QAction(self.app)
        outside_action.setShortcuts([QtGui.QKeySequence("Ctrl+N"), QtGui.QKeySequence("Meta+N")])
        outside_action.triggered.connect(lambda: outside_calls.append("new"))
        outside.addAction(outside_action)
        try:
            window.show()
            window.activateWindow()
            review_child.setFocus()
            self.app.processEvents()
            # Establish that this is real Qt shortcut dispatch, not a test
            # that passes just because the offscreen window never had focus.
            self.app.removeEventFilter(window)
            QtTest.QTest.keyClick(review_child, QtCore.Qt.Key_N, QtCore.Qt.ControlModifier)
            self.assertEqual(review_calls, ["clipboard image"])
            self.app.installEventFilter(window)
            QtTest.QTest.keyClick(review_child, QtCore.Qt.Key_N, QtCore.Qt.ControlModifier)
            QtTest.QTest.keyClick(review_child, QtCore.Qt.Key_N, QtCore.Qt.MetaModifier)
            self.assertEqual(review_calls, ["clipboard image"])
            override = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, QtCore.Qt.Key_N,
                                      QtCore.Qt.ControlModifier)
            self.assertTrue(window.eventFilter(review_child, override))
            self.assertTrue(override.isAccepted())
            outside.show()
            outside.activateWindow()
            outside.setFocus()
            self.app.processEvents()
            QtTest.QTest.keyClick(outside, QtCore.Qt.Key_N, QtCore.Qt.ControlModifier)
            self.assertEqual(outside_calls, ["new"])
            outside_override = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, QtCore.Qt.Key_N,
                                              QtCore.Qt.ControlModifier)
            self.assertFalse(window.eventFilter(outside, outside_override))
        finally:
            review_child.removeAction(review_action)
            outside.removeAction(outside_action)
            review_action.deleteLater()
            outside_action.deleteLater()
            outside.close()
            outside.deleteLater()


if __name__ == "__main__":
    unittest.main()
