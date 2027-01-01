from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
import tifffile
from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.diagnostics.live_monitor_views import LiveMonitorViews
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
from celluniverse_napari_app.editor.axis_handle_drag import AxisHandleDrag
from celluniverse_napari_app.editor.synced_workspace import SynchronizedWorkspaceEditor
from celluniverse_napari_app.editor.lineage_tree import LineageTreeWindow
from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow, EditorReviewPane
from test_synced_workspace_parity import ModelViewer


class AlgorithmAccessTests(unittest.TestCase):
    def test_owner_lock_is_shared_and_only_pending_frame_is_editable(self):
        owner = SimpleNamespace(_algorithm_managed=True, _algorithm_running_locked=True,
                                _algorithm_review_frame=2, current_volume_index=2)
        pane = SimpleNamespace(_review_session_owner=owner, current_volume_index=2)
        check = InitialStateBuilder._algorithm_edit_allowed
        self.assertFalse(check(owner))
        self.assertFalse(check(pane))
        owner._algorithm_running_locked = False
        self.assertTrue(check(owner))
        self.assertTrue(check(pane))
        pane.current_volume_index = 1
        self.assertFalse(check(pane))
        self.assertFalse(check(owner, 1))
        self.assertFalse(InitialStateBuilder._algorithm_source_allowed(owner))
        owner._algorithm_internal_load = True
        self.assertTrue(InitialStateBuilder._algorithm_source_allowed(owner))

    def test_native_drag_cannot_bypass_model_lock(self):
        editor = SimpleNamespace(_algorithm_edit_allowed=lambda: False)
        drag = AxisHandleDrag(editor)
        self.assertFalse(drag.begin(0, (1, 1)))
        self.assertFalse(drag.update((2, 2)))
        self.assertFalse(drag.canvas_event(None, None))
        self.assertIsNone(drag.state)

    def test_wide_panel_does_not_collapse_an_already_expanded_pane(self):
        pane = object()
        review = SimpleNamespace(_expanded=pane, width=lambda: 400, toggle_pane=Mock())
        editor = SimpleNamespace(viewer_host=SimpleNamespace(width=lambda: 380),
            _review_window=review, _review_pane=pane)
        SynchronizedWorkspaceEditor._ensure_review_panel_width(editor, 520)
        review.toggle_pane.assert_not_called()

    def test_save_routes_to_correction_instead_of_accepted_source(self):
        callback = Mock()
        owner = SimpleNamespace(_algorithm_managed=True, _algorithm_running_locked=True,
                                _algorithm_save_callback=callback)
        self.assertTrue(InitialStateBuilder._algorithm_save_redirect(owner))
        callback.assert_not_called()
        owner._algorithm_running_locked = False
        self.assertTrue(InitialStateBuilder._algorithm_save_redirect(owner))
        callback.assert_called_once_with()


class LiveMonitorIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root / "raw"
        self.input.mkdir()
        for number in (1, 2, 3):
            tifffile.imwrite(self.input / f"t{number:03}.tif", np.ones((8, 12, 14), dtype=np.uint8))
        self.csv = self.root / "candidate.csv"
        self.csv.write_text("file,name,x,y,z,aRadius,bRadius,cRadius,cellId,parentId\n"
                            "t001.tif,A,6,5,3,2,2,1,A,\n"
                            "t001.tif,B,9,5,3,2,2,1,B,\n"
                            "t002.tif,A,6,5,3,2,2,1,A,\n"
                            "t002.tif,B,9,5,3,2,2,1,B,\n")
        self.original = self.csv.read_bytes()
        self.request = dict(request_id="review_f2", frame=2, session_dir=str(self.root),
            draft_csv=str(self.csv), input_dir=str(self.input), dataset="fixture",
            source_sha256=hashlib.sha256(self.original).hexdigest(),
            issues=[dict(cell_ids=["A"], reason="near_tie")])
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")})
        self.env.start()
        self.factory = patch("napari.Viewer", ModelViewer)
        self.factory.start()
        self.host = QtWidgets.QWidget()
        self.bridge = LiveMonitorViews(self.host)
        self.errors = []
        self.bridge.failed.connect(self.errors.append)

    def tearDown(self):
        if self.bridge.builder is not None:
            self.bridge.builder._close_approved = True
        self.bridge.shutdown()
        self.host.close()
        self.host.deleteLater()
        self.app.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.factory.stop()
        self.env.stop()
        self.temp.cleanup()

    def wait_for(self, predicate, seconds=20):
        deadline = time.monotonic() + seconds
        while not predicate() and not self.errors and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertEqual(self.errors, [])
        self.assertTrue(predicate(), "Timed out waiting for original synchronized views")

    def test_browsing_saved_csv_reuses_calibrated_views_and_limits_visible_frames(self):
        loaded, stages = [], []
        self.bridge.loaded.connect(loaded.append)
        self.bridge.loading.connect(stages.append)
        from celluniverse_napari_app.editor import initial_state_tool as editor
        parse = editor.prepare_gallery_result_csv
        parser_threads = []

        def record_parser(*args, **kwargs):
            parser_threads.append(threading.get_ident())
            return parse(*args, **kwargs)

        with patch("celluniverse_napari_app.runtime.assisted_run_controller.default_output_root",
                   return_value=self.root), patch("celluniverse_napari_app.runtime.assisted_run_controller._require_external"), \
             patch.object(editor, 'prepare_gallery_result_csv', side_effect=record_parser):
            with patch("celluniverse_napari_app.core.io.load_tif") as read_volume:
                self.bridge.set_snapshot(self.csv, self.input, 2)
                self.wait_for(lambda: loaded == [2])
                self.assertIsInstance(self.bridge.tree, LineageTreeWindow)
                self.assertIsNone(self.bridge.builder)
                self.assertIsNone(self.bridge.sync)
                read_volume.assert_not_called()
            self.bridge.open_sync()
            self.wait_for(lambda: self.bridge.sync is not None)
        self.assertEqual(len(parser_threads), 2)
        self.assertNotEqual(parser_threads[0], threading.get_ident())
        tree, sync = self.bridge.tree, self.bridge.sync
        self.assertTrue(any("lineage" in message.lower() for message in stages))
        self.assertTrue(any("3D renderer" in message for message in stages))
        self.bridge.set_snapshot(self.csv, self.input, 1)
        self.assertEqual(loaded, [2, 2, 1])
        self.assertIs(self.bridge.tree, tree)
        self.assertIs(self.bridge.sync, sync)
        self.assertEqual([pane.frame_index for pane in sync.panes], [0, None])
        self.assertEqual(self.bridge.builder.current_volume_index, 0)

    def test_pause_and_resume_preserve_unchanged_read_only_tree(self):
        self.bridge.set_snapshot(self.csv, self.input, 2)
        self.wait_for(lambda: self.bridge.tree is not None)
        request = dict(self.request, manual_pause=True, request_id="paused_f2", frame=2)
        with patch.object(self.bridge, "_update_tree") as rebuild:
            self.bridge.set_snapshot(self.csv, self.input, 2, request)
            self.assertEqual(self.bridge._latest[3], request)
            self.assertEqual(self.bridge._request, request)
            self.assertIsNone(self.bridge._pending_signature)
            self.bridge.set_snapshot(self.csv, self.input, 2)
            self.assertIsNone(self.bridge._request)
            self.assertIsNone(self.bridge._pending_signature)
            rebuild.assert_not_called()

    def test_close_during_volume_read_keeps_only_lineage_and_does_not_reopen(self):
        from celluniverse_napari_app.core import io
        entered, release = threading.Event(), threading.Event()
        original = io.load_tif

        def load_volume(path):
            entered.set()
            release.wait(5)
            return original(path)

        self.bridge.set_snapshot(self.csv, self.input, 2)
        self.wait_for(lambda: self.bridge.tree is not None)
        with patch.object(io, "load_tif", side_effect=load_volume):
            self.bridge.open_sync()
            self.wait_for(entered.is_set)
            self.bridge.set_snapshot(self.csv, self.input, 3)
            self.bridge.close_sync()
            release.set()
            self.wait_for(lambda: not self.bridge._tasks)
        self.assertFalse(self.bridge.sync_is_open())
        self.assertIsNone(self.bridge.builder)
        self.assertIsNone(self.bridge.sync)
        self.assertIsInstance(self.bridge.tree, LineageTreeWindow)
        self.assertEqual(self.bridge._frame, 3)

    def test_new_results_cannot_starve_the_first_tiff_read(self):
        from celluniverse_napari_app.core import io
        entered, release = threading.Event(), threading.Event()
        original = io.load_tif
        def load_volume(path):
            entered.set()
            release.wait(8)
            return original(path)

        ready = []
        self.bridge.loaded.connect(ready.append)
        self.bridge.open_sync()
        with patch.object(io, "load_tif", side_effect=load_volume) as read:
            self.bridge.set_snapshot(self.csv, self.input, 1)
            try:
                self.wait_for(entered.is_set)
                self.bridge.set_snapshot(self.csv, self.input, 2)
                self.bridge.set_snapshot(self.csv, self.input, 3)
                read.assert_called_once()
                self.assertEqual(len(self.bridge._tasks), 1)
            finally:
                release.set()
            self.wait_for(lambda: ready == [1, 3])
            read.assert_called_once()
        self.assertEqual(self.bridge.sync.timeline.range_text(), "2–3")

    def test_switching_dataset_invalidates_initial_read_and_its_queue(self):
        from celluniverse_napari_app.core import io
        entered, release = threading.Event(), threading.Event()
        original = io.load_tif
        def load_volume(path):
            if Path(path).parent == self.input:
                entered.set()
                release.wait(8)
            return original(path)

        other = self.root / "second"
        other.mkdir()
        for frame in (1, 2):
            tifffile.imwrite(other / f"t{frame:03}.tif", np.full((8, 12, 14), 9, dtype=np.uint8))
        ready = []
        self.bridge.loaded.connect(ready.append)
        self.bridge.open_sync()
        with patch.object(io, "load_tif", side_effect=load_volume):
            self.bridge.set_snapshot(self.csv, self.input, 1)
            try:
                self.wait_for(entered.is_set)
                self.bridge.set_snapshot(self.csv, self.input, 3)
                self.bridge.set_snapshot(self.csv, other, 2)
            finally:
                release.set()
            self.wait_for(lambda: not self.bridge._tasks and ready)
        self.wait_for(lambda: all(p.image is not None for p in self.bridge.sync.panes))
        self.assertEqual(ready, [2])
        self.assertEqual(self.bridge.sync.frame_numbers, [1, 2])
        self.assertEqual([int(p.image.data.flat[0]) for p in self.bridge.sync.panes], [9, 9])

    def test_queued_snapshot_continues_after_transient_initial_read_failure(self):
        from celluniverse_napari_app.core import io
        entered, release = threading.Event(), threading.Event()
        original = io.load_tif
        def load_volume(path):
            if not entered.is_set():
                entered.set()
                release.wait(8)
                raise OSError("temporary read failure")
            return original(path)

        ready, failures = [], []
        self.bridge.failed.disconnect(self.errors.append)
        self.bridge.failed.connect(failures.append)
        self.bridge.loaded.connect(ready.append)
        self.bridge.open_sync()
        with patch.object(io, "load_tif", side_effect=load_volume):
            self.bridge.set_snapshot(self.csv, self.input, 1)
            try:
                self.wait_for(entered.is_set)
                self.bridge.set_snapshot(self.csv, self.input, 3)
            finally:
                release.set()
            self.wait_for(lambda: ready == [3])
        self.assertEqual(len(failures), 1)
        self.assertIn("temporary read failure", failures[0])
        self.assertEqual(self.bridge.sync.timeline.range_text(), "2–3")

    def test_live_accepted_frames_refresh_both_existing_editors_and_latest_data(self):
        from celluniverse_napari_app.core import io
        for frame in (1, 2, 3):
            tifffile.imwrite(self.input / f"t{frame:03}.tif", np.full((8, 12, 14), frame, dtype=np.uint8))
        self.bridge.open_sync()
        self.bridge.set_snapshot(self.csv, self.input, 2)
        self.wait_for(lambda: self.bridge.sync and all(p.image is not None for p in self.bridge.sync.panes))
        previous = self.bridge.sync
        editors = [p.editor for p in previous.panes]
        next_csv = self.root / "next.csv"
        next_csv.write_text(self.csv.read_text().replace("t002.tif,A,6", "t002.tif,A,7")
                            + "t003.tif,C,10,4,2,2,2,1,C,A\n")
        with patch.object(io, "load_tif", side_effect=AssertionError("Reread the first TIFF")), \
             patch.object(previous, "close", wraps=previous.close) as close:
            self.bridge.set_snapshot(next_csv, self.input, 3)
            self.wait_for(lambda: self.bridge._frame == 3)
            close.assert_not_called()
        self.assertIs(previous, self.bridge.sync)
        self.assertEqual(editors, [pane.editor for pane in previous.panes])
        self.assertEqual([pane.frame_index for pane in previous.panes], [1, 2])
        self.assertEqual([int(pane.image.data[0, 0, 0]) for pane in previous.panes], [2, 3])
        self.assertEqual(previous.panes[0].editor.cells[0].x, 7)
        self.assertEqual([cell.name for cell in previous.panes[1].editor.cells], ["C"])
        self.assertEqual(previous.frame_numbers, [1, 2, 3])
        self.assertEqual(previous.timeline.range_text(), "2–3")
        self.assertEqual(len(self.bridge.tree.cards), 5)
        self.assertIsNone(self.bridge._draft)

    def test_unreadable_new_frame_keeps_previous_range_and_does_not_report_ready(self):
        ready = []
        self.bridge.loaded.connect(ready.append)
        self.bridge.open_sync()
        self.bridge.set_snapshot(self.csv, self.input, 2)
        self.wait_for(lambda: ready == [2])
        before = self.bridge.sync
        bad = self.input / "t003.tif"
        tifffile.imwrite(bad, np.ones((3, 4, 5), dtype=np.uint8))
        self.bridge.set_snapshot(self.csv, self.input, 3)
        deadline = time.monotonic() + 5
        while not self.errors and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.001)
        self.assertIn("same shape", self.errors.pop())
        self.assertEqual(ready, [2])
        self.assertEqual(before.frame_numbers, [1, 2])
        self.assertEqual(len(before.store.paths), 2)
        tifffile.imwrite(bad, np.full((8, 12, 14), 3, dtype=np.uint8))
        self.bridge.set_snapshot(self.csv, self.input, 3)
        self.wait_for(lambda: ready == [2, 3])
        self.assertIs(before, self.bridge.sync)
        self.assertEqual(int(before.panes[1].image.data[0, 0, 0]), 3)

    def test_history_survives_navigation_during_read_and_burst_of_new_results(self):
        from celluniverse_napari_app.editor import initial_state_tool as tool
        for frame in range(1, 7):
            tifffile.imwrite(self.input / f"t{frame:03}.tif", np.full((8, 12, 14), frame, dtype=np.uint8))
        self.csv.write_text(self.csv.read_text() + "".join(
            f"t{frame:03}.tif,C{frame},6,5,3,2,2,1,C{frame},A\n" for frame in range(3, 7)))
        ready = []
        self.bridge.loaded.connect(ready.append)
        self.bridge.open_sync()
        self.bridge.set_snapshot(self.csv, self.input, 3)
        self.wait_for(lambda: ready == [3] and all(p.image is not None for p in self.bridge.sync.panes))
        sync = self.bridge.sync
        entered, release = threading.Event(), threading.Event()
        read = tool._read_compatible_sequence_frame
        def slow_read(path, *args):
            if path.name == "t004.tif":
                entered.set()
                release.wait(8)
            return read(path, *args)

        with patch.object(tool, "_read_compatible_sequence_frame", side_effect=slow_read):
            self.bridge.set_snapshot(self.csv, self.input, 4)
            try:
                self.wait_for(entered.is_set)
                sync.show_range(0)
                self.wait_for(lambda: [p._image_frame_index for p in sync.panes] == [0, 1])
                sync.select_cell(0, 1)
                picks = sync.selected_objects()
                self.assertTrue(picks)
                sync.panes[0].viewer.camera.zoom = 2.3
                self.bridge.set_snapshot(self.csv, self.input, 5)
                self.bridge.set_snapshot(self.csv, self.input, 6)
                self.assertEqual(sync.frame_numbers, [1, 2, 3])
                self.assertEqual(ready, [3])
            finally:
                release.set()
            self.wait_for(lambda: ready == [3, 4, 6])
        self.assertEqual(sync.timeline.range_text(), "1–2")
        self.assertEqual(sync.timeline.maximum(), 4)
        self.assertEqual(sync.frame_numbers, list(range(1, 7)))
        self.assertEqual(sync.selected_objects(), picks)
        self.assertEqual(sync.panes[0].viewer.camera.zoom, 2.3)
        self.assertEqual([int(p.image.data.flat[0]) for p in sync.panes], [1, 2])
        self.assertTrue(sync._frame_notice.isVisible())
        self.assertIn("Frame 6 is ready", sync._frame_notice.text())
        self.assertIsNone(self.app.activeModalWidget())
        self.assertTrue(sync.panes[1].editor._gallery_ring_cache_by_index[5][2][0])
        self.assertEqual(int(sync.store.peek(5).flat[0]), 6)
        sync.timeline.setValue(sync.timeline.maximum())
        sync.finish_timeline_seek()
        self.wait_for(lambda: [p._image_frame_index for p in sync.panes] == [4, 5])
        self.assertEqual([p.editor.cells[0].name for p in sync.panes], ["C5", "C6"])

    def test_tree_record_opens_fullscreen_and_focuses_after_loading(self):
        from PyQt5 import QtTest
        self.bridge.set_snapshot(self.csv, self.input, 2, self.request)
        self.wait_for(lambda: self.bridge.tree is not None)
        self.bridge.open_lineage()
        self.app.processEvents()
        tree = self.bridge.tree
        record = next(key for key in tree.cards if key[1:] == (1, 0))
        tree.cards[record].setSelected(True)
        self.assertIsNone(self.bridge.sync)
        self.assertFalse(self.bridge.sync_is_open())
        tree.actual_size()
        position = tree.view.mapFromScene(tree.positions[record])
        with patch.object(SynchronizedReviewWindow, "show_lineage_record", autospec=True) as focus:
            QtTest.QTest.mouseClick(tree.view.viewport(), QtCore.Qt.LeftButton, pos=position)
            self.wait_for(lambda: focus.called)
            focus.assert_called_once_with(self.bridge.sync, 1, 0)
        self.assertTrue(self.bridge.sync_is_open())

    def test_return_to_monitor_with_detached_lineage_and_new_frames(self):
        self.host.open_page = Mock()
        self.bridge.set_snapshot(self.csv, self.input, 2, self.request)
        self.wait_for(lambda: self.bridge.tree is not None)
        self.bridge.open_lineage()
        self.bridge.open_sync()
        self.wait_for(lambda: self.bridge.sync is not None)
        tree = self.bridge.tree
        self.assertTrue(tree.isVisible())
        self.assertTrue(tree.monitor_button.isVisible())
        self.assertFalse(tree.isFullScreen())
        self.assertFalse(self.host.isVisible())
        with patch.object(self.bridge, "has_unsaved_correction", return_value=True), \
             patch.object(self.bridge, "_choose_snapshot_action", return_value="cancel"):
            self.bridge.sync.return_button.click()
            self.app.processEvents()
        self.assertTrue(self.bridge.sync_is_open())
        self.host.open_page.assert_not_called()
        self.bridge.sync.return_button.click()
        self.wait_for(lambda: self.host.isActiveWindow())
        self.host.open_page.assert_called_once_with("monitor")
        self.assertTrue(self.host.isVisible())
        self.assertFalse(self.bridge.sync_is_open())
        self.bridge.set_snapshot(self.csv, self.input, 3)
        self.wait_for(lambda: self.bridge._frame == 3 and not self.bridge._tasks)
        self.assertTrue(tree.isVisible())
        self.assertIs(self.bridge.tree, tree)
        self.assertIsNone(self.bridge.sync)
        self.assertIsNone(self.bridge.builder)
        self.assertFalse(self.bridge.sync_is_open())
        self.assertTrue(self.host.isActiveWindow())
        self.host.showMinimized()
        tree.monitor_button.click()
        self.wait_for(lambda: self.host.isActiveWindow() and not self.host.isMinimized())
        self.assertTrue(tree.isVisible())

    def test_clearing_session_during_tiff_read_ignores_result_and_allows_next_run(self):
        from celluniverse_napari_app.core import io
        entered, release = threading.Event(), threading.Event()
        original = io.load_tif

        def load_slowly(path):
            entered.set()
            release.wait(8)
            return original(path)

        self.bridge.set_snapshot(self.csv, self.input, 2)
        self.wait_for(lambda: self.bridge.tree is not None)
        self.bridge.open_lineage()
        with patch.object(io, "load_tif", side_effect=load_slowly):
            self.bridge.open_sync()
            try:
                self.wait_for(entered.is_set)
                self.bridge.clear_session()
                self.assertIsNone(self.bridge._latest)
                self.assertIsNone(self.bridge.tree)
                self.assertFalse(self.bridge._fullscreen)
                self.assertFalse(self.bridge.sync_is_open())
                self.assertFalse(self.bridge.lineage_source.volume_paths)
                self.bridge.set_snapshot(self.csv, self.input, 1)
            finally:
                release.set()
            self.wait_for(lambda: self.bridge._frame == 1 and not self.bridge._tasks)
        self.assertIsInstance(self.bridge.tree, LineageTreeWindow)
        self.assertIsNone(self.bridge.builder)
        self.assertIsNone(self.bridge.sync)

    def test_collapsed_tree_defers_scene_until_expanded(self):
        loaded = []
        self.bridge.loaded.connect(loaded.append)
        self.bridge.set_tree_visible(False)
        self.bridge.set_snapshot(self.csv, self.input, 1)
        self.wait_for(lambda: loaded == [1])
        self.assertIsNone(self.bridge.tree)
        self.bridge.set_snapshot(self.csv, self.input, 2)
        self.wait_for(lambda: loaded == [1, 2])
        self.assertIsNone(self.bridge.tree)
        self.bridge.set_tree_visible(True)
        tree = self.bridge.tree
        self.assertEqual(len(tree.cards), 4)
        self.assertFalse(tree.show_labels.isChecked())
        self.assertFalse(tree.view.labels_visible)
        tree.show_labels.click()
        self.assertTrue(tree.view.labels_visible)
        with patch.object(tree, "refresh_from_model", wraps=tree.refresh_from_model) as refresh:
            self.bridge.set_tree_visible(False)
            self.bridge.set_snapshot(self.csv, self.input, 2, self.request)
            self.wait_for(lambda: len(loaded) == 3)
            refresh.assert_not_called()
            self.bridge.set_tree_visible(True)
            refresh.assert_called_once()
            self.assertTrue(tree.view.labels_visible)

    def test_manual_pause_can_edit_both_panes_and_save_shorter_verified_prefix_with_shortcut(self):
        import csv
        from PyQt5 import QtTest
        content = self.csv.read_text()
        self.csv.write_text(content + "t003.tif,A,6,5,3,2,2,1,A,\n")
        original = self.csv.read_bytes()
        request = dict(self.request, request_id="paused_f3", frame=3, manual_pause=True,
                       dataset="Pos4", source_sha256=hashlib.sha256(original).hexdigest(), issues=[])
        saved = []
        self.bridge.reviewed_prefix_saved.connect(lambda *args: saved.append(args))
        self.bridge.open_sync()
        with patch("celluniverse_napari_app.runtime.assisted_run_controller.default_output_root", return_value=self.root), \
                patch("celluniverse_napari_app.runtime.assisted_run_controller._require_external"):
            self.bridge.set_snapshot(self.csv, self.input, 3)
            self.wait_for(lambda: self.bridge.sync is not None)
        sync = self.bridge.sync
        sync.show_range(0)
        self.wait_for(lambda: all(p.image is not None and p._image_frame_index == i for i, p in enumerate(sync.panes)))
        left = sync.panes[0]
        event = SimpleNamespace(type="mouse_press", button=1, position=(3., 5., 6.),
                                view_direction=(1., 0., 0.), dims_displayed=(0, 1, 2), modifiers=())
        left.editor._napari_auto_mouse_gate(left.viewer, event)
        self.assertEqual(sync.selected_objects(), [(0, 0)])
        left.editor.nudge_selected(dx=2)
        self.assertEqual(left.editor.cells[0].x, 6)
        self.assertFalse(self.bridge.has_unsaved_correction())
        self.bridge.set_running_locked(False)
        self.bridge.set_snapshot(self.csv, self.input, 3, request)
        self.wait_for(lambda: self.bridge._draft is not None and self.bridge._pending_signature is None)
        self.assertIs(self.bridge.sync, sync)
        self.assertEqual(sync.timeline.range_text(), "1–2")
        for i, pane in enumerate(sync.panes):
            self.assertTrue(pane.editor._algorithm_edit_allowed())
            pane.editor._select_existing_cell(0)
            pane.editor.x_spin.setValue(8 + i)
            self.assertEqual(pane.editor.cells[0].x, 8 + i)
        self.assertEqual(sync.selected_objects(), [(0, 0), (1, 0)])
        sync.link_button.click()
        self.assertEqual(sync.selected_objects(), [])
        self.assertIn((0, 1), self.bridge.builder._gt_link_edges)
        sync.panes[0].editor._select_existing_cell(0)
        with patch.object(QtWidgets.QInputDialog, "getInt", return_value=(2, True)) as choose:
            QtTest.QTest.keyClick(sync.shell_width_slider, QtCore.Qt.Key_S, QtCore.Qt.ControlModifier)
            self.assertEqual(choose.call_count, 1)
            self.assertEqual(choose.call_args.args[3], 2)
        self.assertFalse(self.errors, self.errors)
        self.assertEqual(len(saved), 1)
        path, cutoff, digest, directory = saved[0]
        self.assertEqual(cutoff, 2)
        self.assertIn("1~2✅Pos4_", Path(path).name)
        self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), digest)
        with Path(path).open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({r["file"] for r in rows}, {"t001.tif", "t002.tif"})
        self.assertEqual([float(r["x"]) for r in rows if r["name"] == "A"], [8, 9])
        self.assertEqual(self.csv.read_bytes(), original)
        self.assertFalse(self.bridge.has_unsaved_correction())
        # Save and continue uses the full accepted snapshot even if the user
        # previously saved a shorter prefix or is viewing an earlier pair.
        sync.panes[1].editor._select_existing_cell(0)
        sync.panes[1].editor.x_spin.setValue(12)
        self.assertTrue(self.bridge.has_unsaved_correction())
        with patch.object(QtWidgets.QInputDialog, "getInt", side_effect=AssertionError("already confirmed frame 3")):
            self.assertTrue(self.bridge.save_correction(cutoff=3))
        new_path, cutoff, digest, _ = saved[-1]
        self.assertEqual(cutoff, 3)
        data = Path(new_path).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
        rows = list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
        self.assertEqual({r["file"] for r in rows}, {"t001.tif", "t002.tif", "t003.tif"})
        self.assertEqual([float(r["x"]) for r in rows if r["file"] == "t002.tif" and r["name"] == "A"], [12])
        self.assertEqual(self.csv.read_bytes(), original)

    def test_real_original_views_readonly_review_save_and_resume(self):
        loaded = []
        self.bridge.loaded.connect(loaded.append)
        self.host.settings = QtCore.QSettings(str(self.root / "initializer.ini"), QtCore.QSettings.IniFormat)
        dataset_key = hashlib.sha256(str(self.input.resolve()).encode()).hexdigest()[:24]
        self.host.settings.setValue("dataset_display/" + dataset_key, json.dumps({
            "raw_display_version": 2, "contrast_low": 0., "contrast_high": 2044.,
            "gamma": .4264258555, "colormap": "viridis"}))
        self.bridge.open_sync()
        self.bridge.set_snapshot(self.csv, self.input, 2, self.request)
        self.wait_for(lambda: loaded == [2])
        self.assertIsInstance(self.bridge.tree, LineageTreeWindow)
        self.assertIsInstance(self.bridge.sync, SynchronizedReviewWindow)
        self.assertTrue(all(isinstance(pane, EditorReviewPane) for pane in self.bridge.sync.panes))
        self.assertTrue(self.bridge.tree._monitor_embedded)
        self.wait_for(lambda: all(pane.image is not None for pane in self.bridge.sync.panes))
        builder = self.bridge.builder
        self.assertEqual([path.name for path in builder.volume_paths], ["t001.tif", "t002.tif"])
        self.assertIsNone(builder.napari_viewer, "The hidden owner should not allocate a third renderer")
        for item in self.bridge.sync.panes:
            self.assertAlmostEqual(item.image.gamma, .4264258555)
            self.assertEqual(tuple(item.image.contrast_limits), (0., 2044.))
            self.assertTrue(item.editor.control_panel.isHidden())
            self.assertIs(item.editor.control_panel.parent(), item.editor)
            self.assertTrue(item.editor.control_panel_toggle_button.isVisibleTo(item.editor))
        self.assertTrue(self.bridge.sync.return_button.isEnabled())
        self.assertTrue(self.bridge.sync.guide_button.isEnabled())
        before = builder._sequence_editable_cells_by_index[1][0].x
        pane = self.bridge.sync.panes[1].editor
        pane._select_existing_cell(0)
        pane.nudge_selected(dx=2)
        self.assertEqual(pane.cells[0].x, before)
        self.assertFalse(builder.load_initial_csv(self.csv))
        self.assertFalse(builder.run_auto_detect_cells())
        self.assertFalse(builder.open_auto_lineage())
        self.assertFalse(builder.control_sections["auto_detection"].body.isEnabled())
        self.bridge._sync_suspects()
        self.assertIn("Algorithm uncertainty - inspect before continuing", pane.napari_viewer.layers)
        self.bridge.set_running_locked(False)
        self.bridge.sync.panes[0].editor._select_existing_cell(0)
        self.bridge.sync.panes[0].editor.nudge_selected(dx=2)
        self.assertEqual(builder._sequence_editable_cells_by_index[0][0].x, before)
        pane._select_existing_cell(1)
        pane.control_panel_toggle_button.click()
        self.assertTrue(pane._control_panel_visible)
        self.assertTrue(self.bridge.sync.panes[0].editor.control_panel.isHidden())
        pane.control_panel_toggle_button.click()
        self.assertFalse(pane._control_panel_visible)
        pane.x_spin.setValue(10)
        self.assertEqual(pane.cells[1].x, 10)
        self.assertEqual(pane.cells[0].x, before)
        self.assertTrue(self.bridge.has_unsaved_correction())
        signature = self.bridge._signature
        with patch.object(self.bridge, "_choose_snapshot_action", return_value="cancel"):
            self.bridge.set_snapshot(self.csv, self.input, 1, request=None)
        self.assertEqual(self.bridge._signature, signature)
        self.assertEqual(self.bridge._request["request_id"], "review_f2")
        self.assertEqual(pane.cells[1].x, 10)
        saved = []
        self.bridge.correction_saved_for_request.connect(lambda *args: saved.append(args))
        self.bridge.save_correction()
        self.assertEqual(len(saved), 1)
        path, token, session = saved[0]
        self.assertEqual(token, "review_f2")
        self.assertEqual(session, str(self.root.resolve()))
        self.assertTrue(Path(path).is_file())
        self.assertEqual(self.csv.read_bytes(), self.original)
        self.assertNotEqual(Path(path).read_bytes(), self.original)
        self.assertFalse(self.bridge.has_unsaved_correction())
        pane.x_spin.setValue(11)
        self.assertTrue(self.bridge.has_unsaved_correction())
        with patch.object(self.bridge, "_choose_snapshot_action", return_value="discard"):
            self.assertTrue(self.bridge.prepare_for_snapshot_change())
        self.assertEqual(pane.cells[1].x, 10)
        self.assertFalse(self.bridge.has_unsaved_correction())
        original_sync = self.bridge.sync
        self.bridge.open_sync()
        self.assertIs(self.bridge.sync, original_sync)
        self.assertTrue(self.bridge._window.isMaximized())
        self.assertFalse(self.bridge._window.isFullScreen())
        self.assertIsInstance(original_sync.navigation_widget.layout(), QtWidgets.QHBoxLayout)
        self.assertIsInstance(original_sync.actions_group.layout(), QtWidgets.QHBoxLayout)
        self.assertEqual(original_sync.link_button.text(), "Link")
        self.assertEqual(original_sync.outline_title.text(), "Outline")
        self.bridge.set_running_locked(True)
        pane.nudge_selected(dx=2)
        self.assertEqual(pane.cells[1].x, 10)
        self.assertEqual(pane.cells[0].x, before)
        self.bridge.sync.link_selected()
        self.assertEqual(self.csv.read_bytes(), self.original)
        self.assertTrue(self.bridge.prepare_for_application_close())
        self.assertIsNotNone(self.bridge.builder, "Exit preparation must not destroy a live workspace")
        self.bridge.set_running_locked(False)
        pane.x_spin.setValue(12)
        with patch.object(self.bridge, "_choose_snapshot_action", return_value="cancel"):
            self.bridge.sync.return_button.click()
        self.assertTrue(self.bridge.sync_is_open())
        with patch.object(self.bridge, "_choose_snapshot_action", return_value="save"):
            self.bridge.close_sync()
        self.assertFalse(self.bridge.sync_is_open())
        self.assertIsNone(self.bridge.builder)
        self.assertIsNone(self.bridge.sync)
        self.assertFalse(self.bridge._overlay_timer.isActive())
        self.wait_for(lambda: self.bridge._signature is not None)
        self.bridge.begin_review(self.request)
        self.wait_for(lambda: self.bridge.sync is not None)
        self.assertEqual(self.bridge.sync.panes[1].editor.cells[1].x, 12)
        self.assertEqual(self.csv.read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main()
