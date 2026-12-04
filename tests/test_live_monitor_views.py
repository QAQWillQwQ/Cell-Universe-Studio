from __future__ import annotations

import hashlib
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
        expand = Mock()
        review = SimpleNamespace(_expanded=pane, width=lambda: 400, toggle_pane=Mock())
        editor = SimpleNamespace(viewer_host=SimpleNamespace(width=lambda: 380),
            _review_window=review, _review_pane=pane,
            _review_session_owner=SimpleNamespace(_algorithm_expand_callback=expand))
        SynchronizedWorkspaceEditor._ensure_review_panel_width(editor, 520)
        review.toggle_pane.assert_not_called()
        expand.assert_called_once_with()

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
            self.bridge.set_snapshot(self.csv, self.input, 2)
            self.wait_for(lambda: loaded == [2])
        self.assertEqual(len(parser_threads), 1)
        self.assertNotEqual(parser_threads[0], threading.get_ident())
        tree, sync = self.bridge.tree, self.bridge.sync
        self.assertTrue(any("lineage" in message.lower() for message in stages))
        self.assertTrue(any("3D renderer" in message for message in stages))
        self.bridge.set_snapshot(self.csv, self.input, 1)
        self.assertEqual(loaded, [2, 1])
        self.assertIs(self.bridge.tree, tree)
        self.assertIs(self.bridge.sync, sync)
        self.assertEqual([pane.frame_index for pane in sync.panes], [0, None])
        self.assertEqual(self.bridge.builder.current_volume_index, 0)

    def test_real_original_views_readonly_review_save_and_resume(self):
        loaded = []
        self.bridge.loaded.connect(loaded.append)
        self.bridge.set_snapshot(self.csv, self.input, 2, self.request)
        self.wait_for(lambda: loaded == [2])
        self.assertIsInstance(self.bridge.tree, LineageTreeWindow)
        self.assertIsInstance(self.bridge.sync, SynchronizedReviewWindow)
        self.assertTrue(all(isinstance(pane, EditorReviewPane) for pane in self.bridge.sync.panes))
        self.assertTrue(self.bridge.tree._monitor_embedded)
        self.assertTrue(self.bridge.sync._monitor_embedded)
        self.wait_for(lambda: all(pane.image is not None for pane in self.bridge.sync.panes))
        builder = self.bridge.builder
        self.assertEqual([path.name for path in builder.volume_paths], ["t001.tif", "t002.tif"])
        self.assertIsNone(builder.napari_viewer, "The hidden owner should not allocate a third renderer")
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
        self.assertIs(self.bridge._bound_editor, pane)
        self.assertIs(pane.control_panel.parent(), self.bridge.controls_widget)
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
        # Fullscreen keeps the same real editor and restores it on close.
        original_sync = self.bridge.sync
        self.bridge.open_sync()
        self.assertIn(original_sync, self.bridge._fullscreen)
        original_sync.close()
        self.assertNotIn(original_sync, self.bridge._fullscreen)
        self.assertIs(self.bridge.sync, original_sync)
        self.assertFalse(original_sync._closed)
        # Original shared actions remain reachable inside a narrow embedded
        # workspace; compact icons wrap and the timeline gets its own row.
        original_sync.resize(500, 650)
        original_sync._position_review_chrome()
        for group in original_sync.toolbar_groups:
            origin = group.mapTo(original_sync, QtCore.QPoint())
            self.assertGreaterEqual(origin.x(), 0)
            self.assertLessEqual(origin.x() + group.width(), original_sync.width())
        self.assertLessEqual(original_sync.navigation_widget.geometry().right(), original_sync.width())
        for button in original_sync.actions_group.findChildren(QtWidgets.QAbstractButton):
            if not button.isHidden():
                self.assertTrue(button.property("compactNativeIcon"))
                self.assertTrue(button.toolTip())
        self.bridge.set_running_locked(True)
        pane.nudge_selected(dx=2)
        self.assertEqual(pane.cells[1].x, 10)
        self.assertEqual(pane.cells[0].x, before)
        self.bridge.sync.link_selected()
        self.assertEqual(self.csv.read_bytes(), self.original)
        self.assertTrue(self.bridge.prepare_for_application_close())
        self.assertIsNotNone(self.bridge.builder, "Exit preparation must not destroy a live workspace")


if __name__ == "__main__":
    unittest.main()
