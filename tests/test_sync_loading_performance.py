"""Frame changes reuse live models, one publication, and bounded shared TIFFs."""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from qtpy import QtCore, QtGui, QtTest, QtWidgets

import test_synced_workspace_parity as fixtures
from celluniverse_napari_app.editor.initial_state_tool import TiffSequenceStore
from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow


def test_hidden_native_layer_settings_are_built_on_demand():
    from napari.components import ViewerModel
    from napari._qt.layer_controls.qt_layer_controls_container import QtLayerControlsContainer
    from celluniverse_napari_app.editor.synced_review import _ReviewLayerControls

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    viewer = ViewerModel()
    controls = QtLayerControlsContainer(viewer)
    lazy = _ReviewLayerControls(controls)
    first = viewer.add_image(np.zeros((4, 4)))
    second = viewer.add_points([[1, 2]])
    unused = viewer.add_points([[3, 3]])
    viewer.layers.remove(unused)
    viewer.layers.selection.active = second
    assert not controls.widgets
    controls.show()
    app.processEvents()
    assert set(controls.widgets) == {second}
    assert controls.currentWidget() is controls.widgets[second]
    controls.hide()
    viewer.layers.selection.active = first
    assert first not in controls.widgets
    controls.show()
    app.processEvents()
    assert controls.currentWidget() is controls.widgets[first]
    viewer.layers.remove(first)
    assert first not in controls.widgets
    viewer.layers.selection.active = None
    assert controls.currentWidget() is controls.empty_widget
    controls.close()
    assert lazy.parent() is controls


class SyncLoadingTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedWorkspaceParityTests.setUpClass.__func__)
    setUp = fixtures.SyncedWorkspaceParityTests.setUp
    tearDown = fixtures.SyncedWorkspaceParityTests.tearDown

    def test_tree_pick_reuses_displayed_frame_pair(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.window.show_lineage_record(1, 0)
        with patch.object(self.window, 'show_range', wraps=self.window.show_range) as seek:
            self.window.show_lineage_record(1, 0)
            seek.assert_not_called()
            self.assertEqual(self.window.selected_objects(), [(1, 0)])
            self.window.show_lineage_record(3, 0)
            seek.assert_called_once()
            self.assertEqual(self.window.selected_objects(), [(3, 0)])

    def test_visible_review_drops_superseded_tree_frames_before_publication(self):
        self.window = SynchronizedReviewWindow(self.owner, 2, progress=lambda _: None)
        self.window.show()
        with patch.object(self.window.panes[0], 'set_volume',
                          wraps=self.window.panes[0].set_volume) as left, patch.object(
                self.window.panes[1], 'set_volume', wraps=self.window.panes[1].set_volume) as right:
            self.window.show_lineage_record(1, 0)
            self.window.show_lineage_record(3, 0)
            left.assert_not_called()
            right.assert_not_called()
            for _ in range(30):
                QtTest.QTest.qWait(10)
                if right.called:
                    break
            left.assert_called_once()
            right.assert_called_once()
            self.assertEqual([p._image_frame_index for p in self.window.panes], [3, 4])
            self.assertEqual(self.window.selected_objects(), [(3, 0)])
            self.assertTrue(self.window.panes[0]._selection_layer.visible)
            cell = self.window.review_cells[3][0]
            center = np.asarray((cell.z, cell.y, cell.x)) * self.owner._layer_scale()
            for pane in self.window.panes:
                np.testing.assert_allclose(pane.viewer.camera.center, center)

    def test_startup_reports_each_view_and_reuses_existing_window(self):
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
        stages = []
        self.window = SynchronizedReviewWindow(self.owner, 2, progress=stages.append)
        self.assertTrue(any('View 1 of 2' in text for text in stages))
        self.assertTrue(any('View 2 of 2' in text for text in stages))
        self.assertIn('Loading first frames', stages[-1])
        self.owner._synced_review_window = self.window
        with patch.object(self.window, 'open_maximized') as opened, patch(
                'celluniverse_napari_app.editor.synced_review.SynchronizedReviewWindow',
                side_effect=AssertionError('Must reuse existing renderers')):
            InitialStateBuilder.open_synced_review(self.owner, 2)
        opened.assert_called_once()

    def test_lineage_event_can_show_nonadjacent_frames_without_relinking(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.window.show_lineage_event((0, 0), [(3, 0)])
        self.assertEqual([p.frame_index for p in self.window.panes], [0, 3])
        self.assertEqual(self.window.selected_objects(), [(0, 0), (3, 0)])
        self.assertEqual('Recorded continuation', self.window.status.text())
        self.window.show_range(1)
        self.assertEqual([p.frame_index for p in self.window.panes], [1, 2])

    def test_diagnostic_snapshot_and_selection_instrumentation_preserve_layers(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.window.show()
        self.window.annotation_mode.setChecked(True)
        self.window.select_cell(0, 0)
        images = [pane.image for pane in self.window.panes]
        with patch('celluniverse_napari_app.editor.synced_review.record_event') as logged:
            self.window._log_performance_state()
            self.window._log_performance_state()
            logged.assert_called_once()
            self.window._last_state_at -= 60
            self.window._log_performance_state()
            self.assertEqual(logged.call_count, 2)
            self.window.panes[0].viewer.camera.zoom *= 1.05
            self.window._log_performance_state()
            self.assertEqual(logged.call_count, 3)
        self.assertEqual(logged.call_args.args[0], 'sync_review_performance_state')
        self.assertEqual(len(logged.call_args.kwargs['panes']), 2)
        for pane, image in zip(self.window.panes, images):
            self.assertIs(pane.image, image)
        self.assertEqual(self.window.selected_objects(), [(0, 0)])

    def test_each_pane_keeps_its_image_and_publishes_cells_once_per_seek(self):
        for count in (2, 4):
            self.window = SynchronizedReviewWindow(self.owner, count)
            images = [pane.image for pane in self.window.panes]
            calls = []
            patches = []
            for pane in self.window.panes:
                replacement = patch.object(pane.editor, '_sync_napari_cells',
                                           wraps=pane.editor._sync_napari_cells)
                calls.append(replacement.start())
                patches.append(replacement)
            try:
                self.window.show_range(1)
                self.assertEqual([call.call_count for call in calls], [1] * count)
                for pane, image in zip(self.window.panes, images):
                    self.assertIs(pane.image, image)
                    self.assertIs(image.data, self.owner._sequence_store.peek(pane.frame_index))
                    self.assertNotIn('Display error', pane.label.text())
            finally:
                for replacement in patches:
                    replacement.stop()
                self.window.close()
                self.window.deleteLater()
                self.window = None
                self.app.processEvents()

    def test_arrows_drive_the_shared_timeline_without_stealing_focus(self):
        self.window = SynchronizedReviewWindow(self.owner, 2)
        self.window.show()
        self.window.activateWindow()
        canvas = self.window.panes[0].viewer.window.qt_viewer.canvas.native
        canvas.setFocusPolicy(QtCore.Qt.StrongFocus)
        canvas.setFocus()
        self.app.processEvents()
        for value in (1, 2, 3):
            QtTest.QTest.keyClick(self.app.focusWidget(), QtCore.Qt.Key_Right)
            self.window.show_range(self.window.timeline.value())
            self.assertEqual(self.window.timeline.value(), value)
            self.assertIs(self.app.focusWidget(), canvas)
        entry = self.window.panes[0].editor.tif_path
        entry.setText('abc')
        entry.setFocus()
        QtTest.QTest.keyClick(entry, QtCore.Qt.Key_Left)
        self.assertEqual(self.window.timeline.value(), 2)
        self.assertIs(self.app.focusWidget(), entry)
        self.assertEqual(entry.text(), 'abc')
        self.window.frame_input.setText('2')
        QtTest.QTest.keyClick(self.window.frame_input, QtCore.Qt.Key_Return)
        self.window.show_range(self.window.timeline.value())
        self.assertEqual(self.window.timeline.value(), 1)
        self.assertEqual(self.window.panes[0].frame_index, 1)
        self.window.toggle_playback()
        self.window.frame_input.setFocus()
        self.window.frame_input.setText('5')
        QtTest.QTest.keyClick(self.window.frame_input, QtCore.Qt.Key_Return)
        self.assertFalse(self.window._playback_timer.isActive())
        self.assertEqual(self.window.timeline.value(), 3)
        self.assertEqual(self.window.frame_input.text(), '4')
        self.window.frame_input.setFocus()
        self.window.frame_input.setText('5')
        QtTest.QTest.keyClick(self.window.frame_input, QtCore.Qt.Key_Return)
        self.assertEqual(self.window.frame_input.text(), '4')
        self.window.frame_input.setFocus()
        self.window.frame_input.setText('2')
        with patch.object(self.window, 'escape') as escape:
            QtTest.QTest.keyClick(self.window.frame_input, QtCore.Qt.Key_Escape)
            escape.assert_not_called()
            self.assertEqual(self.window.frame_input.text(), '4')
        menu = QtWidgets.QMenu(self.window)
        with patch.object(QtWidgets.QApplication, 'activePopupWidget', return_value=menu):
            event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Right, QtCore.Qt.NoModifier)
            self.assertFalse(self.window.eventFilter(self.window.timeline, event))
            self.assertEqual(self.window.timeline.value(), 3)

    def test_gallery_preload_uses_raw_resolution_and_rejects_old_dataset_completion(self):
        volume = np.ones((8, 12, 14), dtype=np.uint8)
        store = TiffSequenceStore(self.owner.volume_paths, volume, preview_factor=2)
        self.owner._sequence_store = store
        self.owner._gallery_result_frame_indices = (0, 1, 2)
        with patch('celluniverse_napari_app.editor.initial_state_tool._read_compatible_sequence_frame',
                   return_value=volume.copy()) as reader:
            self.owner._warm_gallery_playback_cache()
            self.owner._gallery_cache_warm_thread_pool.waitForDone()
            self.app.processEvents()
            self.assertEqual(reader.call_count, 2)
            self.assertFalse(self.owner._gallery_cache_warm_pending)
            self.assertEqual(store.peek(2).shape, volume.shape)
        self.owner._gallery_cache_warm_pending = {2}
        self.owner._on_gallery_frame_warmed(self.owner._gallery_cache_warm_generation - 1, 2, volume, None)
        self.assertEqual(self.owner._gallery_cache_warm_pending, {2})
        self.owner._gallery_cache_warm_pending.clear()
        self.owner._clear_gallery_result_cells()
        self.assertFalse(store._preloaded_indices)
        self.owner._close_approved = True
        with patch.object(self.owner._gallery_cache_warm_thread_pool, 'clear',
                          wraps=self.owner._gallery_cache_warm_thread_pool.clear) as clear:
            self.owner.close()
            clear.assert_called_once()

    def test_review_prefetches_remaining_frames_and_cancels_on_dataset_change(self):
        volume = np.ones((8, 12, 14), dtype=np.uint8)
        store = TiffSequenceStore(self.owner.volume_paths, volume)
        self.owner._sequence_store = store
        with patch('celluniverse_napari_app.editor.initial_state_tool._read_compatible_sequence_frame',
                   return_value=volume.copy()):
            self.window = SynchronizedReviewWindow(self.owner, 2)
            self.window._prefetch_job.result(timeout=5)
            self.app.processEvents()
            self.assertTrue(all(store.peek(i) is not None for i in range(5)))
            store.set_idle(True, 0)
            self.assertIsNone(store._idle_keep_index)
            self.owner.volume_paths = self.owner.volume_paths[:-1]
            self.assertFalse(self.window._editor_matches())
            self.assertTrue(self.window._prefetch_stop.is_set())


class SharedCacheTests(unittest.TestCase):
    def test_large_memory_preload_budget_uses_spare_ram_with_a_hard_limit(self):
        with patch('os.sysconf', side_effect=ValueError), patch('psutil.virtual_memory',
                return_value=SimpleNamespace(total=128 * 1024**3, available=64 * 1024**3)):
            self.assertEqual(TiffSequenceStore._safe_gallery_cache_budget(), 4 * 1024**3)

    def test_complete_bounded_preload_survives_idle_and_review_retains_moving_cache(self):
        volume = np.zeros((2, 3, 4), dtype=np.uint8)
        store = TiffSequenceStore([Path(f't{i:03}.tif') for i in range(3)], volume)
        with patch.object(store, '_safe_gallery_cache_budget', return_value=1024):
            self.assertEqual(store.prepare_gallery_playback_cache(range(3))[0], 3)
        with store._lock:
            store._put_locked(1, volume.copy())
            store._put_locked(2, volume.copy())
        store.set_idle(True, 0)
        self.assertIsNotNone(store.peek(2))
        self.assertLessEqual(store._cache_bytes, 1024)
        store._preloaded_indices = frozenset()
        consumer = object()
        store.retain_cache(consumer)
        store.set_idle(True, 0)
        self.assertIsNotNone(store.peek(2))
        store.release_cache(consumer)
        store.set_idle(True, 0)
        self.assertIsNone(store.peek(2))
