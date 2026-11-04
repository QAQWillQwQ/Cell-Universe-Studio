"""Busy visuals follow real work and never change cancellation or frame state."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from qtpy import QtCore, QtWidgets

from celluniverse_napari_app.datasets.dataset_gallery import DatasetCard, DatasetGroupCard, DatasetRecord
from celluniverse_napari_app.replay.hayes_replay import HayesReplayWindow
from celluniverse_napari_app.app.local_app import CellUniverseLocalApp, VideoExportPanel
from celluniverse_napari_app.editor.synced_review import ReviewPane
from test_synced_review import stub_renderer


class LoaderIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.addCleanup(self._flush_deferred_deletes)

    def _flush_deferred_deletes(self):
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()

    def dispose(self, widget):
        widget.close()
        widget.deleteLater()

    def test_old_dataset_progress_cannot_change_new_dialog(self):
        dialog = Mock()
        dialog.maximum.return_value = 10
        window = SimpleNamespace(_dataset_progress_dialog=dialog, _gallery_request_serial=2,
                                 _dataset_preparation_request_serial=2)
        CellUniverseLocalApp._dataset_preparation_progress(window, 9, 10, request_serial=1)
        dialog.setValue.assert_not_called()
        CellUniverseLocalApp._dataset_preparation_progress(window, 3, 10, request_serial=2)
        dialog.setValue.assert_called_once_with(3)
        self.assertIn("3 of 10", dialog.setLabelText.call_args.args[0])

    def test_single_card_delays_busy_and_stops_for_missing_or_ready_state(self):
        card = DatasetCard(DatasetRecord("one", "One", "/tmp/loader-one"))
        self.addCleanup(self.dispose, card)
        card.set_generating()
        self.assertTrue(card._preview_loading_timer.isActive())
        self.assertTrue(card.preview_loading.isHidden())
        card._show_preview_loading()
        self.assertFalse(card.preview_loading.isHidden())
        card.set_path_missing()
        self.assertTrue(card.preview_loading.isHidden())
        self.assertFalse(card._preview_loading_timer.isActive())
        card.set_generating()
        card.set_preview_error()
        self.assertTrue(card.preview_loading.isHidden())
        self.assertFalse(card._preview_pending)

    def test_group_cards_keep_other_pending_sequences_and_pause_when_hidden(self):
        sequences = [DatasetRecord(str(index), str(index), f"/tmp/loader-{index}") for index in (1, 2)]
        card = DatasetGroupCard(DatasetRecord("group", "Group", "/tmp/loader-group"), sequences)
        self.addCleanup(self.dispose, card)
        card._show_preview_loading()
        self.assertTrue(all(not indicator.isHidden() for indicator in card.preview_loading.values()))
        card.set_error(sequences[0])
        self.assertTrue(card.preview_loading["1"].isHidden())
        self.assertFalse(card.preview_loading["2"].isHidden())
        card.set_animation_running(False)
        self.assertTrue(all(indicator.isHidden() for indicator in card.preview_loading.values()))
        card.set_animation_running(True)
        card._show_preview_loading()
        self.assertTrue(card.preview_loading["1"].isHidden())
        self.assertFalse(card.preview_loading["2"].isHidden())
        card.set_missing(sequences[1], "Disconnected")
        self.assertFalse(card._preview_loading_timer.isActive())

    def test_review_cached_or_replaced_frame_does_not_keep_old_loader(self):
        with patch("celluniverse_napari_app.editor.synced_review._create_viewer", stub_renderer):
            pane = ReviewPane()
        self.addCleanup(self.dispose, pane)
        self.addCleanup(pane.close_renderer)
        pane.prepare_frame(0, "Loading")
        self.assertTrue(pane.loading_indicator.isHidden())
        pane.set_loading(True)
        self.assertTrue(pane._loading_timer.isActive())
        self.assertTrue(pane.loading_indicator.isHidden())
        pane._show_pending_loading()
        self.assertFalse(pane.loading_indicator.isHidden())
        pane.prepare_frame(1, "Loading")
        self.assertTrue(pane.loading_indicator.isHidden())
        self.assertFalse(pane._loading_timer.isActive())
        pane.prepare_frame(None, "No frame")
        pane.set_loading(True)
        self.assertFalse(pane._loading_timer.isActive())

    def test_hayes_completion_or_stale_result_cannot_hide_another_job(self):
        # Catalog refresh is now its own asynchronous loading job. These
        # cases isolate TIFF and review jobs rather than scanning user files.
        with patch.object(HayesReplayWindow, "refresh_catalog"):
            window = HayesReplayWindow(viewer_factory=stub_renderer)
        self.addCleanup(self.dispose, window)
        window._generation.update(image=2, review=1)
        window._loading_jobs.update(image=2, review=1)
        window._sync_loading_jobs()
        self.assertFalse(window.loading_indicator.isHidden())
        window._worker_failed("image", 1, "obsolete request")
        self.assertEqual(window._loading_jobs, {"image": 2, "review": 1})
        window._worker_failed("image", 2, "read error")
        self.assertEqual(window._loading_jobs, {"review": 1})
        self.assertFalse(window.loading_indicator.isHidden())
        window._finish_loading_job("review", 1)
        self.assertTrue(window.loading_indicator.isHidden())

    def test_hayes_return_to_cached_image_clears_obsolete_image_busy_state(self):
        # Catalog refresh is now its own asynchronous loading job. These
        # cases isolate TIFF and review jobs rather than scanning user files.
        with patch.object(HayesReplayWindow, "refresh_catalog"):
            window = HayesReplayWindow(viewer_factory=stub_renderer)
        self.addCleanup(self.dispose, window)
        window._image_frame = 1
        window._requested_image_frame = 2
        window._generation["image"] = 3
        window._loading_jobs["image"] = 3
        window._sync_loading_jobs()
        window._ensure_image(1)
        self.assertEqual(window._requested_image_frame, 1)
        self.assertEqual(window._loading_jobs, {})
        self.assertTrue(window.loading_indicator.isHidden())
        self.assertIs(window.loading_indicator.parent(), window.display.host)
        self.assertEqual(window.layout().indexOf(window.loading_indicator), -1)

    def test_failed_video_process_start_stops_loader_and_reenables_run(self):
        import time
        window = VideoExportPanel()
        self.addCleanup(self.dispose, window)
        window.match = object()
        window._started = time.monotonic()
        window.process = Mock()
        window.process.errorString.return_value = "Missing executable"
        window.process.readAllStandardOutput.return_value = b""
        window.export_loading.show()
        window._error(QtCore.QProcess.FailedToStart)
        self.assertIsNone(window.process)
        self.assertTrue(window.export_loading.isHidden())
        self.assertTrue(window.run_btn.isEnabled())
        self.assertTrue(window.stop_btn.isHidden())
        self.assertIn("Missing executable", window.log.toPlainText())


if __name__ == "__main__":
    unittest.main()
