from __future__ import annotations

import os
from pathlib import Path
import tempfile
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.datasets import dataset_gallery as gallery
from celluniverse_napari_app.app.local_app import CellUniverseLocalApp


class QuietMonitor(QtCore.QObject):
    activityChanged = QtCore.pyqtSignal(bool)
    active = False


class GallerySyncEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.monitor = QuietMonitor()
        for context in (
            patch.object(gallery, "ui_activity_monitor", return_value=self.monitor),
            patch.object(gallery, "glass_effects_enabled", return_value=False),
            patch.object(gallery.DatasetRegistry, "records", return_value=[]),
            patch.object(gallery, "existing_preview_path", return_value=None),
            patch.object(gallery.DatasetGalleryPage, "_start_preview"),
        ):
            context.start()
            self.addCleanup(context.stop)
        settings = QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat)
        self.page = gallery.DatasetGalleryPage(settings)
        self.addCleanup(self.close_page)
        self.record = gallery.DatasetRecord("local_parent", "Parent", str(self.root))
        self.children = [gallery.DatasetRecord(f"child_{i}", f"Sequence {i}", str(self.root / str(i))) for i in (1, 2)]
        self.sync = []
        self.normal = []
        self.page.synchronizedDatasetRequested.connect(lambda record, count: self.sync.append((record, count)))
        self.page.datasetRequested.connect(self.normal.append)

    def close_page(self):
        self.page.close()
        self.page.deleteLater()
        self.app.processEvents()

    def trigger_context_action(self, card, count):
        labels = []

        def choose(menu, _position):
            labels.extend(action.text() for action in menu.actions())
            return next(action for action in menu.actions() if action.text() == f"Open in {count} synchronized views")

        with patch.object(QtWidgets.QMenu, "exec_", new=choose):
            card.contextMenuEvent(QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Mouse, QtCore.QPoint(2, 2)))
        self.assertIn("Place at top", labels)
        self.assertIn("Delete local dataset card", labels)
        self.assertLess(labels.index("Delete local dataset card"), labels.index("Open in 2 synchronized views"))

    def test_dataset_context_menu_routes_both_modes_and_keeps_existing_actions(self):
        with patch.object(gallery, "dataset_sequence_records", return_value=[self.record]):
            card = self.page._add_dataset_card(self.record)
            for count in (2, 4):
                self.trigger_context_action(card, count)
        self.assertEqual(self.sync, [(self.record, 2), (self.record, 4)])
        self.assertEqual(self.normal, [])

    def test_group_context_menu_chooses_sequence_then_opens_requested_mode(self):
        with patch.object(gallery, "dataset_sequence_records", return_value=self.children):
            card = self.page._add_dataset_card(self.record)
            self.assertIsInstance(card, gallery.DatasetGroupCard)
            for count in (2, 4):
                self.trigger_context_action(card, count)
                choices = self.page.widget().findChildren(gallery.DatasetCard)
                self.assertEqual(len(choices), 2)
                choices[1].activated.emit(self.children[1])
        self.assertEqual(self.sync, [(self.children[1], 2), (self.children[1], 4)])
        self.assertEqual(self.normal, [])

    def test_back_cancels_group_mode_and_later_normal_click_stays_normal(self):
        with patch.object(gallery, "dataset_sequence_records", return_value=self.children):
            self.page._request_synchronized_dataset(self.record, 4)
            self.page._show_gallery_root()
            self.page._show_sequence_choices(self.record)
            self.page.widget().findChildren(gallery.DatasetCard)[0].activated.emit(self.children[0])
        self.assertEqual(self.sync, [])
        self.assertEqual(self.normal, [self.children[0]])

    def test_single_sequence_does_not_open_an_unnecessary_chooser(self):
        with patch.object(gallery, "dataset_sequence_records", return_value=[self.record]), patch.object(self.page, "_show_sequence_choices") as choices:
            self.page._request_synchronized_dataset(self.record, 2)
        choices.assert_not_called()
        self.assertEqual(self.sync, [(self.record, 2)])

    def test_group_mode_is_consumed_after_one_choice(self):
        with patch.object(gallery, "dataset_sequence_records", return_value=self.children):
            self.page._show_sequence_choices(self.record, pane_count=4)
            choices = self.page.widget().findChildren(gallery.DatasetCard)
            choices[0].activated.emit(self.children[0])
            choices[1].activated.emit(self.children[1])
        self.assertEqual(self.sync, [(self.children[0], 4)])
        self.assertEqual(self.normal, [self.children[1]])

    def test_leaf_context_menu_overrides_group_mode_without_reopening_chooser(self):
        with patch.object(gallery, "dataset_sequence_records", return_value=self.children) as discover:
            self.page._show_sequence_choices(self.record, pane_count=4)
            choice = self.page.widget().findChildren(gallery.DatasetCard)[0]
            self.trigger_context_action(choice, 2)
            choice.activated.emit(self.children[0])
        discover.assert_called_once_with(self.record)
        self.assertEqual(self.sync, [(self.children[0], 2)])
        self.assertEqual(self.normal, [self.children[0]])

    def test_local_app_connects_both_gallery_signals(self):
        receiver = SimpleNamespace(settings=self.page.registry.settings, _open_gallery_dataset=Mock(), _open_synchronized_gallery_dataset=Mock())
        with patch.object(gallery, "DatasetGalleryPage", return_value=self.page):
            CellUniverseLocalApp._build_dataset_gallery_panel(receiver)
        self.page.datasetRequested.emit(self.record)
        self.page.synchronizedDatasetRequested.emit(self.record, 4)
        receiver._open_gallery_dataset.assert_called_once_with(self.record)
        receiver._open_synchronized_gallery_dataset.assert_called_once_with(self.record, 4)


class GallerySyncRequestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.record = gallery.DatasetRecord("one", "One", "/tmp/isolated-gallery-one")
        self.other = gallery.DatasetRecord("two", "Two", "/tmp/isolated-gallery-two")
        self.initializer = Mock()
        self.initializer.open_gallery_dataset.return_value = True
        self.window = SimpleNamespace(
            _gallery_request_serial=0,
            _dataset_preparation_request_serial=0,
            _dataset_cancel_requested_serial=0,
            _dataset_preparation_task=None,
            _dataset_progress_dialog=None,
            _pending_gallery_record=None,
            _pending_gallery_pane_count=None,
            _close_dataset_progress_dialog=Mock(),
            _refresh_initializer_tabs=Mock(),
            _queue_initializer_display_refresh=Mock(),
            open_page=Mock(return_value=self.initializer),
            _open_initializer_source=lambda _path, load, **_: self.initializer if load(self.initializer) else None,
        )
        for name in (
            "_open_gallery_dataset", "_open_synchronized_gallery_dataset", "_queue_gallery_dataset_request",
            "_dataset_preparation_finished", "_apply_prepared_gallery_dataset", "_dataset_preparation_failed",
            "_cancel_dataset_preparation", "_dataset_preparation_cancelled",
        ):
            setattr(self.window, name, MethodType(getattr(CellUniverseLocalApp, name), self.window))

        def start(_record, serial):
            self.window._dataset_preparation_request_serial = serial
            self.window._dataset_preparation_task = Mock()

        self.window._start_gallery_dataset_request = Mock(side_effect=start)

    def prepared(self, record=None):
        return gallery.PreparedDataset(record or self.record, tiff_paths=(Path("/tmp/isolated-gallery-one/t001.tif"),))

    def finish(self, prepared=None):
        callbacks = []
        with patch.object(QtCore.QTimer, "singleShot", side_effect=lambda _delay, callback: callbacks.append(callback)):
            self.window._dataset_preparation_finished(prepared or self.prepared())
        return callbacks

    def test_sync_opens_only_after_successful_preparation_and_load(self):
        for count in (2, 4):
            with self.subTest(count=count):
                self.initializer.reset_mock()
                self.window._open_synchronized_gallery_dataset(self.record, count)
                self.initializer.open_synced_review.assert_not_called()
                callbacks = self.finish()
                self.initializer.open_synced_review.assert_not_called()
                callbacks[0]()
                self.initializer.open_gallery_dataset.assert_called_once()
                self.initializer.open_synced_review.assert_called_once_with(count)
                self.assertIsNone(self.window._pending_gallery_pane_count)
                self.assertIsNone(self.window._pending_gallery_record)

    def test_failed_prepare_and_declined_load_do_not_open_sync(self):
        self.window._open_synchronized_gallery_dataset(self.record, 4)
        with patch.object(QtWidgets.QMessageBox, "critical"):
            self.window._dataset_preparation_failed(self.record, "read failed")
        self.initializer.open_synced_review.assert_not_called()
        self.assertIsNone(self.window._pending_gallery_pane_count)
        self.window._open_synchronized_gallery_dataset(self.record, 2)
        self.initializer.open_gallery_dataset.return_value = False
        self.finish()[0]()
        self.initializer.open_synced_review.assert_not_called()
        self.assertIsNone(self.window._pending_gallery_pane_count)

    def test_cancel_during_prepare_drops_sync_request(self):
        self.window._open_synchronized_gallery_dataset(self.record, 4)
        task = self.window._dataset_preparation_task
        self.window._cancel_dataset_preparation()
        task.cancel.assert_called_once()
        self.assertEqual(self.finish(), [])
        self.initializer.open_gallery_dataset.assert_not_called()
        self.initializer.open_synced_review.assert_not_called()
        self.assertIsNone(self.window._pending_gallery_pane_count)

    def test_cancel_after_worker_finishes_invalidates_queued_apply(self):
        self.window._open_synchronized_gallery_dataset(self.record, 2)
        callback = self.finish()[0]
        self.window._cancel_dataset_preparation()
        callback()
        self.initializer.open_gallery_dataset.assert_not_called()
        self.initializer.open_synced_review.assert_not_called()

    def test_stale_queued_apply_cannot_load_or_close_new_request(self):
        self.window._open_synchronized_gallery_dataset(self.record, 4)
        old_callback = self.finish()[0]
        self.window._open_gallery_dataset(self.other)
        self.window._close_dataset_progress_dialog.reset_mock()
        start_count = self.window._start_gallery_dataset_request.call_count
        old_callback()
        self.initializer.open_gallery_dataset.assert_not_called()
        self.window._close_dataset_progress_dialog.assert_not_called()
        self.assertEqual(self.window._start_gallery_dataset_request.call_count, start_count)
        self.finish(self.prepared(self.other))[0]()
        self.initializer.open_gallery_dataset.assert_called_once()
        self.initializer.open_synced_review.assert_not_called()

    def test_stale_worker_completion_starts_latest_request_without_old_mode(self):
        self.window._open_synchronized_gallery_dataset(self.record, 4)
        self.window._open_gallery_dataset(self.other)
        self.assertEqual(self.window._start_gallery_dataset_request.call_count, 1)
        self.assertEqual(self.finish(), [])
        self.window._start_gallery_dataset_request.assert_called_with(self.other, 2)
        self.finish(self.prepared(self.other))[0]()
        self.initializer.open_synced_review.assert_not_called()

    def test_replacement_during_load_never_opens_old_sync_request(self):
        self.window._open_synchronized_gallery_dataset(self.record, 4)
        callback = self.finish()[0]

        def replace_during_load(*_args, **_kwargs):
            self.window._open_gallery_dataset(self.other)
            return True

        self.initializer.open_gallery_dataset.side_effect = replace_during_load
        callback()
        self.initializer.open_synced_review.assert_not_called()
        self.assertEqual(self.window._pending_gallery_record, self.other)

    def test_programmatic_progress_close_does_not_cancel_pending_request(self):
        self.window._pending_gallery_record = self.other
        self.window._pending_gallery_pane_count = 4
        dialog = QtWidgets.QProgressDialog()
        dialog.canceled.connect(lambda: self.window._cancel_dataset_preparation())
        self.window._dataset_progress_dialog = dialog
        dialog.show()
        CellUniverseLocalApp._close_dataset_progress_dialog(self.window)
        self.app.processEvents()
        self.assertEqual(self.window._pending_gallery_record, self.other)
        self.assertEqual(self.window._pending_gallery_pane_count, 4)
        self.assertEqual(self.window._gallery_request_serial, 0)
        self.assertIsNone(self.window._dataset_progress_dialog)


if __name__ == "__main__":
    unittest.main()
