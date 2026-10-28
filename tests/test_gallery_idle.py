from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.datasets import dataset_gallery as gallery


class FakeActivityMonitor(QtCore.QObject):
    activityChanged = QtCore.pyqtSignal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.active = True

    def set_active(self, active: bool) -> None:
        self.active = active
        self.activityChanged.emit(active)


class GalleryIdleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.gif = self.root / "preview.gif"
        Image.new("RGB", (12, 10), "blue").save(
            self.gif,
            save_all=True,
            append_images=[Image.new("RGB", (12, 10), "green")],
            duration=500,
            loop=0,
        )
        self.monitor = FakeActivityMonitor()
        for patched in (
            patch.object(gallery, "ui_activity_monitor", return_value=self.monitor),
            patch.object(gallery, "glass_effects_enabled", return_value=False),
            patch.object(gallery.DatasetRegistry, "records", return_value=[]),
            patch.object(gallery, "existing_preview_path", return_value=self.gif),
        ):
            patched.start()
            self.addCleanup(patched.stop)
        settings = QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat)
        self.page = gallery.DatasetGalleryPage(settings)
        self.page.resize(1000, 700)
        self.addCleanup(self.close_page)

    def close_page(self) -> None:
        self.page.close()
        self.page.deleteLater()
        self.app.processEvents()

    def add_card(self) -> gallery.DatasetCard:
        record = gallery.DatasetRecord("local_one", "One", str(self.root))
        with patch.object(gallery, "dataset_sequence_records", return_value=[record]):
            card = self.page._add_dataset_card(record)
        self.page._position_create_card()
        self.page.show()
        self.app.processEvents()
        card.set_preview(self.gif, start=True)
        return card

    def test_idle_pauses_movies_and_polling_then_resumes(self) -> None:
        card = self.add_card()
        self.assertEqual(card.movie.state(), QtGui.QMovie.Running)
        self.assertTrue(self.page._path_watch_timer.isActive())

        self.monitor.set_active(False)
        self.assertEqual(card.movie.state(), QtGui.QMovie.Paused)
        self.assertFalse(self.page._path_watch_timer.isActive())
        with patch.object(Path, "is_dir") as probe:
            self.page._refresh_mounted_dataset_paths()
            self.page.start_missing_previews()
            probe.assert_not_called()

        with (
            patch.object(self.page, "_refresh_mounted_dataset_paths") as refresh,
            patch.object(self.page, "start_missing_previews") as previews,
        ):
            self.monitor.set_active(True)
            self.app.processEvents()
            refresh.assert_called_once()
            previews.assert_called_once()
        self.assertTrue(self.page._path_watch_timer.isActive())
        self.assertEqual(card.movie.state(), QtGui.QMovie.Running)

    def test_hidden_page_does_not_resume_on_activity(self) -> None:
        card = self.add_card()
        self.page.hide()
        self.monitor.set_active(False)
        self.monitor.set_active(True)
        self.app.processEvents()
        self.assertFalse(self.page._animations_running)
        self.assertFalse(self.page._path_watch_timer.isActive())
        self.assertEqual(card.movie.state(), QtGui.QMovie.Paused)

    def test_detached_root_movies_stop_when_opening_sequence_details(self) -> None:
        record = gallery.DatasetRecord("local_group", "Group", str(self.root))
        sequences = [
            gallery.DatasetRecord(f"local_group_{number}", f"Sequence {number}", str(self.root))
            for number in (1, 2)
        ]
        with patch.object(gallery, "dataset_sequence_records", return_value=sequences):
            card = self.page._add_dataset_card(record)
            self.page._position_create_card()
            self.page.show()
            self.app.processEvents()
            for sequence in sequences:
                card.set_preview(sequence, self.gif, start=True)
            self.assertEqual(sum(movie.state() == QtGui.QMovie.Running for movie in card.movies.values()), 2)

            self.page._show_sequence_choices(record)
            self.app.processEvents()
            self.assertTrue(all(movie.state() == QtGui.QMovie.Paused for movie in card.movies.values()))
            detail_cards = [item for item in self.page._glass_cards() if isinstance(item, gallery.DatasetCard)]
            self.assertEqual(len(detail_cards), 2)
            self.assertTrue(all(detail.movie.state() == QtGui.QMovie.Running for detail in detail_cards))

            self.page.hide()
            self.assertTrue(all(detail.movie.state() == QtGui.QMovie.Paused for detail in detail_cards))
            self.assertTrue(all(movie.state() == QtGui.QMovie.Paused for movie in card.movies.values()))

            self.page.show()
            self.page._show_gallery_root()
            self.app.processEvents()
            self.page._refresh_visible_card_glass()
            self.assertTrue(all(movie.state() == QtGui.QMovie.Running for movie in card.movies.values()))

    def test_idle_completion_stays_static_and_preserves_explicit_open_request(self) -> None:
        card = self.add_card()
        task = gallery.PreviewGenerationTask(card.record)
        self.page._preview_jobs[card.record.dataset_id] = task
        self.page._pending_dataset_requests.add(card.record.dataset_id)
        requested = []
        self.page.datasetRequested.connect(requested.append)

        with patch.object(self.page, "_cancel_preview_job") as cancel:
            self.monitor.set_active(False)
            cancel.assert_not_called()
        self.page._preview_finished(card.record.dataset_id, task.request_id, str(self.gif))
        self.assertEqual(card.movie.state(), QtGui.QMovie.NotRunning)
        self.assertFalse(card.movie.currentPixmap().isNull())
        self.assertEqual(requested, [card.record])

    def test_decorative_preview_jobs_are_cancelled_on_idle(self) -> None:
        card = self.add_card()
        task = gallery.PreviewGenerationTask(card.record)
        self.page._preview_jobs[card.record.dataset_id] = task
        self.monitor.set_active(False)
        self.assertTrue(task.cancelled)
        self.assertNotIn(card.record.dataset_id, self.page._preview_jobs)
        old_movie = card.movie
        self.page._preview_finished(card.record.dataset_id, task.request_id, str(self.gif))
        self.assertIs(card.movie, old_movie)
        self.assertEqual(card.movie.state(), QtGui.QMovie.Paused)

    def test_storage_refresh_deferred_by_idle_is_not_lost(self) -> None:
        self.add_card()
        self.monitor.set_active(False)
        self.page._storage_rebuild_scheduled = True
        with patch.object(self.page, "_rebuild_gallery_cards") as rebuild:
            self.page._rebuild_after_storage_return()
            rebuild.assert_not_called()
            self.assertTrue(self.page._storage_rebuild_scheduled)
            self.monitor.set_active(True)
            self.app.processEvents()
            rebuild.assert_called_once()
        self.assertFalse(self.page._storage_rebuild_scheduled)


if __name__ == "__main__":
    unittest.main()
