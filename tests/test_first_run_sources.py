from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.diagnostics.diagnostics import algorithm_monitor
from celluniverse_napari_app.app import local_app


class FirstRunSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat)

    def test_monitor_missing_demo_inputs_start_empty(self):
        missing = self.root / "missing"
        self.assertIsNone(algorithm_monitor._preferred_input(self.settings, "tiff", missing, folder=True))
        self.assertIsNone(algorithm_monitor._preferred_input(self.settings, "gt", missing))

    def test_monitor_keeps_existing_defaults_and_offline_user_choices(self):
        gt = self.root / "GT.csv"
        gt.touch()
        self.assertEqual(algorithm_monitor._preferred_input(self.settings, "gt", gt), gt)
        offline = str(self.root / "offline" / "custom.csv")
        self.settings.setValue("gt", offline)
        self.assertEqual(algorithm_monitor._preferred_input(self.settings, "gt", gt), Path(offline))
        self.settings.setValue("gt", "")
        self.assertIsNone(algorithm_monitor._preferred_input(self.settings, "gt", gt))

    def test_monitor_blank_output_does_not_watch_the_working_directory(self):
        with patch.object(algorithm_monitor.QtCore, "QSettings", return_value=self.settings):
            monitor = algorithm_monitor.AlgorithmMonitor()
        self.addCleanup(monitor.deleteLater)
        self.addCleanup(monitor.close)
        monitor.output_dir.clear()
        with patch.object(algorithm_monitor.QtWidgets.QMessageBox, "warning") as warning:
            monitor.start_monitoring()
        self.assertTrue(warning.called)
        self.assertFalse(monitor._monitoring_requested)
        self.assertFalse(monitor.scan_timer.isActive())

    def video(self):
        missing = self.root / "missing"
        with patch.object(local_app, "DEFAULT_TIF_DIR", missing), patch.object(local_app, "DEFAULT_LINEAGE_CSV", missing), \
             patch.object(local_app, "DEFAULT_GT_CSV", missing), patch.object(local_app, "output_root", return_value=self.root / "User Files"):
            panel = local_app.VideoExportPanel(settings=self.settings)
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.close)
        return panel

    def test_video_fresh_inputs_empty_and_output_uses_user_storage(self):
        panel = self.video()
        for field in (panel.tif_dir, panel.lineage_csv, panel.gt_csv):
            self.assertEqual(field.text(), "")
            self.assertTrue(field.placeholderText())
        self.assertEqual(Path(panel.output_mp4.text()), self.root / "User Files/Videos/cell_showcase.mp4")
        self.assertEqual(panel.last_frame.value(), 1)

    def test_video_saved_choices_are_not_erased_when_drive_offline(self):
        offline = self.root / "offline dataset"
        self.settings.setValue("video_export/tif_dir", str(offline))
        panel = self.video()
        self.assertEqual(panel.tif_dir.text(), str(offline))
        self.assertEqual(self.settings.value("video_export/tif_dir"), str(offline))

    def test_video_custom_inputs_do_not_assume_171_frames_and_saved_range_survives(self):
        self.settings.setValue("video_export/tif_dir", str(self.root / "my images"))
        self.settings.setValue("video_export/lineage_csv", str(self.root / "my lineage.csv"))
        panel = self.video()
        self.assertEqual(panel.last_frame.value(), 1)
        self.settings.setValue("video_export/last_frame", 29)
        self.settings.setValue("video_export/display_last_frame", 40)
        resumed = self.video()
        self.assertEqual(resumed.last_frame.value(), 29)
        self.assertEqual(resumed.display_last_frame.value(), 40)

    def test_video_missing_inputs_prompt_before_starting_worker(self):
        panel = self.video()
        with patch.object(local_app.QtWidgets.QMessageBox, "warning") as warning, \
             patch.object(local_app.QtCore, "QProcess") as process:
            panel.run_export()
        self.assertIn("TIFF folder", warning.call_args.args[2])
        process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
