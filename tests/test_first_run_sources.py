from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.diagnostics import algorithm_monitor
from celluniverse_napari_app.app import local_app
from celluniverse_napari_app.export import video_export_panel


class FirstRunSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat)

    def test_external_watch_uses_only_deliberate_watch_paths(self):
        self.settings.setValue("algorithm_monitor/output_dir", str(self.root / "old OpenLab session"))
        self.settings.setValue("algorithm_monitor/gt_csv", str(self.root / "embryo_FixedGroundTruth.csv"))
        with patch.object(algorithm_monitor.QtCore, "QSettings", return_value=self.settings):
            monitor = algorithm_monitor.AlgorithmMonitor()
        self.addCleanup(monitor.deleteLater)
        self.addCleanup(monitor.close)
        self.assertFalse(monitor.output_dir.text())
        self.assertFalse(monitor.real_tif_dir.text())
        self.assertFalse(monitor.gt_csv.text())
        monitor.output_dir.setText(str(self.root / "external results"))
        monitor._store_settings()
        with patch.object(algorithm_monitor.QtCore, "QSettings", return_value=self.settings):
            reopened = algorithm_monitor.AlgorithmMonitor()
        self.addCleanup(reopened.deleteLater)
        self.addCleanup(reopened.close)
        reopened._assisted_status_changed({"state": "running", "session_dir": str(self.root / "other run"),
                                         "input_dir": str(self.root / "other TIFFs")})
        self.assertEqual(reopened.output_dir.text(), str(self.root / "external results"))
        self.assertFalse(reopened.real_tif_dir.text())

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
        with patch.object(video_export_panel, "output_root", return_value=self.root / "User Files"):
            panel = local_app.VideoExportPanel(settings=self.settings)
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.close)
        return panel

    def test_video_fresh_inputs_empty_and_output_uses_user_storage(self):
        panel = self.video()
        for field in (panel.tif_dir, panel.lineage_csv):
            self.assertEqual(field.text(), "")
            self.assertTrue(field.placeholderText())
        self.assertEqual(Path(panel.output_mp4.text()), self.root / "User Files/Videos/cell_showcase.mp4")
        self.assertEqual(panel.last_frame.value(), 1)
        self.assertFalse(panel.run_btn.isEnabled())

    def test_video_saved_choices_are_not_erased_when_drive_offline(self):
        offline = self.root / "offline dataset"
        self.settings.setValue("video_export/tif_dir", str(offline))
        panel = self.video()
        # Old preferences are retained, but never used as an unchecked match
        # for a newly selected CSV.
        self.assertEqual(panel.tif_dir.text(), "")
        self.assertEqual(self.settings.value("video_export/tif_dir"), str(offline))

    def test_video_old_frame_range_cannot_override_new_csv_selection(self):
        self.settings.setValue("video_export/tif_dir", str(self.root / "my images"))
        self.settings.setValue("video_export/lineage_csv", str(self.root / "my lineage.csv"))
        panel = self.video()
        self.assertEqual(panel.last_frame.value(), 1)
        self.settings.setValue("video_export/last_frame", 29)
        self.settings.setValue("video_export/display_last_frame", 40)
        resumed = self.video()
        self.assertEqual(resumed.last_frame.value(), 1)
        self.assertFalse(resumed.run_btn.isEnabled())

    def test_video_missing_inputs_prompt_before_starting_worker(self):
        panel = self.video()
        with patch.object(local_app.QtWidgets.QMessageBox, "warning") as warning, \
             patch.object(local_app.QtCore, "QProcess") as process:
            panel.run_export()
        self.assertIn("TIFF folder", warning.call_args.args[2])
        process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
