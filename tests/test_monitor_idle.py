from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.diagnostics import algorithm_monitor as monitor_module
from celluniverse_napari_app.diagnostics.algorithm_monitor import (
    AlgorithmMonitor,
    discover_output_frames,
    discover_prediction_frames,
)


class FrameDiscoveryCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.csv = self.root / "cells.csv"
        self.csv.write_text("file,isTrash\nt001.tif,0\nt002.tif,yes\nt003.tif,false\n")
        monitor_module._frame_discovery_cache.clear()

    def tearDown(self):
        monitor_module._frame_discovery_cache.clear()
        self.temp.cleanup()

    def test_both_discoveries_share_one_parse_and_keep_trash_semantics(self):
        with patch.object(monitor_module.csv, "DictReader", wraps=monitor_module.csv.DictReader) as reader:
            self.assertEqual(discover_output_frames(self.root), [1, 2, 3])
            self.assertEqual(discover_prediction_frames(self.root), [1, 3])
            self.assertEqual(discover_output_frames(self.root), [1, 2, 3])
            self.assertEqual(reader.call_count, 1)

    def test_downloaded_tiff_names_match_cells_history_and_pixels(self):
        from celluniverse_napari_app.core.io import read_cells, read_cells_sequence

        names = ['image0001.tif', '0002.TIFF', 'sample_timepoint003_ch1.tiff']
        with self.csv.open('w') as stream:
            stream.write('file,name,x,y,z\n')
            for name in names:
                (self.root / name).touch()
                stream.write(f'{name},cell,1,2,3\n')
        self.assertEqual(discover_prediction_frames(self.root), [1, 2, 3])
        history = read_cells_sequence(self.csv)
        for frame, name in enumerate(names, start=1):
            self.assertEqual(monitor_module.resolve_real_frame_tif(self.root, frame), self.root / name)
            self.assertEqual(history[frame], read_cells(self.csv, frame))
            self.assertEqual(history[frame][0].file, name)

    def test_other_output_sources_remain_visible_when_csv_is_cached(self):
        discover_output_frames(self.root)
        directory = self.root / "candidate_graph"
        directory.mkdir()
        (directory / "frame_004_candidates.csv").touch()
        self.assertEqual(discover_output_frames(self.root), [1, 2, 3, 4])
        self.assertEqual(discover_prediction_frames(self.root), [1, 3])

    def test_same_size_changes_are_detected_by_nanosecond_mtime(self):
        discover_output_frames(self.root)
        stamp = self.csv.stat().st_mtime_ns
        self.csv.write_text(self.csv.read_text().replace("t003", "t009"))
        os.utime(self.csv, ns=(stamp + 1_000_000, stamp + 1_000_000))
        self.assertEqual(discover_prediction_frames(self.root), [1, 9])

    def test_atomic_replacement_is_detected_even_with_same_size_and_mtime(self):
        discover_output_frames(self.root)
        stamp = self.csv.stat().st_mtime_ns
        replacement = self.root / "replacement.csv"
        replacement.write_text(self.csv.read_text().replace("t003", "t009"))
        os.utime(replacement, ns=(stamp, stamp))
        replacement.replace(self.csv)
        self.assertEqual(discover_prediction_frames(self.root), [1, 9])

    def test_failed_parse_is_retried_without_stat_change(self):
        with patch.object(monitor_module.csv, "DictReader", side_effect=OSError("temporary read failure")):
            self.assertEqual(discover_prediction_frames(self.root), [])
        self.assertNotIn(self.csv.resolve(), monitor_module._frame_discovery_cache)
        self.assertEqual(discover_prediction_frames(self.root), [1, 3])

    def test_changing_snapshot_is_not_cached(self):
        signature = monitor_module._cells_file_signature(self.csv)
        changed = (*signature[:2], signature[2] + 1, signature[3])
        with patch.object(monitor_module, "_cells_file_signature", side_effect=[signature, changed]):
            self.assertEqual(discover_prediction_frames(self.root), [1, 3])
        self.assertNotIn(self.csv.resolve(), monitor_module._frame_discovery_cache)

    def test_missing_and_incomplete_files_are_not_cached(self):
        self.csv.write_text('file,isTrash\n"t001.tif,0\n')
        self.assertEqual(discover_prediction_frames(self.root), [])
        self.assertNotIn(self.csv.resolve(), monitor_module._frame_discovery_cache)
        self.csv.unlink()
        self.assertEqual(discover_prediction_frames(self.root), [])

    def test_cache_has_a_fixed_run_limit(self):
        for index in range(monitor_module._FRAME_DISCOVERY_CACHE_LIMIT + 2):
            run = self.root / str(index)
            run.mkdir()
            (run / "cells.csv").write_text("file\nt001.tif\n")
            discover_prediction_frames(run)
        self.assertEqual(len(monitor_module._frame_discovery_cache), monitor_module._FRAME_DISCOVERY_CACHE_LIMIT)
        self.assertNotIn((self.root / "0/cells.csv").resolve(), monitor_module._frame_discovery_cache)


class MonitorActivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.monitor = AlgorithmMonitor()
        self.monitor.output_dir.setText(str(self.root))
        self.ready = False
        self.can_refresh = patch.object(self.monitor, "_monitor_can_refresh", side_effect=lambda: self.ready)
        self.can_refresh.start()
        self.store = patch.object(self.monitor, "_store_settings")
        self.store.start()
        self.log = patch.object(self.monitor, "_append_log")
        self.log.start()

    def tearDown(self):
        self.monitor.stop_monitoring()
        self.monitor.close()
        self.monitor.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()
        self.log.stop()
        self.store.stop()
        self.can_refresh.stop()
        self.temp.cleanup()

    def test_hidden_monitor_does_not_scan_or_render(self):
        self.monitor.start_monitoring()
        self.assertTrue(self.monitor._monitoring_requested)
        self.assertFalse(self.monitor.scan_timer.isActive())
        with patch.object(monitor_module, "discover_output_frames") as discover:
            with patch.object(self.monitor, "render_frame") as render:
                self.monitor.scan_once()
                self.monitor.render_slider_frame()
                discover.assert_not_called()
                render.assert_not_called()

    def test_pause_keeps_monitor_requested_and_resume_catches_latest(self):
        with patch.object(monitor_module, "discover_output_frames", return_value=[1, 9]):
            with patch.object(monitor_module, "discover_prediction_frames", return_value=[1, 9]):
                with patch.object(self.monitor, "render_frame") as render:
                    self.monitor.start_monitoring()
                    self.ready = True
                    self.monitor._sync_monitor_activity()
                    self.assertTrue(self.monitor.scan_timer.isActive())
                    render.assert_called_once_with(9, reason="latest output")
                    self.ready = False
                    self.monitor.slider_debounce_timer.start()
                    self.monitor._sync_monitor_activity()
                    self.assertTrue(self.monitor._monitoring_requested)
                    self.assertFalse(self.monitor.scan_timer.isActive())
                    self.assertFalse(self.monitor.slider_debounce_timer.isActive())
                    self.assertFalse(self.monitor.start_button.isEnabled())
                    self.assertTrue(self.monitor.stop_button.isEnabled())

    def test_stopped_monitor_does_not_restart_on_show_or_activation(self):
        self.monitor.start_monitoring()
        self.monitor.stop_monitoring()
        self.ready = True
        with patch.object(self.monitor, "scan_once") as scan:
            self.monitor.show()
            self.monitor._sync_monitor_activity(QtCore.Qt.ApplicationActive)
            self.assertFalse(self.monitor.scan_timer.isActive())
            scan.assert_not_called()

    def test_active_monitor_keeps_explicit_live_polling(self):
        self.ready = True
        with patch.object(self.monitor, "scan_once") as scan:
            self.monitor.start_monitoring()
            self.assertTrue(self.monitor.scan_timer.isActive())
            self.monitor._sync_monitor_activity()
            scan.assert_called_once()

    def test_scan_render_aborts_if_log_events_hide_the_page(self):
        self.ready = True

        def hide_during_log(*_args):
            self.ready = False

        self.monitor._append_log.side_effect = hide_during_log
        with patch.object(self.monitor, "_ensure_viewer") as ensure:
            self.monitor.render_frame(9, reason="latest output")
            ensure.assert_not_called()
        self.assertFalse(self.monitor._rendering)
        self.assertNotIn(9, self.monitor._rendered_frames)

    def test_hidden_page_and_inactive_application_both_block_refresh(self):
        self.can_refresh.stop()
        with patch.object(self.app, "applicationState", return_value=QtCore.Qt.ApplicationActive):
            self.assertFalse(self.monitor._monitor_can_refresh())
            self.monitor.show()
            self.assertTrue(self.monitor._monitor_can_refresh())
        with patch.object(self.app, "applicationState", return_value=QtCore.Qt.ApplicationInactive):
            self.assertFalse(self.monitor._monitor_can_refresh())
        self.can_refresh.start()


if __name__ == "__main__":
    unittest.main()
