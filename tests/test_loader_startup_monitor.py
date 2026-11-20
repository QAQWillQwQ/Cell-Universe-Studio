"""Startup keeps its brand; monitor loaders describe actual synchronous work."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from qtpy import QtCore, QtWidgets

from celluniverse_napari_app.diagnostics import algorithm_monitor as module
from celluniverse_napari_app.diagnostics.algorithm_monitor import AlgorithmMonitor
from celluniverse_napari_app.app.bootstrap import application_icon_path, create_startup_splash


class StartupMonitorLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.addCleanup(self._flush_deletes)

    def _flush_deletes(self):
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()

    def dispose(self, widget):
        widget.close()
        widget.deleteLater()

    def test_splash_uses_title_artwork_and_measured_startup_progress(self):
        splash = create_startup_splash(application_icon_path())
        self.addCleanup(self.dispose, splash)
        self.assertIsInstance(splash, QtWidgets.QWidget)
        self.assertGreater(splash.width(), splash.height())
        self.assertFalse(splash.windowIcon().isNull())
        self.assertEqual(splash.progress, 0)
        splash.set_progress(40, "Preparing workspace")
        self.assertEqual(splash.progress, 40)
        self.assertFalse(hasattr(splash, "loading_indicator"))

    def test_title_splash_does_not_depend_on_the_dock_icon(self):
        splash = create_startup_splash(None)
        self.addCleanup(self.dispose, splash)
        self.assertFalse(splash.grab().isNull())

    def monitor(self):
        monitor = AlgorithmMonitor()
        self.addCleanup(self.dispose, monitor)
        for name in ("_append_log", "_ensure_viewer"):
            patcher = patch.object(monitor, name)
            patcher.start()
            self.addCleanup(patcher.stop)
        return monitor

    def test_monitor_shows_busy_during_read_and_hides_after_success(self):
        monitor = self.monitor()
        original_status = monitor.monitor_status.text()
        data = SimpleNamespace(cells_count=2, gt_count=1, cache_hit=False, pred_center_colors=[])
        def read(frame):
            self.assertEqual(frame, 9)
            self.assertEqual(QtCore.QThread.currentThread(), self.app.thread())
            self.assertFalse(monitor.loading_indicator.isHidden())
            self.assertEqual(monitor.monitor_status.text(), original_status)
            self.assertEqual((monitor.loading_indicator.progress_bar.minimum(),
                              monitor.loading_indicator.progress_bar.maximum()), (0, 0))
            return data
        with patch.object(module, "resolve_real_frame_tif", return_value=None), \
             patch.object(module, "resolve_frame_tif", return_value=None), \
             patch.object(monitor, "_load_or_build_visual_data", side_effect=read), \
             patch.object(monitor, "_replace_layers") as draw:
            monitor.render_frame(9, reason="manual latest")
        draw.assert_called_once_with(9, None, None, data)
        self.assertTrue(monitor.loading_indicator.isHidden())
        self.assertFalse(monitor._rendering)
        self.assertEqual(monitor._current_frame, 9)
        self.assertIn("2 prediction cells", monitor.monitor_status.text())
        self.assertEqual(monitor.viewer_host_layout.indexOf(monitor.loading_indicator), -1)

    def test_monitor_failure_retains_error_dialog_and_clears_loader(self):
        monitor = self.monitor()
        with patch.object(module, "resolve_real_frame_tif", return_value=None), \
             patch.object(module, "resolve_frame_tif", return_value=None), \
             patch.object(monitor, "_load_or_build_visual_data", side_effect=OSError("read failed")), \
             patch.object(QtWidgets.QMessageBox, "critical") as error:
            monitor.render_frame(9, reason="manual latest")
        self.assertIn("read failed", error.call_args.args[2])
        self.assertTrue(monitor.loading_indicator.isHidden())
        self.assertFalse(monitor._rendering)
        self.assertIsNone(monitor._current_frame)

    def test_monitor_page_hidden_during_event_pump_clears_loader(self):
        monitor = self.monitor()
        with patch.object(monitor, "_monitor_can_refresh", side_effect=[True, False]), \
             patch.object(monitor, "_load_or_build_visual_data") as read:
            monitor.render_frame(9, reason="latest output")
        read.assert_not_called()
        self.assertTrue(monitor.loading_indicator.isHidden())
        self.assertFalse(monitor._rendering)

    def test_monitor_reentrant_request_does_not_restart_loader(self):
        monitor = self.monitor()
        monitor._rendering = True
        with patch.object(monitor.loading_indicator, "setBusy") as busy:
            monitor.render_frame(9, reason="manual latest")
        busy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
