"""The CSS orb changes presentation, never progress or cancellation semantics."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
from celluniverse_napari_app.ui import loading_indicators as loading
from celluniverse_napari_app.replay import webgl_tracks as webgl
from celluniverse_napari_app.app.local_app import CellUniverseLocalApp


class FakeFrames:
    def __init__(self):
        self.frame = QtGui.QImage(200, 200, QtGui.QImage.Format_ARGB32_Premultiplied)
        self.frame.fill(QtGui.QColor("#ffbf48"))

    def image(self, _seconds):
        return self.frame


class LoadingIndicatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.widgets = []
        frames = patch.object(loading, "frame_store", return_value=FakeFrames())
        frames.start()
        self.addCleanup(frames.stop)
        self.addCleanup(self.close_widgets)

    def keep(self, widget):
        self.widgets.append(widget)
        return widget

    def close_widgets(self):
        for widget in self.widgets:
            widget.blockSignals(True)
            widget.hide()
            widget.close()
            widget.deleteLater()
        self.app.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        loading.animation_clock().tick()

    def test_visible_panes_share_one_popup_until_last_wait_finishes(self):
        window = self.keep(QtWidgets.QWidget())
        a, b = [loading.LoadingIndicator(window, compact=True) for _ in range(2)]
        window.show()
        a.setBusy(True)
        b.setBusy(True)
        manager = window._studio_loading_tasks
        dialog = manager.dialog
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.labelText(), "Loading 2 views…")
        a.setBusy(False)
        b.setLabelText("Reading frame 4")
        manager.refresh()
        self.assertEqual(dialog.labelText(), "Reading frame 4")
        self.assertIs(manager.dialog, dialog)
        b.setBusy(False)
        manager.refresh()
        self.assertFalse(dialog.isVisible())
        self.assertFalse(manager.timer.isActive())

    def test_background_loader_waits_for_its_own_window_to_be_active(self):
        initializer = self.keep(QtWidgets.QWidget())
        wait = loading.LoadingIndicator(initializer, compact=True)
        review = self.keep(QtWidgets.QWidget())
        initializer.show()
        review.showFullScreen()
        review.activateWindow()
        self.app.processEvents()
        wait.setBusy(True)
        manager = initializer._studio_loading_tasks
        manager.refresh()
        self.assertIsNone(manager.dialog)
        self.assertIs(self.app.activeWindow(), review)

        initializer.activateWindow()
        self.app.processEvents()
        manager.refresh()
        self.assertTrue(manager.dialog.isVisible())

    def test_constructor_preserves_real_and_unknown_ranges(self):
        for bounds in ((0, 0), (0, 17), (5, 10), (-10, 30)):
            dialog = self.keep(loading.OrbProgressDialog("Reading", "Cancel", *bounds))
            self.assertEqual((dialog.minimum(), dialog.maximum()), bounds)
            self.assertEqual((dialog._orb_bar.minimum(), dialog._orb_bar.maximum()), bounds)

    def test_dialog_cpp_progress_updates_native_player_and_range(self):
        dialog = self.keep(loading.OrbProgressDialog("Reading", "Cancel", 0, 10))
        sync = Mock()
        dialog._orb_bar._native_loader.synchronize = sync
        dialog.setValue(4)
        self.assertEqual(dialog._orb_bar.progress_fraction(), .4)
        self.assertGreater(sync.call_count, 0)
        sync.reset_mock()
        dialog.setRange(0, 0)
        sync.assert_called()
        self.assertIsNone(dialog._orb_bar.progress_fraction())

    def test_nonzero_minimum_uses_actual_completed_fraction(self):
        bar = self.keep(loading.GlowProgressBar())
        bar.setRange(20, 40)
        for value, fraction in ((20, 0), (25, .25), (30, .5), (40, 1)):
            bar.setValue(value)
            self.assertEqual(bar.progress_fraction(), fraction)

    def test_busy_mode_has_no_manufactured_percentage(self):
        bar = self.keep(loading.GlowProgressBar())
        bar.setRange(0, 0)
        for value in (0, 5, 90):
            bar.setValue(value)
            self.assertIsNone(bar.progress_fraction())
        bar.show()
        self.app.processEvents()
        bar.grab()
        self.assertIsNone(bar.progress_fraction())

    def test_switching_real_range_back_to_busy_discards_old_percent(self):
        dialog = self.keep(loading.OrbProgressDialog("Reading", "Cancel", 0, 100))
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setValue(85)
        self.assertEqual(dialog._orb_bar.progress_fraction(), .85)
        dialog.setRange(0, 0)
        dialog.setLabelText("Updating 3D viewer…")
        self.assertIsNone(dialog._orb_bar.progress_fraction())
        self.assertEqual(dialog.labelText(), "Updating 3D viewer…")

    def test_cancel_button_emits_one_cancel_and_sets_cancelled_state(self):
        dialog = self.keep(loading.OrbProgressDialog("Reading", "Cancel", 0, 0))
        dialog.setMinimumDuration(0)
        signals = QtTest.QSignalSpy(dialog.canceled)
        dialog.show()
        self.app.processEvents()
        button = next(button for button in dialog.findChildren(QtWidgets.QPushButton) if button.text() == "Cancel")
        button.click()
        self.app.processEvents()
        self.assertEqual(len(signals), 1)
        self.assertTrue(dialog.wasCanceled())
        self.assertFalse(dialog.isVisible())

    def test_programmatic_gallery_close_does_not_cancel_a_new_pending_dataset(self):
        dialog = self.keep(loading.OrbProgressDialog("Old dataset", "Cancel", 0, 0))
        pending = object()
        owner = SimpleNamespace(_dataset_progress_dialog=dialog, _pending_gallery_record=pending,
                                _pending_gallery_pane_count=4, _gallery_request_serial=8)
        cancelled = Mock()
        dialog.canceled.connect(cancelled)
        dialog.show()
        CellUniverseLocalApp._close_dataset_progress_dialog(owner)
        self.widgets.remove(dialog)  # The production helper schedules deletion.
        self.app.processEvents()
        cancelled.assert_not_called()
        self.assertIs(owner._pending_gallery_record, pending)
        self.assertEqual(owner._gallery_request_serial, 8)
        self.assertEqual(owner._pending_gallery_pane_count, 4)

    def test_obsolete_gallery_worker_progress_cannot_repaint_a_new_request(self):
        dialog = self.keep(loading.OrbProgressDialog("Opening new dataset", "Cancel", 0, 0))
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        owner = SimpleNamespace(_dataset_progress_dialog=dialog, _gallery_request_serial=8,
                                _dataset_preparation_request_serial=8)
        CellUniverseLocalApp._dataset_preparation_progress(owner, 3, 10, request_serial=7)
        self.assertEqual((dialog.minimum(), dialog.maximum()), (0, 0))
        self.assertEqual(dialog.labelText(), "Opening new dataset")
        CellUniverseLocalApp._dataset_preparation_progress(owner, 3, 10, request_serial=8)
        self.assertEqual(dialog.value(), 3)
        self.assertEqual(dialog.maximum(), 10)
        self.assertIn("3 of 10", dialog.labelText())
        owner._gallery_request_serial = 9
        CellUniverseLocalApp._dataset_preparation_progress(owner, 9, 10, request_serial=8)
        self.assertEqual(dialog.value(), 3)

    def test_default_completion_auto_closes_and_resets_like_qt(self):
        dialog = self.keep(loading.OrbProgressDialog("Reading", "Cancel", 5, 10))
        dialog.setMinimumDuration(0)
        self.assertTrue(dialog.autoClose())
        self.assertTrue(dialog.autoReset())
        dialog.setValue(5)
        dialog.show()
        self.app.processEvents()
        dialog.setValue(10)
        self.app.processEvents()
        self.assertFalse(dialog.isVisible())
        self.assertEqual(dialog.value(), 4)

    def test_disabled_auto_close_and_reset_leave_final_real_value_visible(self):
        dialog = self.keep(loading.OrbProgressDialog("Reading", "Cancel", 5, 10))
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.show()
        dialog.setValue(10)
        self.app.processEvents()
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.value(), 10)
        self.assertEqual(dialog._orb_bar.progress_fraction(), 1)

    def test_caption_updates_remain_plain_text_not_markup(self):
        text = '<b>Dataset & cells</b>\nC:\\Users\\New user\\sample.tif'
        dialog = self.keep(loading.OrbProgressDialog("Reading", "Cancel", 0, 0))
        dialog.setLabelText(text)
        label = dialog.findChild(QtWidgets.QLabel)
        self.assertEqual(dialog.labelText(), text)
        self.assertEqual(label.textFormat(), QtCore.Qt.PlainText)
        indicator = self.keep(loading.LoadingIndicator())
        indicator.setLabelText(text)
        self.assertEqual(indicator.label.text(), text)
        self.assertEqual(indicator.label.textFormat(), QtCore.Qt.PlainText)

    def test_compact_and_dialog_orbs_remain_inside_progress_bounds_after_resize(self):
        for widget in (loading.GlowProgressBar(with_orb=True, orb_size=72),
                       loading.OrbProgressDialog("Reading", "Cancel", 0, 100)):
            widget = self.keep(widget)
            widget.show()
            for width in (380, 520, 760):
                widget.resize(width, widget.sizeHint().height())
                self.app.processEvents()
                bar = widget._orb_bar if hasattr(widget, "_orb_bar") else widget
                self.assertTrue(bar.rect().contains(bar.orb_widget.geometry()))

    def test_widgets_share_one_clock_and_hidden_widgets_do_not_keep_it_running(self):
        one = self.keep(loading.OrbWidget(size=72))
        two = self.keep(loading.LoadingIndicator(compact=True))
        clock = loading.animation_clock()
        one.show()
        two.setBusy(True)
        self.app.processEvents()
        self.assertTrue(clock.timer.isActive())
        self.assertIs(loading.animation_clock(), clock)
        self.assertIn(id(one), clock.widgets)
        self.assertIn(id(two.orb_widget), clock.widgets)
        one.hide()
        two.setBusy(False)
        self.app.processEvents()
        clock.tick()
        self.assertNotIn(id(one), clock.widgets)
        self.assertNotIn(id(two.orb_widget), clock.widgets)
        if not clock.widgets:
            self.assertFalse(clock.timer.isActive())

    def test_themed_cancel_button_and_orb_bar_are_not_clipped(self):
        from celluniverse_napari_app.ui.theme import apply_theme
        for theme in ("dark", "light"):
            apply_theme(self.app, theme)
            dialog = self.keep(loading.OrbProgressDialog("Preparing actual TIFF frames", "Cancel", 0, 100))
            dialog.setAutoClose(False)
            dialog.setValue(50)
            dialog.show()
            self.app.processEvents()
            for child in (dialog._orb_bar, dialog.findChild(QtWidgets.QPushButton)):
                self.assertTrue(dialog.rect().contains(child.geometry()), (theme, child.geometry()))
            self.assertLess(dialog._orb_bar.geometry().bottom(),
                            dialog.findChild(QtWidgets.QPushButton).geometry().top())

    def test_deleted_visible_widget_does_not_keep_clock_or_dead_qt_callbacks(self):
        widget = loading.OrbWidget(size=72)
        clock = loading.animation_clock()
        widget.show()
        self.app.processEvents()
        identity = id(widget)
        widget.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        clock.tick()
        self.assertNotIn(identity, clock.widgets)

    def test_frame_store_cache_is_bounded_and_reuses_decoded_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "orb_metadata.json").write_text(json.dumps({"frame_count": 30, "fps": 10}))
            image = QtGui.QImage(8, 8, QtGui.QImage.Format_ARGB32_Premultiplied)
            image.fill(QtGui.QColor("#ffbf48"))
            buffer = QtCore.QBuffer()
            buffer.open(QtCore.QIODevice.WriteOnly)
            self.assertTrue(image.save(buffer, "PNG"))
            with zipfile.ZipFile(root / "orb_frames.zip", "w") as archive:
                for index in range(30):
                    archive.writestr(f"frame_{index:03d}.png", bytes(buffer.data()))
            with patch.object(loading, "RESOURCE_ROOT", root):
                store = loading._FrameStore()
                try:
                    for index in range(30):
                        store.image(index / 10)
                        self.assertLessEqual(len(store.cache), store.cache_limit)
                    self.assertEqual(len(store.cache), store.cache_limit)
                    self.assertNotIn(0, store.cache)
                    self.assertIs(store.image(2.9), store.image(2.9))
                finally:
                    store.archive.close()


class FakeWebView(QtWidgets.QWidget):
    loadStarted = QtCore.pyqtSignal()
    loadProgress = QtCore.pyqtSignal(int)
    loadFinished = QtCore.pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.options = Mock()
        self.browser_page = SimpleNamespace(runJavaScript=Mock())
        self.loaded_url = None

    def settings(self):
        return self.options

    def setHtml(self, html):
        self.placeholder = html

    def load(self, url):
        self.loaded_url = url
        self.loadStarted.emit()

    def page(self):
        return self.browser_page


class WebGlLoadingTests(unittest.TestCase):
    setUpClass = classmethod(LoadingIndicatorTests.setUpClass.__func__)
    keep = LoadingIndicatorTests.keep
    close_widgets = LoadingIndicatorTests.close_widgets

    def setUp(self):
        LoadingIndicatorTests.setUp(self)
        browser = SimpleNamespace(QWebEngineView=FakeWebView,
                                  QWebEngineSettings=SimpleNamespace(WebGLEnabled=1, Accelerated2dCanvasEnabled=2))
        mock_browser = patch.object(webgl, "import_qt_webengine_widgets", return_value=(browser, None))
        mock_browser.start()
        self.addCleanup(mock_browser.stop)
        self.panel = self.keep(webgl.WebGLTracksPanel())
        self.panel.show()
        self.app.processEvents()

    def begin(self):
        self.panel.load_viewer()
        self.app.processEvents()

    def test_idle_placeholder_does_not_start_a_loading_clock_or_poll(self):
        self.panel.web_view.loadStarted.emit()
        self.panel.web_view.loadFinished.emit(True)
        self.assertFalse(self.panel.loading_indicator.isVisible())
        self.assertFalse(self.panel._web_loading_timer.isActive())

    def test_page_progress_is_real_and_page_100_does_not_mean_track_data_ready(self):
        self.begin()
        self.panel.web_view.loadProgress.emit(37)
        bar = self.panel.loading_indicator.progress_bar
        self.assertEqual(bar.progress_fraction(), .37)
        self.assertIn("37%", self.panel.loading_indicator.label.text())
        self.panel.web_view.loadProgress.emit(100)
        self.assertTrue(self.panel.loading_indicator.isVisible())
        self.panel.web_view.loadFinished.emit(True)
        self.assertTrue(self.panel.loading_indicator.isVisible())
        self.assertIsNone(bar.progress_fraction())
        script, callback = self.panel.web_view.browser_page.runJavaScript.call_args.args
        self.assertIn("__intracktive_loading", script)
        callback({"reported": True, "loading": False, "frames": 12})
        self.assertFalse(self.panel.loading_indicator.isVisible())
        self.assertEqual(self.panel.loading_status.text(), "Track data ready.")

    def test_loading_flag_and_missing_metadata_never_get_fake_percentages(self):
        self.begin()
        self.panel.web_view.loadFinished.emit(True)
        generation = self.panel._viewer_loading_generation
        for state in (None, {"reported": False}, {"reported": True, "loading": True, "frames": 0}):
            self.panel._web_loading_state(state, generation)
            self.assertTrue(self.panel.loading_indicator.isVisible())
            self.assertIsNone(self.panel.loading_indicator.progress_bar.progress_fraction())
        self.panel._web_loading_state({"reported": True, "loading": False, "frames": 0}, generation)
        self.assertFalse(self.panel.loading_indicator.isVisible())
        self.assertIn("no track data is ready", self.panel.loading_status.text())

    def test_failed_page_and_stopped_viewer_do_not_leave_an_infinite_spinner(self):
        self.begin()
        self.panel.web_view.loadFinished.emit(False)
        self.assertFalse(self.panel.loading_indicator.isVisible())
        self.assertFalse(self.panel._web_loading_timer.isActive())
        self.assertIn("could not open", self.panel.loading_status.text())
        self.begin()
        self.panel.stop_viewer()
        self.assertFalse(self.panel.loading_indicator.isVisible())
        self.assertFalse(self.panel._viewer_document_requested)

    def test_hidden_webgl_page_stops_poll_and_stale_callback_cannot_change_new_request(self):
        self.begin()
        self.panel.web_view.loadFinished.emit(True)
        _script, old_callback = self.panel.web_view.browser_page.runJavaScript.call_args.args
        self.assertTrue(self.panel._web_loading_timer.isActive())
        self.panel.hide()
        self.assertFalse(self.panel._web_loading_timer.isActive())
        self.panel.show()
        self.assertTrue(self.panel._web_loading_timer.isActive())
        self.begin()
        old_callback({"reported": True, "loading": False, "frames": 12})
        self.assertTrue(self.panel._page_loading)
        self.assertTrue(self.panel.loading_indicator.isVisible())

    def test_install_and_process_failures_restore_idle_indicator_state(self):
        self.panel._install_pending = True
        self.panel._refresh_loading_indicator()
        self.assertTrue(self.panel.loading_indicator.isVisible())
        self.assertIsNone(self.panel.loading_indicator.progress_bar.progress_fraction())
        self.panel._install_finished(1, QtCore.QProcess.CrashExit)
        self.assertFalse(self.panel.loading_indicator.isVisible())
        self.assertIn("installation failed", self.panel.loading_status.text())
        self.panel._viewer_start_pending = True
        self.panel._refresh_loading_indicator()
        self.assertTrue(self.panel.loading_indicator.isVisible())
        self.panel._viewer_process_error(QtCore.QProcess.FailedToStart)
        self.assertFalse(self.panel.loading_indicator.isVisible())
        self.assertIn("error", self.panel.loading_status.text())

    def test_delayed_server_start_does_not_reopen_a_stopped_or_replaced_viewer(self):
        old = Mock(state=Mock(return_value=QtCore.QProcess.Running))
        self.panel.viewer_process = old
        self.panel._viewer_start_pending = True
        with patch.object(self.panel, "load_viewer") as load:
            self.panel._load_started_viewer(old)
            load.assert_called_once()
            load.reset_mock()
            self.panel._stop_browser_loading("Viewer stopped.")
            self.panel._load_started_viewer(old)
            load.assert_not_called()
            self.panel._viewer_start_pending = True
            self.panel.viewer_process = Mock()
            self.panel._load_started_viewer(old)
            load.assert_not_called()
        self.panel.viewer_process = None


if __name__ == "__main__":
    unittest.main()
