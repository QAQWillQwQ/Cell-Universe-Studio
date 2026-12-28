from __future__ import annotations

import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.ui.ui_activity import UiActivityMonitor, ui_activity_monitor
from celluniverse_napari_app.ui.visual_shell import AnimatedCellBackdrop


class FakeApplication(QtCore.QObject):
    applicationStateChanged = QtCore.pyqtSignal(object)

    def applicationState(self):
        return QtCore.Qt.ApplicationActive


class FakeActivity(QtCore.QObject):
    activityChanged = QtCore.pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.active = True

    def set_active(self, active):
        self.active = active
        self.activityChanged.emit(active)


class UiActivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.now = 100.0
        self.clock = patch(
            "celluniverse_napari_app.ui.ui_activity.time.monotonic",
            side_effect=lambda: self.now,
        )
        self.clock.start()
        self.fake_app = FakeApplication()
        self.monitor = UiActivityMonitor(self.fake_app)
        self.changes = []
        self.monitor.activityChanged.connect(self.changes.append)

    def tearDown(self):
        self.monitor._idle_timer.stop()
        self.fake_app.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.clock.stop()

    def test_monitor_is_one_application_owned_instance(self):
        first = ui_activity_monitor()
        self.assertIs(first, ui_activity_monitor())
        self.assertIs(first.parent(), self.app)

    def test_idle_has_one_deadline_and_no_recurring_timer(self):
        self.assertTrue(self.monitor.active)
        self.assertTrue(self.monitor._idle_timer.isSingleShot())
        self.assertEqual(self.monitor._idle_timer.interval(), 30_000)
        self.now += 31
        self.monitor._idle_timer.stop()  # A single-shot timer stops before delivery.
        self.monitor._idle_deadline_reached()
        self.assertFalse(self.monitor.active)
        self.assertFalse(self.monitor._idle_timer.isActive())
        self.assertEqual(self.changes, [False])

    def test_background_pauses_immediately_and_activation_resumes(self):
        self.fake_app.applicationStateChanged.emit(QtCore.Qt.ApplicationInactive)
        self.assertFalse(self.monitor.active)
        self.assertFalse(self.monitor._idle_timer.isActive())
        self.monitor._note_activity()
        self.assertFalse(self.monitor.active)
        self.now += 80
        self.fake_app.applicationStateChanged.emit(QtCore.Qt.ApplicationActive)
        self.assertTrue(self.monitor.active)
        self.assertTrue(self.monitor._idle_timer.isActive())
        self.assertEqual(self.monitor._last_activity, self.now)
        self.assertEqual(self.changes, [False, True])

    def test_paint_layout_and_synthetic_events_do_not_prevent_idle(self):
        before = self.monitor._last_activity
        self.now += 5
        for kind, spontaneous in (
            (QtCore.QEvent.Paint, True),
            (QtCore.QEvent.LayoutRequest, True),
            (QtCore.QEvent.HoverMove, True),
            (QtCore.QEvent.MouseMove, False),
        ):
            event = Mock()
            event.type.return_value = kind
            event.spontaneous.return_value = spontaneous
            self.assertFalse(self.monitor.eventFilter(None, event))
        self.assertEqual(self.monitor._last_activity, before)

    def test_real_input_resumes_without_consuming_it(self):
        self.monitor._set_active(False)
        self.monitor._idle_timer.stop()
        self.now += 40
        event = Mock()
        event.type.return_value = QtCore.QEvent.KeyPress
        event.spontaneous.return_value = True
        self.assertFalse(self.monitor.eventFilter(None, event))
        self.assertTrue(self.monitor.active)
        self.assertTrue(self.monitor._idle_timer.isActive())
        self.assertEqual(self.monitor._last_activity, self.now)

    def test_mouse_reset_throttle_never_shortens_idle_deadline(self):
        with patch.object(self.monitor._idle_timer, "start") as start:
            self.now += 0.4
            self.monitor._note_activity()
            start.assert_not_called()
            self.assertEqual(self.monitor._last_activity, self.now)
            self.now = 130.0
            self.monitor._idle_deadline_reached()
            self.assertTrue(self.monitor.active)
            self.assertGreaterEqual(start.call_args.args[0], 400)
            self.assertLessEqual(start.call_args.args[0], 401)
            self.now = 130.5
            self.monitor._idle_deadline_reached()
            self.assertFalse(self.monitor.active)


class BackdropActivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.activity = FakeActivity()
        with patch(
            "celluniverse_napari_app.ui.visual_shell.ui_activity_monitor",
            return_value=self.activity,
        ):
            self.backdrop = AnimatedCellBackdrop()
        self.backdrop.show()
        self.movie = Mock()
        self.movie.state.return_value = QtGui.QMovie.Running
        self.backdrop._movie = self.movie
        self.backdrop.set_wallpaper("cell_gif")

    def tearDown(self):
        self.backdrop.close()
        self.backdrop.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_visible_foreground_movie_keeps_playing_while_idle(self):
        with patch.object(QtWidgets.QApplication, "applicationState", return_value=QtCore.Qt.ApplicationActive):
            self.activity.set_active(False)
            self.movie.setPaused.assert_called_with(False)
        with patch.object(QtWidgets.QApplication, "applicationState", return_value=QtCore.Qt.ApplicationInactive):
            self.backdrop._synchronize_playback()
            self.movie.setPaused.assert_called_with(True)

    def test_background_pauses_for_review_and_resumes_on_return(self):
        review = QtWidgets.QWidget()
        review.setProperty("lineageReviewWindow", True)
        with patch.object(QtWidgets.QApplication, "applicationState", return_value=QtCore.Qt.ApplicationActive), \
                patch.object(QtWidgets.QApplication, "activeWindow", return_value=review) as focus:
            self.backdrop._synchronize_playback()
            self.movie.setPaused.assert_called_with(True)
            focus.return_value = self.backdrop.window()
            self.backdrop._synchronize_playback()
            self.movie.setPaused.assert_called_with(False)
        review.close()

    def test_activity_cannot_resume_movie_on_scientific_or_hidden_page(self):
        self.backdrop.set_running(False)
        self.activity.set_active(False)
        self.activity.set_active(True)
        self.movie.setPaused.assert_called_with(True)
        self.backdrop.set_running(True)
        self.backdrop.hide()
        self.activity.set_active(True)
        self.movie.setPaused.assert_called_with(True)


class AppearanceActivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        # Exercise the production callback without loading data or Napari.
        from celluniverse_napari_app.app.local_app import CellUniverseLocalApp

        class AppearanceWindow(QtWidgets.QMainWindow):
            _synchronize_appearance_polling = (
                CellUniverseLocalApp._synchronize_appearance_polling
            )

        self.window = AppearanceWindow()
        self.window._activity_monitor = FakeActivity()
        self.window._appearance_poll_timer = QtCore.QTimer(self.window)
        self.window._appearance_poll_timer.setInterval(750)
        self.window._refresh_system_appearance = Mock()
        self.window.theme_combo = QtWidgets.QComboBox(self.window)
        for mode in ("system", "dark", "light"):
            self.window.theme_combo.addItem(mode, mode)
        self.window._activity_monitor.activityChanged.connect(
            self.window._synchronize_appearance_polling
        )
        self.window.show()

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_system_poll_stops_idle_and_refreshes_once_on_resume(self):
        window = self.window
        window._synchronize_appearance_polling()
        window._synchronize_appearance_polling()
        self.assertTrue(window._appearance_poll_timer.isActive())
        window._refresh_system_appearance.assert_called_once()
        window._activity_monitor.set_active(False)
        self.assertFalse(window._appearance_poll_timer.isActive())
        window._activity_monitor.set_active(True)
        self.assertTrue(window._appearance_poll_timer.isActive())
        self.assertEqual(window._refresh_system_appearance.call_count, 2)

    def test_manual_theme_and_hidden_window_do_not_poll(self):
        window = self.window
        for mode in ("dark", "light"):
            window.theme_combo.setCurrentIndex(window.theme_combo.findData(mode))
            window._synchronize_appearance_polling()
            self.assertFalse(window._appearance_poll_timer.isActive())
        window.theme_combo.setCurrentIndex(0)
        window.hide()
        window._synchronize_appearance_polling()
        self.assertFalse(window._appearance_poll_timer.isActive())
        window._refresh_system_appearance.assert_not_called()


if __name__ == "__main__":
    unittest.main()
