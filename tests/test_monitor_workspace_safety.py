from __future__ import annotations

import os
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
from celluniverse_napari_app.ui.viewer_controls import OverlaySidebarHost, ViewerHostFrame


class CloseHarness(CellUniverseLocalApp):
    def __init__(self):
        QtWidgets.QMainWindow.__init__(self)
        self.pages = QtWidgets.QStackedWidget(self)
        self.monitor = QtWidgets.QWidget()
        self.monitor.is_algorithm_busy = Mock(return_value=True)
        self.page_keys = {"monitor": self.pages.addWidget(self.monitor)}
        self.open_page = Mock()
        self._algorithm_close_notice = None
        self._cancel_dataset_preparation = Mock()


class WorkspaceSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def dispose(self, widget):
        widget.hide()
        widget.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_overlay_never_reduces_scene_and_toggle_remains_accessible(self):
        content, sidebar = QtWidgets.QWidget(), QtWidgets.QFrame()
        host = OverlaySidebarHost(content, sidebar, sidebar_width=360)
        widths = []
        host.sidebarWidthChanged.connect(widths.append)
        try:
            host.show()
            for width in (1000, 1440, 2100):
                host.resize(width, 800)
                self.app.processEvents()
                self.assertEqual(content.geometry(), host.rect())
                self.assertTrue(sidebar.geometry().contains(host.toggle_button.geometry()))
                self.assertEqual(host.visible_sidebar_width, 360)
                host.set_expanded(False)
                self.assertEqual(host.visible_sidebar_width, 0)
                self.assertEqual(content.geometry(), host.rect())
                self.assertTrue(host.rect().contains(host.toggle_button.geometry()))
                host.set_expanded(True)
            self.assertIn(0, widths)
            self.assertIn(360, widths)
            self.assertTrue(sidebar.property("overlaySidebar"))
        finally:
            self.dispose(host)

    def test_window_close_is_rejected_before_any_other_shutdown(self):
        window = CloseHarness()
        try:
            event = QtGui.QCloseEvent()
            window.closeEvent(event)
            self.assertFalse(event.isAccepted())
            window._cancel_dataset_preparation.assert_not_called()
            window.open_page.assert_called_once_with("monitor")
            notice = window._algorithm_close_notice
            self.assertIsNotNone(notice)
            self.assertFalse(window._algorithm_allows_close())
            self.assertIs(window._algorithm_close_notice, notice)
        finally:
            self.dispose(window)

    def test_application_quit_is_rejected_and_paused_session_is_allowed(self):
        window = CloseHarness()
        try:
            event = QtCore.QEvent(QtCore.QEvent.Type(20))
            self.assertTrue(window.eventFilter(self.app, event))
            self.assertFalse(event.isAccepted())
            window.monitor.is_algorithm_busy.return_value = False
            self.assertTrue(window._algorithm_allows_close())
        finally:
            self.dispose(window)

    def test_unopened_monitor_never_gets_created_to_check_close(self):
        window = CloseHarness()
        try:
            window.page_keys.clear()
            self.assertTrue(window._algorithm_allows_close())
            window.open_page.assert_not_called()
        finally:
            self.dispose(window)

    def test_native_quit_action_routes_through_the_running_guard(self):
        window = CloseHarness()
        try:
            window._install_quit_action(window.menuBar().addMenu("Settings"))
            window.quit_action.trigger()
            self.assertEqual(window.quit_action.menuRole(), QtWidgets.QAction.QuitRole)
            self.assertEqual(window.quit_action.shortcutContext(), QtCore.Qt.ApplicationShortcut)
            window._cancel_dataset_preparation.assert_not_called()
            self.assertIsNotNone(window._algorithm_close_notice)
        finally:
            self.dispose(window)

    def test_narrow_viewer_wraps_actions_without_covering_left_controls(self):
        host = ViewerHostFrame()
        host.resize(250, 400)
        left = QtWidgets.QToolButton(); left.setFixedSize(30, 30)
        mode = QtWidgets.QToolButton(); mode.setFixedSize(30, 30)
        panel = QtWidgets.QWidget(); panel.hide()
        host.set_top_left_widgets(left, panel, mode)
        actions = [QtWidgets.QToolButton() for _ in range(9)]
        for action in actions:
            action.setFixedSize(30, 30)
        host.set_corner_widgets(*actions)
        try:
            host.show(); left.show(); mode.show()
            for action in actions:
                action.show()
            host.position_top_left_widgets()
            self.app.processEvents()
            for index, action in enumerate(actions):
                self.assertTrue(host.rect().contains(action.geometry()))
                for other in actions[index + 1:] + [left, mode]:
                    self.assertFalse(action.geometry().intersects(other.geometry()))
            self.assertGreater(len({action.y() for action in actions}), 1)
            actions[0].hide()
            self.app.processEvents()
            self.assertTrue(host.rect().contains(actions[-1].geometry()))
        finally:
            self.dispose(host)


if __name__ == "__main__":
    unittest.main()
