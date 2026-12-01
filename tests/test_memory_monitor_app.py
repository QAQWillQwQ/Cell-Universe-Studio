"""Exercise the app Settings actions without constructing scientific viewers."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_DISABLE_GLASS", "1")

from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
from celluniverse_napari_app.ui.memory_monitor import ENABLED_KEY


class Host(QtWidgets.QMainWindow):
    _memory_pages = CellUniverseLocalApp._memory_pages
    _install_memory_monitor = CellUniverseLocalApp._install_memory_monitor
    _install_startup_design_menu = CellUniverseLocalApp._install_startup_design_menu
    _install_quit_action = CellUniverseLocalApp._install_quit_action
    _show_memory_details = CellUniverseLocalApp._show_memory_details


class MemoryMonitorAppTests(unittest.TestCase):
    def test_settings_and_details_use_existing_pages_and_preserve_preference(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with tempfile.TemporaryDirectory() as directory:
            host = Host()
            host.settings = QtCore.QSettings(str(Path(directory) / "settings.ini"), QtCore.QSettings.IniFormat)
            host.settings.setValue(ENABLED_KEY, False)
            host.pages = QtWidgets.QStackedWidget(host)
            editor = QtWidgets.QWidget()
            host.page_keys = {"initializer": host.pages.addWidget(editor)}
            extra = QtWidgets.QWidget()
            host._initializer_windows = (SimpleNamespace(builder=extra),)
            host.page_factories = {"lineage_creator": lambda: self.fail("Monitor opened a page")}
            with patch("celluniverse_napari_app.ui.memory_monitor.MemoryMonitor._request_sample"):
                host._install_memory_monitor(host.menuBar().addMenu("Settings"))
                self.assertFalse(host.memory_monitor.is_enabled())
                host.memory_monitor_action.setChecked(True)
                self.assertTrue(host.memory_monitor.is_enabled())
                self.assertEqual(host._memory_pages(), {"Cell Initializer": editor, "Extra workspace 1": extra})
                host.memory_monitor_action.setChecked(False)
                self.assertFalse(host.memory_monitor.isVisible())
                host._show_memory_details()
                self.assertTrue(host.memory_monitor_action.isChecked())
                self.assertTrue(host.memory_monitor.details.isVisible())
                self.assertIn("Cell Initializer", host.memory_monitor.details._text)
                host.memory_monitor.shutdown()
                self.assertTrue(host.settings.value(ENABLED_KEY, type=bool))
                host.deleteLater()
                extra.deleteLater()
                app.processEvents()


def test_startup_menu_restores_selection_on_next_open(tmp_path, monkeypatch):
    from celluniverse_napari_app.startup.startup_entry import DESIGN_SETTING, DESIGNS
    monkeypatch.delenv("CELL_GENESIS_STARTUP_DESIGN", raising=False)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    path = str(tmp_path / "settings.ini")

    def open_settings():
        host = Host()
        host.settings = QtCore.QSettings(path, QtCore.QSettings.IniFormat)
        menu = host.menuBar().addMenu("Settings")
        host._install_startup_design_menu(menu)
        actions = menu.actions()[0].menu().actions()
        return host, {action.data(): action for action in actions}

    window, actions = open_settings()
    assert actions.keys() == DESIGNS.keys()
    assert actions["floating"].isChecked()
    for selected in DESIGNS:
        actions[selected].trigger()
        assert [key for key, action in actions.items() if action.isChecked()] == [selected]
        assert QtCore.QSettings(path, QtCore.QSettings.IniFormat).value(DESIGN_SETTING) == selected
    reopened, restored = open_settings()
    assert restored["minimal"].isChecked()
    window.close()
    reopened.close()
