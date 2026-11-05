"""Memory HUD estimates buffers without touching their contents or GL views."""
import json
import ctypes
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_DISABLE_GLASS", "1")

import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.runtime import memory_usage
from celluniverse_napari_app.ui import memory_monitor


def test_shared_root_views_and_tiff_caches_are_counted_once():
    root = np.zeros((8, 10), dtype=np.float32)
    private = np.zeros(12, dtype=np.uint16)
    cached = np.zeros(15, dtype=np.uint8)
    store = SimpleNamespace(_cache={0: root, 1: cached}, _preview_cache={0: root[::2]})
    pages = {"Initializer": SimpleNamespace(volume=root, _sequence_store=store),
             "Sync view": SimpleNamespace(volume=root[:, 2:]),
             "Monitor": {"buffer": private}}
    result = memory_usage.page_memory(pages)
    assert result.shared_bytes == root.nbytes + cached.nbytes
    assert result.pages == {"Initializer": 0, "Sync view": 0, "Monitor": private.nbytes}
    assert result.known_bytes == root.nbytes + cached.nbytes + private.nbytes
    assert not result.limited


def test_array_collection_is_bounded_and_does_not_evaluate_lazy_properties():
    class Model:
        def __init__(self):
            self.volume = np.ones(5)
        @property
        def layers(self):
            raise AssertionError("No lazy property evaluation")
    assert memory_usage.page_memory({"Page": Model()}).pages["Page"] == 40
    result = memory_usage.page_memory({"Page": [object() for _ in range(100)]}, max_nodes=3)
    assert result.limited


def test_nested_shared_lists_have_one_global_reference_budget():
    visited_references = []
    class CountedList(list):
        def __iter__(self):
            for value in super().__iter__():
                visited_references.append(id(value))
                yield value
    array = np.zeros(9, dtype=np.uint8)
    nested = CountedList([CountedList([array]*1000) for _ in range(32)])
    result = memory_usage.page_memory({"Page": nested}, max_nodes=64)
    assert len(visited_references) <= 63
    assert result.limited
    assert result.known_bytes == array.nbytes
    # Repeated references to a collection do not duplicate its allocation.
    result = memory_usage.page_memory({"Page": [[array]*5]*4}, max_nodes=64)
    assert result.pages["Page"] == array.nbytes and not result.limited


def test_memory_sampler_prefers_live_physical_footprint_and_includes_children():
    with patch.object(memory_usage, "_darwin_process_ids", return_value=[8, 19]), \
            patch.object(memory_usage, "_darwin_footprint", side_effect=(1234, 456)):
        result = memory_usage.process_memory()
    assert result.bytes == 1690
    assert result.metric == "Physical footprint"
    assert result.process_count == 2


def test_vanished_child_does_not_erase_valid_parent_measurement():
    with patch.object(memory_usage, "_darwin_process_ids", return_value=[8, 19]), \
            patch.object(memory_usage, "_darwin_footprint", side_effect=(1234, None)):
        result = memory_usage.process_memory()
    assert result.bytes == 1234 and result.process_count == 1


def test_darwin_child_list_returns_a_pid_count_instead_of_byte_count():
    def enumerate_children(parent, buffer, size):
        if parent == 8:
            ctypes.cast(buffer, ctypes.POINTER(ctypes.c_int))[0] = 19
            return 1
        return 0
    library = SimpleNamespace(proc_listchildpids=Mock(side_effect=enumerate_children))
    with patch.object(memory_usage.sys, "platform", "darwin"), \
            patch.object(memory_usage._darwin_footprint, "_library", library, create=True):
        assert memory_usage._darwin_process_ids(8) == [8, 19]


def test_snap_restore_across_monitors_negative_coordinates_and_removed_screen():
    screens = [("left", QtCore.QRect(-1920, 20, 1920, 1000)),
               ("main", QtCore.QRect(0, 0, 2560, 1400))]
    size = QtCore.QSize(88, 88)
    position, state = memory_monitor.snap_to_edge(QtCore.QPoint(-800, 30), size, screens)
    assert state["screen"] == "left" and state["edge"] == "top"
    assert position == QtCore.QPoint(-800, 28)
    assert memory_monitor.restore_position(state, size, screens) == position
    moved = memory_monitor.restore_position(state, size, screens[1:])
    assert screens[1][1].contains(QtCore.QRect(moved, size))
    position, state = memory_monitor.snap_to_edge(QtCore.QPoint(9000, -9000), size, screens)
    assert screens[1][1].contains(QtCore.QRect(position, size))
    assert state["edge"] in ("top", "right")


def test_toggle_click_details_sampling_and_shutdown_keep_preference(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = QtCore.QSettings(str(tmp_path / "memory.ini"), QtCore.QSettings.IniFormat)
    settings.setValue(memory_monitor.ENABLED_KEY, False)
    parent = QtWidgets.QWidget()
    native = Mock(active=False)
    native.update.return_value = False
    provider = Mock(return_value={"Initializer": np.zeros(1024, dtype=np.uint8)})
    with patch.object(memory_monitor, "NativeGlassRegion", return_value=native) as region, \
            patch.object(QtCore.QThreadPool, "globalInstance") as pool:
        monitor = memory_monitor.MemoryMonitor(parent, settings, provider)
        assert {call.kwargs["role"] for call in region.call_args_list} == {"memory_orb", "memory_details"}
        assert not monitor.is_enabled() and monitor.isHidden()
        monitor.set_enabled(True)
        assert monitor.is_enabled() and monitor._timer.isActive()
        assert settings.value(memory_monitor.ENABLED_KEY, type=bool)
        pool.return_value.start.assert_called_once()
        # A slow sample cannot queue a growing list of jobs.
        monitor._request_sample()
        pool.return_value.start.assert_called_once()
        monitor._sample_ready(memory_usage.ProcessMemory(2*1024**3, "Physical footprint"))
        assert monitor._label == "2.00 GB"
        assert monitor.toolTip() == ""
        assert "2.00 GB" in monitor.accessibleDescription()
        provider.assert_not_called()  # Page accounting only while detail is open.
        monitor.toggle_details()
        assert monitor.details.isVisible()
        assert "Initializer" in monitor.details._text and "Physical footprint" in monitor.details._text
        assert "not OS measurements per page" in monitor.details._text
        provider.assert_called_once()
        monitor.toggle_details()
        assert not monitor.details.isVisible()
        monitor.set_enabled(False)
        assert not monitor._timer.isActive() and monitor.isHidden()
        monitor.set_enabled(True)
        monitor.shutdown()
        assert settings.value(memory_monitor.ENABLED_KEY, type=bool)  # Quit is not hide preference.
        assert not monitor._timer.isActive()
        native.close.assert_called()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    parent.close()


def test_drag_snaps_and_persists_instead_of_opening_details(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = QtCore.QSettings(str(tmp_path / "memory.ini"), QtCore.QSettings.IniFormat)
    settings.setValue(memory_monitor.ENABLED_KEY, False)
    with patch.object(memory_monitor.MemoryMonitor, "_request_sample"), \
            patch.object(memory_monitor, "NativeGlassRegion"):
        monitor = memory_monitor.MemoryMonitor(None, settings, lambda: {})
        monitor.move(100, 100)
        monitor._screens = lambda: [("main", QtCore.QRect(0, 0, 1000, 800))]
        with patch.object(monitor, "toggle_details") as details:
            def event(kind, local, global_, button, buttons):
                return QtGui.QMouseEvent(kind, QtCore.QPointF(*local), QtCore.QPointF(*global_), button, buttons, QtCore.Qt.NoModifier)
            monitor.mousePressEvent(event(QtCore.QEvent.MouseButtonPress, (10,10), (110,110), QtCore.Qt.LeftButton, QtCore.Qt.LeftButton))
            monitor.mouseMoveEvent(event(QtCore.QEvent.MouseMove, (10,10), (995,410), QtCore.Qt.NoButton, QtCore.Qt.LeftButton))
            monitor.mouseReleaseEvent(event(QtCore.QEvent.MouseButtonRelease, (10,10), (995,410), QtCore.Qt.LeftButton, QtCore.Qt.NoButton))
            details.assert_not_called()
        state = json.loads(settings.value(memory_monitor.POSITION_KEY))
        assert state["edge"] == "right"
        assert monitor.x() == 904
        assert QtCore.QRect(0,0,1000,800).contains(monitor.geometry())
        monitor.shutdown()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.mark.parametrize("screen_height", (260, 100, 700))
def test_details_fit_short_screen_and_scroll_reaches_last_note(tmp_path, screen_height):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = QtCore.QSettings(str(tmp_path / "memory.ini"), QtCore.QSettings.IniFormat)
    settings.setValue(memory_monitor.ENABLED_KEY, False)
    native = Mock()
    native.update.return_value = True
    pages = {"Page 0": np.zeros(8, dtype=np.uint8)}
    with patch.object(memory_monitor, "NativeGlassRegion", return_value=native):
        monitor = memory_monitor.MemoryMonitor(None, settings, lambda: pages)
        screen = QtCore.QRect(-400, 40, 360, screen_height)
        monitor._details_available_geometry = lambda: screen
        monitor.move(-390, screen.bottom()-30)
        monitor.toggle_details()
        assert screen.contains(monitor.details.geometry())
        assert monitor.details.height() <= screen.height()-24
        initial_height = monitor.details.height()
        pages.update({f"Page {number}": np.zeros(8, dtype=np.uint8) for number in range(1, 35)})
        monitor._refresh_details()  # The 1 Hz refresh can grow an already open panel.
        assert monitor.details.height() >= initial_height
        assert screen.contains(monitor.details.geometry())
        full_text = monitor.details._text
        assert "Page 0" in full_text and "Page 34" in full_text
        assert "some GPU allocations cannot be attributed" in full_text
        assert monitor.details.accessibleDescription() == full_text
        first_page = monitor.details._visible_text()
        assert "Page 34" not in first_page
        wheel = QtGui.QWheelEvent(QtCore.QPointF(30, 30), QtCore.QPointF(-370, 70),
            QtCore.QPoint(), QtCore.QPoint(0, -120), QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
        reached_lines = set(first_page.split("\n"))
        for _ in range(len(monitor.details._wrapped_lines)):
            monitor.details.wheelEvent(wheel)
            reached_lines.update(monitor.details._visible_text().split("\n"))
        assert wheel.isAccepted()
        assert monitor.details._scroll_offset == monitor.details._maximum_offset()
        last_page = monitor.details._visible_text()
        assert monitor.details._wrapped_lines[-1] in last_page
        assert "attributed." in last_page
        assert set(monitor.details._wrapped_lines) <= reached_lines
        assert monitor.details._text == full_text
        # Native paint receives this viewport, not the entire overflowing text.
        monitor.details.paintEvent(QtGui.QPaintEvent(monitor.details.rect()))
        assert native.update.call_args.kwargs["text"] == last_page
        monitor.shutdown()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
