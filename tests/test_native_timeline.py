"""Timeline input and material lifetime without a native Qt canvas child."""
import json
import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import pytest
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
from celluniverse_napari_app.ui import native_glass
from celluniverse_napari_app.ui.sequence_controls import SequenceTimelineSlider, SliceTimelineSlider
from celluniverse_napari_app.editor.synced_review import FrameRangeSlider


@pytest.fixture(scope="session")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(params=["sequence", "slice", "sync2", "sync4"])
def timeline(app, request):
    window = QtWidgets.QWidget()
    window.resize(750, 140)
    if request.param.startswith("sync"):
        slider = FrameRangeSlider([3, 7, 12, 19, 25, 31], int(request.param[-1]), window)
    else:
        slider = SliceTimelineSlider(window) if request.param == "slice" else SequenceTimelineSlider(window)
        slider.setRange(0, 5)
        if request.param == "sequence":
            slider.set_frame_numbers([3, 7, 12, 19, 25, 31])
    slider.setGeometry(20, 25, 700, 48)
    window.show()
    app.processEvents()
    yield window, slider
    window.close()
    window.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    app.processEvents()


def bridge_context():
    bridge = SimpleNamespace(
        CGSCreateGlassRegion=Mock(side_effect=range(1001, 1101)),
        CGSUpdateGlassRegion=Mock(return_value=2), CGSRemoveGlassRegion=Mock())
    stack = ExitStack()
    stack.enter_context(patch.object(native_glass, "_has_cocoa_window", return_value=True))
    enabled = stack.enter_context(patch.object(native_glass, "glass_effects_enabled", return_value=True))
    stack.enter_context(patch.object(native_glass, "_load_bridge", return_value=bridge))
    return stack, bridge, enabled


def payloads(bridge):
    return {json.loads(call.args[-1])["role"]: (call.args[1:5], json.loads(call.args[-1]))
            for call in bridge.CGSUpdateGlassRegion.call_args_list}


def test_native_pair_moves_one_handle_and_never_creates_canvas_surfaces(app, timeline):
    window, slider = timeline
    stack, bridge, _ = bridge_context()
    with stack, patch.object(slider, "winId", side_effect=AssertionError("native child")):
        slider.grab()
        before = payloads(bridge)
        assert set(before) == {"timeline_track", "timeline_handle"}
        assert bridge.CGSCreateGlassRegion.call_count == 2
        assert not slider.findChildren(QtWidgets.QWidget)
        assert not slider.testAttribute(QtCore.Qt.WA_NativeWindow)
        assert not slider.testAttribute(QtCore.Qt.WA_TranslucentBackground)
        # Playback often suppresses valueChanged, so do not rely on it.
        slider.blockSignals(True)
        slider.setValue(slider.maximum())
        slider.blockSignals(False)
        slider.grab()
        after = payloads(bridge)
        assert after["timeline_handle"][0][0] > before["timeline_handle"][0][0]
        expected = f"Frames {slider.range_text()}" if isinstance(slider, FrameRangeSlider) else slider.bubble_text()
        assert after["timeline_handle"][1]["text"] == expected
        assert after["timeline_track"][1]["fraction"] == 1
        slider.resize(450, 48)
        slider.grab()
        assert payloads(bridge)["timeline_track"][0][2] < after["timeline_track"][0][2]
        assert bridge.CGSCreateGlassRegion.call_count == 2
        slider.hide()
        app.processEvents()
        assert all(not state[1]["visible"] for state in payloads(bridge).values())
        slider.show()
        slider.grab()
        assert all(state[1]["visible"] for state in payloads(bridge).values())
        slider.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        assert bridge.CGSRemoveGlassRegion.call_count == 2


def test_plain_mode_detaches_native_material_without_fake_refraction(app, timeline):
    _, slider = timeline
    stack, bridge, enabled = bridge_context()
    with stack, patch("celluniverse_napari_app.ui.sequence_controls.paint_liquid_glass",
                      side_effect=AssertionError("timeline painted fake glass")):
        slider.grab()
        assert slider._material.handle.active
        enabled.return_value = False
        assert not slider.grab().isNull()
        assert not slider._material.handle.active
        assert all(not state[1]["visible"] for state in payloads(bridge).values())
        enabled.return_value = True
        slider.grab()
        assert slider._material.handle.active
        assert bridge.CGSCreateGlassRegion.call_count == 2
        slider._material.track.close()
        slider._material.handle.close()


def test_native_decoration_preserves_drag_release_signals(app, timeline):
    _, slider = timeline
    stack, _, _ = bridge_context()
    with stack:
        slider.grab()
        released = QtTest.QSignalSpy(slider.sliderReleased)
        values = QtTest.QSignalSpy(slider.valueChanged)
        QtTest.QTest.mousePress(slider, QtCore.Qt.LeftButton, pos=QtCore.QPoint(30, 21))
        QtTest.QTest.mouseMove(slider, QtCore.QPoint(690, 21))
        QtTest.QTest.mouseRelease(slider, QtCore.Qt.LeftButton, pos=QtCore.QPoint(690, 21))
        assert slider.value() == slider.maximum()
        assert not slider.isSliderDown()
        assert len(released) == 1 and len(values) > 0
        slider.grab()
        assert slider._material.handle._state["pressed"] is False
        slider._material.track.close()
        slider._material.handle.close()


def test_playback_shortcuts_and_standard_monitor_keys_remain_distinct(app):
    slider = SequenceTimelineSlider()
    slider.setRange(0, 20)
    slider.set_frame_numbers([n * 3 for n in range(21)])
    slider.setValue(5)
    next_frame = QtTest.QSignalSpy(slider.nextFrameRequested)
    play = QtTest.QSignalSpy(slider.playPauseRequested)
    QtTest.QTest.keyClick(slider, QtCore.Qt.Key_Right)
    QtTest.QTest.keyClick(slider, QtCore.Qt.Key_Space)
    assert len(next_frame) == len(play) == 1 and slider.value() == 5
    assert slider.bubble_text() == "15"
    monitor = SequenceTimelineSlider(playback_shortcuts=False)
    monitor.setRange(10, 99)
    monitor.setValue(15)
    QtTest.QTest.keyClick(monitor, QtCore.Qt.Key_Right)
    assert monitor.value() == 16 and monitor.bubble_text() == "16"
    for widget in (slider, monitor):
        widget.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_monitor_timeline_preserves_absolute_frame_values(app):
    from celluniverse_napari_app.diagnostics.algorithm_monitor import AlgorithmMonitor
    with patch.object(AlgorithmMonitor, "_store_settings"):
        monitor = AlgorithmMonitor()
        try:
            monitor._update_frame_slider([13, 27, 41])
            slider = monitor.frame_slider
            assert isinstance(slider, SequenceTimelineSlider)
            assert slider.minimum() == 13 and slider.maximum() == 41
            slider.setValue(27)
            assert slider.bubble_text() == "27"
            assert slider.displayed_frame_number() == 27
        finally:
            monitor.close()
            monitor.deleteLater()
            app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
