"""Growing wordmark geometry, truthful progress and guarded native rendering."""
from __future__ import annotations

import json
import os
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.ui import native_growing_glass as native
from celluniverse_napari_app.startup import startup_growing_glass as module


@pytest.fixture(scope="module")
def app():
    instance = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    instance.setQuitOnLastWindowClosed(False)
    return instance


@pytest.fixture(scope="module")
def art(app):
    widget = module.StartupSplash(style="fancy", theme="dark")
    assert not widget.asset_error
    yield widget
    widget.close()
    widget.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def render(widget, value):
    image = QtGui.QImage(module.ART_SIZE, QtGui.QImage.Format_ARGB32_Premultiplied)
    image.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(image)
    widget._paint_scene(painter, QtCore.QRectF(image.rect()), value, 0.)
    painter.end()
    image = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
    data = image.constBits()
    data.setsize(image.sizeInBytes())
    return np.frombuffer(data, dtype=np.uint8).reshape(image.height(), image.width(), 4).copy()


def test_top_row_finishes_before_bottom_row_starts():
    assert module.row_progress(-1) == (0., 0.)
    assert module.row_progress(0) == (0., 0.)
    assert module.row_progress(35) == pytest.approx((.5, 0.))
    assert module.row_progress(70) == pytest.approx((1., 0.))
    assert module.row_progress(85) == pytest.approx((1., .5))
    assert module.row_progress(100) == pytest.approx((1., 1.))
    assert module.row_progress(200) == pytest.approx((1., 1.))


def test_counters_and_space_between_rows_stay_transparent():
    # A hollow letter O plus a separated second row exposes accidental filled
    # counters or a rectangular material plate without depending on font data.
    rows = [
        {"bounds": [0, 0, 100, 100], "contours": [
            [[0, 0], [100, 0], [100, 100], [0, 100]],
            [[25, 25], [75, 25], [75, 75], [25, 75]],
        ]},
        {"bounds": [0, 150, 100, 100], "contours": [
            [[0, 150], [100, 150], [100, 250], [0, 250]],
        ]},
    ]
    point = lambda x, y: QtCore.QPointF(x, y)
    partial = module.glyph_path(rows, 35)
    assert partial.contains(point(15, 50))
    assert not partial.contains(point(85, 50))
    assert not partial.contains(point(50, 50))
    assert not partial.contains(point(15, 200))
    complete = module.glyph_path(rows, 100)
    assert complete.contains(point(15, 50))
    assert complete.contains(point(85, 50))
    assert complete.contains(point(15, 200))
    assert not complete.contains(point(50, 50))
    assert not complete.contains(point(50, 125))
    assert not complete.contains(point(150, 50))


def test_packaged_geometry_is_present_and_native_paint_has_no_bitmap_cover(art):
    document = json.loads(module.PATHS.read_text())
    assert document["size"] == [1672, 941]
    assert len(document["rows"]) == 2
    assert all(row["contours"] for row in document["rows"])
    art.native_glass_result = 0
    assert not np.any(render(art, 0)[:, :, 3])
    fallback = render(art, 100)
    assert np.count_nonzero(fallback[:, :, 3]) > 1000
    assert np.all(fallback[0, :, 3] == 0)
    assert np.all(fallback[-1, :, 3] == 0)
    visible = fallback[:, :, 3] > 0
    assert np.array_equal(fallback[:, :, 0][visible], fallback[:, :, 1][visible])
    assert np.array_equal(fallback[:, :, 1][visible], fallback[:, :, 2][visible])
    art.native_glass_result = 2
    try:
        assert not np.any(render(art, 60)), "Qt must not cover SwiftUI's changing glass Shape"
    finally:
        art.native_glass_result = 0


def test_only_real_progress_and_complete_can_fill_wordmark(app):
    widget = module.StartupSplash(style="minimal", theme="dark")
    try:
        widget.set_progress(35, "Importing")
        with patch.object(module.time, "monotonic", return_value=widget._phase_started + 100):
            widget._tick()
        assert widget.visual_progress == 35
        widget.set_progress(10, "Earlier")
        assert widget.progress == 35
        widget.set_progress(100, "Almost ready")
        assert widget.progress == 99
        widget.complete()
        assert widget.progress == 100 and widget._complete
        with patch.object(module.time, "monotonic", return_value=widget._phase_started + .3):
            widget._tick()
        assert widget.visual_progress == pytest.approx(100)
    finally:
        widget.close()
        widget.deleteLater()


def test_offscreen_never_sends_widget_id_to_appkit():
    widget = Mock()
    widget.winId.side_effect = AssertionError("Offscreen ID is not an NSView")
    widget._growing_glass_library = Mock()
    with patch.object(native, "_has_cocoa_window", return_value=False), \
         patch.object(native, "_load_bridge", side_effect=AssertionError("Must not load AppKit")):
        assert native.install(widget, module.PATHS) == 0
        native.update(widget, .5)
        native.remove(widget)
        native.set_calibration(widget, True)
    widget.winId.assert_not_called()
    widget._growing_glass_library.CGSUpdateGrowingGlass.assert_not_called()
    widget._growing_glass_library.CGSRemoveGrowingGlass.assert_not_called()
    widget._growing_glass_library.CGSSetGrowingGlassCalibration.assert_not_called()


def test_failed_native_install_is_reported_as_vector_fallback(art):
    art.native_glass_result = 0
    art._fallback_reported = False
    with patch.object(art, "isVisible", return_value=True), \
         patch.object(native, "install", return_value=0), \
         patch.object(module, "_diagnostic") as diagnostic:
        art._attach_material()
    assert art.native_glass_result == 0
    assert art.property("nativeGlyphGlassResult") == 0
    diagnostic.assert_called_once_with("growing_fallback", material="neutral vector, not native refraction")
    assert np.count_nonzero(render(art, 85)[:, :, 3]) > 1000


def test_native_bridge_rejects_unsuccessful_installation():
    widget = Mock(spec=["winId"])
    widget.winId.return_value = 123
    library = Mock()
    library.CGSInstallGrowingGlass.return_value = 0
    with patch.object(native, "_has_cocoa_window", return_value=True), \
         patch.object(native, "glass_effects_enabled", return_value=True), \
         patch.object(native, "_load_bridge", return_value=library), \
         patch.object(native, "_report") as report:
        assert native.install(widget, module.PATHS) == 0
    assert not hasattr(widget, "_growing_glass_library")
    assert "unavailable" in report.call_args.args[1]


def test_install_rejects_glass_that_was_not_attached_to_the_window():
    widget = Mock(spec=["winId"])
    widget.winId.return_value = 123
    library = Mock()
    library.CGSInstallGrowingGlass.return_value = 2
    library.CGSGrowingGlassInstalled.return_value = 0
    with patch.object(native, "_has_cocoa_window", return_value=True), \
         patch.object(native, "glass_effects_enabled", return_value=True), \
         patch.object(native, "_load_bridge", return_value=library), \
         patch.object(native, "_report"):
        assert native.install(widget, module.PATHS) == 0
    library.CGSRemoveGrowingGlass.assert_called_once_with(123)
    assert not hasattr(widget, "_growing_glass_library")


def test_native_clock_receives_targets_not_python_animation_samples(app):
    widget = module.StartupSplash(style="minimal", theme="dark")
    widget.native_glass_result = 2
    try:
        with patch.object(native, "update") as update, \
             patch.object(native, "progress", return_value=.12):
            widget.set_progress(35)
            widget._tick()
            widget._tick()
            widget.set_progress(20)
            update.assert_called_once_with(widget._surface, .35)
            assert widget.visual_progress == 12
            widget.set_progress(60)
            assert update.call_count == 2
    finally:
        widget.native_glass_result = 0
        widget.close()


def test_completion_waits_for_full_native_path_then_holds_briefly(app):
    widget = module.StartupSplash(style="minimal", theme="dark")
    widget.native_glass_result = 2
    try:
        with patch.object(native, "update") as update:
            widget.complete()
            widget.complete()
            update.assert_called_once_with(widget._surface, 1.)
        start = widget._phase_started
        with patch.object(widget, "close") as close, \
             patch.object(native, "progress", return_value=.98), \
             patch.object(module.time, "monotonic", return_value=start + .8):
            widget._tick()
            close.assert_not_called()  # Old .65 s shutdown would cut this off.
        with patch.object(widget, "close") as close, \
             patch.object(native, "progress", return_value=1.), \
             patch.object(module.time, "monotonic", side_effect=[start+1, start+1.2]):
            with patch.object(module, "_diagnostic"):
                widget._tick()
                close.assert_not_called()
                widget._tick()
                close.assert_called_once()
    finally:
        widget.native_glass_result = 0
        widget.close()


def test_full_wordmark_waits_for_permission_without_claiming_ready(app):
    widget = module.StartupSplash(style="fancy", theme="dark")
    widget.native_glass_result = 0
    try:
        widget.set_progress(82, "Waiting for file access")
        with patch.object(module.time, "monotonic", return_value=widget._started + 4), patch.object(widget, "close") as close:
            widget._tick()
            assert widget.visual_progress == 100
            assert widget.progress == 82
            assert not widget._complete
            close.assert_not_called()
            widget.complete()
            widget._tick()
            close.assert_called_once()
    finally:
        widget.close()


def test_full_native_wordmark_holds_until_editor_ready(app):
    widget = module.StartupSplash(style="minimal", theme="dark")
    widget.native_glass_result = 2
    try:
        with patch.object(native, "progress", return_value=1.), patch.object(widget, "close") as close:
            widget._tick()
            assert widget.visual_progress == 100
            assert not widget._complete
            close.assert_not_called()
    finally:
        widget.native_glass_result = 0
        widget.close()
