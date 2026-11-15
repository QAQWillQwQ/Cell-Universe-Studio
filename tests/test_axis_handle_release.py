"""Exercise Qt and napari together, including motion after the button is up."""
from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pytest
from qtpy import QtCore, QtGui, QtWidgets
import test_axis_handle_drag as _fixtures  # Configure test runtime paths before napari imports.
from napari.layers.points._points_mouse_bindings import select
from napari.utils.interactions import (
    mouse_move_callbacks, mouse_press_callbacks, mouse_release_callbacks,
)
from test_3d_edit_performance import mouse_event


@pytest.fixture
def drag():
    _fixtures.AxisHandleDragTests.setUpClass()
    case = _fixtures.AxisHandleDragTests()
    case.setUp()
    try:
        yield case
    finally:
        case.tearDown()


def qt_event(kind, position, *, buttons=None):
    button = QtCore.Qt.NoButton if kind == QtCore.QEvent.MouseMove else QtCore.Qt.LeftButton
    if buttons is None:
        buttons = QtCore.Qt.NoButton if kind == QtCore.QEvent.MouseButtonRelease else QtCore.Qt.LeftButton
    return QtGui.QMouseEvent(kind, QtCore.QPointF(*position), button, buttons, QtCore.Qt.NoModifier)


def gesture(case, kind):
    points = case.screen_points()
    start = points[3]
    unit = start - points[0]
    unit /= np.linalg.norm(unit)
    return start, (unit if kind == 'resize' else np.asarray([-unit[1], unit[0]])) * 30


def layer_for(case):
    return case.editor.napari_viewer.layers['selected 3D center and XYZ handles']


def native_event(layer, kind, position, screen, *, dragging=False):
    return mouse_event(type=kind, position=tuple(position), pos=screen, is_dragging=dragging)


def assert_released(case, layer):
    assert case.editor._axis_handle_drag.state is None
    assert case.editor._dragging_control_point is None
    assert not layer._mouse_drag_gen
    assert not layer._persisted_mouse_event
    assert layer._drag_start is None
    np.testing.assert_allclose(layer.data, case.editor._selected_control_points()[0], atol=1e-5)


@pytest.mark.parametrize('kind', ['rotate', 'resize'])
def test_native_fallback_receives_release_after_qt_misses_press(drag, kind):
    """A real Points.select generator must see the same release as Studio."""
    e, layer = drag.editor, layer_for(drag)
    start, delta = gesture(drag, kind)
    world = np.asarray(layer.data[3]) * layer.scale
    with patch.object(e._axis_handle_drag, 'hit', return_value=None), \
            patch.object(e, '_control_point_hit_index', return_value=3), \
            patch.object(layer, '_get_value_', return_value=3):
        assert select not in layer.mouse_drag_callbacks
        assert e._select_control_point_on_press in layer.mouse_drag_callbacks
        assert not e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseButtonPress, start))
        mouse_press_callbacks(layer, native_event(layer, 'mouse_press', world, start))
        assert e._axis_handle_drag.state is not None
        moved_world = world + np.asarray([0., 7., 11.])
        if not e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseMove, start + delta)):
            mouse_move_callbacks(layer, native_event(layer, 'mouse_move', moved_world, start + delta, dragging=True))
        if not e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseButtonRelease, start + delta)):
            mouse_release_callbacks(layer, native_event(layer, 'mouse_release', moved_world, start + delta))
        saved_geometry = drag.state()
        saved_points = layer.data.copy()
        hover = qt_event(QtCore.QEvent.MouseMove, start + delta + 100, buttons=QtCore.Qt.NoButton)
        if not e.eventFilter(drag.canvas, hover):
            mouse_move_callbacks(layer, native_event(layer, 'mouse_move', moved_world + 20, start + delta + 100))
        np.testing.assert_array_equal(layer.data, saved_points)
        assert drag.state() == saved_geometry
        assert_released(drag, layer)


@pytest.mark.parametrize('kind', ['rotate', 'resize'])
def test_no_button_motion_finishes_lost_qt_release_without_applying_hover(drag, kind):
    e, layer = drag.editor, layer_for(drag)
    start, delta = gesture(drag, kind)
    assert e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseButtonPress, start))
    assert e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseMove, start + delta))
    saved_geometry = drag.state()
    # A display tick may still be pending. Release must flush the accepted
    # geometry, rather than retain the last rendered (older) handle positions.
    accepted_points = np.asarray(e._selected_control_points()[0]).copy()
    e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseMove, start + delta + 100,
                                      buttons=QtCore.Qt.NoButton))
    assert drag.state() == saved_geometry
    np.testing.assert_allclose(layer.data, accepted_points, atol=1e-5)
    assert_released(drag, layer)
    saved_points = layer.data.copy()
    e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseMove, start + delta + 200,
                                      buttons=QtCore.Qt.NoButton))
    assert drag.state() == saved_geometry
    np.testing.assert_array_equal(layer.data, saved_points)


def test_release_outside_canvas_finishes_active_qt_drag(drag):
    e, layer = drag.editor, layer_for(drag)
    start, delta = gesture(drag, 'rotate')
    assert e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseButtonPress, start))
    assert e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseMove, start + delta))
    before = drag.state()
    other_widget = QtWidgets.QWidget(e)
    # Coordinates belong to another widget and must not be applied to geometry.
    e.eventFilter(other_widget, qt_event(QtCore.QEvent.MouseButtonRelease, [0., 0.]))
    assert drag.state() == before
    assert_released(drag, layer)


def test_escape_during_native_fallback_drops_all_suspended_point_movers(drag):
    e, layer = drag.editor, layer_for(drag)
    start, delta = gesture(drag, 'rotate')
    world = np.asarray(layer.data[3]) * layer.scale
    before = drag.state()
    with patch.object(e, '_control_point_hit_index', return_value=3), \
            patch.object(layer, '_get_value_', return_value=3):
        mouse_press_callbacks(layer, native_event(layer, 'mouse_press', world, start))
        mouse_move_callbacks(layer, native_event(layer, 'mouse_move', world + [0., 7., 11.], start + delta, dragging=True))
        event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier)
        assert e.eventFilter(drag.canvas, event)
        mouse_move_callbacks(layer, native_event(layer, 'mouse_move', world + 100, start + delta + 100))
        assert drag.state() == before
        assert_released(drag, layer)


@pytest.mark.parametrize('interruption', ['hover', 'focus_out', 'hide', 'modal_release'])
def test_interrupted_native_drag_keeps_last_edit_and_finishes_recovery(drag, interruption):
    e, layer = drag.editor, layer_for(drag)
    start, delta = gesture(drag, 'rotate')
    world = np.asarray(layer.data[3]) * layer.scale
    with patch.object(e, '_control_point_hit_index', return_value=3), \
            patch.object(layer, '_get_value_', return_value=3):
        mouse_press_callbacks(layer, native_event(layer, 'mouse_press', world, start))
        if not e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseMove, start + delta)):
            mouse_move_callbacks(layer, native_event(layer, 'mouse_move', world + [0., 7., 11.],
                                                    start + delta, dragging=True))
        accepted = drag.state()
        canonical_points = np.asarray(e._selected_control_points()[0])
        if interruption == 'hover':
            event = qt_event(QtCore.QEvent.MouseMove, start + delta + 100, buttons=QtCore.Qt.NoButton)
            e.eventFilter(drag.canvas, event)
        elif interruption == 'modal_release':
            dialog = QtWidgets.QDialog(e)
            with patch.object(QtWidgets.QApplication, 'activeModalWidget', return_value=dialog):
                e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseButtonRelease, start + delta + 100))
        else:
            kind = QtCore.QEvent.FocusOut if interruption == 'focus_out' else QtCore.QEvent.Hide
            e.eventFilter(drag.canvas, QtCore.QEvent(kind))
        # A later ordinary hover must not resume an interrupted native mover.
        mouse_move_callbacks(layer, native_event(layer, 'mouse_move', world + 100, start + delta + 100))
        assert drag.state() == accepted
        np.testing.assert_allclose(layer.data, canonical_points, atol=1e-5)
        assert_released(drag, layer)
        recovered = json.loads(e._initializer_recovery_path().read_text())['working_cells_by_index']['0'][0]
        assert tuple(recovered[field] for field in _fixtures.FIELDS) == accepted


def test_native_hover_without_qt_finishes_a_missing_release_before_point_move(drag):
    """Native integrations must not rely on Qt to notice the button is up."""
    e, layer = drag.editor, layer_for(drag)
    start, delta = gesture(drag, 'rotate')
    world = np.asarray(layer.data[3]) * layer.scale
    with patch.object(e, '_control_point_hit_index', return_value=3), \
            patch.object(layer, '_get_value_', return_value=3):
        mouse_press_callbacks(layer, native_event(layer, 'mouse_press', world, start))
        mouse_move_callbacks(layer, native_event(layer, 'mouse_move', world + [0., 7., 11.],
                                                start + delta, dragging=True))
        accepted = drag.state()
        canonical_points = np.asarray(e._selected_control_points()[0])
        for shift in (100, 200):
            mouse_move_callbacks(layer, native_event(layer, 'mouse_move', world + shift,
                                                    start + delta + shift, dragging=False))
            assert drag.state() == accepted
            np.testing.assert_allclose(layer.data, canonical_points, atol=1e-5)
            assert_released(drag, layer)


def test_native_release_cleans_original_handles_when_active_layer_changes(drag):
    e, layer = drag.editor, layer_for(drag)
    start, delta = gesture(drag, 'resize')
    world = np.asarray(layer.data[3]) * layer.scale
    with patch.object(e, '_control_point_hit_index', return_value=3), \
            patch.object(layer, '_get_value_', return_value=3):
        mouse_press_callbacks(layer, native_event(layer, 'mouse_press', world, start))
        mouse_move_callbacks(layer, native_event(layer, 'mouse_move', world + [0., 7., 11.],
                                                start + delta, dragging=True))
        accepted = drag.state()
        canonical_points = np.asarray(e._selected_control_points()[0])
        # Napari dispatches release to whichever layer is active at that time.
        other = e.napari_viewer.layers['real frame volume']
        e.napari_viewer.layers.selection.active = other
        if not e.eventFilter(drag.canvas, qt_event(QtCore.QEvent.MouseButtonRelease, start + delta)):
            mouse_release_callbacks(other, native_event(other, 'mouse_release', world, start + delta))
        mouse_move_callbacks(layer, native_event(layer, 'mouse_move', world + 100, start + delta + 100))
        assert drag.state() == accepted
        np.testing.assert_allclose(layer.data, canonical_points, atol=1e-5)
        assert_released(drag, layer)
