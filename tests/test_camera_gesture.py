"""Replay real Vispy camera events without needing a GPU frame."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
os.environ.setdefault('CELL_GENESIS_DISABLE_GLASS', '1')

import numpy as np
import pytest
from celluniverse_napari_app.editor import initial_state_tool  # Redirect test Napari caches before its import.
from napari._vispy.camera import VispyCamera
from napari._vispy.canvas import NapariSceneCanvas
from napari.components import Camera, Dims
from qtpy import QtCore, QtGui, QtWidgets
from PyQt5 import sip
from vispy.app.canvas import MouseEvent
from vispy.scene.events import SceneMouseEvent
from vispy.util import keys

from celluniverse_napari_app.ui.camera_gesture import install_camera_gesture_guard


@pytest.fixture
def rendered():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    canvas = NapariSceneCanvas(size=(800, 600), show=False, dpi=96)
    view = canvas.central_widget.add_view()
    dims = Dims(ndim=3, ndisplay=3)
    adapter = VispyCamera(view, Camera(), dims)
    adapter._on_ndisplay_change()
    adapter.perspective = 45.
    facade = SimpleNamespace(native=canvas.native, camera=adapter, view=view, _scene_canvas=canvas,
                             viewer=SimpleNamespace(grid=SimpleNamespace(enabled=False)))
    guard = install_camera_gesture_guard(facade)
    yield SimpleNamespace(app=app, canvas=canvas, view=view, dims=dims,
                          adapter=adapter, camera=adapter._3D_camera,
                          guard=guard, facade=facade)
    if not sip.isdeleted(canvas.native):
        canvas.close()


def event(rendered, kind, pos=(300., 200.), *, press=None, button=1,
          modifiers=(), handled=False):
    mouse = MouseEvent(kind, pos=pos, button=button if kind != 'mouse_move' else None,
                       buttons=[] if kind != 'mouse_move' else [button],
                       modifiers=modifiers, press_event=press)
    result = SceneMouseEvent(mouse, rendered.view)
    result.handled = handled
    return result


def send(rendered, kind, *args, **kwargs):
    result = event(rendered, kind, *args, **kwargs)
    getattr(rendered.view.events, kind)(result)
    return result


def state(camera):
    return np.r_[camera.center, camera.scale_factor, camera.fov,
                 np.asarray(camera._get_rotation_tr()).ravel()]


@pytest.mark.parametrize('perspective', [0., 45.])
def test_sync_drag_keeps_the_scaled_volume_midpoint_fixed_after_focus_and_pan(rendered, perspective):
    from napari.layers import Image

    camera = rendered.camera
    adapter = rendered.adapter
    adapter.perspective = perspective
    adapter._on_orientation_change()
    adapter.center = (296.8204, 164.3893, 212.5219)
    adapter.angles = (-28.07749, -29.028, -62.70778)
    adapter.zoom = 11.5289
    layer = Image(np.zeros((54, 260, 500), dtype=np.uint8), scale=(.65, .1625, .1625))
    rendered.guard.set_orbit_layer(layer)
    zoom = adapter.zoom
    for scale in ((.65, .1625, .1625), (6.46, 1., 1.)):
        layer.scale = scale
        pivot = ((np.asarray(layer.data.shape) - 1) * scale / 2)[::-1]
        press = send(rendered, 'mouse_press').mouse_event
        before = camera.transform.imap(np.r_[pivot, 1.])
        angles = adapter.angles
        for y in (201, 225, 271, 305, 254, 215):
            send(rendered, 'mouse_move', (300., y), press=press)
            np.testing.assert_allclose(camera.transform.imap(np.r_[pivot, 1.]), before, atol=1e-5)
            assert adapter.zoom == pytest.approx(zoom)
        assert not np.allclose(adapter.angles, angles)
        send(rendered, 'mouse_release', press=press)
        # Shift drag is still a real pan and supplies the next orbit baseline.
        center = adapter.center
        pan = send(rendered, 'mouse_press', modifiers=(keys.SHIFT,)).mouse_event
        send(rendered, 'mouse_move', (340., 218.), press=pan, modifiers=(keys.SHIFT,))
        send(rendered, 'mouse_release', press=pan)
        assert not np.allclose(adapter.center, center)
        assert rendered.guard._orbit is None


def test_original_pan_then_rotate_reproduces_reported_underlying_error(rendered):
    press = event(rendered, 'mouse_press').mouse_event
    rendered.guard.original_handler(event(rendered, 'mouse_move', (320., 220.),
                                           press=press, modifiers=(keys.SHIFT,)))
    assert len(rendered.camera._event_value) == 3
    with pytest.raises(ValueError, match='too many values to unpack'):
        rendered.guard.original_handler(event(rendered, 'mouse_move', (330., 230.), press=press))


@pytest.mark.parametrize('first,second', [
    ((1, (keys.SHIFT,)), (1, ())),       # Pan -> rotate: the reported failure.
    ((1, ()), (1, (keys.SHIFT,))),       # Rotate -> pan must not jump.
    ((2, ()), (2, (keys.SHIFT,))),       # Zoom -> FOV uses a scalar baseline.
    ((2, (keys.SHIFT,)), (2, ())),       # FOV -> zoom uses a pair baseline.
])
def test_mode_switch_rebases_without_jumping_and_next_move_works(rendered, first, second):
    camera = rendered.camera
    press = send(rendered, 'mouse_press', button=first[0], modifiers=first[1]).mouse_event
    send(rendered, 'mouse_move', (320., 220.), press=press, button=first[0], modifiers=first[1])
    send(rendered, 'mouse_move', (340., 240.), press=press, button=first[0], modifiers=first[1])
    before_switch = state(camera)
    send(rendered, 'mouse_move', (350., 250.), press=press, button=second[0], modifiers=second[1])
    np.testing.assert_allclose(state(camera), before_switch, atol=1e-12)
    send(rendered, 'mouse_move', (370., 270.), press=press, button=second[0], modifiers=second[1])
    assert not np.allclose(state(camera), before_switch)
    np.testing.assert_array_equal(press.pos, (300., 200.))
    send(rendered, 'mouse_release', press=press, button=second[0], handled=True)
    assert camera._event_value is None


@pytest.mark.parametrize('interruption', ['outside_release', 'deactivate', 'editing_press', 'hover'])
def test_interruption_clears_baseline_before_next_rotation(rendered, interruption):
    press = send(rendered, 'mouse_press', modifiers=(keys.SHIFT,)).mouse_event
    send(rendered, 'mouse_move', (350., 250.), press=press, modifiers=(keys.SHIFT,))
    assert len(rendered.camera._event_value) == 3
    outside = QtWidgets.QWidget()
    if interruption == 'outside_release':
        qt_event = QtGui.QMouseEvent(QtCore.QEvent.MouseButtonRelease, QtCore.QPointF(2, 2),
                                    QtCore.Qt.LeftButton, QtCore.Qt.NoButton, QtCore.Qt.NoModifier)
    elif interruption == 'editing_press':
        qt_event = QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, QtCore.QPointF(2, 2),
                                    QtCore.Qt.LeftButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    elif interruption == 'hover':
        qt_event = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(2, 2),
                                    QtCore.Qt.NoButton, QtCore.Qt.NoButton, QtCore.Qt.NoModifier)
    else:
        qt_event = QtCore.QEvent(QtCore.QEvent.ApplicationDeactivate)
    assert not rendered.guard.eventFilter(outside, qt_event)
    assert rendered.camera._event_value is None
    before = state(rendered.camera)
    # Even if Vispy still carries the old press, it starts a fresh baseline.
    send(rendered, 'mouse_move', (360., 260.), press=press)
    np.testing.assert_allclose(state(rendered.camera), before, atol=1e-12)
    send(rendered, 'mouse_move', (380., 280.), press=press)
    assert not np.allclose(state(rendered.camera), before)
    outside.deleteLater()


def test_guard_stays_installed_through_2d_3d_switch_and_wheel_zoom(rendered):
    assert install_camera_gesture_guard(rendered.facade) is rendered.guard
    press = send(rendered, 'mouse_press', modifiers=(keys.SHIFT,)).mouse_event
    send(rendered, 'mouse_move', (350., 250.), press=press, modifiers=(keys.SHIFT,))
    assert rendered.camera._event_value is not None
    rendered.dims.ndisplay = 2
    assert rendered.camera._event_value is None
    rendered.dims.ndisplay = 3
    assert rendered.view.camera is rendered.camera
    press = send(rendered, 'mouse_press', modifiers=(keys.SHIFT,)).mouse_event
    send(rendered, 'mouse_move', (350., 250.), press=press, modifiers=(keys.SHIFT,))
    send(rendered, 'mouse_move', (360., 260.), press=press)
    send(rendered, 'mouse_release', press=press)
    initial = rendered.camera.scale_factor
    wheel = SceneMouseEvent(MouseEvent('mouse_wheel', delta=(0., 1.)), rendered.view)
    rendered.view.events.mouse_wheel(wheel)
    assert rendered.camera.scale_factor == pytest.approx(initial / 1.1)


def test_native_canvas_destruction_disconnects_guard_from_live_app(rendered):
    guard = rendered.guard
    # Delete the actual Qt backend, then let a different live window receive
    # deactivate/hide events, as in the user's recorded traceback.
    native = rendered.canvas.native
    original = guard.original_handler
    native.deleteLater()
    rendered.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert sip.isdeleted(native)
    assert guard._closed
    assert guard.native is None
    assert guard._dims_event is None
    assert rendered.camera.viewbox_mouse_event == original
    outside = QtWidgets.QWidget()
    for kind in (QtCore.QEvent.WindowDeactivate, QtCore.QEvent.Hide,
                 QtCore.QEvent.ApplicationDeactivate):
        rendered.app.sendEvent(outside, QtCore.QEvent(kind))
        # A previously queued Python callback is harmless after detachment.
        assert not guard.eventFilter(outside, QtCore.QEvent(kind))
    guard.reset()
    guard.mouse_event(event(rendered, 'mouse_move'))
    guard.close()
    outside.deleteLater()


@pytest.mark.parametrize('kind', ['pinch', 'pixel_wheel', 'wheel'])
def test_qt_zoom_reaches_camera_on_empty_canvas_once_in_both_directions(rendered, kind):
    native = rendered.canvas.native
    point = QtCore.QPointF(20, 20)
    screen = QtCore.QPointF(native.mapToGlobal(point.toPoint()))
    # Pixel-only input used to be lost even when the pointer hit the ViewBox.
    rendered.canvas.visual_at = Mock(return_value=rendered.view if kind == 'pixel_wheel' else None)

    def zoom(direction):
        if kind == 'pinch':
            return QtGui.QNativeGestureEvent(QtCore.Qt.ZoomNativeGesture, point, point, screen,
                                             .25 if direction == 1 else -.2, 0, 0)
        delta = QtCore.QPoint(0, direction * 120)
        zero = QtCore.QPoint()
        return QtGui.QWheelEvent(point, screen, delta if kind == 'pixel_wheel' else zero,
                                 zero if kind == 'pixel_wheel' else delta, QtCore.Qt.NoButton,
                                 QtCore.Qt.NoModifier, QtCore.Qt.ScrollUpdate, False)

    initial = rendered.camera.scale_factor
    # Reproduce the old behavior through the installed backend's Qt entry point.
    emitter = rendered.canvas.events.touch if kind == 'pinch' else rendered.canvas.events.mouse_wheel
    with emitter.blocker(rendered.guard.canvas_zoom):
        rendered.app.sendEvent(native, zoom(1))
    assert rendered.camera.scale_factor == initial
    rendered.canvas.visual_at.assert_called()
    rendered.canvas.visual_at.reset_mock()
    rendered.app.sendEvent(native, zoom(1))
    assert rendered.camera.scale_factor == pytest.approx(initial / (1.25 if kind == 'pinch' else 1.1))
    rendered.app.sendEvent(native, zoom(-1))
    assert rendered.camera.scale_factor == pytest.approx(initial)
    rendered.canvas.visual_at.assert_not_called()


@pytest.mark.parametrize('bypass', ['claimed', 'shortcut', 'grid', '2d', 'zoom_locked', 'outside'])
def test_zoom_routing_respects_camera_and_event_ownership(rendered, bypass):
    wheel = MouseEvent('mouse_wheel', pos=(-1, 0) if bypass == 'outside' else (20, 20),
                       delta=(0, 1), modifiers=(keys.SHIFT,) if bypass == 'shortcut' else ())
    wheel.handled = bypass == 'claimed'
    rendered.facade.viewer.grid.enabled = bypass == 'grid'
    if bypass == '2d':
        rendered.dims.ndisplay = 2
    rendered.camera.mouse_zoom = bypass != 'zoom_locked'
    initial = rendered.camera.scale_factor
    rendered.guard.canvas_zoom(wheel)
    assert rendered.camera.scale_factor == initial
    assert wheel.handled == (bypass == 'claimed')


def test_unrelated_app_events_never_query_native_window(rendered):
    native = rendered.canvas.native
    original = native.window
    native.window = Mock(side_effect=AssertionError('queried canvas on unrelated app event'))
    outside = QtWidgets.QWidget()
    try:
        for kind in (QtCore.QEvent.Paint, QtCore.QEvent.LayoutRequest,
                     QtCore.QEvent.WindowDeactivate, QtCore.QEvent.Hide):
            assert not rendered.guard.eventFilter(outside, QtCore.QEvent(kind))
    finally:
        native.window = original
        outside.deleteLater()


def test_reparent_updates_cached_window_for_deactivation_reset(rendered):
    old_window = QtWidgets.QWidget()
    new_window = QtWidgets.QWidget()
    native = rendered.canvas.native
    native.setParent(old_window)
    assert rendered.guard._window is old_window
    native.setParent(new_window)
    assert rendered.guard._window is new_window
    rendered.camera._event_value = (1, 2, 3)
    assert not rendered.guard.eventFilter(new_window, QtCore.QEvent(QtCore.QEvent.WindowDeactivate))
    assert rendered.camera._event_value is None
    native.setParent(None)
    old_window.deleteLater()
    new_window.deleteLater()


def test_zoom_trace_distinguishes_canvas_arrival_locked_camera_and_recovery(rendered, monkeypatch):
    entries = []
    monkeypatch.setattr('celluniverse_napari_app.ui.camera_gesture.record_event',
                        lambda _, **fields: entries.append(fields))
    point = QtCore.QPointF(20, 20)
    native = rendered.canvas.native
    screen = QtCore.QPointF(native.mapToGlobal(point.toPoint()))

    def pinch():
        rendered.app.sendEvent(native, QtGui.QNativeGestureEvent(
            QtCore.Qt.ZoomNativeGesture, point, point, screen, .25, 0, 0))

    rendered.canvas.visual_at = Mock(return_value=None)
    rendered.camera.mouse_zoom = False
    pinch()
    pinch()
    assert [e['outcome'] for e in entries] == ['canvas', 'camera_unavailable']
    assert entries[-1]['mouse_zoom'] is False
    rendered.camera.mouse_zoom = True
    pinch()
    changed = entries[-1]
    assert changed['outcome'] == 'changed'
    assert changed['scale'] < changed['scale_before']
    rendered.guard._report_zoom_followup()
    assert entries[-1]['routed_scale'] == changed['scale']
    assert entries[-1]['intervening_steps'] == 0
