"""Keep Vispy's shared drag baseline local to one camera gesture.

Vispy stores a 2D position, a 3D center, a zoom pair or a scalar FOV in
``_event_value``. Changing Shift during a drag can reuse a value of the wrong
shape. A release consumed by an editor or a popup can also leave it behind.
This adapter rebases a changed gesture at the current view and pointer. Sync
panes can also supply their image layer to keep the orbit independent of pan.
"""
from __future__ import annotations

from time import monotonic
from types import SimpleNamespace
from weakref import ref

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from vispy.app.canvas import MouseEvent
from vispy.scene.events import SceneMouseEvent
from vispy.util.event import Event
from vispy.util import keys

from ..runtime.runtime_diagnostics import record_event


class _AnchoredMouseEvent:
    def __init__(self, event, anchor):
        self._event = event
        self.press_event = SimpleNamespace(pos=anchor)

    def __getattr__(self, name):
        return getattr(self._event, name)


class CameraGestureGuard(QtCore.QObject):
    def __init__(self, canvas):
        # Vispy keeps our bound method after the Qt canvas is destroyed. The
        # guard must stay a live QObject until it can disconnect those Python
        # callbacks, rather than becoming a deleted child of that canvas.
        app = QtWidgets.QApplication.instance()
        super().__init__(app)
        self.canvas = canvas
        camera = canvas.camera._3D_camera
        native = canvas.native
        self.camera = camera
        self.native = native
        self._window = native.window()
        self._app = app
        self._closed = False
        self._zoom_started = monotonic()
        self._zoom_samples = {}
        self._routed_steps = 0
        self._zoom_followup = QtCore.QTimer(self)
        self._zoom_followup.setSingleShot(True)
        self._zoom_followup.timeout.connect(self._report_zoom_followup)
        self._dims_event = None
        self.original_handler = camera.viewbox_mouse_event
        self._press = None
        self._mode = None
        self._anchor = None
        self._orbit_layer = self._orbit = None
        self._last_orbit_log = -float("inf")
        # Reconnect the existing view, and replace the instance method so
        # Vispy's later 2D/3D viewbox switches use the same guarded callback.
        view = camera._viewbox
        self._view = view
        names = self._event_names = ('mouse_press', 'mouse_release', 'mouse_move', 'mouse_wheel',
                                    'gesture_zoom', 'gesture_rotate')
        if view is not None:
            for name in names:
                getattr(view.events, name).disconnect(self.original_handler)
        camera.viewbox_mouse_event = self.mouse_event
        if view is not None:
            for name in names:
                getattr(view.events, name).connect(camera.viewbox_mouse_event)
        scene = canvas._scene_canvas
        # Let Napari and tools handle modified/claimed input first. Vispy stores
        # bound callback references as (weakref, method name) in these emitters.
        before_pick = [(ref(scene), '_process_mouse_event')]
        for emitter in (scene.events.mouse_wheel, scene.events.touch):
            emitter.connect(self.canvas_zoom, position='last', before=before_pick)
        if app is not None:
            app.installEventFilter(self)
        native.destroyed.connect(self.close)
        self._trace_zoom('bind', 'ready')

    def close(self, *_args):
        """Detach every callback while the guard's QObject is still alive."""
        if self._closed:
            return
        self.reset()
        self._closed = True
        self._zoom_followup.stop()
        app, self._app = self._app, None
        if app is not None:
            app.removeEventFilter(self)
        if self._dims_event is not None:
            self._dims_event.disconnect(self.reset)
            self._dims_event = None
        scene = self.canvas._scene_canvas
        for emitter in (scene.events.mouse_wheel, scene.events.touch):
            emitter.disconnect(self.canvas_zoom)
        self.canvas = None
        views = [self._view, getattr(self.camera, '_viewbox', None)]
        for index, view in enumerate(views):
            if view is None or any(view is previous for previous in views[:index]):
                continue
            for name in self._event_names:
                getattr(view.events, name).disconnect(self.mouse_event)
        if self.camera.viewbox_mouse_event == self.mouse_event:
            self.camera.viewbox_mouse_event = self.original_handler
        self.native = self._window = self._view = None
        self.camera = self.original_handler = None
        self.deleteLater()

    def reset(self, event=None):
        if not self._closed:
            self.camera._event_value = None
        self._press = self._mode = self._anchor = self._orbit = None

    def set_orbit_layer(self, layer):
        """Bind only the actual TIFF, never the combined bounds of overlay layers."""
        self.reset()
        self._orbit_layer = ref(layer) if layer is not None else None

    def _begin_orbit(self):
        layer = self._orbit_layer() if self._orbit_layer is not None else None
        if layer is None or not layer.visible or self.canvas.viewer.grid.enabled:
            return None
        # Napari stores world bounds in ZYX order. Vispy uses XYZ.
        bounds = np.asarray(layer.extent.world, dtype=float)
        if bounds.ndim != 2 or bounds.shape[0] != 2 or bounds.shape[1] < 3:
            return None
        pivot = bounds[:, -3:].mean(axis=0)[::-1]
        center = np.asarray(self.camera.center, dtype=float)
        if not np.isfinite(pivot).all() or not np.isfinite(center).all():
            return None
        # Vispy uses row vectors. Keep the entire offset in camera space,
        # including depth, so a previous pan or focus survives rotation.
        basis = self.camera.transform.matrix[:3, :3]
        try:
            offset = np.linalg.solve(basis.T, center - pivot)
        except np.linalg.LinAlgError:
            return None
        now = monotonic()
        if now - self._last_orbit_log >= 2:
            self._last_orbit_log = now
            record_event('sync_volume_orbit', canvas=hex(id(self.canvas._scene_canvas)),
                         midpoint_zyx=pivot[::-1].tolist(), center_zyx=center[::-1].tolist(),
                         camera_offset=offset.tolist())
        return pivot, offset

    @staticmethod
    def _gesture(event):
        buttons = event.buttons
        modifiers = event.mouse_event.modifiers
        if 1 in buttons and 2 in buttons:
            return None
        if 1 in buttons and not modifiers:
            return 'rotate'
        if 2 in buttons and not modifiers:
            return 'zoom'
        if keys.SHIFT in modifiers:
            return 'pan' if 1 in buttons else 'fov' if 2 in buttons else None
        return None

    def _trace_zoom(self, stage, outcome, **fields):
        # Record the first sample, each transition, and at most one repeat
        # per two seconds. Keep continuous trackpad input inexpensive.
        now = monotonic()
        previous, when = self._zoom_samples.get(stage, (None, 0))
        if previous == outcome and now - when < 2:
            return False
        self._zoom_samples[stage] = (outcome, now)
        record_event('camera_zoom_trace', canvas=hex(id(self.canvas._scene_canvas)),
                     stage=stage, outcome=outcome, age_ms=round((now-self._zoom_started)*1000),
                     scale=self.camera.scale_factor, **fields)
        return True

    def _report_zoom_followup(self):
        if not self._closed:
            self._trace_zoom('followup', 'camera_sample', routed_scale=self._last_routed_scale,
                             intervening_steps=self._routed_steps-self._sample_step)

    def canvas_zoom(self, event):
        """Route unclaimed zoom within one 3D viewport without picking a visual."""
        if self._closed or event.type not in ('gesture_zoom', 'mouse_wheel'):
            return
        if event.handled or self.canvas.viewer.grid.enabled:
            self._trace_zoom('vispy', 'already_handled' if event.handled else 'grid', kind=event.type)
            return
        view = self.canvas.view
        camera = self.camera
        if view.camera is not camera or not camera.interactive or not camera.mouse_zoom:
            self._trace_zoom('vispy', 'camera_unavailable', kind=event.type,
                             current_3d=view.camera is camera, interactive=camera.interactive,
                             mouse_zoom=camera.mouse_zoom)
            return
        x, y = event.pos
        if not (0 <= x < self.native.width() and 0 <= y < self.native.height()):
            self._trace_zoom('vispy', 'outside_view', pos=(x, y))
            return
        if event.type == 'mouse_wheel':
            if event.modifiers:
                self._trace_zoom('vispy', 'modified_wheel')
                return
            routed = event
            if isinstance(event.native, QtGui.QWheelEvent):
                # A high-resolution touchpad can send pixels without wheel ticks.
                dy = event.native.angleDelta().y() or event.native.pixelDelta().y()
                routed = MouseEvent('mouse_wheel', pos=event.pos, delta=(0, dy / 120.))
            if not routed.delta[1]:
                self._trace_zoom('vispy', 'zero_delta')
                return
        else:
            delta = event.scale
            if not np.isfinite(delta) or delta <= -1:
                self._trace_zoom('vispy', 'invalid_pinch', delta=delta)
                event.handled = True
                return
            # Qt supplies a fractional magnification. Vispy multiplies the
            # camera distance by (1 - scale); convert to reciprocal magnification.
            routed = Event(type='gesture_zoom', pos=event.pos, scale=delta / (1 + delta))
        before = camera.scale_factor
        getattr(view.events, event.type)(SceneMouseEvent(routed, view))
        self._routed_steps += 1
        after = camera.scale_factor
        if self._trace_zoom('vispy', 'changed' if after != before else 'unchanged',
                            kind=event.type, scale_before=before):
            self._sample_step = self._routed_steps
            self._last_routed_scale = after
            self._zoom_followup.start(250)
        # NapariSceneCanvas skips handled events; do not apply this step twice.
        event.handled = True

    def mouse_event(self, event):
        if self._closed:
            return
        camera = self.camera
        if event.type in ('mouse_press', 'mouse_release'):
            self.reset()  # Even an already handled release ends our baseline.
            if event.type == 'mouse_press' and not event.handled:
                self._press = event.mouse_event
            return self.original_handler(event)
        if event.type != 'mouse_move':
            return self.original_handler(event)
        if (event.handled or not camera.interactive or not camera.mouse_pan
                or event.press_event is None or not event.buttons):
            self.reset()
            return self.original_handler(event)
        mode = self._gesture(event)
        press = event.mouse_event.press_event
        if mode is None:
            self.reset()
            return self.original_handler(event)
        if self._mode != mode or self._press is not press:
            camera._event_value = None
            # A genuine press starts from its original position. A modifier
            # switch or interrupted drag starts at the current position, so
            # the current view never jumps or receives the previous movement.
            origin = press.pos if self._mode is None and self._press is press else event.mouse_event.pos
            self._anchor = np.asarray(origin, dtype=float).copy()
            self._mode, self._press = mode, press
            self._orbit = self._begin_orbit() if mode == 'rotate' else None
        local = event.copy()
        local.mouse_event = _AnchoredMouseEvent(event.mouse_event, self._anchor)
        local.handled = event.handled
        self.original_handler(local)
        if self._orbit is not None:
            pivot, offset = self._orbit
            center = pivot + offset @ camera.transform.matrix[:3, :3]
            if np.max(np.abs(center - camera.center)) > 1e-9:
                camera.center = tuple(center)
        event.handled = local.handled

    def eventFilter(self, watched, event):
        if self._closed:
            return False
        kind = event.type()
        if kind == QtCore.QEvent.Wheel or (
                kind == QtCore.QEvent.NativeGesture and event.gestureType() == QtCore.Qt.ZoomNativeGesture):
            # A transparent-looking sibling or host can receive events over
            # the canvas. Observe the actual receiver without redirecting input.
            if watched is self.native or (self.native.isVisible() and
                    self.native.rect().contains(self.native.mapFromGlobal(event.globalPos()))):
                receiver = type(watched).__name__
                destination = 'canvas' if watched is self.native else receiver
                if kind == QtCore.QEvent.Wheel:
                    self._trace_zoom('qt_wheel', destination, receiver=receiver,
                                     angle_y=event.angleDelta().y(), pixel_y=event.pixelDelta().y())
                else:
                    self._trace_zoom('qt_pinch', destination, receiver=receiver, delta=event.value())
        elif kind == QtCore.QEvent.MouseButtonPress:
            # This runs before Studio can consume an editing press.
            self.reset()
        elif kind == QtCore.QEvent.MouseButtonRelease:
            self.reset()
        elif kind == QtCore.QEvent.MouseMove and not event.buttons():
            self.reset()
        elif kind == QtCore.QEvent.ApplicationDeactivate:
            self.reset()
        elif watched is self.native and kind in (QtCore.QEvent.FocusOut, QtCore.QEvent.Hide):
            self.reset()
        elif watched is self._window and kind in (QtCore.QEvent.WindowDeactivate, QtCore.QEvent.Hide):
            self.reset()
        elif watched is self.native and kind == QtCore.QEvent.ParentChange:
            # Resolve the window only on reparenting, never for every paint,
            # mouse or layout event delivered anywhere in the application.
            self.reset()
            self._window = self.native.window()
        return False


def install_camera_gesture_guard(canvas):
    """Install once for a Napari canvas; 2D cameras keep their usual behavior."""
    guard = getattr(canvas.native, '_studio_camera_gesture_guard', None)
    if guard is None or guard._closed:
        guard = CameraGestureGuard(canvas)
        guard._dims_event = canvas.camera._dims.events.ndisplay
        guard._dims_event.connect(guard.reset)
        canvas.native._studio_camera_gesture_guard = guard
    return guard
