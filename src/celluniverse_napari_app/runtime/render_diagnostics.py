"""Passive counters for separating TIFF, scene and presentation failures.

No polling, screenshots, voxel reads, forced native handles or GL operations.
One report is emitted after a burst of user frame requests settles.
"""
from __future__ import annotations

import json
from collections import deque
import time
from .performance_diagnostics import TimingBucket
from datetime import datetime

from PyQt5 import QtCore

from .canvas_refresh import resolve_scene_canvas
from .runtime_diagnostics import record_event


def _persist_render_state(message):
    """Finder launches do not save stderr to the Studio session log."""
    prefix = "[render-state] "
    payload = message.removeprefix(prefix)
    try:
        state = json.loads(payload)
    except (TypeError, ValueError):
        record_event("render_diagnostic_failed", detail=payload)
    else:
        record_event("render_state", **state)


class InteractionTimings:
    """Bounded samples only while a pointer gesture is active, never idle FPS."""
    def __init__(self):
        self.samples = {name: deque(maxlen=256) for name in
                        ('draw_ms', 'draw_interval_ms', 'swap_interval_ms',
                         'input_to_next_draw_ms', 'input_to_next_swap_ms')}
        self.kinds = set()
        self.last_input = None
        self.pending_draw = self.pending_swap = None
        self.last_draw = self.last_swap = None

    def input(self, now, kind):
        if not self.active(now):
            self.last_draw = self.last_swap = None
        self.last_input = now
        self.kinds.add(kind)
        if self.pending_draw is None:
            self.pending_draw = now
        if self.pending_swap is None:
            self.pending_swap = now

    def active(self, now):
        return self.last_input is not None and now - self.last_input <= .5

    def presented(self, now, kind, duration=None):
        pending = getattr(self, 'pending_' + kind)
        if not self.active(now) and pending is None:
            return
        last = getattr(self, 'last_' + kind)
        if last is not None:
            self.samples[kind + '_interval_ms'].append((now - last) * 1000)
        setattr(self, 'last_' + kind, now)
        if pending is not None:
            self.samples['input_to_next_' + kind + '_ms'].append((now - pending) * 1000)
            setattr(self, 'pending_' + kind, None)
        if duration is not None:
            self.samples['draw_ms'].append(duration * 1000)

    def take(self, now):
        result = {}
        for key, samples in self.samples.items():
            values = sorted(samples)
            if values:
                result[key] = dict(samples=len(values), median=values[len(values)//2],
                                   p95=values[min(len(values)-1, int(.95 * len(values)))], max=values[-1])
            samples.clear()
        result['operations'] = sorted(self.kinds)
        result['input_age_ms'] = (now - self.last_input) * 1000 if self.last_input is not None else None
        result['awaiting_draw_ms'] = (now-self.pending_draw)*1000 if self.pending_draw is not None else None
        result['awaiting_swap_ms'] = (now-self.pending_swap)*1000 if self.pending_swap is not None else None
        self.kinds.clear()
        return result


class RenderDiagnostics(QtCore.QObject):
    def __init__(self, owner, state, sink=None):
        super().__init__(owner)
        self._instance = hex(id(owner))
        self._state = state
        self._sink = sink or _persist_render_state
        self._native = None
        self._draw_event = None
        self._scene = None
        self._counts = dict(paint=0, resize=0, draw=0, swap=0)
        self._baseline = dict(self._counts)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(600)
        self._timer.timeout.connect(self.report)
        self._reason = ""
        self._requested_at = None
        self._first_draw_ms = self._first_swap_ms = None
        self._draw_started = None
        self._draw_timing = TimingBucket()
        self._swap_timing = TimingBucket()
        self._draw_finished = None
        self._interaction = InteractionTimings()
        self._interaction_timer = QtCore.QTimer(self)
        self._interaction_timer.setSingleShot(True)
        self._interaction_timer.setInterval(2000)
        self._interaction_timer.timeout.connect(self.report_interaction)

    def bind(self, canvas):
        native = getattr(canvas, "native", None)
        scene = resolve_scene_canvas(canvas)
        draw = getattr(getattr(scene, "events", None), "draw", None)
        if native is self._native and draw is self._draw_event:
            return
        self.unbind()
        self._native, self._draw_event = native, draw
        self._scene = scene
        if native is not None:
            native.installEventFilter(self)
            swapped = getattr(native, "frameSwapped", None)
            if swapped is not None:
                swapped.connect(self._swapped)
        if draw is not None:
            draw.connect(self._drawing, position="first")
            draw.connect(self._drawn, position="last")

    def unbind(self):
        self._timer.stop()
        self._requested_at = self._draw_started = self._draw_finished = None
        self._draw_timing = TimingBucket()
        self._swap_timing = TimingBucket()
        self._interaction_timer.stop()
        self._interaction = InteractionTimings()
        if self._draw_event is not None:
            self._draw_event.disconnect(self._drawing)
            self._draw_event.disconnect(self._drawn)
        if self._native is not None:
            try:
                self._native.removeEventFilter(self)
                swapped = getattr(self._native, "frameSwapped", None)
                if swapped is not None:
                    swapped.disconnect(self._swapped)
            except (RuntimeError, TypeError):
                pass  # The old Qt canvas may already have been destroyed.
        self._native = self._draw_event = None
        self._scene = None

    def _drawing(self, _event=None):
        self._draw_started = time.perf_counter()
        if self._draw_started - self._draw_timing.last_report >= 2:
            record_event("canvas_draw_begin", canvas=hex(id(self._scene)))

    def _drawn(self, _event=None):
        self._counts["draw"] += 1
        now = time.perf_counter()
        if self._requested_at is not None and self._first_draw_ms is None:
            self._first_draw_ms = (now - self._requested_at) * 1000
        if self._draw_started is not None:
            seconds = now - self._draw_started
            self._interaction.presented(now, "draw", seconds)
            summary = self._draw_timing.add(seconds, now)
            if summary is not None or seconds >= .25:
                record_event('canvas_draw_timing', canvas=hex(id(self._scene)), instance=self._instance,
                             elapsed_ms=seconds * 1000, summary=summary,
                             scope='CPU draw callback including driver waits; not a GPU timer')
            self._draw_started = None
            self._draw_finished = now

    def _swapped(self):
        self._counts["swap"] += 1
        now = time.perf_counter()
        if self._requested_at is not None and self._first_swap_ms is None:
            self._first_swap_ms = (now - self._requested_at) * 1000
        self._interaction.presented(now, "swap")
        if self._draw_finished is not None:
            seconds = now - self._draw_finished
            summary = self._swap_timing.add(seconds, now)
            if summary is not None or seconds >= .25:
                record_event('canvas_swap_delay', canvas=hex(id(self._scene)), instance=self._instance,
                             elapsed_ms=seconds * 1000, summary=summary)
            self._draw_finished = None

    def observe_input(self, event):
        kind = event.type()
        if kind == QtCore.QEvent.Wheel:
            self.note_interaction('view_zoom')
        elif kind == QtCore.QEvent.NativeGesture and event.gestureType() == QtCore.Qt.ZoomNativeGesture:
            self.note_interaction('pinch_zoom')
        elif kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseMove):
            if event.buttons():
                self.note_interaction('pointer_gesture')

    def note_interaction(self, kind):
        self._interaction.input(time.perf_counter(), kind)
        if not self._interaction_timer.isActive():
            self._interaction_timer.start()

    def report_interaction(self):
        now = time.perf_counter()
        summary = self._interaction.take(now)
        from .runtime_diagnostics import resource_snapshot
        record_event('interaction_render_timing', canvas=hex(id(self._scene)), instance=self._instance,
                     summary=summary, resources=resource_snapshot(),
                     swap_signal=hasattr(self._native, 'frameSwapped'),
                     scope='Input is Qt event arrival; next draw/swap are event waits, not '
                           'proof that the input is visible. A swap may present an earlier queued frame. '
                           'Draw includes CPU and driver waits. '
                           'Swap intervals are presentation evidence, not GPU execution time. '
                           'Correlate with gui_responsiveness and performance_stage; no idle FPS.')
        if self._interaction.active(now):
            self._interaction_timer.start()
        else:
            # Do not attribute a later unrelated draw to an old gesture.
            self._interaction.pending_draw = self._interaction.pending_swap = None

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Paint:
            self._counts["paint"] += 1
        elif event.type() == QtCore.QEvent.Resize:
            self._counts["resize"] += 1
        return False

    def request(self, reason):
        if not self._timer.isActive():
            self._baseline = dict(self._counts)
            self._requested_at = time.perf_counter()
            self._first_reason = reason
            self._first_draw_ms = self._first_swap_ms = None
        self._reason = reason
        self._timer.start()

    def report(self):
        self._timer.stop()
        self._requested_at = None
        try:
            state = self._state()
            native = self._native
            if native is not None:
                state["canvas"] = {
                    "class": type(native).__name__,
                    "size": [native.width(), native.height()],
                    "visible": native.isVisible(),
                    "updates": native.updatesEnabled(),
                    "native": native.testAttribute(QtCore.Qt.WA_NativeWindow),
                    "gl_valid": native.isValid() if hasattr(native, "isValid") else None,
                    "swap_signal": hasattr(native, "frameSwapped"),
                }
            state.update(time=datetime.now().astimezone().isoformat(), reason=self._reason,
                         instance=self._instance, canvas_id=hex(id(self._scene)),
                         first_request=getattr(self, '_first_reason', None),
                         first_draw_ms=self._first_draw_ms, first_swap_ms=self._first_swap_ms,
                         total=dict(self._counts),
                         since_request={k: v - self._baseline[k] for k, v in self._counts.items()})
            state["scene"] = {
                "class": type(self._scene).__name__,
                "draw_signal": self._draw_event is not None,
                "update_pending": getattr(self._scene, "_update_pending", None),
            }
            self._sink("[render-state] " + json.dumps(state, ensure_ascii=False, default=str))
        except Exception as exc:
            self._sink(f"[render-state] diagnostic failed: {type(exc).__name__}: {exc}")
