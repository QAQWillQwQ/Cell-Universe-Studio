"""Bounded timings; never inspect voxel data or synchronize the GPU."""
from functools import wraps
from contextlib import contextmanager
from collections import deque
from math import ceil
import time
from .runtime_diagnostics import record_event


class TimingBucket:
    def __init__(self):
        self.count = 0
        self.total = self.maximum = 0.
        self.last_report = 0.

    def add(self, seconds, now):
        self.count += 1
        self.total += seconds
        self.maximum = max(self.maximum, seconds)
        if now - self.last_report < 2:
            return None
        result = dict(calls=self.count, total_ms=self.total * 1000, max_ms=self.maximum * 1000)
        self.count = 0
        self.total = self.maximum = 0.
        self.last_report = now
        return result


class EditGestureTiming:
    """Keep drag input, queued feedback and CPU work separate from canvas timings."""
    def __init__(self, operation):
        self.operation = operation
        self.started = time.perf_counter()
        self.last_input = self.pending = None
        self.samples = self.feedback_count = self.over_16 = self.over_33 = 0
        self.max_gap = self.wait = self.worst = 0.
        self.feedback = deque(maxlen=256)
        self.stages = {}
        self.depth = 0
        self.finishing = False

    def queue(self, mode=None):
        now = time.perf_counter()
        if mode:
            self.operation = 'axis_' + mode
        if self.last_input is not None:
            self.max_gap = max(self.max_gap, now - self.last_input)
        if self.pending is None:
            self.pending = now
        self.last_input = now
        self.samples += 1

    def add(self, stage, started, ended):
        ms = (ended - started) * 1000
        key = stage.rsplit('.', 1)[-1]
        self.stages[key] = max(self.stages.get(key, 0.), ms)
        self.worst = max(self.worst, ms)
        if key in ('_sync_live_control_drag', '_refresh_cell_rotation_drag'):
            if self.pending is not None:
                self.wait = max(self.wait, started - self.pending)
                self.pending = None
            self.feedback.append(ms)
            self.feedback_count += 1
            self.over_16 += ms > 1000 / 60
            self.over_33 += ms >= 33

    def report(self, owner, now):
        values = sorted(self.feedback)
        record_event('edit_gesture', stage=self.operation, instance=hex(id(owner)),
                     frame_index=getattr(owner, 'current_volume_index', None),
                     elapsed_ms=self.worst, duration_ms=(now - self.started) * 1000,
                     samples=self.samples, feedback_count=self.feedback_count,
                     over_16ms=self.over_16, over_33ms=self.over_33,
                     p95_ms=values[ceil(len(values) * .95) - 1] if values else None,
                     max_wait_ms=self.wait * 1000, max_gap_ms=self.max_gap * 1000,
                     stage_max_ms=self.stages, final=self.finishing)


def finish_edit_timing(owner):
    gesture = getattr(owner, '_edit_timing', None)
    if gesture is not None:
        gesture.finishing = True
        if gesture.depth == 0:
            owner._edit_timing = None
            gesture.report(owner, time.perf_counter())


@contextmanager
def measure_stage(owner, name):
    buckets = owner.__dict__.setdefault('_diagnostic_timings', {})
    if name not in buckets:
        buckets[name] = TimingBucket()
    bucket = buckets[name]
    started = time.perf_counter()
    gesture = getattr(owner, '_edit_timing', None)
    if gesture is not None:
        gesture.depth += 1
    elif started - bucket.last_report >= 2:
        record_event('performance_begin', stage=name, instance=hex(id(owner)),
                     frame_index=getattr(owner, 'frame_index', getattr(owner, 'current_volume_index', None)),
                     started_monotonic=started)
    try:
        yield
    finally:
        ended = time.perf_counter()
        elapsed = ended - started
        if gesture is not None:
            gesture.depth -= 1
            gesture.add(name, started, ended)
            if not gesture.depth and gesture is getattr(owner, '_edit_timing', None):
                if gesture.finishing:
                    finish_edit_timing(owner)
                elif ended - gesture.started >= 2 and gesture.pending is None:
                    gesture.report(owner, ended)
                    owner._edit_timing = EditGestureTiming(gesture.operation)
        else:
            summary = bucket.add(elapsed, ended)
            if summary is not None or elapsed >= .033:
                record_event('performance_stage', stage=name, instance=hex(id(owner)),
                             frame_index=getattr(owner, 'frame_index', getattr(owner, 'current_volume_index', None)),
                             started_monotonic=started, elapsed_ms=elapsed * 1000, summary=summary)


def timed_stage(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        with measure_stage(self, function.__qualname__):
            return function(self, *args, **kwargs)
    return wrapped


def count_event(owner, name):
    buckets = owner.__dict__.setdefault('_diagnostic_counts', {})
    bucket = buckets.setdefault(name, TimingBucket())
    summary = bucket.add(0, time.perf_counter())
    if summary is not None:
        record_event('performance_count', operation=name, instance=hex(id(owner)), calls=summary['calls'])


@contextmanager
def trace_operation(owner, name):
    """Unthrottled boundaries for infrequent window lifecycle operations."""
    started = time.perf_counter()
    context = dict(stage=name, instance=hex(id(owner)), started_monotonic=started)
    record_event("sync_open_begin", **context)
    try:
        yield
    except BaseException as exc:
        record_event("sync_open_failed", **context, error_type=type(exc).__name__,
                     error=str(exc), elapsed_ms=(time.perf_counter() - started) * 1000)
        raise
    else:
        record_event("sync_open_end", **context,
                     elapsed_ms=(time.perf_counter() - started) * 1000)
