"""Bounded timings; never inspect voxel data or synchronize the GPU."""
from functools import wraps
from contextlib import contextmanager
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


@contextmanager
def measure_stage(owner, name):
    buckets = owner.__dict__.setdefault('_diagnostic_timings', {})
    bucket = buckets.setdefault(name, TimingBucket())
    started = time.perf_counter()
    context = dict(stage=name, instance=hex(id(owner)),
                   frame_index=getattr(owner, 'frame_index', getattr(owner, 'current_volume_index', None)), started_monotonic=started)
    if started - bucket.last_report >= 2:
        record_event('performance_begin', **context)
    try:
        yield
    finally:
        ended = time.perf_counter()
        elapsed = ended - started
        summary = bucket.add(elapsed, ended)
        if summary is not None or elapsed >= .25:
            record_event('performance_stage', **context, elapsed_ms=elapsed * 1000, summary=summary)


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
