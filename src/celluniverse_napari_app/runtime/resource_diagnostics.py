"""Small, nonblocking system snapshots; callers run these off the GUI thread.

These are evidence, not a root-cause classifier. In particular, old swap usage
or low free memory alone does not establish that a current stutter is paging.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time


def mac_memory_pressure():
    """Read the kernel's current pressure level when this macOS exposes it."""
    if sys.platform != 'darwin':
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    call = libc.sysctlbyname
    call.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                     ctypes.c_void_p, ctypes.c_size_t]
    call.restype = ctypes.c_int
    value = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if call(b'kern.memorystatus_vm_pressure_level', ctypes.byref(value), ctypes.byref(size), None, 0):
        return None
    return {1: 'normal', 2: 'warning', 4: 'critical'}.get(value.value, f'unknown:{value.value}')


class ResourceSampler:
    def __init__(self, provider=None, pressure_reader=mac_memory_pressure):
        if provider is None:
            try:
                import psutil as provider
            except ImportError:
                provider = None
        self.provider = provider
        self.pressure_reader = pressure_reader
        self.previous = None
        self.process = None
        if provider is not None:
            try:
                self.process = provider.Process(os.getpid())
            except Exception:
                pass

    def sample(self, now=None):
        started = time.monotonic()
        now = started if now is None else now
        previous = self.previous
        interval = now - previous['monotonic'] if previous is not None else None
        result = dict(monotonic=now, interval_seconds=interval, process={}, system={}, errors=[])
        if self.provider is None:
            result['errors'].append('psutil unavailable')
        else:
            try:
                memory = self.provider.virtual_memory()
                result['system'].update(memory_total_bytes=int(memory.total),
                    memory_available_bytes=int(memory.available),
                    available_fraction=float(memory.available) / memory.total if memory.total else None)
            except Exception as exc:
                result['errors'].append('system memory: ' + type(exc).__name__)
            try:
                swap = self.provider.swap_memory()
                result['system'].update(swap_used_bytes=int(swap.used), swap_total_bytes=int(swap.total),
                                        swap_in_bytes=int(swap.sin), swap_out_bytes=int(swap.sout))
                if previous is not None and interval > 0:
                    for name in ('swap_in_bytes', 'swap_out_bytes'):
                        old = previous['system'].get(name)
                        current = result['system'][name]
                        # A reset/reboot is not a negative transfer rate.
                        result['system'][name + '_per_second'] = (current - old) / interval if old is not None and current >= old else None
            except Exception as exc:
                result['errors'].append('system swap: ' + type(exc).__name__)
            try:
                cpu = self.provider.cpu_times()
                cpu_total = sum(cpu) - getattr(cpu, 'guest', 0.) - getattr(cpu, 'guest_nice', 0.)
                cpu_idle = cpu.idle + getattr(cpu, 'iowait', 0.)
                result['system'].update(cpu_total_seconds=cpu_total, cpu_idle_seconds=cpu_idle)
                if previous is not None:
                    old_total = previous['system'].get('cpu_total_seconds')
                    old_idle = previous['system'].get('cpu_idle_seconds')
                    if old_total is not None and old_idle is not None and cpu_total > old_total:
                        result['system']['cpu_busy_percent'] = max(0., min(100., 100. * (1 - (cpu_idle - old_idle) / (cpu_total - old_total))))
            except Exception as exc:
                result['errors'].append('system CPU: ' + type(exc).__name__)
            if self.process is not None:
                try:
                    rss = int(self.process.memory_info().rss)
                    cpu = self.process.cpu_times()
                    seconds = float(cpu.user + cpu.system)
                    result['process'].update(rss_bytes=rss, cpu_seconds=seconds)
                    if previous is not None and interval > 0:
                        old_cpu = previous['process'].get('cpu_seconds')
                        old_rss = previous['process'].get('rss_bytes')
                        result['process']['rss_delta_bytes'] = rss - old_rss if old_rss is not None else None
                        # 100% is one fully occupied logical CPU; can exceed 100.
                        result['process']['cpu_percent_one_core'] = max(0., 100 * (seconds - old_cpu) / interval) if old_cpu is not None else None
                except Exception as exc:
                    result['errors'].append('process resources: ' + type(exc).__name__)
        try:
            result['system']['native_memory_pressure'] = self.pressure_reader()
        except Exception as exc:
            result['errors'].append('native memory pressure: ' + type(exc).__name__)
        result['scope'] = 'System pressure and paging activity are correlation evidence; RSS or swap usage alone is not a cause verdict. GPU timing is not measured.'
        result['sample_ms'] = (time.monotonic() - started) * 1000
        self.previous = result
        return result


class ResponsivenessWindow:
    """Only constant-size counters are updated by the GUI heartbeat."""
    def __init__(self, started, expected_seconds=.1):
        self.started = started
        self.expected_seconds = expected_seconds
        self.ticks = self.delayed_ticks = 0
        self.max_gap = self.total_excess = 0.

    def add(self, elapsed):
        self.ticks += 1
        self.max_gap = max(self.max_gap, elapsed)
        excess = max(0., elapsed - self.expected_seconds)
        self.total_excess += excess
        if excess >= .1:
            self.delayed_ticks += 1

    def take(self, now, outstanding_age):
        gap = max(self.max_gap, outstanding_age)
        report = dict(interval_seconds=now - self.started, ticks=self.ticks,
                      delayed_ticks=self.delayed_ticks, max_gap_ms=gap * 1000,
                      max_lateness_ms=max(0., gap - self.expected_seconds) * 1000,
                      total_excess_ms=self.total_excess * 1000,
                      pending_age_ms=outstanding_age * 1000)
        self.started = now
        self.ticks = self.delayed_ticks = 0
        self.max_gap = self.total_excess = 0.
        return report
