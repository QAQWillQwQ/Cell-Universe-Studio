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


class _VMStatistics64(ctypes.Structure):
    """Stable HOST_VM_INFO64_REV1 layout from mach/vm_statistics.h."""
    _fields_ = (
        [(name, ctypes.c_uint32) for name in ('free', 'active', 'inactive', 'wired')]
        + [(name, ctypes.c_uint64) for name in ('zero_fill', 'reactivations', 'pageins',
            'pageouts', 'faults', 'cow_faults', 'lookups', 'hits', 'purges')]
        + [('purgeable', ctypes.c_uint32), ('speculative', ctypes.c_uint32)]
        + [(name, ctypes.c_uint64) for name in ('decompressions', 'compressions', 'swapins', 'swapouts')]
        + [(name, ctypes.c_uint32) for name in ('compressor', 'throttled', 'external', 'internal')]
        + [('uncompressed_pages', ctypes.c_uint64)]
    )


def mac_vm_counters():
    """Use the same swap page counters as vm_stat, separate from file paging."""
    lib = ctypes.CDLL(None)
    port = ctypes.c_uint32
    task = port.in_dll(lib, 'mach_task_self_')
    lib.mach_host_self.restype = port
    release = lib.mach_port_deallocate
    release.argtypes = [port, port]
    read = lib.host_statistics64
    read.argtypes = [port, ctypes.c_int, ctypes.POINTER(_VMStatistics64), ctypes.POINTER(ctypes.c_uint32)]
    stats = _VMStatistics64()
    words = ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_int)
    count = ctypes.c_uint32(words)
    host = lib.mach_host_self()
    try:
        # HOST_VM_INFO64 = 4. Older revisions can succeed without swap data.
        if read(host, 4, ctypes.byref(stats), ctypes.byref(count)) or count.value < words:
            raise OSError('HOST_VM_INFO64_REV1 unavailable')
    finally:
        release(task, host)
    page = os.sysconf('SC_PAGE_SIZE')
    return dict(swap_in_bytes=stats.swapins * page, swap_out_bytes=stats.swapouts * page,
                swap_counter_source='mach.vm_statistics64', compressor_bytes=stats.compressor * page,
                compressions=stats.compressions, decompressions=stats.decompressions)


class ResourceSampler:
    def __init__(self, provider=None, pressure_reader=mac_memory_pressure):
        # The bundled macOS psutil reports pageins/pageouts in sin/sout.
        # File-backed reads (including libraries) need not be swap activity.
        self.vm_reader = mac_vm_counters if provider is None and sys.platform == 'darwin' else None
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
                result['system'].update(swap_used_bytes=int(swap.used), swap_total_bytes=int(swap.total))
                if self.vm_reader is None:
                    result['system'].update(swap_in_bytes=int(swap.sin), swap_out_bytes=int(swap.sout))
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
        # Mach counters remain readable on some systems denying swap usage.
        if self.vm_reader is not None:
            try:
                result['system'].update(self.vm_reader())
            except Exception as exc:
                result['errors'].append('system VM counters: ' + type(exc).__name__)
        if previous is not None and interval > 0:
            for name in ('swap_in_bytes', 'swap_out_bytes', 'compressions', 'decompressions'):
                current = result['system'].get(name)
                if current is not None:
                    old = previous['system'].get(name)
                    # A reset/reboot is not a negative transfer rate.
                    result['system'][name + '_per_second'] = (current - old) / interval if old is not None and current >= old else None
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
