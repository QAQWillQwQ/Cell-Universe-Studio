"""Resource evidence keeps rates, GUI lag and unsupported fields distinct."""
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from celluniverse_napari_app.runtime.resource_diagnostics import ResourceSampler, ResponsivenessWindow


class Provider:
    def __init__(self):
        self.rss = 300
        self.cpu = 2.
        self.swap_in = 1000
        self.swap_out = 2000
        self.total_cpu = 100.
        self.idle_cpu = 80.

    def Process(self, _pid):
        return SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=self.rss),
                               cpu_times=lambda: SimpleNamespace(user=self.cpu, system=0.))

    def virtual_memory(self):
        return SimpleNamespace(total=1000, available=800)

    def swap_memory(self):
        return SimpleNamespace(used=400, total=800, sin=self.swap_in, sout=self.swap_out)

    def cpu_times(self):
        return namedtuple('CPU', 'user idle')(self.total_cpu - self.idle_cpu, self.idle_cpu)


def test_resource_rates_distinguish_old_swap_usage_from_current_paging():
    provider = Provider()
    sampler = ResourceSampler(provider, lambda: 'normal')
    first = sampler.sample(10.)
    assert 'cpu_percent_one_core' not in first['process']
    assert 'swap_out_bytes_per_second' not in first['system']
    second = sampler.sample(12.)
    assert second['system']['swap_used_bytes'] == 400
    assert second['system']['swap_in_bytes_per_second'] == 0
    assert second['system']['swap_out_bytes_per_second'] == 0
    provider.rss += 100
    provider.cpu += 3.
    provider.swap_in += 100
    provider.swap_out += 40
    provider.total_cpu += 8.
    provider.idle_cpu += 4.
    third = sampler.sample(14.)
    assert third['process']['rss_delta_bytes'] == 100
    assert third['process']['cpu_percent_one_core'] == 150.
    assert third['system']['cpu_busy_percent'] == 50.
    assert third['system']['swap_in_bytes_per_second'] == 50.
    assert third['system']['swap_out_bytes_per_second'] == 20.
    assert third['system']['native_memory_pressure'] == 'normal'
    assert 'not a cause verdict' in third['scope']


def test_unavailable_queries_and_counter_reset_remain_explicit():
    provider = Provider()
    sampler = ResourceSampler(provider, lambda: None)
    sampler.sample(10.)
    provider.swap_out = 0
    sample = sampler.sample(12.)
    assert sample['system']['swap_out_bytes_per_second'] is None
    assert sample['system']['native_memory_pressure'] is None
    provider.virtual_memory = lambda: (_ for _ in ()).throw(PermissionError())
    sample = sampler.sample(14.)
    assert 'system memory: PermissionError' in sample['errors']
    assert 'memory_available_bytes' not in sample['system']
    assert 'rss_bytes' in sample['process']


def test_responsiveness_reports_short_gaps_and_resets_bounded_counters():
    counters = ResponsivenessWindow(10.)
    for gap in (.1, .12, .45):
        counters.add(gap)
    report = counters.take(12., .02)
    assert report['ticks'] == 3 and report['delayed_ticks'] == 1
    assert report['max_gap_ms'] == 450.
    assert report['max_lateness_ms'] == pytest.approx(350.)
    assert report['total_excess_ms'] == pytest.approx(370.)
    pending = counters.take(14., .6)
    assert pending['ticks'] == 0
    assert pending['max_lateness_ms'] == pytest.approx(500.)
    assert counters.take(16., 0)['max_gap_ms'] == 0


def test_cached_snapshot_never_calls_sampler():
    from celluniverse_napari_app.runtime import runtime_diagnostics as runtime
    snapshot = {'monotonic': 20., 'system': {'swap_used_bytes': 123}}
    with patch.object(runtime, '_session', SimpleNamespace(_last_resource_sample=snapshot)), \
            patch.object(runtime.time, 'monotonic', return_value=22.):
        result = runtime.resource_snapshot()
    assert result['age_seconds'] == 2.
    assert 'age_seconds' not in snapshot
    with patch.object(runtime, '_session', None):
        assert runtime.resource_snapshot() is None
