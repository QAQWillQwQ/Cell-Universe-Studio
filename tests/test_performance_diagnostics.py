import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import subprocess
import sys
from unittest.mock import patch
from celluniverse_napari_app.runtime.performance_diagnostics import TimingBucket, timed_stage


def test_hot_calls_are_aggregated_and_return_values_preserved():
    class Probe:
        @timed_stage
        def run(self):
            return 42
    probe = Probe()
    with patch('celluniverse_napari_app.runtime.performance_diagnostics.record_event') as log:
        for _ in range(500):
            assert probe.run() == 42
        assert log.call_count <= 2
    bucket = TimingBucket()
    assert bucket.add(.02, 10)['calls'] == 1
    assert bucket.add(.03, 11) is None
    assert bucket.add(.04, 12)['max_ms'] == 40


def test_gui_stall_records_stack_without_native_dump_rearming(tmp_path):
    program = '''
import ctypes
from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.runtime.runtime_diagnostics import install_runtime_diagnostics
app=QtWidgets.QApplication([])
app.setQuitOnLastWindowClosed(False)
session=install_runtime_diagnostics(app)
def block_native():
    ctypes.CDLL(None).sleep(5)
def done():
    session._heartbeat_tick()
    assert 'block_native' in session.path.read_text()
    assert 'gui_stall_stack' in session.path.read_text()
    assert 'gui_stall_recovered' in session.path.read_text()
    session.close()
    app.quit()
QtCore.QTimer.singleShot(0, block_native)
QtCore.QTimer.singleShot(5200, done)
app.exec_()
'''
    env = dict(os.environ, CELL_GENESIS_RUNTIME_LOG_DIR=str(tmp_path))
    result = subprocess.run([sys.executable, '-B', '-c', program], env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert any('block_native' in p.read_text() for p in tmp_path.glob('*.log'))


def test_open_boundaries_record_success_and_failure_without_swallowing_error():
    from celluniverse_napari_app.runtime.performance_diagnostics import trace_operation
    import pytest
    owner = object()
    with patch('celluniverse_napari_app.runtime.performance_diagnostics.record_event') as log:
        with trace_operation(owner, "create"):
            pass
        with pytest.raises(ValueError):
            with trace_operation(owner, "show"):
                raise ValueError("failed to show")
    assert [call.args[0] for call in log.call_args_list] == [
        "sync_open_begin", "sync_open_end", "sync_open_begin", "sync_open_failed"]
