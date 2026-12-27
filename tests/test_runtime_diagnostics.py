"""Crash logging and the actual PyQt callback boundary, without an OpenGL canvas."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.runtime import runtime_diagnostics as diagnostics


class RuntimeDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("CELL_GENESIS_TEST_ROOT"))
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RUNTIME_LOG_DIR": str(self.root / "logs")})
        self.env.start()

    def tearDown(self):
        if diagnostics._session is not None:
            diagnostics._session.close()
        self.app.processEvents()
        self.env.stop()
        self.temp.cleanup()

    def test_real_qt_slot_exception_keeps_process_alive_and_notifies_after_unwind(self):
        program = r'''
import json, os
from pathlib import Path
from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.runtime.runtime_diagnostics import install_runtime_diagnostics, record_event
app = QtWidgets.QApplication([])
app.setQuitOnLastWindowClosed(False)
class Editor(QtWidgets.QWidget):
    stopped = False
    flushed = False
    def _stop_sequence_playback(self, restore_full=False):
        self.stopped = True
    def _flush_initializer_recovery_draft(self, force=False):
        self.flushed = bool(force)
editor = Editor()
editor.show()
session = install_runtime_diagnostics(app)
state = {'inside': False, 'after': False}
def fail():
    state['inside'] = True
    try:
        record_event('frame_begin', frame=14, dataset='Pos1', points=1)
        raise IndexError('marker index 1 outside new point count 1')
    finally:
        state['inside'] = False
def finish():
    assert not state['inside']
    assert editor.stopped and editor.flushed
    assert session.reporter.notice is not None
    assert session.reporter.notice.isVisible()
    text = session.path.read_text()
    assert 'frame_begin' in text and '"frame": 14' in text
    assert 'Traceback (most recent call last)' in text
    assert 'marker index 1 outside new point count 1' in text
    assert session.fault_path.is_file()
    session.reporter.notice.close()
    app.quit()
QtCore.QTimer.singleShot(0, fail)
QtCore.QTimer.singleShot(150, finish)
QtCore.QTimer.singleShot(5000, lambda: os._exit(92))
raise SystemExit(app.exec_())
'''
        result = subprocess.run([sys.executable, "-B", "-c", program], capture_output=True,
                                text=True, env=dict(os.environ), timeout=12)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        paths = list((self.root / "logs").glob("studio_session_*.log"))
        self.assertEqual(len(paths), 2)
        main = next(path for path in paths if not path.name.endswith(".fault.log"))
        self.assertIn("session_finished", main.read_text())

    def test_thread_error_logs_and_session_retention_do_not_touch_recovery(self):
        folder = self.root / "logs"
        folder.mkdir()
        untouched = folder / "initializer_unsaved_main.json"
        untouched.write_text("unique recovery")
        for index in range(12):
            (folder / f"studio_session_20000101_{index:02d}.log").write_text("historical log")
            (folder / f"studio_session_20000101_{index:02d}.fault.log").write_text("historical fault")
        with patch.object(diagnostics.faulthandler, "enable"), patch.object(diagnostics.faulthandler, "disable"):
            session = diagnostics.install_runtime_diagnostics(self.app)
            sys.excepthook = lambda *_args: None
            self.assertIs(diagnostics.install_runtime_diagnostics(self.app), session)
            self.assertIs(sys.excepthook, session._hook)
            session.reporter.requested.disconnect()
            notices = []
            session.reporter.requested.connect(notices.append, QtCore.Qt.QueuedConnection)
            def fail():
                raise RuntimeError("background frame failed")
            thread = threading.Thread(target=fail, name="test frame reader")
            thread.start()
            thread.join()
            self.app.processEvents()
            self.assertEqual(notices, ["RuntimeError: background frame failed"])
            text = session.path.read_text()
            self.assertIn('"thread": "test frame reader"', text)
            self.assertIn("Traceback (most recent call last)", text)
            diagnostics.record_exception("caught rendering", "complete traceback " + "x" * 4000)
            self.assertIn("x" * 4000, session.path.read_text())
            sessions = [p for p in folder.glob("studio_session_*.log") if not p.name.endswith(".fault.log")]
            self.assertEqual(len(sessions), diagnostics.MAX_SESSIONS)
            archived = [p for p in (folder / "incidents").glob("*.fault.log") if not p.name.startswith("._")]
            self.assertEqual(len(archived), 3)
            self.assertTrue(all(path.read_text() == "historical fault" for path in archived))
            incident = folder / "incidents" / session.path.with_suffix(".exception.log").name
            self.assertIn("background frame failed", incident.read_text())
            self.assertIn("x" * 4000, incident.read_text())
            self.assertEqual(untouched.read_text(), "unique recovery")
            session.close()

    def test_short_heartbeat_lag_is_aggregated_off_gui_and_close_stops_watchdog(self):
        with patch.object(diagnostics.faulthandler, "enable"), patch.object(diagnostics.faulthandler, "disable"), \
                patch.object(threading.Thread, "start"):
            session = diagnostics.install_runtime_diagnostics(self.app)
            before = session._heartbeat_last
            with patch.object(diagnostics.time, "monotonic", return_value=before + .45):
                session._heartbeat_tick()
            self.assertNotIn('gui_responsiveness', session.path.read_text())
            sampler = type("Sampler", (), {"sample": lambda self, now: {"monotonic": now, "process": {}, "system": {}}})()
            session._publish_resource_sample(sampler, before + .5)
            text = session.path.read_text()
            self.assertIn('gui_responsiveness', text)
            self.assertIn('resource_sample', text)
            self.assertNotIn('gui_stall_recovered', text)
            session.close()
            self.assertTrue(session._watchdog_stop.is_set())
            self.assertFalse(session._heartbeat.isActive())

    def test_slow_resource_sample_does_not_use_a_stale_gui_heartbeat(self):
        from celluniverse_napari_app.runtime import resource_diagnostics
        with patch.object(diagnostics.faulthandler, "enable"), patch.object(diagnostics.faulthandler, "disable"), \
                patch.object(threading.Thread, "start"):
            session = diagnostics.install_runtime_diagnostics(self.app)
            clock = [100.]
            session._heartbeat_last = 99.
            session._responsiveness.started = 99.

            def sample(now):
                # The sampler spends 800 ms working while GUI heartbeats run.
                clock[0] = 100.8
                session._heartbeat_last = 100.75
                return {"monotonic": now, "process": {}, "system": {}}

            sampler = type("Sampler", (), {"sample": staticmethod(sample)})()
            with patch.object(resource_diagnostics, "ResourceSampler", return_value=sampler), \
                    patch.object(diagnostics.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(session._watchdog_stop, "wait", side_effect=[False, True]), \
                    patch.object(diagnostics.sys, "_current_frames", return_value={}) as stacks, \
                    patch.object(session, "record") as record:
                session._watch_stalls()
            stacks.assert_not_called()
            self.assertEqual(session._last_resource_sample["monotonic"], 100.)
            self.assertEqual(session._responsiveness.started, 100.8)
            self.assertEqual([call.args[0] for call in record.call_args_list], ["resource_sample"])
            session.close()

    def test_unanswered_draws_count_but_unsupported_swap_signals_do_not(self):
        data = dict(summary=dict(awaiting_swap_ms=110., awaiting_draw_ms=75.), swap_signal=False)
        self.assertEqual(diagnostics._latency_ms('interaction_render_timing', data), 75.)
        data['summary']['awaiting_draw_ms'] = None
        self.assertEqual(diagnostics._latency_ms('interaction_render_timing', data), 0.)
        data['swap_signal'] = True
        self.assertEqual(diagnostics._latency_ms('interaction_render_timing', data), 110.)

    def test_slow_edits_keep_their_resource_window_after_idle_log_rotation(self):
        with patch.object(threading.Thread, 'start'), patch.object(diagnostics.faulthandler, 'enable'), \
                patch.object(diagnostics.faulthandler, 'disable'):
            session = diagnostics.install_runtime_diagnostics(self.app)
            path = session.path.with_suffix('.latency.jsonl')
            sampler = unittest.mock.Mock()
            sampler.sample.side_effect = lambda now: dict(monotonic=now, process={},
                system=dict(native_memory_pressure='normal' if now == 10 else 'warning',
                            swap_in_bytes_per_second=now * 10))
            session._publish_resource_sample(sampler, 10.)
            session.record('edit_gesture', stage='resize', instance='a', elapsed_ms=8., duration_ms=2000.)
            session.record('edit_gesture', stage='drag', instance='a', elapsed_ms=12., summary={'max_ms': 36.})
            for ms in [44., 71., 55.]:
                session.record('performance_stage', stage='geometry', instance='a', elapsed_ms=ms)
            session.record('performance_stage', stage='geometry', instance='b', elapsed_ms=42.)
            session.record('page_switch', stage='visible', elapsed_ms=35.)
            session.record('interaction_render_timing', instance='a', resources={'duplicate': True},
                           summary={'input_to_next_swap_ms': {'max': 86.}})
            session.record('canvas_swap_delay', instance='b', elapsed_ms=2., summary={'max_ms': 40.})
            self.assertFalse(path.exists())  # No extra file I/O in callbacks.
            session._publish_resource_sample(sampler, 12.)
            session._publish_resource_sample(sampler, 14.)
            self.assertEqual(session._last_resource_sample['monotonic'], 14.)
            self.assertEqual(session.path.read_text().count('"event": "resource_sample"'), 2)
            session._handler.maxBytes = 512
            for _ in range(20):
                session.record('noise', detail='x' * 200)
            self.assertNotIn('edit_gesture', session.path.read_text())
            first = json.loads(path.read_text().splitlines()[0])
            self.assertEqual(first['previous_sample']['system']['native_memory_pressure'], 'normal')
            self.assertEqual(first['current_sample']['system']['swap_in_bytes_per_second'], 120.)
            self.assertIn('max_gap_ms', first['gui'])
            events = [e for e in first['events'] if not e['event'].startswith('gui_')]
            self.assertEqual([e['peak_ms'] for e in events], [36., 71., 42., 35., 86., 40.])
            self.assertEqual(events[1]['reports'], 3)
            self.assertNotIn('resources', events[4])
            session.record('gui_latency_stack', blocked_seconds=.5, stack='waiting')
            session.close()
            final = json.loads(path.read_text().splitlines()[-1])
            self.assertIsNone(final['current_sample'])
            self.assertEqual(final['events'][0]['stack'], 'waiting')

    def test_latency_log_failure_does_not_break_main_log_or_shutdown(self):
        with patch.object(threading.Thread, 'start'), patch.object(diagnostics.faulthandler, 'enable'), \
                patch.object(diagnostics.faulthandler, 'disable'):
            session = diagnostics.install_runtime_diagnostics(self.app)
            session.record('page_switch', stage='canvas', elapsed_ms=70.)
            with patch.object(session._latency_logger, 'info', side_effect=OSError('disk')), \
                    patch.object(session, '_console') as console:
                session.close()
                console.assert_called_once()
            self.assertIn('session_finished', session.path.read_text())

    def test_unwritable_log_location_keeps_hook_safe_and_reports_to_console(self):
        blocked = self.root / "file_not_folder"
        blocked.write_text("keep")
        console = io.StringIO()
        with patch.dict(os.environ, {"CELL_GENESIS_RUNTIME_LOG_DIR": str(blocked)}), \
                patch.object(sys, "__stderr__", console):
            session = diagnostics.install_runtime_diagnostics(self.app)
            session.reporter.requested.disconnect()
            notices = []
            session.reporter.requested.connect(notices.append, QtCore.Qt.QueuedConnection)
            session._handle_exception(ValueError, ValueError("missing traceback is valid"), None)
            session._handle_exception(ValueError, ValueError("missing traceback is valid"), None)
            self.app.processEvents()
            self.assertEqual(len(notices), 1)
            self.assertIn("diagnostics file unavailable", console.getvalue())
            self.assertIn("missing traceback is valid", console.getvalue())
            self.assertEqual(blocked.read_text(), "keep")
            session.close()


if __name__ == "__main__":
    unittest.main()
