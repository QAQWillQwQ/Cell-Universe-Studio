"""Crash logging and the actual PyQt callback boundary, without an OpenGL canvas."""
import io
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
            archived = list((folder / "incidents").glob("*.fault.log"))
            self.assertEqual(len(archived), 3)
            self.assertTrue(all(path.read_text() == "historical fault" for path in archived))
            incident = folder / "incidents" / session.path.with_suffix(".exception.log").name
            self.assertIn("background frame failed", incident.read_text())
            self.assertIn("x" * 4000, incident.read_text())
            self.assertEqual(untouched.read_text(), "unique recovery")
            session.close()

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
