"""Durable GUI diagnostics, including errors escaping Qt Python callbacks.

The exception hook is a last line of defence, not a replacement for repairing
invalid render data. Native faults still terminate the process; faulthandler
leaves the Python stack in a separate file when the operating system permits.
"""
from __future__ import annotations

from datetime import datetime
import faulthandler
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

from PyQt5 import QtCore, QtWidgets


_session = None
MAX_SESSIONS = 10
MAX_LOG_BYTES = 2 * 1024 * 1024
SLOW_MS = 33  # About two frames on a 60 Hz display.


def _latency_ms(event, data):
    """Compare individual waits, not a gesture's duration or an idle interval."""
    if event in ('performance_stage', 'edit_gesture', 'page_switch', 'canvas_draw_timing',
                 'canvas_swap_delay', 'sync_open_end'):
        return max(data.get('elapsed_ms') or 0, (data.get('summary') or {}).get('max_ms') or 0,
                   data.get('max_wait_ms') or 0)
    if event == 'interaction_render_timing':
        summary = data['summary']
        # Preserve a missed redraw too. A backend without frameSwapped
        # cannot supply swap timing and must not generate a false alarm.
        waits = [summary.get('awaiting_draw_ms') or 0]
        if data.get('swap_signal'):
            waits.append(summary.get('awaiting_swap_ms') or 0)
        return max(*waits, *(summary.get(name, {}).get('max', 0) for name in
                   ('draw_ms', 'input_to_next_draw_ms', 'input_to_next_swap_ms')))
    if event == 'render_state':
        return max(data.get('first_draw_ms') or 0, data.get('first_swap_ms') or 0)
    if event == 'gui_responsiveness':
        return data['max_lateness_ms']
    if event in ('gui_stall_stack', 'gui_latency_stack', 'gui_stall_recovered'):
        return 1000 * data['blocked_seconds']
    return 0


def _safe_context(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe_context(item) for item in value[:24]]
    if isinstance(value, dict):
        return {str(key): _safe_context(item) for key, item in list(value.items())[:24]}
    return str(value)[:2000]


def record_event(event: str, **context) -> None:
    """Record small frame/layer metadata; never require diagnostics for editing."""
    session = _session
    if session is not None:
        session.record(event, **context)


def resource_snapshot():
    """Return cached background evidence; never query system resources here."""
    session = _session
    sample = getattr(session, "_last_resource_sample", None) if session is not None else None
    if sample is None:
        return None
    return dict(sample, age_seconds=max(0., time.monotonic() - sample["monotonic"]))


def record_exception(context: str, detail: str) -> None:
    """Keep a caught rendering traceback in full, without changing recovery."""
    session = _session
    if session is not None:
        session.record("caught_exception", context=context)
        session._persist_incident(str(detail))
        with session._lock:
            if session._handler is not None:
                session._logger.error(str(detail))
                session._handler.flush()
            else:
                session._console(str(detail))


def log_directory() -> Path:
    override = os.environ.get("CELL_GENESIS_RUNTIME_LOG_DIR")
    if override:
        return Path(override).expanduser()
    return Path(QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.AppDataLocation)) / "runtime_logs"


class _ErrorReporter(QtCore.QObject):
    requested = QtCore.pyqtSignal(str)

    def __init__(self, app, session):
        super().__init__(app)
        self.session = session
        self.notice = None
        self.requested.connect(self.report, QtCore.Qt.QueuedConnection)

    @QtCore.pyqtSlot(str)
    def report(self, message):
        # This runs only after the failing slot/paint callback has unwound.
        # Stop repeated playback updates, then use the existing draft writer.
        editors = set()
        for window in QtWidgets.QApplication.topLevelWidgets():
            for widget in (window, *window.findChildren(QtWidgets.QWidget)):
                if callable(getattr(widget, "_flush_initializer_recovery_draft", None)):
                    editors.add(widget)
        for editor in editors:
            try:
                editor._stop_sequence_playback(restore_full=False)
                editor._flush_initializer_recovery_draft(force=True)
            except Exception:
                self.session.record("recovery_after_exception_failed", traceback=traceback.format_exc())
        if self.notice is not None and self.notice.isVisible():
            return
        self.notice = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning,
            "Operation interrupted", "An unexpected error interrupted a display update or operation.\n"
            "Your workspace remains open. Save your edits before continuing.\n\n"
            + message + "\n\nDiagnostics: " + str(self.session.path or "console; log folder unavailable"),
            QtWidgets.QMessageBox.Ok, QtWidgets.QApplication.activeWindow())
        self.notice.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.notice.destroyed.connect(self._notice_closed)
        self.notice.setWindowModality(QtCore.Qt.NonModal)
        self.notice.show()

    def _notice_closed(self, *_args):
        self.notice = None


class RuntimeDiagnostics:
    def __init__(self, app):
        self.app = app
        self.path = None
        self.fault_path = None
        self._fault_file = None
        self._fault_enabled = False
        self._native_fault_bridge = None
        self._handler = None
        self._latency_logger = logging.Logger("studio.latency", logging.INFO)
        self._slow_events = {}
        self._last_resource_log = None
        self._closed = False
        self._seen_errors = set()
        self._incident_details = set()
        self._lock = threading.RLock()
        self._logger = logging.Logger("studio.runtime", logging.INFO)
        self._old_hook = sys.excepthook
        self._old_thread_hook = threading.excepthook
        self.reporter = _ErrorReporter(app, self)
        try:
            folder = log_directory()
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
            prefix = "studio_session_" + stamp + "_" + str(os.getpid())
            self.path = folder / (prefix + ".log")
            self.fault_path = folder / (prefix + ".fault.log")
            self._handler = RotatingFileHandler(self.path, maxBytes=MAX_LOG_BYTES,
                                                 backupCount=1, encoding="utf-8")
            self._handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(self._handler)
            # Keep slow operations even when routine logs wrap. Open lazily,
            # write on the watchdog thread and drain once on normal shutdown.
            latency = RotatingFileHandler(self.path.with_suffix(".latency.jsonl"), delay=True,
                                          maxBytes=MAX_LOG_BYTES, backupCount=1, encoding="utf-8")
            self._latency_logger.addHandler(latency)
            self._fault_file = self.fault_path.open("a", encoding="utf-8", buffering=1)
            faulthandler.enable(file=self._fault_file, all_threads=True)
            self._fault_enabled = True
            self._install_native_fault_location()
            self._prune(folder)
        except (OSError, RuntimeError, ValueError) as exc:
            self._console("Studio diagnostics file unavailable: " + str(exc))
        self._hook = self._handle_exception
        self._thread_hook = self._handle_thread_exception
        sys.excepthook = self._hook
        threading.excepthook = self._thread_hook
        self.record("session_started", python=sys.version, executable=sys.executable,
                    application=app.applicationName(), pid=os.getpid(),
                    qt=QtCore.QT_VERSION_STR, pyqt=QtCore.PYQT_VERSION_STR)
        self._heartbeat_last = time.monotonic()
        from .resource_diagnostics import ResponsivenessWindow
        self._responsiveness = ResponsivenessWindow(self._heartbeat_last)
        self._responsiveness_lock = threading.Lock()
        self._last_resource_sample = None
        self._stall_count = 0
        self._heartbeat = QtCore.QTimer(app)
        self._heartbeat.setInterval(100)
        self._heartbeat.timeout.connect(self._heartbeat_tick)
        self._heartbeat.start()
        self._watchdog_stop = threading.Event()
        self._watchdog_thread = threading.Thread(target=self._watch_stalls,
                                                 name="studio-stall-monitor", daemon=True)
        self._watchdog_thread.start()
        self.record("stall_watchdog_enabled", threshold_seconds=4, max_incidents=20,
                    resource_interval_seconds=2, heartbeat_interval_ms=100,
                    responsiveness_stack_threshold_seconds=.35,
                    stack_file=str(self.fault_path), active=self._fault_file is not None,
                    scope="GIL-safe Python stack monitor; native calls holding the GIL may delay capture")
        app.aboutToQuit.connect(self.close)

    def _install_native_fault_location(self):
        contents = os.environ.get("CELL_GENESIS_APP_CONTENTS")
        if sys.platform != "darwin" or not contents:
            return
        import ctypes
        try:
            bridge = ctypes.CDLL(str(Path(contents) / "Frameworks/libCellGenesisGlass.dylib"))
            bridge.CGSInstallFaultLocation.argtypes = [ctypes.c_int]
            bridge.CGSInstallFaultLocation.restype = ctypes.c_int
            bridge.CGSRemoveFaultLocation.argtypes = []
            bridge.CGSRemoveFaultLocation.restype = None
            if bridge.CGSInstallFaultLocation(self._fault_file.fileno()):
                self._native_fault_bridge = bridge
                self.record("native_fault_location_enabled", file=str(self.fault_path))
        except (OSError, AttributeError) as exc:
            self.record("native_fault_location_unavailable", detail=str(exc))

    def _keep_latency(self, entry):
        """Retain the worst report per stage and view in each sampling window."""
        peak = _latency_ms(entry['event'], entry)
        if peak < SLOW_MS:
            return
        key = (entry['event'], entry.get('stage'), entry.get('instance'), entry.get('canvas_id'))
        old = self._slow_events.get(key)
        if old is None and len(self._slow_events) >= 24:
            return
        reports = old['reports'] + 1 if old else 1
        if old and old['peak_ms'] >= peak:
            old['reports'] = reports
            return
        # The resource pair below replaces repeated snapshots. Layer lists
        # and paths remain in the main log only.
        skip = ('resources', 'layers', 'dataset', 'requested_path')
        detail = {k: v for k, v in entry.items() if k not in skip}
        self._slow_events[key] = dict(detail, peak_ms=peak, reports=reports, observed_monotonic=time.monotonic())

    def _flush_latency(self, previous, current, response):
        try:
            with self._lock:
                if not self._slow_events or not self._latency_logger.handlers:
                    return
                events, self._slow_events = self._slow_events, {}
            # These are nearby system samples. Aggregated timings may span
            # a sample boundary and cannot establish a cause by themselves.
            data = dict(events=list(events.values()), previous_sample=previous,
                        current_sample=current, gui=response)
            self._latency_logger.info(json.dumps(data, ensure_ascii=False, allow_nan=False))
        except Exception as exc:
            self._console("Studio latency log unavailable: " + str(exc))

    def _publish_resource_sample(self, sampler, now):
        previous = self._last_resource_sample
        self._last_resource_sample = sampler.sample(now)
        sample = self._last_resource_sample
        # Continue sampling every two seconds, but don't let an idle review
        # push earlier actions out of the main log.
        if (previous is None or self._last_resource_log is None or now - self._last_resource_log >= 30
                or (sample['process'].get('cpu_percent_one_core') or 0) >= 5
                or sample['system'].get('native_memory_pressure') != previous['system'].get('native_memory_pressure')
                or sample.get('errors') != previous.get('errors')):
            self.record("resource_sample", **sample)
            self._last_resource_log = now
        # Sampling and log I/O can take time while GUI heartbeats continue.
        # Keep the resource timestamp at sample start, but measure GUI lag now.
        response_now = time.monotonic()
        with self._responsiveness_lock:
            response = self._responsiveness.take(response_now, max(0., response_now - self._heartbeat_last))
        if response["max_lateness_ms"] >= SLOW_MS:
            self.record("gui_responsiveness", **response,
                        resource_monotonic=self._last_resource_sample["monotonic"],
                        scope="GUI timer delivery, not render FPS; OS scheduling and sleep can also delay delivery")
        self._flush_latency(previous, sample, response)

    def _watch_stalls(self):
        from .resource_diagnostics import ResourceSampler
        sampler = ResourceSampler()
        reported = None
        samples = 0
        last_sample = 0.0
        last_resources = 0.0
        last_short_stack = 0.0
        while not self._watchdog_stop.wait(0.1):
            now = time.monotonic()
            if now - last_resources >= 2:
                self._publish_resource_sample(sampler, now)
                last_resources = now
            # Re-read after sampling; an old heartbeat can falsely implicate a
            # responsive GUI when the monitoring thread was busy instead.
            now = time.monotonic()
            heartbeat = self._heartbeat_last
            if heartbeat != reported:
                reported, samples = heartbeat, 0
            age = now - heartbeat
            long_stall = age >= 4 and samples < 3 and now - last_sample >= 5 and self._stall_count < 20
            short_stall = .35 <= age < 4 and now - last_short_stack >= 5
            if not (long_stall or short_stall):
                continue
            if long_stall:
                samples += 1
                last_sample = now
            else:
                last_short_stack = now
            # Limited Python stacks, never voxel arrays or a GPU wait. A native
            # call retaining the GIL can delay this thread too; do not infer a
            # healthy GUI merely because no concurrent stack was captured.
            frame = sys._current_frames().get(threading.main_thread().ident)
            if frame is not None:
                detail = "".join(traceback.format_stack(frame, limit=12))
                self.record("gui_stall_stack" if long_stall else "gui_latency_stack",
                            blocked_seconds=time.monotonic() - heartbeat,
                            stack=detail[-1800:],
                            resource_monotonic=(self._last_resource_sample or {}).get("monotonic"),
                            scope="Python monitor; native calls holding the GIL may delay capture; stack is evidence, not a root-cause verdict")
            del frame

    def _heartbeat_tick(self):
        if self._closed:
            return
        now = time.monotonic()
        elapsed = now - self._heartbeat_last
        with self._responsiveness_lock:
            self._responsiveness.add(elapsed)
            self._heartbeat_last = now
        if elapsed >= 4:
            self._stall_count += 1
            self.record("gui_stall_recovered", blocked_seconds=elapsed,
                        stack_file=str(self.fault_path), incident=self._stall_count,
                        note="Busy GUI thread; stack is evidence, not a root-cause verdict")

    @staticmethod
    def _console(message):
        try:
            stream = sys.__stderr__ or sys.stderr
            if stream is not None:
                stream.write(message + "\n")
                stream.flush()
        except Exception:
            pass

    def _prune(self, folder):
        sessions = sorted(path for path in folder.glob("studio_session_*.log")
                          if not path.name.endswith(".fault.log"))
        for old in sessions[:-MAX_SESSIONS]:
            fault = old.with_suffix(".fault.log")
            incident = folder / "incidents" / old.with_suffix(".exception.log").name
            preserve = incident.is_file() or (fault.is_file() and fault.stat().st_size > 0)
            latency = old.with_suffix(".latency.jsonl")
            for path in (old, old.with_suffix(".fault.log"), Path(str(old) + ".1"),
                         latency, Path(str(latency) + ".1")):
                try:
                    if preserve and path.is_file():
                        archive = folder / "incidents"
                        archive.mkdir(exist_ok=True)
                        path.replace(archive / path.name)
                    elif path.is_file():
                        path.unlink()
                except OSError:
                    pass

    def _persist_incident(self, detail):
        """Keep unique failure evidence apart from expendable normal sessions."""
        if self.path is None:
            return
        signature = hashlib.sha256(detail.encode("utf-8", errors="replace")).hexdigest()
        with self._lock:
            if signature in self._incident_details or len(self._incident_details) >= 64:
                return
            try:
                archive = self.path.parent / "incidents"
                archive.mkdir(exist_ok=True)
                target = archive / self.path.with_suffix(".exception.log").name
                first = not target.exists()
                with target.open("a", encoding="utf-8") as stream:
                    if first and self.path.is_file():
                        # The rolling runtime log supplies recent frame/layer
                        # context even after normal-session retention expires.
                        stream.write(self.path.read_text(encoding="utf-8"))
                    stream.write("\n" + datetime.now().astimezone().isoformat() + "\n" + detail + "\n")
                    stream.flush()
                self._incident_details.add(signature)
            except OSError as exc:
                self._console("Could not archive runtime incident: " + str(exc))

    def record(self, event, **context):
        if self._closed:
            return
        try:
            entry = {"time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                     "pid": os.getpid(), "thread": threading.current_thread().name,
                     "event": str(event), **{key: _safe_context(value) for key, value in context.items()}}
            encoded = json.dumps(entry, ensure_ascii=False, allow_nan=False)
            with self._lock:
                if self._handler is not None:
                    self._logger.info(encoded)
                    self._keep_latency(entry)
                else:
                    self._console(encoded)
        except Exception as exc:
            self._console("Studio diagnostics record failed: " + str(exc))

    def _handle_exception(self, exc_type, exception, tb):
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            self.record("process_exit_exception", type=exc_type.__name__, message=str(exception))
            self._old_hook(exc_type, exception, tb)
            return
        try:
            detail = "".join(traceback.format_exception(exc_type, exception, tb))
            # Tracebacks must remain complete; context limits are for frame
            # metadata, not the exception stack needed to locate a failure.
            self.record("unhandled_exception", type=exc_type.__name__, message=str(exception))
            self._persist_incident(detail)
            with self._lock:
                if self._handler is not None:
                    self._logger.error(detail)
                    self._handler.flush()
                self._console(detail)
            frames = traceback.extract_tb(tb)
            signature = (exc_type.__name__, str(exception), str(frames[-1]) if frames else "")
            with self._lock:
                fresh = signature not in self._seen_errors
                if len(self._seen_errors) < 64:
                    self._seen_errors.add(signature)
            if fresh:
                self.reporter.requested.emit(f"{exc_type.__name__}: {exception}")
        except Exception as hook_error:
            # A logging/UI failure must not replace the original traceback or
            # cause PyQt to abort while processing the original exception.
            self._console("Exception diagnostics failed: " + str(hook_error))
            traceback.print_exception(exc_type, exception, tb, file=sys.__stderr__)

    def _handle_thread_exception(self, args):
        self._handle_exception(args.exc_type, args.exc_value, args.exc_traceback)

    def close(self):
        global _session
        if self._closed:
            return
        self._heartbeat.stop()
        self._watchdog_stop.set()
        self.record("session_finished")
        self._closed = True
        self._flush_latency(self._last_resource_sample, None, None)
        for handler in self._latency_logger.handlers:
            handler.close()
        if sys.excepthook is self._hook:
            sys.excepthook = self._old_hook
        if threading.excepthook is self._thread_hook:
            threading.excepthook = self._old_thread_hook
        if self._native_fault_bridge is not None:
            self._native_fault_bridge.CGSRemoveFaultLocation()
        if self._fault_enabled:
            faulthandler.disable()
        if self._fault_file is not None:
            self._fault_file.close()
        if self._handler is not None:
            self._handler.close()
        if _session is self:
            _session = None


def install_runtime_diagnostics(app):
    global _session
    if _session is None or _session._closed:
        _session = RuntimeDiagnostics(app)
    elif sys.excepthook is not _session._hook or threading.excepthook is not _session._thread_hook:
        _session.record("exception_hooks_reinstalled")
        sys.excepthook = _session._hook
        threading.excepthook = _session._thread_hook
    return _session
