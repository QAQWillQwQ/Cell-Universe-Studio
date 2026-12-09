"""Qt client for the independently versioned full algorithm engine.

Studio owns the running worker. If Studio exits, the supervisor discards its
unfinished frame and leaves the last committed checkpoint available to reopen.
The GUI prepares a session, polls small status files, and submits explicit human approvals. No algorithm or GT
decisions are duplicated here.
"""
from __future__ import annotations

from .run_layout import RUN_NAMES, SETUP_NAME, run_path
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from PyQt5 import QtCore, QtWidgets, sip

from .full_pipeline_engine import ENGINE_SCRIPT, ENGINE_PROFILE, resolve_engine_root, runtime_python, studio_source_root, validate_run_workflow
from .assisted_log import AssistedLogTail
from .assisted_timing import AssistedTimingReader
from .._locations import STUDIO_ROOT
from ..core.io import CellSequenceReader

EXPERIMENTS = Path("/Volumes/T9/🦠Cell Universe/🟣Output/1️⃣🧪Experiment🔬")
BUSY_STATES = frozenset({'running', 'preparing', 'starting', 'approving', 'pause_requested', 'waiting'})
STAGE_LABELS = {
    'prepared': 'Ready', 'preparing_transition': 'Preparing frame', 'starting': 'Starting engine',
    'preflight': 'Checking inputs', 'input_provenance': 'Checking inputs', 'source_snapshot': 'Checking engine',
    'baseline': 'Segmentation and tracking', 'initial_segmentation': 'Segmentation',
    'native_detection_process': 'Cell Lumen segmentation', 'image_read': 'Reading image',
    'tracking_frame': 'Candidates and perturbation scoring', 'initial_assignment': 'Initial tracking',
    'scene_review': 'Scene review', 'frame_total': 'Frame preparation', 'effect_summary': 'Recording decisions',
    'checkpoint_write': 'Saving frame', 'final_events_assembly': 'Saving evidence',
    'temporal': 'Temporal review', 'joint': 'Joint tracking review', 'texture': 'Image texture review',
    'family': 'Family review', 'transient': 'Transient object review', 'supported': 'Continuation review',
    'ownership': 'Object ownership review', 'evidence': 'Evidence review',
    'reviewed_boundary_integration': 'Applying accepted identities', 'final_volume_review': 'Volume review',
    'initial_volume_review': 'Volume review', 'initial_csv_export': 'Exporting CSV',
    'export_and_validation': 'Exporting and checking CSV', 'awaiting_human': 'Waiting for your review',
    'studio_exited_at_checkpoint': 'Studio closed. Last accepted frame saved',
    'paused_at_checkpoint': 'Paused at last accepted frame',
    'safe_frame_boundary': 'Paused after frame', 'another_session_is_running': 'Waiting for the other run',
    'delivered': 'CSV ready', 'accepted': 'Correction accepted',
    'stopped_without_propagation': 'Stopped safely after an error',
}


def present_status(status: dict) -> dict:
    """Count completed frames, without inventing time or inner-stage progress."""
    value = dict(status)
    value.setdefault('state', value.get('status', 'ready'))
    stage = str(value.get('stage') or '')
    activity = value.get('activity') or {}
    if (value['state'] == 'running' and stage in {'baseline', 'initial_segmentation'}
            and activity.get('status') == 'running' and activity.get('stage')):
        stage = str(activity['stage'])
    label = STAGE_LABELS.get(stage, stage.replace('_', ' ').capitalize() or 'Ready')
    value['stage_label'] = label
    start = next((int(value[key]) for key in ('first_prediction_frame', 'start')
                  if value.get(key) is not None), 1)
    end = int(value['end']) if value.get('end') is not None else start
    total = max(0, end - start + 1)
    accepted_frame = int(value.get('accepted_frame') if value.get('accepted_frame') is not None else start - 1)
    completed_frame = accepted_frame
    if value['state'] == 'needs_review':
        if value.get('frame') is not None:
            completed_frame = max(completed_frame, int(value['frame']))
    if value['state'] in {'completed', 'complete'}:
        completed_frame = accepted_frame = end
    accepted = min(total, max(0, accepted_frame - start + 1))
    completed = min(total, max(0, completed_frame - start + 1))
    percent = lambda count: 100. * count / total if total else (100. if value['state'] in {'completed', 'complete'} else 0.)
    value['progress'] = dict(accepted_frames=accepted, completed_frames=completed, total_frames=total,
        accepted_percent=percent(accepted), completed_percent=percent(completed), basis='frames',
        stage_label=label, stage_fraction=None, activity_text=label,
        first_prediction_frame=start, stage_percentage_available=False)
    return value


def discover_engine_root(engine_yaml: str = "") -> Path:
    return resolve_engine_root(engine_yaml)


def default_engine_yaml() -> str:
    try:
        return str(discover_engine_root() / ENGINE_PROFILE)
    except FileNotFoundError:
        return ""


RUN_OUTPUT_SETTING = "algorithm_monitor/default_output_folder"


def built_in_output_root(settings=None) -> str:
    if getattr(sys, 'frozen', False):
        from .output_storage import output_root
        settings = settings or QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        return str(output_root(settings) / "Runs")
    return str(EXPERIMENTS / "studio_assisted_runs")


def default_output_root(settings=None) -> str:
    settings = settings or QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
    return str(settings.value(RUN_OUTPUT_SETTING) or built_in_output_root(settings))


def _require_external(path: Path) -> None:
    """Check the chosen destination's volume before creating any directories."""
    if not path.is_absolute():
        raise ValueError("Choose an absolute output folder.")
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or any(part.lower().endswith('.app') for part in resolved.parts):
        raise ValueError("Choose a run folder outside the application bundle and filesystem root.")
    parts = resolved.parts
    if parts[:2] == ('/', 'Volumes'):
        if len(parts) <= 3:
            raise ValueError("Choose a run folder inside the volume.")
        if not Path(*parts[:3]).is_mount():
            raise OSError("The selected volume is not mounted. Reconnect it or choose another output folder.")


def session_path(parent, dataset):
    from .run_layout import dataset_file_tag
    from datetime import datetime
    tag = dataset_file_tag(dataset)
    return Path(parent).expanduser() / f'session_{datetime.now():%Y%m%d_%H%M%S}_{tag}_{uuid.uuid4().hex[:8]}'


def _write_json(path: Path, value: dict, *, durable=False) -> None:
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            if durable:
                stream.flush()
                os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected an object in " + str(path))
    return value


class _PollResult(QtCore.QObject):
    ready = QtCore.pyqtSignal(object)


class _RunInputCheck(QtCore.QRunnable):
    def __init__(self, config, manifest):
        super().__init__()
        self.config, self.manifest = config, manifest
        self.result = _PollResult()

    def run(self):
        from .assisted_csv_start import check_run_inputs
        try:
            checked = check_run_inputs(self.config)
            # Commit the calibration for these exact inputs, including clearing
            # spacing inherited from a previously previewed acquisition.
            config = dict(self.config)
            config.pop('voxel_spacing_xyz', None)
            config.pop('voxel_ratio_xyz', None)
            config.pop('requested_end', None)
            config.pop('input_notice', None)
            config.update(checked)
            _write_json(self.manifest, config)
        except Exception as exc:
            self.result.ready.emit(str(exc))
            return
        self.result.ready.emit(config)


class _PauseWrite(QtCore.QRunnable):
    def __init__(self, session, before_launch=False):
        super().__init__()
        self.session = session
        self.before_launch = before_launch
        self.error = None
        self.result = _PollResult()

    def run(self):
        try:
            if self.session.is_relative_to("/Volumes"):
                _require_external(self.session)
            # The active frame supervisor watches this marker, including when
            # Studio attached to an already running session.
            _write_json(run_path(self.session, 'pause_requested.json'), dict(requested_unix=time.time()), durable=True)
        except (OSError, ValueError) as exc:
            self.error = str(exc)
        self.result.ready.emit(self)


class _SessionPoll(QtCore.QRunnable):
    """Read one consistent session update without blocking the GUI on its volume."""

    def __init__(self, session, reader, worker, exit_code, check_pause):
        super().__init__()
        self.result = _PollResult()
        self.session, self.reader = session, reader
        self.worker, self.exit_code = worker, exit_code
        self.status = self.timing = self.request = self.preview = None
        self.error = self.request_error = None
        self.check_pause = check_pause
        self.pause_missing = False

    def run(self):
        try:
            self.status = _read_json(run_path(self.session, 'status.json'))
            state = self.status.get('state', self.status.get('status'))
            if self.check_pause and state in {'running', 'waiting'}:
                self.pause_missing = not run_path(self.session, 'pause_requested.json').is_file()
            try:
                self.timing = self.reader.collect(self.session, self.status)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.timing = dict(available=False, error='Timing unavailable: ' + str(exc))
            if state == "needs_review":
                try:
                    self.request = _read_json(run_path(self.session, 'request.json'))
                except (OSError, ValueError) as exc:
                    self.request_error = str(exc)
            if state == "needs_review":
                request = self.request or {}
                path = request.get('preview_csv') or request.get('draft_csv')
            else:
                path = self.status.get('delivered_csv') or self.status.get('delivery_csv') or self.status.get('accepted_csv')
            if path:
                try:
                    stamp = CellSequenceReader.signature(Path(path))
                except OSError:
                    stamp = None
                self.preview = (str(path), stamp)
        except Exception as exc:
            self.error = str(exc)
        self.result.ready.emit(self)


class AssistedRunController(QtCore.QObject):
    session_configured = QtCore.pyqtSignal(object, dict)
    status_changed = QtCore.pyqtSignal(dict)
    log_line = QtCore.pyqtSignal(str)
    review_required = QtCore.pyqtSignal(dict)
    finished = QtCore.pyqtSignal(dict)
    alert_requested = QtCore.pyqtSignal(dict)
    busy_changed = QtCore.pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = getattr(parent, "settings", None)
        self.session_dir: Path | None = None
        self.request: dict = {}
        self.status: dict = {'state': 'ready', 'stage': 'prepared'}
        self._busy = False
        self._engine: Path | None = None
        self._python = sys.executable
        self._command: QtCore.QProcess | None = None
        self._worker: subprocess.Popen | None = None
        self._unexpected_exit = None
        self._last_request = ""
        self._terminal = ""
        self._log_tail = AssistedLogTail(self)
        self._log_tail.text_ready.connect(self.log_line)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.poll)
        self._notifications: list[QtCore.QProcess] = []
        self._last_alert = ''
        self._timing_reader = AssistedTimingReader()
        self._poll_task = self._pause_task = None
        self._poll_again = False
        self._pause_session = None

    def is_busy(self) -> bool:
        return bool(self._command is not None or
                    (self._worker is not None and self._worker.poll() is None) or
                    self.status.get('state') in BUSY_STATES)

    def _publish(self, status: dict) -> None:
        self.status = present_status(status)
        busy = self.is_busy()
        if busy != self._busy:
            self._busy = busy
            self.busy_changed.emit(busy)
        self.status_changed.emit(self.status)

    def _error(self, exc, *, terminal=False) -> None:
        message = str(exc)
        self.log_line.emit(message)
        if self.session_dir is not None and not terminal:
            try:
                saved = _read_json(run_path(self.session_dir, 'status.json'))
                saved_state = saved.get("state", saved.get("status"))
                if saved_state == "needs_review" or (not terminal and saved_state in BUSY_STATES):
                    self._publish(dict(saved, message=message, error=message))
                    self._alert(dict(kind='error', title='Algorithm needs attention', message=message), 'error:' + message)
                    return
            except (OSError, ValueError):
                pass
        self._publish({"state": "error", "stage": "controller", "message": message, "error": message})
        self._alert(dict(kind='error', title='Algorithm needs attention', message=message), 'error:' + message)

    def start(self, inputs: dict) -> None:
        try:
            if self._command is not None or (self._worker and self._worker.poll() is None):
                raise RuntimeError("This controller already has an active run.")
            if self.session_dir and run_path(self.session_dir, 'status.json').is_file():
                try:
                    active = _read_json(run_path(self.session_dir, 'status.json'))
                except (OSError, ValueError):
                    if self._unexpected_exit != (self.session_dir, None):
                        raise
                    active = {}
                if (active.get("state", active.get("status")) in {"running", "preparing", "waiting"}
                        and (self.session_dir, active) != self._unexpected_exit):
                    raise RuntimeError("Pause the current session at a safe frame before starting another dataset.")
            config = dict(inputs, schema="cell_universe_assisted_v1")
            config.setdefault("mode", "automatic")
            self._engine = discover_engine_root(str(config.get("engine_yaml", "")))
            if not config.get("engine_yaml"):
                config["engine_yaml"] = str(self._engine / ENGINE_PROFILE)
            self._select_python(config["engine_yaml"])
            output = Path(config["output_root"]).expanduser()
            _require_external(output)
            output = output.resolve()
            if output.is_dir() and any(output.iterdir()):
                # Run starts a new experiment. Open run is the explicit resume
                # action. Preserve partial preparations and existing results.
                previous = output
                output = output.with_name(output.name + '_' + uuid.uuid4().hex[:10])
                self.log_line.emit('Existing run preserved: ' + str(previous) + '\nNew run folder: ' + str(output))
            config['output_root'] = str(output)
            output.mkdir(parents=True, exist_ok=True)
            modern = (self._engine / "scripts/assisted_run_layout.py").is_file()
            setup_name = SETUP_NAME if modern else "studio_session_input.json"
            final_name = RUN_NAMES["result.csv"] if modern else "result.csv"
            config.setdefault("delivery_csv", str(output / final_name))
            config.setdefault("studio_source", str(studio_source_root()))
            if not config.get("reviewed_csv"):
                config.pop("reviewed_csv", None)
            # An approval on an older engine migrates its checkpoint into a
            # new session. Carry a Pause clicked during that command along.
            pending_pause = (self._pause_session is not None and
                             config.get('resume_from_session') == str(self._pause_session))
            self._timer.stop()
            self._worker = None
            self.session_dir = output
            self.request = {}
            self._last_request = self._terminal = ""
            self._pause_session = output if pending_pause else None
            config_path = output / setup_name
            # Create exclusively so concurrent launches cannot replace an input manifest.
            with config_path.open('x', encoding='utf-8') as stream:
                json.dump(config, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write('\n')
            from .run_history import RunHistory
            self._log_tail.reset(output)
            RunHistory(self.settings).remember(output)
            self.session_configured.emit(output, config)
            self._publish({"state": "pause_requested" if pending_pause else "preparing",
                "stage": "freezing engine and inputs", "session_dir": str(output),
                "start": config.get('start', 1), "end": config.get('end', 1),
                "first_prediction_frame": int(config.get('start', 1)) + bool(config.get('reviewed_csv'))})
            self._short_command(["prepare", "--config", str(config_path), "--cpp-root", str(self._engine)], self._prepared,
                                check_inputs=_RunInputCheck(config, config_path))
        except Exception as exc:
            self._error(exc)

    def _select_python(self, yaml_path: str) -> None:
        validate_run_workflow(self._engine, yaml_path)
        self._python = runtime_python(self._engine, yaml_path)

    def _short_command(self, arguments: list[str], success, *, check_inputs=None) -> None:
        if self._command is not None:
            raise RuntimeError("Another session command is still running.")
        assert self._engine is not None
        process = QtCore.QProcess(self)
        self._command = process
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        from codecs import getincrementaldecoder
        decode = getincrementaldecoder("utf-8")(errors="replace")
        error_tail = ""
        partial = ""

        def read(final=False):
            nonlocal partial, error_tail
            if sip.isdeleted(process) or sip.isdeleted(self):
                return
            chunk = decode.decode(bytes(process.readAllStandardOutput()), final=final)
            error_tail = (error_tail + chunk)[-4000:]
            complete, _, partial = (partial + chunk).rpartition("\n")
            if final or len(partial) >= 24000:
                complete += ("\n" if complete else "") + partial
                partial = ""
            if complete:
                self.log_line.emit(complete)

        def done(code, exit_status):
            if sip.isdeleted(process) or sip.isdeleted(self):
                return
            read(final=True)
            self._command = None
            process.deleteLater()
            if code != 0 or exit_status != QtCore.QProcess.NormalExit:
                self._error("Engine command failed: " + error_tail)
            else:
                try:
                    success()
                except Exception as exc:
                    self._error(exc)

        def failed(error):
            if sip.isdeleted(process) or sip.isdeleted(self):
                return
            if error == QtCore.QProcess.FailedToStart:
                self._command = None
                self._error("Cannot start the algorithm runtime: " + process.errorString())
                process.deleteLater()

        process.readyReadStandardOutput.connect(read)
        process.finished.connect(done)
        process.errorOccurred.connect(failed)
        environment = QtCore.QProcessEnvironment.systemEnvironment()
        environment.insert('CELLUNIVERSE_STUDIO_OWNER_PID', str(os.getpid()))
        environment.insert('CELLUNIVERSE_STUDIO_SESSION_DIR', str(self.session_dir.resolve()))
        process.setProcessEnvironment(environment)
        process.setWorkingDirectory(str(self._engine))
        def launch(checked=None):
            if sip.isdeleted(self) or sip.isdeleted(process) or self._command is not process:
                return
            if isinstance(checked, str):
                self._command = None
                process.deleteLater()
                self._error(checked)
                return
            if checked and 'requested_end' in checked:
                self.session_configured.emit(self.session_dir, checked)
                self._publish(dict(self.status, end=checked['end']))
                self.log_line.emit(checked['input_notice'])
            process.start(self._python, ["-B", str(self._engine / ENGINE_SCRIPT), *arguments])

        if check_inputs is None:
            launch()
        else:
            check_inputs.result.ready.connect(launch, QtCore.Qt.QueuedConnection)
            QtCore.QThreadPool.globalInstance().start(check_inputs)

    def _prepared(self):
        assert self.session_dir is not None and self._engine is not None
        _write_json(run_path(self.session_dir, 'studio_engine_binding.json'), {
            "cpp_root": str(self._engine), "python": self._python,
            "created_unix": time.time(), "engine_kind": "incremental_full_mixed"})
        self._launch_worker()

    def _launch_worker(self, *, pause_written=False):
        assert self.session_dir is not None and self._engine is not None
        if self._pause_session == self.session_dir and not pause_written:
            # prepare requires an empty session directory. Deliver any early
            # Pause after setup finishes and before the worker can start a frame.
            self._write_pause(before_launch=True)
            return
        _require_external(self.session_dir)
        # No shell; whitespace, apostrophes and Unicode paths stay single argv items.
        env = dict(os.environ, CELLUNIVERSE_STUDIO_OWNER_PID=str(os.getpid()),
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env['CELLUNIVERSE_STUDIO_SESSION_DIR'] = str(self.session_dir.resolve())
        with run_path(self.session_dir, 'studio_worker.log').open("ab", buffering=0) as log:
            self._worker = subprocess.Popen([self._python, "-B", str(self._engine / ENGINE_SCRIPT),
                "run", "--session", str(self.session_dir)], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, cwd=str(self._engine), env=env,
                start_new_session=True, close_fds=True)
        self._terminal = ""
        self._unexpected_exit = None
        self._timer.start()
        self._publish(dict(self.status, state='pause_requested' if pause_written else 'running',
                           stage='stopping current frame' if pause_written else 'starting worker',
                           session_dir=str(self.session_dir)))

    def detach_session(self, directory):
        if self.session_dir != directory:
            return
        self._timer.stop()
        self._log_tail.reset(None)
        self.session_dir = None
        self._worker = None
        self._pause_session = None
        self._unexpected_exit = None
        self._poll_again = False
        self.request = {}
        self._last_request = self._terminal = ""
        self._publish({"state": "idle", "stage": "idle"})

    def load_run(self, directory):
        try:
            if self.is_busy():
                raise RuntimeError("Wait for the current command or safe pause before opening another session.")
            session = Path(directory).expanduser().resolve()
            _require_external(session)
            binding = _read_json(run_path(session, 'studio_engine_binding.json'))
            if getattr(sys, "frozen", False):
                self._engine = resolve_engine_root()
                self._python = runtime_python(self._engine, str(self._engine / ENGINE_PROFILE))
            else:
                self._engine = Path(binding["cpp_root"])
                self._python = binding["python"]
            if not (self._engine / ENGINE_SCRIPT).is_file():
                raise FileNotFoundError("This session's algorithm installation is unavailable.")
            from .run_history import RunHistory
            RunHistory(self.settings).remember(session)
            self.session_dir = session
            self.request = {}
            self._last_request = self._terminal = ""
            self._pause_session = None
            self._log_tail.reset(session, recent=True)
            self._timer.start()
            self.poll()
        except Exception as exc:
            self._error(exc)

    def _continue_checkpoint(self):
        session = _read_json(run_path(self.session_dir, 'session.json'))
        if session.get('studio_supervised_frames'):
            self._launch_worker()
            return
        # Older sessions pin their supervisor along with their scientific code.
        # Keep the original run intact and freeze a new run from its ledger.
        ledger = _read_json(run_path(self.session_dir, 'ledger.json'))
        inputs = dict(session['config'])
        previous_engine = Path(session['source_cpp'])
        profile = str(inputs.get('engine_yaml') or ENGINE_PROFILE)
        if Path(profile).is_relative_to(previous_engine):
            relative = Path(profile).relative_to(previous_engine)
            if relative == Path(ENGINE_PROFILE):
                inputs['engine_yaml'] = str(resolve_engine_root() / relative)
        if inputs.get('delivery_csv') and Path(inputs['delivery_csv']).parent == self.session_dir:
            inputs.pop('delivery_csv')
        for key in ('output_root', 'studio_source', 'initial_accepted_csv', 'initial_accepted_sha256',
                    'reviewed_csv', 'reviewed_csv_sha256', 'studio_start_origin'):
            inputs.pop(key, None)
        if ledger['accepted_csv']:
            inputs.update(reviewed_csv=ledger['accepted_csv'], reviewed_csv_sha256=ledger['accepted_sha256'],
                          start=ledger['accepted_frame'])
        inputs.update(resume_from_session=str(self.session_dir),
                      output_root=str(self.session_dir.with_name(self.session_dir.name + '_continued_' + uuid.uuid4().hex[:8])))
        self.log_line.emit(f"Continuing older run in a new supervised session from frame {inputs['start']}. "
                           f"Original run: {self.session_dir}")
        self.start(inputs)

    def resume(self, corrected_csv=""):
        try:
            if self.is_busy():
                return  # A repeated Run must never replace the live worker handle.
            if self.session_dir is None:
                raise RuntimeError("Choose a saved session first.")
            status = _read_json(run_path(self.session_dir, 'status.json'))
            state = status.get("state", status.get("status"))
            if state == "needs_review":
                request = _read_json(run_path(self.session_dir, 'request.json'))
                if not self.request or any(request.get(key) != self.request.get(key) for key in ("request_id", "source_sha256")):
                    raise ValueError("The pending review changed. Reload it before submitting this correction.")
                path = Path(corrected_csv).expanduser()
                if not path.is_file():
                    raise ValueError("Save a corrected review CSV before confirming this frame.")
                self._publish(dict(status, state='approving', stage='checking correction'))
                self._short_command(["approve", "--session", str(self.session_dir),
                    "--request-id", str(request["request_id"]), "--source-sha256", str(request["source_sha256"]),
                    "--csv", str(path.absolute())], self._continue_checkpoint)
            elif state in {"paused", "prepared", "ready", "failed"}:
                self._continue_checkpoint()
            else:
                raise ValueError("This session is not waiting to resume.")
        except Exception as exc:
            self._error(exc)

    def pause(self):
        if self.session_dir is None:
            self._error("There is no active session.")
            return
        if self._pause_session == self.session_dir:
            return
        self._pause_session = self.session_dir
        self._status_before_pause = self.status
        if self._command is None and self.status.get('state') != 'preparing':
            self._write_pause()
        self._publish(dict(self.status, state='pause_requested', stage='stopping current frame'))

    def _write_pause(self, *, before_launch=False):
        task = _PauseWrite(self.session_dir, before_launch)
        self._pause_task = task
        task.result.ready.connect(self._pause_written, QtCore.Qt.QueuedConnection)
        QtCore.QThreadPool.globalInstance().start(task, 1)

    def _pause_written(self, task):
        if task is not self._pause_task:
            return
        self._pause_task = None
        if self.session_dir != task.session or self._pause_session != task.session:
            return
        if task.error:
            self._pause_session = None
            message = 'Could not request a safe pause: ' + task.error
            self.log_line.emit(message)
            # If setup has already finished, it remains ready for a later Run.
            previous = (dict(self.status, state='ready', stage='prepared') if task.before_launch
                        else self._status_before_pause)
            self._publish(dict(previous, message=message, error=message))
            self._alert(dict(kind='error', title='Pause failed', message=message), 'pause:' + message)
        elif task.before_launch:
            try:
                self._launch_worker(pause_written=True)
            except (ValueError, OSError) as exc:
                self._pause_session = None
                self._error(exc)
            return
        self.poll()

    def poll(self):
        if self.session_dir is None:
            return
        if self._poll_task is not None:
            self._poll_again = True
            return
        # Observe exit before reading the final on-disk state. A worker can
        # commit its last checkpoint between two visible progress updates.
        worker_exit = self._worker.poll() if self._worker is not None else None
        task = _SessionPoll(self.session_dir, self._timing_reader, self._worker, worker_exit,
                            self._pause_session == self.session_dir and self._pause_task is None)
        self._poll_task = task
        task.result.ready.connect(self._receive_poll, QtCore.Qt.QueuedConnection)
        QtCore.QThreadPool.globalInstance().start(task)

    def _receive_poll(self, result):
        self._poll_task = None
        again, self._poll_again = self._poll_again, False
        if result.session != self.session_dir or result.worker is not self._worker:
            if self._timer.isActive():
                self.poll()
            return
        if self._command is not None or (self._pause_task is not None and self._pause_task.before_launch):
            # Disk may still describe the old review while approval is in
            # flight. It cannot supersede the pending command or its Pause.
            return
        try:
            worker_exit = result.exit_code
            status = result.status
            if result.error:
                if worker_exit is None:
                    self.log_line.emit("Cannot read session status; retrying: " + result.error)
                    return
                self._worker = None
                self._unexpected_exit = (self.session_dir, None)
                self._timer.stop()
                self._log_tail.poll(dict(self.status, state="error"))
                self._error(f"Algorithm worker exited ({worker_exit}). Its final status could not be read: {result.error}", terminal=True)
                return
            if worker_exit is not None:
                self._worker = None
                if status.get('state', status.get('status')) not in {'completed', 'paused', 'needs_review', 'failed'}:
                    self._unexpected_exit = (self.session_dir, status)
                    self._log_tail.poll(dict(status, state="error"))
                    self._timer.stop()
                    self._error(f"Algorithm worker exited ({worker_exit}). Saved checkpoints remain in {self.session_dir}.", terminal=True)
                    return
            if self._unexpected_exit == (self.session_dir, status):
                return
            terminal_state = dict(status)
            status.setdefault("state", status.get("status", "unknown"))
            status.setdefault("session_dir", str(self.session_dir))
            status['timing'] = result.timing
            status['checked_preview'] = result.preview
            if result.request is not None:
                result.request['checked_preview'] = result.preview
                status['preview_request_id'] = result.request.get('request_id')
            # A newly launched worker may still see the old checkpoint on
            # disk. The paused worker also publishes just before releasing its
            # session lock. Enable Run only after its process really exited.
            if self._worker is not None and status['state'] in {'ready', 'prepared', 'paused'}:
                status['state'] = 'running'
                if terminal_state.get('state') == 'paused':
                    status['stage'] = self.status.get('stage', 'starting')
            if self._pause_session == self.session_dir:
                if status["state"] in {"running", "waiting", "starting", "prepared"}:
                    # An older runner clears a previous pause marker when it
                    # acquires its lock. Reassert this user's pending request.
                    if result.pause_missing and self._pause_task is None:
                        self._write_pause()
                    status.update(state='pause_requested', stage='stopping current frame')
                else:
                    self._pause_session = None
            # Live clocks advance once per read. Terminal events have a
            # separate identity which excludes interpolated timing values.
            self._publish(status)
            self._log_tail.poll(status)
            if status["state"] == "needs_review":
                if result.request_error:
                    self.log_line.emit("Cannot read review request; retrying: " + result.request_error)
                    return
                request = result.request
                request.setdefault("session_dir", str(self.session_dir))
                if request.get("request_id") != self._last_request:
                    self.request = request
                    self._last_request = str(request["request_id"])
                    self.review_required.emit(request)
                    self._alert(dict(request, kind='review', title='Frame needs review',
                        message=f"{request.get('dataset', 'Dataset')} frame {request.get('frame', '?')} is paused. Inspect the red objects, save corrections, then continue."),
                        'review:' + str(request['request_id']))
            else:
                self.request = {}
            if status["state"] in {"completed", "failed", "paused"} and terminal_state != self._terminal:
                self._terminal = terminal_state
                self.finished.emit(status)
                if status['state'] == 'failed':
                    self._alert(dict(status, kind='error', title='Algorithm stopped',
                                     message=str(status.get('error') or 'The run stopped. Saved frames are preserved.')),
                                'failed:' + str(status.get('updated_unix', terminal_state)))
            if worker_exit is not None and self._busy != self.is_busy():
                self._busy = self.is_busy()
                self.busy_changed.emit(self._busy)
            waiting_for_csv = status["state"] == "completed" and result.preview and result.preview[1] is None
            if self._worker is None and status["state"] in {"completed", "failed"} and not waiting_for_csv:
                self._timer.stop()
        except (OSError, ValueError, KeyError) as exc:
            # An unplugged volume or partial write is never interpreted as success.
            self.log_line.emit("Cannot read session status; retrying: " + str(exc))
        finally:
            if again and self._timer.isActive():
                self.poll()

    def _alert(self, alert: dict, key: str) -> None:
        if key == self._last_alert:
            return
        self._last_alert = key
        self.alert_requested.emit(alert)
        self._notify(alert)

    def _notify(self, request: dict):
        if sys.platform != "darwin":
            QtWidgets.QApplication.beep()
            return
        title = "Cell Universe Studio"
        message = str(request.get('message') or f"{request.get('dataset', 'Dataset')} frame {request.get('frame', '?')} needs your review. Processing is paused.")
        # Direct audio also works when a notification banner is suppressed.
        # macOS volume, Focus, notification and lock-screen policies still apply.
        self._notification_process('/usr/bin/afplay', ['/System/Library/Sounds/Glass.aiff'], audio=True)
        script = ('on run argv\n'
                  'display notification (item 1 of argv) with title (item 2 of argv)\n'
                  'end run')
        self._notification_process('/usr/bin/osascript', ['-e', script, message, title])

    def _notification_process(self, program, arguments, *, audio=False):
        process = QtCore.QProcess(self)
        self._notifications.append(process)
        def done(*_):
            if sip.isdeleted(process) or sip.isdeleted(self):
                return
            if process.exitCode() != 0 or process.error() == QtCore.QProcess.FailedToStart:
                if audio:
                    QtWidgets.QApplication.beep()
                self.log_line.emit("Sound was unavailable; check macOS sound settings." if audio else
                                   "macOS notification was unavailable; the alert remains visible in Studio.")
            if process in self._notifications:
                self._notifications.remove(process)
            process.deleteLater()
        process.finished.connect(done)
        process.errorOccurred.connect(lambda error: done() if error == QtCore.QProcess.FailedToStart else None)
        process.start(program, arguments)
