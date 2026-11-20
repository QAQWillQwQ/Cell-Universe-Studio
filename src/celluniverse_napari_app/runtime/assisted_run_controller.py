"""Qt client for the independently versioned full algorithm engine.

The long running worker owns its checkpoints and survives closing the UI.  The
GUI only prepares a session, polls small status files, and submits explicit
human approvals. No algorithm or GT decisions are duplicated here.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from PyQt5 import QtCore, QtWidgets, sip

from . import paths
from .._locations import STUDIO_ROOT

ENGINE_SCRIPT = "scripts/assisted_pipeline.py"
ENGINE_PROFILE = "config/experimental/Cell_illuminate_ReviewedBoundaryRuns_20261119.2117.yaml"
EXPERIMENTS = Path("/Volumes/T9/🦠Cell Universe/🟣Output/1️⃣🧪Experiment🔬")


def discover_engine_root(engine_yaml: str = "") -> Path:
    candidates = []
    explicit = os.environ.get("CELL_GENESIS_PIPELINE_ROOT", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    if engine_yaml and not engine_yaml.startswith("celluniverse://"):
        p = Path(engine_yaml).expanduser().absolute()
        candidates.extend(parent for parent in p.parents if (parent / ENGINE_SCRIPT).is_file())
    candidates.extend((paths.cpp_root(), STUDIO_ROOT.parent / "C++", paths.LEGACY_PROJECT_ROOT / "C++"))
    for root in candidates:
        if (root / ENGINE_SCRIPT).is_file() and (root / "scripts/run_cell_universe_pipeline.py").is_file():
            return root.resolve()
    raise FileNotFoundError("The complete pipeline engine is unavailable. Choose its YAML from the CellUniverse C++ installation. The single frame G2 detector is a different engine.")


def default_engine_yaml() -> str:
    try:
        return str(discover_engine_root() / ENGINE_PROFILE)
    except FileNotFoundError:
        return ""


def default_output_root() -> str:
    # Never fall back to the laptop disk if the external volume is unavailable.
    return str(EXPERIMENTS / "studio_assisted_runs")


def _require_external(path: Path) -> None:
    if not Path("/Volumes/T9").is_mount():
        raise OSError("T9 is not mounted. Reconnect the external drive; no run will be saved on the system disk.")
    if not path.resolve().is_relative_to(EXPERIMENTS.resolve()):
        raise ValueError("Choose a session folder inside " + str(EXPERIMENTS))


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected an object in " + str(path))
    return value


class AssistedRunController(QtCore.QObject):
    status_changed = QtCore.pyqtSignal(dict)
    log_line = QtCore.pyqtSignal(str)
    review_required = QtCore.pyqtSignal(dict)
    finished = QtCore.pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.session_dir: Path | None = None
        self.request: dict = {}
        self._engine: Path | None = None
        self._python = sys.executable
        self._command: QtCore.QProcess | None = None
        self._worker: subprocess.Popen | None = None
        self._last_status = ""
        self._last_request = ""
        self._terminal = ""
        self._log_offset = 0
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.poll)
        self._notifications: list[QtCore.QProcess] = []

    def _error(self, exc) -> None:
        message = str(exc)
        self.log_line.emit(message)
        if self.session_dir is not None:
            try:
                saved = _read_json(self.session_dir / "status.json")
                if saved.get("state", saved.get("status")) == "needs_review":
                    self.status_changed.emit(dict(saved, message=message, error=message))
                    return
            except (OSError, ValueError):
                pass
        self.status_changed.emit({"state": "error", "stage": "controller", "message": message})

    def start(self, inputs: dict) -> None:
        try:
            if self._command is not None or (self._worker and self._worker.poll() is None):
                raise RuntimeError("This controller already has an active run.")
            if self.session_dir and (self.session_dir / "status.json").is_file():
                active = _read_json(self.session_dir / "status.json")
                if active.get("state", active.get("status")) in {"running", "preparing", "waiting"}:
                    raise RuntimeError("Pause the current session at a safe frame before starting another dataset.")
            config = dict(inputs, schema="cell_universe_assisted_v1")
            self._engine = discover_engine_root(str(config.get("engine_yaml", "")))
            if not config.get("engine_yaml"):
                config["engine_yaml"] = str(self._engine / ENGINE_PROFILE)
            output = Path(config["output_root"]).expanduser().absolute()
            _require_external(output)
            if (output / "status.json").exists() or (output / "session_config.json").exists():
                raise FileExistsError("Session already exists. Reopen it instead of starting a new run here.")
            output.mkdir(parents=True, exist_ok=True)
            config.setdefault("delivery_csv", str(output / "result.csv"))
            config.setdefault("studio_source", str(STUDIO_ROOT / "src"))
            if not config.get("reviewed_csv"):
                config.pop("reviewed_csv", None)
            self.session_dir = output
            self.request = {}
            self._last_request = self._last_status = self._terminal = ""
            self._log_offset = 0
            config_path = output / "studio_session_input.json"
            _write_json(config_path, config)  # JSON is also valid YAML.
            self.status_changed.emit({"state": "preparing", "stage": "freezing engine and inputs", "session_dir": str(output)})
            self._select_python(config["engine_yaml"])
            self._short_command(["prepare", "--config", str(config_path), "--cpp-root", str(self._engine)], self._prepared)
        except Exception as exc:
            self._error(exc)

    def _select_python(self, yaml_path: str) -> None:
        import yaml
        path = Path(yaml_path.replace("celluniverse://", str(self._engine) + "/", 1))
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        candidate = str(config.get("python") or sys.executable)
        if not Path(candidate).is_file():
            raise FileNotFoundError("The algorithm Python runtime is unavailable: " + candidate)
        self._python = candidate

    def _short_command(self, arguments: list[str], success) -> None:
        if self._command is not None:
            raise RuntimeError("Another session command is still running.")
        assert self._engine is not None
        process = QtCore.QProcess(self)
        self._command = process
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        chunks: list[str] = []

        def read():
            if sip.isdeleted(process) or sip.isdeleted(self):
                return
            chunk = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
            chunks.append(chunk)
            for line in chunk.splitlines():
                self.log_line.emit(line[:4000])

        def done(code, exit_status):
            if sip.isdeleted(process) or sip.isdeleted(self):
                return
            read()
            self._command = None
            process.deleteLater()
            if code != 0 or exit_status != QtCore.QProcess.NormalExit:
                self._error("Engine command failed: " + "".join(chunks)[-4000:])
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
        process.setWorkingDirectory(str(self._engine))
        process.start(self._python, ["-B", str(self._engine / ENGINE_SCRIPT), *arguments])

    def _prepared(self):
        assert self.session_dir is not None and self._engine is not None
        _write_json(self.session_dir / "studio_engine_binding.json", {
            "cpp_root": str(self._engine), "python": self._python,
            "created_unix": time.time(), "engine_kind": "incremental_full_mixed"})
        self._launch_worker()

    def _launch_worker(self):
        assert self.session_dir is not None and self._engine is not None
        _require_external(self.session_dir)
        # No shell; whitespace, apostrophes and Unicode paths stay single argv items.
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with (self.session_dir / "studio_worker.log").open("ab", buffering=0) as log:
            self._worker = subprocess.Popen([self._python, "-B", str(self._engine / ENGINE_SCRIPT),
                "run", "--session", str(self.session_dir)], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, cwd=str(self._engine), env=env,
                start_new_session=True, close_fds=True)
        self._terminal = ""
        self._timer.start()
        self.status_changed.emit({"state": "running", "stage": "starting worker", "session_dir": str(self.session_dir)})

    def load_run(self, directory):
        try:
            if self._command is not None or (self._worker and self._worker.poll() is None):
                raise RuntimeError("Wait for the current command or safe pause before opening another session.")
            session = Path(directory).expanduser().absolute()
            _require_external(session)
            binding = _read_json(session / "studio_engine_binding.json")
            self._engine = Path(binding["cpp_root"])
            self._python = binding["python"]
            if not (self._engine / ENGINE_SCRIPT).is_file():
                raise FileNotFoundError("This session's algorithm installation is unavailable.")
            self.session_dir = session
            self.request = {}
            self._last_status = self._last_request = self._terminal = ""
            self._log_offset = max(0, (session / "studio_worker.log").stat().st_size - 24000) if (session / "studio_worker.log").exists() else 0
            self._timer.start()
            self.poll()
        except Exception as exc:
            self._error(exc)

    def resume(self, corrected_csv=""):
        try:
            if self.session_dir is None:
                raise RuntimeError("Choose a saved session first.")
            status = _read_json(self.session_dir / "status.json")
            state = status.get("state", status.get("status"))
            if state == "needs_review":
                request = _read_json(self.session_dir / "request.json")
                if not self.request or any(request.get(key) != self.request.get(key) for key in ("request_id", "source_sha256")):
                    raise ValueError("The pending review changed. Reload it before submitting this correction.")
                path = Path(corrected_csv).expanduser()
                if not path.is_file():
                    raise ValueError("Save a corrected review CSV before confirming this frame.")
                self._short_command(["approve", "--session", str(self.session_dir),
                    "--request-id", str(request["request_id"]), "--source-sha256", str(request["source_sha256"]),
                    "--csv", str(path.absolute())], self._launch_worker)
            elif state in {"paused", "prepared", "ready", "failed"}:
                self._launch_worker()
            else:
                raise ValueError("This session is not waiting to resume.")
        except Exception as exc:
            self._error(exc)

    def pause(self):
        try:
            if self.session_dir is None:
                raise RuntimeError("There is no active session.")
            self._short_command(["pause", "--session", str(self.session_dir)], self.poll)
        except Exception as exc:
            self._error(exc)

    def poll(self):
        if self.session_dir is None:
            return
        try:
            status = _read_json(self.session_dir / "status.json")
            status.setdefault("state", status.get("status", "unknown"))
            status.setdefault("session_dir", str(self.session_dir))
            encoded = json.dumps(status, sort_keys=True)
            if encoded != self._last_status:
                self._last_status = encoded
                self.status_changed.emit(status)
            logfile = self.session_dir / "studio_worker.log"
            if logfile.is_file():
                with logfile.open("rb") as handle:
                    handle.seek(self._log_offset)
                    data = handle.read(24000)
                    self._log_offset = handle.tell()
                if data:
                    self.log_line.emit(data.decode("utf-8", errors="replace"))
            if status["state"] == "needs_review":
                request = _read_json(self.session_dir / "request.json")
                request.setdefault("session_dir", str(self.session_dir))
                if request.get("request_id") != self._last_request:
                    self.request = request
                    self._last_request = str(request["request_id"])
                    self.review_required.emit(request)
                    self._notify(request)
            else:
                self.request = {}
            if status["state"] in {"completed", "failed", "paused"} and encoded != self._terminal:
                self._terminal = encoded
                self.finished.emit(status)
            if self._worker and self._worker.poll() is not None:
                code = self._worker.returncode
                self._worker = None
                if code not in {0, 42} and status["state"] not in {"failed", "needs_review"}:
                    self._error(f"Algorithm worker exited ({code}). Saved checkpoints remain in {self.session_dir}.")
        except (OSError, ValueError, KeyError) as exc:
            # An unplugged volume or partial write is never interpreted as success.
            self.log_line.emit("Cannot read session status; retrying: " + str(exc))

    def _notify(self, request: dict):
        # Beep remains useful when the OS suppresses notification banners.
        QtWidgets.QApplication.beep()
        if sys.platform != "darwin":
            return
        title = "Cell Universe Studio"
        message = f"{request.get('dataset', 'Dataset')} frame {request.get('frame', '?')} needs your review. Processing is paused."
        script = ('on run argv\n'
                  'display notification (item 1 of argv) with title (item 2 of argv) sound name "Glass"\n'
                  'end run')
        process = QtCore.QProcess(self)
        self._notifications.append(process)
        def done(*_):
            if sip.isdeleted(process) or sip.isdeleted(self):
                return
            if process.exitCode() != 0:
                self.log_line.emit("macOS notification was unavailable; review alert remains visible in Studio.")
            if process in self._notifications:
                self._notifications.remove(process)
            process.deleteLater()
        process.finished.connect(done)
        process.errorOccurred.connect(lambda error: done() if error == QtCore.QProcess.FailedToStart else None)
        process.start("/usr/bin/osascript", ["-e", script, message, title])
