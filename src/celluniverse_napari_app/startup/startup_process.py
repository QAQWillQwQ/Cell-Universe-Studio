"""Keep startup artwork responsive while the editor imports on its GUI thread.

The helper owns only its presentation window. A short stdin protocol reports
completed startup milestones; EOF also closes it if the editor crashes.
"""
from __future__ import annotations

from .._locations import SOURCE_ROOT
from .startup_entry import selected_design

import atexit
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def startup_command(*, style: str, theme: str, design: str | None = None) -> tuple[list[str], dict[str, str]]:
    """Use the same renderer in source, local and frozen applications."""
    style = "minimal" if str(style).strip().lower() == "minimal" else "fancy"
    theme = str(theme).strip().lower()
    if theme not in {"dark", "light", "system"}:
        theme = "system"
    arguments = ["--studio-startup-screen", "--design", selected_design(design), "--style", style, "--theme", theme]
    environment = os.environ.copy()
    environment["QT_API"] = "pyqt5"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    if sys.platform == "darwin":
        # Only the animation child stays out of Dock. Never set this in the
        # editor's environment or mark the main application as LSUIElement.
        environment["QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM"] = "1"
    if getattr(sys, "frozen", False):
        worker = Path(sys.executable).with_name(
            "CellGenesisWorker.exe" if os.name == "nt" else "CellGenesisWorker"
        )
        return [str(worker), *arguments], environment
    contents = os.environ.get("CELL_GENESIS_APP_CONTENTS", "")
    local = Path(contents) / "Resources/local_launcher.py" if contents else None
    if local is not None and local.is_file():
        return [sys.executable, "-I", "-B", str(local), *arguments], environment
    source = str(SOURCE_ROOT)
    environment["PYTHONPATH"] = os.pathsep.join(
        item for item in (source, environment.get("PYTHONPATH", "")) if item
    )
    return [sys.executable, "-B", "-m", "celluniverse_napari_app.startup_entry", *arguments], environment


def _diagnostic_directory():
    from ..runtime.runtime_diagnostics import log_directory
    return log_directory()


class StartupProcess:
    """Best-effort artwork: its failure must never block the scientific editor."""

    def __init__(self, *, style="fancy", theme="system", design=None):
        self._started = time.monotonic()
        self.process = None
        self.value = 0
        self.finished = False
        self._registered = False
        self._exit_recorded = False
        # Floating letters play a complete ten second CSS cycle after launch.
        self._completion_timeout = 14 if selected_design(design) == "floating" else 5
        self._exit_lock = threading.Lock()
        self._expected_exit = "running"
        self.diagnostic_path = None
        command, environment = startup_command(style=style, theme=theme, design=design)
        diagnostic_stream = self._open_diagnostic(command)
        try:
            options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=diagnostic_stream, text=True, encoding="utf-8", bufsize=1, env=environment,
                close_fds=True, **options,
            )
            self._record("helper_started", pid=getattr(self.process, "pid", None))
            threading.Thread(target=self._watch_exit, daemon=True,
                             name="studio-startup-diagnostics").start()
            atexit.register(self.abort)
            self._registered = True
            self.set_progress(0, "Starting Studio")
        except (OSError, ValueError) as error:
            self._record("launch_failed", error=repr(error))
            self._report("Could not open startup artwork", error)
        finally:
            if diagnostic_stream is not None:
                diagnostic_stream.close()  # Child keeps its inherited descriptor.

    def _open_diagnostic(self, command):
        try:
            folder = _diagnostic_directory()
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
            path = folder / f"studio_startup_{stamp}_{os.getpid()}.log"
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
            stream = os.fdopen(descriptor, "w", encoding="utf-8", buffering=1)
            self.diagnostic_path = path
            stream.write(json.dumps({"event": "launch_requested", "command": command,
                "platform": sys.platform, "parent_pid": os.getpid()}, ensure_ascii=False) + "\n")
            stream.flush()
            return stream
        except Exception as error:
            self._report("Startup diagnostic file unavailable", error)
            return None

    def _record(self, event, **context):
        # Recording is best effort; a full/read-only log folder must never
        # prevent the editor or its startup window from opening.
        try:
            if self.diagnostic_path is not None:
                with self.diagnostic_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"event": event, **context}, ensure_ascii=False) + "\n")
            from ..runtime.runtime_diagnostics import record_event
            record_event("startup_" + event, diagnostic_path=str(self.diagnostic_path or ""), **context)
        except Exception:
            pass

    def _record_exit(self, code):
        with self._exit_lock:
            if self._exit_recorded:
                return
            self._exit_recorded = True
        self._record("helper_exited", pid=getattr(self.process, "pid", None),
                     exitcode=code, expected=self._expected_exit,
                     premature=self._expected_exit == "running")
        if self._expected_exit == "running" or code not in (0, None):
            self._report("Startup artwork exited", f"code={code}; diagnostics={self.diagnostic_path}")

    def _watch_exit(self):
        try:
            self._record_exit(self.process.wait())
        except Exception as error:
            self._record("exit_monitor_failed", error=repr(error))

    @staticmethod
    def _report(message, error):
        if sys.stderr is not None:
            print(f"[startup] {message}: {error}", file=sys.stderr, flush=True)

    def _send(self, message):
        process = self.process
        if process is None:
            return False
        code = process.poll()
        if code is not None:
            self._record_exit(code)
            return False
        if process.stdin is None or process.stdin.closed:
            return False
        try:
            process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            process.stdin.flush()
            return True
        except (OSError, ValueError) as error:
            self._report("Startup artwork stopped", error)
            return False

    def set_progress(self, value, stage):
        if self.finished:
            return
        # Only complete() marks startup ready. The decorative lettering may
        # finish earlier and remain visible while the editor awaits permission.
        self.value = max(self.value, min(99, max(0, int(value))))
        self._record("progress_sent", value=self.value, seconds=time.monotonic() - self._started)
        self._send({"progress": self.value, "stage": str(stage)})

    def _close_input(self):
        if self.process is not None and self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except (OSError, ValueError):
                pass

    @property
    def awaiting_exit(self) -> bool:
        return self._expected_exit == "complete" and self.process is not None and self.process.poll() is None

    def complete(self) -> bool:
        if self.finished:
            return False
        self.finished = True
        self.value = 100
        self._expected_exit = "complete"
        self._record("completion_requested", seconds=time.monotonic() - self._started)
        delivered = self._send({"complete": True})
        self._close_input()
        if self.process is not None:
            # Reap asynchronously; the helper shows its completed state briefly.
            threading.Thread(target=self._reap, daemon=True, name="studio-startup-reaper").start()
        return delivered

    def _reap(self):
        try:
            self.process.wait(timeout=self._completion_timeout)
        except subprocess.TimeoutExpired:
            self._record("completion_timeout", seconds=time.monotonic() - self._started)
            self.abort()

    def abort(self):
        """Close only the presentation helper, never any Studio editor process."""
        self.finished = True
        self._expected_exit = "abort"
        self._send({"abort": True})
        self._close_input()
        process = self.process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        if self._registered:
            atexit.unregister(self.abort)
            self._registered = False
