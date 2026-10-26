"""Keep startup artwork responsive while the editor imports on its GUI thread.

The helper owns only its presentation window. A short stdin protocol reports
completed startup milestones; EOF also closes it if the editor crashes.
"""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import threading


def startup_command(*, style: str, theme: str) -> tuple[list[str], dict[str, str]]:
    """Use the same renderer in source, local and frozen applications."""
    style = "minimal" if str(style).strip().lower() == "minimal" else "fancy"
    theme = str(theme).strip().lower()
    if theme not in {"dark", "light", "system"}:
        theme = "system"
    arguments = ["--studio-startup-screen", "--style", style, "--theme", theme]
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
    source = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = os.pathsep.join(
        item for item in (source, environment.get("PYTHONPATH", "")) if item
    )
    return [sys.executable, "-B", "-m", "celluniverse_napari_app.startup_clear_glass", *arguments], environment


class StartupProcess:
    """Best-effort artwork: its failure must never block the scientific editor."""

    def __init__(self, *, style="fancy", theme="system"):
        self.process = None
        self.value = 0
        self.finished = False
        self._registered = False
        command, environment = startup_command(style=style, theme=theme)
        try:
            options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                text=True, encoding="utf-8", bufsize=1, env=environment,
                close_fds=True, **options,
            )
            atexit.register(self.abort)
            self._registered = True
            self.set_progress(0, "Starting Studio")
        except (OSError, ValueError) as error:
            self._report("Could not open startup artwork", error)

    @staticmethod
    def _report(message, error):
        if sys.stderr is not None:
            print(f"[startup] {message}: {error}", file=sys.stderr, flush=True)

    def _send(self, message):
        process = self.process
        if process is None or process.stdin is None or process.stdin.closed or process.poll() is not None:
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
        # Only complete() may display 100, after the real window is ready.
        self.value = max(self.value, min(99, max(0, int(value))))
        self._send({"progress": self.value, "stage": str(stage)})

    def _close_input(self):
        if self.process is not None and self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except (OSError, ValueError):
                pass

    def complete(self):
        if self.finished:
            return
        self.finished = True
        self.value = 100
        self._send({"complete": True})
        self._close_input()
        if self.process is not None:
            # Reap asynchronously; the helper shows its completed state briefly.
            threading.Thread(target=self._reap, daemon=True, name="studio-startup-reaper").start()

    def _reap(self):
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.abort()

    def abort(self):
        """Close only the presentation helper, never any Studio editor process."""
        self.finished = True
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
