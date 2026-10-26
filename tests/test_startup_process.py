"""Startup presentation has no authority over data or editor initialization."""
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

from celluniverse_napari_app import startup_process as module


class CapturedInput(io.StringIO):
    def close(self):
        self.messages = [json.loads(line) for line in self.getvalue().splitlines()]
        super().close()


def test_progress_cannot_regress_or_finish_before_main_window_ready():
    stream = CapturedInput()
    child = SimpleNamespace(stdin=stream, poll=lambda: None, wait=Mock(), terminate=Mock())
    with patch.object(module.subprocess, "Popen", return_value=child), \
         patch.object(module.atexit, "register"), patch.object(module.atexit, "unregister"), \
         patch.object(module.threading, "Thread"):
        presentation = module.StartupProcess()
        presentation.set_progress(48, "Preparing editor")
        presentation.set_progress(28, "Earlier stage")
        presentation.set_progress(100, "Almost ready")
        presentation.complete()
        presentation.set_progress(1, "Too late")
    assert [item["progress"] for item in stream.messages if "progress" in item] == [0, 48, 48, 99]
    assert stream.messages[-1] == {"complete": True}
    assert stream.closed
    child.terminate.assert_not_called()


def test_helper_failure_does_not_abort_editor_startup():
    with patch.object(module.subprocess, "Popen", side_effect=OSError("helper unavailable")), \
         patch.object(module.StartupProcess, "_report") as report:
        presentation = module.StartupProcess()
        presentation.set_progress(94, "Ready")
        presentation.complete()
        presentation.abort()
    report.assert_called_once()


def test_startup_failure_closes_only_its_owned_helper():
    stream = CapturedInput()
    child = SimpleNamespace(stdin=stream, poll=lambda: None, terminate=Mock())
    with patch.object(module.subprocess, "Popen", return_value=child), \
         patch.object(module.atexit, "register"), patch.object(module.atexit, "unregister"):
        presentation = module.StartupProcess()
        presentation.abort()
    assert stream.messages[-1] == {"abort": True}
    assert stream.closed
    child.terminate.assert_called_once()


def test_source_local_and_standalone_use_same_renderer(tmp_path):
    with patch.object(sys, "frozen", False, create=True), \
         patch.dict(os.environ, {"CELL_GENESIS_APP_CONTENTS": ""}):
        command, environment = module.startup_command(style="minimal", theme="light")
        assert command[1:4] == ["-B", "-m", "celluniverse_napari_app.startup_splash"]
        assert command[-4:] == ["--style", "minimal", "--theme", "light"]
        assert str(Path(module.__file__).resolve().parents[1]) in environment["PYTHONPATH"].split(os.pathsep)
        resources = tmp_path / "Contents/Resources"
        resources.mkdir(parents=True)
        (resources / "local_launcher.py").touch()
        os.environ["CELL_GENESIS_APP_CONTENTS"] = str(resources.parent)
        command, _ = module.startup_command(style="fancy", theme="dark")
        assert command[1:4] == ["-I", "-B", str(resources / "local_launcher.py")]
    with patch.object(sys, "frozen", True, create=True), \
         patch.object(sys, "executable", "/app/Contents/MacOS/Cell Genesis Studio"):
        command, _ = module.startup_command(style="fancy", theme="dark")
        assert Path(command[0]).stem == "CellGenesisWorker"
        assert command[1] == "--studio-startup-screen"


def test_both_packaged_entries_bypass_algorithm_initialization():
    root = Path(__file__).resolve().parents[1]
    renderer = SimpleNamespace(run_splash_process=Mock(return_value=0))
    for filename in ("launcher.py", "local_launcher.py"):
        spec = importlib.util.spec_from_file_location("test_splash_entry", root / "packaging" / filename)
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        with patch.dict(sys.modules, {"celluniverse_napari_app.startup_splash": renderer}), \
             patch.object(sys, "argv", [filename, "--studio-startup-screen", "--style", "minimal"]), \
             patch.object(sys, "path", list(sys.path)), \
             patch.dict(os.environ):
            guard = "configure" if filename == "local_launcher.py" else "algorithm_root"
            with patch.object(entry, guard, side_effect=AssertionError("Algorithms must stay unloaded")):
                assert entry.main() == 0
        renderer.run_splash_process.assert_called_with(["--style", "minimal"])
