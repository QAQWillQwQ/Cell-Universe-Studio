"""Startup presentation has no authority over data or editor initialization."""
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from celluniverse_napari_app.startup import startup_process as module


@pytest.fixture(autouse=True)
def isolated_startup_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "_diagnostic_directory", lambda: tmp_path)
    # Unit tests control subprocess exits explicitly, without racing a mock
    # wait() against progress writes or writing any real user runtime logs.
    monkeypatch.setattr(module.threading, "Thread", Mock())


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
        assert command[1:4] == ["-B", "-m", "celluniverse_napari_app.startup_entry"]
        assert command[-4:] == ["--style", "minimal", "--theme", "light"]
        assert str(module.SOURCE_ROOT) in environment["PYTHONPATH"].split(os.pathsep)
        resources = tmp_path / "Contents/Resources"
        resources.mkdir(parents=True)
        (resources / "local_launcher.py").touch()
        os.environ["CELL_GENESIS_APP_CONTENTS"] = str(resources.parent)
        command, _ = module.startup_command(style="fancy", theme="dark", design="scan")
        assert command[command.index("--design") + 1] == "scan"
        assert command[1:4] == ["-I", "-B", str(resources / "local_launcher.py")]
    with patch.object(sys, "frozen", True, create=True), \
         patch.object(sys, "executable", "/app/Contents/MacOS/Cell Genesis Studio"):
        command, _ = module.startup_command(style="fancy", theme="dark", design="scan")
        assert command[command.index("--design") + 1] == "scan"
        assert Path(command[0]).stem == "CellGenesisWorker"
        assert command[1] == "--studio-startup-screen"


def test_both_packaged_entries_bypass_algorithm_initialization():
    root = Path(__file__).resolve().parents[1]
    renderer = SimpleNamespace(run_splash_process=Mock(return_value=0))
    for filename in ("launcher.py", "local_launcher.py"):
        spec = importlib.util.spec_from_file_location("test_splash_entry", root / "packaging" / filename)
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        with patch.dict(sys.modules, {"celluniverse_napari_app.startup.startup_entry": renderer}), \
             patch.object(sys, "argv", [filename, "--studio-startup-screen", "--style", "minimal"]), \
             patch.object(sys, "path", list(sys.path)), \
             patch.dict(os.environ):
            guard = "configure" if filename == "local_launcher.py" else "algorithm_root"
            with patch.object(entry, guard, side_effect=AssertionError("Algorithms must stay unloaded")):
                assert entry.main() == 0
                if filename == "local_launcher.py":
                    assert os.environ["CELL_GENESIS_APP_CONTENTS"] == str(Path(entry.__file__).resolve().parent.parent)
                else:
                    with patch.object(sys, "frozen", True, create=True), patch.object(sys, "platform", "darwin"), \
                         patch.object(sys, "executable", "/Preview.app/Contents/MacOS/CellGenesisWorker"):
                        assert entry.main() == 0
                        assert os.environ["CELL_GENESIS_APP_CONTENTS"] == "/Preview.app/Contents"
        renderer.run_splash_process.assert_called_with(["--style", "minimal"])


def test_mac_splash_is_background_only_without_changing_editor_environment(tmp_path):
    key = "QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM"
    resources = tmp_path / "Contents/Resources"
    resources.mkdir(parents=True)
    (resources / "local_launcher.py").touch()
    with patch.object(sys, "platform", "darwin"), patch.dict(os.environ):
        os.environ.pop(key, None)
        for frozen, contents in ((False, ""), (False, str(resources.parent)), (True, "")):
            with patch.object(sys, "frozen", frozen, create=True), \
                 patch.dict(os.environ, {"CELL_GENESIS_APP_CONTENTS": contents}):
                _, child_env = module.startup_command(style="fancy", theme="dark")
                assert child_env[key] == "1"
                assert key not in os.environ  # Main Studio keeps its normal Dock entry.


@pytest.mark.parametrize("renderer_name", ["startup_clear_glass", "startup_growing_glass"])
def test_direct_helper_sets_dock_policy_before_creating_qapplication(renderer_name):
    renderer = importlib.import_module("celluniverse_napari_app.startup." + renderer_name)
    key = "QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM"

    def create_application(*args):
        assert os.environ[key] == "1"
        raise RuntimeError("stop before creating a test window")

    with patch.object(sys, "platform", "darwin"), patch.dict(os.environ), \
         patch.object(renderer.QtWidgets, "QApplication") as application:
        os.environ.pop(key, None)
        application.instance.return_value = None
        application.side_effect = create_application
        with pytest.raises(RuntimeError, match="stop before creating a test window"):
            renderer.run_splash_process(["--style", "minimal"])


@pytest.mark.parametrize("renderer_name", ["startup_clear_glass", "startup_growing_glass"])
def test_accessory_policy_precedes_window_and_presentation_follows_show(renderer_name):
    renderer = importlib.import_module("celluniverse_napari_app.startup." + renderer_name)
    calls = []
    app = Mock()
    app.exec_.return_value = 0
    app.screens.return_value = []
    app.platformName.return_value = "offscreen"
    splash = Mock(asset_error=None, style="fancy")
    splash.isVisible.return_value = True
    splash.show.side_effect = lambda: calls.append("show")

    def configure(application):
        assert application is app
        calls.append("accessory")
        return lambda widget: calls.append("present")

    with patch.object(renderer.QtWidgets.QApplication, "instance", return_value=app), \
         patch.object(renderer, "_mac_accessory_application", side_effect=configure), \
         patch.object(renderer, "StartupSplash", return_value=splash), \
         patch.object(renderer.threading, "Thread"), patch.object(renderer.QtCore, "QTimer"):
        assert renderer.run_splash_process([]) == 0
    assert calls == ["accessory", "show", "present"]
    splash.closed.connect.assert_called_once_with(app.quit)


def test_accessory_policy_does_not_call_appkit_on_other_platforms():
    from celluniverse_napari_app.startup import startup_clear_glass as renderer
    with patch.object(sys, "platform", "darwin"), patch.object(renderer.ctypes, "CDLL") as load:
        assert renderer._mac_accessory_application(Mock(platformName=lambda: "offscreen")) is None
        load.assert_not_called()


def test_early_exit_and_native_stderr_are_persisted(tmp_path):
    stream = CapturedInput()
    child = SimpleNamespace(stdin=stream, pid=423, poll=lambda: None,
                            wait=lambda: 7, terminate=Mock())

    def spawn(*args, **kwargs):
        log = kwargs["stderr"]
        assert log is not None
        log.write("Native startup failed before showing a window\n")
        log.flush()
        return child

    with patch.object(module.subprocess, "Popen", side_effect=spawn), \
         patch.object(module.atexit, "register"), patch.object(module.StartupProcess, "_report"):
        presentation = module.StartupProcess()
        presentation._watch_exit()
        presentation._record_exit(7)  # Several progress calls must not duplicate it.
    text = presentation.diagnostic_path.read_text()
    assert "Native startup failed before showing a window" in text
    records = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    assert records[0]["event"] == "launch_requested"
    assert "command" in records[0] and "platform" in records[0]
    assert records[1] == {"event": "helper_started", "pid": 423}
    assert records[-1] == {"event": "helper_exited", "pid": 423,
                           "exitcode": 7, "expected": "running", "premature": True}
    assert sum(record["event"] == "helper_exited" for record in records) == 1


def test_log_failure_does_not_prevent_startup(tmp_path):
    stream = CapturedInput()
    child = SimpleNamespace(stdin=stream, pid=424, poll=lambda: None, terminate=Mock())
    with patch.object(module, "_diagnostic_directory", side_effect=OSError("read only")), \
         patch.object(module.subprocess, "Popen", return_value=child) as spawn, \
         patch.object(module.atexit, "register"), patch.object(module.StartupProcess, "_report"):
        presentation = module.StartupProcess()
    assert spawn.call_args.kwargs["stderr"] is None
    assert presentation.process is child


@pytest.mark.parametrize("argument,environment,expected", [
    ([], "", "floating"),
    ([], "unknown", "floating"),
    ([], "liquid", "liquid"),
    (["--design", "liquid"], "growing", "liquid"),
    (["--design", "growing"], "liquid", "growing"),
    (["--design", "scan"], "", "scan"),
    (["--design", "classic"], "", "classic"),
    (["--design", "minimal"], "", "minimal"),
])
def test_dispatcher_preserves_old_design_and_explicit_choice(argument, environment, expected):
    from celluniverse_napari_app.startup import startup_entry
    modules = {
        "floating": "startup_floating_glass", "growing": "startup_growing_glass",
        "liquid": "startup_clear_glass", "scan": "startup_scan_glass",
        "classic": "startup_splash", "minimal": "startup_clear_glass",
    }
    renderers = {name: SimpleNamespace(run_splash_process=Mock(return_value=17))
                 for name in set(modules.values())}
    arguments = ["--style", "fancy", "--theme", "dark"]
    with patch.dict(os.environ, {"CELL_GENESIS_STARTUP_DESIGN": environment}), \
         patch.dict(sys.modules, {"celluniverse_napari_app.startup." + name: renderer
                                  for name, renderer in renderers.items()}):
        assert startup_entry.run_splash_process(argument + arguments) == 17
    if expected == "minimal":
        arguments.extend(["--style", "minimal"])
    for name, renderer in renderers.items():
        if name == modules[expected]:
            renderer.run_splash_process.assert_called_once_with(arguments)
        else:
            renderer.run_splash_process.assert_not_called()


@pytest.mark.parametrize("choice,helper_style", [(None, "fancy"), ("scan", "fancy"), ("minimal", "minimal")])
def test_minimal_editor_starts_selected_animation(choice, helper_style, tmp_path, monkeypatch):
    from PyQt5 import QtCore
    from celluniverse_napari_app.app import bootstrap
    from celluniverse_napari_app.startup.startup_entry import DESIGN_SETTING
    from celluniverse_napari_app.ui.visual_style import VISUAL_STYLE_SETTING

    monkeypatch.delenv("CELL_GENESIS_STARTUP_DESIGN", raising=False)
    settings = QtCore.QSettings(str(tmp_path / "preferences.ini"), QtCore.QSettings.IniFormat)
    settings.setValue(VISUAL_STYLE_SETTING, "minimal")
    settings.setValue("appearance/mode", "dark")
    if choice is not None:
        settings.setValue(DESIGN_SETTING, choice)

    with patch.object(bootstrap, "_configure_hardware_opengl"), \
         patch.object(bootstrap, "configure_application"), \
         patch.object(bootstrap.QtWidgets.QApplication, "instance", return_value=Mock()), \
         patch.object(bootstrap.QtCore, "QSettings", return_value=settings), \
         patch("celluniverse_napari_app.runtime.runtime_diagnostics.install_runtime_diagnostics"), \
         patch("celluniverse_napari_app.runtime.runtime_diagnostics.record_event"), \
         patch("celluniverse_napari_app.ui.visual_style.apply_visual_style") as apply_style, \
         patch.object(module, "StartupProcess", side_effect=RuntimeError("end of probe")) as launch:
        with pytest.raises(RuntimeError, match="end of probe"):
            bootstrap.run_app()
    assert apply_style.call_args.args[1] == "minimal"
    launch.assert_called_once_with(style=helper_style, theme="dark", design=choice or "floating")


@pytest.mark.parametrize("design,minimum_wait", [("floating", 10), ("classic", 5)])
def test_reaper_allows_the_full_selected_animation(design, minimum_wait):
    child = Mock(stdin=CapturedInput(), poll=lambda: None)
    with patch.object(module.subprocess, "Popen", return_value=child), \
         patch.object(module.atexit, "register"):
        splash = module.StartupProcess(design=design)
        splash._reap()
        assert child.wait.call_args.kwargs["timeout"] >= minimum_wait
        child.terminate.assert_not_called()


@pytest.mark.parametrize("outcome", ["complete", "crash", "timeout", "missing", "quit", "classic", "workspace"])
def test_ready_editor_and_recovery_follow_the_floating_helper(outcome, tmp_path):
    from PyQt5 import QtCore, QtWidgets
    from celluniverse_napari_app.app.bootstrap import _present_ready_editor

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # A local quit signal exercises shutdown without quitting the test runner.
    class Lifecycle(QtCore.QObject):
        aboutToQuit = QtCore.pyqtSignal()

    class Window(QtWidgets.QWidget):
        def _existing_initializer(self):
            return SimpleNamespace(_initializer_recovery_path=lambda: tmp_path / "draft")

        def open_page(self, key):
            events.append((key, self.isVisible()))

    (tmp_path / "draft").touch()
    events = []
    window = Window()
    lifecycle = Lifecycle()
    child = Mock(stdin=CapturedInput(), returncode=None)
    child.poll.side_effect = lambda: child.returncode
    design = "classic" if outcome == "classic" else "floating"
    with patch.object(module.subprocess, "Popen", return_value=child), \
         patch.object(module.atexit, "register"), patch.object(module.StartupProcess, "_report"):
        splash = module.StartupProcess(design=design)
    if outcome == "missing":
        splash.process = None

    _present_ready_editor(lifecycle, window, None if outcome == "workspace" else splash, design)
    if outcome in {"missing", "classic", "workspace"}:
        assert window.isVisible()
    else:
        assert splash.finished and not window.isVisible() and events == []
        if outcome == "timeout":
            child.wait.side_effect = module.subprocess.TimeoutExpired("startup", splash._completion_timeout)
            splash._reap()
            child.terminate.assert_called_once()
        elif outcome == "quit":
            lifecycle.aboutToQuit.emit()
        else:
            child.returncode = 0 if outcome == "complete" else 7
    # Let the real GUI timer deliver the exit and the deferred recovery action.
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(100, loop.quit)
    loop.exec_()
    if outcome == "quit":
        assert not window.isVisible() and events == []
    else:
        assert window.isVisible() and events == [("initializer", True)]
    window.close()
