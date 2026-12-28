"""Frozen entry point; algorithm workers reuse the bundled Python runtime."""
from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import runpy
import sys
from contextlib import contextmanager


def bundle_roots() -> tuple[Path, ...]:
    """Code and data may be peers after PyInstaller's macOS relocation."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])).resolve()
    if sys.platform == "darwin" and base.name == "Frameworks" and base.parent.name == "Contents":
        return (base, (base.parent / "Resources").resolve())
    return (base,)


def _in_bundle(path: Path) -> bool:
    resolved = path.resolve()
    return any(resolved.is_relative_to(base) for base in bundle_roots())


def configure_frozen_environment(root: Path) -> None:
    """Never inherit a developer interpreter or an alternate algorithm in a release.

    User data, output, diagnostics and recovery locations are intentionally kept.
    PyInstaller's own Qt plugin paths are kept only when they stay in this bundle.
    """
    if not getattr(sys, "frozen", False):
        return
    for variable in (
        "CELL_GENESIS_APP_CONTENTS", "CELL_GENESIS_LOCAL_LAUNCHER", "CELL_GENESIS_PIPELINE_ROOT", "CELL_GENESIS_CELL_LUMEN_BINARY",
        "CELL_GENESIS_CELL_LUMEN_DEFAULT_CONFIG", "CELL_GENESIS_CELL_LUMEN_FALLBACK_CONFIG",
        "CELL_GENESIS_CELL_LUMEN_INITIAL_PRIOR", "CELLUNIVERSE_CPP_ROOT",
        "CELL_GENESIS_AUTO_CONFIG", "PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE",
        "PYTHONUSERBASE", "PYTHONSTARTUP", "PYTHONEXECUTABLE", "VIRTUAL_ENV",
        "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "IMAGEIO_FFMPEG_EXE",
    ):
        os.environ.pop(variable, None)
    for variable in tuple(os.environ):
        if variable.startswith("CELL_GENESIS_FINE_TOPOLOGY_") and variable.endswith("_SCRIPT"):
            os.environ.pop(variable, None)
    for variable in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QML2_IMPORT_PATH"):
        candidates = os.environ.get(variable, "").split(os.pathsep)
        retained = [value for value in candidates if value and _in_bundle(Path(value))]
        if retained:
            os.environ[variable] = os.pathsep.join(retained)
        else:
            os.environ.pop(variable, None)
    # qtpy must not select an unrelated PySide installation from the shell.
    os.environ["QT_API"] = "pyqt5"
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["CELL_GENESIS_CPP_ROOT"] = str(root)
    worker = Path(sys.executable).with_name("CellGenesisWorker" + (".exe" if os.name == "nt" else ""))
    if not worker.is_file():
        raise RuntimeError("Bundled algorithm worker is missing")
    os.environ["CELL_GENESIS_ML_PYTHON"] = str(worker)
    os.environ["CELL_GENESIS_FINE_TOPOLOGY_PYTHON"] = str(worker)
    os.environ["CELL_GENESIS_FROZEN_WORKER"] = "1"
    # movie_pipeline also supports a development PATH encoder. Explicitly bind
    # the shipped encoder here so another computer's PATH cannot change it.
    import imageio_ffmpeg
    encoder = Path(imageio_ffmpeg.get_ffmpeg_exe())
    if not encoder.is_file() or not _in_bundle(encoder):
        raise RuntimeError("Bundled FFmpeg encoder is missing; external encoders are not used")
    os.environ["IMAGEIO_FFMPEG_EXE"] = str(encoder)
    if sys.platform == "darwin":
        contents = Path(sys.executable).parent.parent
        if not (contents / "Frameworks/libCellGenesisGlass.dylib").is_file():
            raise RuntimeError("Mac UI bridge is missing; both build modes require the same UI features")
        os.environ["CELL_GENESIS_APP_CONTENTS"] = str(contents)


def algorithm_root() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base / "algorithms" / "CellLumen"


def _monitor_script(script: Path) -> bool:
    """Accept the shipped scripts and exact session copies used by the checkpoint protocol."""
    for base in bundle_roots():
        shipped = (base / "algorithms/FullPipeline/engine/scripts").resolve()
        if script.is_relative_to(shipped):
            return True
        session = os.environ.get("CELLUNIVERSE_STUDIO_SESSION_DIR")
        if not session or not shipped.is_dir():
            continue
        # Transition folders link to this single, immutable computation snapshot.
        # Load the layout helper from the shipped engine. Importing Studio here
        # would bind the exporter to frozen modules before its source is set up.
        layout = runpy.run_path(str(shipped / "assisted_run_layout.py"))
        snapshot = (layout["run_path"](Path(session).resolve(), "engine") /
                    "source_snapshot/C++/scripts").resolve()
        if not script.is_relative_to(snapshot):
            continue
        expected = {item.relative_to(shipped): item for item in shipped.rglob("*.py")}
        entries = list(snapshot.rglob("*"))
        if any(item.is_symlink() for item in entries):
            raise ValueError("Linked modules are not accepted in a standalone checkpoint.")
        actual = {item.relative_to(snapshot): item for item in entries if item.is_file()
                  and not item.name.startswith("._")}
        if actual.keys() != expected.keys() or any(
                path.read_bytes() != expected[name].read_bytes()
                for name, path in actual.items()):
            raise ValueError("The checkpoint scripts do not match this Studio release.")
        return True
    return False


def run_worker(arguments: list[str], root: Path) -> int:
    args = list(arguments)
    if args and args[0] == "--studio-python":
        args.pop(0)
    # Frozen historical backends call pythonPath -E -B script.py. Accept these
    # interpreter flags, but never expose arbitrary -c or -m code execution.
    while args and args[0] in {"-E", "-B", "-u", "-s"}:
        args.pop(0)
    if not args or args[0].startswith("-"):
        raise ValueError("A bundled algorithm script is required")
    script = Path(args.pop(0)).resolve(strict=True)
    monitored = False
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS") and script.suffix == ".py":
        monitored = _monitor_script(script)
    if monitored:
        # The export stage verifies the installed reader's source and its hash.
        # Select it before any Studio import can cache the frozen PYZ package.
        sys.path.insert(0, str((Path(sys._MEIPASS) / "pipeline_studio_source").resolve()))
    else:
        from celluniverse_napari_app.runtime.paths import algorithm_resource_roots
        if script.suffix != ".py" or not any(script.is_relative_to(allowed) for allowed in algorithm_resource_roots(root)):
            raise ValueError("Algorithm workers can only run bundled Python scripts")
    if monitored and sys.platform == "darwin":
        # Only a Monitor subprocess needs the bundled /usr/bin/env python3 adapter.
        folder = str(Path(sys.executable).parent)
        search = os.environ.get("PATH", os.defpath).split(os.pathsep)
        os.environ["PATH"] = os.pathsep.join([folder, *(p for p in search if p != folder)])
    if getattr(sys, "frozen", False) and not monitored:
        # Pinned ML runtimes install a strict data-read guard. Complete lazy
        # scientific imports and checkpoint loader initialization first, while
        # the frozen loader may still read its own executable archive.
        self_test(root)
    sys.dont_write_bytecode = True
    # -u is useful for the JSON protocol even when the original command omitted it.
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True, write_through=True)
    sys.argv = [str(script), *args]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")
    return 0


def self_test(root: Path, *, include_reference_gt: bool = False) -> dict:
    import io
    from importlib.metadata import distribution
    import cv2
    import numpy as np
    import scipy
    import torch
    import tifffile
    import yaml
    from celluniverse_napari_app.validation.codec_acceptance import verify_codecs
    from scipy import ndimage
    from scipy.fft import dct
    from scipy.optimize import linear_sum_assignment, milp
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from scipy.stats import qmc

    if not __debug__:
        raise RuntimeError("ML requires Python assertions enabled")
    if not (root / "config").is_dir() or not (root / "runtime").is_dir():
        raise RuntimeError(f"Bundled algorithms are missing: {root}")
    monitor_versions = {}
    for module in (np, scipy, tifffile):
        metadata = distribution(module.__name__)
        if metadata.version != module.__version__:
            raise RuntimeError(f"{module.__name__} distribution version differs from the imported library")
        if getattr(sys, "frozen", False) and not _in_bundle(Path(metadata.locate_file(""))):
            raise RuntimeError(f"{module.__name__} distribution metadata is outside the application bundle")
        monitor_versions[module.__name__] = metadata.version
    # SciPy can return bad samples after a missing direction table without raising.
    sobol = qmc.Sobol(d=3, scramble=False).random_base2(2)
    if not np.array_equal(sobol, [[0, 0, 0], [.5, .5, .5], [.75, .25, .25], [.25, .75, .75]]):
        raise RuntimeError("Bundled Sobol direction numbers failed the Monitor sampling check")
    points = np.array([[0., 0., 0.], [1., 1., 1.]], dtype=np.float32)
    cKDTree(points).query(points)
    Rotation.from_rotvec(np.zeros(3)).as_matrix()
    ndimage.label(np.ones((2, 2, 2), dtype=np.uint8))
    ndimage.map_coordinates(np.ones((2, 2, 2)), np.zeros((3, 1)))
    dct(points, axis=0)
    linear_sum_assignment(np.eye(2))
    result = milp(np.array([1.]), integrality=np.array([1]))
    if not result.success:
        raise RuntimeError("SciPy integer optimizer is unavailable")
    cv2.GaussianBlur(np.ones((3, 3), dtype=np.float32), (3, 3), 1.)
    tensor = torch.from_numpy(points)
    if not np.array_equal(tensor.numpy(), points):
        raise RuntimeError("Torch and NumPy cannot exchange arrays")
    buffer = io.BytesIO()
    torch.save({"probe": tensor}, buffer)
    buffer.seek(0)
    torch.load(buffer, map_location="cpu", weights_only=True)
    origins = {module.__name__: str(Path(module.__file__).resolve())
               for module in (cv2, np, torch, tifffile, yaml)}
    codecs = verify_codecs()
    origins.update(codecs["module_origins"])
    if getattr(sys, "frozen", False) and not all(_in_bundle(Path(value)) for value in origins.values()):
        raise RuntimeError("Scientific modules were loaded outside the application bundle")
    # Worker prewarm is part of inference, not annotation review. Never read GT
    # there, even before a controller's GT-read instrumentation is installed.
    reference_gt = None
    if include_reference_gt:
        from celluniverse_napari_app.annotations.ground_truth_library import verify_library
        reference_gt = verify_library()
    return {"status": "passed", "frozen": bool(getattr(sys, "frozen", False)),
            "executable": sys.executable, "algorithms": str(root),
            "torch": torch.__version__, "numpy": np.__version__,
            "opencv": cv2.__version__, "yaml": yaml.__version__, "tifffile": tifffile.__version__,
            "module_origins": origins, "monitor_versions": monitor_versions, "reference_ground_truth": reference_gt,
            "codecs": codecs}


@contextmanager
def isolated_gui_preferences(output_parent: Path):
    """Only the explicit diagnostic command redirects napari's preferences.

    Do not load user plugins, change real preferences or fill the user's cache
    during a package acceptance probe. Normal application startup is unchanged.
    """
    import appdirs
    import tempfile

    variables = ("NUMBA_CACHE_DIR", "XDG_CACHE_HOME", "NAPARI_CONFIG")
    previous_environment = {key: os.environ.get(key) for key in variables}
    names = ("user_cache_dir", "user_config_dir", "user_data_dir", "user_state_dir", "user_log_dir")
    previous_functions = {name: getattr(appdirs, name) for name in names if hasattr(appdirs, name)}
    with tempfile.TemporaryDirectory(prefix="studio_gui_preferences_", dir=output_parent) as temporary:
        directory = Path(temporary)
        def redirected(name, original):
            def location(appname=None, *arguments, **keywords):
                if appname == "napari":
                    destination = directory / name
                    destination.mkdir(parents=True, exist_ok=True)
                    return str(destination)
                return original(appname, *arguments, **keywords)
            return location
        try:
            os.environ["NUMBA_CACHE_DIR"] = str(directory / "numba")
            os.environ["XDG_CACHE_HOME"] = str(directory / "cache")
            os.environ["NAPARI_CONFIG"] = str(directory / "napari-settings.yaml")
            for name, original in previous_functions.items():
                setattr(appdirs, name, redirected(name, original))
            yield directory
        finally:
            for name, original in previous_functions.items():
                setattr(appdirs, name, original)
            for key, value in previous_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def gui_self_test(output_parent: Path) -> dict:
    from PyQt5 import QtWidgets

    # Keep the application alive until native widgets and their Python cycles
    # have been released. SIP cannot safely discover these at interpreter exit.
    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QtWidgets.QApplication(["Studio acceptance"])
    existing_widgets = frozenset(app.allWidgets())
    quit_on_close = app.quitOnLastWindowClosed()
    with isolated_gui_preferences(output_parent):
        try:
            report = _gui_self_test(output_parent)
        finally:
            try:
                cleanup = _cleanup_gui_self_test(app, existing_widgets, owns_app)
            finally:
                app.setQuitOnLastWindowClosed(quit_on_close)
        report["qt_cleanup"] = cleanup
        return report


def _cleanup_gui_self_test(app, existing_widgets, owns_app: bool) -> dict:
    import gc
    from PyQt5 import QtCore, sip

    before = len(app.allWidgets())
    test_widgets_before = sum(widget not in existing_widgets for widget in app.allWidgets())
    top_levels = [widget for widget in app.topLevelWidgets() if widget not in existing_widgets]
    scheduled = len(top_levels)
    for widget in top_levels:
        if not sip.isdeleted(widget):
            widget.close()
        if not sip.isdeleted(widget):
            widget.deleteLater()
    # processEvents alone does not deliver DeferredDelete without a running
    # event loop. Include parentless controls and menus, not just the test list.
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    top_levels.clear()
    gc.collect()
    app.processEvents(QtCore.QEventLoop.AllEvents, 100)
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    remaining = app.allWidgets()
    new_remaining = sum(widget not in existing_widgets for widget in remaining)
    cleanup = {"application_created": owns_app, "widgets_before": before,
               "test_widgets_before": test_widgets_before, "top_levels_scheduled": scheduled,
               "widgets_after": len(remaining), "test_widgets_after": new_remaining,
               "existing_widgets_preserved": sum(not sip.isdeleted(widget) for widget in existing_widgets)}
    if sys.stderr is not None:
        print("[gui-self-test-cleanup] " + json.dumps(cleanup), file=sys.stderr, flush=True)
    if new_remaining or (owns_app and remaining):
        raise RuntimeError(f"GUI self-test cleanup left {new_remaining} test widgets alive")
    return cleanup


def _check_monitor_navigation(directory: Path) -> None:
    from unittest.mock import patch
    from PyQt5 import QtCore, QtWidgets
    from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
    from celluniverse_napari_app.diagnostics.algorithm_monitor import AlgorithmMonitor

    # Both the shell and each real Monitor construct their own QSettings.
    # Keep the production constructor path while isolating this diagnostic.
    class ProbeSettings(QtCore.QSettings):
        def __init__(self, *args, **kwargs):
            if args[:2] == ("CellGenesisStudio", "CellGenesisStudio"):
                super().__init__(str(directory / "monitor.ini"), self.IniFormat)
            else:
                super().__init__(*args, **kwargs)

    app = QtWidgets.QApplication.instance()
    # A Python exception in a Qt paint callback goes to sys.excepthook
    # instead of propagating through click(), processEvents() or grab().
    callback_errors = []
    def callback_failed(kind, error, traceback):
        callback_errors.append(f"{kind.__name__}: {error}")

    with patch.object(QtCore, "QSettings", ProbeSettings), patch.object(sys, "excepthook", callback_failed):
        window = CellUniverseLocalApp()
        try:
            window.show()
            app.processEvents()
            window.nav_buttons["monitor"].click()
            app.processEvents()
            tabs = window.pages.currentWidget()
            first = tabs.currentWidget()
            if not isinstance(first, AlgorithmMonitor) or tabs.count() != 1:
                raise RuntimeError("First Monitor navigation did not open one algorithm page")
            monitor_button = window.nav_buttons["monitor"]
            window.resize(640, 720)
            app.processEvents()
            if not monitor_button._compact or not monitor_button._group_chip or monitor_button.grab().isNull():
                raise RuntimeError("Compact Monitor group button did not paint")
            window.monitor_strip.add_button.click()
            app.processEvents()
            if tabs.count() != 2 or tabs.currentWidget() is first:
                raise RuntimeError("New Monitor tab did not open independently")
            close = window.monitor_strip.tabs.tabButton(1, QtWidgets.QTabBar.RightSide)
            close.click()
            window.nav_buttons["home"].click()
            window.nav_buttons["monitor"].click()
            app.processEvents()
            if tabs.count() != 1 or tabs.currentWidget() is not first or window.pages.currentWidget() is not tabs:
                raise RuntimeError("Monitor navigation did not return to the original tab")
        finally:
            window.close()
            window.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    if callback_errors:
        raise RuntimeError("Monitor navigation callback failed: " + "; ".join(callback_errors))


def _check_lineage_tree_button(editor) -> None:
    """Exercise clicked(bool) in the packaged editor, including a second click."""
    from unittest.mock import patch
    from PyQt5 import QtWidgets
    from celluniverse_napari_app.editor.initial_state_tool import ManualCell

    errors = []
    def callback_failed(kind, error, tb):
        errors.append(f"{kind.__name__}: {error}")

    editor.volume_paths = [Path("t001.tif")]
    editor._sequence_editable_cells_by_index[0] = [ManualCell("founder", 1, "mature", 4, 4, 2)]
    with patch.object(sys, "excepthook", callback_failed), \
            patch.object(QtWidgets.QMessageBox, "warning", side_effect=lambda _, title, text: errors.append(text)):
        editor.lineage_tree_button.click()
        tree = getattr(editor, "_lineage_tree_window", None)
        if tree is None or not tree.isVisible() or len(tree.cards) != 1 or tree.view.grab().isNull():
            raise RuntimeError("Lineage tree button failed to show its record: " + "; ".join(errors))
        editor.lineage_tree_button.click()
        if errors or editor._lineage_tree_window is not tree or not tree.isVisible():
            raise RuntimeError("Lineage tree button failed to reuse the window: " + "; ".join(errors))
        tree.close()


def _gui_self_test(output_parent: Path) -> dict:
    """Finite, synthetic Qt and napari check; no user data or editor is opened.

    This checks package closure, not real driver rendering or clean-machine
    acceptance. The caller must enforce a process timeout for native failures.
    """
    import csv
    import io
    import tempfile
    from types import SimpleNamespace
    import numpy as np
    import napari
    import qtpy
    import vispy
    from PyQt5 import QtCore, QtGui, QtWidgets
    from celluniverse_napari_app.annotations.annotation_metadata import (
        apply_cell_label, cell_labels_json, parse_cell_labels,
    )
    from celluniverse_napari_app.ui.holographic_toggle import HolographicToggle
    from celluniverse_napari_app.ui.sculpted_buttons import SculptedActionButton
    from celluniverse_napari_app.ui.glow_save_button import GlowSaveButton
    from celluniverse_napari_app.ui.loading_indicators import OrbProgressDialog, frame_store
    from celluniverse_napari_app.replay.webgl_tracks import WebGLTracksPanel
    from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
    from celluniverse_napari_app.datasets.dataset_gallery import DatasetCard, DatasetRecord
    from celluniverse_napari_app.ui.visual_style import apply_visual_style, fancy_effects_enabled
    from celluniverse_napari_app.ui.theme import apply_theme
    from celluniverse_napari_app.validation.theme_acceptance import popup_paint_acceptance
    from celluniverse_napari_app.tracking.auto_lineage import propose_lineage
    from celluniverse_napari_app.tracking.auto_lineage_dialog import AutoLineageDialog
    from celluniverse_napari_app.startup.startup_clear_glass import StartupSplash
    from celluniverse_napari_app.startup.startup_growing_glass import StartupSplash as GrowingSplash, PATHS as GLYPH_PATHS
    from celluniverse_napari_app.startup.startup_floating_glass import SCENE as floating_scene

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["Studio acceptance"])
    app.setQuitOnLastWindowClosed(False)
    popup_contrast = popup_paint_acceptance(output_parent)
    apply_visual_style(app, "fancy")
    original_dpi = vispy.config["dpi"]
    # A hidden diagnostic canvas has no real screen on an offscreen runner.
    # Use Vispy's documented DPI option, not a fabricated OS display probe.
    vispy.config["dpi"] = 96
    viewer = None
    widgets = []
    try:
        for name in ("index.html", "glyphs.js", "scene.css", "scene.js"):
            if not floating_scene.with_name(name).is_file():
                raise RuntimeError(f"Missing floating startup resource: {name}")
        startup = StartupSplash(style="fancy", theme="dark")
        widgets.append(startup)
        if startup.asset_error:
            raise RuntimeError(startup.asset_error)
        startup_image = QtGui.QImage(960, 540, QtGui.QImage.Format_ARGB32)
        startup_image.fill(QtCore.Qt.transparent)
        startup_painter = QtGui.QPainter(startup_image)
        startup._paint_scene(startup_painter, QtCore.QRectF(0, 0, 960, 540), 50, 1.0)
        startup_painter.end()
        if not startup_image.save(str(output_parent / "startup_artwork_probe.png")):
            raise RuntimeError("Could not paint bundled startup artwork")
        growing = GrowingSplash(style="fancy", theme="dark")
        widgets.append(growing)
        if growing.asset_error:
            raise RuntimeError(growing.asset_error)
        growing_image = QtGui.QImage(960, 540, QtGui.QImage.Format_ARGB32)
        growing_image.fill(QtCore.Qt.transparent)
        growing_painter = QtGui.QPainter(growing_image)
        growing._paint_scene(growing_painter, QtCore.QRectF(0, 0, 960, 540), 85, 1.)
        growing_painter.end()
        if not growing_image.save(str(output_parent / "startup_growing_geometry_probe.png")):
            raise RuntimeError("Could not paint growing wordmark geometry")
        if sys.platform == "darwin":
            import ctypes
            frameworks = Path(os.environ["CELL_GENESIS_APP_CONTENTS"]) / "Frameworks"
            for module in ("CellGenesisGrowingGlass", "CellGenesisScanGlass"):
                bridge = ctypes.CDLL(str(frameworks / f"lib{module}.dylib"))
                bridge.CGSValidateGrowingGlass.argtypes = [ctypes.c_char_p]
                bridge.CGSValidateGrowingGlass.restype = ctypes.c_int
                if bridge.CGSValidateGrowingGlass(os.fsencode(GLYPH_PATHS)) != 2:
                    raise RuntimeError(f"Native wordmark geometry validation failed for {module}")
                if module == "CellGenesisGrowingGlass":
                    for symbol in ("CGSInstallFloatingScene", "CGSFloatingSceneState",
                                   "CGSFloatingSceneTime", "CGSRemoveFloatingGlass"):
                        getattr(bridge, symbol)
        seed = SimpleNamespace(name="founder", source_node_id="founder", source_parent_id="",
                               lineage_root_id="founder", lineage_color_rgb=(.2, .8, .4),
                               cell_labels=("founder label",), x=4., y=4., z=2., a=3., b=2., c=2.)
        observation = SimpleNamespace(**{**seed.__dict__, "name": "independent", "source_node_id": "independent",
                                         "x": 4.1, "cell_labels": ()})
        lineage = propose_lineage({1: [seed], 2: [observation]}, anchor_frame=1)
        if (lineage.cells_by_frame[2][0].source_node_id != "founder"
                or lineage.cells_by_frame[2][0].cell_labels != ("founder label",)
                or observation.source_node_id != "independent"):
            raise RuntimeError("Automatic lineage candidate changed input or lost founder identity")
        lineage_parent = QtWidgets.QWidget()
        widgets.append(lineage_parent)
        lineage_editor = SimpleNamespace(window=lambda: lineage_parent,
            volume_paths=[Path("t001.tif"), Path("t002.tif")], _layer_scale=lambda: (1., 1., 1.),
            z_display_scale=lambda: 1., _output_dataset_short_name=lambda: "Acceptance", output_dir=QtWidgets.QLineEdit(str(output_parent)))
        lineage_dialog = AutoLineageDialog(lineage_editor)
        widgets.append(lineage_dialog)
        if lineage_dialog.grab().isNull():
            raise RuntimeError("Automatic lineage controls could not paint in packaged runtime")
        browser_modules_before = {name for name in sys.modules if name.startswith("PyQt5.QtWebEngine")}
        archived = WebGLTracksPanel()
        widgets.append(archived)
        if archived.web_view is not None or CellUniverseLocalApp.open_page(SimpleNamespace(), "webgl_tracks") is not None:
            raise RuntimeError("Archived WebGL page still enables embedded rendering or navigation")
        if {name for name in sys.modules if name.startswith("PyQt5.QtWebEngine")} != browser_modules_before:
            raise RuntimeError("Archived track panel imported Chromium")
        toggle = HolographicToggle(False)
        toggle.setMotionEnabled(False)
        button = SculptedActionButton("Auto Detect", tone="purple")
        button.setMotionEnabled(False)
        save_button = GlowSaveButton("Save Full Initial CSV")
        save_button.setMotionEnabled(False)
        widgets.extend((toggle, button, save_button))
        events = []
        toggle.toggled.connect(events.append)
        toggle.click()
        if not toggle.isChecked() or events != [True]:
            raise RuntimeError("Bundled switch did not deliver a toggle")
        saves = []
        save_button.clicked.connect(lambda: saves.append(True))
        save_button.click()
        if saves != [True]:
            raise RuntimeError("Bundled save button did not deliver a click")
        if toggle.grab().isNull() or button.grab().isNull() or save_button.grab().isNull():
            raise RuntimeError("Bundled controls could not paint")
        card = DatasetCard(DatasetRecord("acceptance", "Dataset card acceptance", ""))
        widgets.append(card)
        card.resize(680, 280)
        card.set_path_available()
        card.show()
        app.processEvents()
        card.clearFocus()
        card._glow_animation.stop()
        card._set_glow_progress(0.0)
        resting = card.grab().toImage()
        card.enterEvent(QtCore.QEvent(QtCore.QEvent.Enter))
        card._glow_animation.setCurrentTime(600)
        hovered = card.grab().toImage()
        if resting.isNull() or hovered.isNull() or resting == hovered:
            raise RuntimeError("Bundled gallery hover did not paint a changed gradient")
        opens, folders = [], []
        card.activated.connect(opens.append)
        card.choosePathRequested.connect(folders.append)
        card.mouseReleaseEvent(QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease, QtCore.QPointF(60, 60),
            QtCore.Qt.LeftButton, QtCore.Qt.NoButton, QtCore.Qt.NoModifier))
        card.set_path_missing()
        card.choose_button.click()
        card.set_animation_running(False)
        if (opens != [card.record] or folders != ["acceptance"]
                or card._glow_animation.state() != QtCore.QAbstractAnimation.Stopped):
            raise RuntimeError("Bundled gallery card input or pause failed")
        card.hide()
        loader = OrbProgressDialog("Checking bundled loading animation", "Cancel", 0, 100)
        widgets.append(loader)
        loader.setAutoClose(False)
        loader.setAutoReset(False)
        loader.setValue(62)
        loader.show()
        app.processEvents()
        frames = frame_store()
        if (frames.image(0).isNull() or frames.image(3.6).isNull()
                or loader._orb_bar.progress_fraction() != .62
                or loader._orb_bar.orb_widget.asset_error):
            raise RuntimeError("Bundled loading animation could not decode or paint")
        if not loader.grab().save(str(output_parent / "loading_animation_probe.png")):
            raise RuntimeError("Could not save the bundled loader paint probe")
        original_record = card.record
        for color in ("dark", "light"):
            apply_theme(app, color)
            for style in ("minimal", "fancy"):
                apply_visual_style(app, style)
                app.processEvents()
                if (toggle.isChecked() is not True or card.record is not original_record
                        or loader._orb_bar.progress_fraction() != .62
                        or loader.wasCanceled() or saves != [True]):
                    raise RuntimeError("Visual style switch changed functional state")
                if style == "minimal" and (
                        fancy_effects_enabled() or loader._orb_bar.orb_widget.isVisible()
                        or loader._orb_bar.height() != 36):
                    raise RuntimeError("Minimal style retained its loading orb")
                if any(widget.grab().isNull() for widget in (toggle, button, save_button, card, loader)):
                    raise RuntimeError("A visual style could not paint in the packaged runtime")
        apply_theme(app, "dark")
        loader.setRange(0, 0)
        if loader._orb_bar.progress_fraction() is not None:
            raise RuntimeError("Unknown loading progress was shown as a percentage")
        cancelled = []
        loader.canceled.connect(lambda: cancelled.append(True))
        loader.findChild(QtWidgets.QPushButton).click()
        if cancelled != [True] or not loader.wasCanceled():
            raise RuntimeError("Bundled loader cancel action did not fire")
        # Qt's offscreen/minimal backends do not support QOpenGLWidget. Asking
        # Vispy to construct that canvas can segfault before Python can report
        # an error, so distinguish model closure from native canvas acceptance.
        model_only = app.platformName().lower() in {"offscreen", "minimal"}
        if model_only:
            from napari.components import ViewerModel
            viewer = ViewerModel(ndisplay=2)
        else:
            viewer = napari.Viewer(show=False, ndisplay=2)
        image = viewer.add_image(np.arange(5 * 12 * 12, dtype=np.float32).reshape(5, 12, 12),
                                 name="Acceptance image", colormap="viridis")
        points = viewer.add_points(np.array([[2., 4., 6.]], dtype=np.float32),
                                   name="Acceptance centers", size=2)
        viewer.dims.set_current_step(0, 2)
        viewer.dims.ndisplay = 3
        points.data = np.array([[3., 5., 7.]], dtype=np.float32)
        app.processEvents(QtCore.QEventLoop.AllEvents, 100)
        if viewer.dims.ndisplay != 3 or image.data.shape != (5, 12, 12) or not np.array_equal(points.data, [[3., 5., 7.]]):
            raise RuntimeError("Bundled napari layers did not update")

        cell = SimpleNamespace(frame=1, cell_labels=(), label_pair_id="")
        labels = ("Extremely Bright Cell", 'Custom, "标签"\n🧬')
        for label in labels:
            apply_cell_label([cell], label)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=("file", "name", "cellLabels"))
        writer.writeheader()
        writer.writerow({"file": "t001.tif", "name": "probe", "cellLabels": cell_labels_json(cell)})
        with tempfile.TemporaryDirectory(prefix="studio_acceptance_", dir=output_parent) as temporary:
            from celluniverse_napari_app.tracking.lineage_creator import LineageCreatorPage
            recovery_before = os.environ.get("CELL_GENESIS_RECOVERY_DIR")
            os.environ["CELL_GENESIS_RECOVERY_DIR"] = str(Path(temporary) / "recovery")
            try:
                _check_monitor_navigation(Path(temporary))
                lineage_page = LineageCreatorPage(settings=QtCore.QSettings(str(Path(temporary) / "settings.ini"),
                    QtCore.QSettings.IniFormat), workspace_id="packaged_probe")
                widgets.append(lineage_page)
                lineage_page.resize(1300, 800)
                if lineage_page.grab().isNull() or lineage_page.editor._workspace_id != "packaged_probe_lineage_creator":
                    raise RuntimeError("Independent Lineage Creator page could not paint or isolate its workspace")
                lineage_page.editor._close_approved = True
                _check_lineage_tree_button(lineage_page.editor)
                lineage_page.editor.close()
            finally:
                if recovery_before is None:
                    os.environ.pop("CELL_GENESIS_RECOVERY_DIR", None)
                else:
                    os.environ["CELL_GENESIS_RECOVERY_DIR"] = recovery_before
            destination = Path(temporary) / "labels.csv"
            encoded = buffer.getvalue().encode("utf-8")
            save = QtCore.QSaveFile(str(destination))
            if not save.open(QtCore.QIODevice.WriteOnly) or save.write(encoded) != len(encoded) or not save.commit():
                raise RuntimeError("Bundled Qt atomic CSV save failed: " + save.errorString())
            with destination.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            if len(rows) != 1 or parse_cell_labels(rows[0]["cellLabels"]) != labels:
                raise RuntimeError("Unicode CSV label roundtrip changed annotations")

        valid = False
        if not model_only:
            context = QtGui.QOpenGLContext()
            valid = bool(context.create() and context.isValid())
        return {"schema": "cell_genesis_gui_acceptance_v1", "status": "passed",
                "frozen": bool(getattr(sys, "frozen", False)), "executable": sys.executable,
                "qt": QtCore.QT_VERSION_STR, "qt_binding": qtpy.API_NAME,
                "napari": napari.__version__, "platform_plugin": app.platformName(),
                "controls": "painted and toggled", "napari_layers": "updated in 2D and 3D",
                "loading_animation": "native frames decoded and painted; real progress and cancellation passed",
                "webgl_archive": "old navigation blocked; retained panel constructed without importing Chromium",
                "gallery_glow": "native gradient rim and hover painted; card input and pause passed",
                "visual_styles": "Fancy and Minimal painted in dark and light; controls and progress preserved",
                "popup_contrast": popup_contrast,
                "startup_artwork": "Legacy startup artwork painted. On macOS the handwriting and scan paths and floating glass entry points are checked.",
                "automatic_lineage": "Synthetic candidate preserved inputs, founder identity and labels; controls painted",
                "monitor_navigation": "Opened from navigation, added and closed a tab, returned to the first Monitor",
                "lineage_tree_button": "Clicked toolbar icon, painted a synthetic record and reused the same tree",
                "lineage_creator": "Independent page imported and painted; recovery workspace isolated",
                "napari_viewer_mode": "model only; Qt backend has no OpenGL widget" if model_only else "hidden native Qt canvas",
                "csv_labels": "Unicode codec and QSaveFile roundtrip passed",
                "opengl_context_created": valid, "gpu_rendering_verified": False,
                "clean_machine_verified": False,
                "diagnostic_canvas_dpi": 96,
                "preferences": "Diagnostic uses temporary napari config and cache beside report; normal startup unchanged",
                "limitations": ["Synthetic hidden viewer; no real GPU rendering or screenshot comparison",
                                "CSV check exercises label codec and Qt atomic writer, not full editor export",
                                "No real dataset, algorithm inference, OS installer, or clean-machine check"]}
    finally:
        if viewer is not None:
            close = getattr(viewer, "close", None)
            if callable(close):
                close()
        for widget in widgets:
            widget.close()
            widget.deleteLater()
        app.processEvents(QtCore.QEventLoop.AllEvents, 100)
        vispy.config["dpi"] = original_dpi


def run_gui_self_test(arguments: list[str]) -> int:
    if len(arguments) != 3 or arguments[1] != "--report":
        raise ValueError("Expected --studio-gui-self-test --report PATH")
    report_path = Path(arguments[2]).expanduser().absolute()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = gui_self_test(report_path.parent)
    except Exception as exc:
        report = {"schema": "cell_genesis_gui_acceptance_v1", "status": "failed",
                  "error_type": type(exc).__name__, "error": str(exc),
                  "clean_machine_verified": False, "gpu_rendering_verified": False}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    report_path.write_text(text + "\n", encoding="utf-8")
    if sys.stdout is not None:
        print(text, flush=True)
    return 0 if report["status"] == "passed" else 1


def main() -> int:
    multiprocessing.freeze_support()
    args = sys.argv[1:]
    if args and args[0] == "--studio-startup-screen":
        # This tiny GUI helper must not import algorithms or initialize Napari.
        if sys.platform == "darwin" and getattr(sys, "frozen", False):
            os.environ["CELL_GENESIS_APP_CONTENTS"] = str(Path(sys.executable).resolve().parent.parent)
        from celluniverse_napari_app.startup.startup_entry import run_splash_process
        return int(run_splash_process(args[1:]))
    root = algorithm_root()
    configure_frozen_environment(root)
    if args and args[0] == "--studio-dataset-read-test":
        from celluniverse_napari_app.validation.dataset_acceptance import run_dataset_read_test
        return run_dataset_read_test(args)
    if args and args[0] == "--studio-gui-self-test":
        return run_gui_self_test(args)
    modules = {"--studio-video-export": "celluniverse_napari_app.export.showcase",
               "--studio-biophysics": "celluniverse_napari_app.algorithms.biophysics_runner",
               "--studio-biophysics-adapter": "celluniverse_napari_app.algorithms.biophysics_script_adapter"}
    if args and args[0] in modules:
        module = modules[args[0]]
        sys.argv = [module, *args[1:]]
        runpy.run_module(module, run_name="__main__")
        return 0
    if args and args[0] == "--studio-self-test":
        report = self_test(root, include_reference_gt=True)
        text = json.dumps(report, indent=2)
        if len(args) == 3 and args[1] == "--report":
            Path(args[2]).write_text(text + "\n", encoding="utf-8")
        elif len(args) != 1:
            raise ValueError("Expected --studio-self-test [--report PATH]")
        if sys.stdout is not None:
            print(text, flush=True)
        return 0
    if args and (args[0] == "--studio-python" or args[0] in {"-E", "-B", "-u", "-s"} or args[0].endswith(".py")):
        return run_worker(args, root)
    from celluniverse_napari_app.app.bootstrap import main as launch_gui
    return int(launch_gui())


if __name__ == "__main__":
    raise SystemExit(main())
