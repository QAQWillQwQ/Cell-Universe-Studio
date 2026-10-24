"""The frozen launcher must ignore a host development environment."""
from __future__ import annotations

import importlib.util
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("studio_frozen_launcher_acceptance", ROOT / "packaging/launcher.py")
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class FrozenDistributionAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.contents = self.base / "Studio.app/Contents"
        self.frameworks = self.contents / "Frameworks"
        self.resources = self.contents / "Resources"
        self.algorithm = self.frameworks / "algorithms/CellLumen"
        self.algorithm.mkdir(parents=True)
        self.resources.mkdir()
        self.executable = self.contents / "MacOS/Studio"
        self.executable.parent.mkdir()
        self.worker = self.executable.with_name("CellGenesisWorker" + (".exe" if os.name == "nt" else ""))
        self.worker.write_bytes(b"worker")
        (self.frameworks / "libCellGenesisGlass.dylib").write_bytes(b"native UI bridge")
        self.encoder = self.frameworks / "imageio_ffmpeg/binaries/ffmpeg"
        self.encoder.parent.mkdir(parents=True)
        self.encoder.write_bytes(b"encoder")

    def frozen(self):
        return patch.multiple(sys, frozen=True, _MEIPASS=str(self.frameworks),
                              executable=str(self.executable), platform="darwin", create=True)

    def ffmpeg(self, encoder=None):
        return patch.dict(sys.modules, {"imageio_ffmpeg": SimpleNamespace(
            get_ffmpeg_exe=lambda: str(encoder or self.encoder))})

    def test_frozen_runtime_ignores_external_interpreters_but_keeps_user_locations(self):
        inherited = {
            "PYTHONHOME": "/external/python", "PYTHONPATH": "/external/modules",
            "PYTHONOPTIMIZE": "2", "PYTHONUSERBASE": "/external/site",
            "CONDA_PREFIX": "/external/conda", "VIRTUAL_ENV": "/external/venv",
            "QT_API": "pyside6", "CELL_GENESIS_ML_PYTHON": "/external/python",
            "CELL_GENESIS_CPP_ROOT": "/external/algorithm",
            "CELL_GENESIS_APP_CONTENTS": "/external/OldStudio.app/Contents",
            "CELL_GENESIS_LOCAL_LAUNCHER": "/external/LocalStudio.app/Contents/MacOS/CellGenesisStudio",
            "CELL_GENESIS_FINE_TOPOLOGY_V2_SCRIPT": "/external/prototype.py",
            "CELL_GENESIS_AUTO_CONFIG": "/external/config.yaml",
            "IMAGEIO_FFMPEG_EXE": "/external/ffmpeg",
            "CELL_GENESIS_DATA_ROOT": "/data", "CELL_GENESIS_OUTPUT_ROOT": "/results",
            "CELL_GENESIS_RECOVERY_DIR": "/drafts",
        }
        with self.frozen(), self.ffmpeg(), patch.dict(os.environ, inherited, clear=True):
            launcher.configure_frozen_environment(self.algorithm)
            for variable in ("PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE", "PYTHONUSERBASE",
                             "CONDA_PREFIX", "VIRTUAL_ENV", "CELL_GENESIS_AUTO_CONFIG",
                             "CELL_GENESIS_FINE_TOPOLOGY_V2_SCRIPT"):
                self.assertNotIn(variable, os.environ)
            self.assertEqual(os.environ["QT_API"], "pyqt5")
            self.assertEqual(os.environ["CELL_GENESIS_ML_PYTHON"], str(self.worker))
            self.assertEqual(os.environ["CELL_GENESIS_FINE_TOPOLOGY_PYTHON"], str(self.worker))
            self.assertEqual(os.environ["CELL_GENESIS_CPP_ROOT"], str(self.algorithm))
            self.assertEqual(os.environ["CELL_GENESIS_APP_CONTENTS"], str(self.contents))
            self.assertNotIn("CELL_GENESIS_LOCAL_LAUNCHER", os.environ)
            self.assertEqual(os.environ["IMAGEIO_FFMPEG_EXE"], str(self.encoder))
            self.assertEqual(os.environ["CELL_GENESIS_RECOVERY_DIR"], "/drafts")
            self.assertEqual(os.environ["CELL_GENESIS_DATA_ROOT"], "/data")
            self.assertEqual(os.environ["CELL_GENESIS_OUTPUT_ROOT"], "/results")

    def test_only_internal_qt_plugin_locations_are_kept(self):
        plugins = self.frameworks / "PyQt5/Qt5/plugins"
        with self.frozen(), self.ffmpeg(), patch.dict(os.environ, {
                "QT_PLUGIN_PATH": os.pathsep.join(("/external/Qt/plugins", str(plugins))),
                "QT_QPA_PLATFORM_PLUGIN_PATH": "/external/platforms",
                "QML2_IMPORT_PATH": str(self.resources / "Qt/qml")}, clear=True):
            launcher.configure_frozen_environment(self.algorithm)
            self.assertEqual(os.environ["QT_PLUGIN_PATH"], str(plugins))
            self.assertNotIn("QT_QPA_PLATFORM_PLUGIN_PATH", os.environ)
            self.assertEqual(os.environ["QML2_IMPORT_PATH"], str(self.resources / "Qt/qml"))

    def test_missing_worker_does_not_fall_back_to_host_python(self):
        self.worker.unlink()
        with self.frozen(), patch.dict(os.environ, {"CELL_GENESIS_ML_PYTHON": sys.executable}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "worker is missing"):
                launcher.configure_frozen_environment(self.algorithm)

    def test_missing_ui_bridge_cannot_silently_disable_standalone_features(self):
        (self.frameworks / "libCellGenesisGlass.dylib").unlink()
        with self.frozen(), self.ffmpeg(), patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "both build modes require the same UI features"):
                launcher.configure_frozen_environment(self.algorithm)

    def test_missing_or_external_encoder_is_not_silently_used(self):
        external = self.base / "external_encoder"
        external.write_bytes(b"not bundled")
        for encoder in (external, self.frameworks / "missing_encoder"):
            with self.subTest(encoder=encoder), self.frozen(), self.ffmpeg(encoder), patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "Bundled FFmpeg encoder is missing"):
                    launcher.configure_frozen_environment(self.algorithm)

    def test_source_launcher_preserves_explicit_developer_configuration(self):
        with patch.dict(os.environ, {"QT_API": "pyside6", "PYTHONOPTIMIZE": "2"}, clear=True):
            launcher.configure_frozen_environment(self.algorithm)
            self.assertEqual(dict(os.environ), {"QT_API": "pyside6", "PYTHONOPTIMIZE": "2"})

    def test_symlink_to_external_runtime_is_not_considered_bundled(self):
        external = self.base / "external"
        external.mkdir()
        link = self.frameworks / "escape"
        link.symlink_to(external, target_is_directory=True)
        with self.frozen():
            self.assertFalse(launcher._in_bundle(link / "module.py"))
            self.assertTrue(launcher._in_bundle(self.resources / "module.py"))

    def test_diagnostic_requires_an_explicit_report_destination(self):
        with patch.object(launcher, "gui_self_test") as probe:
            with self.assertRaisesRegex(ValueError, "--report PATH"):
                launcher.run_gui_self_test(["--studio-gui-self-test"])
        probe.assert_not_called()

    def test_gui_diagnostic_writes_pass_report_without_claiming_clean_machine(self):
        destination = self.base / "reports/gui.json"
        report = {"status": "passed", "clean_machine_verified": False,
                  "gpu_rendering_verified": False, "csv_labels": "标签"}
        with patch.object(launcher, "gui_self_test", return_value=report) as probe:
            self.assertEqual(launcher.run_gui_self_test(["--studio-gui-self-test", "--report", str(destination)]), 0)
        self.assertEqual(probe.call_args.args, (destination.parent,))
        self.assertEqual(json.loads(destination.read_text(encoding="utf-8")), report)

    def test_gui_diagnostic_writes_exception_report_and_fails(self):
        destination = self.base / "reports/fail.json"
        with patch.object(launcher, "gui_self_test", side_effect=ImportError("missing scientific dependency")):
            self.assertEqual(launcher.run_gui_self_test(["--studio-gui-self-test", "--report", str(destination)]), 1)
        report = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["error_type"], "ImportError")
        self.assertFalse(report["clean_machine_verified"])
        self.assertFalse(report["gpu_rendering_verified"])

    def test_gui_preferences_are_temporary_and_restored_even_on_failure(self):
        cache = lambda appname=None, *args, **kwargs: "/real/" + str(appname)
        fake_appdirs = SimpleNamespace(user_cache_dir=cache, user_config_dir=cache)
        with patch.dict(sys.modules, {"appdirs": fake_appdirs}), patch.dict(os.environ, {
                "NUMBA_CACHE_DIR": "/real/numba", "NAPARI_CONFIG": "/real/settings.yaml"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "probe failure"):
                with launcher.isolated_gui_preferences(self.base) as directory:
                    self.assertEqual(Path(fake_appdirs.user_cache_dir("napari")).parent, directory)
                    self.assertEqual(fake_appdirs.user_cache_dir("other"), "/real/other")
                    self.assertTrue(Path(os.environ["NAPARI_CONFIG"]).is_relative_to(directory))
                    raise RuntimeError("probe failure")
            self.assertFalse(directory.exists())
            self.assertIs(fake_appdirs.user_cache_dir, cache)
            self.assertIs(fake_appdirs.user_config_dir, cache)
            self.assertEqual(dict(os.environ), {"NUMBA_CACHE_DIR": "/real/numba", "NAPARI_CONFIG": "/real/settings.yaml"})

    def test_bundled_worker_cannot_execute_external_script_or_inline_code(self):
        outside = self.base / "outside.py"
        outside.write_text("pass", encoding="utf-8")
        for arguments in (["--studio-python", str(outside)], ["-E", "-B", "-c", "pass"]):
            with self.subTest(arguments=arguments), patch.object(launcher.runpy, "run_path") as execute:
                with self.assertRaises(ValueError):
                    launcher.run_worker(arguments, self.algorithm)
                execute.assert_not_called()

    def test_cached_napari_numba_kernels_have_real_bundled_source(self):
        tree = ast.parse((ROOT / "packaging/studio.spec").read_text(encoding="utf-8"))
        analysis = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name) and node.func.id == "Analysis")
        settings = {keyword.arg: keyword.value for keyword in analysis.keywords}
        modes = ast.literal_eval(settings["module_collection_mode"])
        for module in ("napari.utils.colormaps._accelerated_cmap",
                       "napari.layers.shapes._accelerated_triangulate_numba"):
            self.assertEqual(modes[module], "py")
        self.assertNotIn("numba", ast.literal_eval(settings["excludes"]))


if __name__ == "__main__":
    unittest.main()
