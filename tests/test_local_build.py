"""Local and standalone builds must not confuse shared and bundled resources."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


builder = module("build_mode_tests", "scripts/build_studio_macos.py")
entry = module("local_entry_tests", "packaging/local_launcher.py")


class LocalBuildTests(unittest.TestCase):
    def test_cleanup_rejects_installed_app_shared_environment_and_history(self):
        with patch.object(builder.shutil, "rmtree") as remove:
            for path in (builder.TARGET, builder.BUILD_ROOT,
                         builder.BUILD_ROOT / "Required_Build_Resources/temp",
                         builder.BUILD_ROOT / "Build_History/temp"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    builder.remove_generated(path)
            remove.assert_not_called()

    def test_missing_mount_never_creates_local_fallback(self):
        with patch.object(Path, "is_mount", return_value=False), patch.object(builder.time, "sleep"), \
                patch.object(Path, "mkdir") as create:
            with self.assertRaisesRegex(RuntimeError, "Connect T9"):
                builder.mounted_output(builder.BUILD_ROOT / "test")
            create.assert_not_called()

    def test_local_boot_uses_bundled_code_and_pinned_shared_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            resources = Path(temp) / "Studio.app/Contents/Resources"
            resources.mkdir(parents=True)
            algorithm = Path(temp) / "repo with spaces/algorithms/CellLumen"
            (algorithm / "runtime").mkdir(parents=True)
            (resources / "local_runtime.json").write_text(json.dumps({"algorithms": str(algorithm)}))
            with patch.dict(os.environ, {"CELL_GENESIS_FROZEN_WORKER": "1", "CELL_GENESIS_CPP_ROOT": "/wrong"}, clear=True), \
                    patch.object(sys, "path", list(sys.path)):
                result = entry.configure(resources)
                self.assertEqual(result, algorithm)
                self.assertEqual(sys.path[0], str(resources / "app/src"))
                self.assertEqual(os.environ["CELL_GENESIS_CPP_ROOT"], str(algorithm))
                self.assertEqual(os.environ["CELL_GENESIS_ML_PYTHON"], sys.executable)
                self.assertNotIn("CELL_GENESIS_FROZEN_WORKER", os.environ)
                self.assertTrue(os.environ["CELL_GENESIS_LOCAL_LAUNCHER"].endswith("MacOS/CellGenesisStudio"))

    def test_missing_algorithm_is_an_error_not_another_repo_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            resources = Path(temp)
            (resources / "local_runtime.json").write_text(json.dumps({"algorithms": str(resources / "missing")}))
            with self.assertRaisesRegex(RuntimeError, "Local algorithms"):
                entry.configure(resources)

    def test_second_workspace_reuses_local_bundle_entry(self):
        from PyQt5 import QtCore
        from celluniverse_napari_app import local_app
        with tempfile.TemporaryDirectory() as temp:
            settings = QtCore.QSettings(str(Path(temp) / "test.ini"), QtCore.QSettings.IniFormat)
            with patch.dict(os.environ, {"CELL_GENESIS_APP_CONTENTS": "/Local.app/Contents",
                                        "CELL_GENESIS_LOCAL_LAUNCHER": "/Local.app/Contents/MacOS/CellGenesisStudio"}), \
                    patch.object(local_app, "reserve_workspace", return_value=2), \
                    patch.object(local_app.QtCore.QProcess, "startDetached", return_value=(True, 123)) as spawn:
                self.assertTrue(local_app.launch_initializer_process(settings))
                spawn.assert_called_once_with("/Local.app/Contents/MacOS/CellGenesisStudio",
                                             ["--workspace-only", "--workspace-number", "2"])

    def test_standalone_workspace_reuses_frozen_entry_with_native_ui_enabled(self):
        from PyQt5 import QtCore
        from celluniverse_napari_app import local_app
        with tempfile.TemporaryDirectory() as temp:
            settings = QtCore.QSettings(str(Path(temp) / "test.ini"), QtCore.QSettings.IniFormat)
            with patch.dict(os.environ, {"CELL_GENESIS_APP_CONTENTS": "/Standalone.app/Contents"}, clear=True), \
                    patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "executable", "/Standalone.app/Contents/MacOS/Studio"), \
                    patch.object(local_app, "reserve_workspace", return_value=2), \
                    patch.object(local_app.QtCore.QProcess, "startDetached", return_value=(True, 123)) as spawn:
                self.assertTrue(local_app.launch_initializer_process(settings))
                spawn.assert_called_once_with("/Standalone.app/Contents/MacOS/Studio",
                                             ["--workspace-only", "--workspace-number", "2"])


if __name__ == "__main__":
    unittest.main()
