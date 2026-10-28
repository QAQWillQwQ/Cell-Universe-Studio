"""Move/rename a preset without carrying any sibling config or index file."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from celluniverse_napari_app.algorithms.auto_detection_receipt import prepare_auto_detection_receipt
from celluniverse_napari_app.algorithms.native_runtime import CellLumenRuntime, runtime_for_config
from celluniverse_napari_app.runtime.portable_config import (
    ENV_ML_PYTHON, PYTHON_URI, SCHEMA, discover_ml_python,
    locate_cpp_root, materialize_config, resolve_resource, sha256,
    _probe_python,
)
import test_auto_detection_receipt as receipt_fixtures


class PortableConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.cpp = self.root / "installed" / "C++"
        (self.cpp / "config").mkdir(parents=True)
        self.binary = self.cpp / "runtime" / "stage" / "celluniverse"
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"verified native fixture")
        self.binary.chmod(0o755)
        self.model = self.binary.parent / "model.pt"
        self.model.write_bytes(b"verified model fixture")
        self.document = {
            "studio_runtime": {"schema": SCHEMA, "binaryPath": "celluniverse://runtime/stage/celluniverse",
                               "binarySha256": sha256(self.binary)},
            "cell_lumen": {"threshold": 0.41},
            "diagnostic": {"model": "celluniverse://runtime/stage/model.pt"},
        }
        self.config = self.cpp / "config" / "original.yaml"
        self.config.write_text(yaml.safe_dump(self.document))
        self.runtime = CellLumenRuntime(self.root / "obsolete_backend", self.root / "default.yaml",
                                       self.root / "fallback.yaml", None, "old app bundle")
        env = patch.dict(os.environ, {"CELL_GENESIS_CPP_ROOT": str(self.cpp)})
        env.start()
        self.addCleanup(env.stop)
        self.out = self.root / "run"
        self.out.mkdir()
        self.raw = self.root / "raw.tif"
        self.raw.write_bytes(b"raw fixture")

    def moved(self):
        moved = self.root / "Downloads" / "unrelated" / "renamed.yaml"
        moved.parent.mkdir(parents=True)
        shutil.move(str(self.config), moved)
        return moved

    def test_moved_renamed_yaml_binds_backend_and_preserves_algorithm(self):
        moved = self.moved()
        original = moved.read_bytes()
        runtime = runtime_for_config(self.runtime, moved)
        self.assertEqual(runtime.binary, self.binary)
        args = runtime.process_arguments(self.raw, self.out, moved, self.out / "initial.csv")
        resolved = Path(args[3])
        self.assertNotEqual(resolved, moved)
        run_doc = yaml.safe_load(resolved.read_text())
        self.assertEqual(run_doc["cell_lumen"], self.document["cell_lumen"])
        self.assertEqual(run_doc["diagnostic"]["model"], str(self.model))
        self.assertEqual(moved.read_bytes(), original)
        receipt = prepare_auto_detection_receipt(runtime.binary, moved, self.raw, self.out,
                                                  resolved_config_path=resolved, write=False)
        self.assertTrue(receipt["can_run"], receipt["details"])
        self.assertEqual(receipt["pins"][str(moved)], sha256(moved))
        self.assertEqual(receipt["pins"][str(resolved)], sha256(resolved))

    def test_missing_or_changed_backend_never_uses_old_app_backend(self):
        moved = self.moved()
        self.binary.write_bytes(b"wrong backend")
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            runtime_for_config(self.runtime, moved)
        self.binary.unlink()
        with self.assertRaises(FileNotFoundError):
            runtime_for_config(self.runtime, moved)

    def test_missing_resource_blocks_materialization(self):
        moved = self.moved()
        self.model.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "resource is missing"):
            materialize_config(moved, self.out)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_resolved_algorithm_or_model_cannot_change_unnoticed(self):
        moved = self.moved()
        resolved = materialize_config(moved, self.out)
        run_doc = yaml.safe_load(resolved.read_text())
        run_doc["cell_lumen"]["threshold"] = 0.99
        resolved.write_text(yaml.safe_dump(run_doc))
        receipt = prepare_auto_detection_receipt(self.binary, moved, self.raw, self.out,
                                                  resolved_config_path=resolved, write=False)
        self.assertFalse(receipt["can_run"])
        self.assertIn("Resolved config differs", receipt["details"])

    def test_portable_receipt_requires_materialized_config_and_correct_backend(self):
        moved = self.moved()
        receipt = prepare_auto_detection_receipt(self.binary, moved, self.raw, self.out, write=False)
        self.assertFalse(receipt["can_run"])
        resolved = materialize_config(moved, self.out)
        wrong = self.root / "old_binary"
        wrong.write_bytes(b"old backend")
        receipt = prepare_auto_detection_receipt(wrong, moved, self.raw, self.out,
                                                  resolved_config_path=resolved, write=False)
        self.assertFalse(receipt["can_run"])
        self.assertIn("Backend differs", receipt["details"])

    def test_no_resource_escape_or_silent_root_fallback(self):
        with self.assertRaises(ValueError):
            resolve_resource("celluniverse://runtime/../../outside", self.cpp)
        with patch.dict(os.environ, {"CELL_GENESIS_CPP_ROOT": str(self.root / "missing")}):
            with self.assertRaises(FileNotFoundError):
                locate_cpp_root()

    def test_invalid_explicit_python_does_not_fall_back(self):
        with patch.dict(os.environ, {ENV_ML_PYTHON: str(self.root / "missing_python")}):
            with self.assertRaisesRegex(ValueError, "No compatible ML Python"):
                discover_ml_python()

    def test_optimized_python_cannot_disable_model_integrity_assertions(self):
        executable = Path(sys.executable).resolve()
        info = executable.stat()
        # Native workers use -E, so reject the optimization intent before the
        # probe rather than relying on environment flags reaching Python.
        with patch.dict(os.environ, {"PYTHONOPTIMIZE": "1"}):
            with patch("celluniverse_napari_app.runtime.portable_config._probe_python", return_value=(True, "")):
                with self.assertRaisesRegex(ValueError, "requires assertions enabled"):
                    discover_ml_python()

    def test_dependency_roots_are_not_enough_when_compiled_scipy_is_broken(self):
        fake_modules = self.root / "incompatible_modules"
        fake_modules.mkdir()
        for name in ("torch", "cv2", "numpy", "yaml"):
            (fake_modules / (name + ".py")).write_text("")
        (fake_modules / "scipy" / "spatial").mkdir(parents=True)
        (fake_modules / "scipy" / "__init__.py").write_text("")
        (fake_modules / "scipy" / "spatial" / "__init__.py").write_text(
            "raise ValueError('numpy.dtype size changed: incompatible compiled module')\n")
        wrapper = self.root / "incompatible_python"
        # A shebang cannot name an interpreter whose path contains spaces.
        payload = self.root / "incompatible_probe.py"
        payload.write_text("import sys\n" +
                           f"sys.path.insert(0, {str(fake_modules)!r})\n" +
                           "exec(sys.argv[-1])\n")
        wrapper.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + " " +
                           shlex.quote(str(payload)) + ' "$@"\n')
        wrapper.chmod(0o755)
        info = wrapper.stat()
        ok, detail = _probe_python(str(wrapper), info.st_mtime_ns, info.st_size)
        self.assertFalse(ok)
        self.assertIn("numpy.dtype size changed", detail)

    def test_auxiliary_prior_is_pinned_and_changed_bytes_are_rejected(self):
        reference = "celluniverse://runtime/stage/model.pt"
        self.document["studio_runtime"]["resourceSha256"] = {reference: sha256(self.model)}
        self.config.write_text(yaml.safe_dump(self.document))
        resolved = materialize_config(self.config, self.out)
        receipt = prepare_auto_detection_receipt(self.binary, self.config, self.raw, self.out,
                                                  resolved_config_path=resolved, write=False)
        self.assertTrue(receipt["can_run"], receipt["details"])
        self.assertEqual(receipt["pins"][str(self.model)], sha256(self.model))
        self.model.write_bytes(b"wrong prior fixture")
        with self.assertRaisesRegex(ValueError, "resource checksum differs"):
            materialize_config(self.config, self.out)

    def test_python_uri_is_resolved_once_without_changing_source(self):
        self.document["cell_lumen"]["pythonPath"] = PYTHON_URI
        self.config.write_text(yaml.safe_dump(self.document))
        with patch("celluniverse_napari_app.runtime.portable_config.discover_ml_python", return_value=Path(sys.executable)):
            resolved = materialize_config(self.config, self.out)
        self.assertEqual(yaml.safe_load(resolved.read_text())["cell_lumen"]["pythonPath"], sys.executable)
        self.assertIn(PYTHON_URI, self.config.read_text())


class PortableModelReceiptTests(unittest.TestCase):
    def setUp(self):
        self.fixture = receipt_fixtures.ReceiptTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        f.binary.chmod(0o755)
        f.document["studio_runtime"] = {"schema": SCHEMA, "binaryPath": "celluniverse://backend",
                                         "binarySha256": sha256(f.binary)}
        from celluniverse_napari_app.algorithms.auto_detection_receipt import COMPONENTS
        for name, camel in COMPONENTS.items():
            f.ctl[camel + "Path"] = "celluniverse://" + f.assets[name].relative_to(f.root).as_posix()
        f.save_yaml()
        env = patch.dict(os.environ, {"CELL_GENESIS_CPP_ROOT": str(f.root)})
        env.start()
        self.addCleanup(env.stop)
        moved_dir = f.root / "moved"
        moved_dir.mkdir()
        f.config = Path(shutil.move(str(f.config), moved_dir / "different name.yaml"))

    def preflight(self):
        f = self.fixture
        resolved = materialize_config(f.config, f.out)
        return prepare_auto_detection_receipt(f.binary, f.config, f.raw, f.out,
                                               resolved_config_path=resolved, write=False)

    def test_all_model_and_package_hashes_survive_yaml_move(self):
        receipt = self.preflight()
        self.assertTrue(receipt["can_run"], receipt["details"])
        self.assertEqual(receipt["model_bindings"][0]["checkpoint_path"], str(self.fixture.assets["checkpoint"].resolve()))

    def test_wrong_model_prevents_dispatch_after_yaml_move(self):
        self.fixture.assets["checkpoint"].write_bytes(b"unrelated checkpoint")
        receipt = self.preflight()
        self.assertFalse(receipt["can_run"])
        self.assertIn("checkpoint checksum differs", receipt["details"])


if __name__ == "__main__":
    unittest.main()
