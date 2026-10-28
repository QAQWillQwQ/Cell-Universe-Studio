"""Frozen dispatch must use its own payload without weakening source pins."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import unittest
from unittest.mock import patch

from celluniverse_napari_app.algorithms import native_runtime
from celluniverse_napari_app.runtime import paths, portable_config as portable


class FrozenAlgorithmRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "algorithms" / "CellLumen"
        self.resource = self.root / "runtime" / "native"
        self.resource.parent.mkdir(parents=True)
        self.resource.write_bytes(b"relocated library reference")
        self.original = hashlib.sha256(b"original library reference").hexdigest()
        self.actual = portable.sha256(self.resource)
        self.manifest = {
            "schema": "cell_genesis_bundle_artifacts_v1", "platform": sys.platform,
            "machine": platform.machine(), "production_eligible": False,
            "files": {"runtime/native": {"source_sha256": self.original,
                "packaged_sha256": self.actual, "kind": "dependency_relocation"}},
        }
        self.save()

    def save(self):
        (self.root / "bundle_artifacts.json").write_text(json.dumps(self.manifest))

    def frozen(self):
        return patch.multiple(sys, frozen=True, _MEIPASS=str(self.base), create=True)

    def test_mapping_cannot_override_source_checkout_hash(self):
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            portable.artifact_digest(self.resource, self.original, self.root)

    def test_frozen_relocation_checks_both_hashes_and_platform(self):
        with self.frozen():
            self.assertEqual(portable.artifact_digest(self.resource, self.original, self.root), self.actual)
            with self.assertRaises(ValueError):
                portable.artifact_digest(self.resource, "0" * 64, self.root)
            self.manifest["platform"] = "different platform"
            self.save()
            with self.assertRaises(ValueError):
                portable.artifact_digest(self.resource, self.original, self.root)
            self.manifest["platform"] = sys.platform
            self.save()
            self.resource.write_bytes(b"changed after packaging")
            with self.assertRaises(ValueError):
                portable.artifact_digest(self.resource, self.original, self.root)

    def test_new_backend_rebuild_is_not_an_allowed_relocation(self):
        self.manifest["files"]["runtime/native"]["kind"] = "platform_rebuild"
        self.save()
        with self.frozen(), self.assertRaises(ValueError):
            portable.artifact_digest(self.resource, self.original, self.root)

    def test_frozen_interpreter_ignores_host_overrides(self):
        exe = self.base / "CellGenesisStudio"
        with self.frozen(), patch.object(sys, "executable", str(exe)), \
                patch.dict(os.environ, {portable.ENV_ML_PYTHON: "/host/python"}):
            candidates = list(portable._python_candidates())
        self.assertEqual(candidates, [exe.with_name("CellGenesisWorker" + (".exe" if os.name == "nt" else ""))])

    def test_venv_python_symlink_keeps_environment_path(self):
        executable = self.base / "venv" / "bin" / "python"
        executable.parent.mkdir(parents=True)
        executable.symlink_to(sys.executable)
        with patch.dict(os.environ, {portable.ENV_ML_PYTHON: str(executable), "PYTHONOPTIMIZE": "0"}), \
                patch.object(portable, "_probe_python", return_value=(True, "")) as probe:
            self.assertEqual(portable.discover_ml_python(), executable)
            self.assertEqual(probe.call_args.args[0], str(executable))

    def test_frozen_run_config_adapts_ledger_pin_without_modifying_document(self):
        self.resource.chmod(0o755)
        document = {
            "studio_runtime": {"schema": portable.SCHEMA,
                "binaryPath": "celluniverse://runtime/native", "binarySha256": self.original},
            "cell_lumen": {"neuralController": {"ledgerPath": "celluniverse://runtime/native",
                "ledgerSha256": self.original}},
        }
        with self.frozen():
            resolved = portable.resolve_document(document, cpp_root=self.root)
        self.assertEqual(resolved["cell_lumen"]["neuralController"]["ledgerSha256"], self.actual)
        self.assertEqual(document["cell_lumen"]["neuralController"]["ledgerSha256"], self.original)
        self.assertEqual(resolved["studio_runtime"], document["studio_runtime"])

    def test_frozen_default_uses_payload_not_legacy_app_helpers(self):
        (self.root / "config").mkdir()
        with self.frozen(), patch.dict(os.environ, {paths.ENV_CPP_ROOT: str(self.root)}):
            runtime = native_runtime.discover_cell_lumen_runtime(
                environ={native_runtime.ENV_BINARY: "/host/other_backend"}, module_path=self.base / "celluniverse_napari_app" / "native_runtime.py",
                argv0=Path("/Applications/Studio.app/Contents/MacOS/CellGenesisStudio"))
        self.assertEqual(runtime.binary, self.root / "build" / paths.executable_name("celluniverse"))


if __name__ == "__main__":
    unittest.main()


class MacBundleResourceTests(unittest.TestCase):
    def test_internal_data_link_allowed_but_external_link_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            frameworks = base / 'Studio.app/Contents/Frameworks'
            root = frameworks / 'algorithms/CellLumen'
            resources = base / 'Studio.app/Contents/Resources/algorithms/CellLumen'
            root.mkdir(parents=True); resources.mkdir(parents=True)
            target = resources / 'script.py'; target.write_text('pass')
            (root / 'script.py').symlink_to(target)
            outside = base / 'outside.py'; outside.write_text('pass')
            (resources / 'escape.py').symlink_to(outside)
            (root / 'escape.py').symlink_to(resources / 'escape.py')
            with patch.multiple(sys, frozen=True, _MEIPASS=str(frameworks), create=True), patch.object(sys, 'platform', 'darwin'):
                self.assertEqual(portable.resolve_resource('celluniverse://script.py', root), target)
                with self.assertRaisesRegex(ValueError, 'cannot leave'):
                    portable.resolve_resource('celluniverse://escape.py', root)
            with self.assertRaisesRegex(ValueError, 'cannot leave'):
                portable.resolve_resource('celluniverse://script.py', root)
