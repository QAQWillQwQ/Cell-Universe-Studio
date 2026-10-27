from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("studio_windows_probe", ROOT / "packaging/windows/verify_candidate.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def pe(machine=0x8664):
    return b"MZ" + bytes(58) + struct.pack("<I", 64) + b"PE\0\0" + struct.pack("<H", machine)


class WindowsDistributionTests(unittest.TestCase):
    def test_pe_arch_rejects_macho_and_unsupported_cpus(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "app.exe"
            for machine, expected in ((0x8664, "x64"), (0xAA64, "arm64")):
                path.write_bytes(pe(machine))
                self.assertEqual(probe.pe_arch(path), expected)
            for data in (b"\xcf\xfa\xed\xfe" + bytes(70), pe(0x14C), b"MZ" + bytes(70)):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    probe.pe_arch(path)

    def test_runtime_path_and_python_overrides_are_removed(self):
        environment = probe.clean_environment(Path("C:/portable/Studio"), {
            "Path": "C:/developer/Python;C:/vcpkg/bin", "SYSTEMROOT": "C:/Windows", "HOME": "profile",
            "PYTHONHOME": "C:/developer", "pythonpath": "leak", "QT_PLUGIN_PATH": "C:/Qt",
            "CELLUNIVERSE_PYTHON": "C:/Python/python.exe", "CELL_GENESIS_CELL_LUMEN_BINARY": "external.exe"})
        self.assertNotIn("developer", environment["PATH"])
        self.assertNotIn("Path", environment)
        self.assertNotIn("vcpkg", environment["PATH"])
        self.assertNotIn("PYTHONHOME", environment)
        self.assertNotIn("pythonpath", environment)
        self.assertNotIn("QT_PLUGIN_PATH", environment)
        self.assertNotIn("CELLUNIVERSE_PYTHON", environment)
        self.assertNotIn("CELL_GENESIS_CELL_LUMEN_BINARY", environment)
        self.assertEqual(environment["PYTHONNOUSERSITE"], "1")
        self.assertEqual(environment["HOME"], "profile")

    def manifest(self, root):
        (root / "frame.tif").write_bytes(b"tiff fixture")
        (root / "reference.csv").write_bytes(b"x,y,z\n1,2,3\n")
        document = {"schema": probe.SCHEMA, "cases": [{"preset": "G2.yaml", "require_ml": True,
                    "tiff": "frame.tif", "reference_csv": "reference.csv"}]}
        for name in ("tiff", "reference_csv"):
            document["cases"][0][name + "_sha256"] = hashlib.sha256((root / document["cases"][0][name]).read_bytes()).hexdigest()
        path = root / "acceptance.json"
        path.write_text(json.dumps(document))
        return path, document

    def test_acceptance_requires_real_hashed_inputs_and_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            path, document = self.manifest(Path(directory))
            cases = probe.load_cases(path)
            self.assertTrue(cases[0]["require_ml"])
            self.assertEqual(cases[0]["reference_csv"].name, "reference.csv")
            (path.parent / "reference.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                probe.load_cases(path)

    def test_acceptance_refuses_implicit_ml_fallback_or_missing_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            path, document = self.manifest(Path(directory))
            document["cases"][0].pop("require_ml")
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "explicitly set require_ml"):
                probe.load_cases(path)
            document["cases"][0]["require_ml"] = False
            document["cases"][0].pop("reference_csv")
            path.write_text(json.dumps(document))
            with self.assertRaises(ValueError):
                probe.load_cases(path)

    def test_manifests_cannot_escape_their_fixture_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fixture").write_text("present")
            for value in ("../fixture", "/fixture", "C:/fixture", "folder\\fixture", "", None):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    probe.contained_file(root, value)
            self.assertEqual(probe.contained_file(root, "fixture"), (root / "fixture").resolve())

    def layout(self, bundle):
        relative = "runtime/platform_windows_x86_64_test"
        algorithms = bundle / "_internal/algorithms/CellLumen"
        provenance_path = algorithms / relative / "provenance.json"
        provenance_path.parent.mkdir(parents=True)
        provenance = {"status": "UNVERIFIED_PLATFORM_CANDIDATE", "production_eligible": False,
                      "target": "windows_x86_64", "historical_presets_changed": False, "candidates": {}}
        provenance_path.write_text(json.dumps(provenance))
        for path in (bundle / "Cell Universe Studio.exe", bundle / "CellGenesisWorker.exe",
                     algorithms / "build/celluniverse.exe", algorithms / "build/standalone_candidate_ledger_audit.exe",
                     provenance_path.parent / "native/celluniverse.exe", provenance_path.parent / "native/standalone_candidate_ledger_audit.exe"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pe())
        return relative, algorithms, provenance_path, provenance

    def test_layout_requires_both_bundled_and_default_windows_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory).resolve()
            relative, algorithms, provenance_path, provenance = self.layout(bundle)
            self.assertEqual(probe.candidate_layout(bundle, relative)[0], algorithms)
            (algorithms / "build/celluniverse.exe").write_bytes(pe(0xAA64))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                probe.candidate_layout(bundle, relative)

    def test_wrong_dll_architecture_fails_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory).resolve()
            relative, algorithms, provenance_path, provenance = self.layout(bundle)
            (provenance_path.parent / "native/opencv.dll").write_bytes(pe(0xAA64))
            with self.assertRaisesRegex(ValueError, "Native DLL"):
                probe.candidate_layout(bundle, relative)

    def test_layout_cannot_promote_experiment_to_verified_historical_release(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory).resolve()
            relative, algorithms, provenance_path, provenance = self.layout(bundle)
            provenance["production_eligible"] = True
            provenance_path.write_text(json.dumps(provenance))
            with self.assertRaisesRegex(ValueError, "experimental status"):
                probe.candidate_layout(bundle, relative)
            with self.assertRaisesRegex(ValueError, "explicit"):
                probe.candidate_layout(bundle, "runtime/historical_macos")

    def test_windows_ci_selects_generated_platform_and_keeps_real_acceptance_explicit(self):
        workflow = yaml.load((ROOT / ".github/workflows/standalone.yml").read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(workflow["on"]["workflow_dispatch"]["inputs"]["windows_acceptance_manifest"]["default"], "")
        steps = workflow["jobs"]["candidate"]["steps"]
        commands = "\n".join(step.get("run", "") for step in steps)
        self.assertIn("--platform-candidate", commands)
        self.assertIn("WINDOWS_PLATFORM_CANDIDATE", commands)
        self.assertIn("VCPKG_APPLOCAL_DEPS=ON", commands)
        self.assertIn("$nativeDlls | Copy-Item", commands)
        self.assertIn("--candidate-relative", commands)
        self.assertIn("git", commands)
        self.assertIn("--acceptance-manifest", commands)
        self.assertIn("https://download.pytorch.org/whl/cpu", commands)

    def test_msix_preserves_full_directory_and_requires_real_identity_and_architecture(self):
        script = (ROOT / "packaging/windows/make_msix.ps1").read_text()
        self.assertIn('[Parameter(Mandatory=$true)][string]$PublisherDisplayName', script)
        self.assertIn('[Parameter(Mandatory=$true)][string]$MaxVersionTested', script)
        self.assertNotIn('MaxVersionTested="10.0.26100.0"', script)
        self.assertIn("Assert-PeArchitecture (Join-Path $native", script)
        self.assertIn("Get-ChildItem -LiteralPath $AppFolder -Force | Copy-Item", script)
        self.assertIn("Output already exists", script)
        self.assertIn("output must be outside", script)
        self.assertIn("Join-Path $outputParent", script)
        self.assertIn("ReparsePoint", script)
        self.assertNotIn("/p $Output /o", script)
        self.assertNotIn("<PublisherDisplayName>CellUniverse", script)


if __name__ == "__main__":
    unittest.main()
