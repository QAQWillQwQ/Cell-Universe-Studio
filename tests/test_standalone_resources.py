"""Single checkout validation, including moved YAMLs and incompatible binaries."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

import yaml

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("standalone_setup", REPO / "scripts/setup_standalone.py")
setup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup)


class StandaloneResourcesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = REPO / "algorithms/CellLumen"

    def test_clone_check_rejects_local_only_assets_and_unexpanded_lfs(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary).resolve()
            root = repo / "algorithms/CellLumen"
            root.mkdir(parents=True)
            (root / "SOURCE_IMPORT.json").write_text(json.dumps({"files": {"source.cpp": "initial import hash"}}))
            (root / "portable_releases_manifest.json").write_text(json.dumps({"files": {"model.pt": {"sha256": "model hash"}}}))
            (root / "source.cpp").write_text("reviewed platform source")
            (root / "model.pt").write_bytes(b"actual model data")
            tracked = [p.relative_to(repo).as_posix() for p in root.iterdir() if p.name != "model.pt"]

            def git_output(command, **kwargs):
                if "rev-parse" in command:
                    return str(repo) + "\n"
                return ("\0".join(tracked) + "\0").encode("utf-8")

            with patch.object(setup.subprocess, "check_output", side_effect=git_output):
                report = setup.check_tracked_algorithm_resources(repo, root)
                self.assertFalse(report["passed"])
                self.assertIn("not tracked", " ".join(report["errors"]))
                tracked.append("algorithms/CellLumen/model.pt")
                self.assertTrue(setup.check_tracked_algorithm_resources(repo, root)["passed"])
                (root / "model.pt").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:123\n")
                report = setup.check_tracked_algorithm_resources(repo, root)
                self.assertFalse(report["passed"])
                self.assertIn("Unexpanded Git LFS pointer", " ".join(report["errors"]))

    def test_all_published_presets_and_transitive_models_are_local_and_pinned(self):
        report = setup.check_resources(self.root)
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual(len(report["presets"]), 7)
        self.assertGreater(report["hash_checks"], 200)
        for preset in report["presets"]:
            for resource in preset["resources"]:
                self.assertTrue(Path(resource).is_relative_to(self.root))
        checkpoint = self.root / "runtime/cell_lumen_g2_expanded108_s300r300/cell_lumen_selection_v2/selection300_relation300.pt"
        self.assertEqual(setup.sha256(checkpoint), "3258c35b6b89acd3447f65e3817d512bf06e491857dc4fbbb317f5a49b6aacd0")

    def test_two_primary_presets_keep_exact_original_identity_and_distinct_backends(self):
        folder = self.root / 'config/Yaml_Cell_Illuminate'
        expected = {
            '🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v3.yaml':
                ('16610aaecc864ae2a255bd0718e0924f516ae45bcabcad03d52884d46f4f2e0e',
                 'celluniverse://runtime/cell_lumen_legacy_stage_native/celluniverse'),
            'Cell_illuminate_G2GeometrySelectionRelation_20261004.1522.yaml':
                ('7f99b2b9ed19bb5c9f013bfef84a8849e67af3d75fa5cf988183fea86be1e1e7',
                 'celluniverse://runtime/cell_lumen_g2_expanded108_s300r300/native/celluniverse'),
        }
        with tempfile.TemporaryDirectory() as temporary:
            for index, (name, (digest, backend)) in enumerate(expected.items()):
                with self.subTest(preset=name):
                    preset = folder / name
                    self.assertEqual(setup.sha256(preset), digest)
                    document = yaml.safe_load(preset.read_text(encoding='utf-8'))
                    self.assertEqual(document['studio_runtime']['binaryPath'], backend)
                    controller = document['cell_lumen'].get('neuralController', {})
                    self.assertEqual(bool(controller.get('enabled')), 'G2Geometry' in name)
                    moved = Path(temporary) / f'renamed independent preset {index}.yaml'
                    moved.write_bytes(preset.read_bytes())
                    report = setup.check_preset(moved, self.root)
                    self.assertTrue(report['passed'], report['errors'])

    def test_copied_resource_tree_and_moved_g2_do_not_need_parent_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            independent = (tmp / "Team checkout" / "algorithms" / "CellLumen").resolve()
            manifest = json.loads((self.root / "portable_releases_manifest.json").read_text())
            for name in ["portable_releases_manifest.json", *manifest["files"]]:
                source = self.root / name
                target = independent / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            outside = tmp / "Downloads" / "renamed model.yaml"
            outside.parent.mkdir()
            original = independent / "config/Yaml_Cell_Illuminate/Cell_illuminate_G2GeometrySelectionRelation_20261004.1522.yaml"
            outside.write_bytes(original.read_bytes())
            snapshot = outside.read_bytes()
            with patch.dict("os.environ", {"CELL_GENESIS_CPP_ROOT": str(tmp / "does not exist"),
                                           "CELLUNIVERSE_CPP_ROOT": str(tmp / "also absent")}):
                report = setup.check_preset(outside, independent)
            self.assertTrue(report["passed"], report["errors"])
            self.assertEqual(outside.read_bytes(), snapshot)
            self.assertTrue(all(Path(p).is_relative_to(independent) for p in report["resources"]))
            # Corrupt a dependency, not merely the selected YAML.
            model = independent / "runtime/cell_lumen_g2_expanded108_s300r300/cell_lumen_selection_v2/model.py"
            model.write_text("changed architecture\n")
            report = setup.check_preset(outside, independent)
            self.assertFalse(report["passed"])
            self.assertTrue(any("SHA256 mismatch" in error and "model.py" in error for error in report["errors"]))

    def test_missing_registered_preset_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "portable_releases_manifest.json").write_text(json.dumps({"presets": ["missing.yaml"], "files": {}}))
            report = setup.check_resources(root)
            self.assertFalse(report["passed"])
            self.assertIn("missing.yaml", " ".join(report["errors"]))

    def test_ledger_yaml_and_package_manifest_must_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "runtime/stage/model/package_manifest.json"
            package.parent.mkdir(parents=True)
            ledger = package.parent / "ledger"
            ledger.write_bytes(b"new platform executable")
            package.write_text(json.dumps({"schema": "cell_lumen_selection_package_v1", "files": {},
                                           "components": {"ledger": "0" * 64}}))
            doc = {"studio_runtime": {"schema": "cell_lumen_portable_runtime_v1"},
                   "cell_lumen": {"neuralController": {
                       "packageManifestPath": "celluniverse://runtime/stage/model/package_manifest.json",
                       "packageManifestSha256": setup.sha256(package),
                       "ledgerPath": "celluniverse://runtime/stage/model/ledger", "ledgerSha256": setup.sha256(ledger)}}}
            preset = root / "model.yaml"
            preset.write_text(yaml.safe_dump(doc))
            report = setup.check_preset(preset, root)
            self.assertFalse(report["passed"])
            self.assertTrue(any("Package component pin" in error for error in report["errors"]))

    def test_paths_cannot_escape_local_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for uri in ("celluniverse://runtime/../../secret", "celluniverse://runtime/%2e%2e/%2e%2e/secret",
                        "celluniverse://runtime/a?outside=true", "file:///secret"):
                with self.assertRaises(ValueError):
                    setup.resource_path(root, uri)
            for relative in ("/outside", "../outside", "C:\\outside"):
                with self.assertRaises(ValueError):
                    setup.local_path(root, relative)

    def test_historical_macos_backend_is_rejected_on_windows(self):
        native = self.root / "runtime/cell_lumen_g2_expanded108_s300r300/native/celluniverse"
        windows = setup.inspect_native(native, "Windows", "AMD64")
        self.assertFalse(windows["compatible"])
        self.assertIn("verified platform binding", windows["reason"])
        mac = setup.inspect_native(native, "Darwin", "arm64")
        self.assertTrue(mac["compatible"])
        intel = setup.inspect_native(native, "Darwin", "x86_64")
        self.assertFalse(intel["compatible"])

    def test_windows_header_detection_checks_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            native = Path(tmp) / "backend.exe"
            head = bytearray(128)
            head[:2] = b"MZ"
            struct.pack_into("<I", head, 60, 64)
            head[64:68] = b"PE\0\0"
            struct.pack_into("<H", head, 68, 0x8664)
            native.write_bytes(head)
            self.assertTrue(setup.inspect_native(native, "Windows", "AMD64")["compatible"])
            self.assertFalse(setup.inspect_native(native, "Windows", "arm64")["compatible"])

    def test_build_only_creates_current_source_targets_and_keeps_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = root / "build/Release"
            release.mkdir(parents=True)
            historical = root / "runtime/pinned"
            historical.parent.mkdir()
            historical.write_bytes(b"unchanged historical backend")
            for name in ("celluniverse.exe", "standalone_candidate_ledger_audit.exe"):
                (release / name).write_bytes(b"new generated Windows executable")
            with patch.object(setup.shutil, "which", return_value="cmake"), patch.object(setup.subprocess, "run") as run, patch.object(setup.os, "name", "nt"):
                report = setup.build_native(root, ["-DOpenCV_DIR=/development/opencv"], 2)
            self.assertEqual(run.call_count, 2)
            configure = run.call_args_list[0].args[0]
            self.assertIn(str(setup.REPO / "native"), configure)
            self.assertIn(f"-DCELLUNIVERSE_CPP_ROOT={root}", configure)
            self.assertIn(str(root / "build"), configure)
            self.assertIn("standalone_candidate_ledger_audit", run.call_args_list[1].args[0])
            self.assertFalse(report["historical_presets_rebound"])
            self.assertEqual(historical.read_bytes(), b"unchanged historical backend")
            for name in ("celluniverse.exe", "standalone_candidate_ledger_audit.exe"):
                self.assertEqual((root / "build" / name).read_bytes(), (release / name).read_bytes())

    def test_successful_cmake_without_executables_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(setup.shutil, "which", return_value="cmake"), patch.object(setup.subprocess, "run"):
            with self.assertRaisesRegex(RuntimeError, "expected executable"):
                setup.build_native(Path(tmp), [], 2)


if __name__ == "__main__":
    unittest.main()
