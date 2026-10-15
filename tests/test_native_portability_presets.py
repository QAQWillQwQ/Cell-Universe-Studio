from __future__ import annotations
import copy
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_platform_presets.py"
spec = importlib.util.spec_from_file_location("prepare_platform_presets", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def macho(data=b"test"):
    return b"\xcf\xfa\xed\xfe" + struct.pack("<I", 0x0100000C) + data


def windows(data=b"test"):
    return b"MZ" + bytes(58) + struct.pack("<I", 64) + b"PE\0\0" + struct.pack("<H", 0x8664) + data


class PlatformPresetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "algorithms"
        self.root.mkdir()
        self.config = self.root / "config/Yaml_Cell_Illuminate"
        self.config.mkdir(parents=True)
        self.binary = Path(self.temporary.name) / "new.exe"
        self.ledger = Path(self.temporary.name) / "ledger.exe"
        self.binary.write_bytes(windows(b"new backend"))
        self.ledger.write_bytes(windows(b"new ledger"))
        self.native_uri = self.add("runtime/old/celluniverse", macho(b"old backend"))
        self.old_ledger_uri = self.add("runtime/old/ledger", macho(b"old ledger"))
        self.g2 = {"studio_runtime": {"schema": "cell_lumen_portable_runtime_v1",
            "binaryPath": self.native_uri, "binarySha256": self.hash(self.native_uri)},
            "unified_density_profile_yaml": {"status": "VERIFIED", "name": "G2"},
            "cell_lumen": {"neuralController": self.controller("selection", True)}}
        self.g2["profiles"] = {"pavac": {"cell_lumen": copy.deepcopy(self.g2["cell_lumen"])}}
        self.write_yaml(module.G2_NAME, self.g2)
        self.write_yaml("brightness.yaml", {"studio_runtime": copy.deepcopy(self.g2["studio_runtime"]),
                                            "cell_lumen": {"someParameter": 4.5}})
        legacy = copy.deepcopy(self.g2)
        legacy["cell_lumen"] = {"neuralController": self.controller("legacy", False)}
        legacy.pop("profiles")
        self.write_yaml("legacy.yaml", legacy)
        runtime = self.add("scripts/hayes.py", b"# exact Hayes source")
        g2_uri = module.PREFIX + "config/Yaml_Cell_Illuminate/" + module.G2_NAME
        self.write_yaml("hayes.yaml", {"hayes_demo": {"schema": "celluniverse_hayes_demo_v1",
            "runtime": {"path": runtime, "sha256": self.hash(runtime)},
            "binary": {"path": self.native_uri, "sha256": self.hash(self.native_uri)},
            "source_config": {"path": g2_uri, "sha256": self.hash(g2_uri)},
            "optimization": {"motion_weight": .01}}})
        self.originals = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

    def tearDown(self):
        self.temporary.cleanup()

    def add(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return module.PREFIX + relative

    def hash(self, uri):
        return module.digest((self.root / module.resource_relative(uri)).read_bytes())

    def write_yaml(self, name, document):
        (self.config / name).write_text(yaml.safe_dump(document), encoding="utf-8")

    def controller(self, name, selection):
        runtime = self.add(f"runtime/{name}/native_runtime.py", ("# exact " + name).encode())
        controller = {"enabled": True, "pythonPath": module.PYTHON_URI,
                      "runtimePath": runtime, "runtimeSha256": self.hash(runtime),
                      "ledgerPath": self.old_ledger_uri, "ledgerSha256": self.hash(self.old_ledger_uri)}
        components = {"ledger": self.hash(self.old_ledger_uri)}
        for stem, key in (("checkpoint", "checkpoint"), ("normalizer", "normalizer"),
                          ("endpointMarker", "endpoint_marker"), ("shapeSettings", "shape_settings"),
                          ("trainingDomain", "training_domain")):
            uri = self.add(f"runtime/{name}/{stem}.json", ("exact " + stem).encode())
            controller[stem + "Path"], controller[stem + "Sha256"] = uri, self.hash(uri)
            components[key] = self.hash(uri)
        package = {"schema": "cell_lumen_selection_package_v1" if selection else "native_neural_package_actual_views_v3",
                   "production_eligible": False,
                   "files": {f"{name}/native_runtime.py" if selection else "native_runtime.py": self.hash(runtime)}}
        if selection:
            package["components"] = components
        uri = self.add(f"runtime/{name}/package_manifest.json", module.encode_json(package))
        controller["packageManifestPath"], controller["packageManifestSha256"] = uri, self.hash(uri)
        return controller

    def prepare(self):
        return module.prepare(self.root, self.binary, self.ledger)

    def test_candidates_resolve_exact_resources_and_keep_history(self):
        result = self.prepare()
        self.assertEqual(result["target"], "windows_x86_64")
        self.assertEqual(result["candidate_count"], 4)
        resources = module.Resources(self.root)
        docs = {}
        for name, path in result["candidates"].items():
            docs[name] = yaml.safe_load(Path(path).read_text())
            module.validate_document(docs[name], resources)
            self.assertEqual(docs[name]["platform_candidate"]["status"], module.STATUS)
            self.assertFalse(docs[name]["platform_candidate"]["recommended"])
        g2 = docs[module.G2_NAME]
        ctrl = g2["cell_lumen"]["neuralController"]
        old = self.g2["cell_lumen"]["neuralController"]
        for key in ("checkpoint", "normalizer", "endpointMarker", "runtime", "shapeSettings", "trainingDomain"):
            self.assertEqual(ctrl[key + "Path"], old[key + "Path"])
            self.assertEqual(ctrl[key + "Sha256"], old[key + "Sha256"])
        self.assertEqual(ctrl["ledgerSha256"], module.digest(self.ledger.read_bytes()))
        manifest = json.loads(resources.read(ctrl["packageManifestPath"]))
        self.assertFalse(manifest["production_eligible"])
        self.assertEqual(manifest["components"]["ledger"], ctrl["ledgerSha256"])
        self.assertEqual(g2["profiles"]["pavac"]["cell_lumen"]["neuralController"], ctrl)
        hayes = docs["hayes.yaml"]["hayes_demo"]
        self.assertEqual(resources.read(hayes["source_config"]["path"]), Path(result["candidates"][module.G2_NAME]).read_bytes())
        self.assertEqual(hayes["source_config"]["sha256"], module.digest(resources.read(hayes["source_config"]["path"])))
        for path, data in self.originals.items():
            self.assertEqual((self.root / path).read_bytes(), data)
        self.assertEqual(self.prepare(), result)

    def test_existing_candidate_tampering_is_not_overwritten(self):
        result = self.prepare()
        changed = Path(result["candidates"][module.G2_NAME])
        changed.write_text("tampered", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "immutable candidate differs"):
            self.prepare()
        self.assertEqual(changed.read_text(), "tampered")

    def test_rejects_source_hash_mismatch_before_writing_candidates(self):
        (self.root / module.resource_relative(self.g2["cell_lumen"]["neuralController"]["checkpointPath"])).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.prepare()
        self.assertFalse(list((self.root / "runtime").glob("platform_*")))

    def test_rejects_mixed_native_platforms(self):
        self.ledger.write_bytes(macho())
        with self.assertRaisesRegex(ValueError, "different platforms"):
            self.prepare()
        self.assertFalse(list((self.root / "runtime").glob("platform_*")))

    def test_changed_build_creates_separate_candidates(self):
        first = self.prepare()
        self.binary.write_bytes(windows(b"another backend"))
        second = self.prepare()
        self.assertNotEqual(first["directory"], second["directory"])
        self.assertTrue(Path(first["provenance"]).is_file())
        self.assertTrue(Path(second["provenance"]).is_file())

    def test_windows_dlls_are_frozen_and_affect_candidate_identity(self):
        library = self.binary.parent / "opencv_world.dll"
        library.write_bytes(windows(b"opencv library"))
        first = self.prepare()
        staged = Path(first["directory"]) / "native/opencv_world.dll"
        self.assertEqual(staged.read_bytes(), library.read_bytes())
        provenance = json.loads(Path(first["provenance"]).read_text())
        self.assertEqual(provenance["native_dependencies"][library.name], module.digest(library.read_bytes()))
        library.write_bytes(windows(b"updated opencv library"))
        second = self.prepare()
        self.assertNotEqual(first["directory"], second["directory"])
        self.assertNotEqual(staged.read_bytes(), library.read_bytes())

    def test_output_symlink_cannot_escape_algorithm_root(self):
        outside = Path(self.temporary.name) / "outside"
        outside.mkdir()
        # Move the original resources outside and resolve all reads through a
        # symlink; input validation must reject this before publishing anything.
        (self.root / "runtime").rename(outside / "runtime")
        (self.root / "runtime").symlink_to(outside / "runtime", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "escaped resource"):
            self.prepare()
        self.assertFalse(list((outside / "runtime").glob("platform_*")))


if __name__ == "__main__":
    unittest.main()
