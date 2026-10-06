from pathlib import Path
import hashlib
import json
import tempfile
import unittest

from scripts.bundle_cell_lumen_releases import bundle_releases, LEGACY_RESOURCE_ALIASES


class ReleaseBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "C++"
        self.target = self.root / "app/Contents/Resources/CellLumen"

    def write(self, relative, content):
        path = self.source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_keeps_pins_and_sibling_modules_without_copying_unrelated_tree(self):
        self.write("config/Yaml_Cell_Illuminate/stage.yaml", "studio_runtime:\n  binaryPath: celluniverse://runtime/release/native/backend\nmodel: celluniverse://runtime/selection/package_manifest.json\npythonPath: celluniverse://python/ml\n")
        self.write("runtime/release/native/backend", "pinned executable")
        sibling = self.write("runtime/shared/model.py", "model source")
        self.write("runtime/selection/package_manifest.json", json.dumps({"schema": "cell_lumen_selection_package_v1", "files": {"shared/model.py": hashlib.sha256(sibling.read_bytes()).hexdigest()}}))
        self.write("runtime/selection/__init__.py", "")
        self.write("runtime/selection/__pycache__/model.pyc", "skip")
        self.write("runtime/unrelated/huge.bin", "skip")
        self.write("build/unused", "skip")
        result = bundle_releases(self.source, self.target)
        self.assertEqual(result["presets"], ["stage.yaml"])
        self.assertEqual((self.target / "runtime/shared/model.py").read_bytes(), sibling.read_bytes())
        self.assertEqual((self.target / "runtime/release/native/backend").read_text(), "pinned executable")
        self.assertTrue((self.target / "runtime/selection/__init__.py").is_file())
        self.assertFalse((self.target / "runtime/selection/__pycache__").exists())
        self.assertFalse((self.target / "runtime/unrelated").exists())
        self.assertFalse((self.target / "build").exists())

    def test_missing_resource_and_escape_are_rejected(self):
        preset = self.write("config/Yaml_Cell_Illuminate/stage.yaml", "runtime: celluniverse://runtime/missing/backend\n")
        with self.assertRaises(FileNotFoundError):
            bundle_releases(self.source, self.target)
        preset.write_text("runtime: celluniverse://../outside\n")
        with self.assertRaisesRegex(ValueError, "stay inside"):
            bundle_releases(self.source, self.target)

    def test_stale_manifest_rejects_a_changed_dependency(self):
        self.write("config/Yaml_Cell_Illuminate/stage.yaml", "model: celluniverse://runtime/model/package_manifest.json\n")
        self.write("runtime/model/code.py", "changed")
        self.write("runtime/model/package_manifest.json", json.dumps({"files": {"code.py": "0" * 64}}))
        with self.assertRaisesRegex(ValueError, "differs from its pin"):
            bundle_releases(self.source, self.target)

    def test_renamed_prior_keeps_legacy_bundle_path_and_exact_pin(self):
        legacy, renamed = next(iter(LEGACY_RESOURCE_ALIASES.items()))
        source = self.write(renamed, "verified prior CSV")
        expected = hashlib.sha256(source.read_bytes()).hexdigest()
        self.write("config/Yaml_Cell_Illuminate/stage.yaml", json.dumps({
            "studio_runtime": {"resourceSha256": {f"celluniverse://{legacy}": expected}},
            "initialPriorCsvPath": f"celluniverse://{legacy}",
        }))
        result = bundle_releases(self.source, self.target)
        self.assertEqual((self.target / legacy).read_bytes(), source.read_bytes())
        self.assertEqual(result["files"][legacy]["sha256"], expected)
        self.assertFalse((self.source / legacy).exists())
        source.write_text("changed prior CSV")
        with self.assertRaisesRegex(ValueError, "differs from its pin"):
            bundle_releases(self.source, self.target)

    def test_renamed_prior_requires_explicit_resource_pin(self):
        legacy, renamed = next(iter(LEGACY_RESOURCE_ALIASES.items()))
        self.write(renamed, "unverified prior CSV")
        self.write("config/Yaml_Cell_Illuminate/stage.yaml", json.dumps({
            "initialPriorCsvPath": f"celluniverse://{legacy}",
        }))
        with self.assertRaisesRegex(ValueError, "differs from its pin"):
            bundle_releases(self.source, self.target)


if __name__ == "__main__":
    unittest.main()
