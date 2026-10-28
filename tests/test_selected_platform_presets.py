"""Packaged platform candidates must be explicit, discoverable and honest."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from celluniverse_napari_app.algorithms import native_runtime as native


class SelectedPlatformPresetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.relative = "runtime/platform_windows_x86_64_test"
        self.selected = self.root / self.relative
        self.preset = self.selected / "presets/UNVERIFIED_G2.yaml"
        self.preset.parent.mkdir(parents=True)
        self.preset.write_text(
            "platform_candidate:\n  target: windows_x86_64\n"
            "  status: UNVERIFIED_PLATFORM_CANDIDATE\n"
            "  production_eligible: false\n", encoding="utf-8")
        self.provenance = {
            "schema": "cell_genesis_platform_candidates_v1",
            "target": "windows_x86_64", "status": "UNVERIFIED_PLATFORM_CANDIDATE",
            "production_eligible": False,
            "candidates": {"G2.yaml": {
                "path": "celluniverse://" + self.relative + "/presets/UNVERIFIED_G2.yaml",
                "sha256": hashlib.sha256(self.preset.read_bytes()).hexdigest(),
                "status": "UNVERIFIED_PLATFORM_CANDIDATE"}},
        }
        self.receipt = {"schema": "cell_genesis_selected_platform_candidate_v1",
                        "directory": self.relative, "default_source_preset": "G2.yaml"}
        self.runtime = native.CellLumenRuntime(
            self.root / "build/celluniverse.exe", self.root / "historical.yaml",
            self.root / "fallback.yaml", self.root / "initial.csv", "development tree")
        self.save_metadata()

    def save_metadata(self):
        (self.selected / "provenance.json").write_text(json.dumps(self.provenance), encoding="utf-8")
        (self.root / "selected_platform_candidate.json").write_text(json.dumps(self.receipt), encoding="utf-8")

    def selected_runtime(self):
        with patch.object(native.sys, "platform", "win32"), patch.object(native.platform, "machine", return_value="AMD64"):
            return native._selected_platform_runtime(self.runtime, self.root)

    def test_selected_default_and_menu_presets_keep_unverified_identity(self):
        runtime = self.selected_runtime()
        self.assertEqual(runtime.default_config, self.preset)
        self.assertEqual(runtime.preset_configs, (self.preset,))
        self.assertIn("unverified", runtime.source)
        self.assertIsNone(runtime.initial_prior)
        self.assertEqual(self.runtime.default_config, self.root / "historical.yaml")

    def test_no_receipt_keeps_historical_runtime_and_ignores_other_experiments(self):
        (self.root / "selected_platform_candidate.json").unlink()
        self.assertIs(self.selected_runtime(), self.runtime)

    def test_frozen_runtime_discovery_uses_packaged_selection(self):
        with patch.object(native.sys, "frozen", True, create=True), patch.object(
                native.sys, "_MEIPASS", str(self.root), create=True), patch.object(
                native.sys, "platform", "win32"), patch.object(
                native.platform, "machine", return_value="AMD64"), patch.object(
                native, "_runtime_from_development_tree", return_value=self.runtime):
            self.assertEqual(native.discover_cell_lumen_runtime({}).default_config, self.preset)

    def test_bad_target_status_and_hash_fail_closed(self):
        for key, value in (("production_eligible", True), ("target", "macos_arm64"), ("status", "VERIFIED")):
            original = self.provenance[key]
            self.provenance[key] = value
            self.save_metadata()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.selected_runtime()
            self.provenance[key] = original
        self.save_metadata()
        self.preset.write_text("changed: true\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.selected_runtime()

    def test_directory_traversal_and_missing_default_are_rejected(self):
        for directory in ("../runtime/platform_bad", "/runtime/platform_bad", "runtime/../platform_bad", "runtime\\platform_bad"):
            self.receipt["directory"] = directory
            self.save_metadata()
            with self.subTest(directory=directory), self.assertRaises(ValueError):
                self.selected_runtime()
        self.receipt["directory"] = self.relative
        self.receipt["default_source_preset"] = "missing.yaml"
        self.save_metadata()
        with self.assertRaises(ValueError):
            self.selected_runtime()

    def editor_method(self, name):
        source = Path(__file__).resolve().parents[1] / "src/celluniverse_napari_app/editor/initial_state_tool.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
        namespace = {"Path": Path, "os": os, "runtime_for_config": native.runtime_for_config,
                     "AUTO_CONFIG_SETTINGS_KEY": "auto_config"}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        return namespace[name]

    def test_menu_uses_explicit_presets_not_historical_folders(self):
        runtime = self.selected_runtime()
        editor = SimpleNamespace(_auto_detect_preset_config=self.preset, _cell_lumen_runtime=runtime)
        self.assertEqual(self.editor_method("_auto_detect_config_candidates")(editor), [self.preset])

    def test_incompatible_saved_binding_does_not_replace_selected_default(self):
        runtime = self.selected_runtime()
        old = self.root / "historical.yaml"
        old.write_text("old: yaml\n", encoding="utf-8")
        editor = SimpleNamespace(_cell_lumen_runtime=runtime,
                                 settings=SimpleNamespace(value=lambda *args: str(old)))
        method = self.editor_method("_saved_auto_detect_config_path")
        with patch.dict(os.environ, {"CELL_GENESIS_AUTO_CONFIG": ""}), patch.dict(
                method.__globals__, {"runtime_for_config": lambda *args: (_ for _ in ()).throw(ValueError("wrong OS"))}):
            self.assertEqual(method(editor), self.preset)


if __name__ == "__main__":
    unittest.main()
