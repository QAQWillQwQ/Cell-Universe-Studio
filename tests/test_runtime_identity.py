from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from celluniverse_napari_app.algorithms.native_runtime import CellLumenRuntime
from celluniverse_napari_app.runtime.runtime_identity import detection_runtime_identity


class RuntimeIdentityTests(unittest.TestCase):
    def test_registered_yaml_shows_actual_selected_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new, config, ui = [root / name for name in ("old", "new", "stage.yaml", "ui.py")]
            for path in (old, new, config, ui):
                path.write_text(path.name)
                path.chmod(0o755)
            config.write_text("cell_lumen: {}\n")
            sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            (root / "cell_lumen_neural_stage_release.json").write_text(json.dumps(dict(
                yaml=config.name, yaml_sha256=sha(config), binary_relative_path="new", binary_sha256=sha(new),
            )))
            runtime = CellLumenRuntime(old, config, config, None, "app bundle")
            summary, detail = detection_runtime_identity(runtime, config, ui)
            self.assertIn(sha(new)[:10], summary)
            self.assertNotIn(sha(old)[:10], summary)
            self.assertIn("verified YAML release backend", detail)
            self.assertIn("whether ML actually ran", detail)
            new.write_text("changed backend")
            summary, detail = detection_runtime_identity(runtime, config, ui)
            self.assertIn("backend unavailable", summary)
            self.assertIn("does not match", detail)

    def test_missing_backend_is_visible_without_breaking_the_ui(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = CellLumenRuntime(root / "missing", root / "stage.yaml", root / "stage.yaml", None, "app bundle")
            summary, detail = detection_runtime_identity(runtime, root / "stage.yaml", root / "missing-ui.py")
            self.assertIn("UI unavailabl", summary)
            self.assertIn("backend unavailable", summary)
            self.assertIn("Backend check", detail)
