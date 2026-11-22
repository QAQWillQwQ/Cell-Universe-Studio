from __future__ import annotations

import importlib.util
import marshal
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "studio_source_snapshot", Path(__file__).resolve().parents[1] / "packaging/source_snapshot.py")
snapshot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(snapshot)


class SourceSnapshotTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.package = self.root / "src/celluniverse_napari_app"
        self.package.mkdir(parents=True)
        (self.package / "__init__.py").write_text("# package\n", encoding="utf-8")
        self.module = self.package / "feature.py"
        self.module.write_text("def feature():\n    return 7\n", encoding="utf-8")
        (self.root / "packaging").mkdir()
        self.launcher = self.root / "packaging/launcher.py"
        self.launcher.write_text("def main():\n    return 1\n", encoding="utf-8")
        self.bundle = self.root / "app"
        self.bundle.mkdir()
        for name in ("Cell Genesis Studio.exe", "CellGenesisWorker.exe"):
            (self.bundle / name).write_bytes(b"mock executable")

    def compile_source(self, path):
        return compile(path.read_bytes(), "/unrelated/freeze/" + path.name, "exec", dont_inherit=True, optimize=0)

    def fake_archives(self, *, missing=None, changed=False, launcher=True):
        modules = {
            "celluniverse_napari_app": self.compile_source(self.package / "__init__.py"),
            "celluniverse_napari_app.feature": self.compile_source(self.module),
        }
        if missing:
            del modules[missing]
        if changed:
            modules["celluniverse_napari_app.feature"] = compile("def feature():\n    return 99\n", "old.py", "exec")
        pyz = SimpleNamespace(toc=dict.fromkeys(modules), extract=modules.__getitem__)
        archive = SimpleNamespace(
            toc={"launcher": (0, 0, 0, False, "s")} if launcher else {},
            extract=lambda name: marshal.dumps(self.compile_source(self.launcher)))
        return archive, pyz

    def test_capture_records_timing_and_checks_unchanged_inputs(self):
        original = snapshot.capture(self.root)
        self.assertTrue(original["captured_before_freeze"])
        self.assertEqual(len(original["files"]), 3)
        self.assertTrue(snapshot.verify_unchanged(self.root, original)["unchanged"])
        self.assertFalse(snapshot.capture(self.root, captured_before_freeze=False)["captured_before_freeze"])

    def test_changes_additions_and_deletions_are_not_labeled_unchanged(self):
        for operation in ("change", "add", "delete"):
            original = snapshot.capture(self.root)
            backup = self.module.read_bytes()
            extra = self.package / "new.py"
            if operation == "change":
                self.module.write_text("changed = True\n", encoding="utf-8")
            elif operation == "add":
                extra.write_text("new = True\n", encoding="utf-8")
            else:
                self.module.unlink()
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, "changed during build"):
                snapshot.verify_unchanged(self.root, original)
            self.module.write_bytes(backup)
            if extra.exists():
                extra.unlink()

    def test_cache_files_are_not_inputs(self):
        cache = self.package / "__pycache__"
        cache.mkdir()
        (cache / "feature.pyc").write_bytes(b"cache")
        (self.package / "._feature.py").write_text("ignored")
        self.assertEqual(len(snapshot.capture(self.root)["files"]), 3)

    def test_full_pipeline_payload_is_tracked_and_must_be_byte_identical(self):
        import shutil
        source = self.root / 'algorithms/FullPipeline/engine/scripts'
        source.mkdir(parents=True)
        (source / 'assisted_pipeline.py').write_text('version = 1')
        (source.parent / 'native').write_bytes(b'pinned native bytes')
        ignored = self.root / 'algorithms/CellLumen'
        ignored.mkdir()
        (ignored / 'separate_resource').write_text('existing independent inventory')
        record = snapshot.capture(self.root)
        self.assertIn('algorithms/FullPipeline/engine/native', record['files'])
        self.assertNotIn('algorithms/CellLumen/separate_resource', record['files'])
        copied = self.root / 'copied'
        shutil.copytree(source.parent.parent, copied)
        self.assertTrue(snapshot.verify_resource_copy(record, 'algorithms/FullPipeline', copied)['byte_identical'])
        (copied / 'engine/native').write_bytes(b'changed native bytes')
        with self.assertRaisesRegex(ValueError, 'differs from source'):
            snapshot.verify_resource_copy(record, 'algorithms/FullPipeline', copied)
        (source / 'assisted_pipeline.py').write_text('version = 2')
        with self.assertRaisesRegex(ValueError, 'changed during build'):
            snapshot.verify_unchanged(self.root, record)

    def test_pipeline_reader_sources_preserve_layout_and_skip_caches(self):
        cache = self.package / '__pycache__'
        cache.mkdir()
        (cache / 'skip.py').write_text('not source')
        (self.package / '._feature.py').write_text('metadata')
        (self.package / 'large_image.png').write_bytes(b'not Python')
        sources = dict(snapshot.pipeline_reader_sources(self.root))
        self.assertEqual(set(sources), {self.module, self.package / '__init__.py'})
        self.assertEqual(sources[self.module], Path('pipeline_studio_source/celluniverse_napari_app'))
        copied = self.root / 'reader_copy'
        for source, destination in sources.items():
            target = copied / destination.relative_to('pipeline_studio_source') / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        record = snapshot.capture(self.root)
        subset = {'files': {name: digest for name, digest in record['files'].items()
                            if name.startswith('src/celluniverse_napari_app/') and name.endswith('.py')}}
        self.assertTrue(snapshot.verify_resource_copy(subset, 'src', copied)['byte_identical'])

    def test_source_symlinks_cannot_claim_external_inputs(self):
        external = self.root.parent / (self.root.name + "-external.py")
        external.write_text("external = True\n", encoding="utf-8")
        self.addCleanup(external.unlink)
        (self.package / "external.py").symlink_to(external)
        with self.assertRaisesRegex(ValueError, "outside checkout"):
            snapshot.capture(self.root)

    def test_normalization_only_removes_filenames_recursively(self):
        first = compile("def outer():\n    def inner():\n        return 1\n    return inner\n", "/first.py", "exec")
        second = compile("def outer():\n    def inner():\n        return 1\n    return inner\n", "/second.py", "exec")
        self.assertEqual(snapshot.normalize_code(first), snapshot.normalize_code(second))
        changed = compile("def outer():\n    def inner():\n        return 2\n    return inner\n", "/first.py", "exec")
        self.assertNotEqual(snapshot.normalize_code(first), snapshot.normalize_code(changed))

    def test_frozen_gui_and_worker_match_all_modules_and_launcher(self):
        with patch.object(snapshot, "_archive_modules", side_effect=lambda path: self.fake_archives()):
            report = snapshot.verify_frozen_python(self.bundle, self.root)
        self.assertTrue(report["passed"])
        self.assertEqual(report["verified_executables"], 2)
        self.assertEqual(report["checked_source_modules"], 2)
        self.assertEqual(report["checked_python_sources"], 3)

    def test_missing_or_changed_frozen_python_fails_closed(self):
        for settings in ({"missing": "celluniverse_napari_app.feature"}, {"changed": True}, {"launcher": False}):
            with self.subTest(settings=settings), patch.object(
                    snapshot, "_archive_modules", side_effect=lambda path: self.fake_archives(**settings)):
                with self.assertRaisesRegex(ValueError, "does not match current source"):
                    snapshot.verify_frozen_python(self.bundle, self.root)

    def test_missing_executable_and_empty_sources_are_rejected(self):
        (self.bundle / "CellGenesisWorker.exe").unlink()
        with self.assertRaisesRegex(ValueError, "Both frozen"):
            snapshot.verify_frozen_python(self.bundle, self.root)

    def test_wrong_python_magic_is_rejected_before_unmarshal(self):
        archive = SimpleNamespace(toc={"PYZ.pyz": (0, 0, 0, False, "z")}, extract=lambda name: b"PYZ\0BAD!")
        reader = SimpleNamespace(CArchiveReader=lambda path: archive)
        with patch.dict(sys.modules, {"PyInstaller.archive.readers": reader}):
            with self.assertRaisesRegex(ValueError, "bytecode version differs"):
                snapshot._archive_modules(self.bundle / "CellGenesisWorker.exe")


if __name__ == "__main__":
    unittest.main()
