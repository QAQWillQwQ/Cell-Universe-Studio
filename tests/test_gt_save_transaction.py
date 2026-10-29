from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from celluniverse_napari_app.annotations import gt_save_transaction as transaction
from celluniverse_napari_app.annotations.ground_truth_library import verify_library


class SaveTransactionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.one = self.root / "repo one/data/f29.csv"
        self.two = self.root / "repo two/data/f29.csv"

    def prepare(self, *paths):
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"old " + path.name.encode())

    def temporary_files(self):
        return list(self.root.rglob("*.tmp"))

    def manifest(self):
        root = self.root / "studio/src/celluniverse_napari_app/resources/ground_truth"
        root.mkdir(parents=True)
        document = {"schema": "studio_reference_gt_v1", "note": "test source library", "files": []}
        path = root / "manifest.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return root, path

    def test_identical_new_files_saved_to_both_roots(self):
        result = transaction.save_files({self.one: b"csv", self.two: b"csv"}, expected={self.one: None, self.two: None})
        self.assertEqual(result, (self.one, self.two))
        self.assertEqual(self.one.read_bytes(), self.two.read_bytes())
        self.assertEqual(self.one.read_bytes(), b"csv")
        self.assertFalse(self.temporary_files())

    def test_overwrite_and_lineage_rename_remove_only_selected_original(self):
        self.prepare(self.one, self.two)
        independent = self.two.parent / "independent.csv"
        self.prepare(independent)
        new_one = self.one.with_name("f1~30.csv")
        new_two = self.two.with_name(new_one.name)
        transaction.save_files({new_one: b"merged", new_two: b"merged"}, removals=(self.one, self.two))
        self.assertFalse(self.one.exists())
        self.assertFalse(self.two.exists())
        self.assertEqual(new_one.read_bytes(), new_two.read_bytes())
        self.assertEqual(independent.read_bytes(), b"old independent.csv")

    def test_staging_failure_preserves_every_original(self):
        self.prepare(self.one, self.two)
        original_stage = transaction._stage
        def fail_second(path, data, **kwargs):
            if path == self.two:
                raise OSError("disk full")
            return original_stage(path, data, **kwargs)
        with patch.object(transaction, "_stage", side_effect=fail_second), self.assertRaisesRegex(OSError, "disk full"):
            transaction.save_files({self.one: b"new", self.two: b"new"})
        self.assertEqual(self.one.read_bytes(), b"old f29.csv")
        self.assertEqual(self.two.read_bytes(), b"old f29.csv")
        self.assertFalse(self.temporary_files())

    def test_commit_failure_restores_overwrites_and_new_file(self):
        self.prepare(self.one)
        original_replace = os.replace
        def fail_second(source, destination):
            if Path(destination) == self.two:
                raise OSError("second drive disconnected")
            return original_replace(source, destination)
        with patch.object(transaction.os, "replace", side_effect=fail_second), self.assertRaisesRegex(OSError, "disconnected"):
            transaction.save_files({self.one: b"new", self.two: b"new"})
        self.assertEqual(self.one.read_bytes(), b"old f29.csv")
        self.assertFalse(self.two.exists())
        self.assertFalse(self.temporary_files())

    def test_late_failure_removes_a_committed_new_file(self):
        original_replace = os.replace
        def fail_second(source, destination):
            if Path(destination) == self.two:
                raise OSError("failed")
            return original_replace(source, destination)
        with patch.object(transaction.os, "replace", side_effect=fail_second), self.assertRaises(OSError):
            transaction.save_files({self.one: b"new", self.two: b"new"})
        self.assertFalse(self.one.exists())
        self.assertFalse(self.two.exists())

    def test_removal_failure_rolls_back_renamed_outputs(self):
        self.prepare(self.one, self.two)
        new_one = self.one.with_name("lineage.csv")
        new_two = self.two.with_name("lineage.csv")
        original_unlink = Path.unlink
        def fail_second(path, *args, **kwargs):
            if path == self.two:
                raise PermissionError("cannot rename original")
            return original_unlink(path, *args, **kwargs)
        with patch.object(Path, "unlink", fail_second), self.assertRaisesRegex(PermissionError, "rename"):
            transaction.save_files({new_one: b"new", new_two: b"new"}, removals=(self.one, self.two))
        self.assertEqual(self.one.read_bytes(), b"old f29.csv")
        self.assertEqual(self.two.read_bytes(), b"old f29.csv")
        self.assertFalse(new_one.exists())
        self.assertFalse(new_two.exists())

    def test_expected_source_conflict_and_filename_collision_fail_before_any_write(self):
        self.prepare(self.one, self.two)
        for expected in ({self.one: b"stale"}, {self.two: None}):
            with self.subTest(expected=expected), self.assertRaises(transaction.SaveConflictError):
                transaction.save_files({self.one: b"new", self.two: b"new"}, expected=expected)
            self.assertEqual(self.one.read_bytes(), b"old f29.csv")
            self.assertEqual(self.two.read_bytes(), b"old f29.csv")

    def test_external_change_while_staging_is_not_overwritten(self):
        self.prepare(self.one, self.two)
        original_stage = transaction._stage
        def change_second(path, data, **kwargs):
            staged = original_stage(path, data, **kwargs)
            if path == self.two and not kwargs.get("original"):
                self.two.write_bytes(b"another editor")
            return staged
        with patch.object(transaction, "_stage", side_effect=change_second), self.assertRaises(transaction.SaveConflictError):
            transaction.save_files({self.one: b"new", self.two: b"new"})
        self.assertEqual(self.one.read_bytes(), b"old f29.csv")
        self.assertEqual(self.two.read_bytes(), b"another editor")

    def test_concurrent_change_during_rollback_preserves_original_recovery(self):
        self.prepare(self.one, self.two)
        original_replace = os.replace
        def change_and_fail(source, destination):
            if Path(destination) == self.two:
                self.one.write_bytes(b"another editor")
                raise OSError("disconnected")
            return original_replace(source, destination)
        with patch.object(transaction.os, "replace", side_effect=change_and_fail), self.assertRaises(transaction.SaveRollbackError) as error:
            transaction.save_files({self.one: b"new", self.two: b"new"})
        self.assertEqual(self.one.read_bytes(), b"another editor")
        self.assertEqual(self.two.read_bytes(), b"old f29.csv")
        self.assertEqual(len(error.exception.recovery_paths), 1)
        self.assertEqual(error.exception.recovery_paths[0].read_bytes(), b"old f29.csv")

    def test_app_and_frozen_resources_cannot_be_targets(self):
        app = self.root / "Cell Genesis Studio.app/Contents/data.csv"
        with self.assertRaisesRegex(PermissionError, "App"):
            transaction.save_files({app: b"no"})
        with patch.object(transaction.sys, "_MEIPASS", str(self.root), create=True), self.assertRaisesRegex(PermissionError, "Bundled"):
            transaction.save_files({self.one: b"no"})

    def test_read_only_imported_app_csv_can_be_expected_for_an_external_export(self):
        source = self.root / "Studio.app/Contents/GT.csv"
        self.prepare(source)
        transaction.save_files({self.one: b"export"}, expected={source: source.read_bytes()})
        self.assertEqual(self.one.read_bytes(), b"export")

    def test_read_only_target_fails_before_other_root_is_changed(self):
        self.prepare(self.one, self.two)
        self.two.chmod(0o444)
        self.addCleanup(self.two.chmod, 0o644)
        if self.two.stat().st_mode & 0o222:
            self.skipTest("Filesystem does not retain POSIX read-only file modes")
        with self.assertRaises(PermissionError):
            transaction.save_files({self.one: b"new", self.two: b"new"})
        self.assertEqual(self.one.read_bytes(), b"old f29.csv")

    def test_manifest_saved_in_same_transaction_and_passes_library_verification(self):
        root, manifest_path = self.manifest()
        target = root / "Pavac/Pos1/Unfinished/f92.csv"
        transaction.save_files({target: b"csv", self.one: b"csv"}, manifest_roots=(root,))
        self.assertTrue(verify_library(root)["passed"])
        data = json.loads(manifest_path.read_bytes())
        self.assertEqual(data["csv_files"], 1)
        self.assertEqual(data["unfinished_csv_files"], 1)
        self.assertEqual(data["files"][0]["sha256"], hashlib.sha256(b"csv").hexdigest())

    def test_manifest_save_preserves_candidate_status(self):
        root, manifest_path = self.manifest()
        candidate = root / 'Pavac/Pos1/f1_40_PredictedLineage.csv'
        unfinished = root / 'Pavac/Pos1/Unfinished/f40.csv'
        transaction.save_files({candidate: b'prediction', unfinished: b'draft'}, manifest_roots=(root,))
        transaction.save_files({self.one: b'other save'}, manifest_roots=(root,))
        report = verify_library(root)
        self.assertEqual(report['candidate_csv_files'], 1)
        self.assertEqual(report['unfinished_csv_files'], 1)
        statuses = {item['path']: item['status'] for item in json.loads(manifest_path.read_bytes())['files']}
        self.assertEqual(statuses[candidate.relative_to(root).as_posix()], 'candidate')

    def test_manifest_failure_rolls_back_both_csvs_and_keeps_manifest(self):
        root, manifest_path = self.manifest()
        old = manifest_path.read_bytes()
        target = root / "Pavac/Pos1/f29.csv"
        original_replace = os.replace
        def fail_manifest(source, destination):
            if Path(destination) == manifest_path:
                raise OSError("manifest failed")
            return original_replace(source, destination)
        with patch.object(transaction.os, "replace", side_effect=fail_manifest), self.assertRaisesRegex(OSError, "manifest failed"):
            transaction.save_files({target: b"csv", self.one: b"csv"}, manifest_roots=(root,))
        self.assertFalse(target.exists())
        self.assertFalse(self.one.exists())
        self.assertEqual(manifest_path.read_bytes(), old)
        self.assertFalse(self.temporary_files())

    def test_manifest_input_changed_during_staging_blocks_the_save(self):
        root, manifest_path = self.manifest()
        old_source = root / "Pavac/f1.csv"
        transaction.save_files({old_source: b"old"}, manifest_roots=(root,))
        old_manifest = manifest_path.read_bytes()
        target = root / "Pavac/f2.csv"
        original_stage = transaction._stage
        def change_input(path, data, **kwargs):
            staged = original_stage(path, data, **kwargs)
            if path == target:
                old_source.write_bytes(b"another editor")
            return staged
        with patch.object(transaction, "_stage", side_effect=change_input), self.assertRaises(transaction.SaveConflictError):
            transaction.save_files({target: b"new"}, manifest_roots=(root,))
        self.assertFalse(target.exists())
        self.assertEqual(old_source.read_bytes(), b"another editor")
        self.assertEqual(manifest_path.read_bytes(), old_manifest)

    def test_new_library_input_during_staging_does_not_make_an_incomplete_manifest(self):
        root, manifest_path = self.manifest()
        old_manifest = manifest_path.read_bytes()
        target = root / "Pavac/f2.csv"
        external = root / "Pavac/another editor.csv"
        original_stage = transaction._stage
        def create_input(path, data, **kwargs):
            staged = original_stage(path, data, **kwargs)
            if path == target:
                external.write_bytes(b"another editor")
            return staged
        with patch.object(transaction, "_stage", side_effect=create_input), self.assertRaises(transaction.SaveConflictError):
            transaction.save_files({target: b"new"}, manifest_roots=(root,))
        self.assertFalse(target.exists())
        self.assertEqual(external.read_bytes(), b"another editor")
        self.assertEqual(manifest_path.read_bytes(), old_manifest)

    def test_arbitrary_manifest_root_and_symbolic_csv_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Studio source"):
            transaction.save_files({self.one: b"new"}, manifest_roots=(self.root,))
        self.prepare(self.one)
        self.two.parent.mkdir(parents=True)
        self.two.symlink_to(self.one)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            transaction.save_files({self.two: b"new"})
        self.assertEqual(self.one.read_bytes(), b"old f29.csv")

    def test_same_target_cannot_be_deleted_and_written(self):
        with self.assertRaisesRegex(ValueError, "written and removed"):
            transaction.save_files({self.one: b"new"}, removals=(self.one,))


if __name__ == "__main__":
    unittest.main()
