"""Editor saves accept their baselines only after every GT copy commits."""
from __future__ import annotations

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from qtpy import QtWidgets
import test_synced_lineage_save as fixtures
from celluniverse_napari_app.annotations import gt_save_transaction as transaction
from celluniverse_napari_app.annotations import ground_truth_library as library
from celluniverse_napari_app.annotations.gt_save_roots import store_roots, store_relative_directory


class GtSyncEditorTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)

    def setUp(self):
        fixtures.SyncedLineageSaveTests.setUp(self)
        self.roots = (self.root / "repo1/GT", self.root / "repo2/GT")
        self.relative = Path("Dr.Pavac's Datasets/Pos1/Human_Annotation")
        self.folders = tuple(root / self.relative for root in self.roots)
        for folder in self.folders:
            folder.mkdir(parents=True)
        store_roots(self.editor.settings, self.roots)
        self.editor.volume_source_path = self.root / "PAVAC_2026/Pos1/SPIMA"
        self.editor._reference_gt_dataset = next(item for item in library.REFERENCE_DATASETS if item.key == "pavac_pos1")
        self.editor.output_dir.setText(str(self.folders[0]))

    def test_csv_writer_uses_same_name_and_exact_bytes_in_each_root(self):
        target = self.folders[0] / "f29.csv"
        self.editor._persist_gt_csv_rows(target, ["name", "label"], [{"name": "cell", "label": "bright"}])
        mirror = self.folders[1] / target.name
        self.assertEqual(target.read_bytes(), mirror.read_bytes())
        self.assertEqual(set(self.editor._last_gt_save_paths), {target, mirror})

    def test_unfinished_relative_folder_is_preserved_in_all_roots(self):
        target = self.folders[0] / "Unfinished/f92.csv"
        self.editor._persist_gt_csv_rows(target, ["name"], [{"name": "draft"}])
        mirror = self.folders[1] / "Unfinished/f92.csv"
        self.assertEqual(target.read_bytes(), mirror.read_bytes())
        self.assertFalse((self.folders[1] / "f92.csv").exists())

    def test_human_folder_spelling_is_resolved_independently_in_each_root(self):
        alias = self.folders[1].with_name("Human_Anotation_pos1")
        self.folders[1].rename(alias)
        target = self.folders[0] / "Unfinished/f92.csv"
        self.editor._persist_gt_csv_rows(target, ["name"], [{"name": "draft"}])
        mirror = alias / "Unfinished/f92.csv"
        self.assertEqual(target.read_bytes(), mirror.read_bytes())
        self.assertFalse(self.folders[1].exists())
        self.assertEqual(set(self.editor._last_gt_save_paths), {target, mirror})

    def test_explicit_relative_folder_overrides_both_normal_dataset_folders(self):
        relative = Path("custom lab/Pos1/Unfinished")
        store_relative_directory(self.editor.settings, self.editor.volume_source_path, relative)
        target = self.roots[0] / relative / "f92.csv"
        mirror = self.roots[1] / relative / target.name
        self.editor._persist_gt_csv_rows(target, ["name"], [{"name": "draft"}])
        self.assertEqual(target.read_bytes(), mirror.read_bytes())
        self.assertFalse((self.folders[0] / target.name).exists())
        self.assertFalse((self.folders[1] / target.name).exists())
        self.assertEqual(set(self.editor._last_gt_save_paths), {target, mirror})

    def test_different_mirror_is_not_silently_overwritten(self):
        target = self.folders[0] / "f29.csv"
        mirror = self.folders[1] / target.name
        target.write_bytes(b"old source")
        mirror.write_bytes(b"independent change")
        with self.assertRaisesRegex(ValueError, "differs"):
            self.editor._persist_gt_outputs({target: b"new"}, expected={target: b"old source"})
        self.assertEqual(target.read_bytes(), b"old source")
        self.assertEqual(mirror.read_bytes(), b"independent change")

    def test_unavailable_root_does_not_silently_save_only_to_remaining_root(self):
        target = self.folders[0] / "f29.csv"
        with patch.object(self.editor, "_gt_sync_roots", return_value=(self.roots[0], self.root / "missing drive")):
            with self.assertRaisesRegex(ValueError, "not available"):
                self.editor._persist_gt_csv_rows(target, ["name"], [{"name": "cell"}])
        self.assertFalse(target.exists())

    def working(self):
        self.editor.set_sequence_index(2)
        self.editor._import_auto_detect_csv(self.write("detect.csv", [self.row(3)]))
        self.editor.cells[0].x = 9
        self.editor._mark_initializer_dirty(immediate=True)
        return self.folders[0] / "f3.csv"

    def test_working_save_mirrors_before_marking_frame_saved(self):
        target = self.working()
        with patch.object(QtWidgets.QMessageBox, "information"):
            self.editor._save_working_csv(target=target)
        self.assertEqual(target.read_bytes(), (self.folders[1] / target.name).read_bytes())
        self.assertEqual(float(self.read(target)[1][0]["x"]), 9)
        self.assertEqual(self.editor._working_saved_fingerprints[2], self.editor._working_frame_fingerprint(self.editor.cells))

    def test_working_sync_failure_preserves_dirty_edits_and_previous_baseline(self):
        target = self.working()
        mirror = self.folders[1] / target.name
        saved_before = dict(self.editor._working_saved_fingerprints)
        real_replace = transaction.os.replace
        def fail_second(source, destination):
            if Path(destination) == mirror:
                raise OSError("drive failed")
            return real_replace(source, destination)
        with patch.object(transaction.os, "replace", side_effect=fail_second), self.assertRaisesRegex(OSError, "drive failed"):
            self.editor._save_working_csv(target=target)
        self.assertFalse(target.exists())
        self.assertFalse(mirror.exists())
        self.assertEqual(self.editor._working_saved_fingerprints, saved_before)
        self.assertEqual(self.editor.cells[0].x, 9)
        self.assertTrue(self.editor._manual_cell_edits_pending)
        self.assertTrue(self.editor._initializer_recovery_path().exists())

    def linked(self):
        target = self.write(str(self.folders[0].relative_to(self.root) / "f1~2.csv"), [self.row(1), self.row(2)])
        mirror = self.folders[1] / target.name
        mirror.write_bytes(target.read_bytes())
        self.editor.load_gallery_result_cells_csv(target)
        self.editor.set_sequence_index(2)
        self.editor._import_auto_detect_csv(self.write("detect3.csv", [self.row(3)]))
        self.editor.synced_review_link(1, 0, 2, [0])
        modified = [cell for cells in self.editor._modified_gallery_cells_by_index().values() for cell in cells]
        return target, mirror, modified

    def test_lineage_merge_renames_every_primary_copy_only_after_sync(self):
        source, mirror, modified = self.linked()
        independent = self.folders[1] / "other GT.csv"
        independent.write_bytes(b"keep history")
        target = self.editor._extended_gt_save_path()
        self.editor._overwrite_multi_frame_source(modified)
        self.assertFalse(source.exists())
        self.assertFalse(mirror.exists())
        self.assertEqual(target.read_bytes(), (self.folders[1] / target.name).read_bytes())
        self.assertEqual(len(self.read(target)[1]), 3)
        self.assertEqual(independent.read_bytes(), b"keep history")
        self.assertEqual(self.editor._gallery_result_source, target)

    def test_lineage_sync_failure_keeps_old_names_and_promoted_frame_edits(self):
        source, mirror, modified = self.linked()
        original = source.read_bytes()
        target = self.editor._extended_gt_save_path()
        real_replace = transaction.os.replace
        def fail_second(staged, destination):
            if Path(destination) == self.folders[1] / target.name:
                raise OSError("drive failed")
            return real_replace(staged, destination)
        with patch.object(transaction.os, "replace", side_effect=fail_second), self.assertRaisesRegex(OSError, "drive failed"):
            self.editor._overwrite_multi_frame_source(modified)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(mirror.read_bytes(), original)
        self.assertFalse(target.exists())
        self.assertEqual(self.editor._gallery_result_source, source)
        self.assertIn(2, self.editor._promoted_working_indices)
        self.assertTrue(self.editor._modified_gallery_cells_by_index())

    def independent(self):
        source = self.write(str(self.folders[0].relative_to(self.root) / "f1.csv"), [self.row(1)])
        other = self.write(str(self.folders[0].relative_to(self.root) / "f3.csv"), [self.row(3)])
        for path in (source, other):
            (self.folders[1] / path.name).write_bytes(path.read_bytes())
        self.editor.load_gallery_result_cells_csv([source, other])
        self.editor.set_sequence_index(0)
        self.editor.cells[0].x = 11
        self.editor._mark_initializer_dirty()
        return source, other

    def test_independent_frame_overwrite_changes_both_copies_but_not_other_frame(self):
        source, other = self.independent()
        original_other = other.read_bytes()
        self.editor._save_independent_gt_frame(source, 0)
        self.assertEqual(float(self.read(source)[1][0]["x"]), 11)
        self.assertEqual(source.read_bytes(), (self.folders[1] / source.name).read_bytes())
        self.assertEqual(other.read_bytes(), original_other)
        self.assertEqual((self.folders[1] / other.name).read_bytes(), original_other)
        self.assertFalse(self.editor._modified_gallery_cells_by_index().get(0))

    def test_independent_frame_save_new_keeps_originals_and_rebases_only_saved_frame(self):
        source, other = self.independent()
        original = source.read_bytes()
        self.editor._sequence_editable_cells_by_index[2][0].description = "unsaved other frame"
        target = self.folders[0] / "f1 edited.csv"
        self.editor._save_independent_gt_frame(source, 0, target=target)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual((self.folders[1] / source.name).read_bytes(), original)
        self.assertEqual(target.read_bytes(), (self.folders[1] / target.name).read_bytes())
        self.assertIn(2, self.editor._modified_gallery_cells_by_index())
        self.assertIn(other, self.editor._gallery_csv_sources)
        self.assertIn(target, self.editor._gallery_csv_sources)

    def test_independent_sync_failure_preserves_source_and_unsaved_geometry(self):
        source, other = self.independent()
        self.editor._mark_initializer_dirty(immediate=True)
        before = source.read_bytes()
        mirror = self.folders[1] / source.name
        real_replace = transaction.os.replace
        def fail_second(staged, destination):
            if Path(destination) == mirror:
                raise OSError("drive failed")
            return real_replace(staged, destination)
        with patch.object(transaction.os, "replace", side_effect=fail_second), self.assertRaisesRegex(OSError, "drive failed"):
            self.editor._save_independent_gt_frame(source, 0)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(mirror.read_bytes(), before)
        self.assertIn(source, self.editor._gallery_csv_sources)
        self.assertIn(other, self.editor._gallery_csv_sources)
        self.assertEqual(self.editor.cells[0].x, 11)
        self.assertIn(0, self.editor._modified_gallery_cells_by_index())
        self.assertTrue(self.editor._initializer_recovery_path().exists())

    def test_csv_writer_cannot_mutate_an_imported_reference_library_without_selecting_it(self):
        reference = self.root / "source/src/celluniverse_napari_app/resources/ground_truth"
        reference.mkdir(parents=True)
        target = reference / "original.csv"
        target.write_bytes(b"immutable reference")
        with patch.object(library, "reference_root", return_value=reference):
            with self.assertRaisesRegex(ValueError, "read only"):
                self.editor._persist_gt_csv_rows(target, ["name"], [{"name": "changed"}], expected={target: b"immutable reference"})
        self.assertEqual(target.read_bytes(), b"immutable reference")
        self.assertFalse((self.folders[0] / target.name).exists())
        self.assertFalse((self.folders[1] / target.name).exists())

    def test_repeated_frame_ui_with_configured_roots_does_not_touch_filesystem(self):
        source, _other = self.independent()
        self.editor._gt_reference_flags = {}
        with patch.object(library, "is_reference_path", return_value=True):
            expected = self.editor._read_only_gt_sources()
            with patch.object(Path, "open", side_effect=AssertionError("frame refresh must not open files")), \
                 patch.object(Path, "stat", side_effect=AssertionError("frame refresh must not stat files")):
                self.assertEqual(self.editor._read_only_gt_sources(), expected)

    def test_repeated_merged_save_reuses_new_mirror_baseline(self):
        _source, _mirror, modified = self.linked()
        self.editor._overwrite_multi_frame_source(modified)
        target = self.editor._gallery_result_source
        self.editor.cells[0].x = 13
        modified = [cell for cells in self.editor._modified_gallery_cells_by_index().values() for cell in cells]
        self.editor._overwrite_multi_frame_source(modified)
        self.assertEqual(float(self.read(target)[1][-1]["x"]), 13)
        self.assertEqual(target.read_bytes(), (self.folders[1] / target.name).read_bytes())
        self.assertFalse(self.editor._modified_gallery_cells_by_index().get(2))

    def test_explicit_source_library_sync_updates_manifest_but_app_library_stays_protected(self):
        source_root = self.root / "studio/src/celluniverse_napari_app/resources/ground_truth"
        source_root.mkdir(parents=True)
        (source_root / "manifest.json").write_text(json.dumps({"schema": "studio_reference_gt_v1", "files": []}))
        store_roots(self.editor.settings, (self.roots[0], source_root))
        target = self.folders[0] / "f29.csv"
        with patch.object(library, "reference_root", return_value=source_root):
            self.editor._persist_gt_csv_rows(target, ["name"], [{"name": "cell"}])
            self.assertTrue(library.verify_library(source_root)["passed"])
        mirror = source_root / self.relative / target.name
        self.assertEqual(target.read_bytes(), mirror.read_bytes())

    def test_external_source_manifest_updates_when_running_library_is_inside_app(self):
        source_root = self.root / "external studio/src/celluniverse_napari_app/resources/ground_truth"
        source_root.mkdir(parents=True)
        (source_root / "manifest.json").write_text(json.dumps({"schema": "studio_reference_gt_v1", "files": []}))
        bundled_root = self.root / "Cell Genesis Studio.app/Contents/Resources/ground_truth"
        bundled_root.mkdir(parents=True)
        bundled_csv = bundled_root / "do not change.csv"
        bundled_csv.write_bytes(b"bundled reference")
        store_roots(self.editor.settings, (self.roots[0], source_root))
        target = self.folders[0] / "f29.csv"
        with patch.object(library, "reference_root", return_value=bundled_root):
            self.editor._persist_gt_csv_rows(target, ["name"], [{"name": "cell"}])
            self.assertTrue(library.verify_library(source_root)["passed"])
        mirror = source_root / self.relative / target.name
        self.assertEqual(target.read_bytes(), mirror.read_bytes())
        self.assertEqual(bundled_csv.read_bytes(), b"bundled reference")

    def test_independent_source_changed_during_encoding_is_not_overwritten(self):
        source, _other = self.independent()
        mirror = self.folders[1] / source.name
        mirror_before = mirror.read_bytes()
        original_encoder = self.editor._encode_csv_rows
        def concurrent_change(fields, rows):
            encoded = original_encoder(fields, rows)
            source.write_bytes(b"another editor changed the source")
            return encoded
        with patch.object(self.editor, "_encode_csv_rows", side_effect=concurrent_change), self.assertRaises(transaction.SaveConflictError):
            self.editor._save_independent_gt_frame(source, 0)
        self.assertEqual(source.read_bytes(), b"another editor changed the source")
        self.assertEqual(mirror.read_bytes(), mirror_before)
        self.assertEqual(self.editor.cells[0].x, 11)
        self.assertIn(0, self.editor._modified_gallery_cells_by_index())

    def test_merged_export_source_changed_during_encoding_does_not_export_stale_rows(self):
        source, mirror, _modified = self.linked()
        mirror_before = mirror.read_bytes()
        target = self.folders[0] / "export.csv"
        original_encoder = self.editor._encode_csv_rows
        def concurrent_change(fields, rows):
            encoded = original_encoder(fields, rows)
            source.write_bytes(b"another editor changed the source")
            return encoded
        with patch.object(self.editor, "_encode_csv_rows", side_effect=concurrent_change), self.assertRaises(transaction.SaveConflictError):
            self.editor.export_merged_lineage_csv(target, frame_indices={0, 1, 2})
        self.assertEqual(source.read_bytes(), b"another editor changed the source")
        self.assertEqual(mirror.read_bytes(), mirror_before)
        self.assertFalse(target.exists())
        self.assertFalse((self.folders[1] / target.name).exists())
        self.assertIn(source, self.editor._gallery_csv_sources)
        self.assertIn(2, self.editor._promoted_working_indices)


if __name__ == "__main__":
    unittest.main()
