from __future__ import annotations

import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from celluniverse_napari_app.tracking.lineage_selection import assert_selection_unchanged, inspect_csv_selection, resolve_tiffs
from celluniverse_napari_app.datasets.dataset_gallery import DatasetRecord, DATASET_SETTINGS_KEY


class Settings:
    def __init__(self, records=(), recent=()):
        self.data = {DATASET_SETTINGS_KEY: json.dumps([asdict(r) for r in records]),
                     "initial_state/recent_tiff_sources": json.dumps(list(recent))}

    def value(self, key, default=None):
        return self.data.get(key, default)


class LineageSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("CELL_GENESIS_TEST_ROOT"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        patcher = patch("celluniverse_napari_app.datasets.dataset_gallery.default_dataset_records", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def csv(self, name, frames, linked=False, **changes):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for frame in frames:
            row = dict(file=f"t{frame:03}.tif", name="founder" if linked else f"cell{frame}",
                       x="4", y="5", z="8", aRadius="2", bRadius="2", cRadius="3",
                       voxel_size_z="0.65", voxel_size_y="0.1625", voxel_size_x="0.1625",
                       manualLineageLinked="1" if linked else "0")
            row.update(changes)
            rows.append(row)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def images(self, name, frames):
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        for frame in frames:
            # Resolver deliberately reads names only, never pixel data.
            (folder / f"t{frame:03}.tif").touch()
        return folder

    def test_csv_first_orders_files_and_locks_existing_prefix(self):
        seed = self.csv("Pavac/Pos1/seed.csv", range(1, 16), linked=True)
        later = [self.csv(f"Pavac/Pos1/{frame}_single.csv", [frame]) for frame in range(16, 32)]
        selection = inspect_csv_selection([*reversed(later), seed, seed])
        self.assertEqual(selection.frames, tuple(range(1, 32)))
        self.assertEqual(selection.anchor_frame, 15)
        self.assertEqual(selection.paths, (seed, *later))
        self.assertEqual(selection.dataset_name, "Pos1")
        self.assertEqual(selection.scale_zyx, (.65, .1625, .1625))
        self.assertFalse(selection.gaps)

    def test_csv_changed_after_selection_invalidates_trusted_prefix_snapshot(self):
        seed = self.csv("Pavac/Pos1/seed.csv", [1, 2], linked=True)
        later = self.csv("Pavac/Pos1/later.csv", [3], linked=False)
        selection = inspect_csv_selection([seed, later])
        assert_selection_unchanged(selection)
        self.assertEqual(selection.anchor_frame, 2)
        self.csv("Pavac/Pos1/later.csv", [3], linked=True)
        with self.assertRaisesRegex(ValueError, "changed after selection"):
            assert_selection_unchanged(selection)

    def test_gap_overlap_and_wrong_dataset_are_explained_before_tiff(self):
        seed = self.csv("Pavac/Pos1/seed.csv", [1, 2], linked=True)
        later = self.csv("Pavac/Pos1/4_single.csv", [4])
        self.assertEqual(inspect_csv_selection([seed, later]).gaps, (3,))
        duplicate = self.csv("Pavac/Pos1/2_other.csv", [2])
        with self.assertRaisesRegex(ValueError, "Overlapping CSV versions"):
            inspect_csv_selection([seed, duplicate])
        other = self.csv("Pavac/Pos2/other.csv", [3])
        with self.assertRaisesRegex(ValueError, "different dataset identities"):
            inspect_csv_selection([seed, other])
        bad = self.csv("Pavac/Pos1/disagree.csv", [3], frame="4")
        with self.assertRaisesRegex(ValueError, "File and frame disagree"):
            inspect_csv_selection([bad])

    def test_all_single_frames_start_from_first_without_inventing_links(self):
        files = [self.csv(f"Pavac/Pos1/{frame}.csv", [frame]) for frame in [3, 4, 5]]
        self.assertEqual(inspect_csv_selection(files).anchor_frame, 3)
        files[-1] = self.csv("Pavac/Pos1/linked.csv", [5], linked=True)
        with self.assertRaisesRegex(ValueError, "Existing lineage appears after unlinked"):
            inspect_csv_selection(files)

    def test_partial_linked_prefix_inside_one_multiframe_csv(self):
        source = self.csv("Pavac/Pos1/partial.csv", [1, 2, 3], linked=True)
        with source.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows[-1]["manualLineageLinked"] = "0"
        with source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        self.assertEqual(inspect_csv_selection([source]).anchor_frame, 2)

    def test_legacy_continuation_ids_with_roots_preserve_prefix(self):
        seed = self.csv("Pavac/Pos1/legacy.csv", [1, 2], nodeId="founder", lineageRoot="founder", lineageColor="#ff1122", manualLineageLinked="")
        later = self.csv("Pavac/Pos1/later.csv", [3])
        self.assertEqual(inspect_csv_selection([seed, later]).anchor_frame, 2)
        seed = self.csv("Pavac/Pos1/legacy.csv", [1, 2], nodeId="founder", manualLineageLinked="")
        with self.assertRaisesRegex(ValueError, "no consistent lineage root"):
            inspect_csv_selection([seed, later])

    def test_real_acquisition_hint_resolves_two_pos1_image_sequences(self):
        source = self.csv("Pavac/Pos1/gt.csv", [1, 2],
                          notes="auto detection; source=CleanData_pos1__f0002__cell_lumen.csv")
        clean = self.images("PAVAK_2026/Pos1/CleanData_pos1", [1, 2, 3])
        original = self.images("PAVAK_2026/Pos1/SPIMA_original", [1, 2, 3])
        settings = Settings([DatasetRecord("clean", "Clean", str(clean)), DatasetRecord("original", "Original", str(original))])
        matches = resolve_tiffs(inspect_csv_selection([source]), settings)
        self.assertEqual([match.source_path for match in matches], [clean])
        self.assertEqual(len(matches[0].volume_paths), 3)
        # Without a specific acquisition hint, identical filename sequences
        # remain visibly ambiguous instead of silently choosing the first.
        source = self.csv("Pavac/Pos1/gt.csv", [1, 2])
        self.assertEqual(len(resolve_tiffs(inspect_csv_selection([source]), settings)), 2)

    def test_generic_frame_numbers_do_not_match_an_unrelated_dataset(self):
        source = self.csv("unknown/gt.csv", [1, 2])
        other = self.images("PAVAK_2026/Pos1/CleanData_pos1", [1, 2])
        settings = Settings([DatasetRecord("other", "Other", str(other))])
        self.assertEqual(resolve_tiffs(inspect_csv_selection([source]), settings), ())

    def test_provider_only_and_wrong_reference_sequence_do_not_autoselect(self):
        hl60 = self.images("HL60/01", [1, 2])
        a549_wrong = self.images("A549/02", [1, 2])
        settings = Settings([DatasetRecord("hl60", "HL60", str(hl60)), DatasetRecord("a549", "A549", str(a549_wrong))])
        source = self.csv("GT/HL60/gt.csv", [1, 2])
        self.assertEqual(resolve_tiffs(inspect_csv_selection([source]), settings), ())
        source = self.csv("GT/A549 lung cancer/gt.csv", [1, 2])
        self.assertEqual(resolve_tiffs(inspect_csv_selection([source]), settings), ())
        source = self.csv("GT/HL60/01/gt.csv", [1, 2])
        self.assertEqual(resolve_tiffs(inspect_csv_selection([source]), settings)[0].source_path, hl60)

    def test_explicit_image_paths_and_recent_folder_work_without_gallery(self):
        folder = self.images("My custom acquisition", [1, 2, 3])
        one = self.csv("gt/first.csv", [1], file=str(folder / "t001.tif"))
        two = self.csv("gt/second.csv", [2], file=str(folder / "t002.tif"))
        matches = resolve_tiffs(inspect_csv_selection([one, two]), Settings())
        self.assertEqual([match.source_path for match in matches], [folder])
        source = self.csv("Pavac/Pos1/gt.csv", [1, 2])
        recent = self.images("PAVAK_2026/Pos1/CleanData_pos1", [1, 2])
        matches = resolve_tiffs(inspect_csv_selection([source]), Settings(recent=[{"path": str(recent), "kind": "folder"}]))
        self.assertEqual([match.source_path for match in matches], [recent])

    def test_known_editor_needs_dataset_identity_or_prior_csv_association(self):
        folder = self.images("Unnamed sequence", [1, 2])
        source = self.csv("gt/first.csv", [1, 2])
        editor = SimpleNamespace(volume_paths=tuple(folder.glob("*.tif")), volume_source_path=folder, _gallery_csv_sources=())
        selection = inspect_csv_selection([source])
        self.assertEqual(resolve_tiffs(selection, Settings(), [editor]), ())
        editor._gallery_csv_sources = (source,)
        self.assertEqual(resolve_tiffs(selection, Settings(), [editor])[0].source_path, folder)

    def test_declared_custom_dataset_matches_exact_saved_folder(self):
        folder = self.images("My acquisition", [1, 2])
        source = self.csv("gt/first.csv", [1, 2], datasetName="My acquisition")
        settings = Settings([DatasetRecord("custom", "My acquisition", str(folder))])
        self.assertEqual(resolve_tiffs(inspect_csv_selection([source]), settings)[0].source_path, folder)

    def test_stale_prediction_flags_require_explicit_prefix_confirmation(self):
        seed = self.csv("Pavac/Pos1/reviewed.csv", [1, 2], linked=True,
                        autoLineageReviewStatus="not_reviewed", autoLineageStatus="needs_review")
        later = self.csv("Pavac/Pos1/later.csv", [3], parentId="old_source_parent")
        before = seed.read_bytes()
        selection = inspect_csv_selection([seed, later])
        self.assertEqual(selection.anchor_frame, 2)
        self.assertTrue(selection.anchor_confirmation_required)
        self.assertFalse(selection.trusted_prefix_confirmed)
        confirmed = inspect_csv_selection([seed, later], trusted_through_frame=2)
        self.assertEqual(confirmed.anchor_frame, 2)
        self.assertTrue(confirmed.trusted_prefix_confirmed)
        self.assertFalse(confirmed.anchor_confirmation_required)
        self.assertEqual(seed.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "Confirm an existing frame"):
            inspect_csv_selection([seed, later], trusted_through_frame=4)

    def test_later_single_frame_parent_metadata_does_not_silently_extend_prefix(self):
        seed = self.csv("Pavac/Pos1/seed.csv", [1, 2], linked=True)
        later = self.csv("Pavac/Pos1/later.csv", [3], parentId="old_source_parent")
        # A parent column in a standalone segmentation file is insufficient
        # evidence that the user wants that relation preserved.
        selection = inspect_csv_selection([seed, later])
        self.assertEqual(selection.anchor_frame, 2)
        self.assertTrue(selection.anchor_confirmation_required)
        self.assertFalse(selection.trusted_prefix_confirmed)


if __name__ == "__main__":
    unittest.main()
