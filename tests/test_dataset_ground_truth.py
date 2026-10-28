from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from celluniverse_napari_app.datasets.dataset_ground_truth import find_geff_path


class GeffAssociationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def geff(self, relative):
        path = self.root / relative
        path.mkdir(parents=True)
        return path

    def test_unique_exact_stem_is_selected_among_other_sequences(self):
        expected = self.geff("archive/train/sample_a.geff")
        self.geff("archive/train/sample_b.geff")
        self.assertEqual(find_geff_path(self.root, tiff_directory=self.root / "TIF/train/sample_a"), expected)

    def test_exact_stem_comparison_is_case_insensitive(self):
        expected = self.geff("archive/SAMPLE.geff")
        self.geff("archive/other.geff")
        self.assertEqual(find_geff_path(self.root, tiff_directory=self.root / "images/sample"), expected)

    def test_multiple_unmatched_candidates_do_not_pick_the_first(self):
        self.geff("a.geff")
        self.geff("b.geff")
        self.assertIsNone(find_geff_path(self.root, tiff_directory=self.root / "images/cells"))

    def test_duplicate_exact_stems_remain_ambiguous(self):
        self.geff("archive_a/sample.geff")
        self.geff("archive_b/sample.geff")
        self.assertIsNone(find_geff_path(self.root, tiff_directory=self.root / "TIF/sample"))

    def test_one_generic_geff_keeps_the_existing_demo_behavior(self):
        expected = self.geff("archive/tracks.geff")
        self.assertEqual(find_geff_path(self.root, tiff_directory=self.root / "images/cells"), expected)

    def test_generic_image_folder_matches_unique_position_parent(self):
        expected = self.geff("Pos1/lineage.geff")
        self.geff("Pos2/lineage.geff")
        self.assertEqual(find_geff_path(self.root, tiff_directory=self.root / "Pos1/SPIMA"), expected)

    def test_generic_image_folder_matches_unique_numbered_sequence(self):
        expected = self.geff("01/tracks.geff")
        self.geff("02/tracks.geff")
        self.assertEqual(find_geff_path(self.root, tiff_directory=self.root / "01/images"), expected)

    def test_multiple_files_in_same_position_are_still_ambiguous(self):
        self.geff("Pos1/a.geff")
        self.geff("Pos1/b.geff")
        self.geff("Pos2/a.geff")
        self.assertIsNone(find_geff_path(self.root, tiff_directory=self.root / "Pos1/SPIMA"))

    def test_single_candidate_from_another_position_is_not_attached(self):
        self.geff("Pos2/lineage.geff")
        self.assertIsNone(find_geff_path(self.root, tiff_directory=self.root / "Pos1/SPIMA"))

    def test_single_candidate_from_another_numbered_sequence_is_not_attached(self):
        self.geff("02.geff")
        self.assertIsNone(find_geff_path(self.root, tiff_directory=self.root / "01"))

    def test_exact_generic_stem_cannot_override_explicit_wrong_position(self):
        self.geff("Pos2/SPIMA.geff")
        self.assertIsNone(find_geff_path(self.root, tiff_directory=self.root / "Pos1/SPIMA"))

    def test_search_ignores_geff_beyond_the_requested_depth(self):
        self.geff("archive/deep/sample.geff")
        self.assertIsNone(find_geff_path(self.root, tiff_directory=self.root / "images/sample", max_depth=0))


if __name__ == "__main__":
    unittest.main()
