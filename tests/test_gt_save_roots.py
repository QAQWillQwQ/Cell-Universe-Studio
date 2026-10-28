import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from celluniverse_napari_app.annotations.gt_save_roots import (
    ROOTS_SETTING, RootResolutionError, load_relative_directory, load_roots,
    normalize_root, resolve_directories, store_relative_directory, store_roots,
)
from celluniverse_napari_app.annotations.ground_truth_library import REFERENCE_DATASETS


class Settings:
    def __init__(self):
        self.data = {}

    def value(self, key, default=None):
        return self.data.get(key, default)

    def setValue(self, key, value):
        self.data[key] = value


class GTSaveRootsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name).resolve()
        self.roots = (self.base / "first", self.base / "second")
        for root in self.roots:
            root.mkdir()
        self.settings = Settings()
        self.source = self.base / "TIFF/PAVAK_2026/Pos1/SPIMA/t028.tif"

    def tearDown(self):
        self.temp.cleanup()

    def reference(self, key):
        return next(item for item in REFERENCE_DATASETS if item.key == key)

    def folder(self, relative, root=None):
        folder = (root or self.roots[0]) / relative
        folder.mkdir(parents=True)
        return folder

    def test_empty_settings_do_not_inject_developer_paths(self):
        self.assertEqual(load_roots(self.settings), ())
        self.assertEqual(resolve_directories((), self.source), ())

    def test_resources_root_uses_existing_library_and_deduplicates(self):
        library = self.folder("resources/ground_truth")
        selected = [library.parent, library, self.roots[1]]
        self.assertEqual(store_roots(self.settings, selected), (library, self.roots[1]))
        self.assertEqual(load_roots(self.settings), (library, self.roots[1]))

    def test_unavailable_drive_keeps_settings_but_stops_saving(self):
        store_roots(self.settings, self.roots)
        self.roots[1].rmdir()
        self.assertEqual(load_roots(self.settings), self.roots)
        with self.assertRaisesRegex(RootResolutionError, "not available"):
            resolve_directories(load_roots(self.settings), self.source)
        self.assertFalse(self.roots[1].exists())

    def test_overlapping_roots_do_not_create_recursive_mirrors(self):
        child = self.folder("nested")
        with self.assertRaisesRegex(RootResolutionError, "contain one another"):
            store_roots(self.settings, [self.roots[0], child])

    def test_corrupt_settings_are_not_silently_disabled(self):
        self.settings.setValue(ROOTS_SETTING, '{"root":"oops"}')
        with self.assertRaisesRegex(RootResolutionError, "settings need attention"):
            load_roots(self.settings)

    def test_pavac_human_names_and_position_switch(self):
        first = self.folder("Dr.Pavac's Datasets/Pos1/Human_Annotation")
        second = self.folder("Pavac Datasets/Pos1/Human_Anotation_pos1", self.roots[1])
        self.assertEqual(resolve_directories(self.roots, self.source), (first, second))
        other = self.base / "TIFF/PAVAK_2026/Pos0/SPIMA/t028.tif"
        expected = tuple(root / "Dr.Pavac's Datasets/Pos0/Human_Annotation" for root in self.roots)
        # An existing provider alias is reused, without tying position 0 to 1.
        expected = (expected[0], self.roots[1] / "Pavac Datasets/Pos0/Human_Annotation")
        self.assertEqual(resolve_directories(self.roots, other), expected)

    def test_dataset_direct_csv_directory_is_preserved(self):
        for root in self.roots:
            folder = self.folder("Dr.Pavac's Datasets/Pos3", root)
            (folder / "1_cells.csv").touch()
        source = self.base / "PAVAK_2026/Pos3/t001.tif"
        self.assertEqual(resolve_directories(self.roots, source),
                         tuple(root / "Dr.Pavac's Datasets/Pos3" for root in self.roots))

    def test_preferred_human_spelling_does_not_create_second_manual_folder(self):
        first = self.folder("Dr.Pavac's Datasets/Pos1/Human_Annotation")
        second = self.folder("Pavac Datasets/Pos1/Human_Anotation_pos1", self.roots[1])
        self.assertEqual(resolve_directories(self.roots, self.source, preferred=first), (first, second))
        self.assertEqual(resolve_directories(self.roots, self.source, preferred=first / "Reviewed"),
                         (first / "Reviewed", second / "Reviewed"))

    def test_elegans_existing_alias_matches_both_roots(self):
        first = self.folder("C.elegan_Developing_Embryo/Human_Annotation")
        second = self.folder("C.elegans developing embryo/Human_Annotation", self.roots[1])
        source = self.base / "C.elegans/01/t020.tif"
        self.assertEqual(resolve_directories(self.roots, source), (first, second))

    def test_a549_sequence02_never_saves_into_sequence01_directory(self):
        self.folder("A549 lung cancer/Human_Annotation")
        source = self.base / "A549 lung cancer/02/t000.tif"
        result = resolve_directories(self.roots, source)
        self.assertEqual(result[0], self.roots[0] / "A549 lung cancer/Sequence_02/Human_Annotation")

    def test_hl60_unknown_existing_gt_requires_manual_association(self):
        unknown = self.folder("HL60")
        (unknown / "initial_HL60_0.csv").touch()
        source = self.base / "HL60/01/t000.tif"
        result = resolve_directories(self.roots, source)
        self.assertEqual(result[0], unknown / "Sequence_01/Human_Annotation")
        manual = resolve_directories(self.roots, source, reference=self.reference("hl60"))
        self.assertEqual(manual[0], unknown)

    def test_position_alone_never_assumes_pavac(self):
        self.folder("Dr.Pavac's Datasets/Pos1/Human_Annotation")
        source = self.base / "OtherProvider/Pos1/images/t001.tif"
        result = resolve_directories(self.roots, source)
        self.assertEqual(result[0].parent.parent, self.roots[0] / "OtherProvider")
        self.assertRegex(result[0].parent.name, r"^Pos1_[a-f0-9]{8}$")

    def test_explicit_relative_mapping_is_saved_per_dataset(self):
        value = store_relative_directory(self.settings, self.source, "CustomDataset/Unfinished")
        self.assertEqual(load_relative_directory(self.settings, self.source), value)
        self.assertEqual(load_relative_directory(self.settings, self.base / "PAVAK_2026/Pos2"), "")
        self.assertEqual(resolve_directories(self.roots, self.source, relative_subdirectory=value),
                         tuple(root / "CustomDataset/Unfinished" for root in self.roots))

    def test_relative_mapping_rejects_escapes_and_windows_absolute_paths(self):
        for value in ("../private", "/tmp/annotations", "C:\\Users\\a", "C:relative", "a/../../b", "bad:name", "NUL", "foo/CON.txt"):
            with self.subTest(value=value), self.assertRaises(RootResolutionError):
                resolve_directories(self.roots, self.source, relative_subdirectory=value)

    def test_symlink_cannot_escape_selected_root(self):
        external = self.base / "private"
        external.mkdir()
        (self.roots[0] / "escape").symlink_to(external, target_is_directory=True)
        with self.assertRaisesRegex(RootResolutionError, "escapes"):
            resolve_directories(self.roots, self.source, relative_subdirectory="escape/new")

    def test_existing_file_cannot_be_used_as_dataset_folder(self):
        (self.roots[0] / "Dr.Pavac's Datasets").touch()
        with self.assertRaisesRegex(RootResolutionError, "file blocks"):
            resolve_directories(self.roots, self.source)

    def test_frozen_app_root_is_read_only_even_when_running_from_source(self):
        bundle = self.folder("Studio.app/Contents/Resources/ground_truth")
        with self.assertRaisesRegex(RootResolutionError, "read-only"):
            normalize_root(bundle)

    def test_frozen_windows_library_is_read_only(self):
        library = self.folder("frozen/resources/ground_truth")
        with patch("celluniverse_napari_app.annotations.gt_save_roots.reference_root", return_value=library), \
                patch("celluniverse_napari_app.annotations.gt_save_roots.sys.frozen", True, create=True):
            with self.assertRaisesRegex(RootResolutionError, "read-only"):
                normalize_root(library)

    def test_source_library_is_writable_when_explicitly_selected(self):
        library = self.folder("checkout/resources/ground_truth")
        with patch("celluniverse_napari_app.annotations.gt_save_roots.reference_root", return_value=library), \
                patch("celluniverse_napari_app.annotations.gt_save_roots.sys.frozen", False, create=True):
            self.assertEqual(store_roots(self.settings, [library.parent]), (library,))

    def test_ambiguous_existing_dataset_folders_require_manual_mapping(self):
        self.folder("Dr.Pavac's Datasets/Pos1/Human")
        self.folder("Dr.Pavac's Datasets/Pos1/Manual")
        with self.assertRaisesRegex(RootResolutionError, "Several annotation folders"):
            resolve_directories(self.roots, self.source)

    def test_unfinished_preferred_folder_does_not_leak_into_completed_gt(self):
        normal = self.folder("Dr.Pavac's Datasets/Pos1/Human_Annotation")
        draft = normal / "Unfinished"
        draft.mkdir()
        result = resolve_directories(self.roots, self.source, preferred=draft)
        self.assertEqual(result[0], normal)
        explicit = resolve_directories(self.roots, self.source,
            relative_subdirectory="Dr.Pavac's Datasets/Pos1/Human_Annotation/Unfinished")
        self.assertEqual(explicit[0], draft)

    def test_generic_dataset_names_from_different_sources_stay_separate(self):
        sources = (self.base / "labA/cells/t001.tif", self.base / "labB/cells/t001.tif")
        results = [resolve_directories(self.roots, source) for source in sources]
        self.assertNotEqual(results[0][0], results[1][0])
        self.assertEqual(results[0][0].relative_to(self.roots[0]), results[0][1].relative_to(self.roots[1]))
        self.assertEqual(results[0], resolve_directories(self.roots, sources[0].with_name("t099.tif")))

    def test_unidentified_provider_positions_do_not_merge_by_basename(self):
        first = self.base / "labA/Provider/Pos1/t001.tif"
        second = self.base / "labB/Provider/Pos1/t001.tif"
        self.assertNotEqual(resolve_directories(self.roots, first), resolve_directories(self.roots, second))

    def test_unidentified_numbered_sequences_do_not_merge_by_parent_basename(self):
        first = self.base / "labA/Experiment/01/t001.tif"
        second = self.base / "labB/Experiment/01/t001.tif"
        self.assertNotEqual(resolve_directories(self.roots, first), resolve_directories(self.roots, second))


if __name__ == "__main__":
    unittest.main()
