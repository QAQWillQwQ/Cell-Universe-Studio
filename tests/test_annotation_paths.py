import os
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
import test_synced_lineage_save as fixtures
from celluniverse_napari_app.annotations.annotation_paths import (
    discover_annotation_directory, dataset_output_key,
)


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.config = self.root / 'config'
        self.config.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def folder(self, name):
        p = self.config / name
        p.mkdir(parents=True)
        return p

    def test_human_names_and_typo_are_discovered_without_fixed_paths(self):
        for i, name in enumerate(('Human', 'Human_Annotation_pos7', 'Human_Anotation_pos6', 'Ground Truth', 'Manual annotations')):
            target = self.folder(f"Dr.Pavac's Datasets/Pos{i}/{name}")
            source = self.root / 'PAVAK_2026' / f'Pos{i}' / 'SPIMA' / 't001.tif'
            self.assertEqual(discover_annotation_directory(source, self.config), target)

    def test_renamed_folder_replaces_stale_candidate(self):
        old = self.folder("Dr.Pavac's Datasets/Pos7/Human")
        source = self.root / 'PAVAK_2026/Pos7/SPIMA'
        self.assertEqual(discover_annotation_directory(source, self.config), old)
        new = old.with_name('Human_Annotation_pos7')
        old.rename(new)
        self.assertEqual(discover_annotation_directory(source, self.config), new)

    def test_ambiguity_and_unrelated_position_do_not_pick_wrong_provider(self):
        self.folder('Provider A/Pos7/Human')
        self.folder('Provider B/Pos7/Human')
        self.assertIsNone(discover_annotation_directory(self.root / 'other/Pos7/SPIMA', self.config))
        self.folder("Dr.Pavac's Datasets/Pos7/Human")
        self.folder("Dr.Pavac's Datasets/Pos7/Manual")
        self.assertIsNone(discover_annotation_directory(self.root / 'PAVAK_2026/Pos7/SPIMA', self.config))

    def test_local_gt_and_keys_are_independent_of_frame(self):
        dataset = self.root / 'Pos3'
        target = dataset / 'Ground Truth'
        target.mkdir(parents=True)
        self.assertEqual(discover_annotation_directory(dataset / 'images/t012.tif', self.config), target)
        self.assertEqual(dataset_output_key(dataset / 'images/t012.tif'), dataset_output_key(dataset / 'images/t099.tif'))
        self.assertNotEqual(dataset_output_key(dataset), dataset_output_key(self.root / 'Pos4'))


class OutputSwitchTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown

    def test_single_frame_name_counts_cells_not_duplicate_labels(self):
        self.editor.volume_source_path = self.root / 'PAVAK_2026/Pos6/SPIMA'
        cells = [SimpleNamespace(cell_labels=labels) for labels in (
            ('Diffuse Chromatin', 'diffused chromatin'), ('diffused chromosome',),
            ('Abnormal Spheroid',), (), (), ())]
        self.assertEqual(self.editor._single_frame_csv_name(5, cells, '10042026.1928'),
                         '5_6cells🧬2 pos6 10042026.1928.csv')
        self.assertEqual(self.editor._single_frame_csv_name(5, cells[2:], '10042026.1928'),
                         '5_4cells pos6 10042026.1928.csv')

    def test_loading_datasets_changes_path_and_remembers_manual_override_only_for_one(self):
        cpp = self.root / 'C++'
        targets = {}
        inputs = {}
        for pos, name in ((7, 'Human_Annotation_pos7'), (0, 'Human')):
            target = cpp / 'config' / "Dr.Pavac's Datasets" / f'Pos{pos}' / name
            target.mkdir(parents=True)
            targets[pos] = target
            inputs[pos] = self.root / 'PAVAK_2026' / f'Pos{pos}' / 'SPIMA' / 't001.tif'
            inputs[pos].parent.mkdir(parents=True)
            inputs[pos].touch()
        e = self.editor
        with (patch('celluniverse_napari_app.editor.initial_state_tool.paths.annotation_config_roots', return_value=(cpp / 'config',)),
              patch.object(e, '_confirm_workspace_replacement', return_value=True),
              patch.object(e, 'open_napari_adjuster'),
              patch.object(e, '_prefetch_sequence_previews')):
            def load(pos):
                e.load_tiff_paths([inputs[pos]], source_path=inputs[pos].parent,
                    prepared_first_volume=np.zeros((5, 6, 7), dtype=np.uint8), paths_prevalidated=True)
            load(7)
            self.assertEqual(Path(e.output_dir.text()), targets[7])
            custom = self.root / 'my_annotations'
            e.output_dir.setText(str(custom))
            e._remember_dataset_output_dir(str(custom))
            load(0)
            self.assertEqual(Path(e.output_dir.text()), targets[0])
            load(7)
            self.assertEqual(Path(e.output_dir.text()), custom)

    def test_unknown_dataset_does_not_keep_last_datasets_save_folder(self):
        e = self.editor
        e.output_dir.setText(str(self.root / 'Pos7/Human'))
        e.volume_source_path = self.root / 'unknown_sequence'
        with patch('celluniverse_napari_app.editor.initial_state_tool.paths.annotation_config_roots', return_value=()):
            e._update_dataset_output_dir()
        self.assertNotEqual(e.output_dir.text(), str(self.root / 'Pos7/Human'))


class FrozenAnnotationRootsTests(unittest.TestCase):
    def test_frozen_algorithm_root_does_not_hide_external_annotations(self):
        from celluniverse_napari_app.runtime import paths
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "App/Contents/Frameworks"
            (bundle / "algorithms/CellLumen/config").mkdir(parents=True)
            legacy = root / "legacy"
            human = legacy / "C++/config/Dr.Pavac's Datasets/Pos0/Human"
            human.mkdir(parents=True)
            source = root / "PAVAK_2026/Pos0/SPIMA/t010.tif"
            with patch.object(paths.sys, "_MEIPASS", str(bundle), create=True), patch.object(paths, "STUDIO_ROOT", bundle), patch.object(paths, "LEGACY_PROJECT_ROOT", legacy), patch.dict(os.environ, {}, clear=True):
                algorithm = paths.resolve_cpp_root(bundle)
                roots = paths.annotation_config_roots()
                self.assertEqual(algorithm, bundle / "algorithms/CellLumen")
                self.assertIn(legacy / "C++/config", roots)
                self.assertNotIn(algorithm / "config", roots)
                self.assertEqual(discover_annotation_directory(source, roots[0]), human)
