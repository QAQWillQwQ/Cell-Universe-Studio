import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
from celluniverse_napari_app.runtime import assisted_csv_start as module
from celluniverse_napari_app.runtime.assisted_run_controller import default_engine_yaml


class ContinuationInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root/'Pavac/Pos0/seed.csv'; self.source.parent.mkdir(parents=True)
        rows = [dict(file=f't{f:03}.tif', name='A', nodeId='A', x=4, y=5, z=8,
                     aRadius=2, bRadius=2, cRadius=3, manualLineageLinked=1) for f in range(1, 31)]
        with self.source.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
        self.clean = self.images('CleanData', range(1, 37))
        self.original = self.images('Original', range(1, 40))
        self.settings = module.SettingsSnapshot({'initial_state/recent_tiff_sources': json.dumps([
            {'path':str(self.clean)}, {'path':str(self.original)}])})
        self.history = self.root/'sessions'; self.history.mkdir()
        patcher = patch('celluniverse_napari_app.datasets.dataset_gallery.default_dataset_records', return_value=[])
        patcher.start(); self.addCleanup(patcher.stop)

    def images(self, name, frames):
        folder = self.root/'Pavac/Pos0'/name; folder.mkdir()
        import numpy as np
        import tifffile
        for f in frames:
            tifffile.imwrite(folder/f't{f:03}.tif', np.zeros((2, 3, 4), np.uint8), photometric='minisblack')
        return folder

    def resolve(self, **kwargs):
        return module.resolve_continuation(self.source, self.settings, default_engine_yaml(), history=self.history, **kwargs)

    def test_same_position_with_two_acquisitions_needs_evidence(self):
        selection, matches, config = self.resolve()
        self.assertEqual(len(matches), 2); self.assertIsNone(config)
        self.assertEqual(selection.frames[-1], 30)

    def test_single_tiff_and_ambiguous_folder_on_monitor(self):
        preset = default_engine_yaml()
        config = module.resolve_monitor_dataset(self.clean / 't012.tif', preset)
        self.assertEqual((config['dataset'], config['start'], config['end']), ('Pos0', 1, 36))
        with self.assertRaisesRegex(ValueError, 'several TIFF sequences'):
            module.resolve_monitor_dataset(self.clean.parent, preset)
        with self.assertRaises(FileNotFoundError):
            module.resolve_monitor_dataset(self.clean / 'absent.tif', preset)
        (self.clean / 't000.tif').touch()
        with self.assertRaisesRegex(ValueError, 't000.tif'):
            module.resolve_monitor_dataset(self.clean, preset)

    def test_exact_csv_history_chooses_clean_and_never_reuses_output(self):
        old = self.history/'previous'; old.mkdir()
        (old/'studio_session_input.json').write_text(json.dumps(dict(reviewed_csv=str(self.source), input_dir=str(self.clean))))
        selection, matches, config = self.resolve()
        self.assertEqual(config['input_dir'], str(self.clean))
        self.assertEqual((config['dataset'], config['start'], config['end']), ('Pos0', 30, 36))
        self.assertEqual(config['reviewed_csv_sha256'], selection.source_hashes[self.source])
        self.assertNotEqual(config['output_root'], self.resolve()[2]['output_root'])
        self.assertFalse(Path(config['output_root']).exists())

    def test_embedded_binding_precedes_history_and_preserves_the_full_dataset_name(self):
        title = "细胞 / Culture A"
        with self.source.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with self.source.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*rows[0], "datasetName", "datasetTiffFolder"])
            writer.writeheader()
            writer.writerows(dict(row, datasetName=title, datasetTiffFolder=str(self.clean)) for row in rows)
        old = self.history / "previous"
        old.mkdir()
        (old / "studio_session_input.json").write_text(json.dumps(dict(reviewed_csv=str(self.source),
                                                                        input_dir=str(self.original))))
        selection, _, config = self.resolve()
        self.assertEqual((selection.dataset_name, config["dataset"], config["input_dir"]),
                         (title, title, str(self.clean)))
        self.assertEqual(Path(config["output_root"]).parent, self.history)
        with self.assertRaisesRegex(ValueError, "different TIFF acquisition"):
            self.resolve(folder=self.original)

    def test_other_csv_history_cannot_select_acquisition(self):
        old = self.history/'previous'; old.mkdir()
        (old/'studio_session_input.json').write_text(json.dumps(dict(reviewed_csv=str(self.source.with_name('other.csv')), input_dir=str(self.clean))))
        self.assertIsNone(self.resolve()[2])

    def test_marked_review_boundary_precedes_unreviewed_tail_and_timestamp(self):
        self.source = self.source.rename(self.source.with_name('1~18✅19-30⚠️Pos0_12062026.1532.csv'))
        self.assertEqual(self.resolve(folder=self.clean)[2]['start'], 18)
        self.assertEqual(module.marked_review_end('🎞️f1~55✅Pos4_Lineage_12062026.1532.csv'), 55)
        self.source = self.source.rename(self.source.with_name('1~35✅Pos0.csv'))
        with self.assertRaisesRegex(ValueError, 'no records for that frame'):
            self.resolve(folder=self.clean)
        self.source = self.source.rename(self.source.with_name('1-30⚠️Pos0.csv'))
        with self.assertRaisesRegex(ValueError, 'without a trusted endpoint'):
            self.resolve(folder=self.clean)

    def test_folder_choice_reuses_inspection_and_rejects_modified_csv(self):
        selection, _, _ = self.resolve()
        with patch.object(module, 'inspect_csv_selection', side_effect=AssertionError('parsed twice')):
            self.assertEqual(self.resolve(folder=self.clean, selection=selection)[2]['start'], 30)
            with self.source.open('a') as stream:
                stream.write('\n')
            with self.assertRaises(ValueError):
                self.resolve(folder=self.clean, selection=selection)

    def test_missing_future_frame_blocks_start(self):
        (self.clean/'t031.tif').unlink()
        with self.assertRaisesRegex(ValueError, 'TIFF frames are missing: 31'):
            self.resolve(folder=self.clean)

    def test_truncated_tail_limits_run_and_records_reason(self):
        path = self.clean/'t036.tif'
        path.write_bytes(path.read_bytes()[:40])
        config = self.resolve(folder=self.clean)[2]
        self.assertEqual(config['end'], 35)
        self.assertIn('t036.tif', config['input_notice'])

    def test_does_not_bridge_an_unreadable_interior_frame(self):
        (self.clean/'t033.tif').write_bytes(b'broken')
        self.assertEqual(self.resolve(folder=self.clean)[2]['end'], 32)
        (self.clean/'t031.tif').write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError, 't031.tif'):
            self.resolve(folder=self.clean)

    def test_finished_sequence_does_not_start_empty_run(self):
        folder = self.images('Finished', range(1, 31))
        with self.assertRaisesRegex(ValueError, 'no later TIFF'):
            self.resolve(folder=folder)

    def test_wrong_position_explicit_folder_rejected(self):
        folder = self.root/'Pavac/Pos1'; folder.mkdir()
        for f in range(1, 37): (folder/f't{f:03}.tif').touch()
        with self.assertRaisesRegex(ValueError, 'different dataset'):
            self.resolve(folder=folder)
