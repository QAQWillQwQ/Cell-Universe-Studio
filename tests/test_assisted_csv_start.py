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
        (self.clean / 't000.tif').write_bytes((self.clean / 't001.tif').read_bytes())
        config = module.resolve_monitor_dataset(self.clean, preset)
        self.assertEqual((config['start'], config['end']), (0, 36))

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
        original = path.read_bytes()
        path.write_bytes(original[:40])
        config = self.resolve(folder=self.clean)[2]
        self.assertEqual(config['end'], 35)
        self.assertIn('t036.tif', config['input_notice'])
        direct = module.resolve_monitor_dataset(self.clean, default_engine_yaml())
        self.assertEqual((direct['end'], direct['input_notice']), (35, config['input_notice']))
        for inputs in (direct, config):
            submitted = dict(inputs, end=36, manual_voxel_ratio='1:1:4')
            checked = module.check_run_inputs(submitted)
            self.assertEqual((checked['requested_end'], checked['end']), (36, 35))
            self.assertIn('t036.tif', checked['input_notice'])
            self.assertNotIn('end', module.check_run_inputs(dict(submitted, end=34)))
        path.write_bytes(original)
        restored = self.resolve(folder=self.clean)[2]
        self.assertEqual(restored['end'], 36)
        self.assertNotIn('input_notice', restored)

    def test_does_not_bridge_an_unreadable_interior_frame(self):
        config = self.resolve(folder=self.clean)[2]
        (self.clean/'t033.tif').write_bytes(b'broken')
        self.assertEqual(self.resolve(folder=self.clean)[2]['end'], 32)
        with self.assertRaisesRegex(ValueError, 't033.tif'):
            module.check_run_inputs(config)
        (self.clean/'t031.tif').write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError, 't031.tif'):
            self.resolve(folder=self.clean)
        with self.assertRaisesRegex(ValueError, 't031.tif'):
            module.check_run_inputs(dict(config, end=31))
        with self.assertRaisesRegex(ValueError, 'at least one later'):
            module.check_run_inputs(dict(config, end=30))

    def test_finished_sequence_does_not_start_empty_run(self):
        folder = self.images('Finished', range(1, 31))
        with self.assertRaisesRegex(ValueError, 'no later TIFF'):
            self.resolve(folder=folder)

    def test_wrong_position_explicit_folder_rejected(self):
        folder = self.root/'Pavac/Pos1'; folder.mkdir()
        for f in range(1, 37): (folder/f't{f:03}.tif').touch()
        with self.assertRaisesRegex(ValueError, 'different dataset'):
            self.resolve(folder=folder)

    def test_voxel_spacing_uses_seed_or_acquisition_and_identifies_fallback(self):
        import numpy as np
        import tifffile
        tiff = self.root / 'frame001.ome.tif'
        tifffile.imwrite(tiff, np.zeros((2, 3, 4), dtype=np.uint8), photometric='minisblack',
                         metadata={'axes':'ZYX','PhysicalSizeX':0.25, 'PhysicalSizeY':0.25, 'PhysicalSizeZ':1.5})
        plain = self.root / 't001.tif'
        tifffile.imwrite(plain, np.zeros((2, 3, 4), dtype=np.uint8), photometric='minisblack')
        self.assertEqual(module.run_voxel_calibration(tiff, 1),
                         dict(voxel_calibration_source='metadata', voxel_spacing_xyz=[0.25, 0.25, 1.5]))
        self.assertEqual(module.run_voxel_calibration(plain, 1), dict(voxel_calibration_source='preset'))
        seed = self.root / 'review.csv'
        header = 'file,voxel_size_x,voxel_size_y,voxel_size_z,voxelCalibrationSource\n'
        seed.write_text(header + 't001.tif,.25,.25,1.5,manual\nt002.tif,.5,.5,2,estimated\n')
        self.assertEqual(module.run_voxel_calibration(tiff, 1, seed)['voxel_calibration_source'], 'manual')
        seed.write_text(header + 't001.tif,.25,.25,1.5,\n')
        self.assertEqual(module.run_voxel_calibration(plain, 1, seed)['voxel_calibration_source'], 'legacy_csv')
        seed.write_text(header + 't001.tif,.251,.251,1.5,\n')
        self.assertEqual(module.run_voxel_calibration(tiff, 1, seed),
                         dict(voxel_spacing_xyz=[.25,.25,1.5], voxel_calibration_source='metadata'))
        seed.write_text(header + 't001.tif,,,,')
        self.assertEqual(module.run_voxel_calibration(tiff, 1, seed)['voxel_calibration_source'], 'metadata')
        with self.assertRaisesRegex(ValueError, 'no confirmed physical voxel spacing'):
            module.run_voxel_calibration(plain, 1, seed)
        for value, expected in (('.25,.25,1.5,estimated', 'estimated'), ('.25,.25,1.5,preset','preset'),
                                ('.25,NaN,1.5,manual','positive'), ('.25,.25,3,manual','differs')):
            seed.write_text(header + 't001.tif,' + value + '\n')
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, expected):
                module.run_voxel_calibration(tiff, 1, seed)
        seed.write_text(header + 't001.tif,.25,.25,1.5,manual\nt001.tif,.25,.25,2,manual\n')
        with self.assertRaisesRegex(ValueError, 'within frame 1'):
            module.run_voxel_calibration(tiff, 1, seed)
        seed.write_text(header + 't001.tif,.25,.3,.125,manual\n')
        self.assertEqual(module.run_voxel_calibration(plain, 1, seed),
                         dict(voxel_spacing_xyz=[.25,.3,.125], voxel_calibration_source='manual'))
        header = header.rstrip() + ',voxelDisplayRatioXYZ\n'
        seed.write_text(header + 't001.tif,,,,relative,1:1:6\n')
        self.assertEqual(module.run_voxel_calibration(tiff, 1, seed)['voxel_spacing_xyz'], [0.25, 0.25, 1.5])
        self.assertEqual(module.run_voxel_calibration(plain, 1, seed),
                         dict(voxel_ratio_xyz=[1, 1, 6], voxel_calibration_source='relative'))
        seed.write_text(header + 't001.tif,,,,relative,1:1:4\n')
        with self.assertRaisesRegex(ValueError, 'ratio .* disagrees with the selected ratio'):
            module.run_voxel_calibration(tiff, 1, seed)
        seed.write_text(header + 't001.tif,,,,relative,2:3:1\n')
        self.assertEqual(module.run_voxel_calibration(plain, 1, seed),
                         dict(voxel_ratio_xyz=[1.,1.5,.5], voxel_calibration_source='relative'))
        tifffile.imwrite(tiff, np.zeros((2, 3, 4), dtype=np.uint8), photometric='minisblack',
                         metadata={'axes':'ZYX','PhysicalSizeX':.25, 'PhysicalSizeY':.375, 'PhysicalSizeZ':.125})
        self.assertEqual(module.run_voxel_calibration(tiff, 1, seed),
                         dict(voxel_spacing_xyz=[.25,.375,.125], voxel_calibration_source='metadata'))

    def test_worm_acquisition_tags_and_historical_display_ratio(self):
        import numpy as np
        import tifffile

        folder = self.root / 'Fluo-N3DH-CE' / '01'
        folder.mkdir(parents=True)
        image = folder / 't001.tif'
        pixels = np.zeros((3, 4, 5), dtype=np.uint16)
        tifffile.imwrite(image, pixels, photometric='minisblack', resolution=(111111, 111111),
                         resolutionunit='CENTIMETER', extratags=[
                             (65000, '2I', 1, (0, 1), True), (65001, '2I', 1, (10000, 1), True)])
        measured = module.run_voxel_calibration(image, 1)
        self.assertEqual(measured['voxel_calibration_source'], 'metadata')
        np.testing.assert_allclose(measured['voxel_spacing_xyz'], [10000/111111, 10000/111111, 1.])
        seed = self.root / 'legacy.csv'
        for source in ('profile', ''):
            seed.write_text('file,voxel_size_x,voxel_size_y,voxel_size_z,voxelCalibrationSource\n'
                            f't001.tif,1,1,7,{source}\n')
            with self.assertRaisesRegex(ValueError, 'Voxel X differs'):
                module.run_voxel_calibration(image, 1, seed)
        tifffile.imwrite(image, pixels, photometric='minisblack')
        with self.assertRaisesRegex(ValueError, 'historical 1:1:7'):
            module.run_voxel_calibration(image, 1, seed)
        seed.write_text('file,voxelDisplayRatioXYZ,voxelCalibrationSource\nt001.tif,1:1:7,relative\n')
        self.assertEqual(module.run_voxel_calibration(image, 1, seed),
                         dict(voxel_ratio_xyz=[1.,1.,7.], voxel_calibration_source='relative'))

    def test_manual_monitor_ratio_without_seed_checks_partial_metadata_and_missing_input(self):
        import numpy as np
        import tifffile
        folder = self.root / 'unknown'
        folder.mkdir()
        image = folder / 't001.tif'
        tifffile.imwrite(image, np.zeros((2, 3, 4), dtype=np.uint8), photometric='minisblack',
                         resolution=(20000, 10000), resolutionunit='CENTIMETER')
        config = dict(input_dir=str(folder), start=1, end=1, manual_voxel_ratio='')
        with self.assertRaisesRegex(ValueError, 'Manual voxel ratio'):
            module.check_run_inputs(config)
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            module.check_run_inputs(dict(config, manual_voxel_ratio='7'))
        self.assertEqual(module.check_run_inputs(dict(config, manual_voxel_ratio='1:2:0.25')),
                         dict(voxel_ratio_xyz=[1.,2.,.25], voxel_calibration_source='relative'))

    def test_manual_measurement_overrides_directory_profile_and_checks_real_xml(self):
        import tifffile
        import numpy as np

        folder = self.root / 'PAVAK_2026' / 'Pos3'
        folder.mkdir(parents=True)
        image = folder / 't001.tif'
        tifffile.imwrite(image, np.zeros((2, 3, 4), np.uint8), photometric='minisblack')
        seed = self.root / 'manual.csv'
        seed.write_text('file,voxel_size_x,voxel_size_y,voxel_size_z,voxelCalibrationSource\n'
                        't001.tif,.25,.25,1,manual\n')
        self.assertEqual(module.run_voxel_calibration(image, 1)['voxel_calibration_source'], 'profile')
        self.assertEqual(module.run_voxel_calibration(image, 1, seed),
                         dict(voxel_spacing_xyz=[.25,.25,1], voxel_calibration_source='manual'))
        (folder / 'Microscope.xml').write_text('<Acquisition><resolution xyRes="0.5" zRes="1" /></Acquisition>')
        with self.assertRaisesRegex(ValueError, 'Voxel X differs.*Microscope.xml'):
            module.run_voxel_calibration(image, 1, seed)

    def test_resampled_tiff_keeps_its_xy_and_rejects_z_from_conflicting_xml(self):
        from celluniverse_napari_app.datasets.voxel_calibration import FrameVoxelCalibration, read_tiff_voxel_size_metadata
        import numpy as np
        import tifffile

        folder = self.root / 'PAVAK_2026' / 'resampled'
        folder.mkdir(parents=True)
        image = folder / 't001.tif'
        tifffile.imwrite(image, np.zeros((3,4,5), np.uint8), photometric='minisblack',
                         resolution=(10000/.1625, 10000/.1625), resolutionunit='CENTIMETER')
        xml = folder / 'acquisition.xml'
        xml.write_text('<acquisition><resolution xyRes="0.325" zRes="2"/></acquisition>')
        header = read_tiff_voxel_size_metadata(image)
        self.assertEqual(set(header), {'x', 'y'})
        with self.assertRaisesRegex(ValueError, 'Manual voxel ratio'):
            module.run_voxel_calibration(image, 1, ratio_input='')
        self.assertEqual(module.run_voxel_calibration(image, 1, ratio_input='4'),
                         dict(voxel_calibration_source='relative', voxel_ratio_xyz=[1.,1.,4.]))
        with tifffile.TiffFile(image) as tiff:
            FrameVoxelCalibration([1.,1.,4.], 'relative').check(tiff, image, 1)
            with self.assertRaisesRegex(ValueError, 'conflicting acquisition XML'):
                FrameVoxelCalibration([.1625,.1625,.65], 'profile').check(tiff, image, 1)
        xml.write_text('<acquisition><resolution xyRes="0.1625" zRes="1.3"/></acquisition>')
        compatible = module.run_voxel_calibration(image, 1, ratio_input='')
        self.assertEqual(compatible['voxel_calibration_source'], 'metadata')
        self.assertEqual(compatible['voxel_spacing_xyz'], [header['x'][0],header['y'][0],1.3])

    def test_input_snapshot_checks_later_tiff_headers_without_decoding_pixels(self):
        import tifffile
        import numpy as np
        from celluniverse_napari_app.datasets.voxel_calibration import FrameVoxelCalibration

        first, second = self.root / 't001.ome.tif', self.root / 't002.ome.tif'
        volume = np.zeros((3, 4, 5), dtype=np.uint16)
        for path, z in ((first, 1), (second, 2)):
            tifffile.imwrite(path, volume, metadata=dict(axes='ZYX', PhysicalSizeX=.25,
                             PhysicalSizeY=.25, PhysicalSizeZ=z), photometric='minisblack')
        with patch.object(tifffile.TiffPage, 'asarray', side_effect=AssertionError('decoded pixels')):
            for reason, metric in (('manual',[.25,.25,1]), ('relative',[1,1,4]), ('preset',[1,1,4])):
                reader = FrameVoxelCalibration(metric, reason)
                with tifffile.TiffFile(first) as tif:
                    reader.check(tif, first, 1)
                with tifffile.TiffFile(second) as tif, self.assertRaisesRegex(ValueError, 'Frame 2.*voxel Z.*frame 1'):
                    reader.check(tif, second, 2)
            reader = FrameVoxelCalibration([1,1,4], 'relative')
            with tifffile.TiffFile(second) as tif, self.assertRaisesRegex(ValueError, 'Frame 2.*ratio'):
                reader.check(tif, second, 2)
