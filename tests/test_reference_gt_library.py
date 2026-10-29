from __future__ import annotations

import hashlib
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from celluniverse_napari_app.annotations import ground_truth_library as library

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('studio_sync_reference_gt', ROOT / 'scripts/sync_reference_gt.py')
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)
package_spec = importlib.util.spec_from_file_location('studio_reference_package_test', ROOT / 'scripts/package_studio.py')
package = importlib.util.module_from_spec(package_spec)
package_spec.loader.exec_module(package)


class BundledReferenceTests(unittest.TestCase):
    def test_snapshot_declares_every_gt_csv_and_its_unfinished_status(self):
        root = library.reference_root()
        document = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(document['schema'], 'studio_reference_gt_v1')
        records = document['files']
        self.assertTrue(records)
        self.assertEqual(document['csv_files'], len(records))
        actual = {path.relative_to(root).as_posix() for path in root.rglob('*')
                  if path.is_file() and path.suffix.casefold() == '.csv' and not path.name.startswith('.')}
        self.assertEqual(actual, {record['path'] for record in records})
        total = 0
        for record in records:
            with self.subTest(path=record['path']):
                relative = Path(record['path'])
                self.assertFalse(relative.is_absolute())
                self.assertNotIn('..', relative.parts)
                self.assertEqual(relative.suffix.casefold(), '.csv')
                target = root / relative
                data = target.read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), record['sha256'])
                self.assertEqual(len(data), record['bytes'])
                with target.open(encoding='utf-8-sig', newline='') as stream:
                    fields = next(csv.reader(stream), [])
                self.assertFalse(sync._audit.diagnostic_reason(fields))
                total += len(data)
        self.assertEqual(total, document['csv_bytes'])
        self.assertFalse(list(root.rglob('*.yaml')))
        self.assertFalse(list(root.rglob('*.yml')))
        self.assertFalse(list(root.rglob('*.py')))
        drafts = {record['path'] for record in records if record['status'] == 'unfinished'}
        self.assertEqual(document['unfinished_csv_files'], len(drafts))
        self.assertEqual(drafts, {record['path'] for record in records
                                 if sync._audit._unfinished(Path(record['path']))})
        verified = library.verify_library()
        self.assertIs(verified['passed'], True)
        self.assertEqual(verified['csv_files'], len(records))
        self.assertEqual(verified['unfinished_csv_files'], len(drafts))

    def test_candidate_manifest_status_is_not_promoted_to_reference(self):
        records = library.manifest()['files']
        candidates = {record['path'] for record in records if record['status'] == 'candidate'}
        self.assertEqual(len(candidates), 2)
        self.assertEqual(candidates, {record['path'] for record in records
                                     if sync._audit.annotation_status(Path(record['path'])) == 'candidate'})
        self.assertEqual(library.manifest()['candidate_csv_files'], 2)

    def test_pavac_provider_and_position_are_both_required(self):
        for number in range(9):
            with self.subTest(position=number):
                source = Path('/new-user/microscopy/PAVAK_2026') / f'Pos{number}' / 'SPIMA'
                self.assertEqual(library.infer_reference(source).key, f'pavac_pos{number}')
                self.assertIsNone(library.infer_reference(Path('/new-user/another-experiment') / f'Pos{number}' / 'SPIMA'))
        self.assertIsNone(library.infer_reference(Path('/new-user/Pavac/Pos9/SPIMA')))

    def test_dataset_identity_and_sequence_do_not_cross_match(self):
        for source, expected in (
            ('/data/C.elegans/01', 'c_elegans_embryo'),
            ('/data/Fluo-N3DH-CE/01', 'c_elegans_embryo'),
            ('/data/Drosophila/02', 'drosophila_embryo'),
            ('/data/A549 lung cancer/01', 'a549'),
            ('/data/Fluo-C3DH-A549/01', 'a549'),
        ):
            with self.subTest(source=source):
                self.assertEqual(library.infer_reference(Path(source)).key, expected)
        for source in ('/data/C.elegans/02', '/data/Fluo-N3DH-CE/02', '/data/Drosophila/01', '/data/A549/02', '/data/HL60/01', '/data/HL60/02'):
            with self.subTest(wrong_sequence=source):
                self.assertIsNone(library.infer_reference(Path(source)))

    def test_explicit_selection_supports_renamed_folders_and_opt_out(self):
        unknown = Path('/teammate/microscopy/renamed-sequence')
        self.assertIsNone(library.reference_for(unknown))
        self.assertEqual(library.reference_for(unknown, 'pavac_pos7').key, 'pavac_pos7')
        self.assertIsNone(library.reference_for(Path('/data/Pavac/Pos7'), 'none'))
        self.assertIsNone(library.reference_for(unknown, 'missing-library-key'))
        self.assertIsNone(library.reference_for(unknown, hint='HL60'))
        self.assertEqual(library.reference_for(unknown, 'hl60').key, 'hl60')
        self.assertEqual(library.reference_for(unknown, hint='Drosophila embryo').key, 'drosophila_embryo')

    def test_a549_manual_gt_is_available_without_tuning_reports_or_sequence_02(self):
        reference = library.reference_for(Path('/new-user/A549/01'))
        self.assertIsNotNone(reference)
        directories = library.search_directories(reference)
        self.assertTrue(directories)
        self.assertTrue(all(path.is_relative_to(library.reference_root() / 'A549 lung cancer') for path in directories))
        self.assertFalse(any('tuning' in str(path).casefold() for path in directories))
        records = [item for item in library.manifest()['files'] if item['path'].startswith('A549 lung cancer/')]
        self.assertTrue(records)
        self.assertFalse(any('/cell_illuminate_Tuning/' in item['path'] for item in records))
        self.assertIsNone(library.reference_for(Path('/new-user/A549/02')))

    def test_search_uses_only_selected_dataset_and_keeps_unfinished(self):
        reference = library.reference_for(Path('/data/Pavac/Pos1/SPIMA'))
        directories = library.search_directories(reference)
        expected_root = library.reference_root() / "Dr.Pavac's Datasets/Pos1"
        self.assertTrue(directories)
        self.assertTrue(all(path.is_relative_to(expected_root) for path in directories))
        self.assertTrue(any('unfinished' in str(path).casefold() for path in directories))
        self.assertFalse(any('diagnostics' in str(path).casefold() for path in directories))
        self.assertEqual(library.search_directories(None), ())

    def test_writable_output_is_not_inside_reference_and_generic_names_are_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / 'user-output'
            first = Path(directory) / 'lab-A/Pos0/SPIMA'
            second = Path(directory) / 'lab-B/Pos0/SPIMA'
            one = library.writable_dataset_directory(base, first, None)
            two = library.writable_dataset_directory(base, second, None)
            self.assertNotEqual(one, two)
            self.assertEqual(one, library.writable_dataset_directory(base, first, None))
            reference = next(item for item in library.choices() if item.key == 'pavac_pos0')
            linked = library.writable_dataset_directory(base, first, reference)
            self.assertTrue(linked.is_relative_to(base))
            self.assertFalse(library.is_reference_path(linked))


class ReferenceCopyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / 'author-library'
        self.source.mkdir()
        self.destination = self.root / 'snapshot'

    def write(self, relative, data):
        path = self.source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_copy_is_byte_exact_with_bom_crlf_unicode_and_ignores_yaml_and_code(self):
        data = b'\xef\xbb\xbffile,x,y,z,label\r\nt029.tif,1.00000000000001,2,3,' + '极暗细胞'.encode('utf-8') + b'\r\n'
        source = self.write('Dataset/Unfinished/29_细胞🧬1.CSV', data)
        self.write('Dataset/experiment.yaml', b'fake: experiment\n')
        self.write('Dataset/experiment.yml', b'fake: experiment\n')
        self.write('Dataset/algorithm.cc', b'int source;\n')
        self.write('Dataset/.hidden.csv', b'not user CSV')
        report = sync.copy_library(self.source, self.destination)
        target = self.destination / source.relative_to(self.source)
        self.assertEqual(target.read_bytes(), data)
        self.assertEqual(source.read_bytes(), data)
        self.assertEqual(report['csv_files'], 1)
        self.assertEqual(report['unfinished_csv_files'], 1)
        self.assertEqual(report['files'][0]['sha256'], hashlib.sha256(data).hexdigest())
        self.assertFalse((self.destination / 'Dataset/experiment.yaml').exists())
        self.assertFalse((self.destination / 'Dataset/algorithm.cc').exists())
        self.assertNotIn(str(self.source), (self.destination / 'manifest.json').read_text())
        self.assertEqual(sync.copy_library(self.source, self.destination), report)

    def test_existing_different_destination_is_refused_before_any_new_copy(self):
        self.write('a-new.csv', b'x,y,z\n1,2,3\n')
        self.write('z-existing.csv', b'x,y,z\n4,5,6\n')
        self.destination.mkdir()
        old = self.destination / 'z-existing.csv'
        old.write_bytes(b'keep old data')
        with self.assertRaisesRegex(ValueError, 'differs'):
            sync.copy_library(self.source, self.destination)
        self.assertEqual(old.read_bytes(), b'keep old data')
        self.assertFalse((self.destination / 'a-new.csv').exists())

    def test_copy_distinguishes_candidates_and_unfinished_work(self):
        data = b'file,x,y,z\nt001.tif,1,2,3\n'
        self.write('Dataset/1_NeedsReview.csv', data)
        self.write('Dataset/1_PredictedLineage.csv', data)
        self.write('Dataset/Unfinished/1_Predicted.csv', data)
        report = sync.copy_library(self.source, self.destination)
        self.assertEqual(report['candidate_csv_files'], 2)
        self.assertEqual(report['unfinished_csv_files'], 1)
        self.assertEqual(library.verify_library(self.destination)['candidate_csv_files'], 2)

    def test_refresh_archives_retired_and_changed_managed_gt_before_update(self):
        retired = self.write('Dataset/old.csv', b'file,x,y,z\nt001.tif,1,2,3\n')
        changed = self.write('Dataset/edit.csv', b'file,x,y,z\nt002.tif,4,5,6\n')
        sync.copy_library(self.source, self.destination)
        originals = {p.relative_to(self.source).as_posix(): p.read_bytes() for p in (retired, changed)}
        retired.unlink()
        changed.write_bytes(b'file,x,y,z\nt002.tif,7,8,9\n')
        new = self.write('Dataset/f1_3_NeedsReview.csv', b'file,x,y,z\nt003.tif,1,2,3\n')
        archive = self.root / 'history/previous.zip'
        report = sync.copy_library(self.source, self.destination, refresh=True, archive=archive)
        self.assertEqual(report['csv_files'], 2)
        self.assertFalse((self.destination / 'Dataset/old.csv').exists())
        self.assertEqual((self.destination / 'Dataset/edit.csv').read_bytes(), changed.read_bytes())
        self.assertEqual((self.destination / new.relative_to(self.source)).read_bytes(), new.read_bytes())
        with zipfile.ZipFile(archive) as saved:
            for name, data in originals.items():
                self.assertEqual(saved.read(name), data)
            self.assertIn('RESTORE.txt', saved.namelist())
        self.assertTrue(library.verify_library(self.destination)['passed'])

    def test_refresh_refuses_to_retire_locally_edited_or_unmanaged_gt(self):
        source = self.write('old.csv', b'file,x,y,z\nt001.tif,1,2,3\n')
        sync.copy_library(self.source, self.destination)
        source.unlink()
        self.write('new.csv', b'file,x,y,z\nt002.tif,1,2,3\n')
        old = self.destination / 'old.csv'
        old.write_bytes(b'file,x,y,z\nt001.tif,9,8,7\n')
        with self.assertRaisesRegex(ValueError, 'edited snapshot'):
            sync.copy_library(self.source, self.destination, refresh=True, archive=self.root / 'history.zip')
        self.assertFalse((self.root / 'history.zip').exists())
        self.assertFalse((self.destination / 'new.csv').exists())
        self.assertIn(b'9,8,7', old.read_bytes())

    def test_default_sync_cannot_drop_retired_gt_from_manifest(self):
        source = self.write('old.csv', b'file,x,y,z\nt001.tif,1,2,3\n')
        sync.copy_library(self.source, self.destination)
        manifest = (self.destination / 'manifest.json').read_bytes()
        source.unlink()
        self.write('new.csv', b'file,x,y,z\nt002.tif,1,2,3\n')
        with self.assertRaisesRegex(ValueError, '--refresh --archive'):
            sync.copy_library(self.source, self.destination)
        self.assertEqual((self.destination / 'manifest.json').read_bytes(), manifest)
        self.assertTrue((self.destination / 'old.csv').exists())
        self.assertFalse((self.destination / 'new.csv').exists())

    def test_case_only_rename_is_refused_before_removing_old_copy(self):
        source = self.write('old.csv', b'file,x,y,z\nt001.tif,1,2,3\n')
        sync.copy_library(self.source, self.destination)
        source.rename(self.source / 'OLD.csv')
        with self.assertRaisesRegex(ValueError, 'Case-only'):
            sync.copy_library(self.source, self.destination, refresh=True, archive=self.root / 'history.zip')
        self.assertTrue((self.destination / 'old.csv').exists())
        self.assertFalse((self.root / 'history.zip').exists())

    def test_refresh_needs_archive_outside_both_libraries(self):
        source = self.write('one.csv', b'file,x,y,z\nt001.tif,1,2,3\n')
        sync.copy_library(self.source, self.destination)
        source.write_bytes(b'file,x,y,z\nt001.tif,9,8,7\n')
        for archive in (None, self.source / 'history.zip', self.destination / 'history.zip'):
            with self.subTest(archive=archive), self.assertRaises(ValueError):
                sync.copy_library(self.source, self.destination, refresh=True, archive=archive)
        self.assertEqual((self.destination / 'one.csv').read_bytes(), b'file,x,y,z\nt001.tif,1,2,3\n')

    def test_migration_ignores_metrics_even_when_they_have_xyz_columns(self):
        self.write('Dataset/1.csv', b'file,x,y,z\nt001.tif,1,2,3\n')
        self.write('Dataset/reports/frame_metrics.csv', b'frame,prediction_csv,detected,matched,miss\n1,output.csv,2,1,1\n')
        self.write('Dataset/diagnostics/matching.csv', b'cell,x,y,z,assigned_gt,assigned_distance,nearest_gt\na,1,2,3,b,1,b\n')
        report = sync.copy_library(self.source, self.destination)
        self.assertEqual(report['csv_files'], 1)
        self.assertFalse((self.destination / 'Dataset/reports').exists())
        self.assertFalse((self.destination / 'Dataset/diagnostics').exists())

    def test_migration_refuses_unknown_csv_without_guessing_or_partial_copy(self):
        self.write('Dataset/1.csv', b'file,x,y,z\nt001.tif,1,2,3\n')
        self.write('Dataset/unknown.csv', b'mystery,value\na,1\n')
        with self.assertRaisesRegex(ValueError, 'Unknown CSV schema'):
            sync.copy_library(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_source_destination_overlap_is_refused(self):
        self.write('1.csv', b'x,y,z\n1,2,3\n')
        for destination in (self.source, self.source / 'snapshot', self.source.parent):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                sync.copy_library(self.source, destination)

    def test_empty_source_does_not_overwrite_old_manifest(self):
        self.destination.mkdir()
        old = self.destination / 'manifest.json'
        old.write_bytes(b'keep evidence')
        with self.assertRaisesRegex(ValueError, 'No CSV'):
            sync.copy_library(self.source, self.destination)
        self.assertEqual(old.read_bytes(), b'keep evidence')

    def test_linked_csv_cannot_pull_files_outside_explicit_source(self):
        outside = self.root / 'external.csv'
        outside.write_bytes(b'x,y,z\n1,2,3\n')
        link = self.source / 'linked.csv'
        try:
            link.symlink_to(outside)
        except OSError:
            self.skipTest('Symlinks unavailable in this account')
        with self.assertRaisesRegex(ValueError, 'Linked CSV'):
            sync.copy_library(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_snapshot_destination_symlink_cannot_escape_library(self):
        data = b'x,y,z\n1,2,3\n'
        self.write('nested/1.csv', data)
        outside = self.root / 'outside'
        outside.mkdir()
        target = outside / '1.csv'
        target.write_bytes(data)
        self.destination.mkdir()
        try:
            (self.destination / 'nested').symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest('Symlinks unavailable in this account')
        with self.assertRaisesRegex(ValueError, 'destination leaves'):
            sync.copy_library(self.source, self.destination)
        self.assertEqual(target.read_bytes(), data)
        self.assertFalse((self.destination / 'manifest.json').exists())

    def test_verifier_rejects_changed_csv_and_unlisted_csv(self):
        self.write('1.csv', b'x,y,z\n1,2,3\n')
        sync.copy_library(self.source, self.destination)
        target = self.destination / '1.csv'
        original = target.read_bytes()
        target.write_bytes(b'x,y,z\n2,2,3\n')
        with self.assertRaisesRegex(ValueError, 'changed or is incomplete'):
            library.verify_library(self.destination)
        target.write_bytes(original)
        (self.destination / '2.csv').write_bytes(original)
        with self.assertRaisesRegex(ValueError, 'file list differs'):
            library.verify_library(self.destination)

    def test_verifier_rejects_unsafe_manifest_path(self):
        self.write('1.csv', b'x,y,z\n1,2,3\n')
        sync.copy_library(self.source, self.destination)
        manifest_path = self.destination / 'manifest.json'
        original = json.loads(manifest_path.read_text(encoding='utf-8'))
        for unsafe in ('../outside.csv', '/outside.csv', 'D:/outside.csv', '..\\outside.csv'):
            with self.subTest(path=unsafe):
                document = json.loads(json.dumps(original))
                document['files'][0]['path'] = unsafe
                manifest_path.write_text(json.dumps(document), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Unsafe reference'):
                    library.verify_library(self.destination)

    def test_verifier_rejects_tuning_yaml_in_reference_snapshot(self):
        self.write('1.csv', b'x,y,z\n1,2,3\n')
        sync.copy_library(self.source, self.destination)
        (self.destination / 'experiment.yaml').write_bytes(b'fake: experiment\n')
        with self.assertRaisesRegex(ValueError, 'must not contain tuning YAML'):
            library.verify_library(self.destination)

    def test_verifier_rejects_incorrect_total_bytes_or_unfinished_count(self):
        self.write('Unfinished/1.csv', b'x,y,z\n1,2,3\n')
        sync.copy_library(self.source, self.destination)
        manifest = self.destination / 'manifest.json'
        original = json.loads(manifest.read_text(encoding='utf-8'))
        for field in ('csv_bytes', 'unfinished_csv_files'):
            with self.subTest(field=field):
                document = json.loads(json.dumps(original))
                document[field] += 1
                manifest.write_text(json.dumps(document), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'totals do not match'):
                    library.verify_library(self.destination)

    def test_verifier_rejects_status_that_disagrees_with_unfinished_directory(self):
        self.write('Unfinished/1.csv', b'x,y,z\n1,2,3\n')
        sync.copy_library(self.source, self.destination)
        manifest = self.destination / 'manifest.json'
        document = json.loads(manifest.read_text(encoding='utf-8'))
        document['files'][0]['status'] = 'reference'
        manifest.write_text(json.dumps(document), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'status differs from its review markers'):
            library.verify_library(self.destination)


class ReferencePackagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = library.reference_root()
        self.bundled = Path(self.temp.name) / 'bundle/reference'
        shutil.copytree(self.source, self.bundled)

    def test_packager_verifies_every_bundled_csv_and_exact_source_manifest(self):
        report = package.verify_reference_gt_payload(self.source, self.bundled)
        self.assertIs(report['passed'], True)
        manifest = json.loads((self.source / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(report['csv_files'], manifest['csv_files'])
        self.assertEqual(report['unfinished_csv_files'], manifest['unfinished_csv_files'])

    def test_packager_rejects_modified_payload_even_if_manifest_is_unchanged(self):
        manifest = json.loads((self.bundled / 'manifest.json').read_text(encoding='utf-8'))
        target = self.bundled / manifest['files'][0]['path']
        target.write_bytes(target.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'changed or is incomplete'):
            package.verify_reference_gt_payload(self.source, self.bundled)

    def test_packager_rejects_different_manifest_bytes_even_with_same_inventory(self):
        manifest = self.bundled / 'manifest.json'
        manifest.write_bytes(manifest.read_bytes() + b'\n')
        with self.assertRaisesRegex(RuntimeError, 'does not match the source snapshot'):
            package.verify_reference_gt_payload(self.source, self.bundled)


if __name__ == '__main__':
    unittest.main()
