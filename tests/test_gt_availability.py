import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
os.environ.setdefault('CELL_GENESIS_DISABLE_GLASS', '1')
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import test_synced_lineage_save as fixtures
from celluniverse_napari_app.datasets.gt_availability import GTInventory, _Scan, is_candidate, is_unfinished, review_status, scan, search_roots
from celluniverse_napari_app.annotations import ground_truth_library


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_content_wins_over_name_and_gaps_are_not_invented(self):
        p = self.write('f1~15.csv', 'file,x,y,z\nt001.tif,1,2,3\nSPIMA_t015.tif,1,2,3\n')
        q = self.write('999_wrong_name.csv', 'file,x,y,z\nt005.tif,1,2,3\n')
        index, _, _, _ = scan([self.root])
        self.assertEqual(set(index), {1, 5, 15})
        self.assertEqual(index[5], [q])
        self.assertEqual(index[15], [p])

    def test_versions_legacy_names_and_non_gt_csv(self):
        self.write('Human/Initial_030.csv', 'x,y,z\n1,2,3\n')
        self.write('Human/30_2cells.csv', 'x,y,z\n1,2,3\n')
        self.write('12_notes.csv', 'text\nhello\n')
        index, _, _, _ = scan([self.root])
        self.assertEqual(set(index), {30})
        self.assertEqual(len(index[30]), 2)

    def test_unfinished_human_subfolder_and_uppercase_csv_are_discovered(self):
        finished = self.write('Human_Annotation/29_cells.csv', 'file,x,y,z\nt029.tif,1,2,3\n')
        draft = self.write('Human_Annotation/uNfInIsHeD/29_partial.CSV', 'file,x,y,z\nt029.tif,4,5,6\n')
        index, _, folders, errors = scan([self.root])
        self.assertEqual(set(index), {29})
        self.assertEqual(set(index[29]), {finished, draft})
        self.assertIn(draft.parent, folders)
        self.assertFalse(errors)
        self.assertTrue(is_unfinished(draft))
        self.assertFalse(is_unfinished(finished))

    def test_unfinished_multiframe_csv_uses_actual_rows_not_filename_range(self):
        draft = self.write('Human/Unfinished/f1~15.csv', 'file,x,y,z\nt001.tif,1,2,3\nt015.tif,1,2,3\n')
        index, _, _, _ = scan([self.root])
        self.assertEqual(set(index), {1, 15})
        self.assertEqual(index[15], [draft])

    def test_predictions_are_candidates_and_still_available_for_manual_import(self):
        predicted = self.write('Human/Pos1_f1_40_PredictedLineage_20261025.csv', 'file,x,y,z\nt001.tif,1,2,3\n')
        needs_review = self.write('Human/🎞️f1~41⚠️Pos1_Lineage_NeedsReview.csv', 'file,x,y,z\nt001.tif,4,5,6\n')
        draft = self.write('Human/Unfinished/1_Predicted.csv', 'file,x,y,z\nt001.tif,4,5,6\n')
        index, _, _, _ = scan([self.root])
        self.assertEqual(set(index[1]), {predicted, needs_review, draft})
        self.assertTrue(is_candidate(predicted))
        self.assertTrue(is_candidate(needs_review))
        self.assertEqual(review_status(draft), 'unfinished')
        self.assertFalse(is_candidate(draft))

    def test_bundled_status_ignores_drafts_named_install_parent_without_disk_io(self):
        reference = self.root / 'Drafts/Cell Genesis Studio.app/Contents/Resources/celluniverse_napari_app/resources/ground_truth'
        finished = reference / 'Pavac/Pos0/Human/1.csv'
        draft = reference / 'Pavac/Pos0/Human/Unfinished/1.csv'
        with patch.object(ground_truth_library, 'reference_root', return_value=reference), \
             patch.object(Path, 'open', side_effect=AssertionError('status classification must not open files')), \
             patch.object(Path, 'stat', side_effect=AssertionError('status classification must not stat paths')):
            self.assertFalse(is_unfinished(finished))
            self.assertTrue(is_unfinished(draft))

    def test_frameworks_resource_alias_uses_the_same_lexical_status_boundary(self):
        app = self.root / 'Unfinished/Cell Genesis Studio.app/Contents'
        canonical = app / 'Resources/celluniverse_napari_app/resources/ground_truth'
        alias = app / 'Frameworks/celluniverse_napari_app/resources/ground_truth'
        with patch.object(ground_truth_library, 'reference_root', return_value=canonical), \
             patch.object(Path, 'open', side_effect=AssertionError('status classification must not open files')), \
             patch.object(Path, 'stat', side_effect=AssertionError('status classification must not stat paths')):
            self.assertFalse(is_unfinished(alias / 'Pavac/Pos0/Human/1.csv'))
            self.assertTrue(is_unfinished(alias / 'Pavac/Pos0/Human/uNfInIsHeD/1.csv'))
            self.assertTrue(is_unfinished(self.root / 'external/Unfinished/1.csv'))

    def test_scan_is_bounded_and_excludes_reports_and_archives(self):
        csv = 'file,x,y,z\nt029.tif,1,2,3\n'
        expected = self.write('initial_files/00_verified_starts/initial_29.csv', csv)
        self.write('images/arbitrary/deeper/29.csv', csv)
        self.write('Human/diagnostics/29.csv', csv)
        self.write('Human/.studio-backups/29.csv', csv)
        self.write('Human/backup/29.csv', csv)
        index, _, folders, _ = scan([self.root])
        self.assertEqual(index, {29: [expected]})
        self.assertNotIn(self.root / 'images/arbitrary', folders)
        self.assertNotIn(self.root / 'Human/.studio-backups', folders)

    def test_header_only_and_invalid_coordinate_csv_do_not_claim_gt(self):
        self.write('1.csv', 'x,y,z\n')
        self.write('2.csv', 'x,y,z\nnot,a,cell\n')
        self.write('3.csv', 'x,y,z\nnan,2,3\n')
        self.write('4.csv', 'x,y,z\n1,inf,3\n')
        _, cache, _, _ = scan([self.root])
        with patch.object(Path, 'open', side_effect=AssertionError('reparsed rejected CSV')):
            self.assertEqual(scan([self.root], cache)[0], {})

    def test_intentionally_saved_empty_single_frames_are_existing_gt(self):
        empty = self.write('12_0cells pos1 10202026.1111.csv', 'file,name,x,y,z\n')
        checked = self.write('✅13_0cells_pos1_10202026.1112.csv', '\ufefffile,name,x,y,z\n')
        unfinished = self.write('Human/Unfinished/14_0cells pos1 10202026.1113.csv', 'x,y,z\n')
        index, _, _, errors = scan([self.root])
        self.assertEqual(index, {12: [empty], 13: [checked], 14: [unfinished]})
        self.assertFalse(errors)
        self.assertTrue(is_unfinished(unfinished))

    def test_empty_marker_does_not_turn_invalid_data_rows_into_gt(self):
        self.write('12_0cells.csv', 'x,y,z\ninvalid,2,3\n')
        self.write('13_0cells.csv', 'x,y,z\nnan,2,3\n')
        self.write('14_0cells.csv', 'x,y,z\n,,\n')
        self.write('15_0cells.csv', 'x,y\n')
        self.write('16_0cellssomething.csv', 'x,y,z\n')
        self.assertEqual(scan([self.root])[0], {})

    def test_header_only_multi_frame_ranges_do_not_invent_coverage(self):
        for name in ('12.csv', '12~15_0cells.csv', '🎞️f12~15_0cells.csv', 'Initial_12~15_0cells.csv'):
            self.write(name, 'file,x,y,z\n')
        self.assertEqual(scan([self.root])[0], {})

    def test_empty_single_frame_gt_is_cached_without_reparsing(self):
        empty = self.write('✅12_0cells pos1 10202026.1111.csv', 'file,x,y,z\n')
        _, cache, _, _ = scan([self.root])
        with patch.object(Path, 'open', side_effect=AssertionError('reparsed empty GT')):
            self.assertEqual(scan([self.root], cache)[0], {12: [empty]})

    def test_background_error_is_reported_instead_of_escaping_qt(self):
        job = _Scan(7, (self.root,), {})
        results = []
        job.signals.done.connect(lambda generation, result: results.append((generation, result)))
        with patch('celluniverse_napari_app.datasets.gt_availability.scan', side_effect=RuntimeError('failed lookup')):
            job.run()
        self.assertEqual(results[0][0], 7)
        self.assertIn('failed lookup', results[0][1][3][0])

    def test_unchanged_files_not_reparsed_and_rename_refreshes(self):
        p = self.write('1.csv', 'file,x,y,z\nt001.tif,1,2,3\n')
        _, cache, _, _ = scan([self.root])
        with patch.object(Path, 'open', side_effect=AssertionError('reparsed')):
            index, _, _, _ = scan([self.root], cache)
        self.assertEqual(set(index), {1})
        p.rename(self.root / 'renamed.csv')
        index, cache, _, _ = scan([self.root], cache)
        self.assertEqual(index[1][0].name, 'renamed.csv')
        (self.root / 'renamed.csv').unlink()
        self.assertEqual(scan([self.root], cache)[0], {})

    def test_pos_directory_without_human_folder_is_found(self):
        config = self.root / 'config'
        pos = config / "Dr.Pavac's Datasets/Pos2"
        pos.mkdir(parents=True)
        roots = search_roots(self.root / 'PAVAK_2026/Pos2/SPIMA', config, self.root / 'Manual Initials')
        self.assertIn(pos, roots)
        self.assertNotIn(self.root / 'Manual Initials', roots)


class NoticeTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown

    def test_frame_refresh_only_queries_memory(self):
        from types import SimpleNamespace
        inventory = SimpleNamespace(pending=False, files=lambda f: [self.root / 'existing.csv'] if f == 1 else [])
        self.editor._gt_inventory = inventory
        with patch.object(Path, 'open', side_effect=AssertionError('disk IO during frame refresh')):
            self.editor._refresh_existing_gt_notice()
        self.assertIn('frame 1', self.editor.gt_existing_notice.text())
        self.assertFalse(self.editor.gt_existing_button.isHidden())
        self.editor.current_volume_index = 1
        self.editor._refresh_existing_gt_notice()
        self.assertTrue(self.editor.gt_existing_button.isHidden())

    def test_inventory_status_queries_only_memory(self):
        finished = self.root / 'Human/29.csv'
        unfinished = self.root / 'Human/UNFINISHED/29.csv'
        candidate = self.root / 'Human/29_NeedsReview.csv'
        inventory = GTInventory(self.editor)
        inventory.frames = {29: [finished, unfinished, candidate]}
        with patch.object(Path, 'open', side_effect=AssertionError('disk IO during status query')), \
             patch.object(Path, 'stat', side_effect=AssertionError('disk IO during status query')):
            self.assertEqual(inventory.files(29), [finished, unfinished, candidate])
            self.assertEqual(inventory.finished_files(29), (finished,))
            self.assertEqual(inventory.unfinished_files(29), (unfinished,))
            self.assertEqual(inventory.candidate_files(29), (candidate,))
            self.assertEqual(inventory.unfinished_files(30), ())

    def test_candidate_notice_does_not_claim_a_verified_reference(self):
        inventory = GTInventory(self.editor)
        inventory.frames = {1: [self.root / 'Human/1_NeedsReview.csv']}
        self.editor._gt_inventory = inventory
        self.editor._refresh_existing_gt_notice()
        self.assertEqual(self.editor.gt_existing_button.text(), 'Needs review · 1')
        self.assertIn('0 reference CSV(s)', self.editor.gt_existing_notice.text())
        self.assertIn('not verified GT', self.editor.gt_existing_notice.text())
        self.assertFalse(self.editor.gt_existing_button.isHidden())

    def test_mixed_notice_keeps_unfinished_and_candidates_separate(self):
        inventory = GTInventory(self.editor)
        inventory.frames = {1: [self.root / 'Human/1.csv', self.root / 'Human/1_Predicted.csv',
                                self.root / 'Human/Unfinished/1.csv']}
        self.editor._gt_inventory = inventory
        self.editor._refresh_existing_gt_notice()
        self.assertEqual(self.editor.gt_existing_button.text(), 'GT · 1 | Unfinished · 1 | Needs review · 1')


if __name__ == '__main__':
    unittest.main()
