import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
os.environ.setdefault('CELL_GENESIS_DISABLE_GLASS', '1')
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import test_synced_lineage_save as fixtures
from celluniverse_napari_app.gt_availability import scan, search_roots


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


if __name__ == '__main__':
    unittest.main()
