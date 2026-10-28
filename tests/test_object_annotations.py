import json
import unittest
from dataclasses import asdict
from unittest.mock import patch

from qtpy import QtWidgets
import test_synced_lineage_save as fixtures
from celluniverse_napari_app.editor.initial_state_tool import ManualCell, result_cells_from_csv_for_sequence
from celluniverse_napari_app.annotations.annotation_metadata import annotation_color, UNMARKED_COLOR


class ObjectAnnotationTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)
    imported_pair = fixtures.SyncedLineageSaveTests.imported_pair
    save_no = fixtures.SyncedLineageSaveTests.save_no

    def test_metadata_only_overwrite_preserves_source_rows_and_clears_draft(self):
        one = self.write('one.csv', [self.row(1, cellType='Mature cell', custom='keep')])
        two = self.write('two.csv', [self.row(2), self.row(2, 2, custom='untouched')])
        e = self.editor
        e.load_gallery_result_cells_csv([one, two])
        e._gallery_lineage_editable = False
        original = self.read(two)[1][1]
        e.annotate_review_objects([(0, 0), (1, 0)], category='Unknown Spheroid', description='漂浮光团, "未知"\n观察中')
        draft = e._initializer_recovery_path()
        self.assertTrue(draft.exists())
        self.assertEqual(len(e._modified_gallery_cells()), 2)
        self.save_no()
        self.assertFalse(draft.exists())
        fields, rows = self.read(one)
        self.assertIn('objectCategory', fields)
        self.assertEqual(rows[0]['cellType'], 'Mature cell')
        self.assertEqual(rows[0]['custom'], 'keep')
        self.assertEqual(rows[0]['description'], '漂浮光团, "未知"\n观察中')
        untouched = self.read(two)[1][1]
        self.assertTrue(all(untouched[key] == value for key, value in original.items()))
        loaded = result_cells_from_csv_for_sequence(one, e.volume_paths, 7)
        self.assertEqual(loaded[0][1].object_category, 'Unknown Spheroid')
        self.assertEqual(loaded[0][1].description, rows[0]['description'])

    def test_merge_restore_and_undo_keep_metadata_and_family_colors(self):
        self.imported_pair()
        e = self.editor
        cells = e._sequence_editable_cells_by_index
        self.assertEqual(annotation_color(cells[0][0]), UNMARKED_COLOR)
        e.synced_review_link(0, 0, 1, [0, 1])
        draft = e._initializer_recovery_path()
        self.assertTrue(draft.exists())
        color = annotation_color(cells[0][0])
        self.assertNotEqual(color, UNMARKED_COLOR)
        self.assertTrue(all(annotation_color(c) == color for c in cells[1]))
        e.annotate_review_objects([(1, 0)], category='Unknown Spheroid', description='floating')
        self.assertEqual(annotation_color(cells[1][0]), color)
        e.undo_synced_review_link()
        self.assertEqual(e._sequence_editable_cells_by_index[1][0].object_category, '')
        e.annotate_review_objects([(1, 0)], category='Custom object', description='重新标记')
        payload = json.loads(draft.read_text())
        with patch.object(QtWidgets.QMessageBox, 'warning'):
            e._restore_initializer_recovery(payload)
        self.assertEqual(e._sequence_editable_cells_by_index[1][0].description, '重新标记')
        destination = self.root / 'merged.csv'
        e.export_merged_lineage_csv(destination)
        self.assertFalse(draft.exists())
        loaded = result_cells_from_csv_for_sequence(destination, e.volume_paths, 7)
        self.assertEqual([c.description for _, c in loaded], ['', '重新标记', ''])
        self.assertTrue(all(c.manual_lineage_linked for _, c in loaded))

    def test_undo_only_annotation_removes_own_draft(self):
        one = self.write('one.csv', [self.row(1)])
        e = self.editor
        e.load_gallery_result_cells_csv(one)
        e.annotate_review_objects([(0, 0)], description='unsaved')
        self.assertTrue(e._initializer_recovery_path().exists())
        e.undo_synced_review_link()
        self.assertEqual(e.cells[0].description, '')
        self.assertFalse(e._initializer_recovery_path().exists())

    def test_invalid_batch_does_not_apply_partial_annotation(self):
        one = self.write('one.csv', [self.row(1)])
        e = self.editor
        e.load_gallery_result_cells_csv(one)
        with self.assertRaises(ValueError):
            e.annotate_review_objects([(0, 0), (99, 0)], category='Debris')
        self.assertEqual(e.cells[0].object_category, '')

    def test_legacy_saved_working_cells_remain_saved_after_recovery(self):
        self.imported_pair()
        e = self.editor
        cell = ManualCell('saved', 3, 'mature', 2, 3, 4)
        e._working_cells_by_index[2] = [cell]
        old_row = asdict(cell)
        del old_row['object_category'], old_row['description']
        e._working_saved_fingerprints[2] = json.dumps([old_row], sort_keys=True)
        e.annotate_review_objects([(0, 0)], category='Unknown Spheroid')
        payload = e._initializer_recovery_payload()
        with patch.object(QtWidgets.QMessageBox, 'warning'):
            e._restore_initializer_recovery(payload)
        self.assertEqual(e._working_saved_fingerprints[2], e._working_frame_fingerprint(e._working_cells_by_index[2]))
