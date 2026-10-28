"""GT and detection edits must survive independent save/clear operations."""
from dataclasses import asdict
import unittest
from unittest.mock import patch

from qtpy import QtCore, QtGui, QtWidgets
from test_gt_multiple_sources import MultipleGTTests
from celluniverse_napari_app.editor.initial_state_tool import (
    AUTO_DETECT_NOTE, GALLERY_CELLS_CENTER_LAYER_NAME, InitialStateBuilder,
    result_cells_from_csv_for_sequence,
)


class AnnotationWorkingTests(unittest.TestCase):
    setUpClass = classmethod(MultipleGTTests.setUpClass.__func__)
    setUp = MultipleGTTests.setUp
    tearDown = MultipleGTTests.tearDown
    write = MultipleGTTests.write

    def import_both(self):
        e = self.editor
        e.frame_spin.setValue(1)
        e.load_gallery_result_cells_csv(self.one)
        gt = e.cells[0]
        gt.x = 7.125
        detection = self.root / 'detection.csv'
        detection.write_text('file,name,x,y,z,aRadius,bRadius,cRadius\nt001.tif,detected,8,9,10,4,3,2\n')
        e._import_auto_detect_csv(detection)
        return gt, e.cells[0]

    def test_same_frame_sources_are_independent_and_switchable(self):
        gt, auto = self.import_both()
        e = self.editor
        self.assertFalse(e._editing_annotations())
        self.assertEqual(len(e.cells), 1)
        self.assertIs(e._sequence_editable_cells_by_index[0][0], gt)
        auto.x = 11.75
        e._switch_editing_source('annotations')
        self.assertIs(e.cells[0], gt)
        self.assertEqual(gt.x, 7.125)
        e._switch_editing_source('working')
        self.assertIs(e.cells[0], auto)
        self.assertEqual(auto.x, 11.75)
        self.assertTrue(e.multi_frame_save_widget.isHidden())
        self.assertTrue(e.output_dir.isEnabled())

    def test_missing_gt_cannot_block_working_save(self):
        gt, auto = self.import_both()
        self.one.rename(self.root / 'renamed.csv')
        self.editor.output_dir.setText(str(self.root / 'saved'))
        with patch.object(QtWidgets.QMessageBox, 'information'):
            self.editor.save_csv()
        files = list((self.root / 'saved').glob('*.csv'))
        self.assertEqual(len(files), 1)
        loaded = result_cells_from_csv_for_sequence(files[0], self.editor.volume_paths, self.editor.z_display_scale())
        self.assertEqual(len(loaded), 1)
        self.assertAlmostEqual(loaded[0][1].x, auto.x)
        self.assertIs(self.editor._sequence_editable_cells_by_index[0][0], gt)

    def test_missing_gt_can_export_new_gt_file_from_snapshot(self):
        e = self.editor
        e.load_gallery_result_cells_csv(self.one)
        e.cells[0].x = 12.5
        self.one.rename(self.root / 'renamed.csv')
        target = self.root / 'rescued_gt.csv'
        e.export_merged_lineage_csv(target, adopt=False)
        loaded = result_cells_from_csv_for_sequence(target, e.volume_paths, e.z_display_scale())
        self.assertEqual(loaded[0][1].x, 12.5)
        self.assertFalse(self.one.exists())

    def test_clear_gt_keeps_working_and_does_not_delete_csv(self):
        gt, auto = self.import_both()
        e = self.editor
        e._switch_editing_source('annotations')
        with patch.object(QtWidgets.QMessageBox, 'warning', return_value=QtWidgets.QMessageBox.Yes):
            e.clear_annotations()
        self.assertIs(e.cells[0], auto)
        self.assertIsNone(e._gallery_result_source)
        self.assertTrue(self.one.exists())
        self.assertFalse(e._sequence_editable_cells_by_index)

    def test_clean_auto_never_removes_gt_even_with_algorithm_notes(self):
        gt, auto = self.import_both()
        e = self.editor
        gt.notes = AUTO_DETECT_NOTE
        e._switch_editing_source('annotations')
        with patch.object(QtWidgets.QMessageBox, 'warning', return_value=QtWidgets.QMessageBox.Yes):
            e.clean_auto_detected_cells()
        self.assertIs(e.cells[0], gt)
        self.assertFalse(e._working_cells_by_index[0])

    def test_visibility_and_geometry_stay_independent(self):
        from napari.components import ViewerModel
        gt, auto = self.import_both()
        e = self.editor
        e.napari_viewer = ViewerModel(ndisplay=3)
        e._sync_napari_cells()
        self.assertIn(GALLERY_CELLS_CENTER_LAYER_NAME, e.napari_viewer.layers)
        e.close_annotation_source()
        self.assertTrue(e._selected_shell_visible())
        self.assertNotIn(GALLERY_CELLS_CENTER_LAYER_NAME, e.napari_viewer.layers)
        e._switch_editing_source('annotations')
        self.assertFalse(e._selected_shell_visible())
        self.assertIn(GALLERY_CELLS_CENTER_LAYER_NAME, e.napari_viewer.layers)
        self.assertEqual(e.napari_viewer.layers[GALLERY_CELLS_CENTER_LAYER_NAME].data[0, 2], auto.x)

    def test_recovery_snapshot_does_not_mix_sources(self):
        gt, auto = self.import_both()
        payload = self.editor._initializer_recovery_payload()
        self.assertEqual(payload['editing_source'], 'working')
        self.assertEqual(payload['working_cells_by_index']['0'][0]['x'], auto.x)
        self.assertEqual(payload['sequence_cells_by_index']['0'][0]['x'], gt.x)

    def test_working_undo_does_not_change_gt(self):
        gt, auto = self.import_both()
        e = self.editor
        e._push_geometry_undo()
        auto.x = 15
        e.undo_last_lineage_repair()
        self.assertEqual(e.cells[0].x, 8)
        self.assertIs(e._sequence_editable_cells_by_index[0][0], gt)

    def test_recovery_restores_both_sources_after_gt_renamed(self):
        gt, auto = self.import_both()
        e = self.editor
        auto.x = 12.875
        payload = e._initializer_recovery_payload()
        self.one.rename(self.root / 'renamed.csv')
        with patch.object(QtWidgets.QMessageBox, 'warning', return_value=QtWidgets.QMessageBox.Yes):
            e._unload_annotation_source()
        with patch.object(QtWidgets.QMessageBox, 'warning'):
            e._restore_initializer_recovery(payload)
        self.assertFalse(e._editing_annotations())
        self.assertEqual(e.cells[0].x, 12.875)
        self.assertEqual(e._sequence_editable_cells_by_index[0][0].x, 7.125)
        self.assertFalse(self.one.exists())
        e.export_merged_lineage_csv(self.root / 'after_recovery.csv', adopt=False)

    def test_working_save_keeps_gt_recovery_draft(self):
        gt, auto = self.import_both()
        e = self.editor
        e._mark_initializer_dirty(immediate=True)
        e.output_dir.setText(str(self.root / 'saved'))
        with patch.object(QtWidgets.QMessageBox, 'information'):
            e.save_csv()
        self.assertTrue(e._initializer_recovery_path().exists())

    def test_working_frames_do_not_replace_gt_frames(self):
        gt, auto = self.import_both()
        e = self.editor
        e._store_sequence_editable_cells()
        e.current_volume_index = 2
        e._load_sequence_editable_cells(2)
        self.assertEqual(e.cells, [])
        e.current_volume_index = 0
        e._load_sequence_editable_cells(0)
        self.assertIs(e.cells[0], auto)
        self.assertIs(e._sequence_editable_cells_by_index[0][0], gt)

    def test_legacy_mixed_recovery_separates_algorithm_cells(self):
        gt, auto = self.import_both()
        e = self.editor
        payload = e._initializer_recovery_payload()
        payload.pop('editing_source')
        payload.pop('working_cells_by_index')
        payload['sequence_cells_by_index']['0'] = [asdict(gt), asdict(auto)]
        payload['cells'] = [asdict(gt), asdict(auto)]
        with patch.object(QtWidgets.QMessageBox, 'warning'):
            e._restore_initializer_recovery(payload)
        self.assertFalse(e._editing_annotations())
        self.assertEqual(len(e.cells), 1)
        self.assertEqual(e.cells[0].x, auto.x)
        self.assertEqual(len(e._sequence_editable_cells_by_index[0]), 1)
        self.assertEqual(e._sequence_editable_cells_by_index[0][0].x, gt.x)

    def test_save_keyboard_routes_to_working_not_gt(self):
        self.import_both()
        e = self.editor
        key = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_S, QtCore.Qt.ControlModifier)
        with patch.object(e, '_save_working_csv') as working_save, patch.object(e, 'save_multi_frame_gt') as gt_save:
            self.assertTrue(e._handle_edit_key(key))
        working_save.assert_called_once()
        gt_save.assert_not_called()

    def test_save_io_failure_keeps_edits_and_recovery(self):
        gt, auto = self.import_both()
        e = self.editor
        with patch.object(e, '_save_working_csv', side_effect=OSError('disk unavailable')), patch.object(QtWidgets.QMessageBox, 'critical') as error:
            e.save_csv()
        self.assertIs(e.cells[0], auto)
        self.assertTrue(e._initializer_recovery_path().exists())
        error.assert_called_once()

    def test_clear_cancel_preserves_both_sources(self):
        gt, auto = self.import_both()
        with patch.object(QtWidgets.QMessageBox, 'warning', return_value=QtWidgets.QMessageBox.Cancel):
            self.editor.clear_annotations()
        self.assertIs(self.editor.cells[0], auto)
        self.assertIs(self.editor._sequence_editable_cells_by_index[0][0], gt)

    def test_auto_then_gt_import_keeps_working_edits(self):
        gt, auto = self.import_both()
        e = self.editor
        auto.x = 14.5
        with patch.object(QtWidgets.QMessageBox, 'warning', return_value=QtWidgets.QMessageBox.Yes):
            e._unload_annotation_source()
        e.load_gallery_result_cells_csv(self.one)
        self.assertTrue(e._editing_annotations())
        e._switch_editing_source('working')
        self.assertIs(e.cells[0], auto)
        self.assertEqual(e.cells[0].x, 14.5)

    def test_open_dataset_without_cell_edits_never_writes_recovery(self):
        e = self.editor
        e.volume = __import__('numpy').zeros((4, 8, 8), dtype='uint16')
        e._mark_initializer_dirty(immediate=True)
        self.assertFalse(e._initializer_recovery_path().exists())
        self.assertFalse(e._manual_cell_edits_pending)

    def test_real_unsaved_cell_has_explicit_recovery_summary(self):
        _gt, auto = self.import_both()
        e = self.editor
        e._working_saved_fingerprints[0] = e._working_frame_fingerprint(e.cells)
        auto.x += 1
        e._mark_initializer_dirty(immediate=True)
        payload = __import__('json').loads(e._initializer_recovery_path().read_text())
        self.assertEqual(payload['version'], 2)
        self.assertEqual(payload['recovery_changes'], {
            # import_both deliberately changes one GT cell too.
            'editable_cells': 2, 'deleted_cells': 0, 'edited_frames': 1,
        })

    def test_legacy_zero_cell_draft_is_silently_discarded(self):
        e = self.editor
        saved_cell = {'x': 2, 'y': 3, 'z': 4}
        saved_fingerprint = __import__('json').dumps([saved_cell], sort_keys=True)
        draft = e._initializer_recovery_path()
        draft.parent.mkdir(parents=True, exist_ok=True)
        draft.write_text(__import__('json').dumps({
            'version': 1, 'saved_at': 'old', 'cells': [],
            # Old builds cached already-saved cells and empty visited frames.
            # Neither is an unsaved edit and neither should raise a prompt.
            'working_cells_by_index': {'0': [], '5': [saved_cell]},
            'working_saved_fingerprints': {'5': saved_fingerprint},
            'gallery_deleted_source_rows': [],
        }))
        e.show()
        e._recovery_prompt_handled = False
        with patch.object(QtWidgets.QMessageBox, 'exec_') as prompt:
            e._offer_initializer_recovery()
        prompt.assert_not_called()
        self.assertFalse(draft.exists())

    def test_prompt_uses_total_unsaved_changes_not_current_empty_frame(self):
        summary = self.editor._recovery_change_summary({
            'version': 2, 'cells': [],
            'recovery_changes': {
                'editable_cells': 3, 'deleted_cells': 1, 'edited_frames': 2,
            },
        })
        self.assertEqual(summary['editable_cells'], 3)
        self.assertEqual(summary['deleted_cells'], 1)


if __name__ == '__main__':
    unittest.main()
