import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from qtpy import QtWidgets
from qtpy import QtCore, QtGui
import test_synced_lineage_save as fixtures
from celluniverse_napari_app.editor.initial_state_tool import ManualCell, result_cells_from_csv_for_sequence
from napari.components import ViewerModel
from celluniverse_napari_app.annotations.annotation_metadata import (
    apply_cell_label, parse_cell_labels, cell_labels_json, PAIR_LABEL,
    sync_abnormal_markers, populate_cell_label_menu,
)


class CellLabelTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)
    imported_pair = fixtures.SyncedLineageSaveTests.imported_pair
    save_no = fixtures.SyncedLineageSaveTests.save_no

    def test_label_csv_roundtrip_and_repeat_save_preserve_lineage_and_extra_columns(self):
        self.imported_pair()
        e = self.editor
        e.synced_review_link(0, 0, 1, [0, 1])
        daughters = e._sequence_editable_cells_by_index[1]
        before = [(c.name, c.source_parent_id, c.lineage_color_rgb) for c in daughters]
        e.label_review_objects([(1, 0), (1, 1)], PAIR_LABEL)
        e.label_review_objects([(1, 0)], '用户, "自定义"\n标签')
        self.assertEqual([(c.name, c.source_parent_id, c.lineage_color_rgb) for c in daughters], before)
        self.assertEqual(daughters[0].label_pair_id, daughters[1].label_pair_id)
        self.assertTrue(daughters[0].label_pair_id)
        self.save_no()
        e.label_review_objects([(1, 0)], 'Abnormal Spheroid')
        self.save_no()
        saved = e._gallery_result_source
        fields, all_rows = self.read(saved)
        rows = [row for row in all_rows if row['file'] == e.volume_paths[1].name]
        self.assertIn('cellLabels', fields)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['note'], 'daughter extra 1')
        loaded = [(frame, cell) for frame, cell in result_cells_from_csv_for_sequence(saved, e.volume_paths, 7) if frame == 1]
        self.assertEqual(loaded[0][1].cell_labels, daughters[0].cell_labels)
        self.assertEqual(loaded[1][1].label_pair_id, daughters[0].label_pair_id)

    def test_pair_validation_is_atomic_and_remove_clears_partner_and_undo_restores(self):
        self.imported_pair()
        e = self.editor
        for selected in ([(1, 0)], [(0, 0), (1, 0)], [(1, 0), (1, 0)]):
            with self.assertRaises(ValueError):
                e.label_review_objects(selected, PAIR_LABEL)
        self.assertFalse(e._sequence_editable_cells_by_index[1][0].cell_labels)
        e.label_review_objects([(1, 0), (1, 1)], PAIR_LABEL)
        e.label_review_objects([(1, 0)], PAIR_LABEL, remove=True)
        self.assertTrue(all(not c.cell_labels and not c.label_pair_id for c in e._sequence_editable_cells_by_index[1]))
        e.undo_synced_review_link()
        self.assertTrue(all(PAIR_LABEL in c.cell_labels for c in e._sequence_editable_cells_by_index[1]))

    def test_draft_restore_and_plain_initial_csv_import_keep_labels(self):
        self.imported_pair()
        e = self.editor
        e.label_review_objects([(1, 0), (1, 1)], PAIR_LABEL)
        payload = e._initializer_recovery_payload()
        with patch.object(QtWidgets.QMessageBox, 'warning'):
            e._restore_initializer_recovery(payload)
        destination = self.root / 'labelled.csv'
        e.export_merged_lineage_csv(destination)
        e._unload_annotation_source()
        with patch.object(QtWidgets.QMessageBox, 'information'):
            e.load_initial_csv(destination)
        self.assertTrue(any(PAIR_LABEL in c.cell_labels for c in e.cells))

    def test_working_multiframe_labels_save_without_gt_and_undo(self):
        e = self.editor
        e.frame_spin.setValue(1)
        e.cells = [ManualCell('auto1', 1, 'mature', 2, 3, 4)]
        e._working_cells_by_index = {0: e.cells, 1: [ManualCell('auto2', 2, 'mature', 3, 4, 5)]}
        e.label_review_objects([(0, 0), (1, 0)], 'Diffuse Chromatin')
        e.undo_last_lineage_repair()
        self.assertTrue(all(not c.cell_labels for cells in e._working_cells_by_index.values() for c in cells))
        e.label_review_objects([(0, 0), (1, 0)], 'Diffuse Chromatin')
        e.output_dir.setText(str(self.root / 'saved'))
        with patch.object(QtWidgets.QMessageBox, 'information'):
            e.save_synced_review_csv()
        files = list((self.root / 'saved').glob('*.csv'))
        self.assertEqual(len(files), 1)
        loaded = result_cells_from_csv_for_sequence(files[0], e.volume_paths, 7)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0][0], e.current_volume_index)
        self.assertTrue(all(c.cell_labels == ('Diffuse Chromatin',) for _, c in loaded))
        self.assertTrue(e._initializer_recovery_path().exists())
        self.assertNotIn(1, e._working_saved_fingerprints)
        with patch.object(QtWidgets.QMessageBox, 'information'):
            e._save_working_csv(all_frames=True)
        combined = next((self.root / 'saved').glob('frames_*.csv'))
        loaded = result_cells_from_csv_for_sequence(combined, e.volume_paths, 7)
        self.assertEqual(len(loaded), 2)
        self.assertTrue(all(c.cell_labels == ('Diffuse Chromatin',) for _, c in loaded))
        self.assertFalse(e._initializer_recovery_path().exists())

    def test_question_mark_updates_without_recreating_and_menu_keeps_custom_text(self):
        viewer = ViewerModel(ndisplay=3)
        cell = ManualCell('x', 1, 'mature', 1, 2, 3, object_category='Unknown Spheroid')
        sync_abnormal_markers(viewer, [cell], (1, 1, 1))
        layer = viewer.layers['Abnormal spheroid markers']
        self.assertEqual(list(layer.text.values), ['?'])
        self.assertFalse(layer.editable)
        self.assertEqual(layer.text.blending, 'translucent_no_depth')
        viewer.add_points([[1, 2, 3]], name='occluding controls')
        sync_abnormal_markers(viewer, [cell], (1, 1, 1))
        self.assertIs(viewer.layers[-1], layer)
        sync_abnormal_markers(viewer, [cell], (1, 1, 1), visible=False)
        self.assertFalse(layer.visible)
        cell.z = 4
        sync_abnormal_markers(viewer, [cell], (1, 1, 1))
        self.assertIs(viewer.layers[layer.name], layer)
        self.assertEqual(layer.data[0, 0], 4)
        cell.object_category = ''
        sync_abnormal_markers(viewer, [cell], (1, 1, 1))
        self.assertFalse(layer.visible)
        menu = QtWidgets.QMenu()
        calls = []
        populate_cell_label_menu(menu, [cell], lambda *args: calls.append(args), self.editor)
        actions = menu.actions()[0].menu().actions()
        actions[0].trigger()
        self.assertEqual(calls, [('Abnormal Spheroid', False)])
        self.assertFalse(actions[0].icon().isNull())
        custom = '非细胞, "亮点"\n观察'
        with patch.object(QtWidgets.QInputDialog, 'getText', return_value=(custom, True)):
            actions[-1].trigger()
        self.assertEqual(calls[-1], (custom, False))
        apply_cell_label([cell], custom)
        self.assertEqual(parse_cell_labels(cell_labels_json(cell)), (custom,))
        self.assertEqual(parse_cell_labels(json.dumps(custom)), (custom,))

    def test_initializer_right_click_menu_works_without_diagnostic_mode_and_labels_both_daughters(self):
        self.imported_pair()
        e = self.editor
        e.current_volume_index = 1
        e._load_sequence_editable_cells(1)
        canvas = QtWidgets.QWidget()
        e._napari_rotation_canvas = canvas
        self.assertFalse(e.diagnostic_mode_enabled())
        def popup(menu, position):
            labels = next(action.menu() for action in menu.actions() if action.text() == 'Add Label')
            next(action for action in labels.actions() if action.text() == PAIR_LABEL).trigger()
        other = e._diagnostic_cell_summary(1)
        event = QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, QtCore.QPointF(10, 10),
                                 QtCore.Qt.RightButton, QtCore.Qt.RightButton, QtCore.Qt.NoModifier)
        with (patch.object(e, '_diagnostic_cell_under_cursor', return_value=(0, 'test')),
             patch.object(QtWidgets.QMenu, 'exec_', new=popup),
             patch.object(QtWidgets.QInputDialog, 'getItem', return_value=(other, True))):
            self.assertTrue(e._handle_diagnostic_canvas_event(canvas, event))
        self.assertTrue(all(PAIR_LABEL in c.cell_labels for c in e.cells))
        self.assertEqual(e.cells[0].label_pair_id, e.cells[1].label_pair_id)
        canvas.deleteLater()

    def test_default_brightness_menu_applies_existing_names_without_custom_dialog(self):
        labels = ('Extremely Bright Cell', 'Middle Dark Cell', 'Extremely Dark Cell')
        for label in labels:
            with self.subTest(label=label):
                cell = ManualCell('auto', 1, 'mature', 1, 2, 3, cell_labels=('Keep custom label',))
                menu = QtWidgets.QMenu()
                populate_cell_label_menu(menu, [cell],
                    lambda value, remove: apply_cell_label([cell], value, remove=remove), self.editor)
                actions = menu.actions()[0].menu().actions()
                matching = [action for action in actions if action.text() == label]
                self.assertEqual(len(matching), 1)
                self.assertIn('Human visual annotation', matching[0].toolTip())
                with patch.object(QtWidgets.QInputDialog, 'getText') as custom_dialog:
                    matching[0].trigger()
                custom_dialog.assert_not_called()
                self.assertEqual(cell.cell_labels, ('Keep custom label', label))
                # Existing custom labels with the same spelling need no migration.
                matching[0].trigger()
                self.assertEqual(cell.cell_labels.count(label), 1)
                remove_menu = QtWidgets.QMenu()
                populate_cell_label_menu(remove_menu, [cell],
                    lambda value, remove: apply_cell_label([cell], value, remove=remove), self.editor)
                next(action for action in remove_menu.actions()[1].menu().actions()
                     if action.text() == label).trigger()
                self.assertEqual(cell.cell_labels, ('Keep custom label',))

    def test_default_brightness_labels_roundtrip_in_imported_gt(self):
        self.imported_pair()
        e = self.editor
        e.synced_review_link(0, 0, 1, [0, 1])
        expected = {}
        for reference, label in zip(((0, 0), (1, 0), (1, 1)),
                ('Extremely Bright Cell', 'Middle Dark Cell', 'Extremely Dark Cell')):
            e.label_review_objects([reference], label)
            expected[reference] = (label,)
        self.save_no()
        loaded = result_cells_from_csv_for_sequence(e._gallery_result_source, e.volume_paths, 7)
        for frame in (0, 1):
            cells = [cell for index, cell in loaded if index == frame]
            for index, cell in enumerate(cells):
                self.assertEqual(cell.cell_labels, expected[(frame, index)])
        self.assertEqual(len(loaded), 3)

    def test_default_brightness_labels_roundtrip_in_auto_detect_csv(self):
        e = self.editor
        labels = ('Extremely Bright Cell', 'Middle Dark Cell', 'Extremely Dark Cell')
        e.frame_spin.setValue(1)
        e.cells = [ManualCell(f'auto{i}', 1, 'mature', 2, 3, 4) for i in range(3)]
        e._working_cells_by_index = {0: e.cells}
        for index, label in enumerate(labels):
            e.label_review_objects([(0, index)], label)
        e.output_dir.setText(str(self.root / 'saved'))
        with patch.object(QtWidgets.QMessageBox, 'information'):
            e._save_working_csv()
        saved = next((self.root / 'saved').glob('*.csv'))
        loaded = result_cells_from_csv_for_sequence(saved, e.volume_paths, 7)
        self.assertEqual([cell.cell_labels for _, cell in loaded], [(label,) for label in labels])
