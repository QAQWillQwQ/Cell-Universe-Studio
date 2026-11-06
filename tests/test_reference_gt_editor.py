from __future__ import annotations

import csv
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import test_synced_lineage_save as fixtures
from qtpy import QtWidgets

from celluniverse_napari_app.annotations import ground_truth_library as library
from celluniverse_napari_app.annotations.annotation_paths import dataset_output_key


class ReferenceEditorTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)

    def test_atomic_write_rejects_reference_before_source_changes(self):
        reference = self.root / 'built-in'
        reference.mkdir()
        path = reference / 'original.csv'
        path.write_bytes(b'keep exact reference')
        with patch.object(library, 'reference_root', return_value=reference):
            with self.assertRaisesRegex(ValueError, 'cannot be overwritten'):
                self.editor._atomic_write_bytes(path, b'new data')
        self.assertEqual(path.read_bytes(), b'keep exact reference')

    def test_reference_can_be_edited_and_exported_without_changing_original(self):
        original = self.write('built-in/two-frames.csv', [self.row(1), self.row(2)])
        before = original.read_bytes()
        reference = original.parent
        target = self.root / 'user-output/edited.csv'
        with patch.object(library, 'reference_root', return_value=reference):
            self.editor.load_gallery_result_cells_csv(original)
            self.editor._sequence_editable_cells_by_index[0][0].x = 12.5
            self.editor._mark_initializer_dirty()
            self.editor.export_merged_lineage_csv(target, adopt=False, frame_indices={0, 1})
        self.assertEqual(original.read_bytes(), before)
        with target.open(newline='', encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[0]['x']), 12.5)
        self.assertFalse(library.is_reference_path(target))

    def test_reference_save_dialog_disables_overwrite(self):
        original = self.write('built-in/source.csv', [self.row(1)])
        captured = {}
        with patch.object(library, 'reference_root', return_value=original.parent):
            self.editor.load_gallery_result_cells_csv(original)

            def inspect(dialog):
                captured.update({button.text(): button.isEnabled() for button in dialog.buttons()})
                return 0

            with patch.object(QtWidgets.QMessageBox, 'exec_', inspect):
                self.editor._ask_csv_save_action(self.root / 'user-output/new.csv')
        self.assertTrue(captured['Save New'])
        self.assertFalse(captured['Overwrite'])
        self.assertTrue(captured['Cancel'])

    def test_saved_reference_output_path_is_replaced_by_writable_default(self):
        reference = self.root / 'built-in'
        source = self.root / 'renamed-dataset/SPIMA'
        self.editor.volume_source_path = source
        self.editor.settings.setValue(dataset_output_key(source), str(reference / 'Human'))
        with patch.object(library, 'reference_root', return_value=reference), \
             patch('celluniverse_napari_app.editor.initial_state_tool.paths.annotation_config_roots', return_value=()), \
             patch('celluniverse_napari_app.editor.initial_state_tool.output_root', return_value=self.root / 'writable'), \
             patch.object(self.editor, '_start_gt_inventory'):
            self.editor._update_dataset_output_dir()
            self.assertFalse(library.is_reference_path(Path(self.editor.output_dir.text())))
        self.assertTrue(Path(self.editor.output_dir.text()).is_relative_to(self.root / 'writable'))

    def test_unfinished_notice_refresh_does_not_access_disk(self):
        draft = self.root / 'reference/Unfinished/1.csv'
        self.editor._gt_inventory = SimpleNamespace(
            files=lambda frame: [draft] if frame == 1 else [],
            unfinished_files=lambda frame: (draft,) if frame == 1 else (),
            pending=False, errors=[])
        with patch.object(Path, 'open', side_effect=AssertionError('frame refresh must not read files')), \
             patch.object(Path, 'stat', side_effect=AssertionError('frame refresh must not stat files')):
            self.editor._refresh_existing_gt_notice()
        self.assertIn('Unfinished GT available for frame 1', self.editor.gt_existing_notice.text())
        self.assertEqual('Previous Annotation Available · 1', self.editor.gt_existing_button.text())
        self.assertIn('Unfinished GT available for frame 1', self.editor.gt_existing_button.toolTip())
        self.assertIn('not marked complete', self.editor.gt_existing_notice.text())

    def test_manual_reference_selection_is_saved_per_dataset(self):
        first = self.root / 'first-lab/Pos0/SPIMA'
        second = self.root / 'second-lab/Pos0/SPIMA'
        with patch('celluniverse_napari_app.editor.initial_state_tool.paths.annotation_config_roots', return_value=()), \
             patch('celluniverse_napari_app.editor.initial_state_tool.output_root', return_value=self.root / 'writable'), \
             patch.object(self.editor, '_start_gt_inventory'):
            self.editor.volume_source_path = first
            self.editor._update_dataset_output_dir()
            self.editor.reference_gt_combo.setCurrentIndex(self.editor.reference_gt_combo.findData('pavac_pos2'))
            self.assertEqual(self.editor.settings.value(dataset_output_key(first) + '/reference'), 'pavac_pos2')
            self.editor.volume_source_path = second
            self.editor._update_dataset_output_dir()
            self.assertEqual(self.editor.reference_gt_combo.currentData(), '')
            self.editor.reference_gt_combo.setCurrentIndex(self.editor.reference_gt_combo.findData('none'))
            self.assertEqual(self.editor.settings.value(dataset_output_key(second) + '/reference'), 'none')
            self.editor.volume_source_path = first
            self.editor._update_dataset_output_dir()
            self.assertEqual(self.editor.reference_gt_combo.currentData(), 'pavac_pos2')
            self.assertEqual(self.editor._reference_gt_dataset.key, 'pavac_pos2')

    def test_frame_entry_stops_playback_and_uses_actual_frame_number(self):
        from qtpy import QtCore, QtTest
        self.editor._configure_sequence_controls()
        self.editor.sequence_frame_input.setText('3')
        with patch.object(self.editor, '_stop_sequence_playback') as stop:
            QtTest.QTest.keyClick(self.editor.sequence_frame_input, QtCore.Qt.Key_Return)
        stop.assert_called_once_with(restore_full=False)
        self.assertEqual(self.editor.current_volume_index, 2)
        self.assertEqual(self.editor.sequence_frame_input.text(), '3')

    def test_frame_entry_enter_and_escape_bypass_cell_edit_shortcuts(self):
        from qtpy import QtCore, QtGui
        entry = self.editor.sequence_frame_input
        with patch.object(self.editor, '_handle_edit_key', return_value=True) as edit, \
             patch.object(self.editor, 'clear_cell_selection') as clear:
            for key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter, QtCore.Qt.Key_Escape):
                override = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, key, QtCore.Qt.NoModifier)
                self.assertTrue(self.editor.eventFilter(entry, override))
                event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, QtCore.Qt.NoModifier)
                self.assertFalse(self.editor.eventFilter(entry, event))
        edit.assert_not_called()
        clear.assert_not_called()

    def test_read_only_source_checkout_recovers_to_user_location(self):
        user_data = self.root / 'profile/Cell Genesis Studio'
        with patch.dict(os.environ, {'CELL_GENESIS_RECOVERY_DIR': '', 'CELL_GENESIS_APP_CONTENTS': '', 'CELL_GENESIS_USE_TMP_NAPARI_DIRS': '0'}), \
             patch('celluniverse_napari_app.editor.initial_state_tool.QtCore.QStandardPaths.writableLocation', return_value=str(user_data)), \
             patch.object(Path, 'mkdir', side_effect=PermissionError('read only checkout')):
            result = self.editor._initializer_recovery_path()
        self.assertEqual(result.parent, user_data / 'recovery')

    def test_recovery_fallback_uses_current_platform_user_directory(self):
        from celluniverse_napari_app.editor import initial_state_tool
        profile = self.root / 'profile'
        cases = (
            ('win32', self.root / 'LocalAppData/Cell Genesis Studio/recovery'),
            ('darwin', profile / 'Library/Application Support/Cell Genesis Studio/recovery'),
            ('linux', self.root / 'xdg/Cell Genesis Studio/recovery'),
        )
        for system, expected in cases:
            with self.subTest(system=system), \
                 patch.dict(os.environ, {'CELL_GENESIS_RECOVERY_DIR': '', 'CELL_GENESIS_USE_TMP_NAPARI_DIRS': '1', 'LOCALAPPDATA': str(self.root / 'LocalAppData'), 'XDG_DATA_HOME': str(self.root / 'xdg')}), \
                 patch.object(initial_state_tool.sys, 'platform', system), \
                 patch.object(Path, 'home', return_value=profile), \
                 patch('celluniverse_napari_app.editor.initial_state_tool.QtCore.QStandardPaths.writableLocation', return_value=''):
                self.assertEqual(self.editor._initializer_recovery_path().parent, expected)

    def test_save_refreshes_inventory_even_for_new_output_directory(self):
        output = self.root / 'not-created-yet/Human_Annotation'
        self.editor.output_dir.setText(str(output))
        refresh = Mock()
        self.editor._gt_inventory = SimpleNamespace(roots=(output,), refresh=refresh, files=lambda _frame: (), pending=False, errors=[])
        self.editor._finish_source_save('working')
        refresh.assert_called_once_with()
        self.assertFalse(output.exists())

    def test_repeated_reference_ui_queries_use_cached_origin(self):
        source = self.write('source.csv', [self.row(1)])
        self.editor.load_gallery_result_cells_csv(source)
        self.editor._gt_reference_flags = {}
        with patch.object(library, 'is_reference_path', return_value=True) as classify:
            expected = self.editor._read_only_gt_sources()
            with patch.object(Path, 'open', side_effect=AssertionError('frame UI must not open files')), \
                 patch.object(Path, 'stat', side_effect=AssertionError('frame UI must not stat files')):
                self.assertEqual(self.editor._read_only_gt_sources(), expected)
            classify.assert_called_once_with(source.resolve())


if __name__ == '__main__':
    unittest.main()
