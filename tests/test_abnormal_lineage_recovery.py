"""An explicitly abnormal history must survive recovery and CSV round trips."""
import copy
import json
import unittest
from unittest.mock import patch

import test_synced_lineage_save as fixtures
from qtpy import QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, result_cells_from_csv_for_sequence
from celluniverse_napari_app.tracking.manual_lineage import validate_lineage


class AbnormalRecoveryTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write

    def test_recovery_preserves_positive_subvoxel_radii(self):
        cell = InitialStateBuilder._manual_cell_from_recovery_row({'a': .3, 'b': .75, 'c': .42})
        self.assertEqual((cell.a, cell.b, cell.c), (.3, .75, .42))
        cell = InitialStateBuilder._manual_cell_from_recovery_row({'a': 0, 'b': -1, 'c': float('nan')})
        self.assertEqual((cell.a, cell.b, cell.c), (13., 13., 8.))

    def test_three_merge_then_three_outputs_survive_save_reload_and_undo(self):
        from celluniverse_napari_app.editor.lineage_tree import lineage_tracks
        from celluniverse_napari_app.editor.lineage_frame_graph import build_frame_graph
        rows = [fixtures.SyncedLineageSaveTests.row(f, j, cellLabels='["Abnormal Spheroid"]')
                for f, count in ((1, 3), (2, 1), (3, 3)) for j in range(1, count + 1)]
        e = self.editor
        e.load_gallery_result_cells_csv(self.write('light-bodies.csv', rows))
        e.synced_review_link(0, (0, 1, 2), 1, [0])
        self.assertFalse(e.synced_review_link(0, (2, 1, 0), 1, [0]).changed)
        e.synced_review_link(1, 0, 2, [0, 1, 2])
        payload = e._initializer_recovery_payload()
        recovered = [e._manual_cell_from_recovery_row(row) for row in payload["cells"]]
        self.assertEqual([(c.abnormal_sources, c.abnormal_observation_id) for c in recovered],
                         [(c.abnormal_sources, c.abnormal_observation_id) for c in e.cells])
        target = self.root / 'connections.csv'
        e.export_merged_lineage_csv(target, adopt=False)
        grouped = {}
        for frame, cell in result_cells_from_csv_for_sequence(target, e.volume_paths, e.z_display_scale()):
            grouped.setdefault(frame, []).append(cell)
        tracks, children, _ = lineage_tracks(grouped)
        graph = build_frame_graph(tracks, children, [1, 2, 3, 4])
        self.assertEqual(graph['issues'], [])
        self.assertEqual({(e['source'][1:], e['target'][1:]) for e in graph['edges']},
                         {((0, i), (1, 0)) for i in range(3)} | {((1, 0), (2, i)) for i in range(3)})
        e.undo_synced_review_link()
        self.assertEqual(len(e._sequence_editable_cells_by_index[1][0].abnormal_sources), 3)
        self.assertFalse(any(c.abnormal_sources for c in e._sequence_editable_cells_by_index[2]))

    def test_remove_merge_source_relink_save_reload_and_undo(self):
        row = fixtures.SyncedLineageSaveTests.row
        rows = [row(frame, serial, cellLabels='["Abnormal Spheroid"]')
                for frame, count in ((1, 3), (2, 2), (3, 1))
                for serial in range(1, count + 1)]
        e = self.editor
        source = self.write('merge.csv', rows)
        original = source.read_bytes()
        e.load_gallery_result_cells_csv(source)
        e.synced_review_link(0, (0, 1, 2), 1, [0, 1])
        e.synced_review_link(1, (0, 1), 2, [0])
        grouped = e._sequence_editable_cells_by_index
        incoming = grouped[1][0].abnormal_sources
        e.label_review_objects([(0, 0)], 'Abnormal Spheroid', remove=True)
        self.assertEqual(grouped[1][0].abnormal_sources, incoming[1:])
        self.assertEqual(grouped[1][1].abnormal_sources, incoming[1:])
        validate_lineage(grouped)
        e.undo_last_lineage_repair()
        grouped = e._sequence_editable_cells_by_index
        self.assertEqual(grouped[1][0].abnormal_sources, incoming)
        self.assertIn('Abnormal Spheroid', grouped[0][0].cell_labels)
        e.label_review_objects([(0, 0), (1, 0)], 'Abnormal Spheroid', remove=True)
        self.assertEqual(grouped[1][0].abnormal_sources, ())
        self.assertEqual(grouped[2][0].abnormal_sources, (grouped[1][1].abnormal_observation_id,))
        e.synced_review_link(0, 0, 1, [0])
        output = self.root / 'corrected.csv'
        e.export_merged_lineage_csv(output, adopt=False)
        restored = {}
        for frame, cell in result_cells_from_csv_for_sequence(output, e.volume_paths, e.z_display_scale()):
            restored.setdefault(frame, []).append(cell)
        validate_lineage(restored)
        self.assertEqual(restored[0][0].source_node_id, restored[1][0].source_node_id)
        self.assertEqual(restored[1][1].abnormal_sources, incoming[1:])
        self.assertEqual(source.read_bytes(), original)

    def prepare_split(self):
        rows = []
        for frame, names in ((1, ('A',)), (2, ('A0', 'A1')), (3, ('A0', 'A1')), (4, ('A0', 'A1'))):
            for serial, name in enumerate(names):
                row = fixtures.SyncedLineageSaveTests.row(frame, serial + 1)
                row.update(name=name, nodeId=name, parentId='' if name == 'A' else 'A',
                           manualLineageLinked='1')
                rows.append(row)
        source = self.write('split.csv', rows)
        self.editor.load_gallery_result_cells_csv(source)
        self.editor.set_sequence_index(2)
        return source

    def test_deleting_one_sister_preserves_later_tracks_and_undo(self):
        source = self.prepare_split()
        original = source.read_bytes()
        e = self.editor
        e.cells[1].cell_labels = ('Abnormal Spheroid',)
        before = copy.deepcopy(e._sequence_editable_cells_by_index)
        removed = e.cells[0].source_csv_row
        self.assertFalse(hasattr(e, '_merge_over_split_lineage'))
        e._select_existing_cell(0)
        with patch.object(QtWidgets.QMessageBox, 'exec_') as prompt:
            e.delete_selected()
        prompt.assert_not_called()
        self.assertEqual(e._gallery_deleted_source_rows, {removed})
        self.assertEqual([c.name for c in e.cells], ['A1'])
        self.assertEqual(e.cells[0].source_parent_id, 'A')
        self.assertEqual(e._sequence_editable_cells_by_index[3], before[3])
        target = self.root / 'frame-only.csv'
        e.export_merged_lineage_csv(target, adopt=False)
        loaded = result_cells_from_csv_for_sequence(target, e.volume_paths, e.z_display_scale())
        self.assertEqual([(frame, cell.name, cell.source_parent_id) for frame, cell in loaded],
                         [(frame, c.name, c.source_parent_id) for frame, cells in before.items()
                          for c in cells if c.source_csv_row != removed])
        self.assertEqual(source.read_bytes(), original)
        e.undo_last_lineage_repair()
        self.assertEqual([c.name for c in e.cells], ['A0', 'A1'])
        self.assertFalse(e._gallery_deleted_source_rows)

    def test_branch_deletion_requires_explicit_choice(self):
        self.prepare_split()
        e = self.editor
        e.set_sequence_index(0)
        e._select_existing_cell(0)
        before = copy.deepcopy(e._sequence_editable_cells_by_index)

        def cancel(dialog):
            self.assertEqual(dialog.standardButton(dialog.defaultButton()), QtWidgets.QMessageBox.Cancel)
            self.assertIs(dialog.escapeButton(), dialog.defaultButton())
            return 0

        with patch.object(QtWidgets.QMessageBox, 'exec_', cancel), \
             patch.object(QtWidgets.QMessageBox, 'clickedButton', lambda dialog: dialog.defaultButton()):
            e.delete_selected()
        self.assertEqual(e._sequence_editable_cells_by_index, before)
        self.assertFalse(e._gallery_deleted_source_rows)

    def test_recovery_prompt_and_export_preserve_abnormal_identity_and_geometry(self):
        self.prepare_split()
        e = self.editor
        e.cells[1].cell_labels = ('Abnormal Spheroid',)
        e.cells[1].x = 12.25
        e._lineage_repair_messages.append('Merged wrong split back to A. Removed 1 branch cells and reconnected 1 cells.')
        e._mark_initializer_dirty()
        payload = e._initializer_recovery_payload()
        e._initializer_recovery_path().parent.mkdir(parents=True, exist_ok=True)
        e._initializer_recovery_path().write_text(json.dumps(payload))
        def choose_restore(dialog):
            self.assertEqual(dialog.defaultButton().text(), 'Restore work')
            self.assertEqual(dialog.escapeButton().text(), 'Not now')
            return 0
        with patch.object(e, 'isVisible', return_value=True), \
             patch.object(QtWidgets.QMessageBox, 'exec_', choose_restore), \
             patch.object(QtWidgets.QMessageBox, 'clickedButton', lambda dialog: dialog.defaultButton()), \
             patch.object(QtWidgets.QMessageBox, 'warning'):
            e._recovery_prompt_handled = False
            e._offer_initializer_recovery()
        expected = {(i, c.name): (c.source_parent_id, c.x, c.y, c.z, c.a, c.b, c.c, c.cell_labels)
                    for i, cells in e._sequence_editable_cells_by_index.items() for c in cells}
        target = self.root / 'abnormal_saved.csv'
        e.export_merged_lineage_csv(target)
        loaded = result_cells_from_csv_for_sequence(target, e.volume_paths, e.z_display_scale())
        actual = {(i, c.name): (c.source_parent_id, c.x, c.y, c.z, c.a, c.b, c.c, c.cell_labels)
                  for i, c in loaded}
        self.assertEqual(actual, expected)
        validate_lineage({i: [c for f, c in loaded if f == i] for i, _ in loaded})
        self.assertEqual(actual[(2, 'A1')][1], 12.25)
        e._refresh_lineage_repair_ui()
        self.assertNotIn('wrong split', e.lineage_repair_status.text())


if __name__ == '__main__':
    unittest.main()
