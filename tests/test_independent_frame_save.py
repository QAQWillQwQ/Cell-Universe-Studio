"""Sparse single-frame imports must never force unrelated files into a save."""
import csv
import json
from dataclasses import replace
from unittest.mock import patch
import unittest

from qtpy import QtCore, QtWidgets
import test_gt_multiple_sources as fixtures
from celluniverse_napari_app.editor.initial_state_tool import result_cells_from_csv_for_sequence


class IndependentFrameSaveTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.MultipleGTTests.setUpClass.__func__)
    tearDown = fixtures.MultipleGTTests.tearDown
    write = fixtures.MultipleGTTests.write

    def setUp(self):
        fixtures.MultipleGTTests.setUp(self)
        self.editor.volume_paths = [self.root / "SPIMA_t028.tif", self.root / "SPIMA_t070.tif"]
        self.f70 = self.write("Initial_070.csv", 70)
        self.f28 = self.write("28_17cells_pos0.csv", 28)
        self.editor.load_gallery_result_cells_csv([self.f70, self.f28])
        self.editor.current_volume_index = 0
        self.editor._load_sequence_editable_cells(0)
        self.c28 = self.editor.cells[0]
        self.c70 = self.editor._sequence_editable_cells_by_index[1][0]

    def test_renamed_other_source_does_not_block_current_overwrite(self):
        e = self.editor
        renamed = self.root / "renamed70.csv"
        self.f70.rename(renamed)
        original = renamed.read_bytes()
        self.c28.z = 8
        with patch.object(e, "_ask_csv_save_action", return_value=QtWidgets.QMessageBox.No) as ask, \
             patch.object(QtWidgets.QMessageBox, "information"), \
             patch.object(QtWidgets.QMessageBox, "critical") as error:
            e.save_synced_review_csv()
        error.assert_not_called()
        self.assertEqual(ask.call_args.kwargs["frame_source"], self.f28)
        self.assertNotIn("28~70", str(ask.call_args.args[0]))
        self.assertFalse(self.f28.exists())
        target = ask.call_args.kwargs["overwrite_target"]
        self.assertIn("28_1cells", target.name)
        loaded = result_cells_from_csv_for_sequence(target, e.volume_paths, 7)
        self.assertEqual(loaded[0][1].z, 8)
        self.assertEqual(renamed.read_bytes(), original)
        self.assertFalse(self.f70.exists())
        self.assertFalse(e._modified_gallery_cells_by_index())

    def test_other_unsaved_edits_and_draft_survive_partial_save(self):
        e = self.editor
        self.c70.z = 11
        self.c28.z = 8
        e._mark_initializer_dirty()
        original70 = self.f70.read_bytes()
        e._save_independent_gt_frame(self.f28, 0)
        self.assertEqual(self.f70.read_bytes(), original70)
        self.assertEqual(set(e._modified_gallery_cells_by_index()), {1})
        self.assertTrue(e._manual_cell_edits_pending)
        draft = json.loads(e._initializer_recovery_path().read_text())
        self.assertEqual(draft["recovery_changes"]["edited_frames"], 1)
        self.assertEqual(draft["sequence_cells_by_index"]["1"][0]["z"], 11)

    def test_other_deletion_and_new_cell_survive_row_remapping(self):
        e = self.editor
        pending = replace(self.c70, name="new70", source_csv_row=-1, z=11)
        e._sequence_editable_cells_by_index[1] = [pending]
        e._gallery_deleted_source_rows.add(self.c70.source_csv_row)
        e.cells.append(replace(self.c28, name="new28", source_csv_row=-1, z=9))
        e._save_independent_gt_frame(self.f28, 0)
        self.assertEqual(set(e._modified_gallery_cells_by_index()), {1})
        self.assertEqual(len(e._gallery_deleted_source_rows), 1)
        self.assertEqual(e._gallery_row_sources[pending.source_template_csv_row][0], self.f70)
        e.current_volume_index = 1
        e._load_sequence_editable_cells(1)
        e._save_independent_gt_frame(self.f70, 1)
        with self.f70.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["name"] for row in rows], ["new70"])
        self.assertFalse(e._modified_gallery_cells_by_index())
        self.assertFalse(e._gallery_deleted_source_rows)

    def test_save_new_uses_snapshot_and_adopts_only_current_source(self):
        e = self.editor
        self.f70.rename(self.root / "renamed70.csv")
        self.f28.rename(self.root / "renamed28.csv")
        self.c28.z = 8
        target = self.root / "new28.csv"
        e._save_independent_gt_frame(self.f28, 0, target=target)
        self.assertEqual(set(e._gallery_csv_sources), {self.f70, target})
        self.c28.z = 9
        e._save_independent_gt_frame(target, 0)
        self.assertEqual(result_cells_from_csv_for_sequence(target, e.volume_paths, 7)[0][1].z, 9)

    def test_current_source_conflict_and_write_failure_keep_baseline(self):
        e = self.editor
        self.c28.z = 8
        baseline = dict(e._gallery_result_original_geometry)
        before = self.f28.read_bytes()
        with patch.object(e, "_atomic_write_csv_rows", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                e._save_independent_gt_frame(self.f28, 0)
        self.assertEqual(e._gallery_result_original_geometry, baseline)
        self.assertEqual(self.f28.read_bytes(), before)
        self.f28.write_bytes(before + b"\nexternal,change\n")
        with self.assertRaisesRegex(ValueError, "changed outside"):
            e._save_independent_gt_frame(self.f28, 0)
        self.assertEqual(e._gallery_result_original_geometry, baseline)

    def test_delete_all_current_cells_still_saves_current_csv(self):
        e = self.editor
        e._gallery_deleted_source_rows.add(self.c28.source_csv_row)
        e.cells.clear()
        e._save_independent_gt_frame(self.f28, 0)
        with self.f28.open() as handle:
            self.assertEqual(list(csv.DictReader(handle)), [])
        self.assertEqual(e._independent_gt_sources()[self.f28], 0)
        self.f70.rename(self.root / "renamed70.csv")
        e._save_independent_gt_frame(self.f28, 0)

    def test_contiguous_numbers_not_adjacent_list_indices_define_scope(self):
        e = self.editor
        self.assertIsNotNone(e._independent_gt_sources())  # 28, 70 at indices 0, 1
        e.volume_paths[1] = self.root / "SPIMA_t029.tif"
        self.assertIsNone(e._independent_gt_sources())

    def test_unrelated_lineage_changes_do_not_block_current_frame_save(self):
        e = self.editor
        self.c70.source_node_id = "renamed_branch"
        self.c28.z = 8
        before70 = self.f70.read_bytes()
        e._save_independent_gt_frame(self.f28, 0)
        self.assertEqual(result_cells_from_csv_for_sequence(self.f28, e.volume_paths, 7)[0][1].z, 8)
        self.assertEqual(self.f70.read_bytes(), before70)
        self.assertEqual(self.c70.source_node_id, "renamed_branch")
        self.assertEqual(set(e._modified_gallery_cells_by_index()), {1})

    def test_related_lineage_changes_cannot_be_saved_halfway(self):
        e = self.editor
        previous_node = self.c70.source_node_id or self.c70.name
        self.c28.source_parent_id = previous_node
        self.c70.source_node_id = "renamed_branch"
        self.c28.z = 8
        before = self.f28.read_bytes()
        with self.assertRaisesRegex(ValueError, "lineage changes"):
            e._save_independent_gt_frame(self.f28, 0)
        self.assertEqual(self.f28.read_bytes(), before)

    def test_cancel_never_writes(self):
        e = self.editor
        with patch.object(e, "_ask_csv_save_action", return_value=QtWidgets.QMessageBox.Cancel), \
             patch.object(e, "_atomic_write_csv_rows") as write:
            e.save_synced_review_csv()
        write.assert_not_called()

    def test_current_save_does_not_claim_unrelated_continuous_range(self):
        e = self.editor
        with patch.object(e, "_ask_csv_save_action", return_value=QtWidgets.QMessageBox.Cancel) as ask, \
             patch.object(e, "_atomic_write_csv_rows") as write:
            e.save_synced_review_csv()
        ask.assert_called_once()
        self.assertTrue(ask.call_args.args[0].name.startswith("28_"))
        self.assertNotIn("28~70", ask.call_args.args[0].name)
        self.assertEqual(ask.call_args.kwargs["frame_source"], self.f28)
        write.assert_not_called()

    def test_recovery_conflict_in_another_file_does_not_block_current(self):
        e = self.editor
        e._gallery_source_restore_conflict = True
        self.f70.rename(self.root / 'renamed70.csv')
        self.c28.z = 8
        e._save_independent_gt_frame(self.f28, 0)
        self.assertFalse(e._modified_gallery_cells_by_index())

    def test_unannotated_current_frame_never_writes(self):
        e = self.editor
        e.volume_paths.append(self.root / "SPIMA_t045.tif")
        e.current_volume_index = 2
        e._load_sequence_editable_cells(2)
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(e, "_atomic_write_csv_rows") as write:
            e.save_synced_review_csv()
        write.assert_not_called()

    def test_scope_dialog_and_panel_follow_the_actual_frame(self):
        e = self.editor
        self.assertEqual(e.multi_frame_save_button.text(), 'Save frame 28 GT…')
        self.assertIn(self.f28.name, e.multi_frame_save_source_label.text())
        seen = {}
        def cancel():
            dialog = self.app.activeModalWidget()
            seen['text'] = dialog.text()
            seen['info'] = dialog.informativeText()
            buttons = {button.text(): button for button in dialog.buttons()}
            seen['buttons'] = set(buttons)
            buttons['Cancel'].click()
        QtCore.QTimer.singleShot(0, cancel)
        e._ask_csv_save_action(self.root/'new.csv', frame_source=self.f28)
        self.assertEqual(seen['text'], 'Save only frame 28')
        self.assertIn(str(self.f28), seen['info'])
        self.assertEqual(seen['buttons'], {'Save New', 'Overwrite', 'Cancel'})
        e.current_volume_index = 1
        e._load_sequence_editable_cells(1)
        self.assertEqual(e.multi_frame_save_button.text(), 'Save frame 70 GT…')

    def test_single_multiframe_source_keeps_full_save_scope(self):
        e = self.editor
        # Source provenance, not just sparse cell.frame values, defines independence.
        row = self.c70.source_csv_row
        e._gallery_row_sources[row] = (self.f28, 1)
        e._gallery_csv_sources[self.f28][1].append(dict(e._gallery_csv_sources[self.f70][1][0]))
        e._gallery_csv_sources.pop(self.f70)
        self.assertIsNone(e._independent_gt_sources())
