"""Working result exports must retain explicit links without saving other frames."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from qtpy import QtWidgets

import test_synced_lineage_save as fixtures
from celluniverse_napari_app.editor.initial_state_tool import result_cells_from_csv_for_sequence


class WorkingLineageSaveTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)

    def prepare_working_link(self, *, division=False):
        e = self.editor
        e.frame_spin.setValue(1)
        e._import_auto_detect_csv(self.write("detect1.csv", [self.row(1)]))
        e.set_sequence_index(1)
        children = [self.row(2, 2), self.row(2, 3)] if division else [self.row(2, 2)]
        e._import_auto_detect_csv(self.write("detect2.csv", children))
        e.synced_review_link(0, 0, 1, list(range(len(children))))
        self.assertFalse(e._editing_annotations())
        self.assertFalse(e._sequence_editable_cells_by_index)
        e.output_dir.setText(str(self.root / "saved"))
        return e

    def saved_file(self):
        files = list((self.root / "saved").glob("*.csv"))
        self.assertEqual(len(files), 1)
        return files[0]

    def test_single_frame_save_retains_link_metadata_and_other_frame_stays_unsaved(self):
        e = self.prepare_working_link()
        other_saved = e._working_saved_fingerprints.get(0)
        with patch.object(QtWidgets.QMessageBox, "information"):
            e._save_working_csv()
        output = self.saved_file()
        fields, rows = self.read(output)
        self.assertEqual(len(rows), 1)
        for field in ("nodeId", "parentId", "lineageRoot", "lineageRootId", "lineageColor", "manualLineageLinked"):
            self.assertIn(field, fields)
        cell = e._working_cells_by_index[1][0]
        self.assertEqual(rows[0]["nodeId"], cell.source_node_id)
        self.assertEqual(rows[0]["lineageRoot"], cell.lineage_root_id)
        self.assertEqual(rows[0]["lineageRootId"], cell.lineage_root_id)
        self.assertEqual(rows[0]["lineageColor"], e._lineage_color_text(cell))
        self.assertEqual(rows[0]["manualLineageLinked"], "1")
        reloaded = result_cells_from_csv_for_sequence(output, e.volume_paths, e.z_display_scale())
        self.assertEqual(len(reloaded), 1)
        self.assertEqual(reloaded[0][1].source_node_id, cell.source_node_id)
        self.assertEqual(reloaded[0][1].lineage_root_id, cell.lineage_root_id)
        self.assertTrue(reloaded[0][1].manual_lineage_linked)
        self.assertEqual(e._working_saved_fingerprints.get(0), other_saved)
        self.assertEqual(e._working_saved_fingerprints[1], e._working_frame_fingerprint(e._working_cells_by_index[1]))
        self.assertTrue(e._initializer_recovery_path().exists())

    def test_all_frames_export_keeps_division_parents_on_reload(self):
        e = self.prepare_working_link(division=True)
        with patch.object(QtWidgets.QMessageBox, "information"):
            e._save_working_csv(all_frames=True)
        output = self.saved_file()
        _fields, rows = self.read(output)
        self.assertEqual(len(rows), 3)
        mother = e._working_cells_by_index[0][0]
        self.assertEqual([row["parentId"] for row in rows], ["", mother.source_node_id, mother.source_node_id])
        loaded = result_cells_from_csv_for_sequence(output, e.volume_paths, e.z_display_scale())
        self.assertEqual([cell.source_parent_id for _i, cell in loaded], ["", mother.source_node_id, mother.source_node_id])
        self.assertTrue(all(cell.manual_lineage_linked for _i, cell in loaded))

    def test_retained_parent_writes_metadata_even_without_manual_link_flag(self):
        e = self.editor
        e.frame_spin.setValue(1)
        e._import_auto_detect_csv(self.write("partial_detect.csv", [self.row(1)]))
        cell = e.cells[0]
        cell.source_parent_id = "outside_loaded_parent"
        cell.lineage_root_id = "outside_founder"
        cell.lineage_color_rgb = (0.2, 0.4, 0.6)
        self.assertFalse(cell.manual_lineage_linked)
        e.output_dir.setText(str(self.root / "saved"))
        with patch.object(QtWidgets.QMessageBox, "information"):
            e._save_working_csv()
        loaded = result_cells_from_csv_for_sequence(self.saved_file(), e.volume_paths, e.z_display_scale())
        self.assertEqual(loaded[0][1].source_parent_id, "outside_loaded_parent")
        self.assertEqual(loaded[0][1].lineage_root_id, "outside_founder")
        self.assertEqual(loaded[0][1].lineage_color_rgb, cell.lineage_color_rgb)

    def prepare_empty_saved_working_frame(self):
        e = self.editor
        e.frame_spin.setValue(1)
        e._import_auto_detect_csv(self.write("first_detect.csv", [self.row(1)]))
        e._working_saved_fingerprints[0] = e._working_frame_fingerprint(e.cells)
        e._mark_initializer_saved(clear_recovery_draft=True)
        e.cells.clear()
        e._store_sequence_editable_cells()
        e._mark_initializer_dirty(immediate=True)
        e.output_dir.setText(str(self.root / "saved"))
        return e

    def test_empty_saved_working_frame_writes_header_and_clears_deletion_draft(self):
        e = self.prepare_empty_saved_working_frame()
        self.assertTrue(e._initializer_recovery_path().exists())
        with patch.object(QtWidgets.QMessageBox, "information") as information:
            e._save_working_csv()
        information.assert_called_once()
        self.assertEqual(information.call_args.args[1], "Saved")
        output = self.saved_file()
        self.assertTrue(output.name.startswith("1_0cells pos0 "))
        fields, rows = self.read(output)
        self.assertIn("file", fields)
        self.assertIn("displayZ", fields)
        self.assertIn("cellLabels", fields)
        self.assertEqual(rows, [])
        self.assertEqual(e._working_saved_fingerprints[0], "[]")
        self.assertFalse(e._initializer_recovery_path().exists())
        self.assertFalse(e._manual_cell_edits_pending)
        self.assertIsNone(e._initializer_recovery_payload())

    def test_empty_working_save_keeps_other_frame_baseline_and_recovery(self):
        e = self.prepare_empty_saved_working_frame()
        e.set_sequence_index(3)
        e._import_auto_detect_csv(self.write("fourth_detect.csv", [self.row(4, 3)]))
        unrelated = e.cells[0]
        e._working_saved_fingerprints[3] = e._working_frame_fingerprint(e.cells)
        unrelated.description = "still not saved"
        other_baseline = e._working_saved_fingerprints.get(3)
        e.set_sequence_index(0)
        with patch.object(QtWidgets.QMessageBox, "information"):
            e._save_working_csv()
        self.assertEqual(self.read(self.saved_file())[1], [])
        self.assertEqual(e._working_saved_fingerprints[0], "[]")
        self.assertEqual(e._working_saved_fingerprints.get(3), other_baseline)
        self.assertIs(e._working_cells_by_index[3][0], unrelated)
        self.assertTrue(e._initializer_recovery_path().exists())
        self.assertTrue(e._manual_cell_edits_pending)
        payload = e._initializer_recovery_payload()
        self.assertEqual(payload["recovery_changes"], {"editable_cells": 1, "deleted_cells": 0, "edited_frames": 1})
        self.assertEqual(payload["working_cells_by_index"]["3"][0]["description"], "still not saved")


if __name__ == "__main__":
    unittest.main()
