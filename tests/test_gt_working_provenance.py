"""Regression coverage for imported GT, unsaved detection, and scoped cleanup."""
from __future__ import annotations

from dataclasses import asdict
import csv
import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("CELL_GENESIS_DISABLE_GLASS", "1")

from qtpy import QtWidgets

import test_synced_lineage_save as fixtures


class GTWorkingProvenanceTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)

    def import_gt_and_detection(self, *, gt_frames=(1,), detect_frame=2):
        source = self.write("existing_gt.csv", [self.row(frame) for frame in gt_frames])
        self.editor.load_gallery_result_cells_csv(source)
        self.editor.set_sequence_index(detect_frame - 1)
        detection = self.write(f"detect_{detect_frame}.csv", [self.row(detect_frame, 2)])
        self.assertEqual(self.editor._import_auto_detect_csv(detection), 1)
        return source, self.editor._working_cells_by_index[detect_frame - 1][0]

    def test_detection_next_to_gt_remains_working_until_explicit_link(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        auto.x = 11.25
        e._mark_initializer_dirty()
        self.assertFalse(e._editing_annotations())
        self.assertEqual(e.cells, [auto])
        self.assertFalse(e._sequence_editable_cells_by_index.get(1))
        self.assertEqual(e._lineage_save_component(0), {0})
        self.assertEqual(e._lineage_save_component(1), set())
        self.assertEqual(e._gallery_result_source, source)
        self.assertTrue(e.multi_frame_save_widget.isHidden())
        with patch.object(e, "_save_working_csv") as working_save, patch.object(e, "save_multi_frame_gt") as gt_save:
            e.save_csv()
        working_save.assert_called_once()
        gt_save.assert_not_called()

    def test_navigation_uses_gt_or_working_for_the_visible_frame(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        gt = e._sequence_editable_cells_by_index[0][0]
        auto.x = 10.75
        e.set_sequence_index(0)
        self.assertTrue(e._editing_annotations())
        self.assertEqual(e.cells, [gt])
        self.assertFalse(e.multi_frame_save_widget.isHidden())
        e.set_sequence_index(1)
        self.assertFalse(e._editing_annotations())
        self.assertEqual(e.cells, [auto])
        self.assertEqual(e.cells[0].x, 10.75)
        self.assertTrue(e.multi_frame_save_widget.isHidden())

    def test_review_contains_gt_and_unlinked_detection_without_promotion(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        gt = e._sequence_editable_cells_by_index[0][0]
        review = e._review_cells_by_index()
        self.assertIs(review[0][0], gt)
        self.assertIs(review[1][0], auto)
        self.assertFalse(e._sequence_editable_cells_by_index.get(1))
        self.assertIs(e._working_cells_by_index[1][0], auto)

    def test_two_and_four_panes_draw_and_select_mixed_sources(self):
        from test_synced_review import MemoryStore, stub_renderer
        from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow

        _source, auto = self.import_gt_and_detection()
        e = self.editor
        gt = e._sequence_editable_cells_by_index[0][0]
        e.set_sequence_index(0)
        e._sequence_store = MemoryStore(4)
        with patch("celluniverse_napari_app.editor.synced_review._create_viewer", stub_renderer):
            for count in (2, 4):
                window = SynchronizedReviewWindow(e, count)
                try:
                    self.assertEqual(len(window.panes[0].centers.data), 1)
                    self.assertEqual(len(window.panes[1].centers.data), 1)
                    self.assertIs(window.review_cells[0][0], gt)
                    self.assertIs(window.review_cells[1][0], auto)
                    window.select_cell(0, 0)
                    window.select_cell(1, 0)
                    self.assertTrue(window.link_button.isEnabled())
                    self.assertEqual(window.selected_objects(), [(0, 0), (1, 0)])
                    self.assertFalse(e._sequence_editable_cells_by_index.get(1))
                    self.assertIs(e._working_cells_by_index[1][0], auto)
                finally:
                    window.close()
        e._sequence_store = None

    def test_link_promotes_only_connected_detection_not_another_working_frame(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        e.set_sequence_index(3)
        e._import_auto_detect_csv(self.write("other_detect.csv", [self.row(4, 3)]))
        unrelated = e._working_cells_by_index[3][0]
        unrelated_before = asdict(unrelated)
        result = e.synced_review_link(0, 0, 1, [0])
        self.assertTrue(result.changed)
        self.assertIs(e._sequence_editable_cells_by_index[1][0], auto)
        self.assertFalse(e._working_cells_by_index.get(1))
        self.assertFalse(e._sequence_editable_cells_by_index.get(3))
        self.assertIs(e._working_cells_by_index[3][0], unrelated)
        self.assertEqual(asdict(unrelated), unrelated_before)
        self.assertEqual(e._lineage_save_component(0), {0, 1})
        self.assertEqual(e._lineage_save_component(1), {0, 1})
        self.assertEqual(e._lineage_save_component(3), set())

    def test_components_join_transitively_only_when_each_bridge_is_linked(self):
        first = self.write("f1~2_gt.csv", [self.row(1), self.row(2)])
        last = self.write("f4_gt.csv", [self.row(4)])
        e = self.editor
        e.load_gallery_result_cells_csv([first, last])
        e.set_sequence_index(2)
        e._import_auto_detect_csv(self.write("detect3.csv", [self.row(3, 2)]))
        self.assertEqual(e._lineage_save_component(0), {0, 1})
        self.assertEqual(e._lineage_save_component(3), {3})
        e.synced_review_link(1, 0, 2, [0])
        self.assertEqual(e._lineage_save_component(2), {0, 1, 2})
        self.assertEqual(e._lineage_save_component(3), {3})
        e.synced_review_link(2, 0, 3, [0])
        for index in range(4):
            self.assertEqual(e._lineage_save_component(index), {0, 1, 2, 3})

    def test_invalid_link_does_not_promote_working_cells(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        before = asdict(auto)
        with self.assertRaises(ValueError):
            e.synced_review_link(0, 0, 1, [99])
        self.assertEqual(asdict(auto), before)
        self.assertFalse(e._sequence_editable_cells_by_index.get(1))
        self.assertIs(e._working_cells_by_index[1][0], auto)
        self.assertFalse(e._gt_link_edges)

    def test_undo_link_restores_working_source_and_save_component(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        before = asdict(auto)
        e.synced_review_link(0, 0, 1, [0])
        self.assertEqual(e._lineage_save_component(1), {0, 1})
        e.undo_synced_review_link()
        self.assertFalse(e._gt_link_edges)
        self.assertFalse(e._promoted_working_indices)
        self.assertFalse(e._sequence_editable_cells_by_index.get(1))
        self.assertEqual(asdict(e._working_cells_by_index[1][0]), before)
        self.assertEqual(e._lineage_save_component(1), set())
        self.assertFalse(e._editing_annotations())

    def test_explicit_link_records_source_connection_when_tracks_already_match(self):
        first = self.write("first_gt.csv", [self.row(1)])
        second = self.write("second_gt.csv", [self.row(2)])
        e = self.editor
        e.load_gallery_result_cells_csv([first, second])
        e.synced_review_link(0, 0, 1, [0])
        # This is the state of importing two already linked CSV versions:
        # track IDs match, but no explicit source merge was requested yet.
        e._gt_link_edges.clear()
        before = [asdict(c) for frame in (0, 1) for c in e._sequence_editable_cells_by_index[frame]]
        self.assertEqual(e._lineage_save_component(0), {0})
        self.assertEqual(e._lineage_save_component(1), {1})
        result = e.synced_review_link(0, 0, 1, [0])
        self.assertTrue(result.changed)
        self.assertEqual(result.changed_cells, ())
        self.assertEqual(e._gt_link_edges, {(0, 1)})
        self.assertEqual(e._lineage_save_component(1), {0, 1})
        self.assertEqual([asdict(c) for frame in (0, 1) for c in e._sequence_editable_cells_by_index[frame]], before)

    def test_metadata_only_link_is_recoverable_with_no_cell_changes(self):
        first = self.write("first_gt.csv", [self.row(1)])
        second = self.write("second_gt.csv", [self.row(2)])
        e = self.editor
        e.load_gallery_result_cells_csv([first, second])
        e.synced_review_link(0, 0, 1, [0])
        for cells in e._sequence_editable_cells_by_index.values():
            for cell in cells:
                e._gallery_result_original_identity[cell.source_csv_row] = e._gallery_cell_identity(cell)
        e._gt_link_edges.clear()
        e._lineage_columns_need_save = False
        e._mark_initializer_saved(clear_recovery_draft=True)
        self.assertIsNone(e._initializer_recovery_payload())
        result = e.synced_review_link(0, 0, 1, [0])
        self.assertEqual(result.changed_cells, ())
        payload = e._initializer_recovery_payload()
        self.assertEqual(payload["recovery_changes"]["editable_cells"], 0)
        self.assertEqual(payload["recovery_changes"]["deleted_cells"], 0)
        self.assertEqual(payload["recovery_changes"]["frame_links"], 1)
        self.assertEqual(payload["recovery_changes"]["edited_frames"], 2)
        self.assertEqual(e._recovery_change_summary(payload)["frame_links"], 1)
        self.assertTrue(e._flush_initializer_recovery_draft(force=True))
        draft = json.loads(e._initializer_recovery_path().read_text())
        self.assertEqual(draft["gt_link_edges"], [[0, 1]])
        self.assertEqual(draft["recovery_changes"]["frame_links"], 1)
        e._gt_link_edges.clear()
        e._lineage_columns_need_save = False
        with patch.object(QtWidgets.QMessageBox, "warning"):
            e._restore_initializer_recovery(draft)
        self.assertEqual(e._lineage_save_component(0), {0, 1})
        self.assertEqual(e._gt_link_edges, {(0, 1)})

    def test_saved_working_last_cell_deletion_has_recoverable_empty_state(self):
        e = self.editor
        e.frame_spin.setValue(1)
        e._import_auto_detect_csv(self.write("first_detect.csv", [self.row(1)]))
        original = e.cells[0]
        e._working_saved_fingerprints[0] = e._working_frame_fingerprint(e.cells)
        e._mark_initializer_saved(clear_recovery_draft=True)
        e.cells.clear()
        e._store_sequence_editable_cells()
        e._mark_initializer_dirty(immediate=True)
        payload = e._initializer_recovery_payload()
        self.assertIsNotNone(payload)
        self.assertEqual(payload["working_cells_by_index"]["0"], [])
        self.assertEqual(payload["recovery_changes"], {"editable_cells": 0, "deleted_cells": 1, "edited_frames": 1})
        self.assertEqual(e._recovery_change_summary(payload), payload["recovery_changes"])
        self.assertTrue(e._initializer_recovery_path().exists())
        self.assertTrue(e._has_unsaved_initializer_changes())
        e.cells = [original]
        e._working_cells_by_index[0] = e.cells
        with patch.object(QtWidgets.QMessageBox, "warning"):
            e._restore_initializer_recovery(payload)
        self.assertFalse(e._editing_annotations())
        self.assertEqual(e.cells, [])
        self.assertEqual(e._working_cells_by_index[0], [])
        self.assertEqual(e._initializer_recovery_payload()["recovery_changes"]["deleted_cells"], 1)

    def test_empty_gt_frame_stays_annotations_after_navigation_and_save(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        e.set_sequence_index(0)
        with patch.object(e, "_offer_gallery_delete_mode", return_value=False):
            e.delete_selected()
        self.assertFalse(e.cells)
        self.assertTrue(e._editing_annotations())
        self.assertTrue(e._frame_has_gt_annotations(0))
        e.set_sequence_index(1)
        self.assertFalse(e._editing_annotations())
        self.assertIs(e.cells[0], auto)
        e.set_sequence_index(0)
        self.assertTrue(e._editing_annotations())
        self.assertFalse(e.cells)
        self.assertEqual(e._lineage_save_component(), {0})
        e._overwrite_gallery_sources([])
        with source.open(newline="", encoding="utf-8-sig") as handle:
            self.assertEqual(list(csv.DictReader(handle)), [])
        self.assertTrue(e._frame_has_gt_annotations(0))
        self.assertFalse(e._gallery_deleted_source_rows)
        self.assertIs(e._working_cells_by_index[1][0], auto)
        e.set_sequence_index(1)
        e.set_sequence_index(0)
        self.assertTrue(e._editing_annotations())
        self.assertFalse(e.cells)
        e._overwrite_gallery_sources([])

    def test_undo_mixed_description_batch_restores_original_sources(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        gt_before = asdict(e._sequence_editable_cells_by_index[0][0])
        auto_before = asdict(auto)
        self.assertTrue(e.annotate_review_objects([(0, 0), (1, 0)], description="shared review note"))
        self.assertEqual(e._sequence_editable_cells_by_index[0][0].description, "shared review note")
        self.assertEqual(e._working_cells_by_index[1][0].description, "shared review note")
        e.undo_synced_review_link()
        self.assertEqual(asdict(e._sequence_editable_cells_by_index[0][0]), gt_before)
        self.assertEqual(asdict(e._working_cells_by_index[1][0]), auto_before)
        self.assertFalse(e._working_cells_by_index.get(0))
        self.assertFalse(e._sequence_editable_cells_by_index.get(1))
        self.assertFalse(e._editing_annotations())

    def test_undo_mixed_label_batch_restores_original_sources(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        gt_before = asdict(e._sequence_editable_cells_by_index[0][0])
        auto_before = asdict(auto)
        self.assertTrue(e.label_review_objects([(0, 0), (1, 0)], "Abnormal Spheroid"))
        self.assertIn("Abnormal Spheroid", e._sequence_editable_cells_by_index[0][0].cell_labels)
        self.assertIn("Abnormal Spheroid", e._working_cells_by_index[1][0].cell_labels)
        e.undo_synced_review_link()
        self.assertEqual(asdict(e._sequence_editable_cells_by_index[0][0]), gt_before)
        self.assertEqual(asdict(e._working_cells_by_index[1][0]), auto_before)
        self.assertFalse(e._working_cells_by_index.get(0))
        self.assertFalse(e._sequence_editable_cells_by_index.get(1))

    def test_undo_link_keeps_newer_unrelated_working_geometry_and_labels(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        gt_before = asdict(e._sequence_editable_cells_by_index[0][0])
        auto_before = asdict(auto)
        e.set_sequence_index(3)
        e._import_auto_detect_csv(self.write("fourth.csv", [self.row(4, 3)]))
        e.synced_review_link(0, 0, 1, [0])
        e._push_geometry_undo()
        unrelated = e._working_cells_by_index[3][0]
        unrelated.x = 13.75
        unrelated.cell_labels = ("Diffused Chromatin",)
        unrelated.description = "reviewed after the link"
        e._mark_initializer_dirty()
        unrelated_after = asdict(unrelated)
        e.undo_synced_review_link()
        self.assertEqual(asdict(e._sequence_editable_cells_by_index[0][0]), gt_before)
        self.assertEqual(asdict(e._working_cells_by_index[1][0]), auto_before)
        self.assertFalse(e._sequence_editable_cells_by_index.get(1))
        self.assertFalse(e._gt_link_edges)
        self.assertIs(e._working_cells_by_index[3][0], unrelated)
        self.assertEqual(asdict(e._working_cells_by_index[3][0]), unrelated_after)

    def test_undo_mixed_batch_keeps_newer_unrelated_working_edit(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        gt_before = asdict(e._sequence_editable_cells_by_index[0][0])
        auto_before = asdict(auto)
        e.set_sequence_index(3)
        e._import_auto_detect_csv(self.write("fourth.csv", [self.row(4, 3)]))
        e.annotate_review_objects([(0, 0), (1, 0)], description="shared note")
        e._push_geometry_undo()
        unrelated = e._working_cells_by_index[3][0]
        unrelated.y = 12.5
        unrelated.cell_labels = ("Abnormal Spheroid",)
        e._mark_initializer_dirty()
        unrelated_after = asdict(unrelated)
        e.undo_synced_review_link()
        self.assertEqual(asdict(e._sequence_editable_cells_by_index[0][0]), gt_before)
        self.assertEqual(asdict(e._working_cells_by_index[1][0]), auto_before)
        self.assertIs(e._working_cells_by_index[3][0], unrelated)
        self.assertEqual(asdict(e._working_cells_by_index[3][0]), unrelated_after)

    def test_independent_gt_save_keeps_another_pending_link_group(self):
        first, _auto = self.import_gt_and_detection()
        fourth = self.write("fourth_gt.csv", [self.row(4, 3)])
        e = self.editor
        e.load_gallery_result_cells_csv(fourth, append=True)
        first_before = first.read_bytes()
        e.synced_review_link(0, 0, 1, [0])
        fourth_cell = e._sequence_editable_cells_by_index[3][0]
        fourth_cell.x = 13.5
        fourth_cell.cell_labels = ("Diffused Chromatin",)
        e._mark_initializer_dirty()
        e._save_independent_gt_frame(fourth, 3)
        from celluniverse_napari_app.editor.initial_state_tool import result_cells_from_csv_for_sequence
        saved = result_cells_from_csv_for_sequence(fourth, e.volume_paths, e.z_display_scale())
        self.assertEqual(saved[0][1].x, 13.5)
        self.assertEqual(saved[0][1].cell_labels, ("Diffused Chromatin",))
        self.assertEqual(first.read_bytes(), first_before)
        self.assertEqual(e._gt_link_edges, {(0, 1)})
        self.assertEqual(e._promoted_working_indices, {1})
        self.assertEqual(e._lineage_save_component(0), {0, 1})
        self.assertEqual(set(e._modified_gallery_cells_by_index()), {0, 1})
        self.assertTrue(e._manual_cell_edits_pending)

    def test_recovery_keeps_link_scope_and_unrelated_working_frames(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        auto.x = 10.625
        e.set_sequence_index(3)
        e._import_auto_detect_csv(self.write("fourth.csv", [self.row(4, 3)]))
        unrelated = asdict(e._working_cells_by_index[3][0])
        e.synced_review_link(0, 0, 1, [0])
        payload = e._initializer_recovery_payload()
        self.assertEqual(payload["gt_link_edges"], [(0, 1)])
        self.assertEqual(payload["promoted_working_indices"], [1])
        e._gt_link_edges.clear()
        e._promoted_working_indices.clear()
        with patch.object(QtWidgets.QMessageBox, "warning"):
            e._restore_initializer_recovery(payload)
        self.assertEqual(e._gt_link_edges, {(0, 1)})
        self.assertEqual(e._promoted_working_indices, {1})
        self.assertEqual(e._lineage_save_component(1), {0, 1})
        self.assertEqual(e._lineage_save_component(3), set())
        self.assertEqual(e._sequence_editable_cells_by_index[1][0].x, 10.625)
        self.assertEqual(asdict(e._working_cells_by_index[3][0]), unrelated)

    def test_clean_saved_gt_needs_no_warning_and_keeps_unsaved_detection(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        auto.x = 10.125
        e._mark_initializer_dirty()
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel) as warning:
            e.clear_annotations()
        warning.assert_not_called()
        self.assertIsNone(e._gallery_result_source)
        self.assertFalse(e._sequence_editable_cells_by_index)
        self.assertIs(e._working_cells_by_index[1][0], auto)
        self.assertEqual(auto.x, 10.125)
        self.assertFalse(e._editing_annotations())
        self.assertTrue(source.exists())

    def test_cancel_gt_cleanup_preserves_both_sources_and_reports_scope(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        gt = e._sequence_editable_cells_by_index[0][0]
        gt.x = 12.5
        auto.x = 11.5
        e._mark_initializer_dirty()
        before_gt, before_auto = asdict(gt), asdict(auto)
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel) as warning:
            e.clear_annotations()
        warning.assert_called_once()
        text = str(warning.call_args.args[2]).lower()
        self.assertIn("pos0", text)
        self.assertIn("1", text)
        self.assertIn("cell", text)
        self.assertEqual(asdict(gt), before_gt)
        self.assertEqual(asdict(auto), before_auto)
        self.assertEqual(e._gallery_result_source, source)

    def test_confirm_gt_cleanup_keeps_working_edits_and_local_files(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        e._sequence_editable_cells_by_index[0][0].x = 13.25
        auto.description = "manual review should survive"
        e._mark_initializer_dirty()
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Yes) as warning:
            e.clear_annotations()
        warning.assert_called_once()
        self.assertIsNone(e._gallery_result_source)
        self.assertFalse(e._sequence_editable_cells_by_index)
        self.assertIs(e._working_cells_by_index[1][0], auto)
        self.assertEqual(auto.description, "manual review should survive")
        self.assertTrue(source.exists())

    def test_gt_cleanup_reports_each_unsaved_gt_frame_not_preserved_working(self):
        _source, auto = self.import_gt_and_detection(gt_frames=(1, 2), detect_frame=3)
        e = self.editor
        e._sequence_editable_cells_by_index[0][0].description = "manual GT note"
        e._sequence_editable_cells_by_index[1][0].cell_labels = ("Diffused Chromatin",)
        auto.description = "working note is not cleared"
        e._mark_initializer_dirty()
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel) as warning:
            e.clear_annotations()
        text = str(warning.call_args.args[2])
        self.assertIn("Frame 1:", text)
        self.assertIn("Frame 2:", text)
        self.assertNotIn("Frame 3:", text)
        self.assertIn("labeled/described", text)

    def test_failed_cleanup_backup_keeps_unsaved_cells_and_sources(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        gt = e._sequence_editable_cells_by_index[0][0]
        gt.x = 14.5
        before_gt, before_auto = asdict(gt), asdict(auto)
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Yes), patch.object(e, "_atomic_write_bytes", side_effect=OSError("disk full")), patch.object(QtWidgets.QMessageBox, "critical") as critical:
            e.clear_annotations()
        critical.assert_called_once()
        self.assertEqual(asdict(gt), before_gt)
        self.assertEqual(asdict(auto), before_auto)
        self.assertEqual(e._gallery_result_source, source)
        self.assertTrue(source.exists())

    def test_clear_gt_returns_promoted_unsaved_detection_to_working(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        auto.x = 12.25
        e.synced_review_link(0, 0, 1, [0])
        self.assertIn(1, e._promoted_working_indices)
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Yes) as warning:
            e.clear_annotations()
        warning.assert_called_once()
        self.assertIs(e._working_cells_by_index[1][0], auto)
        self.assertEqual(auto.x, 12.25)
        self.assertFalse(e._sequence_editable_cells_by_index)
        self.assertFalse(e._gt_link_edges)
        self.assertTrue(source.exists())

    def test_clear_gt_blocks_two_unsaved_working_versions_in_same_frame(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        e.synced_review_link(0, 0, 1, [0])
        e.set_sequence_index(1)
        e._import_auto_detect_csv(self.write("replacement.csv", [self.row(2, 3)]))
        newer = e._working_cells_by_index[1][0]
        newer.x = 12.75
        newer.cell_labels = ("Abnormal Spheroid",)
        e._mark_initializer_dirty()
        before = {"gt": {i: [asdict(c) for c in cells] for i, cells in e._sequence_editable_cells_by_index.items()},
                  "working": {i: [asdict(c) for c in cells] for i, cells in e._working_cells_by_index.items()},
                  "edges": set(e._gt_link_edges), "promoted": set(e._promoted_working_indices)}
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Yes) as warning:
            e.clear_annotations()
        warning.assert_called_once()
        self.assertIn("Two result versions", warning.call_args.args[1])
        self.assertEqual(e._gallery_result_source, source)
        self.assertEqual({i: [asdict(c) for c in cells] for i, cells in e._sequence_editable_cells_by_index.items()}, before["gt"])
        self.assertEqual({i: [asdict(c) for c in cells] for i, cells in e._working_cells_by_index.items()}, before["working"])
        self.assertEqual(e._gt_link_edges, before["edges"])
        self.assertEqual(e._promoted_working_indices, before["promoted"])
        self.assertIs(e._sequence_editable_cells_by_index[1][0], auto)
        self.assertIs(e._working_cells_by_index[1][0], newer)
        self.assertTrue(source.exists())

    def test_cancel_detection_replacement_keeps_previous_edits_and_source(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        auto.x = 13.125
        auto.description = "unsaved manual correction"
        auto.cell_labels = ("Diffused Chromatin",)
        e._mark_initializer_dirty()
        gt = e._sequence_editable_cells_by_index[0][0]
        before = asdict(auto)
        replacement = self.write("replacement.csv", [self.row(2, 3)])
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel) as warning:
            imported = e._import_auto_detect_csv(replacement)
        self.assertEqual(imported, 0)
        warning.assert_called_once()
        self.assertIn("Replace previous Auto Detect", warning.call_args.args[2])
        self.assertFalse(e._editing_annotations())
        self.assertIs(e.cells[0], auto)
        self.assertIs(e._working_cells_by_index[1][0], auto)
        self.assertEqual(asdict(auto), before)
        self.assertIs(e._sequence_editable_cells_by_index[0][0], gt)
        self.assertEqual(e._gallery_result_source, source)
        self.assertTrue(replacement.exists())

    def test_cancel_auto_cleanup_preserves_manual_edits_and_gt(self):
        source, auto = self.import_gt_and_detection()
        e = self.editor
        gt = e._sequence_editable_cells_by_index[0][0]
        auto.x = 14.75
        auto.description = "unsaved correction"
        e._mark_initializer_dirty()
        before = asdict(auto)
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel) as warning:
            e.clean_auto_detected_cells()
        warning.assert_called_once()
        self.assertEqual(asdict(auto), before)
        self.assertIs(e._working_cells_by_index[1][0], auto)
        self.assertIs(e._sequence_editable_cells_by_index[0][0], gt)
        self.assertEqual(e._gallery_result_source, source)

    def test_saved_auto_cleanup_has_no_unsaved_warning_and_never_removes_gt(self):
        _source, auto = self.import_gt_and_detection()
        e = self.editor
        gt = e._sequence_editable_cells_by_index[0][0]
        e._working_saved_fingerprints[1] = e._working_frame_fingerprint([auto])
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel) as warning:
            e.clean_auto_detected_cells()
        warning.assert_not_called()
        self.assertFalse(e._working_cells_by_index[1])
        self.assertIs(e._sequence_editable_cells_by_index[0][0], gt)

    def test_saved_lineage_component_clears_without_unsaved_warning(self):
        source, _auto = self.import_gt_and_detection()
        e = self.editor
        e.synced_review_link(0, 0, 1, [0])
        target = self.root / "saved_lineage.csv"
        e.export_merged_lineage_csv(target, frame_indices={0, 1})
        self.assertFalse(e._promoted_working_indices)
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel) as warning:
            e.clear_annotations()
        warning.assert_not_called()
        self.assertIsNone(e._gallery_result_source)
        self.assertTrue(source.exists())
        self.assertTrue(target.exists())


if __name__ == "__main__":
    unittest.main()
