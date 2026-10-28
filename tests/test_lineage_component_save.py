from __future__ import annotations

import os
from pathlib import Path
import unittest
from unittest.mock import patch

os.environ.setdefault("CELL_GENESIS_DISABLE_GLASS", "1")

import test_synced_lineage_save as fixtures
from celluniverse_napari_app.editor.initial_state_tool import result_cells_from_csv_for_sequence
from qtpy import QtWidgets


class LineageComponentSaveTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)

    def test_middle_replacement_updates_saved_descendants_in_separate_csvs(self):
        import copy
        from celluniverse_napari_app.tracking.manual_lineage import validate_lineage
        def linked(frame, node, parent=""):
            row = self.row(frame, nodeId=node, parentId=parent, lineageRoot="M",
                           lineageColor="#ff8000", manualLineageLinked="1")
            row["name"] = node
            return row
        first = self.write("first.csv", [linked(1, "M"), linked(2, "M"), self.row(2, 2)])
        later = self.write("later.csv", [linked(3, "M0", "M"), linked(3, "M1", "M"),
                                         linked(4, "M0", "M"), linked(4, "M1", "M")])
        self.editor.load_gallery_result_cells_csv([first, later])
        before = copy.deepcopy(self.editor._sequence_editable_cells_by_index)
        self.editor.synced_review_link(0, 0, 1, [0, 1], replace_existing=True)
        cells = self.editor._sequence_editable_cells_by_index
        self.assertEqual([c.source_node_id for c in cells[2]], ["M00", "M01"])
        self.assertEqual([c.source_parent_id for c in cells[3]], ["M0", "M0"])
        self.assertEqual(self.editor._lineage_save_component(0), {0, 1, 2, 3})
        validate_lineage(cells)
        target = self.root / "all_affected.csv"
        self.editor.export_merged_lineage_csv(target, adopt=False,
                                            frame_indices=self.editor._lineage_save_component(0))
        loaded = result_cells_from_csv_for_sequence(target, self.editor.volume_paths, self.editor.z_display_scale())
        self.assertEqual([c.source_node_id for f, c in loaded if f == 3], ["M00", "M01"])
        self.editor.undo_synced_review_link()
        self.assertEqual(self.editor._sequence_editable_cells_by_index, before)

    def test_same_detection_names_do_not_join_unlinked_csv_sources(self):
        sources = []
        for frame in (1, 2):
            row = self.row(frame, nodeId="same", lineageRoot="same", manualLineageLinked="0")
            row["name"] = "same"
            sources.append(self.write(f"f{frame}.csv", [row]))
        self.editor.load_gallery_result_cells_csv(sources)
        self.assertEqual(self.editor._lineage_save_component(0), {0})

    def test_linked_shell_and_center_use_family_color_despite_uniform_display_override(self):
        from celluniverse_napari_app.editor.initial_state_tool import ManualCell
        cell = ManualCell("family", 1, "mature", 1, 2, 3,
                          lineage_color_rgb=(1., .5, .1), manual_lineage_linked=True)
        self.editor._ellipsoid_shell_color_hex = "#00FFFF"
        self.editor._center_point_color_hex = "#00FFFF"
        self.assertEqual(self.editor._rgba_for_ellipsoid_shell(cell, alpha=.15), (1., .5, .1, .15))
        self.assertEqual(self.editor._rgba_for_center(cell, alpha=1.), (1., .5, .1, 1.))
        cell.manual_lineage_linked = False
        self.assertEqual(self.editor._rgba_for_ellipsoid_shell(cell, alpha=.15), (0., 1., 1., .15))

    def prepare(self):
        self.editor.volume_paths = [self.root / f"SPIMA_t{i:03d}.tif" for i in range(1, 31)]
        self.editor.volume_source_path = self.root / "pos1"
        self.primary = self.write("🎞️f1~3✅pos1_Lineage.csv", [self.row(i, note=f"first {i}") for i in range(1, 4)])
        self.secondary = self.write("f5~6.csv", [self.row(i, note=f"second {i}") for i in (5, 6)])
        self.unrelated = self.write("f20.csv", [self.row(20, note="unrelated")])
        self.editor.load_gallery_result_cells_csv([self.primary, self.secondary, self.unrelated])
        for frame in (4, 21, 29):
            self.editor.set_sequence_index(frame - 1)
            self.editor._import_auto_detect_csv(self.write(f"detect{frame}.csv", [self.row(frame)]))
        self.editor.synced_review_link(2, 0, 3, [0])
        self.editor.synced_review_link(3, 0, 4, [0])
        self.editor.set_sequence_index(5)

    def modified(self):
        return [cell for cells in self.editor._modified_gallery_cells_by_index().values() for cell in cells]

    def test_merge_selects_longest_source_keeps_other_files_and_unrelated_edits(self):
        self.prepare()
        others = {source: source.read_bytes() for source in (self.secondary, self.unrelated)}
        unrelated_cell = self.editor._sequence_editable_cells_by_index[19][0]
        unrelated_cell.x = 12
        with patch.object(self.editor, "_multi_frame_save_timestamp", return_value="10072026.1400"):
            target = self.editor._extended_gt_save_path()
            self.assertEqual(target.name, "🎞️f1~6✅pos1_Lineage_10072026.1400.csv")
            result = self.editor._overwrite_multi_frame_source(self.modified())
        self.assertEqual(result[3], target)
        self.assertFalse(self.primary.exists())
        for source, before in others.items():
            self.assertEqual(source.read_bytes(), before)
        loaded = result_cells_from_csv_for_sequence(target, self.editor.volume_paths, self.editor.z_display_scale())
        self.assertEqual([index for index, _cell in loaded], list(range(6)))
        self.assertEqual([row["note"] for row in self.read(target)[1]], ["first 1", "first 2", "first 3", "", "second 5", "second 6"])
        self.assertEqual(set(self.editor._gallery_csv_sources), {target, self.unrelated})
        self.assertIs(self.editor._sequence_editable_cells_by_index[19][0], unrelated_cell)
        self.assertIn(19, self.editor._modified_gallery_cells_by_index())
        self.assertEqual(len(self.editor._working_cells_by_index[20]), 1)
        self.assertEqual(len(self.editor._working_cells_by_index[28]), 1)
        self.assertNotIn(3, self.editor._promoted_working_indices)
        self.editor._finish_source_save("annotations", partial=True)
        self.assertTrue(self.editor._manual_cell_edits_pending)

    def test_repeated_save_uses_new_baseline_and_does_not_save_other_gt(self):
        self.prepare()
        self.editor._overwrite_multi_frame_source(self.modified())
        target = self.editor._gallery_result_source
        self.assertIsNone(self.editor._extended_gt_save_path())
        self.editor.cells[0].x = 9
        self.editor._overwrite_multi_frame_source(self.modified())
        saved = result_cells_from_csv_for_sequence(target, self.editor.volume_paths, self.editor.z_display_scale())
        self.assertEqual(saved[-1][1].x, 9)
        self.assertFalse(set(self.editor._modified_gallery_cells_by_index()) & set(range(6)))

    def test_merge_rename_failure_restores_primary_bytes_and_retains_session(self):
        self.prepare()
        before = {source: source.read_bytes() for source in (self.primary, self.secondary, self.unrelated)}
        with patch.object(Path, "rename", side_effect=OSError("rename failed")):
            with self.assertRaisesRegex(OSError, "rename failed"):
                self.editor._overwrite_multi_frame_source(self.modified())
        for source, original in before.items():
            self.assertEqual(source.read_bytes(), original)
        self.assertIn(self.primary, self.editor._gallery_csv_sources)
        self.assertIn(3, self.editor._promoted_working_indices)
        self.assertTrue(self.editor._modified_gallery_cells_by_index())

    def test_unrelated_missing_source_does_not_block_component_save(self):
        self.prepare()
        self.unrelated.unlink()
        self.editor._overwrite_multi_frame_source(self.modified())
        self.assertTrue(self.editor._gallery_result_source.exists())
        self.assertIn(self.unrelated, self.editor._gallery_csv_sources)

    def test_save_new_scopes_component_and_retains_unrelated_baseline(self):
        self.prepare()
        original = self.primary.read_bytes()
        self.editor._sequence_editable_cells_by_index[19][0].description = "unsaved note"
        target = self.root / "new.csv"
        self.editor.export_merged_lineage_csv(target, frame_indices=self.editor._lineage_save_component())
        self.assertEqual(self.primary.read_bytes(), original)
        self.assertEqual(len(self.read(target)[1]), 6)
        self.assertEqual(self.editor._sequence_editable_cells_by_index[19][0].description, "unsaved note")
        self.assertIn(19, self.editor._modified_gallery_cells_by_index())

    def test_disconnected_runs_in_one_source_cannot_be_silently_overwritten(self):
        source = self.write("mixed.csv", [self.row(1), self.row(2), self.row(4)])
        self.editor.load_gallery_result_cells_csv(source)
        self.editor.cells[0].x = 8
        original = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "unrelated frame range"):
            self.editor._overwrite_multi_frame_source(self.modified())
        self.assertEqual(source.read_bytes(), original)
        target = self.root / "subset.csv"
        self.editor.export_merged_lineage_csv(target, frame_indices={0, 1})
        self.assertEqual(len(self.read(target)[1]), 2)
        self.assertEqual(set(self.editor._sequence_editable_cells_by_index), {0, 1, 3})
        self.assertIn(source, self.editor._gallery_csv_sources)

    def test_longest_later_source_folder_wins_and_ties_prefer_earliest_frame(self):
        self.editor.volume_paths = [self.root / f"SPIMA_t{i:03d}.tif" for i in range(1, 7)]
        first = self.write("first/f1~2.csv", [self.row(1), self.row(2)])
        longer = self.write("later/f3~5.csv", [self.row(i) for i in (3, 4, 5)])
        self.editor.load_gallery_result_cells_csv([first, longer])
        self.editor.synced_review_link(1, 0, 2, [0])
        self.editor.set_sequence_index(0)
        self.assertEqual(self.editor._gt_component_save_details()[1], longer)
        self.assertEqual(self.editor._extended_gt_save_path().parent, longer.parent)
        self.assertEqual(self.editor._lineage_save_component(), set(range(5)))
        tied = self.write("equal/f3~4.csv", [self.row(3), self.row(4)])
        self.editor.load_gallery_result_cells_csv([first, tied])
        self.editor.synced_review_link(1, 0, 2, [0])
        self.editor.set_sequence_index(0)
        self.assertEqual(self.editor._gt_component_save_details()[1], first)

    def test_unmatched_descendants_block_partial_lineage_repair_before_write(self):
        parent = self.row(1, nodeId="Founder", parentId="")
        parent["name"] = "Founder"
        child = self.row(8, nodeId="Founder0", parentId="Founder")
        child["name"] = "Founder0"
        source = self.write("partial.csv", [parent, child])
        self.editor.load_gallery_result_cells_csv(source)
        self.editor._manual_lineage_mode = self.editor._gallery_lineage_editable = True
        self.editor.cells[0].name = self.editor.cells[0].source_node_id = "ChangedFounder"
        original = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "TIFF frames are not loaded"):
            self.editor.export_merged_lineage_csv(self.root / "blocked.csv", frame_indices={0})
        self.assertEqual(source.read_bytes(), original)
        self.assertFalse((self.root / "blocked.csv").exists())

    def test_working_bridge_between_sparse_gt_files_uses_merge_dialog_and_scope_ui(self):
        first = self.write("first.csv", [self.row(1)])
        third = self.write("third.csv", [self.row(3)])
        self.editor.load_gallery_result_cells_csv([first, third])
        self.editor.set_sequence_index(1)
        self.editor._import_auto_detect_csv(self.write("detect2.csv", [self.row(2)]))
        self.editor.synced_review_link(0, 0, 1, [0])
        self.editor.synced_review_link(1, 0, 2, [0])
        self.assertEqual(self.editor._lineage_save_component(), {0, 1, 2})
        self.editor._refresh_multi_frame_save_mode_ui()
        self.assertEqual(self.editor.multi_frame_save_button.text(), "Merge frames 1–3 & save…")
        self.assertIn(first.name, self.editor.multi_frame_save_source_label.text())
        self.assertNotIn("all edited", self.editor.multi_frame_save_description.text())
        with patch.object(self.editor, "_save_independent_gt_dialog") as independent, patch.object(self.editor, "_ask_csv_save_action", return_value=QtWidgets.QMessageBox.Cancel) as merged:
            self.editor.save_synced_review_csv()
        independent.assert_not_called()
        merged.assert_called_once()

    def test_saved_component_edges_become_source_connectivity_and_other_edges_stay_pending(self):
        self.prepare()
        self.editor._gt_link_edges.add((19, 20))
        self.assertTrue({(2, 3), (3, 4)} <= self.editor._gt_link_edges)
        self.editor._overwrite_multi_frame_source(self.modified())
        self.assertEqual(self.editor._gt_link_edges, {(19, 20)})
        self.assertEqual(self.editor._lineage_save_component(), set(range(6)))
        self.assertTrue(self.editor._lineage_columns_need_save)


if __name__ == "__main__":
    unittest.main()
