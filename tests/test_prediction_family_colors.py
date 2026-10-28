from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import unittest

import test_synced_lineage_save as fixtures
from celluniverse_napari_app.annotations.annotation_metadata import annotation_color, UNMARKED_COLOR
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, result_cells_from_csv_for_sequence
from celluniverse_napari_app.tracking.lineage_selection import inspect_csv_selection
from celluniverse_napari_app.editor.synced_review import _cell_color


class PredictionFamilyColorTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)

    def prediction_rows(self, explicit=False):
        rows = []
        for frame, node, parent in ((1, "mother", ""), (2, "mother", ""),
                                    (3, "daughterA", "mother"), (3, "daughterB", "mother")):
            row = self.row(frame, nodeId=node, parentId=parent, lineageRoot="mother",
                lineageColor="#ff8000", manualLineageLinked="0", finalized="0",
                autoLineageStatus="needs_review", autoLineageReviewStatus="not_reviewed",
                autoLineageSource="frozen_algorithm_output")
            row["name"] = node
            if explicit:
                row["lineageColorMode"] = "family"
            rows.append(row)
        return rows

    def test_old_prediction_csv_shows_families_without_becoming_trusted(self):
        source = self.write("prediction.csv", self.prediction_rows())
        before = source.read_bytes()
        self.editor.load_gallery_result_cells_csv(source)
        for cells in self.editor._sequence_editable_cells_by_index.values():
            for cell in cells:
                self.assertEqual(annotation_color(cell), (1., 128 / 255., 0.))
                self.assertEqual(_cell_color(cell, 0), (*annotation_color(cell), 1.))
                self.assertFalse(cell.manual_lineage_linked)
                self.assertEqual(cell.lineage_color_mode, "family")
        self.assertEqual(inspect_csv_selection([source]).anchor_frame, 1)
        self.assertEqual(source.read_bytes(), before)

    def test_explicit_family_mode_overrides_uniform_center_and_shell(self):
        source = self.write("prediction.csv", self.prediction_rows(explicit=True))
        cells = result_cells_from_csv_for_sequence(source, self.editor.volume_paths, 7)
        self.editor._center_point_color_hex = self.editor._ellipsoid_shell_color_hex = "#00ffff"
        for _, cell in cells:
            self.assertEqual(self.editor._rgba_for_center(cell, alpha=1), (1., 128 / 255., 0., 1.))
            self.assertEqual(self.editor._rgba_for_ellipsoid_shell(cell, alpha=.15), (1., 128 / 255., 0., .15))
            self.assertFalse(cell.manual_lineage_linked)

    def test_single_frame_detections_do_not_get_invented_family_colors(self):
        row = self.row(1, nodeId="detection", lineageRoot="detection", lineageColor="#ff8000", manualLineageLinked="0")
        source = self.write("detection.csv", [row])
        cell = result_cells_from_csv_for_sequence(source, self.editor.volume_paths, 7)[0][1]
        self.assertEqual(annotation_color(cell), UNMARKED_COLOR)
        self.assertEqual(cell.lineage_color_mode, "")

    def test_disabled_family_mode_keeps_unmarked_display(self):
        rows = self.prediction_rows()
        for row in rows:
            row["lineageColorMode"] = "off"
        source = self.write("off.csv", rows)
        for _, cell in result_cells_from_csv_for_sequence(source, self.editor.volume_paths, 7):
            self.assertEqual(annotation_color(cell), UNMARKED_COLOR)
            self.assertEqual(cell.lineage_color_mode, "off")
            restored = InitialStateBuilder._manual_cell_from_recovery_row(asdict(cell))
            self.assertEqual(restored.lineage_color_mode, "off")
        self.editor.load_gallery_result_cells_csv(source)
        saved = self.root / "off_saved.csv"
        self.editor.export_merged_lineage_csv(saved, adopt=False)
        for _, cell in result_cells_from_csv_for_sequence(saved, self.editor.volume_paths, 7):
            self.assertEqual(annotation_color(cell), UNMARKED_COLOR)
            self.assertEqual(cell.lineage_color_mode, "off")

    def test_predicted_parent_links_do_not_lock_an_unreviewed_prefix(self):
        rows = self.prediction_rows(explicit=True)
        # Some old automatic exporters used this flag for relationships too.
        # Explicit review status must still win over structural parent IDs.
        for row in rows:
            row["manualLineageLinked"] = "1"
        source = self.write("proposal.csv", rows)
        self.assertEqual(inspect_csv_selection([source]).anchor_frame, 1)
        for row in rows:
            row["autoLineageReviewStatus"] = "human_checked"
        checked = self.write("checked.csv", rows)
        self.assertEqual(inspect_csv_selection([checked]).anchor_frame, 3)

    def test_recovery_keeps_family_display_and_manual_flag_separate(self):
        source = self.write("prediction.csv", self.prediction_rows())
        for _, cell in result_cells_from_csv_for_sequence(source, self.editor.volume_paths, 7):
            recovered = InitialStateBuilder._manual_cell_from_recovery_row(asdict(cell))
            self.assertEqual(annotation_color(recovered), annotation_color(cell))
            self.assertFalse(recovered.manual_lineage_linked)
            self.assertEqual(recovered.lineage_color_mode, "family")

    def test_save_and_reload_preserve_proposal_status_and_family_display(self):
        source = self.write("prediction.csv", self.prediction_rows())
        self.editor.load_gallery_result_cells_csv(source)
        target = self.root / "resaved.csv"
        self.editor.export_merged_lineage_csv(target, adopt=False)
        _, rows = self.read(target)
        self.assertEqual({row["autoLineageReviewStatus"] for row in rows}, {"not_reviewed"})
        self.assertEqual({row["manualLineageLinked"] for row in rows}, {"0"})
        self.assertEqual({row["lineageColorMode"] for row in rows}, {"family"})
        self.assertEqual([(r["nodeId"], r["parentId"]) for r in rows],
                         [(r["nodeId"], r["parentId"]) for r in self.prediction_rows()])
        for _, cell in result_cells_from_csv_for_sequence(target, self.editor.volume_paths, 7):
            self.assertEqual(annotation_color(cell), (1., 128 / 255., 0.))
            self.assertFalse(cell.manual_lineage_linked)


if __name__ == "__main__":
    unittest.main()
