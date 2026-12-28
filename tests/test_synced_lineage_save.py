from __future__ import annotations

import csv
from dataclasses import asdict
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")
os.environ.setdefault("CELL_GENESIS_DISABLE_GLASS", "1")

import numpy as np
from qtpy import QtCore, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import (
    InitialStateBuilder, lineage_metadata_for_csv_rows, result_cells_from_csv_for_sequence,
)
from celluniverse_napari_app.tracking.manual_lineage import initialize_roots


class SyncedLineageSaveTests(unittest.TestCase):
    def test_link_inherits_abnormal_label_and_undo_restores_both_observations(self):
        e = self.editor
        e.load_gallery_result_cells_csv(self.write("inherit.csv", [
            self.row(1, cellLabels='["Abnormal Spheroid"]'),
            self.row(2, cellLabels='["Diffuse Chromatin"]'), self.row(2, 2), self.row(3)]))
        e.synced_review_link(0, (0,), 1, [0])
        grouped = e._sequence_editable_cells_by_index
        source_id = grouped[0][0].abnormal_observation_id
        self.assertTrue(source_id)
        target = self.root / "linked.csv"
        e.export_merged_lineage_csv(target, adopt=False)
        rows = result_cells_from_csv_for_sequence(target, e.volume_paths, e.z_display_scale())
        self.assertEqual([i for i, _ in rows], [0, 1, 1, 2])
        self.assertEqual(rows[1][1].cell_labels, ("Diffuse Chromatin", "Abnormal Spheroid"))
        self.assertEqual(rows[1][1].abnormal_sources, (source_id,))
        self.assertFalse(rows[2][1].cell_labels or rows[3][1].cell_labels)
        e.undo_synced_review_link()
        grouped = e._sequence_editable_cells_by_index
        self.assertFalse(grouped[0][0].abnormal_observation_id)
        self.assertFalse(grouped[1][0].abnormal_sources)
        self.assertEqual(grouped[1][0].cell_labels, ("Diffuse Chromatin",))

    def test_auto_frame_extends_gt_links_saves_and_renames_repeatedly(self):
        self.editor.volume_source_path = self.root / "pos1"
        source = self.write("🎞️f1~2✅pos1_Lineage.csv", [self.row(1), self.row(2)])
        self.editor.load_gallery_result_cells_csv(source)
        self.editor.set_sequence_index(2)
        detection = self.write("detect.csv", [self.row(3)])
        self.assertEqual(self.editor._import_auto_detect_csv(detection), 1)
        self.assertFalse(self.editor._editing_annotations())
        self.assertFalse(self.editor._sequence_editable_cells_by_index.get(2))
        self.assertEqual(len(self.editor._working_cells_by_index[2]), 1)
        self.editor.synced_review_link(1, 0, 2, [0])
        self.assertTrue(self.editor._editing_annotations())
        self.assertEqual(len(self.editor._sequence_editable_cells_by_index[2]), 1)
        self.assertFalse(self.editor._working_cells_by_index[2])
        with patch.object(self.editor, "_multi_frame_save_timestamp", return_value="10052026.1500"):
            target = self.editor._extended_gt_save_path()
            self.assertEqual(target.name, "🎞️f1~3✅pos1_Lineage_10052026.1500.csv")
            self.editor._overwrite_multi_frame_source([
                c for cells in self.editor._modified_gallery_cells_by_index().values() for c in cells
            ])
        self.assertFalse(source.exists())
        self.assertTrue(target.exists())
        self.assertEqual(self.editor._gallery_result_source, target)
        reloaded = result_cells_from_csv_for_sequence(target, self.editor.volume_paths, self.editor.z_display_scale())
        self.assertEqual([i for i, _c in reloaded], [0, 1, 2])
        self.assertEqual(reloaded[1][1].source_node_id, reloaded[2][1].source_node_id)
        self.editor.cells[0].x = 8
        self.editor._overwrite_multi_frame_source([self.editor.cells[0]])
        self.assertIsNone(self.editor._extended_gt_save_path())

    def test_detection_does_not_replace_existing_gt(self):
        source = self.write("gt.csv", [self.row(1)])
        self.editor.load_gallery_result_cells_csv(source)
        gt = self.editor.cells[0]
        self.editor._import_auto_detect_csv(self.write("detect.csv", [self.row(1, 2)]))
        self.assertIs(self.editor._sequence_editable_cells_by_index[0][0], gt)
        self.assertEqual(len(self.editor._working_cells_by_index[0]), 1)

    def test_extension_rename_failure_restores_source_and_keeps_edits(self):
        source = self.write("f1~2_pos1.csv", [self.row(1), self.row(2)])
        before = source.read_bytes()
        self.editor.load_gallery_result_cells_csv(source)
        self.editor.set_sequence_index(2)
        self.editor._import_auto_detect_csv(self.write("detect.csv", [self.row(3)]))
        self.editor.synced_review_link(1, 0, 2, [0])
        modified = [c for cells in self.editor._modified_gallery_cells_by_index().values() for c in cells]
        with patch.object(Path, "rename", side_effect=OSError("rename failed")):
            with self.assertRaisesRegex(OSError, "rename failed"):
                self.editor._overwrite_multi_frame_source(modified)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(self.editor._gallery_result_source, source)
        self.assertEqual(len(self.editor._sequence_editable_cells_by_index[2]), 1)

    def test_import_jumps_to_new_single_frame_and_keeps_previous_edits(self):
        self.editor.sequence_slider.setRange(0, 3)
        original = self.write("first.csv", [self.row(1)])
        self.editor.load_gallery_result_cells_csv(original)
        self.editor.cells[0].x = 12
        self.editor._mark_initializer_dirty()
        self.editor.load_gallery_result_cells_csv(self.write("third.csv", [self.row(3)]), append=True)
        self.assertEqual(self.editor.current_volume_index, 2)
        self.assertEqual(self.editor.sequence_slider.value(), 2)
        self.assertEqual(self.editor._sequence_editable_cells_by_index[0][0].x, 12)
        self.assertTrue(self.editor._manual_cell_edits_pending)

    def test_multi_frame_import_keeps_covered_frame_or_jumps_to_first(self):
        self.editor.load_gallery_result_cells_csv(self.write("later.csv", [self.row(3), self.row(4)]))
        self.assertEqual(self.editor.current_volume_index, 2)
        self.editor.set_sequence_index(3)
        self.editor.load_gallery_result_cells_csv(self.write("covered.csv", [self.row(2), self.row(4)]))
        self.assertEqual(self.editor.current_volume_index, 3)

    def test_recovery_import_does_not_change_viewing_position(self):
        source = self.write("third.csv", [self.row(3)])
        self.editor.load_gallery_result_cells_csv(source, _recovery_snapshots={})
        self.assertEqual(self.editor.current_volume_index, 0)

    def test_conflicting_csv_append_preserves_existing_unsaved_edits(self):
        original = self.write("original.csv", [self.row(1)])
        revision = self.write("corrected.csv", [self.row(1)])
        self.editor.load_gallery_result_cells_csv(original)
        self.editor.cells[0].x = 123
        self.editor._mark_initializer_dirty()
        before = list(self.editor._gallery_result_csv_rows)
        with self.assertRaisesRegex(ValueError, "Conflicting annotations") as error:
            self.editor.load_gallery_result_cells_csv(revision, append=True)
        self.assertIn(str(original), str(error.exception))
        self.assertIn(str(revision), str(error.exception))
        self.assertEqual(self.editor.cells[0].x, 123)
        self.assertTrue(self.editor._manual_cell_edits_pending)
        self.assertEqual(list(self.editor._gallery_csv_sources), [original])
        self.assertEqual(self.editor._gallery_result_csv_rows, before)
        self.assertEqual(self.editor.load_gallery_result_cells_csv(original, append=True), 0)

    def test_batch_and_single_file_duplicates_rejected_before_replacement(self):
        original = self.write("first.csv", [self.row(1)])
        other = self.write("other.csv", [self.row(1)])
        invalid = self.write("duplicate.csv", [self.row(2), self.row(2)])
        self.editor.load_gallery_result_cells_csv(original)
        for sources in ([original, other], invalid):
            with self.assertRaisesRegex(ValueError, "Conflicting annotations"):
                self.editor.load_gallery_result_cells_csv(sources)
            self.assertEqual(list(self.editor._gallery_csv_sources), [original])
        # A continued track may keep the same ID in a later frame.
        row = self.row(2)
        row['name'] = self.row(1)['name']
        continuation = self.write("continued.csv", [row])
        self.assertEqual(self.editor.load_gallery_result_cells_csv(continuation, append=True), 1)

    def test_save_dialog_buttons_are_explicit_and_route_correctly(self):
        for location, labels in ((False, ("Save New", "Overwrite", "Cancel")),
                                 (True, ("Use Default", "Choose Location…", "Cancel"))):
            for label, expected in zip(labels, (QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Cancel)):
                seen = {}
                def choose():
                    dialog = self.app.activeModalWidget()
                    buttons = {button.text(): button for button in dialog.buttons()}
                    seen['labels'] = set(buttons)
                    seen['styles'] = {button.styleSheet() for button in buttons.values()}
                    seen['default'] = dialog.defaultButton().text()
                    seen['escape'] = dialog.escapeButton().text()
                    buttons[label].click()
                QtCore.QTimer.singleShot(0, choose)
                result = self.editor._ask_csv_save_action(self.root / "new.csv", location=location)
                self.assertEqual(result, expected)
                self.assertEqual(seen['labels'], set(labels))
                self.assertEqual(len(seen['styles']), 3)
                self.assertEqual(seen['default'], labels[0])
                self.assertEqual(seen['escape'], "Cancel")

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")})
        self.env.start()
        self.editor = InitialStateBuilder(settings=QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat))
        self.editor.volume_paths = [self.root / f"SPIMA_t{i:03d}.tif" for i in range(1, 5)]
        self.editor.volume = np.zeros((50, 16, 16), dtype=np.uint8)
        self.editor._sequence_shape = self.editor.volume.shape
        self.editor.volume_source_path = self.root / "pos0"
        for spin, value in ((self.editor.voxel_x, 1), (self.editor.voxel_y, 1), (self.editor.voxel_z, 7)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def tearDown(self):
        self.editor._close_approved = True
        self.editor.close()
        self.editor.deleteLater()
        self.app.processEvents()
        self.env.stop()
        self.temp.cleanup()

    def write(self, filename, rows):
        path = self.root / filename
        fields = list(dict.fromkeys(key for row in rows for key in row))
        self.editor._atomic_write_csv_rows(path, fields, rows)
        return path

    @staticmethod
    def read(path):
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            return list(reader.fieldnames or ()), list(reader)

    @staticmethod
    def row(frame, serial=1, **extra):
        name = f"SPIMA_t{frame:03d}_cell_{serial:03d}"
        return dict(file=f"t{frame:03d}.tif", name=name, x=str(3 + serial), y="5", z="28",
                    aRadius="3", bRadius="2", cRadius="14", displayZ="4", displayCRadius="2",
                    theta_x="0.1", theta_y="0.2", theta_z="0.3",
                    voxel_size_x="1", voxel_size_y="1", voxel_size_z="7", **extra)

    def imported_pair(self, *, mother_name=None, aliases=False):
        mother = self.row(1, note="mother extra value")
        if mother_name is not None:
            mother["name"] = mother_name
        daughters = [self.row(2, i, note=f"daughter extra {i}") for i in (1, 2)]
        if aliases:
            for row in [mother, *daughters]:
                row.update(cellName=row["name"], node_id=row["name"], parent_name="", root_track_id="", family="")
        self.one = self.write("one.csv", [mother])
        self.two = self.write("two.csv", daughters)
        self.editor.load_gallery_result_cells_csv([self.one, self.two])
        initialize_roots(self.editor._sequence_editable_cells_by_index)
        self.editor._manual_lineage_mode = self.editor._gallery_lineage_editable = True
        self.editor._lineage_columns_need_save = True
        self.editor._refresh_synced_lineage_state()
        self.editor._mark_initializer_dirty()
        return [self.one, self.two]

    def save_no(self):
        with patch.object(self.editor, "_ask_csv_save_action", return_value=QtWidgets.QMessageBox.No), patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "critical") as error, patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.editor.save_synced_review_csv()
        error.assert_not_called()
        warning.assert_not_called()

    def test_no_saves_binary_names_aliases_link_flags_and_family_color(self):
        paths = self.imported_pair(aliases=True)
        second_original = self.two.read_bytes()
        before_geometry = [self.editor._gallery_cell_geometry(cell) for _i, cell in self.editor._gallery_result_cells]
        mother = self.editor._sequence_editable_cells_by_index[0][0]
        self.assertTrue(mother.name.endswith("_001_1"))
        self.editor.synced_review_link(0, 0, 1, [0, 1])
        expected_names = [mother.name, mother.name + "0", mother.name + "1"]
        self.save_no()
        target = self.editor._gallery_result_source
        self.assertFalse(self.one.exists())
        self.assertEqual(self.two.read_bytes(), second_original)
        self.assertTrue(target.name.startswith("🎞️f1~2✅pos0_Lineage_"))
        saved = self.read(target)[1]
        self.assertEqual([row["name"] for row in saved], expected_names)
        for row, name in zip(saved, expected_names):
            self.assertEqual(row["cellName"], name)
            self.assertEqual(row["node_id"], name)
            self.assertEqual(row["nodeId"], name)
            self.assertEqual(row["manualLineageLinked"], "1")
            self.assertEqual(row["lineageRoot"], mother.name)
            self.assertEqual(row["root_track_id"], mother.name)
            self.assertEqual(row["family"], mother.name)
        self.assertEqual([row["parentId"] for row in saved], ["", mother.name, mother.name])
        self.assertEqual([row["parent_name"] for row in saved], ["", mother.name, mother.name])
        self.assertEqual(len({row["lineageColor"] for row in saved}), 1)
        self.assertEqual(saved[0]["note"], "mother extra value")
        restored = [cell for _i, cell in result_cells_from_csv_for_sequence(target, self.editor.volume_paths, 7)]
        self.assertTrue(all(cell.manual_lineage_linked for cell in restored))
        self.assertEqual([cell.name for cell in restored], expected_names)
        for cell, geometry in zip(restored, before_geometry):
            np.testing.assert_allclose(self.editor._gallery_cell_geometry(cell), geometry, rtol=0, atol=1e-7)
            self.assertEqual(cell.lineage_root_id, mother.name)
            np.testing.assert_allclose(cell.lineage_color_rgb, mother.lineage_color_rgb, atol=1 / 255)
        self.assertFalse(self.editor._manual_cell_edits_pending)

    def test_unchanged_mother_geometry_and_name_still_persist_link_marker(self):
        self.imported_pair(mother_name="Founder_A")
        self.save_no()
        mother = self.editor._sequence_editable_cells_by_index[0][0]
        before = asdict(mother)
        self.editor.synced_review_link(0, 0, 1, [0, 1])
        self.assertEqual(mother.name, before["name"])
        self.assertEqual(mother.source_parent_id, before["source_parent_id"])
        self.assertEqual(self.editor._gallery_cell_geometry(mother), tuple(before[key] for key in ("x", "y", "z", "a", "b", "c", "theta_x", "theta_y", "theta_z")))
        self.assertIn(mother, self.editor._modified_gallery_cells())
        self.save_no()
        self.assertEqual(self.read(self.editor._gallery_result_source)[1][0]["manualLineageLinked"], "1")

    def test_yes_merge_adopts_new_source_and_future_save_leaves_originals_alone(self):
        paths = self.imported_pair()
        originals = [path.read_bytes() for path in paths]
        self.editor.synced_review_link(0, 0, 1, [0, 1])
        target = self.root / "f1~2_pos0.csv"
        with patch.object(self.editor, "_ask_csv_save_action", side_effect=[QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.No]), patch("celluniverse_napari_app.editor.initial_state_tool.choose_save_file", return_value=str(target)) as chooser, patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "critical") as error:
            self.editor.save_synced_review_csv()
        error.assert_not_called()
        self.assertTrue(chooser.call_args.args[3].name.startswith("🎞️f1~2✅pos0_Lineage_"))
        self.assertEqual([path.read_bytes() for path in paths], originals)
        self.assertEqual(list(self.editor._gallery_csv_sources), [target])
        self.assertEqual(self.editor._gallery_result_source, target)
        self.assertTrue(self.editor._manual_lineage_mode)
        self.assertEqual(len(self.read(target)[1]), 3)
        self.editor.cells[0].z = 8
        self.editor._mark_initializer_dirty()
        self.save_no()
        self.assertEqual([path.read_bytes() for path in paths], originals)
        self.assertEqual(float(self.read(target)[1][0]["displayZ"]), 8)

    def test_mixed_schema_merge_preserves_geometry_extra_columns_and_unmatched_rows(self):
        raw = dict(file="t001.tif", name="Raw_A", x="2", y="3", z="4", aRadius="6", bRadius="5", cRadius="2", theta_x="0.11", theta_y="0.22", theta_z="0.33", rawNote="raw only")
        unmatched_raw = dict(filename="t008.tif", cellName="Unmatched_Raw", x="1", y="2", z="7", aRadius="4", bRadius="3", cRadius="1", theta_x="0.15", theta_y="0.25", theta_z="0.35", rawNote="unmatched raw exact")
        review = self.row(2, reviewNote="review only")
        physical = dict(file="t003.tif", name="Physical_A", x="4", y="5", z="42", majorRadius="9", bRadius="8", minorRadius="14", theta_x="0.12", theta_y="0.23", theta_z="0.34", voxel_size_x="1", voxel_size_y="1", voxel_size_z="7", physicalNote="physical only")
        bbox = dict(filename="t004.tif", label_id="BBox_A", centroid_x="8", centroid_y="9", z_raw="10", bbox_x_min="2", bbox_x_max="14", bbox_y_min="4", bbox_y_max="14", bbox_z_min="8", bbox_z_max="12", bboxNote="bbox only")
        unmatched = dict(bbox, filename="t009.tif", label_id="Unmatched_A", bboxNote="unmatched exact")
        paths = [self.write("raw.csv", [raw, unmatched_raw]), self.write("review.csv", [review]), self.write("physical.csv", [physical]), self.write("bbox.csv", [bbox, unmatched])]
        originals = [path.read_bytes() for path in paths]
        self.editor.load_gallery_result_cells_csv(paths)
        expected = [self.editor._gallery_cell_geometry(cell) for _i, cell in self.editor._gallery_result_cells]
        initialize_roots(self.editor._sequence_editable_cells_by_index)
        self.editor._manual_lineage_mode = self.editor._gallery_lineage_editable = True
        self.editor._refresh_synced_lineage_state()
        target = self.root / "all.csv"
        self.editor.export_merged_lineage_csv(target, adopt=False)
        fields, rows = self.read(target)
        self.assertEqual(len(rows), 6)
        self.assertTrue({"rawNote", "reviewNote", "physicalNote", "bboxNote"}.issubset(fields))
        preserved = next(row for row in rows if row.get("label_id") == "Unmatched_A")
        for key, value in unmatched.items():
            self.assertEqual(preserved[key], value)
        preserved_raw = next(row for row in rows if row.get("cellName") == "Unmatched_Raw")
        for key, value in unmatched_raw.items():
            self.assertEqual(preserved_raw[key], value)
        self.assertEqual(preserved_raw["file"], "")
        self.assertEqual(preserved_raw["name"], "")
        self.assertEqual([path.read_bytes() for path in paths], originals)
        restored = result_cells_from_csv_for_sequence(target, self.editor.volume_paths, 7)
        self.assertEqual(len(restored), 4)
        for (_index, cell), geometry in zip(restored, expected):
            np.testing.assert_allclose(self.editor._gallery_cell_geometry(cell), geometry, rtol=0, atol=1e-7)
        expanded = result_cells_from_csv_for_sequence(target, self.editor.volume_paths + [self.root / "SPIMA_t008.tif", self.root / "SPIMA_t009.tif"], 7)
        self.assertEqual(len(expanded), 6)
        restored_raw = next(cell for index, cell in expanded if index == 4)
        self.assertEqual(restored_raw.name, "Unmatched_Raw")
        np.testing.assert_allclose(self.editor._gallery_cell_geometry(restored_raw), (1, 2, 7, 4, 3, 1, .15, .25, .35), rtol=0, atol=1e-9)
        restored_unmatched = next(cell for index, cell in expanded if index == 5)
        self.assertEqual((restored_unmatched.x, restored_unmatched.y, restored_unmatched.z, restored_unmatched.a, restored_unmatched.b, restored_unmatched.c), (8, 9, 10, 6, 5, 2))

    def test_merge_after_deleting_every_imported_cell_can_adopt_empty_file(self):
        paths = self.imported_pair()
        originals = [path.read_bytes() for path in paths]
        self.editor._gallery_deleted_source_rows = set(self.editor._gallery_source_row_frame_index)
        self.editor._sequence_editable_cells_by_index = {0: [], 1: []}
        self.editor.cells = []
        self.editor._mark_initializer_dirty()
        target = self.root / "all_deleted.csv"
        self.editor.export_merged_lineage_csv(target)
        self.assertEqual(self.read(target)[1], [])
        self.assertEqual(list(self.editor._gallery_csv_sources), [target])
        self.assertEqual(self.editor._gallery_result_source, target)
        self.assertEqual(self.editor._gallery_result_cells, [])
        self.assertEqual([path.read_bytes() for path in paths], originals)
        self.assertFalse(self.editor._manual_cell_edits_pending)

    def test_cancel_question_or_save_path_never_writes(self):
        paths = self.imported_pair()
        originals = [path.read_bytes() for path in paths]
        for answer in (QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Yes):
            with self.subTest(answer=answer), patch.object(self.editor, "_ask_csv_save_action", side_effect=[answer, QtWidgets.QMessageBox.No]), patch("celluniverse_napari_app.editor.initial_state_tool.choose_save_file", return_value=""), patch.object(self.editor, "_atomic_write_csv_rows") as write:
                self.editor.save_synced_review_csv()
            write.assert_not_called()
        self.assertEqual([path.read_bytes() for path in paths], originals)
        self.assertEqual(list(self.editor._gallery_csv_sources), paths)
        self.assertTrue(self.editor._manual_cell_edits_pending)

    def test_external_changes_block_merge_and_all_source_writes(self):
        paths = self.imported_pair()
        self.editor.synced_review_link(0, 0, 1, [0, 1])
        fields, rows = self.read(self.two)
        rows[0]["note"] = "external modification"
        self.editor._atomic_write_csv_rows(self.two, fields, rows)
        originals = [path.read_bytes() for path in paths]
        target = self.root / "blocked.csv"
        with self.assertRaisesRegex(ValueError, "changed outside"):
            self.editor.export_merged_lineage_csv(target)
        with self.assertRaisesRegex(ValueError, "changed outside"):
            self.editor._overwrite_multi_frame_source(self.editor._modified_gallery_cells())
        self.assertFalse(target.exists())
        self.assertEqual([path.read_bytes() for path in paths], originals)

    def test_merged_target_cannot_be_an_original_source(self):
        self.imported_pair()
        original = self.one.read_bytes()
        with self.assertRaisesRegex(ValueError, "new file"):
            self.editor.export_merged_lineage_csv(self.one)
        self.assertEqual(self.one.read_bytes(), original)

    def test_recovery_preserves_manual_lineage_and_can_save_after_restore(self):
        self.imported_pair()
        self.editor.synced_review_link(0, 0, 1, [0, 1])
        expected = [asdict(cell) for _i, cell in self.editor._gallery_result_cells]
        payload = self.editor._initializer_recovery_payload()
        with patch.object(QtWidgets.QMessageBox, "warning"), patch.object(QtWidgets.QMessageBox, "information"):
            self.editor._restore_initializer_recovery(payload)
        restored = [cell for cells in self.editor._sequence_editable_cells_by_index.values() for cell in cells]
        self.assertTrue(self.editor._manual_lineage_mode)
        self.assertTrue(self.editor._gallery_lineage_editable)
        self.assertTrue(self.editor._lineage_columns_need_save)
        for cell, before in zip(restored, expected):
            for key in ("name", "source_node_id", "source_parent_id", "lineage_root_id", "manual_lineage_linked"):
                self.assertEqual(getattr(cell, key), before[key])
            np.testing.assert_allclose(cell.lineage_color_rgb, before["lineage_color_rgb"])
        self.save_no()
        self.assertTrue(all(row["manualLineageLinked"] == "1" for row in self.read(self.editor._gallery_result_source)[1]))

    def test_parent_columns_override_binary_suffixes_and_detectors_are_not_branches(self):
        rows = [
            {"name": "A1", "mother_id": ""},
            {"name": "B0", "parentTrackId": "-1"},
            {"name": "C1", "parentId": "", "mother_id": "outside"},
            {"name": "M001"}, {"name": "SPIMA_t001_cell_010"},
            {"name": "A0"}, {"name": "A01"},
        ]
        self.assertEqual([entry[:3] for entry in lineage_metadata_for_csv_rows(rows)], [
            ("A1", "", "A1"), ("B0", "", "B0"), ("C1", "outside", "outside"),
            ("M001", "", "M001"), ("SPIMA_t001_cell_010", "", "SPIMA_t001_cell_010"),
            ("A0", "A", "A"), ("A01", "A0", "A"),
        ])

    def test_partial_import_retains_recorded_mother_even_if_id_matches_suffix(self):
        row = self.row(1, nodeId="M001", parentId="M00", manualLineageLinked="0")
        row["name"] = "M001"
        self.editor.load_gallery_result_cells_csv(self.write("partial.csv", [row]))
        initialize_roots(self.editor._sequence_editable_cells_by_index)
        self.assertEqual(self.editor.cells[0].source_parent_id, "M00")

    def _founder_draft(self):
        rows = []
        for frame, marker in ((1, ""), (2, "0")):
            row = self.row(frame, nodeId="M001", parentId="", lineageRoot="M001", manualLineageLinked=marker)
            row["name"] = "M001"
            rows.append(row)
        source = self.write("review.csv", rows)
        self.editor.load_gallery_result_cells_csv(source)
        self.assertEqual([c.source_parent_id for _, c in self.editor._gallery_result_cells], ["", ""])
        self.editor.cells[0].x = 12.25
        payload = self.editor._initializer_recovery_payload()
        first = payload["sequence_cells_by_index"]["0"][0]
        first["source_parent_id"] = "M00"  # parent guessed by older Studio
        first.pop("source_parent_recorded", None)
        return source, payload

    def test_legacy_founder_recovery_preserves_geometry_and_new_observations(self):
        source, payload = self._founder_draft()
        original = source.read_bytes()
        payload.pop("explicit_csv_parents")
        second = payload["sequence_cells_by_index"]["1"]
        second.append(dict(second[0], name="Manual_f2_1_1", source_node_id="Manual_f2_1_1",
                           source_csv_row=-1, lineage_root_id="", x=7.75))
        with patch.object(QtWidgets.QMessageBox, "warning"):
            self.editor._restore_initializer_recovery(payload)
        target = self.root / "recovered.csv"
        self.editor.export_merged_lineage_csv(target, adopt=False)
        restored = result_cells_from_csv_for_sequence(target, self.editor.volume_paths, self.editor.z_display_scale())
        self.assertEqual([(i, c.name, c.source_parent_id, c.x) for i, c in restored], [
            (0, "M001", "", 12.25), (1, "M001", "", 4), (1, "Manual_f2_1_1", "", 7.75),
        ])
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(payload["sequence_cells_by_index"]["0"][0]["source_parent_id"], "M00")

    def test_founder_recovery_never_clears_manual_or_unverified_parents(self):
        for case in ("current", "linked", "unknown_source", "changed_source", "different_parent", "loaded_parent"):
            with self.subTest(case=case):
                source, payload = self._founder_draft()
                if case != "current":
                    payload.pop("explicit_csv_parents")
                first = payload["sequence_cells_by_index"]["0"][0]
                if case == "linked":
                    first["manual_lineage_linked"] = True
                elif case == "unknown_source":
                    payload.pop("gallery_source_fingerprints")
                elif case == "changed_source":
                    payload["gallery_source_fingerprints"][str(source)] = "changed"
                elif case == "different_parent":
                    first["source_parent_id"] = "outside"
                elif case == "loaded_parent":
                    payload["sequence_cells_by_index"]["0"].append(dict(
                        first, name="M00", source_node_id="M00", source_csv_row=-1, source_parent_id=""))
                with patch.object(QtWidgets.QMessageBox, "warning"):
                    self.editor._restore_initializer_recovery(payload)
                self.assertEqual(self.editor.cells[0].source_parent_id, first["source_parent_id"])
                with self.assertRaisesRegex(ValueError, "Frame 1 records .*frame 2 records no parent"):
                    self.editor._validate_gallery_lineage_before_save()


if __name__ == "__main__":
    unittest.main()
