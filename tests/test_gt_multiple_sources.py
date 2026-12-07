from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from qtpy import QtCore, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import (
    InitialStateBuilder, MANUAL_CENTER_LAYER_NAME, result_cells_from_csv_for_sequence,
)
from celluniverse_napari_app.runtime.file_dialog_history import choose_open_files


class MultipleGTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")})
        self.env.start()
        self.editor = InitialStateBuilder(settings=QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat))
        self.editor.volume_paths = [Path("SPIMA_t001.tif"), Path("SPIMA_t001_left_half.tif"), Path("SPIMA_t002.tif"), Path("SPIMA_t004.tif")]
        self.editor.volume = np.zeros((50, 16, 16), dtype=np.uint8)
        self.editor._sequence_shape = self.editor.volume.shape
        self.one = self.write("one.csv", 1)
        self.two = self.write("two.csv", 2)

    def tearDown(self):
        self.editor._close_approved = True
        self.editor.close()
        self.editor.deleteLater()
        self.app.processEvents()
        self.env.stop()
        self.temp.cleanup()

    def write(self, name, frame, cell_name="same_name"):
        path = self.root / name
        path.write_text("file,name,x,y,z,aRadius,bRadius,cRadius,displayZ,displayCRadius,voxel_size_x,voxel_size_y,voxel_size_z\n"
                        f"t{frame:03d}.tif,{cell_name},4,5,28,3,2,14,4,2,1,1,7\n", encoding="utf-8")
        return path

    def test_first_frame_prefers_complete_frame_over_auxiliary_crop(self):
        result = result_cells_from_csv_for_sequence(self.one, self.editor.volume_paths, 7)
        self.assertEqual(result[0][0], 0)
        self.assertEqual(result[0][1].z, 4)

    def test_explicit_crop_name_is_respected(self):
        self.one.write_text(self.one.read_text().replace("t001.tif", "t001_left_half.tif"))
        self.assertEqual(result_cells_from_csv_for_sequence(self.one, self.editor.volume_paths, 7)[0][0], 1)

    def test_frame_only_and_different_zero_padding_use_complete_frame(self):
        self.one.write_text("frame,x,y,z\n1,2,3,4\n")
        self.assertEqual(result_cells_from_csv_for_sequence(self.one, self.editor.volume_paths, 7)[0][0], 0)
        self.one.write_text("file,x,y,z\nt1.tif,2,3,4\n")
        self.assertEqual(result_cells_from_csv_for_sequence(self.one, self.editor.volume_paths, 7)[0][0], 0)

    def test_truly_ambiguous_frames_report_candidates(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous.*") as error:
            result_cells_from_csv_for_sequence(self.one, [Path("A_t001.tif"), Path("B_t001.tif")], 7)
        self.assertIn("A_t001.tif", str(error.exception))

    def test_multiple_files_coexist_and_timeline_keeps_each_frame(self):
        self.assertEqual(self.editor.load_gallery_result_cells_csv([self.one, self.two], append=True), 2)
        self.assertEqual(self.editor._gallery_result_frame_indices, (0, 2))
        self.editor._load_sequence_editable_cells(2)
        self.assertEqual(self.editor.cells[0].frame, 2)
        self.editor._load_sequence_editable_cells(0)
        self.assertEqual(self.editor.cells[0].frame, 1)
        self.assertEqual(len(self.editor._gallery_csv_sources), 2)

    def test_napari_geometry_follows_each_retained_frame(self):
        from napari.components import ViewerModel
        self.two.write_text(self.two.read_text().replace(",4,5,28,", ",8,5,28,"))
        self.editor.napari_viewer = ViewerModel(ndisplay=3)
        self.editor.load_gallery_result_cells_csv([self.one, self.two], append=True)
        for index, expected_x in ((0, 4), (2, 8), (0, 4)):
            self.editor._load_sequence_editable_cells(index)
            self.editor._sync_napari_cells()
            layer = self.editor.napari_viewer.layers[MANUAL_CENTER_LAYER_NAME]
            np.testing.assert_allclose(layer.data[0], [4, 5, expected_x])
        self.assertEqual(len(self.editor._gallery_result_cells), 2)

    def test_append_and_duplicate_selection_preserve_unsaved_edits(self):
        self.editor.load_gallery_result_cells_csv(self.one)
        first = self.editor.cells[0]
        first.z = 6
        self.editor._mark_initializer_dirty()
        self.editor.load_gallery_result_cells_csv(self.two, append=True)
        self.assertIs(self.editor._sequence_editable_cells_by_index[0][0], first)
        self.assertTrue(self.editor._manual_cell_edits_pending)
        self.assertEqual(self.editor.load_gallery_result_cells_csv(self.one, append=True), 0)
        self.assertEqual(len(self.editor._gallery_result_cells), 2)
        self.assertEqual(first.z, 6)

    def test_bad_selection_is_transactional(self):
        self.editor.load_gallery_result_cells_csv(self.one)
        before = self.editor.cells[0]
        bad = self.write("bad.csv", 999)
        with self.assertRaises(ValueError):
            self.editor.load_gallery_result_cells_csv([self.two, bad], append=True)
        self.assertIs(self.editor.cells[0], before)
        self.assertEqual(list(self.editor._gallery_csv_sources), [self.one])

    def test_saves_route_identical_cell_names_to_their_own_source(self):
        self.editor.load_gallery_result_cells_csv([self.one, self.two])
        first, second = [cell for _index, cell in self.editor._gallery_result_cells]
        first.z, second.z = 6, 8
        self.editor._overwrite_multi_frame_source([first, second])
        self.assertEqual(result_cells_from_csv_for_sequence(self.one, self.editor.volume_paths, 7)[0][1].z, 6)
        self.assertEqual(result_cells_from_csv_for_sequence(self.two, self.editor.volume_paths, 7)[0][1].z, 4)
        self.assertEqual(set(self.editor._modified_gallery_cells_by_index()), {2})
        first_saved = self.one.read_bytes()
        self.editor.set_sequence_index(2)
        self.editor._overwrite_multi_frame_source([second])
        for path, expected in ((self.one, 6), (self.two, 8)):
            result = result_cells_from_csv_for_sequence(path, self.editor.volume_paths, 7)
            self.assertEqual(result[0][1].z, expected)
        self.assertNotEqual(first.source_csv_row, second.source_csv_row)
        self.assertFalse(self.editor._modified_gallery_cells_by_index())
        self.assertEqual(self.one.read_bytes(), first_saved)

    def test_current_write_failure_keeps_other_source_and_pending_edits(self):
        self.editor.load_gallery_result_cells_csv([self.one, self.two])
        originals = [path.read_bytes() for path in (self.one, self.two)]
        cells = [cell for _index, cell in self.editor._gallery_result_cells]
        for cell in cells:
            cell.z = 8
        self.editor.set_sequence_index(2)
        baseline = dict(self.editor._gallery_result_original_geometry)
        real_write = self.editor._atomic_write_csv_rows
        def fail_second(path, fields, rows):
            if path == self.two:
                raise OSError("simulated full disk")
            real_write(path, fields, rows)
        with patch.object(self.editor, "_atomic_write_csv_rows", side_effect=fail_second):
            with self.assertRaises(OSError):
                self.editor._overwrite_multi_frame_source(cells)
        self.assertEqual([path.read_bytes() for path in (self.one, self.two)], originals)
        self.assertEqual(self.editor._gallery_result_original_geometry, baseline)
        self.assertEqual([cell.z for cell in cells], [8, 8])

    def test_delete_and_new_cell_do_not_cross_source_boundaries(self):
        from dataclasses import replace
        self.editor.load_gallery_result_cells_csv([self.one, self.two])
        first = self.editor._sequence_editable_cells_by_index[0][0]
        second = self.editor._sequence_editable_cells_by_index[2][0]
        added = replace(second, name="new_cell", source_csv_row=-1,
                        source_template_csv_row=second.source_csv_row, z=9)
        self.editor._sequence_editable_cells_by_index[2].append(added)
        self.editor._sequence_editable_cells_by_index[0].clear()
        self.editor._gallery_deleted_source_rows.add(first.source_csv_row)
        original_first = self.one.read_bytes()
        self.editor.set_sequence_index(2)
        self.assertEqual(self.editor._overwrite_multi_frame_source([added])[:3], (0, 1, 0))
        self.assertEqual(self.one.read_bytes(), original_first)
        self.assertTrue(self.editor._gallery_deleted_source_rows)
        self.editor.set_sequence_index(0)
        self.assertEqual(self.editor._overwrite_multi_frame_source([])[:3], (0, 0, 1))
        with self.one.open(newline="") as handle:
            self.assertEqual(list(csv.DictReader(handle)), [])
        with self.two.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["name"] for row in rows], ["same_name", "new_cell"])
        self.assertEqual(float(rows[1]["displayZ"]), 9)
        self.assertNotEqual(second.source_csv_row, added.source_csv_row)

    def test_current_external_source_change_blocks_write_without_touching_others(self):
        self.editor.load_gallery_result_cells_csv([self.one, self.two])
        original_other = self.two.read_bytes()
        self.one.write_text(self.one.read_text().replace(",4,5,28,", ",9,5,28,"))
        external_current = self.one.read_bytes()
        cells = [cell for _index, cell in self.editor._gallery_result_cells]
        for cell in cells:
            cell.z = 8
        with self.assertRaisesRegex(ValueError, "changed outside"):
            self.editor._overwrite_multi_frame_source(cells)
        self.assertEqual(self.one.read_bytes(), external_current)
        self.assertEqual(self.two.read_bytes(), original_other)

    def test_unrelated_external_source_change_does_not_block_current_save(self):
        self.editor.load_gallery_result_cells_csv([self.one, self.two])
        self.two.write_text(self.two.read_text().replace(",4,5,28,", ",9,5,28,"))
        external_other = self.two.read_bytes()
        self.editor.cells[0].z = 8
        self.editor._overwrite_multi_frame_source([self.editor.cells[0]])
        self.assertEqual(result_cells_from_csv_for_sequence(self.one, self.editor.volume_paths, 7)[0][1].z, 8)
        self.assertEqual(self.two.read_bytes(), external_other)

    def test_choose_annotations_requests_multiple_files_and_appends(self):
        with patch("celluniverse_napari_app.editor.initial_state_tool.choose_open_files", return_value=[str(self.one)]), patch.object(QtWidgets.QMessageBox, "information"):
            self.editor.choose_annotation_source()
        with patch("celluniverse_napari_app.editor.initial_state_tool.choose_open_files", return_value=[str(self.two)]), patch.object(QtWidgets.QMessageBox, "information"):
            self.editor.choose_annotation_source()
        self.assertEqual(len(self.editor._gallery_csv_sources), 2)
        self.assertIn("2 CSV files", self.editor.annotation_source_status.text())

    def test_clear_and_recovery_track_all_sources(self):
        self.editor.load_gallery_result_cells_csv([self.one, self.two])
        self.editor.cells[0].x += 1
        payload = self.editor._initializer_recovery_payload()
        self.assertEqual(payload["gallery_result_sources"], [str(self.one), str(self.two)])
        self.editor._clear_gallery_result_cells()
        self.assertFalse(self.editor._gallery_csv_sources)
        self.assertFalse(self.editor._gallery_row_sources)

    def test_recovery_refuses_overwrite_after_source_changes(self):
        self.editor.load_gallery_result_cells_csv([self.one, self.two])
        self.editor.cells[0].x += 1
        payload = self.editor._initializer_recovery_payload()
        self.two.write_text(self.two.read_text().replace(",4,5,28,", ",9,5,28,"))
        with patch.object(QtWidgets.QMessageBox, "warning"):
            self.editor._restore_initializer_recovery(payload)
        self.assertTrue(self.editor._gallery_source_restore_conflict)
        with self.assertRaisesRegex(ValueError, "recovery draft"):
            self.editor._overwrite_gallery_sources([self.editor.cells[0]])

    def test_file_dialog_allows_extended_selection(self):
        with patch("celluniverse_napari_app.runtime.file_dialog_history.QtWidgets.QFileDialog") as factory, patch("celluniverse_napari_app.runtime.file_dialog_history._remember_dialog_location"):
            dialog = factory.return_value
            dialog.exec_.return_value = QtWidgets.QDialog.Accepted
            dialog.selectedFiles.return_value = [str(self.one), str(self.two)]
            self.assertEqual(choose_open_files(self.editor, "GT", "test", self.root), [str(self.one), str(self.two)])
            dialog.setFileMode.assert_called_once_with(factory.ExistingFiles)


if __name__ == "__main__":
    unittest.main()
