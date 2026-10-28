from __future__ import annotations

import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, ManualCell, result_cells_from_csv_for_sequence
from napari.components import ViewerModel
from celluniverse_napari_app.tracking.manual_lineage import detach_branch, link_cells, move_division_earlier, validate_lineage


def lineage_fixture():
    def cell(name, frame, parent="", row=1, x=12):
        return ManualCell(name, frame, "mature", x, 12, 4, 3, 2, 1,
                          source_node_id=name, source_parent_id=parent, source_csv_row=row,
                          source_template_csv_row=row, lineage_root_id="A", lineage_color_rgb=(1., .2, .3))
    return {0: [cell("A", 22, row=0)], 1: [cell("A", 23, row=1)],
            2: [cell("A0", 24, "A", 2, 10), cell("A1", 24, "A", 3, 14)],
            3: [cell("A00", 25, "A0", 4, 9), cell("A01", 25, "A0", 5, 11), cell("A1", 25, "A", 6, 14)]}


class DelayedDivisionTests(unittest.TestCase):
    def test_local_split_preserves_past_and_every_later_branch_and_provenance(self):
        cells = lineage_fixture()
        before = copy.deepcopy(cells)
        merged_object = cells[1][0]
        result = move_division_earlier(cells, 1, 0, 2, [1, 0])
        self.assertTrue(result.changed)
        self.assertIs(cells[1][0], merged_object)
        for frame in (0, 2, 3):
            self.assertEqual(cells[frame], before[frame])
        self.assertEqual([c.name for c in cells[1]], ["A0", "A1"])
        self.assertEqual([c.source_parent_id for c in cells[1]], ["A", "A"])
        self.assertEqual([c.frame for c in cells[1]], [23, 23])
        self.assertEqual([c.source_csv_row for c in cells[1]], [1, -1])
        self.assertEqual([c.source_template_csv_row for c in cells[1]], [1, 1])
        self.assertEqual([c.x for c in cells[1]], [11, 13])
        self.assertEqual(sum(map(len, cells.values())), sum(map(len, before.values())) + 1)
        # Both sides now match normal linking without rebasing future tracks.
        link_cells(cells, 0, 0, 1, [0, 1])
        link_cells(cells, 1, 0, 2, [0])
        link_cells(cells, 1, 1, 2, [1])
        self.assertEqual([c.name for c in cells[3]], ["A00", "A01", "A1"])

    def test_invalid_or_repeated_split_never_changes_data(self):
        for args in ((1, 0, 3, [0, 1]), (1, 0, 2, [0]), (1, 0, 2, [0, 0]), (0, 0, 1, [0, 1])):
            cells = lineage_fixture()
            before = copy.deepcopy(cells)
            with self.assertRaises(ValueError):
                move_division_earlier(cells, *args)
            self.assertEqual(cells, before)
        cells = lineage_fixture()
        move_division_earlier(cells, 1, 0, 2, [0, 1])
        before = copy.deepcopy(cells)
        with self.assertRaises(ValueError):
            move_division_earlier(cells, 1, 0, 2, [0, 1])
        self.assertEqual(cells, before)

    def test_detach_and_reconnect_wrong_imported_branch(self):
        cells = lineage_fixture()
        before = copy.deepcopy(cells)
        result = detach_branch(cells, 2, 0)
        self.assertTrue(result.changed)
        self.assertEqual(cells[0], before[0])
        self.assertEqual(cells[1], before[1])
        # A different mother in the prior frame can now own this whole branch.
        cells[1].append(copy.deepcopy(cells[0][0]))
        cells[1][-1].name = cells[1][-1].source_node_id = "B"
        cells[1][-1].source_parent_id = ""
        link_cells(cells, 1, 1, 2, [0])
        self.assertEqual([c.name for c in cells[3]], ["B0", "B1", "A1"])
        self.assertEqual([c.source_parent_id for c in cells[3]], ["B", "B", "A"])


class ImportedRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")})
        self.env.start()
        self.history = patch("celluniverse_napari_app.editor.initial_state_tool.remember_path_parent")
        self.history.start()
        self.editor = InitialStateBuilder(settings=QtCore.QSettings(str(self.root / "ui.ini"), QtCore.QSettings.IniFormat))
        self.editor.volume_paths = [Path(f"t{i:03d}.tif") for i in range(22, 26)]
        self.editor.volume = np.zeros((16, 32, 32), dtype=np.uint8)
        self.editor._sequence_shape = self.editor.volume.shape
        self.editor.output_dir.setText(str(self.root / "working"))
        self.editor.napari_viewer = ViewerModel(ndisplay=3)
        self.editor.sequence_slider.setRange(0, 3)
        self.source = self.root / "algorithm.csv"
        rows = [dict(file=f"t{c.frame:03d}.tif", name=c.name, x=c.x, y=c.y, z=c.z,
                     aRadius=c.a, bRadius=c.b, cRadius=c.c, note="original")
                for frame in lineage_fixture().values() for c in frame]
        self.editor._atomic_write_csv_rows(self.source, list(rows[0]), rows)

    def tearDown(self):
        self.editor._close_approved = True
        self.editor.close()
        self.editor.deleteLater()
        self.app.processEvents()
        self.env.stop()
        self.history.stop()
        self.temp.cleanup()

    def choose_csv(self):
        with patch("celluniverse_napari_app.editor.initial_state_tool.choose_open_files", return_value=[str(self.source)]), patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.editor.choose_annotation_source()
        warning.assert_not_called()

    def test_existing_geff_cleanup_preserves_csv_and_shells_follow_every_frame(self):
        self.editor.current_volume_index = 1
        self.editor._gallery_gt_source = self.root / "reference.geff"
        self.editor._gallery_gt_points_tzyx = np.array([[0, 1, 2, 3]], dtype=np.float32)
        self.editor._gallery_gt_node_ids = np.array([1], dtype=np.uint64)
        self.choose_csv()
        self.assertEqual(self.editor._gallery_result_source, self.source)
        self.assertEqual(self.editor._annotation_source, self.source)
        self.assertEqual(len(self.editor._gallery_result_cells), 7)
        self.assertEqual(len(self.editor._gallery_gt_points_tzyx), 0)
        for index, expected in ((1, 1), (2, 2), (3, 3), (0, 1)):
            self.editor.set_sequence_index(index)
            self.assertEqual(len(self.editor.cells), expected)
            self.assertTrue(all(c.frame == index + 22 for c in self.editor.cells))
            controls = self.editor.napari_viewer.layers["selected 3D center and XYZ handles"]
            cell = self.editor.cells[self.editor.selected_index]
            np.testing.assert_allclose(controls.data[0], (cell.z, cell.y, cell.x))

    def test_delayed_split_geometry_undo_save_and_reload(self):
        self.choose_csv()
        self.editor.set_sequence_index(1)
        before = self.source.read_bytes()
        self.editor.synced_review_earlier_division(1, 0, 2, [0, 1])
        self.assertEqual([c.name for c in self.editor.cells], ["A0", "A1"])
        self.editor.nudge_selected(dx=2)
        moved = self.editor.cells[0].x
        self.editor.undo_synced_review_link()
        self.assertEqual(self.editor.cells[0].x, moved - 2)
        self.editor.undo_synced_review_link()
        self.assertEqual([c.name for c in self.editor.cells], ["A"])
        self.editor.synced_review_earlier_division(1, 0, 2, [0, 1])
        target = self.root / "corrected.csv"
        self.editor.export_merged_lineage_csv(target)
        restored = result_cells_from_csv_for_sequence(target, self.editor.volume_paths, self.editor.z_display_scale())
        self.assertEqual([c.name for i, c in restored if i == 1], ["A0", "A1"])
        self.assertEqual([c.name for i, c in restored if i == 3], ["A00", "A01", "A1"])
        self.assertEqual(self.source.read_bytes(), before)

    def test_paste_into_imported_csv_only_creates_one_local_cell_and_is_undoable(self):
        self.choose_csv()
        self.editor.set_sequence_index(1)
        later = copy.deepcopy(self.editor._sequence_editable_cells_by_index[3])
        self.editor.copy_selected_cell()
        self.editor._last_world_click_position = (4, 15, 15)
        self.assertTrue(self.editor.paste_copied_cell_at_last_click())
        self.assertEqual(len(self.editor.cells), 2)
        self.assertEqual(self.editor._sequence_editable_cells_by_index[3], later)
        self.editor.undo_synced_review_link()
        self.assertEqual(len(self.editor.cells), 1)

    def test_standard_save_shortcut_and_undo_are_not_move_or_copy(self):
        self.choose_csv()
        with patch.object(self.editor, "show_save_confirmation") as save, patch.object(self.editor, "undo_synced_review_link") as undo, patch.object(self.editor, "copy_selected_cell") as copied:
            for key in (QtCore.Qt.Key_S, QtCore.Qt.Key_Z, QtCore.Qt.Key_C):
                self.editor._handle_edit_key(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, QtCore.Qt.ControlModifier))
            save.assert_called_once()
            undo.assert_called_once()
            copied.assert_called_once()

    def test_regular_save_button_also_routes_to_all_imported_frames(self):
        self.choose_csv()
        with patch.object(self.editor, "save_multi_frame_gt") as save:
            self.editor.save_csv()
        save.assert_called_once()

    def test_save_blocks_orphaned_descendants_before_writing_any_file(self):
        self.choose_csv()
        original = self.source.read_bytes()
        self.editor._manual_lineage_mode = True
        self.editor._sequence_editable_cells_by_index[0] = []
        self.editor._sequence_editable_cells_by_index[1] = []
        self.editor.cells = []
        self.editor._gallery_deleted_source_rows.update({0, 1})
        target = self.root / "invalid.csv"
        with self.assertRaisesRegex(ValueError, "removed mother"):
            self.editor.export_merged_lineage_csv(target)
        self.assertFalse(target.exists())
        with self.assertRaisesRegex(ValueError, "removed mother"):
            self.editor._overwrite_gallery_sources([])
        self.assertEqual(self.source.read_bytes(), original)

    def test_partial_sequence_never_saves_stale_names_for_unloaded_descendants(self):
        self.editor.volume_paths = self.editor.volume_paths[:3]
        self.editor.sequence_slider.setRange(0, 2)
        self.choose_csv()
        self.editor.synced_review_detach(2, 0)
        original = self.source.read_bytes()
        target = self.root / "incomplete.csv"
        with self.assertRaisesRegex(ValueError, "full TIFF sequence"):
            self.editor.export_merged_lineage_csv(target)
        self.assertFalse(target.exists())
        self.assertEqual(self.source.read_bytes(), original)

    def test_new_cell_avoids_imported_names_and_can_save_in_an_unannotated_frame(self):
        self.choose_csv()
        original = self.source.read_bytes()
        self.editor.volume_paths.append(Path("t026.tif"))
        self.editor.sequence_slider.setRange(0, 4)
        self.editor.set_sequence_index(4)
        self.editor._cell_counter = 1
        # A previously imported name must not be reused after reopening a file.
        occupied = copy.deepcopy(self.editor._sequence_editable_cells_by_index[0][0])
        occupied.name = occupied.source_node_id = "Manual_f26_2_1"
        self.editor._sequence_editable_cells_by_index[0].append(occupied)
        self.editor._add_cell_or_pair_impl("mature", center=(4, 12, 12))
        self.assertEqual(len(self.editor.cells), 1)
        self.assertNotEqual(self.editor.cells[0].name, occupied.name)
        self.assertEqual(self.editor.cells[0].frame, 26)
        self.editor._sequence_editable_cells_by_index[0].pop()
        with patch.object(self.editor, "_ask_csv_save_action", return_value=QtWidgets.QMessageBox.No), patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "critical") as error:
            self.editor.save_multi_frame_gt()
        error.assert_not_called()
        saved = list(Path(self.editor.output_dir.text()).glob("*.csv"))
        self.assertEqual(len(saved), 1)
        restored = result_cells_from_csv_for_sequence(saved[0], self.editor.volume_paths, self.editor.z_display_scale())
        self.assertEqual(len([cell for frame, cell in restored if frame == 4]), 1)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertFalse(self.editor._sequence_editable_cells_by_index.get(4))

    def test_default_new_save_works_without_picker_and_never_overwrites_original(self):
        self.choose_csv()
        original = self.source.read_bytes()
        default = self.root / "🎞️f22~25✅dataset_Lineage_10072026.1642.csv"
        with patch.object(self.editor, "_multi_frame_save_timestamp", return_value="10072026.1642"), patch.object(self.editor, "_ask_csv_save_action", side_effect=[QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.Yes]), patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "critical") as error, patch("celluniverse_napari_app.editor.initial_state_tool.choose_save_file") as picker:
            self.editor.save_multi_frame_gt()
            error.assert_not_called()
            picker.assert_not_called()
        self.assertEqual(self.editor._gallery_result_source, default)
        self.assertEqual(self.source.read_bytes(), original)

    @unittest.skipUnless(os.environ.get("CELL_GENESIS_TEST_LINEAGE_CSV"), "Optional real dataset audit")
    def test_real_multiframe_csv_import_switch_repair_and_roundtrip(self):
        import hashlib
        self.source = Path(os.environ["CELL_GENESIS_TEST_LINEAGE_CSV"])
        original_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        folder = Path(os.environ["CELL_GENESIS_TEST_TIFF_FOLDER"])
        self.editor.volume_paths = sorted(folder.glob("t[0-9][0-9][0-9].tif"))
        self.assertEqual(len(self.editor.volume_paths), 250)
        self.editor.volume = np.zeros((35, 16, 16), dtype=np.uint8)
        self.editor._sequence_shape = self.editor.volume.shape
        for spin, value in ((self.editor.voxel_x, 1), (self.editor.voxel_y, 1), (self.editor.voxel_z, 7)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.editor.sequence_slider.setRange(0, 249)
        self.editor.current_volume_index = 11
        self.editor._gallery_gt_source = self.root / "automatic.geff"
        self.editor._gallery_gt_points_tzyx = np.array([[0, 1, 2, 3]], dtype=np.float32)
        self.choose_csv()
        self.assertEqual(len(self.editor._gallery_result_cells), 15798)
        sequence = self.editor._sequence_editable_cells_by_index
        validate_lineage(sequence)
        self.assertEqual(len([cells for cells in sequence.values() if cells]), 171)
        self.assertEqual(len(sequence[171]), 306)
        for frame, count in ((11, 8), (33, 15), (1, 4), (172, 0)):
            self.editor.set_sequence_index(frame)
            self.assertEqual(len(self.editor.cells), count)
            self.assertTrue(all(c.frame == frame for c in self.editor.cells))
        # Exercise the reported 22/23/24 repair on in-memory data only.
        self.editor.set_sequence_index(23)
        earlier = {c.name for c in sequence[22]}
        candidate = next((i, [j for j, child in enumerate(sequence[24]) if child.source_parent_id == cell.source_node_id])
                         for i, cell in enumerate(sequence[23]) if cell.name in earlier
                         and sum(child.source_parent_id == cell.source_node_id for child in sequence[24]) == 2)
        untouched = {(f, i): (c.name, c.source_parent_id, self.editor._gallery_cell_geometry(c))
                     for f, cells in sequence.items() if f != 23 for i, c in enumerate(cells)}
        self.editor.synced_review_earlier_division(23, candidate[0], 24, candidate[1])
        validate_lineage(sequence)
        self.assertEqual(len(sequence[23]), 13)
        moved_names = {sequence[23][candidate[0]].name, sequence[23][-1].name}
        self.assertTrue(all(c.lineage_age == 2 for c in sequence[24] if c.name in moved_names))
        for (frame, index), expected in untouched.items():
            c = sequence[frame][index]
            self.assertEqual((c.name, c.source_parent_id, self.editor._gallery_cell_geometry(c)), expected)
        target = self.root / "real_corrected.csv"
        expected = {(f, c.name): self.editor._gallery_cell_geometry(c) for f, cells in sequence.items() for c in cells}
        expected_parents = {(f, c.name): c.source_parent_id for f, cells in sequence.items() for c in cells}
        # Detach/reconnect one whole real branch, including every late-frame
        # descendant. Reconnecting the original mother must recover every ID.
        mother_index = candidate[0]
        branch_name = sequence[23][mother_index].name
        child_index = next(i for i, c in enumerate(sequence[24]) if c.name == branch_name)
        self.editor.synced_review_detach(24, child_index)
        self.assertNotEqual(sequence[24][child_index].name, branch_name)
        self.editor.synced_review_link(23, mother_index, 24, [child_index])
        self.assertEqual({(f, c.name): c.source_parent_id for f, cells in sequence.items() for c in cells}, expected_parents)
        self.assertEqual({(f, c.name): self.editor._gallery_cell_geometry(c) for f, cells in sequence.items() for c in cells}, expected)
        self.editor.export_merged_lineage_csv(target)
        restored = result_cells_from_csv_for_sequence(target, self.editor.volume_paths, 7)
        self.assertEqual(len(restored), 15799)
        for frame, cell in restored:
            np.testing.assert_allclose(self.editor._gallery_cell_geometry(cell), expected[(frame, cell.name)], rtol=0, atol=1e-6)
            self.assertEqual(cell.source_parent_id, expected_parents[(frame, cell.name)])
        grouped = {}
        for frame, cell in restored:
            grouped.setdefault(frame, []).append(cell)
        validate_lineage(grouped)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), original_hash)


if __name__ == "__main__":
    unittest.main()
