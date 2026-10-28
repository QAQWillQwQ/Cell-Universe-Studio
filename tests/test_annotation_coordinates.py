from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import (
    InitialStateBuilder,
    result_cells_from_csv_for_sequence,
)


# Actual first annotation in Pavac Pos1/Human/4_pos1.csv. The saved XY spacing
# differs slightly from today's TIFF display settings; do not recalculate raw Z.
PAVAC_ROW = dict(
    file="t004.tif", name="SPIMA_t004_cell_001", cellType="Cell type 1",
    z="117.185891", y="104.821678", x="241.471771", aRadius="12.649567",
    bRadius="18.252306", cRadius="17.928492", displayZ="29.386616",
    displayCRadius="4.495914", theta_x="0", theta_y="0", theta_z="0",
    voxel_size_x="0.163000", voxel_size_y="0.163000", voxel_size_z="0.650000",
)


class AnnotationCoordinateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "gt.csv"
        self.volumes = [Path("SPIMA_t004.tif")]

    def load(self, row, scale=4.0):
        with self.path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return result_cells_from_csv_for_sequence(self.path, self.volumes, scale)[0][1]

    def rewrite(self, cell, row, scale=4.0):
        editor = SimpleNamespace(
            z_display_scale=lambda: scale,
            volume_paths=self.volumes,
            _format_gallery_csv_number=InitialStateBuilder._format_gallery_csv_number,
            _updated_gallery_lineage_fields=lambda cell, row, fields: row,
        )
        return InitialStateBuilder._updated_gallery_source_row(editor, cell, row, list(row))

    def test_pavac_review_prefers_raw_display_z_and_radius(self):
        for scale in (1.0, 4.0, 7.0):
            with self.subTest(scale=scale):
                cell = self.load(PAVAC_ROW, scale)
                self.assertEqual(cell.z, 29.386616)
                self.assertEqual(cell.c, 4.495914)
                self.assertEqual(cell.x, 241.471771)
                self.assertEqual(cell.y, 104.821678)

    def test_review_edits_save_both_units_with_original_calibration(self):
        cell = self.load(PAVAC_ROW)
        cell.z, cell.c = 31.25, 5.25
        updated = self.rewrite(cell, PAVAC_ROW)
        self.assertAlmostEqual(float(updated["z"]), 31.25 * .65 / .163, places=5)
        self.assertAlmostEqual(float(updated["cRadius"]), 5.25 * .65 / .163, places=5)
        self.assertEqual(float(updated["displayZ"]), 31.25)
        self.assertEqual(float(updated["displayCRadius"]), 5.25)
        self.assertEqual(updated["voxel_size_x"], "0.163000")
        restored = self.load(updated, scale=7.0)
        self.assertEqual((restored.z, restored.c), (31.25, 5.25))

    def test_explicit_raw_columns_win_even_with_physical_radii(self):
        for alias in ("displayZ", "rawZ", "voxelZ", "z_raw", "z_raw_slice", "z_slice"):
            with self.subTest(alias=alias):
                row = dict(file="t004.tif", x="1", y="2", z="84",
                           majorRadius="12", minorRadius="14", **{alias: "12"})
                self.assertEqual(self.load(row, 7.0).z, 12.0)

    def test_raw_only_aliases_do_not_require_bare_z(self):
        for alias in ("rawZ", "voxelZ", "z_raw"):
            row = dict(file="t004.tif", x="1", y="2", **{alias: "12"})
            self.assertEqual(self.load(row).z, 12.0)

    def test_raw_and_scaled_aliases_roundtrip_together(self):
        row = dict(file="t004.tif", centroid_x="1", centroid_y="2",
                   z_raw="12", z_interp="84")
        cell = self.load(row, 7.0)
        cell.x, cell.y, cell.z = 5.0, 6.0, 15.0
        updated = self.rewrite(cell, row, 7.0)
        self.assertEqual(float(updated["z_raw"]), 15.0)
        self.assertEqual(float(updated["z_interp"]), 105.0)
        restored = self.load(updated, 7.0)
        self.assertEqual((restored.x, restored.y, restored.z), (5.0, 6.0, 15.0))

    def test_physical_output_still_divides_once_and_keeps_rotation(self):
        row = dict(file="t004.tif", x="1", y="2", z="84",
                   majorRadius="12", minorRadius="14", theta_y="0.7")
        cell = self.load(row, 7.0)
        self.assertEqual((cell.z, cell.c, cell.theta_y), (12.0, 2.0, .7))
        restored = self.load(self.rewrite(cell, row, 7.0), 7.0)
        self.assertEqual((restored.z, restored.c, restored.theta_y), (12.0, 2.0, .7))

    def test_scaled_only_with_saved_calibration(self):
        row = dict(file="t004.tif", x="1", y="2", z_interp="84",
                   voxel_size_x="1", voxel_size_y="1", voxel_size_z="7")
        self.assertEqual(self.load(row, 4.0).z, 12.0)

    def test_frame_and_cell_name_aliases_are_saved(self):
        row = dict(frame="4", label_id="old", centroid_x="1", centroid_y="2", z_raw="3")
        cell = self.load(row)
        cell.frame, cell.name = 5, "new"
        updated = self.rewrite(cell, row)
        self.assertEqual(float(updated["frame"]), 5)
        self.assertEqual(updated["label_id"], "new")

    def test_empty_raw_field_falls_back_to_physical_z(self):
        row = dict(file="t004.tif", x="1", y="2", z="84", displayZ="",
                   majorRadius="12", minorRadius="14")
        self.assertEqual(self.load(row, 7.0).z, 12.0)

    def test_blank_alias_uses_next_populated_raw_or_scaled_column(self):
        row = dict(file="t004.tif", x="1", y="2", z="84", displayZ="", rawZ="12")
        self.assertEqual(self.load(row, 7.0).z, 12.0)
        row = dict(file="t004.tif", x="1", y="2", displayZ="", z_interp="84")
        self.assertEqual(self.load(row, 7.0).z, 12.0)

    def test_blank_review_radius_uses_scaled_radius_and_saved_calibration(self):
        row = dict(PAVAC_ROW, displayCRadius="")
        self.assertAlmostEqual(self.load(row).c, 4.495914, places=5)

    def test_explicit_raw_z_without_review_radius_does_not_rescale_radius(self):
        row = dict(file="t004.tif", x="1", y="2", z="84", displayZ="12",
                   aRadius="4", bRadius="3", cRadius="2")
        cell = self.load(row, 7.0)
        restored = self.load(self.rewrite(cell, row, 7.0), 7.0)
        self.assertEqual((restored.z, restored.c), (12.0, 2.0))

    def test_choose_annotations_uses_correct_coordinates(self):
        self.load(PAVAC_ROW)
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        settings = QtCore.QSettings(str(Path(self.temp.name) / "ui.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings)
        try:
            editor.volume_paths = self.volumes
            editor.volume = np.zeros((50, 328, 500), dtype=np.uint16)
            editor._sequence_shape = editor.volume.shape
            editor.voxel_x.setValue(.1625)
            editor.voxel_y.setValue(.1625)
            editor.voxel_z.setValue(.65)
            with patch("celluniverse_napari_app.editor.initial_state_tool.choose_open_files", return_value=[str(self.path)]), patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
                editor.choose_annotation_source()
            warning.assert_not_called()
            self.assertEqual(len(editor.cells), 1)
            self.assertEqual(editor.cells[0].z, 29.386616)
            self.assertEqual(editor.cells[0].c, 4.495914)
            self.assertFalse(editor._manual_cell_edits_pending)
        finally:
            editor._close_approved = True
            editor.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
