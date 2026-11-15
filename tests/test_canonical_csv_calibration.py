"""Canonical CSVs retain the exact calibration used to express each shape."""

import json
import unittest

import numpy as np

from test_ellipsoid_calibration import raw_tensor
import test_synced_lineage_save as fixtures
from celluniverse_napari_app.editor.initial_state_tool import (
    _csv_row_z_scale, result_cells_from_csv_for_sequence,
)


def geometry(cell):
    return tuple(getattr(cell, field) for field in
                 ("x", "y", "z", "a", "b", "c", "theta_x", "theta_y", "theta_z"))


class CanonicalCsvCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.SyncedLineageSaveTests.setUpClass()

    def setUp(self):
        self.fixture = fixtures.SyncedLineageSaveTests()
        self.fixture.setUp()

    def tearDown(self):
        self.fixture.tearDown()

    def test_integer_review_coordinates_preserve_rotated_shape_exactly(self):
        case = self.fixture
        row = dict(file="t001.tif", name="rotated", x="54", y="23", z="16",
                   aRadius="8", bRadius="6", cRadius="4",
                   theta_x="0.3", theta_y="0.4", theta_z="0.7")
        source = case.write("raw.csv", [row])
        original = source.read_bytes()
        case.editor.load_gallery_result_cells_csv(source)
        expected = geometry(case.editor._sequence_editable_cells_by_index[0][0])
        target = case.root / "canonical.csv"
        case.editor.export_merged_lineage_csv(target, adopt=False)
        fields, rows = case.read(target)
        saved = rows[0]
        self.assertEqual([saved[key] for key in ("z", "displayZ", "cRadius", "displayCRadius")],
                         ["112", "16", "28", "4"])
        self.assertEqual(saved["annotationZScale"], "7")
        self.assertIn("annotationZScale", json.loads(saved["annotationGeometrySchema"]))
        self.assertFalse(any("voxel" in field.casefold() for field in fields))
        restored = result_cells_from_csv_for_sequence(target, case.editor.volume_paths, 7)[0][1]
        np.testing.assert_array_equal(geometry(restored), expected)
        self.assertEqual(source.read_bytes(), original)

    def test_mixed_rows_keep_source_calibration_and_unmatched_metadata(self):
        case = self.fixture
        known = dict(file="t001.tif", name="known", x="4", y="5", z="16",
                     aRadius="8", bRadius="6", cRadius="4",
                     theta_x="0.3", theta_y="0.4", theta_z="0.7",
                     voxel_size_x="0.163000", voxel_size_y="0.163000", voxel_size_z="0.650000")
        raw = dict(file="t002.tif", name="raw", x="4", y="5", z="16",
                   aRadius="8", bRadius="6", cRadius="4",
                   theta_x="0.3", theta_y="0.4", theta_z="0.7")
        unmatched = dict(raw, file="t009.tif", name="unmatched", customNote="original values")
        sources = [case.write("known.csv", [known]), case.write("raw.csv", [raw, unmatched])]
        originals = [source.read_bytes() for source in sources]
        case.editor.load_gallery_result_cells_csv(sources)
        expected = {frame: raw_tensor((cell.a, cell.b, cell.c),
                                     (cell.theta_x, cell.theta_y, cell.theta_z), 7)
                    for frame, cell in case.editor._gallery_result_cells}
        target = case.root / "mixed.csv"
        case.editor.export_merged_lineage_csv(target, adopt=False)
        _, rows = case.read(target)
        known_saved = next(row for row in rows if row["name"] == "known")
        raw_saved = next(row for row in rows if row["name"] == "raw")
        untouched = next(row for row in rows if row["name"] == "unmatched")
        self.assertEqual(float(known_saved["annotationZScale"]), .65 / .163)
        self.assertEqual(_csv_row_z_scale(known_saved, 7), .65 / .163)
        self.assertEqual(raw_saved["annotationZScale"], "7")
        for key in ("voxel_size_x", "voxel_size_y", "voxel_size_z"):
            self.assertEqual(known_saved[key], known[key])
            self.assertEqual(raw_saved[key], "")
        for key, value in unmatched.items():
            self.assertEqual(untouched[key], value)
        self.assertEqual(untouched["annotationZScale"], "")
        self.assertNotIn("annotationZScale", json.loads(untouched["annotationGeometrySchema"]))
        for frame, cell in result_cells_from_csv_for_sequence(target, case.editor.volume_paths, 7):
            np.testing.assert_allclose(raw_tensor((cell.a, cell.b, cell.c),
                (cell.theta_x, cell.theta_y, cell.theta_z), 7), expected[frame], rtol=2e-7, atol=2e-6)
        self.assertEqual([source.read_bytes() for source in sources], originals)


if __name__ == "__main__":
    unittest.main()
