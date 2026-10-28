from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from celluniverse_napari_app.algorithms.output_calibration import (
    record_reconciled_calibration, verified_reconciled_scale,
)


class ReconciledCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "native.csv"
        self.output = self.root / "fine_shape" / "reconciled_cells.csv"
        self.output.parent.mkdir()
        self.raw = self.root / "t026.tif"
        self.raw.write_bytes(b"original TIFF content")
        self.rows = [dict(file="t026.tif", name=f"cell{i}", x=str(10+i), y="20", z="3",
                          majorRadius="18", bRadius="12", minorRadius="7",
                          theta_x="0.3", theta_y="0.4", theta_z="0.5") for i in range(2)]
        self.write_csv(self.source, self.rows)
        self.write_csv(self.output, self.rows[1:])
        self.summary(7)

    def write_csv(self, path, rows):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def summary(self, scale, raw=None):
        with (self.output.parent / "summary.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerows([["key", "value"], ["source", str(raw or self.raw)], ["model_z_scale", scale]])

    def record(self):
        return record_reconciled_calibration(self.source, self.output, 7, self.raw)

    def verify(self):
        return verified_reconciled_scale(self.output, self.source, 7, self.raw)

    def test_unchanged_rotated_subset_inherits_native_units(self):
        self.record()
        self.assertEqual(self.verify(), 7)

    def test_center_axes_rotation_or_identity_change_cannot_inherit_units(self):
        for field in ("x", "y", "z", "majorRadius", "bRadius", "minorRadius", "theta_x", "theta_y", "theta_z", "name"):
            with self.subTest(field=field):
                changed = dict(self.rows[1], **{field: "999"})
                self.write_csv(self.output, [changed])
                with self.assertRaisesRegex(ValueError, "changed or duplicated"):
                    self.record()

    def test_duplicate_output_cannot_reuse_single_source_row(self):
        self.write_csv(self.output, [self.rows[1], self.rows[1]])
        with self.assertRaisesRegex(ValueError, "changed or duplicated"):
            self.record()

    def test_wrong_old_topology_scale_is_rejected(self):
        self.summary(4)
        with self.assertRaisesRegex(ValueError, "require 7"):
            self.record()

    def test_wrong_tiff_is_rejected(self):
        self.summary(7, self.root / "another.tif")
        with self.assertRaisesRegex(ValueError, "another TIFF"):
            self.record()

    def test_source_output_and_summary_hashes_are_bound(self):
        for path in (self.source, self.output, self.output.parent / "summary.csv"):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                self.record()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "no longer matches"):
                    self.verify()
                path.write_bytes(original)

    def test_missing_receipt_cannot_be_recreated_during_import(self):
        with self.assertRaises(FileNotFoundError):
            self.verify()

    def test_replaced_tiff_content_at_same_path_cannot_reuse_receipt(self):
        native_raw_hash = hashlib.sha256(self.raw.read_bytes()).hexdigest()
        receipt = self.record()
        self.assertEqual(json.loads(receipt.read_text())["raw_sha256"], native_raw_hash)
        self.raw.write_bytes(b"different TIFF content")
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            self.verify()
        # Even a new sidecar cannot certify a TIFF changed since native input.
        with self.assertRaisesRegex(ValueError, "native run receipt"):
            record_reconciled_calibration(self.source, self.output, 7, self.raw,
                                          expected_raw_sha256=native_raw_hash)


if __name__ == "__main__":
    unittest.main()
