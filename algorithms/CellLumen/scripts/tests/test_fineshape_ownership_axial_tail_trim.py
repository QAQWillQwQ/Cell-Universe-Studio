#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


TOOLS = (
    Path(__file__).resolve().parents[2]
    / "config/A549 lung cancer/cell_illuminate_Tuning/tools"
)
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as fine_shape  # noqa: E402


def _tail_volume() -> np.ndarray:
    labels = np.zeros((5, 9, 9), dtype=np.uint16)
    labels[0, 4, 4] = 1
    labels[1, 3:6, 3:6] = 1
    labels[2, 2:7, 2:7] = 1
    labels[3, 3:6, 3:6] = 1
    labels[4, 4, 4] = 1
    return labels


class OwnershipAxialTailTrimTests(unittest.TestCase):
    def test_default_off_is_exact_and_does_not_add_audit_fields(self) -> None:
        labels = _tail_volume()
        body = labels.copy()
        expected_labels = labels.copy()
        expected_body = body.copy()
        rows = [{"label_id": 1, "owned_voxels": int(np.count_nonzero(labels))}]
        expected_rows = [dict(rows[0])]

        trimmed = fine_shape.trim_ownership_axial_tails(
            labels,
            body,
            rows,
            False,
        )

        self.assertEqual(trimmed, 0)
        np.testing.assert_array_equal(labels, expected_labels)
        np.testing.assert_array_equal(body, expected_body)
        self.assertEqual(rows, expected_rows)

    def test_otsu_profile_removes_tails_but_keeps_instance_peak(self) -> None:
        labels = _tail_volume()
        body = labels.copy()
        original_voxels = int(np.count_nonzero(labels))
        rows = [{"label_id": 1, "owned_voxels": original_voxels}]

        trimmed = fine_shape.trim_ownership_axial_tails(
            labels,
            body,
            rows,
            True,
        )

        self.assertGreater(trimmed, 0)
        self.assertEqual(np.count_nonzero(labels[0]), 0)
        self.assertEqual(np.count_nonzero(labels[4]), 0)
        self.assertGreater(np.count_nonzero(labels[2]), 0)
        self.assertIn(1, np.unique(labels))
        np.testing.assert_array_equal(labels, body)
        self.assertEqual(rows[0]["ownership_axial_tail_trim_used"], 1)
        self.assertEqual(rows[0]["ownership_axial_tail_trim_original_slices"], 5)
        self.assertEqual(rows[0]["ownership_axial_tail_trim_kept_slices"], 3)
        self.assertEqual(rows[0]["ownership_axial_tail_trimmed_voxels"], trimmed)
        self.assertEqual(rows[0]["owned_voxels"], original_voxels - trimmed)

    def test_enabled_trim_rejects_shape_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "same shape"):
            fine_shape.trim_ownership_axial_tails(
                np.zeros((2, 3, 4), dtype=np.uint16),
                np.zeros((2, 3, 5), dtype=np.uint16),
                [],
                True,
            )


if __name__ == "__main__":
    unittest.main()
