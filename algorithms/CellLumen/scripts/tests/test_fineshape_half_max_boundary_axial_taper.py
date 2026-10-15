"""Focused tests for the opt-in CE V5 boundary and cap shaping switches.

Both switches must be inert when off, so every test that checks new behavior
has a paired assertion that the default path is untouched.
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import numpy as np

TOOLS = (
    Path(__file__).resolve().parents[3]
    / "C++/config/A549 lung cancer/cell_illuminate_Tuning/tools"
)
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as fine_shape  # noqa: E402


class HalfMaxThresholdTest(unittest.TestCase):
    def test_half_point_between_measured_core_and_halo(self) -> None:
        intensity = np.zeros((1, 4, 4), dtype=np.float32)
        body = np.zeros((1, 4, 4), dtype=bool)
        halo = np.zeros((1, 4, 4), dtype=bool)
        body[0, 1:3, 1:3] = True
        halo[0, 0, :] = True
        intensity[body] = 100.0
        intensity[halo] = 20.0
        level = fine_shape.core_halo_half_max_threshold(
            intensity, body, halo, 50.0, 25.0, 0.5
        )
        self.assertAlmostEqual(level, 60.0)

    def test_candidate_not_brighter_than_halo_refuses_to_widen(self) -> None:
        intensity = np.full((1, 4, 4), 10.0, dtype=np.float32)
        body = np.zeros((1, 4, 4), dtype=bool)
        halo = np.zeros((1, 4, 4), dtype=bool)
        body[0, 1, 1] = True
        halo[0, 3, 3] = True
        intensity[halo] = 50.0
        level = fine_shape.core_halo_half_max_threshold(
            intensity, body, halo, 50.0, 25.0, 0.5
        )
        self.assertTrue(np.isnan(level))


class AxialTaperTest(unittest.TestCase):
    def build(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
        labels = np.zeros((3, 5, 5), dtype=np.int32)
        labels[:, 1:4, 1:4] = 1
        # The middle slice must be the widest one, because the taper measures
        # the edge level there and never modifies it.
        labels[1, 0, 1:4] = 1
        smoothed = np.full((3, 5, 5), 100.0, dtype=np.float32)
        # The two end slices carry a dim rim that a real cap would not contain.
        smoothed[0, 1, 1:4] = 10.0
        smoothed[2, 3, 1:4] = 10.0
        rows = [{
            "label_id": 1,
            "owned_voxels": int(np.count_nonzero(labels)),
            "candidate_raw_intensity_completion_threshold": "50",
        }]
        return labels, labels.copy(), smoothed, rows

    def test_disabled_switch_leaves_every_voxel(self) -> None:
        labels, body, smoothed, rows = self.build()
        original = labels.copy()
        removed = fine_shape.taper_ownership_axial_caps(
            labels, body, rows, smoothed, False
        )
        self.assertEqual(removed, 0)
        self.assertTrue(np.array_equal(labels, original))

    def test_end_slices_lose_dim_rim_and_peak_slice_survives(self) -> None:
        labels, body, smoothed, rows = self.build()
        removed = fine_shape.taper_ownership_axial_caps(
            labels, body, rows, smoothed, True
        )
        self.assertEqual(removed, 6)
        self.assertEqual(int(np.count_nonzero(labels[1] == 1)), 12)
        self.assertEqual(int(np.count_nonzero(labels[0] == 1)), 6)
        self.assertEqual(int(np.count_nonzero(labels[2] == 1)), 6)
        self.assertEqual(int(rows[0]["owned_voxels"]), 24)


class CoreQualityGateTest(unittest.TestCase):
    def make_proposal(self, brightness: float) -> types.SimpleNamespace:
        union = np.ones((1, 2, 2), dtype=bool)
        return types.SimpleNamespace(
            union=union,
            segmentation_roi=fine_shape.Roi(0, 1, 0, 2, 0, 2),
            brightness=brightness,
        )

    def test_dim_class_is_separated_from_bright_class(self) -> None:
        values = (90.0, 92.0, 95.0, 98.0, 100.0, 8.0, 10.0, 12.0)
        contrast = np.zeros((1, 2, 2 * len(values)), dtype=np.float32)
        proposals = []
        for index, value in enumerate(values):
            contrast[0, :, index * 2:index * 2 + 2] = value
            proposals.append(
                types.SimpleNamespace(
                    union=np.ones((1, 2, 2), dtype=bool),
                    segmentation_roi=fine_shape.Roi(0, 1, 0, 2, index * 2, index * 2 + 2),
                )
            )
        allowed, threshold = fine_shape.frame_core_quality_gate(proposals, contrast, 75.0)
        self.assertTrue(bool(allowed[:5].all()))
        self.assertFalse(bool(allowed[5:].any()))
        self.assertGreater(threshold, 12.0)
        self.assertLess(threshold, 90.0)

    def test_too_few_candidates_keeps_legacy_behavior(self) -> None:
        contrast = np.ones((1, 2, 2), dtype=np.float32)
        proposals = [
            types.SimpleNamespace(
                union=np.ones((1, 2, 2), dtype=bool),
                segmentation_roi=fine_shape.Roi(0, 1, 0, 2, 0, 2),
            )
        ]
        allowed, threshold = fine_shape.frame_core_quality_gate(proposals, contrast, 75.0)
        self.assertTrue(bool(allowed.all()))
        self.assertEqual(threshold, 0.0)


if __name__ == "__main__":
    unittest.main()
