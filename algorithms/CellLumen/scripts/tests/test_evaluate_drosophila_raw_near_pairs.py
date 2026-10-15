from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from evaluate_drosophila_raw_near_pairs import (  # noqa: E402
    geometric_near_pairs,
    raw_pair_evidence,
    trilinear_centerline_values,
)


def detection(name: str, x: float, y: float, z_scaled: float, major: float) -> dict:
    return {
        "name": name,
        "x": x,
        "y": y,
        "z_raw": z_scaled / 5.0,
        "z_scaled": z_scaled,
        "major_radius": major,
    }


class DrosophilaRawNearPairTests(unittest.TestCase):
    def test_geometry_matches_xy_and_z_detector_gates(self) -> None:
        cells = [
            detection("a", 10, 10, 20, 10),
            detection("xy_near", 15, 10, 20, 10),
            detection("xy_far", 16, 10, 20, 10),
            detection("z_far", 10, 10, 32, 10),
        ]

        pairs = {(left, right) for left, right, _, _ in geometric_near_pairs(cells)}

        self.assertIn((0, 1), pairs)
        self.assertNotIn((0, 2), pairs)
        self.assertNotIn((0, 3), pairs)

    def test_continuous_raw_bridge_scores_higher_than_dark_valley(self) -> None:
        left = detection("left", 4, 5, 5, 12)
        right = detection("right", 10, 5, 5, 12)
        connected = np.full((3, 12, 15), 10, dtype=np.uint16)
        connected[1, 3:8, 2:13] = 100
        disconnected = connected.copy()
        disconnected[:, 2:9, 6:9] = 10

        high = raw_pair_evidence(connected, left, right, 5.0, 10.0)
        low = raw_pair_evidence(disconnected, left, right, 5.0, 10.0)

        self.assertGreater(
            high["background_normalized_bridge_ratio"],
            low["background_normalized_bridge_ratio"],
        )
        self.assertGreater(high["background_normalized_bridge_ratio"], 0.8)
        self.assertLess(low["background_normalized_bridge_ratio"], 0.2)

    def test_true_trilinear_centerline_interpolates_xyz(self) -> None:
        volume = np.arange(8, dtype=np.uint16).reshape(2, 2, 2)
        center = detection("center", 0.5, 0.5, 2.5, 10)

        values = trilinear_centerline_values(volume, center, center)

        self.assertTrue(np.allclose(values, 3.5))

    def test_spatial_index_matches_float32_quadratic_reference(self) -> None:
        generator = np.random.default_rng(20260822)
        cells = [
            detection(
                str(index),
                float(generator.uniform(0, 100)),
                float(generator.uniform(0, 100)),
                float(generator.uniform(0, 60)),
                float(generator.uniform(5, 20)),
            )
            for index in range(80)
        ]
        indexed = {(left, right) for left, right, _, _ in geometric_near_pairs(cells)}
        reference = set()
        for left in range(len(cells)):
            for right in range(left + 1, len(cells)):
                threshold = max(
                    np.float32(4.0),
                    np.float32(0.55)
                    * min(
                        np.float32(cells[left]["major_radius"]),
                        np.float32(cells[right]["major_radius"]),
                    ),
                )
                dx = np.float32(cells[left]["x"]) - np.float32(cells[right]["x"])
                dy = np.float32(cells[left]["y"]) - np.float32(cells[right]["y"])
                dz = abs(
                    np.float32(cells[left]["z_scaled"])
                    - np.float32(cells[right]["z_scaled"])
                )
                if np.float32(dx * dx + dy * dy) <= np.float32(
                    threshold * threshold
                ) and dz <= max(np.float32(10.0), np.float32(2.0) * threshold):
                    reference.add((left, right))

        self.assertEqual(indexed, reference)


if __name__ == "__main__":
    unittest.main()
