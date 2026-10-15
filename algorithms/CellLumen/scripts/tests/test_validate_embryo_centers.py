#!/usr/bin/env python3
"""Focused regression tests for the offline embryo center evaluator."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from validate_embryo_centers import (  # noqa: E402
    DEFAULT_GT,
    match_centers,
    point_distance,
    read_gt,
)


def point(name: str, x: float, y: float = 0.0, z: float = 0.0) -> dict[str, object]:
    return {"name": name, "x": x, "y": y, "z": z}


class EmbryoCenterEvaluatorTest(unittest.TestCase):
    def test_read_gt_uses_raw_z_instead_of_interpolated_z(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "gt.csv"
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "frame",
                        "label_id",
                        "parent_label",
                        "x",
                        "y",
                        "z_raw",
                        "z_interp",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "frame": 3,
                        "label_id": 9,
                        "parent_label": 0,
                        "x": 11,
                        "y": 12,
                        "z_raw": 13,
                        "z_interp": 91,
                    }
                )

            rows = read_gt(csv_path, frame=3)

        self.assertEqual(rows[0]["z"], 13.0)
        self.assertEqual(rows[0]["z_raw"], 13.0)
        self.assertEqual(rows[0]["z_interp"], 91.0)

    def test_matching_applies_z_scale_once(self) -> None:
        pred = [point("p0", 0.0, z=10.0)]
        gt = [{"label": "g0", "x": 0.0, "y": 0.0, "z": 12.0}]

        self.assertAlmostEqual(point_distance(pred[0], gt[0], z_scale=7.0), 14.0)
        self.assertEqual(match_centers(pred, gt, threshold=13.99, z_scale=7.0)[2], 0)
        self.assertEqual(match_centers(pred, gt, threshold=14.0, z_scale=7.0)[2], 1)

    def test_matching_maximizes_count_before_distance(self) -> None:
        # p0 can reach both GT points while p1 can only reach g0.  Taking the
        # locally closest p0->g0 edge would lose one cell, so the global matcher
        # must instead use p0->g1 and p1->g0.
        pred = [point("p0", 0.9), point("p1", 0.0)]
        gt = [
            {"label": "g0", "x": 0.0, "y": 0.0, "z": 0.0},
            {"label": "g1", "x": 2.0, "y": 0.0, "z": 0.0},
        ]

        pair_pred, pair_gt, matched = match_centers(
            pred,
            gt,
            threshold=1.2,
            z_scale=1.0,
        )

        self.assertEqual(matched, 2)
        self.assertEqual(pair_pred, [1, 0])
        self.assertEqual(pair_gt, [1, 0])

    def test_matching_minimizes_total_distance_and_is_deterministic(self) -> None:
        pred = [point("p0", 0.0), point("p1", 2.0)]
        gt = [
            {"label": "g0", "x": 0.1, "y": 0.0, "z": 0.0},
            {"label": "g1", "x": 1.0, "y": 0.0, "z": 0.0},
        ]

        results = [match_centers(pred, gt, threshold=3.0, z_scale=1.0) for _ in range(5)]

        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(results[0], ([0, 1], [0, 1], 2))

    def test_default_gt_points_to_current_fixed_ground_truth(self) -> None:
        self.assertEqual(DEFAULT_GT.name, "embryo_FixedGroundTruth.csv")
        self.assertIn("initial.csv_C.elegan", DEFAULT_GT.parts)
        self.assertTrue(DEFAULT_GT.is_file())


if __name__ == "__main__":
    unittest.main()
