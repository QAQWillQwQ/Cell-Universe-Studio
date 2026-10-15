#!/usr/bin/env python3
"""Focused tests for the combined original-data center evaluator."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from validate_original_centers import analyze, read_combined_ground_truth  # noqa: E402


class OriginalCenterEvaluatorTest(unittest.TestCase):
    def test_combined_gt_converts_scaled_z_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            gt_path = Path(temp_dir) / "gt.csv"
            with gt_path.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("file", "name", "x", "y", "z"),
                )
                writer.writeheader()
                writer.writerow(
                    {"file": "frame003.tif", "name": "g", "x": 1, "y": 2, "z": 21}
                )

            rows = read_combined_ground_truth(gt_path, z_scale=7.0)

        self.assertEqual(rows[3][0]["z"], 3.0)

    def test_analyze_requires_every_expected_detection_file(self) -> None:
        ground_truth = {
            1: [{"name": "g", "x": 1.0, "y": 2.0, "z": 3.0, "radii": (0, 0, 0)}]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            result = analyze(
                ground_truth,
                Path(temp_dir),
                "frame{frame:03d}.csv",
                threshold=1.0,
                z_scale=7.0,
                output_z_scale=4.0,
                expected_frames={1},
            )
        self.assertEqual(result, 2)

    def test_analyze_accepts_zero_missing_with_extras(self) -> None:
        ground_truth = {
            1: [{"name": "g", "x": 1.0, "y": 2.0, "z": 3.0, "radii": (0, 0, 0)}]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            detection_path = Path(temp_dir) / "frame001.csv"
            with detection_path.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "name",
                        "x",
                        "y",
                        "z",
                        "majorRadius",
                        "bRadius",
                        "minorRadius",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "name": "p0",
                        "x": 1,
                        "y": 2,
                        "z": 3,
                        "majorRadius": 1,
                        "bRadius": 1,
                        "minorRadius": 4,
                    }
                )
                writer.writerow(
                    {
                        "name": "extra",
                        "x": 100,
                        "y": 100,
                        "z": 3,
                        "majorRadius": 1,
                        "bRadius": 1,
                        "minorRadius": 4,
                    }
                )

            result = analyze(
                ground_truth,
                Path(temp_dir),
                "frame{frame:03d}.csv",
                threshold=1.0,
                z_scale=7.0,
                output_z_scale=4.0,
                expected_frames={1},
            )
        self.assertEqual(result, 0)


if __name__ == "__main__":
    unittest.main()
