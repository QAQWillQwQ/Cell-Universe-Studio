#!/usr/bin/env python3
"""Focused tests for the evaluator-only MDA231 center audit."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from validate_mda231_centers import (  # noqa: E402
    _largest_component_centroid,
    _parse_int_list,
    analyze_frame,
    tra_centers_from_labels,
)


class Mda231CenterEvaluatorTest(unittest.TestCase):
    def test_largest_component_ignores_disconnected_label_island(self) -> None:
        mask = np.zeros((2, 12, 20), dtype=bool)
        mask[0, 1:4, 1:5] = True
        mask[0, 10, 19] = True

        centroid, size, components = _largest_component_centroid(mask)

        np.testing.assert_allclose(centroid, (0.0, 2.0, 2.5))
        self.assertEqual(size, 12)
        self.assertEqual(components, 2)

    def test_read_tra_centers_reports_both_centroid_interpretations(self) -> None:
        volume = np.zeros((2, 12, 20), dtype=np.uint16)
        volume[0, 1:4, 1:5] = 13
        volume[0, 10:12, 18:20] = 13
        arithmetic = tra_centers_from_labels(volume, "arithmetic")[0]
        largest = tra_centers_from_labels(volume, "largest-component")[0]

        self.assertNotAlmostEqual(float(arithmetic["x"]), float(largest["x"]))
        self.assertEqual(largest["x"], 2.5)
        self.assertEqual(largest["y"], 2.0)
        self.assertEqual(largest["component_count"], 2)
        self.assertEqual(largest["largest_component_voxels"], 12)

    def test_frame_audit_can_remove_false_miss_from_disconnected_island(self) -> None:
        volume = np.zeros((2, 12, 20), dtype=np.uint16)
        volume[0, 1:4, 1:5] = 13
        volume[0, 10:12, 18:20] = 13
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tra_path = root / "unused_input_path.tif"
            detection_path = root / "cells.csv"
            with detection_path.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "name", "x", "y", "z", "majorRadius", "bRadius", "minorRadius"
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "name": "cell",
                        "x": 2.5,
                        "y": 2.0,
                        "z": 0.0,
                        "majorRadius": 1,
                        "bRadius": 1,
                        "minorRadius": 1,
                    }
                )

            with patch(
                "validate_mda231_centers.read_tiff_volume",
                return_value=volume,
            ):
                arithmetic = analyze_frame(
                    0, tra_path, detection_path, "arithmetic", 1.0, 1.0, 1.0
                )
                largest = analyze_frame(
                    0,
                    tra_path,
                    detection_path,
                    "largest-component",
                    1.0,
                    1.0,
                    1.0,
                )

        self.assertEqual(arithmetic.missing, 1)
        self.assertEqual(largest.missing, 0)

    def test_frame_range_parser_preserves_order_and_deduplicates(self) -> None:
        self.assertEqual(_parse_int_list("0-2,2,5"), (0, 1, 2, 5))


if __name__ == "__main__":
    unittest.main()
