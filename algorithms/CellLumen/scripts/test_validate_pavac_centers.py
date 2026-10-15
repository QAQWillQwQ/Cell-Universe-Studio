#!/usr/bin/env python3
"""Focused tests for Pavac post-run center matching objectives."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_pavac_centers import center_distance, match_centers


def point(name: str, x: float, y: float) -> dict[str, object]:
    return {"name": name, "x": x, "y": y, "z": 0.0}


class MatchCentersTest(unittest.TestCase):
    def test_min_distance_breaks_maximum_cardinality_tie_deterministically(self) -> None:
        # The historical Hopcroft-Karp traversal first takes D0->M0 and then
        # D1->M1. Both full matchings have cardinality two, but swapping the
        # partners reduces total Euclidean distance from 3.282... to 2.1.
        detections = [point("D0", 0.0, 0.0), point("D1", 1.1, 0.0)]
        manual = [point("M0", 1.0, 0.0), point("M1", 0.0, 2.0)]

        legacy_detection_match, legacy_manual_match = match_centers(
            detections,
            manual,
            threshold=3.0,
            z_scale=1.0,
            dense_fraction=0.0,
            matching_objective="max-cardinality",
        )
        self.assertEqual(legacy_detection_match, [0, 1])
        self.assertEqual(legacy_manual_match, [0, 1])
        self.assertEqual(
            match_centers(
                detections,
                manual,
                threshold=3.0,
                z_scale=1.0,
                dense_fraction=0.0,
            ),
            (legacy_detection_match, legacy_manual_match),
        )

        expected_detection_match = [1, 0]
        expected_manual_match = [1, 0]
        for _ in range(20):
            detection_match, manual_match = match_centers(
                detections,
                manual,
                threshold=3.0,
                z_scale=1.0,
                dense_fraction=0.0,
                matching_objective="max-cardinality-min-distance",
            )
            self.assertEqual(detection_match, expected_detection_match)
            self.assertEqual(manual_match, expected_manual_match)

        legacy_cost = sum(
            center_distance(detections[index], manual[partner], 1.0)
            for index, partner in enumerate(legacy_detection_match)
        )
        minimum_cost = sum(
            center_distance(detections[index], manual[partner], 1.0)
            for index, partner in enumerate(expected_detection_match)
        )
        self.assertLess(minimum_cost, legacy_cost)


if __name__ == "__main__":
    unittest.main()
