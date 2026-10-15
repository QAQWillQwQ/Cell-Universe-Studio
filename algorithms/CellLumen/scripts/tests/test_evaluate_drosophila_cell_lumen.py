from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "Drosophila embryo"
    / "Drosophila_Melanogaster_tuning"
    / "evaluate_drosophila_cell_lumen.py"
)
SPEC = importlib.util.spec_from_file_location("evaluate_drosophila_cell_lumen", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class DrosophilaSparseTraEvaluatorTests(unittest.TestCase):
    def test_maximum_matching_recovers_greedy_trap(self) -> None:
        gt = [
            {"label": 1, "x": 0.0, "y": 0.0, "z": 0.0},
            {"label": 2, "x": 2.0, "y": 0.0, "z": 0.0},
        ]
        detections = [
            {"name": "shared", "x": 1.0, "y": 0.0, "z": 0.0},
            {"name": "only_for_first", "x": -1.0, "y": 0.0, "z": 0.0},
        ]

        matches, _ = MODULE.maximum_cardinality_match(
            gt, detections, z_scale=5.0, threshold=1.1
        )

        self.assertEqual(len(matches), 2)
        self.assertEqual({match[1]["label"] for match in matches}, {1, 2})

    def test_scaled_z_distance_is_used_for_acceptance(self) -> None:
        gt = [{"label": 1, "x": 0.0, "y": 0.0, "z": 0.0}]
        detections = [{"name": "z_offset", "x": 0.0, "y": 0.0, "z": 3.0}]

        matches_12, nearest = MODULE.maximum_cardinality_match(
            gt, detections, z_scale=5.0, threshold=12.0
        )
        matches_16, _ = MODULE.maximum_cardinality_match(
            gt, detections, z_scale=5.0, threshold=16.0
        )

        self.assertEqual(nearest, [15.0])
        self.assertEqual(matches_12, [])
        self.assertEqual(len(matches_16), 1)


if __name__ == "__main__":
    unittest.main()
