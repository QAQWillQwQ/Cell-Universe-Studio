from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from evaluate_temporal_support_ledger import read_temporal_proposals  # noqa: E402


class TemporalSupportEvaluatorTests(unittest.TestCase):
    def test_fixed_evidence_tiers_do_not_read_gt_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "temporal.csv"
            fieldnames = [
                "component_id",
                "x",
                "y",
                "z_raw",
                "persistent_frame_count",
                "represented_frame_count",
            ]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(
                    {
                        "component_id": 0,
                        "x": 1,
                        "y": 2,
                        "z_raw": 3,
                        "persistent_frame_count": 3,
                        "represented_frame_count": 2,
                    }
                )
                writer.writerow(
                    {
                        "component_id": 1,
                        "x": 4,
                        "y": 5,
                        "z_raw": 6,
                        "persistent_frame_count": 4,
                        "represented_frame_count": 1,
                    }
                )
            self.assertEqual(read_temporal_proposals(path, "baseline"), [])
            self.assertEqual(len(read_temporal_proposals(path, "all")), 2)
            self.assertEqual(len(read_temporal_proposals(path, "neighbor_covered")), 1)
            self.assertEqual(len(read_temporal_proposals(path, "long_persistence")), 1)


if __name__ == "__main__":
    unittest.main()
