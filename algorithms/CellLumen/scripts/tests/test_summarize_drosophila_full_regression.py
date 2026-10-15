from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from summarize_drosophila_full_regression import (  # noqa: E402
    evaluation_summary,
    runtime_summary,
)


class DrosophilaFullRegressionSummaryTests(unittest.TestCase):
    def test_runtime_and_sparse_tra_aggregate_keep_semantics_separate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            frame_dir = run / "seq01" / "frame000"
            frame_dir.mkdir(parents=True)
            log = frame_dir / "run.log"
            log.write_text(
                "[CellLumen Candidate] method=seeded_watershed cells=3 "
                "near_pairs=2 tiny_fragments=1 score=0\n"
            )
            (run / "runtime_input_manifest.json").write_text(
                json.dumps(
                    {
                        "job_count": 1,
                        "sequences": ["01"],
                        "binary": {"sha256": "binary"},
                        "config_entry": "candidate.yaml",
                        "config_closure": [{"sha256": "config"}],
                        "raw_inputs": [{"sha256": "raw"}],
                    }
                )
            )
            (frame_dir / "runtime_result.json").write_text(
                json.dumps(
                    {
                        "sequence": "01",
                        "frame": 0,
                        "complete": True,
                        "detected_count": 3,
                        "elapsed_seconds": 4.0,
                        "log_path": str(log),
                    }
                )
            )

            evaluation = root / "evaluation"
            evaluation.mkdir()
            fieldnames = [
                "sequence",
                "frame",
                "threshold_scaled_px",
                "gt_count",
                "detected_count",
                "matched_gt",
                "unmatched_gt",
                "detections_unmatched_to_sparse_tra",
            ]
            with (evaluation / "evaluation_frame_summary.csv").open(
                "w", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(
                    {
                        "sequence": "01",
                        "frame": 0,
                        "threshold_scaled_px": 21,
                        "gt_count": 2,
                        "detected_count": 3,
                        "matched_gt": 2,
                        "unmatched_gt": 0,
                        "detections_unmatched_to_sparse_tra": 1,
                    }
                )
            (evaluation / "evaluation_manifest.json").write_text(
                json.dumps(
                    {
                        "gt_scope_warning": "sparse subset",
                        "gt_sources": {"frame": {}},
                        "gt_lineage_sources": {"sequence": {}},
                    }
                )
            )

            runtime = runtime_summary(run)
            accepted = evaluation_summary(evaluation)["aggregate"]["all@21"]

            self.assertTrue(runtime["all_runtime_complete"])
            self.assertEqual(runtime["candidate_near_pairs_total"], 2)
            self.assertEqual(accepted["miss"], 0)
            self.assertEqual(accepted["detections_unmatched_to_sparse_tra"], 1)


if __name__ == "__main__":
    unittest.main()
