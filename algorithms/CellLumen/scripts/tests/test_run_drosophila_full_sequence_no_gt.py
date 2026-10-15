from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from run_drosophila_full_sequence_no_gt import (  # noqa: E402
    config_closure,
    controlled_environment,
    parse_csv_ints,
    parse_sequences,
    path_mentions_ground_truth,
    raw_jobs,
    reusable_result,
    runtime_log_protocol_violations,
    runtime_input_identity,
    sha256,
)


class DrosophilaNoGroundTruthRunnerTests(unittest.TestCase):
    def test_raw_jobs_use_explicit_raw_paths_and_ignore_gt_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "01" / "t000.tif"
            raw.parent.mkdir()
            raw.write_bytes(b"raw")
            poison = root / "01_GT" / "TRA" / "man_track000.tif"
            poison.parent.mkdir(parents=True)
            poison.write_bytes(b"must not be read")

            jobs = raw_jobs(root, ["01"], [0])

            self.assertEqual([job["raw"] for job in jobs], [raw.resolve()])
            self.assertNotIn("_GT", str(jobs[0]["raw"]))
            self.assertNotIn("TRA", str(jobs[0]["raw"]))

    def test_sequence_parser_rejects_names_that_could_escape_raw_layout(self) -> None:
        self.assertEqual(parse_sequences("02,01,02"), ["01", "02"])
        for invalid in ("01_GT", "TRA", "../01", "1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_sequences(invalid)

    def test_ground_truth_names_are_rejected_in_any_path_component(self) -> None:
        for value in (
            "/data/01_GT/01/t000.tif",
            "/data/Drosophila_01_GT/01/t000.tif",
            "/data/GroundTruth/01/t000.tif",
            "/data/01/TRA/t000.tif",
        ):
            with self.subTest(value=value):
                self.assertTrue(path_mentions_ground_truth(Path(value)))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "Drosophila_01_GT"
            raw = root / "01" / "t000.tif"
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b"raw")
            with self.assertRaisesRegex(RuntimeError, "ground-truth dataset root"):
                raw_jobs(root, ["01"], [0])

    def test_config_closure_is_base_first_and_complete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.yaml"
            middle = root / "middle.yaml"
            entry = root / "entry.yaml"
            base.write_text("cellType: ellipsoid\n")
            middle.write_text("base_config: base.yaml\ncell_lumen:\n  x: 1\n")
            entry.write_text("base_config: middle.yaml\ncell_lumen:\n  y: 2\n")

            self.assertEqual(
                config_closure(entry),
                [base.resolve(), middle.resolve(), entry.resolve()],
            )

    def test_frame_range_parser_is_deterministic(self) -> None:
        self.assertEqual(parse_csv_ints("3,0-2,2"), [0, 1, 2, 3])

    def test_resume_identity_allows_worker_change_but_not_raw_change(self) -> None:
        first = {
            "prepared_at_utc": "first",
            "workers": 2,
            "binary": {"sha256": "binary"},
            "raw_inputs": [{"sha256": "raw-a"}],
        }
        resumed = {
            **first,
            "prepared_at_utc": "second",
            "workers": 1,
        }
        changed = {
            **resumed,
            "raw_inputs": [{"sha256": "raw-b"}],
        }

        self.assertEqual(runtime_input_identity(first), runtime_input_identity(resumed))
        self.assertNotEqual(runtime_input_identity(first), runtime_input_identity(changed))

    def test_environment_removes_all_inherited_celluniverse_overrides(self) -> None:
        environment = controlled_environment(
            {
                "PATH": "/bin",
                "CELLUNIVERSE_SEED": "unsafe",
                "CELLUNIVERSE_CELL_LUMEN_PERCENTILES": "1,2",
                "CELLUNIVERSE_FUTURE_OVERRIDE": "unsafe",
            }
        )

        self.assertEqual(environment["PATH"], "/bin")
        self.assertEqual(environment["CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF"], "1")
        self.assertNotIn("CELLUNIVERSE_SEED", environment)
        self.assertNotIn("CELLUNIVERSE_CELL_LUMEN_PERCENTILES", environment)
        self.assertNotIn("CELLUNIVERSE_FUTURE_OVERRIDE", environment)

    def test_resume_rejects_truncated_or_modified_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw.tif"
            csv_path = root / "frame000.csv"
            log_path = root / "run.log"
            raw.write_bytes(b"raw")
            csv_path.write_text("name,x,y,z,majorRadius,minorRadius\na,1,2,3,4,5\n")
            log_path.write_text("complete\n")
            previous = {
                "exit_code": 0,
                "complete": True,
                "raw_path": str(raw),
                "csv_path": str(csv_path),
                "log_path": str(log_path),
                "detected_count": 1,
                "input_identity_sha256": "identity",
                "prediction_csv_sha256": sha256(csv_path),
                "run_log_sha256": sha256(log_path),
                "protocol_violations": [],
            }
            job = {"raw": raw}

            self.assertTrue(
                reusable_result(
                    previous,
                    job=job,
                    csv_path=csv_path,
                    log_path=log_path,
                    input_identity_sha256="identity",
                )
            )
            csv_path.write_text("name,x,y,z,majorRadius,minorRadius\n")
            self.assertFalse(
                reusable_result(
                    previous,
                    job=job,
                    csv_path=csv_path,
                    log_path=log_path,
                    input_identity_sha256="identity",
                )
            )

    def test_runtime_log_requires_no_prior_skip_tiff_and_matching_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            log.write_text(
                "initialPriorClusterCollapseEnabled: 0\n"
                "initialPriorCsvPath: \n"
                "[CellLumen Output] skip_tiff=1 frame=t000.tif reason=test\n"
                "[CellLumen Timing Summary] frame=t000.tif detected_cells=7 total_sec=1\n"
            )
            self.assertEqual(
                runtime_log_protocol_violations(
                    log, frame_stem="t000", detected_count=7
                ),
                [],
            )
            self.assertIn(
                "timing_summary_count_mismatch",
                runtime_log_protocol_violations(
                    log, frame_stem="t000", detected_count=8
                ),
            )


if __name__ == "__main__":
    unittest.main()
