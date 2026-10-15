#!/usr/bin/env python3
"""Run a frozen multi-branch Biohub candidate pipeline from one YAML file.

The runner keeps branch-specific settings namespaced in one configuration so
two foreground passes can use different coverage rules without overwriting one
another. GEFF is optional and is passed only to the downstream evaluator after
all inference stages have completed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


SCRIPT_ROOT = Path(__file__).resolve().parent
SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def load_pipeline(config: Path) -> dict[str, Any]:
    document = yaml.safe_load(config.read_text())
    if not isinstance(document, dict):
        raise TypeError("Pipeline YAML must contain a mapping")
    pipeline = document.get("biohub_candidate_pipeline")
    if not isinstance(pipeline, dict):
        raise TypeError("Missing biohub_candidate_pipeline mapping")
    if pipeline.get("schema") != "biohub_candidate_pipeline_v1":
        raise ValueError("Unsupported or missing candidate-pipeline schema")
    if pipeline.get("enabled") is not True:
        raise RuntimeError("Candidate pipeline is disabled")
    branches = pipeline.get("foreground_branches")
    if not isinstance(branches, list) or len(branches) < 1:
        raise ValueError("At least one foreground branch is required")
    names: set[str] = set()
    for branch in branches:
        if not isinstance(branch, dict):
            raise TypeError("Each foreground branch must be a mapping")
        name = str(branch.get("name", ""))
        if not SAFE_NAME.fullmatch(name) or name in names:
            raise ValueError(f"Invalid or duplicate branch name: {name!r}")
        names.add(name)
        if not isinstance(branch.get("settings"), dict):
            raise TypeError(f"Branch {name} is missing settings")
    merge = pipeline.get("merge")
    geometry = pipeline.get("final_temporal_geometry")
    if not isinstance(merge, dict) or not isinstance(geometry, dict):
        raise TypeError("Pipeline requires merge and final_temporal_geometry mappings")
    if not isinstance(geometry.get("settings"), dict):
        raise TypeError("final_temporal_geometry is missing settings")
    precedence = merge.get("source_precedence")
    if not isinstance(precedence, list) or set(map(str, precedence)) != names:
        raise ValueError("merge.source_precedence must list every branch exactly once")
    interval = pipeline.get("frame_interval")
    if (
        not isinstance(interval, list)
        or len(interval) != 2
        or int(interval[0]) < 0
        or int(interval[1]) < int(interval[0])
    ):
        raise ValueError("Invalid frame_interval")
    return pipeline


def require_directory(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_dir():
        raise NotADirectoryError(f"{label}: {path}")
    return path


def write_stage_config(path: Path, section: str, settings: dict[str, Any]) -> None:
    payload = {section: settings}
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        log.write("command=" + json.dumps(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def manifest_count(path: Path) -> int:
    data = json.loads(path.read_text())
    if data.get("status") != "PASS":
        raise RuntimeError(f"Stage manifest did not pass: {path}")
    if data.get("ground_truth_used_for_inference") is not False:
        raise RuntimeError(f"Inference/GT separation failed: {path}")
    return int(data["total_candidate_count"])


def location_independent_digest(candidate_root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(candidate_root.glob("t*.csv"))
    if not files:
        raise RuntimeError(f"No candidate CSV files found in {candidate_root}")
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def assert_expected(label: str, actual: int, expected: Any) -> None:
    if expected is not None and actual != int(expected):
        raise RuntimeError(f"{label}: expected {expected}, observed {actual}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sample-zarr", type=Path, required=True)
    parser.add_argument("--shadow-root", type=Path, required=True)
    parser.add_argument("--base-final-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--geff",
        type=Path,
        help="Optional sparse GT used only after inference for evaluation.",
    )
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = args.config.resolve()
    if not config.is_file():
        raise FileNotFoundError(config)
    pipeline = load_pipeline(config)
    sample = require_directory(args.sample_zarr, "sample Zarr")
    shadow_root = require_directory(args.shadow_root, "shadow candidate root")
    base_final_root = require_directory(args.base_final_root, "base candidate root")
    sample_name = str(pipeline["sample_name"])
    if sample.name != f"{sample_name}.zarr":
        raise ValueError(
            f"Config sample {sample_name} does not match Zarr directory {sample.name}"
        )
    first_frame, last_frame = map(int, pipeline["frame_interval"])
    if args.geff is not None:
        geff = require_directory(args.geff, "GEFF")
        if geff.name != f"{sample_name}.geff":
            raise ValueError("GEFF sample does not match pipeline sample")
    else:
        geff = None

    summary = {
        "schema": pipeline["schema"],
        "sample": sample_name,
        "frame_interval": [first_frame, last_frame],
        "foreground_branch_count": len(pipeline["foreground_branches"]),
        "config": str(config),
        "sample_zarr": str(sample),
        "shadow_root": str(shadow_root),
        "base_final_root": str(base_final_root),
        "validation": "PASS",
    }
    if args.validate_only:
        print(json.dumps(summary, indent=2))
        return 0

    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing pipeline output: {output}"
        )
    output.mkdir(parents=True)
    shutil.copy2(config, output / "FROZEN_PIPELINE_CONFIG.yaml")
    generated_configs = output / "generated_stage_configs"
    generated_configs.mkdir()
    logs = output / "logs"
    command_history: list[list[str]] = []
    branch_roots: dict[str, Path] = {}

    for sequence, branch in enumerate(pipeline["foreground_branches"], start=1):
        name = str(branch["name"])
        stage_config = generated_configs / f"{sequence:02d}_{name}.yaml"
        write_stage_config(
            stage_config,
            "biohub_temporal_foreground_lobe_rescue",
            branch["settings"],
        )
        stage_output = output / "stages" / f"{sequence:02d}_{name}"
        command = [
            sys.executable,
            str(SCRIPT_ROOT / "build_biohub_temporal_foreground_lobes.py"),
            str(sample),
            "--config",
            str(stage_config),
            "--shadow-root",
            str(shadow_root),
            "--base-final-root",
            str(base_final_root),
            "--output-dir",
            str(stage_output),
            "--sample-name",
            sample_name,
            "--first-frame",
            str(first_frame),
            "--last-frame",
            str(last_frame),
        ]
        command_history.append(command)
        run_logged(command, logs / f"{sequence:02d}_{name}.log")
        count = manifest_count(
            stage_output / "biohub_temporal_foreground_lobe_manifest.json"
        )
        assert_expected(name, count, branch.get("expected_candidate_count"))
        branch_roots[name] = (
            stage_output
            / sample_name
            / "temporal_foreground_lobe_candidate_cells"
        )

    merge = pipeline["merge"]
    merge_output = output / "stages" / "03_merge"
    merge_command = [
        sys.executable,
        str(SCRIPT_ROOT / "merge_biohub_candidate_pools.py"),
    ]
    for name in map(str, merge["source_precedence"]):
        merge_command.extend(["--candidate-root", f"{name}={branch_roots[name]}"])
    merge_command.extend(
        [
            "--output-dir",
            str(merge_output),
            "--sample-name",
            sample_name,
            "--first-frame",
            str(first_frame),
            "--last-frame",
            str(last_frame),
            "--dedup-radius-um",
            str(merge["dedup_radius_um"]),
        ]
    )
    command_history.append(merge_command)
    run_logged(merge_command, logs / "03_merge.log")
    merge_count = manifest_count(
        merge_output / "biohub_candidate_pool_merge_manifest.json"
    )
    assert_expected("merge", merge_count, merge.get("expected_candidate_count"))
    merged_root = merge_output / sample_name / "merged_candidate_cells"

    geometry = pipeline["final_temporal_geometry"]
    geometry_config = generated_configs / "04_temporal_geometry.yaml"
    write_stage_config(
        geometry_config,
        "biohub_temporal_geometry_rescue",
        geometry["settings"],
    )
    geometry_output = output / "stages" / "04_temporal_geometry"
    geometry_command = [
        sys.executable,
        str(SCRIPT_ROOT / "build_biohub_temporal_geometry_candidates.py"),
        "--config",
        str(geometry_config),
        "--shadow-root",
        str(shadow_root),
        "--base-final-root",
        str(merged_root),
        "--output-dir",
        str(geometry_output),
        "--sample-name",
        sample_name,
        "--first-frame",
        str(first_frame),
        "--last-frame",
        str(last_frame),
    ]
    command_history.append(geometry_command)
    run_logged(geometry_command, logs / "04_temporal_geometry.log")
    final_count = manifest_count(
        geometry_output / "biohub_temporal_geometry_manifest.json"
    )
    assert_expected(
        "final temporal geometry",
        final_count,
        geometry.get("expected_candidate_count"),
    )
    final_root = (
        geometry_output
        / sample_name
        / "temporal_geometry_candidate_cells"
    )
    digest = location_independent_digest(final_root)
    audit = pipeline.get("frozen_audit", {})
    expected_digest = audit.get("location_independent_candidate_sha256")
    if expected_digest and digest != str(expected_digest):
        raise RuntimeError(
            f"Final candidate digest drifted: expected {expected_digest}, observed {digest}"
        )

    evaluation_summary: dict[str, Any] | None = None
    if geff is not None:
        evaluation_output = output / "evaluation"
        evaluation_command = [
            sys.executable,
            str(SCRIPT_ROOT / "evaluate_biohub_cell_lumen.py"),
            "--sample",
            str(sample),
            "--geff",
            str(geff),
            "--final-root",
            str(final_root),
            "--output-dir",
            str(evaluation_output),
            "--first-frame",
            str(first_frame),
            "--last-frame",
            str(last_frame),
            "--mode",
            "final_csv",
            "--match-radius-um",
            str(audit.get("official_match_radius_um", 7.0)),
        ]
        command_history.append(evaluation_command)
        run_logged(evaluation_command, logs / "05_downstream_evaluation.log")
        evaluation_summary = json.loads(
            (evaluation_output / "evaluation_summary.json").read_text()
        )
        assert_expected(
            "sparse GT misses",
            int(evaluation_summary["unmatched_sparse_gt_nodes"]),
            audit.get("unmatched_sparse_geff_centers"),
        )

    run_manifest = {
        "schema": "biohub_candidate_pipeline_run_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sample": sample_name,
        "frame_interval": [first_frame, last_frame],
        "config": str(config),
        "candidate_root": str(final_root),
        "total_candidate_count": final_count,
        "location_independent_candidate_sha256": digest,
        "commands": command_history,
        "evaluation_summary": evaluation_summary,
        "ground_truth_used_for_inference": False,
        "legacy_outputs_modified": False,
        "status": "PASS",
    }
    (output / "pipeline_run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n"
    )
    print(json.dumps(run_manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
