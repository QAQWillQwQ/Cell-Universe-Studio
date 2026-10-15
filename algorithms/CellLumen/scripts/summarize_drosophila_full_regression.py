#!/usr/bin/env python3
"""Create a compact promotion audit from frozen Drosophila artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


FIELD_RE = re.compile(r"\b([a-z_]+)=([^\s]+)")


def read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def log_candidate_fields(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open(errors="replace") as handle:
        for line in handle:
            if line.startswith("[CellLumen Candidate] method=seeded_watershed"):
                return {key: value for key, value in FIELD_RE.findall(line)}
    return {}


def runtime_summary(run_dir: Path) -> dict:
    manifest = read_json(run_dir / "runtime_input_manifest.json")
    expected = int(manifest["job_count"])
    rows = []
    for path in sorted(run_dir.glob("seq*/frame*/runtime_result.json")):
        row = read_json(path)
        fields = log_candidate_fields(Path(row["log_path"]))
        row["candidate_near_pairs"] = int(fields["near_pairs"]) if "near_pairs" in fields else None
        row["candidate_tiny_fragments"] = (
            int(fields["tiny_fragments"]) if "tiny_fragments" in fields else None
        )
        rows.append(row)
    completed = [row for row in rows if row.get("complete")]
    incomplete = [row for row in rows if not row.get("complete")]
    counts = [row["detected_count"] for row in completed]
    seconds = [row["elapsed_seconds"] for row in completed]
    near_pairs = [
        row["candidate_near_pairs"]
        for row in completed
        if row["candidate_near_pairs"] is not None
    ]
    per_sequence = {}
    for sequence in manifest["sequences"]:
        selected = [row for row in completed if row["sequence"] == sequence]
        selected_counts = [row["detected_count"] for row in selected]
        per_sequence[sequence] = {
            "complete_frames": len(selected),
            "detected_total": sum(selected_counts),
            "detected_min": min(selected_counts) if selected_counts else None,
            "detected_median": float(np.median(selected_counts)) if selected_counts else None,
            "detected_max": max(selected_counts) if selected_counts else None,
        }
    return {
        "expected_frames": expected,
        "complete_frames": len(completed),
        "incomplete_frames": [
            f"seq{row['sequence']}:f{row['frame']:03d}" for row in incomplete
        ],
        "all_runtime_complete": len(completed) == expected and not incomplete,
        "detected_total": sum(counts),
        "detected_min": min(counts) if counts else None,
        "detected_median": float(np.median(counts)) if counts else None,
        "detected_max": max(counts) if counts else None,
        "elapsed_total_seconds": sum(seconds),
        "elapsed_median_seconds": float(np.median(seconds)) if seconds else None,
        "elapsed_p90_seconds": float(np.percentile(seconds, 90)) if seconds else None,
        "candidate_near_pairs_total": sum(near_pairs),
        "candidate_near_pairs_median": float(np.median(near_pairs)) if near_pairs else None,
        "per_sequence": per_sequence,
        "binary_sha256": manifest["binary"]["sha256"],
        "config_entry": manifest["config_entry"],
        "config_entry_sha256": manifest["config_closure"][-1]["sha256"],
        "raw_input_count": len(manifest["raw_inputs"]),
    }


def evaluation_summary(evaluation_dir: Path) -> dict:
    frame_path = evaluation_dir / "evaluation_frame_summary.csv"
    rows = []
    with frame_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "sequence": row["sequence"],
                    "frame": int(row["frame"]),
                    "threshold": float(row["threshold_scaled_px"]),
                    "gt": int(row["gt_count"]),
                    "detections": int(row["detected_count"]),
                    "matched": int(row["matched_gt"]),
                    "miss": int(row["unmatched_gt"]),
                    "unmatched_sparse": int(row["detections_unmatched_to_sparse_tra"]),
                }
            )
    groups = defaultdict(list)
    for row in rows:
        groups[("all", row["threshold"])].append(row)
        groups[(row["sequence"], row["threshold"])].append(row)
    aggregate = {}
    for (sequence, threshold), selected in sorted(groups.items()):
        gt = sum(row["gt"] for row in selected)
        matched = sum(row["matched"] for row in selected)
        misses = sum(row["miss"] for row in selected)
        aggregate[f"{sequence}@{threshold:g}"] = {
            "sequence": sequence,
            "threshold_scaled_px": threshold,
            "frames": len(selected),
            "gt": gt,
            "matched": matched,
            "miss": misses,
            "recall": matched / gt if gt else None,
            "frames_with_miss": [
                f"seq{row['sequence']}:f{row['frame']:03d}"
                for row in selected
                if row["miss"]
            ],
            "detections_unmatched_to_sparse_tra": sum(
                row["unmatched_sparse"] for row in selected
            ),
        }
    manifest = read_json(evaluation_dir / "evaluation_manifest.json")
    return {
        "aggregate": aggregate,
        "frame_rows": len(rows),
        "gt_scope_warning": manifest["gt_scope_warning"],
        "gt_source_count": len(manifest["gt_sources"]),
        "gt_lineage_source_count": len(manifest["gt_lineage_sources"]),
        "evaluation_manifest": str(evaluation_dir / "evaluation_manifest.json"),
        "frame_summary_csv": str(frame_path),
    }


def markdown_report(summary: dict) -> str:
    runtime = summary["runtime"]
    evaluation = summary.get("evaluation")
    lines = [
        "# Drosophila full-sequence CellLumen audit",
        "",
        f"Promotion gate: **{summary['promotion_status']}**",
        "",
        "## Frozen runtime",
        "",
        f"- Frames complete: {runtime['complete_frames']}/{runtime['expected_frames']}",
        f"- Binary SHA-256: `{runtime['binary_sha256']}`",
        f"- Config SHA-256: `{runtime['config_entry_sha256']}`",
        f"- Raw TIFFs frozen: {runtime['raw_input_count']}",
        f"- Detection count range: {runtime['detected_min']}..{runtime['detected_max']}",
        f"- Median detection count: {runtime['detected_median']}",
        f"- Candidate near-pairs total: {runtime['candidate_near_pairs_total']}",
        "",
    ]
    if runtime["incomplete_frames"]:
        lines.extend(
            [
                "Incomplete/interrupted records: " + ", ".join(runtime["incomplete_frames"]),
                "",
            ]
        )
    if evaluation:
        lines.extend(
            [
                "## Latest sparse TRA acceptance",
                "",
                "TRA labels only a tracked subset. Unmatched detections are not called biological extras.",
                "",
                "| Scope | Radius | Match / GT | Miss | Recall | Frames with miss |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for item in evaluation["aggregate"].values():
            if item["sequence"] != "all":
                continue
            lines.append(
                f"| all | {item['threshold_scaled_px']:g} | {item['matched']} / {item['gt']} "
                f"| {item['miss']} | {item['recall']:.6f} | {len(item['frames_with_miss'])} |"
            )
        lines.extend(
            [
                "",
                f"Per-frame table: `{evaluation['frame_summary_csv']}`",
                "",
            ]
        )
    if summary.get("raw_near_pair"):
        lines.extend(
            [
                "## Raw-image near-pair evidence",
                "",
                "Bridge-ratio bands are image diagnostics, not GT labels or detector inputs.",
                "",
                "```json",
                json.dumps(summary["raw_near_pair"].get("aggregate", {}), indent=2, sort_keys=True),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path)
    parser.add_argument("--raw-near-summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--acceptance-threshold", type=float, default=21.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runtime = runtime_summary(args.run_dir)
    evaluation = evaluation_summary(args.evaluation_dir) if args.evaluation_dir else None
    acceptance = (
        evaluation["aggregate"].get(f"all@{args.acceptance_threshold:g}")
        if evaluation
        else None
    )
    passed = bool(
        runtime["all_runtime_complete"]
        and acceptance
        and acceptance["frames"] == runtime["expected_frames"]
        and acceptance["miss"] == 0
    )
    summary = {
        "promotion_status": "PASS" if passed else "INCOMPLETE_OR_FAIL",
        "acceptance_threshold_scaled_px": args.acceptance_threshold,
        "runtime": runtime,
        "evaluation": evaluation,
    }
    if args.raw_near_summary and args.raw_near_summary.is_file():
        summary["raw_near_pair"] = read_json(args.raw_near_summary)
    with (args.output_dir / "FULL_SEQUENCE_AUDIT_SUMMARY.json").open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    (args.output_dir / "FULL_SEQUENCE_AUDIT_REPORT.md").write_text(
        markdown_report(summary)
    )
    print(json.dumps({"promotion_status": summary["promotion_status"]}, indent=2))


if __name__ == "__main__":
    main()
