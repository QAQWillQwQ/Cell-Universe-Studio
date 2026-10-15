#!/usr/bin/env python3
"""Offline GT audit for a frozen TemporalMedianPeakRescue candidate ledger.

The detector writes image-only candidate evidence before this script runs.  A
SHA-256 manifest should be frozen first so human centers cannot influence the
candidate set or its scores.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from validate_original_centers import read_combined_ground_truth
from validate_pavac_centers import center_distance, match_centers, read_detection


AUDIT_PREFIX = "[CellLumen TemporalMedianPeakRescue Audit]"
CENTER_PATTERN = re.compile(r"center_raw=\(([^,]+),([^,]+),([^\)]+)\)")
VALUE_PATTERN = re.compile(r"([a-z_]+)=([-+0-9.eE]+)")
DISPOSITIONS = {
    0: "published",
    1: "owned",
    2: "no_cross_scale",
    3: "temporal_persistence",
    4: "invalid_support",
    5: "adaptive_stop",
    6: "competition",
    7: "fine_only_no_coarse",
}
FEATURES = (
    "persistent_coarse_fraction",
    "median_coarse_rank_fraction",
    "target_coarse_rank_fraction",
    "target_frame_x",
    "target_frame_y",
    "target_frame_z",
    "projected_target_x",
    "projected_target_y",
    "projected_target_z",
    "coarse_trajectory_residual",
    "coarse_trajectory_efficiency",
    "coarse_trajectory_frames",
    "linked_target_x",
    "linked_target_y",
    "linked_target_z",
    "linked_trajectory_residual",
    "linked_trajectory_efficiency",
    "linked_trajectory_frames",
    "cross_scale_distance",
    "raw_robust_snr",
    "support_voxels",
    "support_span",
    "support_bbox_density",
    "support_mass_x",
    "support_mass_y",
    "support_mass_z",
    "nearest_existing_distance",
    "boundary_distance",
    "positive_fraction",
    "peak_fraction",
    "trajectory_residual",
    "trajectory_efficiency",
    "evidence_score",
)


def parse_ledger(log_path: Path, frame: int) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if AUDIT_PREFIX not in line:
            continue
        center = CENTER_PATTERN.search(line)
        if not center:
            raise ValueError(f"Malformed audit center in {log_path}: {line}")
        values = {name: float(value) for name, value in VALUE_PATTERN.findall(line)}
        row: dict[str, float | int] = {
            "frame": frame,
            "x": float(center.group(1)),
            "y": float(center.group(2)),
            "z": float(center.group(3)),
        }
        row.update(values)
        row["disposition"] = int(values["disposition"])
        rows.append(row)
    return rows


def quantiles(values: list[float]) -> str:
    if not values:
        return "n=0"
    ordered = sorted(values)

    def at(fraction: float) -> float:
        return ordered[round(fraction * (len(ordered) - 1))]

    return (
        f"n={len(values)} min={ordered[0]:.4g} p25={at(.25):.4g} "
        f"median={statistics.median(ordered):.4g} p75={at(.75):.4g} "
        f"max={ordered[-1]:.4g}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--frames", required=True, help="Comma-separated frame IDs")
    parser.add_argument("--controls", required=True, help="Comma-separated frame IDs")
    parser.add_argument("--threshold", type=float, default=18.0)
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    frames = [int(value) for value in args.frames.split(",") if value]
    controls = {int(value) for value in args.controls.split(",") if value}
    ground_truth = read_combined_ground_truth(args.ground_truth, args.z_scale)
    all_rows: list[dict[str, object]] = []
    missing_by_frame: dict[int, list[dict[str, object]]] = {}
    for frame in frames:
        detections = read_detection(
            args.baseline_dir / f"frame{frame:03d}" / f"frame{frame:03d}.csv", 4.0
        )
        gt_rows = ground_truth[frame]
        _, gt_match = match_centers(
            detections, gt_rows, args.threshold, args.z_scale, 0.0,
            "max-cardinality-min-distance",
        )
        missing_by_frame[frame] = [
            gt for gt, partner in zip(gt_rows, gt_match) if partner < 0
        ]
        ledger = parse_ledger(
            args.ledger_dir / f"frame{frame:03d}" / "run.log", frame
        )
        for row in ledger:
            candidate = {"x": row["x"], "y": row["y"], "z": row["z"]}
            missing_distances = [
                center_distance(candidate, gt, args.z_scale)
                for gt in missing_by_frame[frame]
            ]
            row["nearest_missing_distance"] = min(
                missing_distances, default=math.inf
            )
            row["near_missing"] = int(
                bool(missing_distances)
                and float(row["nearest_missing_distance"]) <= args.threshold
            )
            row["frame_group"] = "control" if frame in controls else "miss_frame"
            row["disposition_name"] = DISPOSITIONS.get(
                int(row["disposition"]), "unknown"
            )
            all_rows.append(row)

    fieldnames = [
        "frame", "frame_group", "x", "y", "z", "disposition",
        "disposition_name", "near_missing", "nearest_missing_distance",
    ] + list(FEATURES)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    report: list[str] = []
    report.append(f"frames={len(frames)} controls={len(controls)} rows={len(all_rows)}")
    report.append("dispositions=" + str(Counter(
        str(row["disposition_name"]) for row in all_rows
    )))
    report.append(
        "baseline_missing=" + str(sum(len(rows) for rows in missing_by_frame.values()))
    )
    eligible = [row for row in all_rows if int(row["disposition"]) in {0, 5, 6}]
    for group in ("miss_frame", "control"):
        group_rows = [row for row in eligible if row["frame_group"] == group]
        report.append(f"\nELIGIBLE {group} count={len(group_rows)}")
        for feature in FEATURES:
            report.append(
                f"  {feature}: " + quantiles([
                    float(row[feature]) for row in group_rows if feature in row
                ])
            )

    near_missing = [row for row in all_rows if int(row["near_missing"]) == 1]
    report.append("\nNEAR_BASELINE_MISSING count=" + str(len(near_missing)))
    report.append("dispositions=" + str(Counter(
        str(row["disposition_name"]) for row in near_missing
    )))
    for feature in FEATURES:
        report.append(
            f"  {feature}: " + quantiles([
                float(row[feature]) for row in near_missing if feature in row
            ])
        )

    report.append("\nPER_MISSING_GT_NEAREST_AUDIT_CANDIDATE")
    rows_by_frame: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in all_rows:
        rows_by_frame[int(row["frame"])].append(row)
    for frame in frames:
        for missing_index, gt in enumerate(missing_by_frame[frame], 1):
            if not rows_by_frame[frame]:
                report.append(f"f{frame:03d} missing#{missing_index} no_audit_candidate")
                continue
            nearest = min(
                rows_by_frame[frame],
                key=lambda row: center_distance(row, gt, args.z_scale),
            )
            distance = center_distance(nearest, gt, args.z_scale)
            report.append(
                f"f{frame:03d} missing#{missing_index} nearest={distance:.3f} "
                f"disposition={nearest['disposition_name']} "
                f"center=({float(nearest['x']):.2f},{float(nearest['y']):.2f},"
                f"{float(nearest['z']):.2f}) persistence="
                f"{float(nearest.get('persistent_coarse_fraction', 0.0)):.3f} "
                f"median_rank={float(nearest.get('median_coarse_rank_fraction', 1.0)):.4f} "
                f"target_rank={float(nearest.get('target_coarse_rank_fraction', 1.0)):.4f} "
                f"nearest_existing={float(nearest.get('nearest_existing_distance', 0.0)):.2f} "
                f"boundary={float(nearest.get('boundary_distance', 0.0)):.2f} "
                f"evidence={float(nearest.get('evidence_score', 0.0)):.3f}"
            )

    for coordinate_mode, names in {
        "target_frame_peak": ("target_frame_x", "target_frame_y", "target_frame_z"),
        "trajectory_projection": (
            "projected_target_x", "projected_target_y", "projected_target_z"
        ),
        "support_mass_centroid": (
            "support_mass_x", "support_mass_y", "support_mass_z"
        ),
        "linked_target_peak": (
            "linked_target_x", "linked_target_y", "linked_target_z"
        ),
    }.items():
        report.append(f"\nPER_MISSING_GT_NEAREST_{coordinate_mode.upper()}")
        for frame in frames:
            candidates = [
                row for row in rows_by_frame[frame]
                if float(row.get(names[0], -1.0)) >= 0.0
            ]
            for missing_index, gt in enumerate(missing_by_frame[frame], 1):
                if not candidates:
                    report.append(
                        f"f{frame:03d} missing#{missing_index} no_valid_coordinate"
                    )
                    continue
                def coordinate_distance(row: dict[str, object]) -> float:
                    point = {
                        "x": row[names[0]], "y": row[names[1]], "z": row[names[2]]
                    }
                    return center_distance(point, gt, args.z_scale)
                nearest = min(candidates, key=coordinate_distance)
                report.append(
                    f"f{frame:03d} missing#{missing_index} "
                    f"nearest={coordinate_distance(nearest):.3f} "
                    f"disposition={nearest['disposition_name']} "
                    f"frames={int(float(nearest.get('coarse_trajectory_frames', 0)))} "
                    f"residual={float(nearest.get('coarse_trajectory_residual', 0)):.3f} "
                    f"efficiency={float(nearest.get('coarse_trajectory_efficiency', 0)):.3f}"
                )

    args.report.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
