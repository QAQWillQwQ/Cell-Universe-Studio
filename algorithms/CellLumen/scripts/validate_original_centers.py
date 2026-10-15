#!/usr/bin/env python3
"""Audit original-data Cell Lumen centers against a combined human CSV.

The detector never reads this file.  This script is intentionally a separate
post-run check so human coordinates cannot influence candidate generation.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from validate_pavac_centers import (
    center_distance,
    match_centers,
    read_detection,
)


def read_combined_ground_truth(
    path: Path, z_scale: float
) -> dict[int, list[dict[str, object]]]:
    """Read the latest combined GT, converting its scaled Z once to raw Z."""

    by_frame: dict[int, list[dict[str, object]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            file_name = Path(row["file"]).stem
            if not file_name.startswith("frame"):
                raise ValueError(f"Unexpected frame name in GT: {row['file']}")
            frame = int(file_name.removeprefix("frame"))
            by_frame[frame].append(
                {
                    "name": row["name"],
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z"]) / z_scale,
                    "radii": (0.0, 0.0, 0.0),
                }
            )
    return dict(by_frame)


def analyze(
    ground_truth: dict[int, list[dict[str, object]]],
    detections_dir: Path,
    detection_template: str,
    threshold: float,
    z_scale: float,
    output_z_scale: float,
    expected_frames: set[int],
) -> int:
    total_gt = 0
    total_detected = 0
    total_matched = 0
    total_extra = 0
    missing_frames: list[int] = []

    frames = sorted(expected_frames or ground_truth.keys())
    for frame in frames:
        if frame not in ground_truth:
            raise ValueError(f"Expected frame {frame:03d} is absent from GT")
        detection_path = detections_dir / detection_template.format(frame=frame)
        if not detection_path.exists():
            missing_frames.append(frame)
            continue

        gt_rows = ground_truth[frame]
        detected_rows = read_detection(detection_path, output_z_scale)
        detection_match, manual_match = match_centers(
            detected_rows,
            gt_rows,
            threshold,
            z_scale,
            0.0,
            "max-cardinality-min-distance",
        )
        matched_distances = [
            center_distance(detected_rows[index], gt_rows[partner], z_scale)
            for index, partner in enumerate(detection_match)
            if partner >= 0
        ]
        missing = sum(partner < 0 for partner in manual_match)
        extra = sum(partner < 0 for partner in detection_match)
        matched = len(gt_rows) - missing
        mean_distance = (
            sum(matched_distances) / len(matched_distances)
            if matched_distances
            else math.nan
        )
        max_distance = max(matched_distances, default=math.nan)
        print(
            f"frame={frame:03d} gt={len(gt_rows)} detected={len(detected_rows)} "
            f"matched={matched} missing={missing} extra={extra} "
            f"center_mean={mean_distance:.3f} center_max={max_distance:.3f}"
        )
        total_gt += len(gt_rows)
        total_detected += len(detected_rows)
        total_matched += matched
        total_extra += extra

    if missing_frames:
        print(
            "missing_detection_files="
            + ",".join(f"{frame:03d}" for frame in missing_frames)
        )
        return 2

    print(
        f"TOTAL frames={len(frames)} gt={total_gt} detected={total_detected} "
        f"matched={total_matched} missing={total_gt - total_matched} "
        f"extra={total_extra}"
    )
    return 0 if total_matched == total_gt else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--detections-dir", type=Path, required=True)
    parser.add_argument(
        "--detection-template", default="frame{frame:03d}.csv"
    )
    parser.add_argument("--threshold", type=float, default=15.0)
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument("--output-z-scale", type=float, default=4.0)
    parser.add_argument(
        "--expected-frames",
        default="1-60",
        help="Inclusive range such as 1-60, or empty to use every GT frame.",
    )
    args = parser.parse_args()

    expected_frames: set[int] = set()
    if args.expected_frames:
        start_text, end_text = args.expected_frames.split("-", 1)
        expected_frames = set(range(int(start_text), int(end_text) + 1))

    ground_truth = read_combined_ground_truth(args.ground_truth, args.z_scale)
    return analyze(
        ground_truth,
        args.detections_dir,
        args.detection_template,
        args.threshold,
        args.z_scale,
        args.output_z_scale,
        expected_frames,
    )


if __name__ == "__main__":
    raise SystemExit(main())
