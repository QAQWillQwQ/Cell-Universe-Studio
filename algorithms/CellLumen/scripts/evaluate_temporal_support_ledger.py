#!/usr/bin/env python3
"""Offline GT audit for the GT-blind temporal support ledger.

Temporal proposal CSVs must already exist before this script is run. The
observer never imports this module and never sees annotations. This evaluator
only measures whether fixed, image-derived persistence tiers recover baseline
misses and how many unmatched proposals each tier would introduce.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from validate_embryo_centers import read_gt
from validate_mda231_centers import read_tra_centers
from validate_original_centers import read_combined_ground_truth
from validate_pavac_centers import match_centers, read_detection


TIERS = ("baseline", "neighbor_covered", "long_persistence", "all")

# CTC label stacks may contain harmless private TIFF tags. Suppress OpenCV's
# per-page warnings so the compact offline metric remains readable.
if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(0)


def read_temporal_proposals(path: Path, tier: str) -> list[dict[str, object]]:
    if tier == "baseline":
        return []
    proposals: list[dict[str, object]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            persistent = int(row["persistent_frame_count"])
            represented = int(row["represented_frame_count"])
            if tier == "neighbor_covered" and represented < 2:
                continue
            if tier == "long_persistence" and persistent < 4:
                continue
            proposals.append(
                {
                    "name": f"temporal_component_{row['component_id']}",
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z_raw"]),
                    "radii": (0.0, 0.0, 0.0),
                }
            )
    return proposals


def metrics(
    detections: list[dict[str, object]],
    ground_truth: list[dict[str, object]],
    threshold: float,
    z_scale: float,
) -> tuple[int, int, int]:
    detection_match, gt_match = match_centers(
        detections,
        ground_truth,
        threshold,
        z_scale,
        0.0,
        "max-cardinality-min-distance",
    )
    matched = sum(partner >= 0 for partner in gt_match)
    return matched, len(ground_truth) - matched, sum(
        partner < 0 for partner in detection_match
    )


def report(label: str, cached: list[tuple[list[dict[str, object]], list[dict[str, object]], Path]], args: argparse.Namespace) -> None:
    for tier in TIERS:
        total_gt = 0
        total_detected = 0
        total_added = 0
        total_matched = 0
        total_extra = 0
        for ground_truth, detections, temporal_path in cached:
            additions = read_temporal_proposals(temporal_path, tier)
            matched, _, extra = metrics(
                detections + additions,
                ground_truth,
                args.threshold,
                args.z_scale,
            )
            total_gt += len(ground_truth)
            total_detected += len(detections) + len(additions)
            total_added += len(additions)
            total_matched += matched
            total_extra += extra
        print(
            f"{label} tier={tier} gt={total_gt} detected={total_detected} "
            f"added={total_added} matched={total_matched} "
            f"missing={total_gt - total_matched} extra={total_extra}"
        )


def audit_mda(args: argparse.Namespace) -> None:
    cached = []
    sequences = tuple(token.strip() for token in args.sequences.split(",") if token.strip())
    for sequence in sequences:
        for frame in range(args.first_frame, args.last_frame + 1):
            gt_rows = read_tra_centers(
                args.ground_truth_root
                / f"{sequence}_GT"
                / "TRA"
                / f"man_track{frame:03d}.tif",
                "largest-component",
            )
            detections = read_detection(
                args.detections_root
                / args.detection_template.format(sequence=sequence, frame=frame),
                args.output_z_scale,
            )
            temporal = args.temporal_root / args.temporal_template.format(
                sequence=sequence, frame=frame
            )
            cached.append((gt_rows, detections, temporal))
    report("MDA", cached, args)


def audit_original(args: argparse.Namespace) -> None:
    gt_by_frame = read_combined_ground_truth(args.ground_truth, args.z_scale)
    cached = []
    for frame in range(args.first_frame, args.last_frame + 1):
        detections = read_detection(
            args.detections_root / args.detection_template.format(frame=frame),
            args.output_z_scale,
        )
        temporal = args.temporal_root / args.temporal_template.format(frame=frame)
        cached.append((gt_by_frame[frame], detections, temporal))
    report("ORIGINAL", cached, args)


def audit_ce(args: argparse.Namespace) -> None:
    frames = tuple(int(token) for token in args.frames.split(",") if token.strip())
    cached = []
    for frame in frames:
        detections = read_detection(
            args.detections_root / args.detection_template.format(frame=frame),
            args.output_z_scale,
        )
        temporal = args.temporal_root / args.temporal_template.format(frame=frame)
        cached.append(
            (read_gt(args.ground_truth, frame, args.z_scale), detections, temporal)
        )
    report("CE", cached, args)


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="dataset", required=True)

    mda = subparsers.add_parser("mda")
    mda.add_argument("--ground-truth-root", type=Path, required=True)
    mda.add_argument("--detections-root", type=Path, required=True)
    mda.add_argument("--temporal-root", type=Path, required=True)
    mda.add_argument("--sequences", default="01,02")
    mda.add_argument("--first-frame", type=int, default=0)
    mda.add_argument("--last-frame", type=int, default=11)
    mda.add_argument("--detection-template", default="seq{sequence}_f{frame:03d}/cells.csv")
    mda.add_argument("--temporal-template", default="seq{sequence}_f{frame:03d}.csv")
    mda.add_argument("--threshold", type=float, default=12.0)
    mda.add_argument("--z-scale", type=float, default=6.0 / 1.242)
    mda.add_argument("--output-z-scale", type=float, default=4.0)

    original = subparsers.add_parser("original")
    original.add_argument("--ground-truth", type=Path, required=True)
    original.add_argument("--detections-root", type=Path, required=True)
    original.add_argument("--temporal-root", type=Path, required=True)
    original.add_argument("--first-frame", type=int, default=1)
    original.add_argument("--last-frame", type=int, default=60)
    original.add_argument("--detection-template", default="frame{frame:03d}.csv")
    original.add_argument("--temporal-template", default="frame{frame:03d}.csv")
    original.add_argument("--threshold", type=float, default=15.0)
    original.add_argument("--z-scale", type=float, default=7.0)
    original.add_argument("--output-z-scale", type=float, default=4.0)

    ce = subparsers.add_parser("ce")
    ce.add_argument("--ground-truth", type=Path, required=True)
    ce.add_argument("--detections-root", type=Path, required=True)
    ce.add_argument("--temporal-root", type=Path, required=True)
    ce.add_argument("--frames", default="160,161,162,170,171,172,180,181,182,192,193,194")
    ce.add_argument("--detection-template", default="f{frame:03d}/cell_lumen_f{frame:03d}.csv")
    ce.add_argument("--temporal-template", default="frame{frame:03d}.csv")
    ce.add_argument("--threshold", type=float, default=15.0)
    ce.add_argument("--z-scale", type=float, default=7.0)
    ce.add_argument("--output-z-scale", type=float, default=4.0)

    args = parser.parse_args()
    if args.dataset == "mda":
        audit_mda(args)
    elif args.dataset == "original":
        audit_original(args)
    else:
        audit_ce(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
