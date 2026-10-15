#!/usr/bin/env python3
"""Evaluate a diagnostic candidate ledger without exposing GT at runtime.

The ledger is generated from raw images and saved detector centers first. This
script is a separate, offline audit that may read human or CTC labels only
after candidate generation has finished.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from validate_mda231_centers import read_tra_centers
from validate_embryo_centers import read_gt
from validate_original_centers import read_combined_ground_truth
from validate_pavac_centers import match_centers, read_detection


# Dense CTC label stacks can contain harmless TIFF metadata that OpenCV reports
# once per page.  Keep the offline metric output machine-readable and concise.
if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(0)
elif hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)


def read_ledger(path: Path, tier: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    use_seed = tier == "raw_seed"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if not tier.startswith("raw_") and row["represented_by_existing"] == "1":
                continue
            if tier == "ready" and row["supplemental_ready"] != "1":
                continue
            if tier == "support" and int(row["support_voxels"]) < 20:
                continue
            rows.append(
                {
                    "name": f"ledger_{len(rows)}",
                    "x": float(row["seed_x" if use_seed else "centroid_x"]),
                    "y": float(row["seed_y" if use_seed else "centroid_y"]),
                    "z": float(row["seed_z_raw" if use_seed else "centroid_z_raw"]),
                    "radii": (0.0, 0.0, 0.0),
                }
            )
    return rows


def match_metrics(
    detections: list[dict[str, object]],
    gt_rows: list[dict[str, object]],
    threshold: float,
    z_scale: float,
) -> tuple[int, int, int]:
    _, gt_match = match_centers(
        detections,
        gt_rows,
        threshold,
        z_scale,
        0.0,
        "max-cardinality-min-distance",
    )
    matched = sum(partner >= 0 for partner in gt_match)
    return matched, len(gt_rows) - matched, len(detections) - matched


def print_total(label: str, tier: str, total: dict[str, int]) -> None:
    print(
        f"{label} tier={tier} gt={total['gt']} detected={total['detected']} "
        f"added={total['added']} matched={total['matched']} "
        f"missing={total['gt'] - total['matched']} extra={total['extra']}"
    )


def audit_mda(args: argparse.Namespace) -> None:
    frames = range(args.first_frame, args.last_frame + 1)
    sequences = tuple(token.strip() for token in args.sequences.split(",") if token.strip())
    cached_frames: list[
        tuple[
            list[dict[str, object]],
            list[dict[str, object]],
            dict[str, list[dict[str, object]]],
        ]
    ] = []
    for sequence in sequences:
        for frame in frames:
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
            ledger_path = args.ledger_root / args.ledger_template.format(
                sequence=sequence, frame=frame
            )
            # Read each dense GT volume only once.  The three ledger tiers are
            # independent views of one already-generated, raw-image-only file.
            ledger_by_tier = {
                tier: read_ledger(ledger_path, tier)
                for tier in ("ready", "support", "all", "raw_seed", "raw_centroid")
            }
            cached_frames.append((gt_rows, detections, ledger_by_tier))

    for tier in ("baseline", "ready", "support", "all", "raw_seed", "raw_centroid"):
        total = {"gt": 0, "detected": 0, "added": 0, "matched": 0, "extra": 0}
        for gt_rows, detections, ledger_by_tier in cached_frames:
            added = [] if tier == "baseline" else ledger_by_tier[tier]
            matched, _, extra = match_metrics(
                detections + added, gt_rows, args.threshold, args.z_scale
            )
            total["gt"] += len(gt_rows)
            total["detected"] += len(detections) + len(added)
            total["added"] += len(added)
            total["matched"] += matched
            total["extra"] += extra
        print_total("MDA", tier, total)


def audit_original(args: argparse.Namespace) -> None:
    gt_by_frame = read_combined_ground_truth(args.ground_truth, args.z_scale)
    cached_frames: list[
        tuple[
            list[dict[str, object]],
            list[dict[str, object]],
            dict[str, list[dict[str, object]]],
        ]
    ] = []
    for frame in range(args.first_frame, args.last_frame + 1):
        gt_rows = gt_by_frame[frame]
        detections = read_detection(
            args.detections_root / args.detection_template.format(frame=frame),
            args.output_z_scale,
        )
        ledger_path = args.ledger_root / args.ledger_template.format(frame=frame)
        ledger_by_tier = {
            tier: read_ledger(ledger_path, tier)
            for tier in ("ready", "support", "all", "raw_seed", "raw_centroid")
        }
        cached_frames.append((gt_rows, detections, ledger_by_tier))

    for tier in ("baseline", "ready", "support", "all", "raw_seed", "raw_centroid"):
        total = {"gt": 0, "detected": 0, "added": 0, "matched": 0, "extra": 0}
        for gt_rows, detections, ledger_by_tier in cached_frames:
            added = [] if tier == "baseline" else ledger_by_tier[tier]
            matched, _, extra = match_metrics(
                detections + added, gt_rows, args.threshold, args.z_scale
            )
            total["gt"] += len(gt_rows)
            total["detected"] += len(detections) + len(added)
            total["added"] += len(added)
            total["matched"] += matched
            total["extra"] += extra
        print_total("ORIGINAL", tier, total)


def audit_ce(args: argparse.Namespace) -> None:
    frames = tuple(int(token) for token in args.frames.split(",") if token.strip())
    profiles = tuple(token.strip() for token in args.profiles.split(",") if token.strip())
    tiers = ("baseline", "ready", "support", "all", "raw_seed", "raw_centroid")
    for profile in profiles:
        cached_frames: list[
            tuple[
                int,
                list[dict[str, object]],
                list[dict[str, object]],
                dict[str, list[dict[str, object]]],
            ]
        ] = []
        for frame in frames:
            gt_rows = read_gt(args.ground_truth, frame, args.z_scale)
            detections = read_detection(
                args.detections_root
                / args.detection_template.format(profile=profile, frame=frame),
                args.output_z_scale,
            )
            ledger_path = args.ledger_root / args.ledger_template.format(
                profile=profile, frame=frame
            )
            ledger_by_tier = {
                tier: read_ledger(ledger_path, tier)
                for tier in tiers
                if tier != "baseline"
            }
            cached_frames.append((frame, gt_rows, detections, ledger_by_tier))

        for tier in tiers:
            total = {"gt": 0, "detected": 0, "added": 0, "matched": 0, "extra": 0}
            for frame, gt_rows, detections, ledger_by_tier in cached_frames:
                added = [] if tier == "baseline" else ledger_by_tier[tier]
                matched, missing, extra = match_metrics(
                    detections + added, gt_rows, args.threshold, args.z_scale
                )
                total["gt"] += len(gt_rows)
                total["detected"] += len(detections) + len(added)
                total["added"] += len(added)
                total["matched"] += matched
                total["extra"] += extra
                if tier in {"baseline", "ready", "raw_seed"}:
                    print(
                        f"CE profile={profile} frame={frame:03d} tier={tier} "
                        f"gt={len(gt_rows)} detected={len(detections) + len(added)} "
                        f"added={len(added)} matched={matched} missing={missing} "
                        f"extra={extra}"
                    )
            print_total(f"CE profile={profile}", tier, total)


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="dataset", required=True)

    mda = subparsers.add_parser("mda")
    mda.add_argument("--ground-truth-root", type=Path, required=True)
    mda.add_argument("--detections-root", type=Path, required=True)
    mda.add_argument("--ledger-root", type=Path, required=True)
    mda.add_argument("--sequences", default="01,02")
    mda.add_argument("--first-frame", type=int, default=0)
    mda.add_argument("--last-frame", type=int, default=11)
    mda.add_argument(
        "--detection-template", default="seq{sequence}_f{frame:03d}/cells.csv"
    )
    mda.add_argument(
        "--ledger-template", default="seq{sequence}_f{frame:03d}.entries.csv"
    )
    mda.add_argument("--threshold", type=float, default=12.0)
    mda.add_argument("--z-scale", type=float, default=6.0 / 1.242)
    mda.add_argument("--output-z-scale", type=float, default=4.0)

    original = subparsers.add_parser("original")
    original.add_argument("--ground-truth", type=Path, required=True)
    original.add_argument("--detections-root", type=Path, required=True)
    original.add_argument("--ledger-root", type=Path, required=True)
    original.add_argument("--first-frame", type=int, default=1)
    original.add_argument("--last-frame", type=int, default=60)
    original.add_argument("--detection-template", default="frame{frame:03d}.csv")
    original.add_argument(
        "--ledger-template", default="frame{frame:03d}.entries.csv"
    )
    original.add_argument("--threshold", type=float, default=15.0)
    original.add_argument("--z-scale", type=float, default=7.0)
    original.add_argument("--output-z-scale", type=float, default=4.0)

    ce = subparsers.add_parser("ce")
    ce.add_argument("--ground-truth", type=Path, required=True)
    ce.add_argument("--detections-root", type=Path, required=True)
    ce.add_argument("--ledger-root", type=Path, required=True)
    ce.add_argument("--profiles", default="early,late170")
    ce.add_argument("--frames", default="160,170,180,194")
    ce.add_argument(
        "--detection-template", default="{profile}/f{frame:03d}/cells.csv"
    )
    ce.add_argument(
        "--ledger-template", default="{profile}_f{frame:03d}.entries.csv"
    )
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
