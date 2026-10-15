#!/usr/bin/env python3
"""Build GT-blind target-centric temporal proposals from saved image ledgers.

The input ledgers must be generated before any annotation audit.  Each target
candidate is checked independently in neighboring raw-image ledgers, avoiding
the score-order conflicts of a global greedy tracker.  This prototype never
opens GT, SEG, TRA, or lineage files.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Entry:
    seed_x: float
    seed_y: float
    seed_z: float
    x: float
    y: float
    z: float
    sigma: float
    prominence: float
    snr: float
    scales: int
    voxels: int
    span: float
    aspect: float
    nearest_existing: float
    boundary: bool
    represented: bool
    status: str

    @property
    def evidence(self) -> float:
        return (
            math.log1p(max(0.0, self.prominence))
            * math.log1p(max(0.0, self.snr))
            * math.sqrt(max(1, self.scales))
            * math.log1p(max(1, self.voxels))
        )


def read_entries(path: Path) -> list[Entry]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = []
        for row in csv.DictReader(handle):
            rows.append(
                Entry(
                    float(row["seed_x"]),
                    float(row["seed_y"]),
                    float(row["seed_z_raw"]),
                    float(row["centroid_x"]),
                    float(row["centroid_y"]),
                    float(row["centroid_z_raw"]),
                    float(row["best_sigma_xy"]),
                    float(row["dog_prominence"]),
                    float(row["local_raw_snr"]),
                    int(row["persistent_scale_count"]),
                    int(row["support_voxels"]),
                    float(row["support_physical_span"]),
                    float(row["pca_aspect"]),
                    float(row["nearest_existing_distance"]),
                    row["support_touches_boundary"] == "1",
                    row["represented_by_existing"] == "1",
                    row["status"],
                )
            )
    return rows


def elongated(entry: Entry) -> bool:
    return entry.aspect >= 3.0 or (
        entry.sigma > 0.0 and entry.span >= 5.0 * entry.sigma
    )


def eligible(entry: Entry, args: argparse.Namespace) -> bool:
    values = (
        entry.seed_x,
        entry.seed_y,
        entry.seed_z,
        entry.x,
        entry.y,
        entry.z,
        entry.sigma,
        entry.prominence,
        entry.snr,
        entry.span,
        entry.aspect,
    )
    if not all(math.isfinite(value) for value in values):
        return False
    if (
        entry.voxels < args.min_support_voxels
        or entry.prominence < args.min_dog_prominence
        or entry.snr < args.min_local_snr
    ):
        return False
    if entry.status == "support_too_large" and not (
        entry.boundary or elongated(entry)
    ):
        return False
    return entry.status not in {
        "support_span_too_small",
        "same_support_as_stronger_peak",
    }


def distance(left: Entry, right: Entry, z_scale: float) -> float:
    return math.dist(
        (left.x, left.y, left.z * z_scale),
        (right.x, right.y, right.z * z_scale),
    )


def compatible(
    target: Entry,
    other: Entry,
    frame_gap: int,
    z_scale: float,
    args: argparse.Namespace,
) -> tuple[bool, float]:
    if target.sigma > 0.0 and other.sigma > 0.0:
        ratio = other.sigma / target.sigma
        if ratio < args.min_scale_ratio or ratio > args.max_scale_ratio:
            return False, math.inf
    target_span = max(target.span, 2.0 * target.sigma)
    other_span = max(other.span, 2.0 * other.sigma)
    if target_span > 0.0 and other_span > 0.0:
        ratio = other_span / target_span
        if ratio < args.min_span_ratio or ratio > args.max_span_ratio:
            return False, math.inf
    if target.aspect > 0.0 and other.aspect > 0.0:
        if abs(math.log(other.aspect / target.aspect)) > args.max_aspect_log_change:
            return False, math.inf
    motion_limit = (
        args.max_motion_physical * frame_gap
        + args.support_span_motion_factor * min(target_span, other_span)
    )
    measured = distance(target, other, z_scale)
    return measured <= motion_limit, measured / max(1.0e-6, motion_limit)


def proposal_distance(left: dict[str, object], right: dict[str, object], z_scale: float) -> float:
    centroid = math.dist(
        (float(left["x"]), float(left["y"]), float(left["z"]) * z_scale),
        (float(right["x"]), float(right["y"]), float(right["z"]) * z_scale),
    )
    seed = math.dist(
        (
            float(left["seed_x"]),
            float(left["seed_y"]),
            float(left["seed_z"]) * z_scale,
        ),
        (
            float(right["seed_x"]),
            float(right["seed_y"]),
            float(right["seed_z"]) * z_scale,
        ),
    )
    return min(centroid, seed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--z-scale", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, action="append", required=True)
    parser.add_argument("--min-persistent-frames", type=int, default=4)
    parser.add_argument("--min-represented-neighbor-frames", type=int, default=1)
    parser.add_argument("--max-proposals", type=int, default=512)
    parser.add_argument("--min-support-voxels", type=int, default=8)
    parser.add_argument("--min-dog-prominence", type=float, default=0.25)
    parser.add_argument("--min-local-snr", type=float, default=0.25)
    parser.add_argument("--max-motion-physical", type=float, default=12.0)
    parser.add_argument("--support-span-motion-factor", type=float, default=0.35)
    parser.add_argument("--min-scale-ratio", type=float, default=0.35)
    parser.add_argument("--max-scale-ratio", type=float, default=2.85)
    parser.add_argument("--min-span-ratio", type=float, default=0.20)
    parser.add_argument("--max-span-ratio", type=float, default=5.0)
    parser.add_argument("--max-aspect-log-change", type=float, default=1.25)
    parser.add_argument("--min-target-merge-distance", type=float, default=3.0)
    parser.add_argument("--target-merge-span-factor", type=float, default=0.20)
    parser.add_argument("--min-nearest-existing-distance", type=float, default=0.0)
    parser.add_argument("--max-trajectory-residual", type=float, default=float("inf"))
    args = parser.parse_args()

    frames = [
        [entry for entry in read_entries(path) if eligible(entry, args)]
        for path in args.ledger
    ]
    positions = [
        np.asarray(
            [(entry.x, entry.y, entry.z * args.z_scale) for entry in frame],
            dtype=np.float64,
        )
        for frame in frames
    ]
    trees = [cKDTree(points) if len(points) else None for points in positions]
    if not 0 <= args.target_index < len(frames):
        raise ValueError("target index outside ledger sequence")
    candidates: list[dict[str, object]] = []
    for target in frames[args.target_index]:
        if target.represented:
            continue
        # The ledger is intentionally permissive.  For promotion experiments,
        # allow an image-profile-derived exclusion radius around already
        # published centers so nearby texture peaks cannot consume the rescue
        # budget.  A value of zero preserves the original observer behavior.
        if target.nearest_existing < args.min_nearest_existing_distance:
            continue
        persistent = 1
        represented = 0
        costs: list[float] = []
        linked_samples: list[tuple[float, np.ndarray]] = [
            (
                float(args.target_index),
                np.asarray(
                    (target.x, target.y, target.z * args.z_scale),
                    dtype=np.float64,
                ),
            )
        ]
        for frame_index, frame in enumerate(frames):
            if frame_index == args.target_index:
                continue
            frame_gap = abs(frame_index - args.target_index)
            compatible_entries: list[tuple[float, Entry]] = []
            target_span = max(target.span, 2.0 * target.sigma)
            broad_radius = (
                args.max_motion_physical * frame_gap
                + args.support_span_motion_factor * target_span
            )
            tree = trees[frame_index]
            neighbor_indices = [] if tree is None else tree.query_ball_point(
                (target.x, target.y, target.z * args.z_scale), broad_radius
            )
            for other_index in neighbor_indices:
                other = frame[other_index]
                accepted, cost = compatible(
                    target, other, frame_gap, args.z_scale, args
                )
                if accepted:
                    compatible_entries.append((cost, other))
            if not compatible_entries:
                continue
            persistent += 1
            best_cost, best_other = min(
                compatible_entries, key=lambda item: item[0]
            )
            costs.append(best_cost)
            linked_samples.append(
                (
                    float(frame_index),
                    np.asarray(
                        (
                            best_other.x,
                            best_other.y,
                            best_other.z * args.z_scale,
                        ),
                        dtype=np.float64,
                    ),
                )
            )
            if any(other.represented for _, other in compatible_entries):
                represented += 1
        if persistent < args.min_persistent_frames:
            continue
        if represented < args.min_represented_neighbor_frames:
            continue
        sample_times = np.asarray(
            [sample[0] for sample in linked_samples], dtype=np.float64
        )
        sample_points = np.asarray(
            [sample[1] for sample in linked_samples], dtype=np.float64
        )
        design = np.column_stack((sample_times, np.ones_like(sample_times)))
        fitted = design @ np.linalg.lstsq(
            design, sample_points, rcond=None
        )[0]
        trajectory_residual = float(
            np.sqrt(np.mean(np.sum((sample_points - fitted) ** 2, axis=1)))
        )
        if trajectory_residual > args.max_trajectory_residual:
            continue
        candidates.append(
            {
                "x": target.x,
                "y": target.y,
                "z": target.z,
                "seed_x": target.seed_x,
                "seed_y": target.seed_y,
                "seed_z": target.seed_z,
                "sigma": target.sigma,
                "span": target.span,
                "aspect": target.aspect,
                "nearest_existing": target.nearest_existing,
                "evidence": target.evidence,
                "persistent": persistent,
                "represented": represented,
                "mean_cost": sum(costs) / max(1, len(costs)),
                "trajectory_residual": trajectory_residual,
                "boundary": target.boundary,
            }
        )

    candidates.sort(
        key=lambda row: (
            -int(row["represented"]),
            -int(row["persistent"]),
            float(row["trajectory_residual"]),
            -float(row["nearest_existing"]),
            -float(row["evidence"]),
            float(row["mean_cost"]),
        )
    )
    kept: list[dict[str, object]] = []
    for candidate in candidates:
        merge_distance = max(
            args.min_target_merge_distance,
            args.target_merge_span_factor * float(candidate["span"]),
        )
        if any(
            proposal_distance(candidate, existing, args.z_scale) <= merge_distance
            for existing in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) >= args.max_proposals:
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "component_id",
        "target_frame_index",
        "target_label",
        "x",
        "y",
        "z_raw",
        "seed_x",
        "seed_y",
        "seed_z_raw",
        "target_sigma_xy",
        "target_support_span",
        "target_pca_aspect",
        "nearest_existing_distance",
        "mean_evidence_score",
        "mean_link_cost",
        "trajectory_residual",
        "first_frame_index",
        "last_frame_index",
        "persistent_frame_count",
        "represented_frame_count",
        "target_touches_boundary",
        "elongated_support_observed",
        "status",
    ]
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for component_id, row in enumerate(kept):
            writer.writerow(
                {
                    "component_id": component_id,
                    "target_frame_index": args.target_index,
                    "target_label": args.ledger[args.target_index].stem,
                    "x": row["x"],
                    "y": row["y"],
                    "z_raw": row["z"],
                    "seed_x": row["seed_x"],
                    "seed_y": row["seed_y"],
                    "seed_z_raw": row["seed_z"],
                    "target_sigma_xy": row["sigma"],
                    "target_support_span": row["span"],
                    "target_pca_aspect": row["aspect"],
                    "nearest_existing_distance": row["nearest_existing"],
                    "mean_evidence_score": row["evidence"],
                    "mean_link_cost": row["mean_cost"],
                    "trajectory_residual": row["trajectory_residual"],
                    "first_frame_index": 0,
                    "last_frame_index": len(frames) - 1,
                    "persistent_frame_count": row["persistent"],
                    "represented_frame_count": row["represented"],
                    "target_touches_boundary": int(bool(row["boundary"])),
                    "elongated_support_observed": int(float(row["aspect"]) >= 3.0),
                    "status": "target_centric_persistent_support_diagnostic_only",
                }
            )
    print(
        f"target_candidates={len(candidates)} proposals={len(kept)} "
        f"min_persistent={args.min_persistent_frames} "
        f"min_represented_neighbor={args.min_represented_neighbor_frames}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
