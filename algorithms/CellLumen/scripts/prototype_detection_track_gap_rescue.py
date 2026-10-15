#!/usr/bin/env python3
"""Propose GT-blind centers for temporal gaps in Cell Lumen detections.

This prototype reads only detector CSVs and a raw-image candidate ledger that
was generated before validation.  Consecutive detector centers form short
tracks; a track that is not represented in the target frame may nominate one
nearby image candidate.  Human/CTC annotations are deliberately unsupported.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


@dataclass
class Center:
    x: float
    y: float
    z: float
    major: float

    def physical(self, z_scale: float) -> np.ndarray:
        return np.asarray((self.x, self.y, self.z * z_scale), dtype=np.float64)


@dataclass
class Candidate:
    x: float
    y: float
    z: float
    seed_x: float
    seed_y: float
    seed_z: float
    sigma: float
    span: float
    prominence: float
    snr: float
    scales: int
    voxels: int
    nearest_existing: float
    status: str

    @property
    def evidence(self) -> float:
        return (
            math.log1p(max(0.0, self.prominence))
            * math.log1p(max(0.0, self.snr))
            * math.sqrt(max(1, self.scales))
            * math.log1p(max(1, self.voxels))
        )

    def physical(self, z_scale: float) -> np.ndarray:
        return np.asarray((self.x, self.y, self.z * z_scale), dtype=np.float64)


def read_centers(path: Path) -> list[Center]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [
            Center(
                float(row["x"]),
                float(row["y"]),
                float(row["z"]),
                float(row["majorRadius"]),
            )
            for row in csv.DictReader(handle)
        ]


def read_candidates(path: Path) -> list[Candidate]:
    rows: list[Candidate] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["status"] in {
                "same_support_as_stronger_peak",
                "support_span_too_small",
            }:
                continue
            rows.append(
                Candidate(
                    float(row["centroid_x"]),
                    float(row["centroid_y"]),
                    float(row["centroid_z_raw"]),
                    float(row["seed_x"]),
                    float(row["seed_y"]),
                    float(row["seed_z_raw"]),
                    float(row["best_sigma_xy"]),
                    float(row["support_physical_span"]),
                    float(row["dog_prominence"]),
                    float(row["local_raw_snr"]),
                    int(row["persistent_scale_count"]),
                    int(row["support_voxels"]),
                    float(row["nearest_existing_distance"]),
                    row["status"],
                )
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, action="append", required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--z-scale", type=float, required=True)
    parser.add_argument("--max-link-motion", type=float, default=13.0)
    parser.add_argument("--min-track-length", type=int, default=3)
    parser.add_argument("--prediction-radius", type=float, default=20.0)
    parser.add_argument("--prediction-steps", type=float, default=1.0)
    parser.add_argument("--existing-radius-factor", type=float, default=0.85)
    parser.add_argument("--min-existing-distance", type=float, default=0.0)
    parser.add_argument("--proposal-nms-factor", type=float, default=0.70)
    parser.add_argument("--evidence-distance-weight", type=float, default=0.10)
    parser.add_argument("--max-proposals", type=int, default=128)
    args = parser.parse_args()

    if len(args.history) < args.min_track_length:
        raise ValueError("history has fewer frames than min-track-length")
    history = [read_centers(path) for path in args.history]
    target = read_centers(args.target)
    candidates = read_candidates(args.ledger)
    if not target or not candidates:
        raise ValueError("target centers and ledger candidates must be non-empty")

    tracks: list[list[Center]] = [[center] for center in history[0]]
    for frame in history[1:]:
        active_indices = [
            index for index, track in enumerate(tracks) if len(track) > 0
        ]
        left = np.asarray(
            [tracks[index][-1].physical(args.z_scale) for index in active_indices]
        )
        right = np.asarray([center.physical(args.z_scale) for center in frame])
        distances = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)
        left_index, right_index = linear_sum_assignment(distances)
        claimed: set[int] = set()
        next_tracks: list[list[Center]] = []
        for local_left, local_right in zip(left_index, right_index):
            if distances[local_left, local_right] > args.max_link_motion:
                continue
            track = tracks[active_indices[local_left]] + [frame[local_right]]
            next_tracks.append(track)
            claimed.add(int(local_right))
        for index, center in enumerate(frame):
            if index not in claimed:
                next_tracks.append([center])
        tracks = next_tracks

    tracks = [track for track in tracks if len(track) >= args.min_track_length]
    target_points = np.asarray(
        [center.physical(args.z_scale) for center in target], dtype=np.float64
    )
    target_tree = cKDTree(target_points)
    candidate_points = np.asarray(
        [candidate.physical(args.z_scale) for candidate in candidates],
        dtype=np.float64,
    )
    candidate_tree = cKDTree(candidate_points)
    median_major = float(np.median([center.major for center in target]))
    existing_radius = max(
        args.min_existing_distance,
        args.existing_radius_factor * max(1.0, median_major),
    )
    nms_radius = args.proposal_nms_factor * max(1.0, median_major)

    options: list[tuple[float, float, Candidate, int, np.ndarray]] = []
    for track_index, track in enumerate(tracks):
        positions = np.asarray(
            [center.physical(args.z_scale) for center in track], dtype=np.float64
        )
        deltas = np.diff(positions, axis=0)
        velocity = np.median(deltas, axis=0) if len(deltas) else np.zeros(3)
        prediction = positions[-1] + args.prediction_steps * velocity
        target_distance, _ = target_tree.query(prediction, k=1)
        if target_distance <= existing_radius:
            continue
        candidate_indices = candidate_tree.query_ball_point(
            prediction, args.prediction_radius
        )
        ranked: list[tuple[float, float, Candidate]] = []
        for candidate_index in candidate_indices:
            candidate = candidates[candidate_index]
            if candidate.nearest_existing < existing_radius:
                continue
            prediction_distance = float(
                np.linalg.norm(candidate_points[candidate_index] - prediction)
            )
            score = prediction_distance - args.evidence_distance_weight * math.log1p(
                candidate.evidence
            )
            ranked.append((score, prediction_distance, candidate))
        if ranked:
            score, prediction_distance, candidate = min(ranked)
            options.append(
                (score, prediction_distance, candidate, track_index, prediction)
            )

    options.sort(key=lambda option: (option[0], -option[2].evidence))
    kept: list[tuple[float, float, Candidate, int, np.ndarray]] = []
    for option in options:
        point = option[2].physical(args.z_scale)
        if any(
            np.linalg.norm(point - existing[2].physical(args.z_scale)) <= nms_radius
            for existing in kept
        ):
            continue
        kept.append(option)
        if len(kept) >= args.max_proposals:
            break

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
        "first_frame_index",
        "last_frame_index",
        "persistent_frame_count",
        "represented_frame_count",
        "target_touches_boundary",
        "elongated_support_observed",
        "status",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for component_id, (_, prediction_distance, candidate, track_index, _) in enumerate(kept):
            writer.writerow(
                {
                    "component_id": component_id,
                    "target_frame_index": len(history),
                    "target_label": f"track_{track_index}",
                    "x": candidate.x,
                    "y": candidate.y,
                    "z_raw": candidate.z,
                    "seed_x": candidate.seed_x,
                    "seed_y": candidate.seed_y,
                    "seed_z_raw": candidate.seed_z,
                    "target_sigma_xy": candidate.sigma,
                    "target_support_span": candidate.span,
                    "target_pca_aspect": 0.0,
                    "nearest_existing_distance": candidate.nearest_existing,
                    "mean_evidence_score": candidate.evidence,
                    "mean_link_cost": prediction_distance / max(1.0, args.prediction_radius),
                    "first_frame_index": 0,
                    "last_frame_index": len(history),
                    "persistent_frame_count": len(history),
                    "represented_frame_count": len(history),
                    "target_touches_boundary": 0,
                    "elongated_support_observed": 0,
                    "status": "detection_track_gap_diagnostic_only",
                }
            )
    print(
        f"history_frames={len(history)} complete_tracks={len(tracks)} "
        f"gap_options={len(options)} proposals={len(kept)} "
        f"median_major={median_major:.6g} existing_radius={existing_radius:.6g} "
        f"nms_radius={nms_radius:.6g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
