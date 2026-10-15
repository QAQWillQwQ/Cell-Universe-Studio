#!/usr/bin/env python3
"""Evaluate Cell Lumen shadow candidates against sparse Biohub GEFF labels.

This script is intentionally downstream of inference.  It never launches Cell
Lumen and never supplies GEFF coordinates to the detector.  Keeping inference
and evaluation in separate processes prevents accidental ground-truth leakage
while still making Biohub tuning reproducible.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from biohub_kaggle_adapter import VOXEL_SCALE_TZYX, image_array, read_geff


@dataclass(frozen=True)
class Candidate:
    frame: int
    candidate_id: int
    hypothesis: str
    source_seed_label: int
    is_primary: bool
    conflict_group: int
    z: float
    y: float
    x: float
    voxel_count: int
    mean_intensity: float

    @property
    def zyx(self) -> np.ndarray:
        return np.asarray((self.z, self.y, self.x), dtype=np.float64)


def parse_frame_index(value: str) -> int:
    value = value.strip()
    if value.startswith("t"):
        value = value[1:]
    return int(value)


def read_candidates(path: Path, mode: str) -> list[Candidate]:
    candidates: list[Candidate] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            hypothesis = row["hypothesis"]
            is_primary = row["is_primary_component"] == "1"
            if mode == "primary_split" and not (hypothesis == "split" and is_primary):
                continue
            if mode == "all_split" and hypothesis != "split":
                continue
            if mode == "merged" and hypothesis != "merged":
                continue
            candidates.append(
                Candidate(
                    frame=parse_frame_index(row["frame"]),
                    candidate_id=int(row["candidate_id"]),
                    hypothesis=hypothesis,
                    source_seed_label=int(row["source_seed_label"]),
                    is_primary=is_primary,
                    conflict_group=int(row["conflict_group"]),
                    z=float(row["center_z_voxel"]),
                    y=float(row["center_y"]),
                    x=float(row["center_x"]),
                    voxel_count=int(row["voxel_count"]),
                    mean_intensity=float(row["mean_intensity"]),
                )
            )
    return candidates


def read_final_cells(path: Path, frame: int) -> list[Candidate]:
    """Read the final CSV emitted by the Cell Genesis Studio entry point."""
    candidates: list[Candidate] = []
    with path.open(newline="") as handle:
        for candidate_id, row in enumerate(csv.DictReader(handle), start=1):
            candidates.append(
                Candidate(
                    frame=frame,
                    candidate_id=candidate_id,
                    hypothesis="final",
                    source_seed_label=-1,
                    is_primary=True,
                    conflict_group=-1,
                    z=float(row["z"]),
                    y=float(row["y"]),
                    x=float(row["x"]),
                    voxel_count=0,
                    mean_intensity=math.nan,
                )
            )
    return candidates


def read_ultrack_tracks(path: Path) -> dict[int, list[Candidate]]:
    """Read selected Ultrack nodes without treating track IDs as detections."""
    candidates: dict[int, list[Candidate]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(row["t"])
            candidates.setdefault(frame, []).append(
                Candidate(
                    frame=frame,
                    candidate_id=int(row["id"]),
                    hypothesis="ultrack_selected",
                    source_seed_label=-1,
                    is_primary=True,
                    conflict_group=-1,
                    z=float(row["z"]),
                    y=float(row["y"]),
                    x=float(row["x"]),
                    voxel_count=0,
                    mean_intensity=math.nan,
                )
            )
    return candidates


def physical_distances(a_zyx: np.ndarray, b_zyx: np.ndarray) -> np.ndarray:
    if len(a_zyx) == 0 or len(b_zyx) == 0:
        return np.empty((len(a_zyx), len(b_zyx)), dtype=np.float64)
    scale = np.asarray(VOXEL_SCALE_TZYX[1:], dtype=np.float64)
    delta = (a_zyx[:, None, :] - b_zyx[None, :, :]) * scale
    return np.linalg.norm(delta, axis=2)


def optimal_matches(
    gt_zyx: np.ndarray,
    candidate_zyx: np.ndarray,
    radius_um: float,
) -> tuple[list[tuple[int, int, float]], np.ndarray]:
    distances = physical_distances(gt_zyx, candidate_zyx)
    if not len(gt_zyx) or not len(candidate_zyx):
        return [], distances

    # A very large invalid cost makes the assignment maximize the number of
    # radius-valid pairs first, then minimize physical distance among them.
    invalid_cost = 1_000_000.0
    cost = np.where(distances <= radius_um, distances, invalid_cost + distances)
    gt_indices, candidate_indices = linear_sum_assignment(cost)
    matches = [
        (int(gt_index), int(candidate_index), float(distances[gt_index, candidate_index]))
        for gt_index, candidate_index in zip(gt_indices, candidate_indices)
        if distances[gt_index, candidate_index] <= radius_um
    ]
    return matches, distances


def nearest_other_distances(points_zyx: np.ndarray) -> np.ndarray:
    if len(points_zyx) < 2:
        return np.full(len(points_zyx), np.inf, dtype=np.float64)
    distances = physical_distances(points_zyx, points_zyx)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


def nearest_temporal_distance(
    candidate: Candidate,
    other_frame: Iterable[Candidate],
) -> float:
    other = list(other_frame)
    if not other:
        return math.inf
    distances = physical_distances(
        candidate.zyx.reshape(1, 3),
        np.asarray([item.zyx for item in other]),
    )
    return float(distances.min())


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_preview(
    volume: np.ndarray,
    candidates: list[Candidate],
    gt_zyx: np.ndarray,
    matched_gt: set[int],
    output: Path,
    frame: int,
) -> None:
    import matplotlib.pyplot as plt

    dz, dy, dx = VOXEL_SCALE_TZYX[1:]
    low, high = np.quantile(volume, (0.01, 0.999))
    candidate_zyx = np.asarray([candidate.zyx for candidate in candidates]).reshape((-1, 3))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    axes[0].imshow(
        volume.max(axis=0),
        cmap="gray",
        vmin=low,
        vmax=high,
        extent=(0, volume.shape[2] * dx, volume.shape[1] * dy, 0),
    )
    axes[1].imshow(
        volume.max(axis=1),
        cmap="gray",
        vmin=low,
        vmax=high,
        extent=(0, volume.shape[2] * dx, volume.shape[0] * dz, 0),
        aspect="auto",
    )
    axes[2].imshow(
        volume.max(axis=2),
        cmap="gray",
        vmin=low,
        vmax=high,
        extent=(0, volume.shape[1] * dy, volume.shape[0] * dz, 0),
        aspect="auto",
    )
    axes[0].set(title="XY max projection", xlabel="x (um)", ylabel="y (um)")
    axes[1].set(title="XZ max projection", xlabel="x (um)", ylabel="z (um)")
    axes[2].set(title="YZ max projection", xlabel="y (um)", ylabel="z (um)")

    if len(candidate_zyx):
        z, y, x = candidate_zyx.T
        axes[0].scatter(x * dx, y * dy, s=7, c="#00e5ff", alpha=0.65, label="candidate")
        axes[1].scatter(x * dx, z * dz, s=7, c="#00e5ff", alpha=0.65)
        axes[2].scatter(y * dy, z * dz, s=7, c="#00e5ff", alpha=0.65)

    if len(gt_zyx):
        matched = np.asarray([index in matched_gt for index in range(len(gt_zyx))])
        for selected, color, marker, label in (
            (matched, "#39ff14", "o", "matched sparse GT"),
            (~matched, "#ff2d55", "x", "unmatched sparse GT"),
        ):
            if not selected.any():
                continue
            z, y, x = gt_zyx[selected].T
            axes[0].scatter(x * dx, y * dy, s=60, facecolors="none" if marker == "o" else color,
                            edgecolors=color, marker=marker, linewidths=1.5, label=label)
            axes[1].scatter(x * dx, z * dz, s=60, facecolors="none" if marker == "o" else color,
                            edgecolors=color, marker=marker, linewidths=1.5)
            axes[2].scatter(y * dy, z * dz, s=60, facecolors="none" if marker == "o" else color,
                            edgecolors=color, marker=marker, linewidths=1.5)
    axes[0].legend(loc="upper right", fontsize=7)
    fig.suptitle(
        f"t={frame:03d}: candidates={len(candidates)}, sparse GT={len(gt_zyx)}, "
        f"matched={len(matched_gt)}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def evaluate(args: argparse.Namespace) -> dict[str, object]:
    sample = args.sample.resolve()
    geff = args.geff.resolve()
    if args.mode == "tracks_csv":
        if args.tracks_csv is None:
            raise ValueError("--tracks-csv is required when --mode=tracks_csv")
        candidate_root = args.tracks_csv.resolve()
    elif args.mode == "final_csv":
        if args.final_root is None:
            raise ValueError("--final-root is required when --mode=final_csv")
        candidate_root = args.final_root.resolve()
    else:
        if args.shadow_root is None:
            raise ValueError("--shadow-root is required for shadow candidate modes")
        candidate_root = args.shadow_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    image = image_array(sample)
    graph = read_geff(geff)

    candidates_by_frame: dict[int, list[Candidate]] = {}
    candidate_files: list[Path] = []
    if args.mode == "tracks_csv":
        if not candidate_root.is_file():
            raise FileNotFoundError(f"Missing Ultrack tracks CSV: {candidate_root}")
        all_tracks = read_ultrack_tracks(candidate_root)
        candidate_files.append(candidate_root)
        for frame in range(args.first_frame, args.last_frame + 1):
            candidates_by_frame[frame] = all_tracks.get(frame, [])
    else:
        for frame in range(args.first_frame, args.last_frame + 1):
            candidate_path = (
                candidate_root / f"t{frame:03d}.csv"
                if args.mode == "final_csv"
                else candidate_root / f"t{frame:03d}" / "candidates.csv"
            )
            if not candidate_path.is_file():
                raise FileNotFoundError(f"Missing candidate file: {candidate_path}")
            candidate_files.append(candidate_path)
            candidates_by_frame[frame] = (
                read_final_cells(candidate_path, frame)
                if args.mode == "final_csv"
                else read_candidates(candidate_path, args.mode)
            )

    candidate_digest = hashlib.sha256()
    for candidate_file in candidate_files:
        candidate_digest.update(candidate_file.name.encode("utf-8"))
        candidate_digest.update(candidate_file.read_bytes())

    frame_rows: list[dict[str, object]] = []
    unmatched_rows: list[dict[str, object]] = []
    support_rows: list[dict[str, object]] = []
    total_gt = 0
    total_matches = 0
    total_candidates = 0

    for frame in range(args.first_frame, args.last_frame + 1):
        candidates = candidates_by_frame[frame]
        candidate_zyx = np.asarray([candidate.zyx for candidate in candidates]).reshape((-1, 3))
        selected_gt = np.asarray(graph["t"]) == frame
        gt_ids = np.asarray(graph["ids"])[selected_gt]
        gt_zyx = np.column_stack(
            (
                np.asarray(graph["z"])[selected_gt],
                np.asarray(graph["y"])[selected_gt],
                np.asarray(graph["x"])[selected_gt],
            )
        ).astype(np.float64)
        matches, distances = optimal_matches(gt_zyx, candidate_zyx, args.match_radius_um)
        matched_gt = {gt_index for gt_index, _, _ in matches}
        nearest_other = nearest_other_distances(candidate_zyx)
        close_3 = int(np.count_nonzero(nearest_other < 3.0))
        close_5 = int(np.count_nonzero(nearest_other < 5.0))
        close_7 = int(np.count_nonzero(nearest_other < 7.0))

        for gt_index, gt_id in enumerate(gt_ids):
            if gt_index in matched_gt:
                continue
            nearest = float(distances[gt_index].min()) if distances.shape[1] else math.inf
            z, y, x = gt_zyx[gt_index]
            unmatched_rows.append(
                {
                    "frame": frame,
                    "gt_id": int(gt_id),
                    "gt_z": z,
                    "gt_y": y,
                    "gt_x": x,
                    "nearest_candidate_um": nearest,
                }
            )

        previous = candidates_by_frame.get(frame - 1, [])
        following = candidates_by_frame.get(frame + 1, [])
        supported_previous = 0
        supported_following = 0
        supported_either = 0
        supported_both = 0
        for candidate in candidates:
            previous_um = nearest_temporal_distance(candidate, previous)
            following_um = nearest_temporal_distance(candidate, following)
            has_previous = previous_um <= args.temporal_radius_um
            has_following = following_um <= args.temporal_radius_um
            supported_previous += int(has_previous)
            supported_following += int(has_following)
            supported_either += int(has_previous or has_following)
            supported_both += int(has_previous and has_following)
            support_rows.append(
                {
                    "frame": frame,
                    "candidate_id": candidate.candidate_id,
                    "z": candidate.z,
                    "y": candidate.y,
                    "x": candidate.x,
                    "voxel_count": candidate.voxel_count,
                    "mean_intensity": candidate.mean_intensity,
                    "nearest_previous_um": previous_um,
                    "nearest_following_um": following_um,
                    "supported_previous": int(has_previous),
                    "supported_following": int(has_following),
                }
            )

        frame_rows.append(
            {
                "frame": frame,
                "candidates": len(candidates),
                "sparse_gt": len(gt_zyx),
                "matched_sparse_gt": len(matches),
                "sparse_gt_recall": len(matches) / len(gt_zyx) if len(gt_zyx) else math.nan,
                "mean_match_um": float(np.mean([match[2] for match in matches])) if matches else math.nan,
                "max_match_um": float(np.max([match[2] for match in matches])) if matches else math.nan,
                "candidate_nearest_neighbor_lt_3um": close_3,
                "candidate_nearest_neighbor_lt_5um": close_5,
                "candidate_nearest_neighbor_lt_7um": close_7,
                "temporal_support_previous": supported_previous,
                "temporal_support_following": supported_following,
                "temporal_support_either": supported_either,
                "temporal_support_both": supported_both,
            }
        )
        total_gt += len(gt_zyx)
        total_matches += len(matches)
        total_candidates += len(candidates)

        if args.write_previews:
            write_preview(
                np.asarray(image[frame]),
                candidates,
                gt_zyx,
                matched_gt,
                output_dir / "previews" / f"t{frame:03d}_audit.png",
                frame,
            )

    write_csv(output_dir / "frame_metrics.csv", list(frame_rows[0]), frame_rows)
    write_csv(
        output_dir / "unmatched_sparse_gt.csv",
        ["frame", "gt_id", "gt_z", "gt_y", "gt_x", "nearest_candidate_um"],
        unmatched_rows,
    )
    write_csv(
        output_dir / "candidate_temporal_support.csv",
        [
            "frame",
            "candidate_id",
            "z",
            "y",
            "x",
            "voxel_count",
            "mean_intensity",
            "nearest_previous_um",
            "nearest_following_um",
            "supported_previous",
            "supported_following",
        ],
        support_rows,
    )
    summary = {
        "schema": "biohub_cell_lumen_sparse_gt_evaluation_v1",
        "sample": sample.stem,
        "source_zarr": str(sample),
        "source_geff": str(geff),
        "candidate_root": str(candidate_root),
        "candidate_files_sha256": candidate_digest.hexdigest(),
        "candidate_mode": args.mode,
        "frame_interval": [args.first_frame, args.last_frame],
        "match_radius_um": args.match_radius_um,
        "temporal_radius_um": args.temporal_radius_um,
        "voxel_scale_zyx_um": list(VOXEL_SCALE_TZYX[1:]),
        "total_candidates": total_candidates,
        "sparse_gt_nodes": total_gt,
        "matched_sparse_gt_nodes": total_matches,
        "sparse_gt_recall": total_matches / total_gt if total_gt else math.nan,
        "unmatched_sparse_gt_nodes": total_gt - total_matches,
        "important_limitation": (
            "GEFF annotations are sparse. Unmatched GT proves a miss, but an unmatched "
            "candidate is not automatically a false positive."
        ),
        "inference_ground_truth_leakage": False,
        "frame_metrics": str(output_dir / "frame_metrics.csv"),
        "unmatched_gt": str(output_dir / "unmatched_sparse_gt.csv"),
        "candidate_temporal_support": str(output_dir / "candidate_temporal_support.csv"),
        "status": "PASS",
    }
    (output_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--geff", type=Path, required=True)
    parser.add_argument("--shadow-root", type=Path)
    parser.add_argument("--final-root", type=Path)
    parser.add_argument("--tracks-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=19)
    parser.add_argument(
        "--mode",
        choices=("primary_split", "all_split", "merged", "final_csv", "tracks_csv"),
        default="primary_split",
    )
    parser.add_argument("--match-radius-um", type=float, default=7.0)
    parser.add_argument("--temporal-radius-um", type=float, default=7.0)
    parser.add_argument("--write-previews", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.first_frame < 0 or args.last_frame < args.first_frame:
        raise ValueError("Invalid frame interval")
    result = evaluate(args)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
