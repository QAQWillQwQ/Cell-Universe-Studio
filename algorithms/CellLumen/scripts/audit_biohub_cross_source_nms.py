#!/usr/bin/env python3
"""Audit cross-source Biohub candidate deduplication without changing inference.

Cell Lumen's Biohub rescue stages are cumulative: each stage copies every
earlier row and appends its own hypotheses.  This downstream audit reconstructs
those source labels from the verified cumulative prefixes, applies fast
cross-source non-maximum suppression, and measures sparse-GEFF recall.  GEFF is
used only after candidate selection and is never exposed to a generator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from biohub_kaggle_adapter import VOXEL_SCALE_TZYX, read_geff
from evaluate_biohub_cell_lumen import optimal_matches


SOURCE_NAMES = ("temporal_peak", "temporal_motion", "foreground_lobe", "dropout_peak")
ROW_FIELDS = ("file", "x", "y", "z", "majorRadius", "bRadius", "minorRadius")
SCALE_ZYX = np.asarray(VOXEL_SCALE_TZYX[1:], dtype=np.float64)


@dataclass(frozen=True)
class FrameCandidates:
    rows: dict[str, list[dict[str, str]]]
    physical_zyx: dict[str, np.ndarray]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def row_signature(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[field] for field in ROW_FIELDS)


def points(rows: list[dict[str, str]]) -> np.ndarray:
    voxel = np.asarray(
        [(float(row["z"]), float(row["y"]), float(row["x"])) for row in rows],
        dtype=np.float64,
    ).reshape((-1, 3))
    return voxel * SCALE_ZYX


def load_cumulative_frames(args: argparse.Namespace) -> tuple[dict[int, FrameCandidates], list[Path]]:
    roots = [
        ("baseline", args.baseline_root.resolve()),
        ("temporal_peak", args.temporal_peak_root.resolve()),
        ("temporal_motion", args.temporal_motion_root.resolve()),
        ("foreground_lobe", args.foreground_lobe_root.resolve()),
        ("dropout_peak", args.dropout_peak_root.resolve()),
    ]
    frames: dict[int, FrameCandidates] = {}
    source_files: list[Path] = []
    for frame in range(args.first_frame, args.last_frame + 1):
        cumulative: list[list[dict[str, str]]] = []
        for _, root in roots:
            path = root / f"t{frame:03d}.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            source_files.append(path)
            cumulative.append(read_rows(path))

        for index in range(len(cumulative) - 1):
            previous = cumulative[index]
            following = cumulative[index + 1]
            if len(following) < len(previous):
                raise ValueError(f"Cumulative stage shrank at frame {frame}, stage {index + 1}")
            if any(
                row_signature(left) != row_signature(right)
                for left, right in zip(previous, following)
            ):
                raise ValueError(f"Cumulative prefix changed at frame {frame}, stage {index + 1}")

        by_source: dict[str, list[dict[str, str]]] = {"baseline": cumulative[0]}
        for index, source in enumerate(SOURCE_NAMES, start=1):
            by_source[source] = cumulative[index][len(cumulative[index - 1]) :]
        frames[frame] = FrameCandidates(
            rows=by_source,
            physical_zyx={source: points(rows) for source, rows in by_source.items()},
        )
    return frames, source_files


def select_frame(
    frame: FrameCandidates,
    priority: tuple[str, ...],
    radius_um: float,
) -> tuple[np.ndarray, dict[str, int], dict[str, int]]:
    selected = frame.physical_zyx["baseline"].copy()
    kept = {"baseline": len(selected)}
    rejected = {"baseline": 0}
    for source in priority:
        candidates = frame.physical_zyx[source]
        if not len(candidates):
            kept[source] = 0
            rejected[source] = 0
            continue
        if len(selected):
            distances, _ = cKDTree(selected).query(candidates, k=1)
            keep_mask = distances >= radius_um
        else:
            keep_mask = np.ones(len(candidates), dtype=bool)
        retained = candidates[keep_mask]
        kept[source] = int(np.count_nonzero(keep_mask))
        rejected[source] = int(len(candidates) - kept[source])
        if len(retained):
            selected = np.concatenate((selected, retained), axis=0)
    return selected, kept, rejected


def sha256_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def audit(args: argparse.Namespace) -> dict[str, object]:
    if args.radius_um is None:
        radii = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0)
    else:
        radii = tuple(float(value) for value in args.radius_um.split(","))
    if any(radius < 0.0 for radius in radii):
        raise ValueError("NMS radii must be non-negative")

    frames, source_files = load_cumulative_frames(args)
    graph = read_geff(args.geff.resolve())
    gt_by_frame: dict[int, np.ndarray] = {}
    total_gt = 0
    for frame in range(args.first_frame, args.last_frame + 1):
        selected = np.asarray(graph["t"]) == frame
        gt = np.column_stack(
            (np.asarray(graph["z"])[selected], np.asarray(graph["y"])[selected], np.asarray(graph["x"])[selected])
        ).astype(np.float64)
        gt_by_frame[frame] = gt
        total_gt += len(gt)

    rows: list[dict[str, object]] = []
    for priority in itertools.permutations(SOURCE_NAMES):
        for radius in radii:
            total_selected = 0
            total_matched = 0
            kept_totals = {source: 0 for source in ("baseline",) + SOURCE_NAMES}
            rejected_totals = {source: 0 for source in ("baseline",) + SOURCE_NAMES}
            for frame_index, frame in frames.items():
                selected_physical, kept, rejected = select_frame(frame, priority, radius)
                selected_voxel = selected_physical / SCALE_ZYX
                matches, _ = optimal_matches(gt_by_frame[frame_index], selected_voxel, args.match_radius_um)
                total_selected += len(selected_voxel)
                total_matched += len(matches)
                for source, count in kept.items():
                    kept_totals[source] += count
                for source, count in rejected.items():
                    rejected_totals[source] += count
            row: dict[str, object] = {
                "priority": ">".join(priority),
                "radius_um": radius,
                "selected_candidates": total_selected,
                "sparse_gt_nodes": total_gt,
                "matched_sparse_gt": total_matched,
                "misses": total_gt - total_matched,
                "sparse_gt_recall": total_matched / total_gt if total_gt else float("nan"),
            }
            for source in ("baseline",) + SOURCE_NAMES:
                row[f"kept_{source}"] = kept_totals[source]
                row[f"rejected_{source}"] = rejected_totals[source]
            rows.append(row)

    rows.sort(key=lambda row: (int(row["misses"]), int(row["selected_candidates"]), str(row["priority"])))
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "cross_source_nms_grid.csv", rows)
    estimate = int(graph["metadata"]["extra"]["estimated_number_of_nodes"])
    best = rows[0]
    summary = {
        "schema": "biohub_cross_source_nms_audit_v1",
        "sample": args.geff.stem,
        "frame_interval": [args.first_frame, args.last_frame],
        "match_radius_um": args.match_radius_um,
        "tested_radii_um": list(radii),
        "tested_priorities": len(tuple(itertools.permutations(SOURCE_NAMES))),
        "cumulative_prefix_verified": True,
        "source_files_sha256": sha256_files(source_files),
        "sparse_gt_nodes": total_gt,
        "estimated_number_of_nodes": estimate,
        "best_operating_point": best,
        "ground_truth_used_for_candidate_generation": False,
        "ground_truth_used_for_downstream_audit": True,
        "legacy_outputs_modified": False,
        "important_limitation": (
            "Sparse GEFF can prove misses but cannot prove that unmatched candidates are false positives."
        ),
        "grid_csv": str(output_dir / "cross_source_nms_grid.csv"),
        "status": "PASS",
    }
    (output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--temporal-peak-root", type=Path, required=True)
    parser.add_argument("--temporal-motion-root", type=Path, required=True)
    parser.add_argument("--foreground-lobe-root", type=Path, required=True)
    parser.add_argument("--dropout-peak-root", type=Path, required=True)
    parser.add_argument("--geff", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=99)
    parser.add_argument("--match-radius-um", type=float, default=7.0)
    parser.add_argument("--radius-um", help="Optional comma-separated NMS radii")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.first_frame < 0 or args.last_frame < args.first_frame:
        raise ValueError("Invalid frame interval")
    print(json.dumps(audit(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
