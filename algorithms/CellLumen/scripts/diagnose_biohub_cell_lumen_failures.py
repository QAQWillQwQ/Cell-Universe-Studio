#!/usr/bin/env python3
"""Characterize Biohub Cell Lumen misses without leaking GT into inference.

The detector must run before this script. GEFF coordinates are used only to
measure completed outputs and image-derived failure features. This separation
keeps diagnostic tuning reproducible without turning annotations into seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt

from biohub_kaggle_adapter import VOXEL_SCALE_TZYX, image_array, read_geff
from evaluate_biohub_cell_lumen import (
    Candidate,
    optimal_matches,
    read_candidates,
    read_final_cells,
)


SCALE_ZYX = np.asarray(VOXEL_SCALE_TZYX[1:], dtype=np.float64)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def physical_boundary_distance(point_zyx: np.ndarray, shape_zyx: tuple[int, ...]) -> float:
    lower = point_zyx * SCALE_ZYX
    upper = (np.asarray(shape_zyx, dtype=np.float64) - 1.0 - point_zyx) * SCALE_ZYX
    return float(np.min(np.concatenate((lower, upper))))


def clipped_box(
    point_zyx: np.ndarray,
    shape_zyx: tuple[int, ...],
    radius_um: float,
) -> tuple[tuple[slice, slice, slice], np.ndarray]:
    radius_voxels = np.ceil(radius_um / SCALE_ZYX).astype(int)
    center = np.rint(point_zyx).astype(int)
    starts = np.maximum(0, center - radius_voxels)
    stops = np.minimum(np.asarray(shape_zyx), center + radius_voxels + 1)
    slices = tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))
    coordinates = np.indices(tuple(stops - starts), dtype=np.float64)
    coordinates += starts.reshape((3, 1, 1, 1))
    delta = (coordinates - point_zyx.reshape((3, 1, 1, 1))) * SCALE_ZYX.reshape((3, 1, 1, 1))
    within = np.sqrt(np.sum(delta * delta, axis=0)) <= radius_um
    return slices, within


def local_signal_features(
    volume: np.ndarray,
    point_zyx: np.ndarray,
    frame_sorted_pixels: np.ndarray,
    radius_um: float,
) -> dict[str, object]:
    slices, within = clipped_box(point_zyx, volume.shape, radius_um)
    values = np.asarray(volume[slices])[within]
    max_value = float(values.max())
    mean_value = float(values.mean())
    local = np.asarray(volume[slices], dtype=np.float64)
    masked = np.where(within, local, -np.inf)
    local_peak = np.asarray(np.unravel_index(int(np.argmax(masked)), masked.shape), dtype=int)
    starts = np.asarray([part.start for part in slices], dtype=int)
    peak_zyx = starts + local_peak
    peak_percentile = float(
        np.searchsorted(frame_sorted_pixels, max_value, side="right") / len(frame_sorted_pixels)
    )
    return {
        "raw_local_max": max_value,
        "raw_local_mean": mean_value,
        "raw_local_max_frame_percentile": peak_percentile,
        "raw_local_max_z": int(peak_zyx[0]),
        "raw_local_max_y": int(peak_zyx[1]),
        "raw_local_max_x": int(peak_zyx[2]),
        "raw_local_max_on_outer_shell": int(
            np.any(peak_zyx == 0) or np.any(peak_zyx == np.asarray(volume.shape) - 1)
        ),
    }


def matched_indices(
    gt_zyx: np.ndarray,
    candidates: list[Candidate],
    radius_um: float,
) -> tuple[set[int], np.ndarray]:
    candidate_zyx = np.asarray([candidate.zyx for candidate in candidates]).reshape((-1, 3))
    matches, distances = optimal_matches(gt_zyx, candidate_zyx, radius_um)
    return {gt_index for gt_index, _, _ in matches}, distances


def nearest_distance(distances: np.ndarray, index: int) -> float:
    return float(distances[index].min()) if distances.shape[1] else math.inf


def candidate_density_features(
    point_zyx: np.ndarray,
    candidates: list[Candidate],
) -> dict[str, object]:
    """Measure local center crowding around one GT point for diagnostics only."""
    if not candidates:
        return {
            "second_nearest_final_candidate_um": math.inf,
            "final_candidates_within_7um": 0,
            "final_candidates_within_10um": 0,
            "final_candidates_within_15um": 0,
            "final_candidates_within_20um": 0,
        }
    candidate_zyx = np.asarray([candidate.zyx for candidate in candidates])
    distances = np.linalg.norm((candidate_zyx - point_zyx) * SCALE_ZYX, axis=1)
    ordered = np.sort(distances)
    return {
        "second_nearest_final_candidate_um": float(ordered[1])
        if len(ordered) > 1
        else math.inf,
        "final_candidates_within_7um": int(np.count_nonzero(distances <= 7.0)),
        "final_candidates_within_10um": int(np.count_nonzero(distances <= 10.0)),
        "final_candidates_within_15um": int(np.count_nonzero(distances <= 15.0)),
        "final_candidates_within_20um": int(np.count_nonzero(distances <= 20.0)),
    }


def graph_components(graph: dict[str, object]) -> dict[int, int]:
    """Assign stable component ids to the sparse GT graph for failure grouping."""
    ids = [int(value) for value in np.asarray(graph["ids"])]
    parent = {node_id: node_id for node_id in ids}

    def find(node_id: int) -> int:
        while parent[node_id] != node_id:
            parent[node_id] = parent[parent[node_id]]
            node_id = parent[node_id]
        return node_id

    for source, target in np.asarray(graph["edges"]):
        source_root = find(int(source))
        target_root = find(int(target))
        if source_root != target_root:
            parent[max(source_root, target_root)] = min(source_root, target_root)
    roots = sorted({find(node_id) for node_id in ids})
    root_to_component = {root: index + 1 for index, root in enumerate(roots)}
    return {node_id: root_to_component[find(node_id)] for node_id in ids}


def diagnose(args: argparse.Namespace) -> dict[str, object]:
    sample = args.sample.resolve()
    geff = args.geff.resolve()
    shadow_root = args.shadow_root.resolve()
    final_root = args.final_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    image = image_array(sample)
    graph = read_geff(geff)
    gt_components = graph_components(graph)
    rows: list[dict[str, object]] = []
    categories: Counter[str] = Counter()

    for frame in range(args.first_frame, args.last_frame + 1):
        selected = np.asarray(graph["t"]) == frame
        gt_ids = np.asarray(graph["ids"])[selected]
        gt_zyx = np.column_stack(
            tuple(np.asarray(graph[axis])[selected] for axis in ("z", "y", "x"))
        ).astype(np.float64)

        shadow_dir = shadow_root / f"t{frame:03d}"
        shadow_candidates = read_candidates(shadow_dir / "candidates.csv", "primary_split")
        final_candidates = read_final_cells(final_root / f"t{frame:03d}.csv", frame)
        shadow_matched, shadow_distances = matched_indices(
            gt_zyx, shadow_candidates, args.match_radius_um
        )
        final_matched, final_distances = matched_indices(
            gt_zyx, final_candidates, args.match_radius_um
        )

        volume = np.asarray(image[frame])
        sorted_pixels = np.sort(volume.reshape(-1))
        foreground = tifffile.imread(shadow_dir / "foreground.tif") != 0
        split_labels = tifffile.imread(shadow_dir / "split_labels.tif")
        distance_to_foreground = distance_transform_edt(~foreground, sampling=SCALE_ZYX)

        for gt_index, (gt_id, point_zyx) in enumerate(zip(gt_ids, gt_zyx)):
            rounded = np.clip(
                np.rint(point_zyx).astype(int),
                0,
                np.asarray(volume.shape, dtype=int) - 1,
            )
            slices, within = clipped_box(point_zyx, volume.shape, args.match_radius_um)
            nearby_foreground = np.asarray(foreground[slices])[within]
            nearby_labels = np.asarray(split_labels[slices])[within]
            nonzero_labels = np.unique(nearby_labels[nearby_labels != 0])
            is_shadow_matched = gt_index in shadow_matched
            is_final_matched = gt_index in final_matched

            if is_final_matched:
                category = "final_matched"
            elif is_shadow_matched:
                category = "lost_after_shadow_candidate_stage"
            elif np.any(nearby_foreground):
                category = "foreground_present_but_candidate_center_outside_radius"
            else:
                category = "no_qualified_foreground_within_radius"
            categories[category] += 1

            row: dict[str, object] = {
                "frame": frame,
                "gt_id": int(gt_id),
                "gt_graph_component": gt_components[int(gt_id)],
                "gt_z": float(point_zyx[0]),
                "gt_y": float(point_zyx[1]),
                "gt_x": float(point_zyx[2]),
                "category": category,
                "shadow_matched": int(is_shadow_matched),
                "final_matched": int(is_final_matched),
                "nearest_shadow_candidate_um": nearest_distance(shadow_distances, gt_index),
                "nearest_final_candidate_um": nearest_distance(final_distances, gt_index),
                "boundary_distance_um": physical_boundary_distance(point_zyx, volume.shape),
                "gt_on_scanned_outer_shell": int(
                    np.any(rounded == 0) or np.any(rounded == np.asarray(volume.shape) - 1)
                ),
                "raw_at_gt": int(volume[tuple(rounded)]),
                "foreground_at_gt": int(foreground[tuple(rounded)]),
                "split_label_at_gt": int(split_labels[tuple(rounded)]),
                "nearest_qualified_foreground_um": float(
                    distance_to_foreground[tuple(rounded)]
                ),
                "foreground_voxels_within_radius": int(np.count_nonzero(nearby_foreground)),
                "foreground_fraction_within_radius": float(
                    np.count_nonzero(nearby_foreground) / max(1, np.count_nonzero(within))
                ),
                "split_labels_within_radius": int(len(nonzero_labels)),
                "frame_final_candidate_count": len(final_candidates),
            }
            row.update(candidate_density_features(point_zyx, final_candidates))
            row.update(
                local_signal_features(
                    volume,
                    point_zyx,
                    sorted_pixels,
                    args.signal_radius_um,
                )
            )
            row["raw_local_peak_prominence"] = float(row["raw_local_max"]) - float(
                row["raw_local_mean"]
            )
            row["raw_local_peak_to_mean_ratio"] = float(row["raw_local_max"]) / max(
                1.0, float(row["raw_local_mean"])
            )
            rows.append(row)

    write_csv(output_dir / "gt_failure_features.csv", rows)
    unmatched = [row for row in rows if not row["final_matched"]]
    matched = [row for row in rows if row["final_matched"]]

    def median(group: list[dict[str, object]], key: str) -> float:
        return float(np.median([float(row[key]) for row in group])) if group else math.nan

    missed_components: dict[int, list[dict[str, object]]] = {}
    for row in unmatched:
        missed_components.setdefault(int(row["gt_graph_component"]), []).append(row)

    component_summary = [
        {
            "gt_graph_component": component,
            "missed_nodes": len(component_rows),
            "first_missed_frame": min(int(row["frame"]) for row in component_rows),
            "last_missed_frame": max(int(row["frame"]) for row in component_rows),
            "median_raw_local_max": median(component_rows, "raw_local_max"),
            "median_nearest_final_candidate_um": median(
                component_rows, "nearest_final_candidate_um"
            ),
        }
        for component, component_rows in sorted(missed_components.items())
    ]

    summary = {
        "schema": "biohub_cell_lumen_failure_diagnostics_v1",
        "sample": sample.stem,
        "frame_interval": [args.first_frame, args.last_frame],
        "match_radius_um": args.match_radius_um,
        "signal_radius_um": args.signal_radius_um,
        "sparse_gt_nodes": len(rows),
        "final_matched": len(matched),
        "final_unmatched": len(unmatched),
        "categories": dict(sorted(categories.items())),
        "matched_median_raw_local_max": median(matched, "raw_local_max"),
        "unmatched_median_raw_local_max": median(unmatched, "raw_local_max"),
        "matched_median_local_max_percentile": median(
            matched, "raw_local_max_frame_percentile"
        ),
        "unmatched_median_local_max_percentile": median(
            unmatched, "raw_local_max_frame_percentile"
        ),
        "matched_median_raw_local_peak_prominence": median(
            matched, "raw_local_peak_prominence"
        ),
        "unmatched_median_raw_local_peak_prominence": median(
            unmatched, "raw_local_peak_prominence"
        ),
        "matched_median_final_candidates_within_15um": median(
            matched, "final_candidates_within_15um"
        ),
        "unmatched_median_final_candidates_within_15um": median(
            unmatched, "final_candidates_within_15um"
        ),
        "unmatched_with_boundary_distance_le_7um": sum(
            float(row["boundary_distance_um"]) <= 7.0 for row in unmatched
        ),
        "unmatched_with_boundary_distance_le_2um": sum(
            float(row["boundary_distance_um"]) <= 2.0 for row in unmatched
        ),
        "unmatched_with_local_max_on_outer_shell": sum(
            bool(row["raw_local_max_on_outer_shell"]) for row in unmatched
        ),
        "missed_gt_graph_components": component_summary,
        "features_csv": str(output_dir / "gt_failure_features.csv"),
        "ground_truth_used_by_detector": False,
        "important_limitation": (
            "Sparse GEFF nodes can measure misses but cannot label unannotated candidates as false."
        ),
        "status": "PASS",
    }
    (output_dir / "failure_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--geff", type=Path, required=True)
    parser.add_argument("--shadow-root", type=Path, required=True)
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=19)
    parser.add_argument("--match-radius-um", type=float, default=7.0)
    parser.add_argument("--signal-radius-um", type=float, default=3.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.first_frame < 0 or args.last_frame < args.first_frame:
        raise ValueError("Invalid frame interval")
    print(json.dumps(diagnose(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
