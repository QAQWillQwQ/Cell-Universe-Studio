#!/usr/bin/env python3
"""Validate and bridge Cell Lumen shadow candidates to Ultrack.

This module is deliberately a thin, optional adapter. The established C++
tracker remains authoritative unless the new ``--cell-lumen-shadow`` command is
selected. No ground truth is used to create or score tracking decisions here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
import tempfile
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import tifffile


REQUIRED_FILES = (
    "split_labels.tif",
    "merged_labels.tif",
    "foreground.tif",
    "contours.tif",
    "candidates.csv",
    "conflicts.csv",
    "candidate_rle.csv",
    "same_frame_pair_features.csv",
    "metadata.csv",
)


@dataclass
class ShadowArtifact:
    path: Path
    frame: str
    frame_index: int
    z_scale: float
    metadata: dict[str, str]
    candidates: list[dict[str, str]]
    pairs: list[dict[str, str]]
    split_labels: np.ndarray | None = None
    merged_labels: np.ndarray | None = None
    foreground: np.ndarray | None = None
    contours: np.ndarray | None = None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_metadata(path: Path) -> dict[str, str]:
    rows = read_csv(path)
    return {row["key"]: row["value"] for row in rows}


def frame_number(frame: str) -> int:
    match = re.search(r"(\d+)$", frame)
    if match is None:
        raise ValueError(f"Frame name must end in digits: {frame!r}")
    return int(match.group(1))


def require_files(path: Path) -> None:
    missing = [name for name in REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing shadow files in {path}: {', '.join(missing)}")


def load_artifact(path: Path, arrays: bool) -> ShadowArtifact:
    path = path.resolve()
    require_files(path)
    metadata = read_metadata(path / "metadata.csv")
    frame = metadata["frame"]
    artifact = ShadowArtifact(
        path=path,
        frame=frame,
        frame_index=frame_number(frame),
        z_scale=float(metadata["z_scale"]),
        metadata=metadata,
        candidates=read_csv(path / "candidates.csv"),
        pairs=read_csv(path / "same_frame_pair_features.csv"),
    )
    if arrays:
        artifact.split_labels = np.asarray(tifffile.imread(path / "split_labels.tif"))
        artifact.merged_labels = np.asarray(tifffile.imread(path / "merged_labels.tif"))
        artifact.foreground = np.asarray(tifffile.imread(path / "foreground.tif"))
        artifact.contours = np.asarray(tifffile.imread(path / "contours.tif"))
    return artifact


def dense_label_counts(labels: np.ndarray) -> np.ndarray:
    if labels.ndim != 3:
        raise ValueError(f"Expected a ZYX label volume, found shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"Label volume must be integer, found {labels.dtype}")
    flat = labels.reshape(-1).astype(np.int64, copy=False)
    if np.any(flat < 0):
        raise ValueError("Negative labels are not supported")
    counts = np.bincount(flat)
    if counts.size > 1 and np.any(counts[1:] == 0):
        missing = (np.flatnonzero(counts[1:] == 0) + 1).tolist()
        raise ValueError(f"Labels must be dense; missing IDs: {missing[:20]}")
    return counts


def assert_six_connected(labels: np.ndarray, name: str) -> None:
    """Check each nonzero label with the same 6-neighbor topology Ultrack uses."""

    z_size, y_size, x_size = labels.shape
    plane = y_size * x_size
    flat = labels.reshape(-1)
    occupied = np.flatnonzero(flat)
    if occupied.size == 0:
        return
    occupied_labels = flat[occupied]
    order = np.argsort(occupied_labels, kind="stable")
    occupied = occupied[order]
    occupied_labels = occupied_labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(occupied_labels)) + 1]
    ends = np.r_[starts[1:], occupied.size]

    for begin, end in zip(starts.tolist(), ends.tolist()):
        label = int(occupied_labels[begin])
        remaining = set(int(value) for value in occupied[begin:end])
        queue: deque[int] = deque([remaining.pop()])
        visited = 1
        while queue:
            index = queue.popleft()
            x = index % x_size
            yz = index // x_size
            y = yz % y_size
            z = yz // y_size
            neighbors: list[int] = []
            if x > 0:
                neighbors.append(index - 1)
            if x + 1 < x_size:
                neighbors.append(index + 1)
            if y > 0:
                neighbors.append(index - x_size)
            if y + 1 < y_size:
                neighbors.append(index + x_size)
            if z > 0:
                neighbors.append(index - plane)
            if z + 1 < z_size:
                neighbors.append(index + plane)
            for neighbor in neighbors:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
                    visited += 1
        if remaining:
            raise ValueError(
                f"{name} label {label} is not 6-connected: "
                f"visited {visited} of {end - begin} voxels"
            )


def candidate_rows(artifact: ShadowArtifact, hypothesis: str) -> list[dict[str, str]]:
    return [row for row in artifact.candidates if row["hypothesis"] == hypothesis]


def verify_candidate_counts(
    rows: list[dict[str, str]], counts: np.ndarray, hypothesis: str
) -> None:
    expected_ids = list(range(1, len(rows) + 1))
    actual_ids = sorted(int(row["candidate_id"]) for row in rows)
    if actual_ids != expected_ids:
        raise ValueError(f"{hypothesis} candidate IDs are not dense: {actual_ids[:20]}")
    if counts.size - 1 != len(rows):
        raise ValueError(
            f"{hypothesis} TIFF has {counts.size - 1} labels but CSV has {len(rows)} rows"
        )
    for row in rows:
        candidate_id = int(row["candidate_id"])
        csv_voxels = int(row["voxel_count"])
        if int(counts[candidate_id]) != csv_voxels:
            raise ValueError(
                f"{hypothesis} candidate {candidate_id}: TIFF={counts[candidate_id]} "
                f"CSV={csv_voxels} voxels"
            )


def verify_primary_components(rows: list[dict[str, str]]) -> None:
    by_seed: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_seed[int(row["source_seed_label"])].append(row)
    for seed, components in by_seed.items():
        primary = [row for row in components if int(row["is_primary_component"]) == 1]
        if len(primary) != 1:
            raise ValueError(f"Source seed {seed} has {len(primary)} primary components")
        largest = max(int(row["voxel_count"]) for row in components)
        if int(primary[0]["voxel_count"]) != largest:
            raise ValueError(f"Source seed {seed} primary component is not the largest")
        fraction_sum = sum(float(row["source_voxel_fraction"]) for row in components)
        if not math.isclose(fraction_sum, 1.0, rel_tol=1.0e-5, abs_tol=1.0e-5):
            raise ValueError(f"Source seed {seed} voxel fractions sum to {fraction_sum}")


def verify_rle(artifact: ShadowArtifact, expected: dict[tuple[str, int], int]) -> int:
    totals: dict[tuple[str, int], int] = defaultdict(int)
    row_count = 0
    for row in read_csv(artifact.path / "candidate_rle.csv"):
        length = int(row["length"])
        x0 = int(row["x0"])
        x1 = int(row["x1"])
        if length != x1 - x0 + 1 or length <= 0:
            raise ValueError(f"Invalid RLE row: {row}")
        key = (row["hypothesis"], int(row["candidate_id"]))
        totals[key] += length
        row_count += 1
    if totals != expected:
        mismatches = [
            (key, expected.get(key), totals.get(key))
            for key in sorted(set(expected) | set(totals))
            if expected.get(key) != totals.get(key)
        ]
        raise ValueError(f"RLE voxel totals disagree with labels: {mismatches[:20]}")
    return row_count


def validate_artifact(path: Path, connectivity: bool = True) -> dict[str, object]:
    artifact = load_artifact(path, arrays=True)
    schema_version = int(artifact.metadata.get("schema_version", "0"))
    if schema_version < 3:
        raise ValueError(f"Schema v3 or newer is required, found v{schema_version}")

    assert artifact.split_labels is not None
    assert artifact.merged_labels is not None
    assert artifact.foreground is not None
    assert artifact.contours is not None
    shape = artifact.split_labels.shape
    metadata_shape = (
        int(artifact.metadata["z_slices"]),
        int(artifact.metadata["rows"]),
        int(artifact.metadata["cols"]),
    )
    if shape != metadata_shape:
        raise ValueError(f"TIFF shape {shape} disagrees with metadata {metadata_shape}")
    for name, array in (
        ("merged_labels", artifact.merged_labels),
        ("foreground", artifact.foreground),
        ("contours", artifact.contours),
    ):
        if array.shape != shape:
            raise ValueError(f"{name} shape {array.shape} disagrees with {shape}")

    split_counts = dense_label_counts(artifact.split_labels)
    merged_counts = dense_label_counts(artifact.merged_labels)
    split_rows = candidate_rows(artifact, "split")
    merged_rows = candidate_rows(artifact, "merged")
    verify_candidate_counts(split_rows, split_counts, "split")
    verify_candidate_counts(merged_rows, merged_counts, "merged")
    verify_primary_components(split_rows)

    split_foreground = artifact.split_labels > 0
    if not np.array_equal(split_foreground, artifact.merged_labels > 0):
        raise ValueError("Split and merged TIFFs do not encode the same foreground union")
    if not np.array_equal(split_foreground, artifact.foreground > 0):
        raise ValueError("foreground.tif does not equal the candidate foreground union")
    if int(np.count_nonzero(split_foreground)) != int(artifact.metadata["foreground_voxels"]):
        raise ValueError("Foreground voxel count disagrees with metadata")
    if np.min(artifact.contours) < 0 or np.max(artifact.contours) > 65535:
        raise ValueError("Contour TIFF is outside uint16 probability encoding")
    if len(merged_rows) > len(split_rows):
        raise ValueError("Merged hypothesis count cannot exceed connected split components")

    expected_rle: dict[tuple[str, int], int] = {}
    for label in range(1, split_counts.size):
        expected_rle[("split", label)] = int(split_counts[label])
    for label in range(1, merged_counts.size):
        expected_rle[("merged", label)] = int(merged_counts[label])
    rle_rows = verify_rle(artifact, expected_rle)

    if connectivity:
        assert_six_connected(artifact.split_labels, "split")
        assert_six_connected(artifact.merged_labels, "merged")

    primary_count = sum(int(row["is_primary_component"]) == 1 for row in split_rows)
    if primary_count != int(artifact.metadata["primary_split_candidates"]):
        raise ValueError("Primary split count disagrees with metadata")
    if len(artifact.pairs) != int(artifact.metadata["same_frame_pairs"]):
        raise ValueError("Pair feature count disagrees with metadata")

    return {
        "path": str(artifact.path),
        "frame": artifact.frame,
        "shape_zyx": list(shape),
        "z_scale": artifact.z_scale,
        "split_candidates": len(split_rows),
        "primary_split_candidates": primary_count,
        "merged_candidates": len(merged_rows),
        "ambiguous_groups": int(artifact.metadata["ambiguous_groups"]),
        "same_frame_pairs": len(artifact.pairs),
        "foreground_voxels": int(np.count_nonzero(split_foreground)),
        "rle_rows": rle_rows,
        "six_connected": connectivity,
        "status": "PASS",
    }


def ordered_artifacts(paths: Iterable[Path], arrays: bool) -> list[ShadowArtifact]:
    artifacts = [load_artifact(path, arrays=arrays) for path in paths]
    artifacts.sort(key=lambda item: item.frame_index)
    if len({item.frame_index for item in artifacts}) != len(artifacts):
        raise ValueError("Duplicate frame indices were supplied")
    for left, right in zip(artifacts, artifacts[1:]):
        if right.frame_index != left.frame_index + 1:
            raise ValueError(f"Frames are not consecutive: {left.frame}, {right.frame}")
        if not math.isclose(left.z_scale, right.z_scale):
            raise ValueError(f"Z scale changes between {left.frame} and {right.frame}")
    return artifacts


def stack_ultrack_inputs(artifacts: list[ShadowArtifact]) -> tuple[np.ndarray, np.ndarray]:
    shapes = {item.foreground.shape for item in artifacts if item.foreground is not None}
    if len(shapes) != 1:
        raise ValueError(f"Frames do not share one ZYX shape: {sorted(shapes)}")
    foreground = np.stack([item.foreground > 0 for item in artifacts], axis=0)
    contours = np.stack(
        [item.contours.astype(np.float32) / 65535.0 for item in artifacts], axis=0
    )
    return foreground, contours


def prepare_npz(paths: list[Path], output: Path, connectivity: bool) -> dict[str, object]:
    reports = [validate_artifact(path, connectivity=connectivity) for path in paths]
    artifacts = ordered_artifacts(paths, arrays=True)
    foreground, contours = stack_ultrack_inputs(artifacts)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        foreground=foreground,
        contours=contours,
        frame_indices=np.asarray([item.frame_index for item in artifacts], dtype=np.int32),
        z_scale=np.asarray([artifacts[0].z_scale], dtype=np.float32),
    )
    manifest = {
        "schema": "cell_lumen_ultrack_input_v1",
        "npz": str(output),
        "shape_tzyx": list(foreground.shape),
        "foreground_dtype": str(foreground.dtype),
        "contours_dtype": str(contours.dtype),
        "contour_range": [float(contours.min()), float(contours.max())],
        "frames": [item.frame for item in artifacts],
        "z_scale": artifacts[0].z_scale,
        "validation": reports,
    }
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def point(row: dict[str, str]) -> np.ndarray:
    return np.asarray(
        [float(row["center_x"]), float(row["center_y"]), float(row["center_z_scaled"])],
        dtype=np.float64,
    )


def eligible_parent_rows(artifact: ShadowArtifact) -> list[dict[str, str]]:
    # Merged rows are connected-component roots, not necessarily cell-shaped
    # nodes. Ultrack may derive valid intermediate nodes from their hierarchy,
    # but this pre-Ultrack feature table must not treat an entire root as p.
    return [
        row
        for row in artifact.candidates
        if row["hypothesis"] == "split" and int(row["is_primary_component"]) == 1
    ]


def primary_split_rows(artifact: ShadowArtifact) -> list[dict[str, str]]:
    return [
        row
        for row in artifact.candidates
        if row["hypothesis"] == "split" and int(row["is_primary_component"]) == 1
    ]


def distinct_future_distances(
    daughter_a: dict[str, str],
    daughter_b: dict[str, str],
    future: list[dict[str, str]],
) -> tuple[float, float, float]:
    if len(future) < 2:
        return -1.0, -1.0, -1.0
    a_point = point(daughter_a)
    b_point = point(daughter_b)
    a_distances = [float(np.linalg.norm(a_point - point(row))) for row in future]
    b_distances = [float(np.linalg.norm(b_point - point(row))) for row in future]
    best: tuple[float, float, float] | None = None
    for a_index, a_distance in enumerate(a_distances):
        for b_index, b_distance in enumerate(b_distances):
            if a_index == b_index:
                continue
            total = a_distance + b_distance
            if best is None or total < best[2]:
                best = (a_distance, b_distance, total)
    assert best is not None
    return best


def bridge_line_features(
    image: np.ndarray,
    daughter_a: dict[str, str],
    daughter_b: dict[str, str],
) -> tuple[float, float]:
    """Sample raw intensity between two centers without making a decision."""
    start = np.asarray(
        [
            float(daughter_a["center_z_voxel"]),
            float(daughter_a["center_y"]),
            float(daughter_a["center_x"]),
        ],
        dtype=np.float64,
    )
    end = np.asarray(
        [
            float(daughter_b["center_z_voxel"]),
            float(daughter_b["center_y"]),
            float(daughter_b["center_x"]),
        ],
        dtype=np.float64,
    )
    samples = max(3, int(math.ceil(float(np.max(np.abs(end - start))))) + 1)
    fractions = np.linspace(0.2, 0.8, samples)
    coordinates = np.rint(
        start[np.newaxis, :] + fractions[:, np.newaxis] * (end - start)
    ).astype(np.int64)
    for axis, size in enumerate(image.shape):
        coordinates[:, axis] = np.clip(coordinates[:, axis], 0, size - 1)
    values = image[coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]].astype(
        np.float64,
        copy=False,
    )
    bridge_min = float(values.min())
    reference = max(
        1.0e-9,
        min(
            float(daughter_a["mean_intensity"]),
            float(daughter_b["mean_intensity"]),
        ),
    )
    return bridge_min, bridge_min / reference


def load_raw_source_volume(artifact: ShadowArtifact) -> tuple[np.ndarray | None, str]:
    """Load one source ZYX frame from TIFF or a streaming Zarr reference.

    TIFF remains the original behavior.  The optional Zarr metadata is added by
    ``biohub_kaggle_adapter.py`` after its transient TIFF has been consumed by
    the C++ executable, so a full 3D+time sample never needs to be duplicated.
    """

    source_file = artifact.metadata.get("source_file", "")
    if source_file:
        source_path = Path(source_file)
        if source_path.is_file():
            image = np.asarray(tifffile.imread(source_path))
            return image, "python_raw_center_line_tiff"

    source_zarr = artifact.metadata.get("source_zarr", "")
    source_timepoint = artifact.metadata.get("source_timepoint", "")
    if source_zarr and source_timepoint:
        try:
            import zarr
        except ImportError as exc:
            raise RuntimeError(
                "Zarr-backed shadow metadata requires the optional zarr package"
            ) from exc
        array = zarr.open_array(Path(source_zarr) / "0", mode="r")
        timepoint = int(source_timepoint)
        if timepoint < 0 or timepoint >= array.shape[0]:
            raise IndexError(
                f"Source timepoint {timepoint} is outside Zarr shape {array.shape}"
            )
        image = np.asarray(array[timepoint])
        return image, "python_raw_center_line_zarr"

    return None, "source_image_unavailable"


def write_temporal_features(
    paths: list[Path],
    output: Path,
    max_parent_distance: float | None = None,
) -> dict[str, object]:
    artifacts = ordered_artifacts(paths, arrays=False)
    if len(artifacts) < 2:
        raise ValueError("At least two consecutive frame artifacts are required")
    if max_parent_distance is not None and max_parent_distance <= 0.0:
        raise ValueError(
            f"Parent neighborhood distance must be positive, found {max_parent_distance}"
        )
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "parent_frame",
        "child_frame",
        "parent_hypothesis",
        "parent_candidate_id",
        "parent_conflict_group",
        "pair_origin",
        "same_frame_pair_exists",
        "child_conflict_group",
        "child_conflict_group_a",
        "child_conflict_group_b",
        "daughter_a",
        "daughter_b",
        "parent_midpoint_distance",
        "parent_child_a_distance",
        "parent_child_b_distance",
        "parent_child_motion_imbalance",
        "child_separation",
        "child_volume_over_parent",
        "child_intensity_over_parent",
        "parent_elongation",
        "bridge_min_intensity",
        "bridge_valley_ratio",
        "bridge_feature_source",
        "future_a_distance",
        "future_b_distance",
        "future_distinct_total_distance",
    ]
    count = 0
    merged_root_rows = 0
    temporal_neighborhood_rows = 0
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, (parent_frame, child_frame) in enumerate(zip(artifacts, artifacts[1:])):
            child_by_id = {
                int(row["candidate_id"]): row
                for row in primary_split_rows(child_frame)
            }
            future = (
                primary_split_rows(artifacts[index + 2])
                if index + 2 < len(artifacts)
                else []
            )
            root_pairs = {
                tuple(sorted((int(pair["daughter_a"]), int(pair["daughter_b"])))): pair
                for pair in child_frame.pairs
            }
            raw_image: np.ndarray | None = None
            raw_image_checked = False
            for parent in eligible_parent_rows(parent_frame):
                parent_point = point(parent)
                pair_candidates: dict[
                    tuple[int, int], dict[str, str] | None
                ] = dict(root_pairs)
                if max_parent_distance is not None:
                    nearby_ids = [
                        candidate_id
                        for candidate_id, child in child_by_id.items()
                        if float(np.linalg.norm(parent_point - point(child)))
                        <= max_parent_distance
                    ]
                    for daughter_a_id, daughter_b_id in combinations(
                        sorted(nearby_ids), 2
                    ):
                        pair_candidates.setdefault(
                            (daughter_a_id, daughter_b_id), None
                        )

                for (daughter_a_id, daughter_b_id), pair in sorted(
                    pair_candidates.items()
                ):
                    daughter_a = child_by_id[daughter_a_id]
                    daughter_b = child_by_id[daughter_b_id]
                    a_point = point(daughter_a)
                    b_point = point(daughter_b)
                    midpoint = (a_point + b_point) * 0.5
                    distance_a = float(np.linalg.norm(parent_point - a_point))
                    distance_b = float(np.linalg.norm(parent_point - b_point))
                    motion_imbalance = abs(distance_a - distance_b) / max(
                        1.0e-9, distance_a + distance_b
                    )
                    future_a, future_b, future_total = distinct_future_distances(
                        daughter_a, daughter_b, future
                    )
                    child_volume = int(daughter_a["voxel_count"]) + int(
                        daughter_b["voxel_count"]
                    )
                    child_intensity = float(daughter_a["total_intensity"]) + float(
                        daughter_b["total_intensity"]
                    )
                    if pair is not None:
                        pair_origin = "merged_root"
                        same_frame_pair_exists = 1
                        child_conflict_group = int(pair["conflict_group"])
                        child_separation = float(pair["separation_scaled"])
                        bridge_min_intensity = float(pair["bridge_min_intensity"])
                        bridge_valley_ratio = float(pair["bridge_valley_ratio"])
                        bridge_feature_source = "cpp_merged_root_line"
                        merged_root_rows += 1
                    else:
                        pair_origin = "temporal_neighborhood"
                        same_frame_pair_exists = 0
                        child_conflict_group = -1
                        child_separation = float(np.linalg.norm(a_point - b_point))
                        if not raw_image_checked:
                            raw_image, raw_image_source = load_raw_source_volume(
                                child_frame
                            )
                            raw_image_checked = True
                        if raw_image is None:
                            bridge_min_intensity = math.nan
                            bridge_valley_ratio = math.nan
                            bridge_feature_source = raw_image_source
                        else:
                            bridge_min_intensity, bridge_valley_ratio = (
                                bridge_line_features(
                                    raw_image, daughter_a, daughter_b
                                )
                            )
                            bridge_feature_source = raw_image_source
                        temporal_neighborhood_rows += 1
                    writer.writerow(
                        {
                            "parent_frame": parent_frame.frame,
                            "child_frame": child_frame.frame,
                            "parent_hypothesis": parent["hypothesis"],
                            "parent_candidate_id": parent["candidate_id"],
                            "parent_conflict_group": parent["conflict_group"],
                            "pair_origin": pair_origin,
                            "same_frame_pair_exists": same_frame_pair_exists,
                            "child_conflict_group": child_conflict_group,
                            "child_conflict_group_a": daughter_a["conflict_group"],
                            "child_conflict_group_b": daughter_b["conflict_group"],
                            "daughter_a": daughter_a_id,
                            "daughter_b": daughter_b_id,
                            "parent_midpoint_distance": float(
                                np.linalg.norm(parent_point - midpoint)
                            ),
                            "parent_child_a_distance": distance_a,
                            "parent_child_b_distance": distance_b,
                            "parent_child_motion_imbalance": motion_imbalance,
                            "child_separation": child_separation,
                            "child_volume_over_parent": child_volume
                            / max(1, int(parent["voxel_count"])),
                            "child_intensity_over_parent": child_intensity
                            / max(1.0e-9, float(parent["total_intensity"])),
                            "parent_elongation": float(parent["major_radius"])
                            / max(1.0e-9, float(parent["minor_radius"])),
                            "bridge_min_intensity": bridge_min_intensity,
                            "bridge_valley_ratio": bridge_valley_ratio,
                            "bridge_feature_source": bridge_feature_source,
                            "future_a_distance": future_a,
                            "future_b_distance": future_b,
                            "future_distinct_total_distance": future_total,
                        }
                    )
                    count += 1
    return {
        "output": str(output),
        "frames": [item.frame for item in artifacts],
        "rows": count,
        "max_parent_distance": max_parent_distance,
        "merged_root_rows": merged_root_rows,
        "temporal_neighborhood_rows": temporal_neighborhood_rows,
        "selection_or_score_applied": False,
        "ground_truth_used": False,
        "status": "PASS",
    }


def _path_is_ascii(path: Path) -> bool:
    try:
        str(path).encode("ascii")
    except UnicodeEncodeError:
        return False
    return True


def write_candidate_node_mapping(
    artifacts: list[ShadowArtifact],
    database_path: str,
    output: Path,
) -> tuple[dict[str, object], dict[tuple[str, str, int], dict[str, object]]]:
    """Map every Cell Lumen mask to its best-overlap Ultrack hierarchy node."""
    import sqlalchemy as sqla
    from sqlalchemy.orm import Session
    from ultrack.core.database import NodeDB

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frame",
        "frame_index",
        "hypothesis",
        "candidate_id",
        "ultrack_node_id",
        "iou",
        "intersection_voxels",
        "candidate_voxels",
        "ultrack_node_voxels",
        "ultrack_selected",
        "ultrack_frontier",
        "ultrack_height",
        "source_seed_label",
        "is_primary_component",
        "conflict_group",
    ]
    engine = sqla.create_engine(database_path)
    mapping: dict[tuple[str, str, int], dict[str, object]] = {}
    frame_reports: list[dict[str, object]] = []

    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for local_frame_index, artifact in enumerate(artifacts):
            if artifact.split_labels is None or artifact.merged_labels is None:
                raise ValueError("Candidate mapping requires loaded split and merged labels")
            label_volumes = {
                "split": artifact.split_labels,
                "merged": artifact.merged_labels,
            }
            candidate_rows = {
                hypothesis: {
                    int(row["candidate_id"]): row
                    for row in artifact.candidates
                    if row["hypothesis"] == hypothesis
                }
                for hypothesis in label_volumes
            }
            candidate_areas = {
                hypothesis: np.bincount(labels.reshape(-1).astype(np.int64, copy=False))
                for hypothesis, labels in label_volumes.items()
            }
            best: dict[tuple[str, int], dict[str, object]] = {}
            with Session(engine) as session:
                # Ultrack numbers the supplied stack from zero even when the
                # source artifact names are an absolute window such as t035.
                nodes = session.query(NodeDB).where(NodeDB.t == local_frame_index).all()
            for node_row in nodes:
                node = node_row.pickle
                if node is None or node.mask is None:
                    continue
                indices = node.mask_indices()
                node_voxels = int(node_row.area)
                for hypothesis, labels in label_volumes.items():
                    overlaps = np.bincount(
                        labels[indices].astype(np.int64, copy=False),
                        minlength=len(candidate_areas[hypothesis]),
                    )
                    for candidate_id in (np.flatnonzero(overlaps[1:]) + 1).tolist():
                        intersection = int(overlaps[candidate_id])
                        candidate_voxels = int(candidate_areas[hypothesis][candidate_id])
                        union = candidate_voxels + node_voxels - intersection
                        iou = intersection / union if union > 0 else 0.0
                        key = (hypothesis, candidate_id)
                        current = best.get(key)
                        rank = (iou, intersection, -int(node_row.id))
                        if current is not None and rank <= current["_rank"]:
                            continue
                        best[key] = {
                            "_rank": rank,
                            "ultrack_node_id": int(node_row.id),
                            "iou": iou,
                            "intersection_voxels": intersection,
                            "candidate_voxels": candidate_voxels,
                            "ultrack_node_voxels": node_voxels,
                            "ultrack_selected": int(bool(node_row.selected)),
                            "ultrack_frontier": float(node_row.frontier),
                            "ultrack_height": float(node_row.height),
                        }

            report: dict[str, object] = {
                "frame": artifact.frame,
                "ultrack_nodes": len(nodes),
            }
            for hypothesis, rows_by_id in candidate_rows.items():
                mapped_at_050 = 0
                mapped_at_075 = 0
                primary_at_050 = 0
                primary_total = 0
                for candidate_id, candidate in sorted(rows_by_id.items()):
                    candidate_voxels = int(candidate_areas[hypothesis][candidate_id])
                    match = best.get((hypothesis, candidate_id), {})
                    result = {
                        "frame": artifact.frame,
                        "frame_index": artifact.frame_index,
                        "hypothesis": hypothesis,
                        "candidate_id": candidate_id,
                        "ultrack_node_id": int(match.get("ultrack_node_id", -1)),
                        "iou": float(match.get("iou", 0.0)),
                        "intersection_voxels": int(match.get("intersection_voxels", 0)),
                        "candidate_voxels": candidate_voxels,
                        "ultrack_node_voxels": int(match.get("ultrack_node_voxels", 0)),
                        "ultrack_selected": int(match.get("ultrack_selected", 0)),
                        "ultrack_frontier": float(match.get("ultrack_frontier", -1.0)),
                        "ultrack_height": float(match.get("ultrack_height", -1.0)),
                        "source_seed_label": int(candidate["source_seed_label"]),
                        "is_primary_component": int(candidate["is_primary_component"]),
                        "conflict_group": int(candidate["conflict_group"]),
                    }
                    writer.writerow(result)
                    mapping[(artifact.frame, hypothesis, candidate_id)] = result
                    if result["iou"] >= 0.5:
                        mapped_at_050 += 1
                    if result["iou"] >= 0.75:
                        mapped_at_075 += 1
                    if hypothesis == "split" and result["is_primary_component"] == 1:
                        primary_total += 1
                        if result["iou"] >= 0.5:
                            primary_at_050 += 1
                report[f"{hypothesis}_candidates"] = len(rows_by_id)
                report[f"{hypothesis}_mapped_iou_050"] = mapped_at_050
                report[f"{hypothesis}_mapped_iou_075"] = mapped_at_075
                if hypothesis == "split":
                    report["primary_split_candidates"] = primary_total
                    report["primary_split_mapped_iou_050"] = primary_at_050
            frame_reports.append(report)

    return (
        {
            "output": str(output),
            "frames": frame_reports,
            "mapping_uses_ground_truth": False,
            "status": "PASS",
        },
        mapping,
    )


def write_mapped_division_features(
    raw_features: Path,
    mapping: dict[tuple[str, str, int], dict[str, object]],
    database_path: str,
    output: Path,
    min_iou: float,
) -> dict[str, object]:
    """Translate candidate triples to linked Ultrack node triples without scoring."""
    import sqlalchemy as sqla
    from sqlalchemy.orm import Session
    from ultrack.core.database import LinkDB

    if not 0.0 <= min_iou <= 1.0:
        raise ValueError(f"Mapping IoU must be in [0, 1], found {min_iou}")
    raw_rows = read_csv(raw_features)
    engine = sqla.create_engine(database_path)
    with Session(engine) as session:
        temporal_edges = {
            (int(source), int(target))
            for source, target in session.query(LinkDB.source_id, LinkDB.target_id).all()
        }

    mapped_rows: dict[tuple[int, int, int], tuple[float, dict[str, object]]] = {}
    fully_mapped = 0
    linked = 0
    for row in raw_rows:
        parent = mapping.get(
            (row["parent_frame"], row["parent_hypothesis"], int(row["parent_candidate_id"]))
        )
        daughter_a = mapping.get((row["child_frame"], "split", int(row["daughter_a"])))
        daughter_b = mapping.get((row["child_frame"], "split", int(row["daughter_b"])))
        mapped = (parent, daughter_a, daughter_b)
        if any(item is None or float(item["iou"]) < min_iou for item in mapped):
            continue
        fully_mapped += 1
        assert parent is not None and daughter_a is not None and daughter_b is not None
        source_id = int(parent["ultrack_node_id"])
        target_id_a = int(daughter_a["ultrack_node_id"])
        target_id_b = int(daughter_b["ultrack_node_id"])
        if target_id_a == target_id_b:
            continue
        target_id_a, target_id_b = sorted((target_id_a, target_id_b))
        if (source_id, target_id_a) not in temporal_edges or (
            source_id,
            target_id_b,
        ) not in temporal_edges:
            continue
        linked += 1
        quality = min(
            float(parent["iou"]),
            float(daughter_a["iou"]),
            float(daughter_b["iou"]),
        )
        result: dict[str, object] = {
            "source_id": source_id,
            "target_id_a": target_id_a,
            "target_id_b": target_id_b,
            "mapping_min_iou": quality,
            "parent_mapping_iou": float(parent["iou"]),
            "daughter_a_mapping_iou": float(daughter_a["iou"]),
            "daughter_b_mapping_iou": float(daughter_b["iou"]),
            **row,
        }
        key = (source_id, target_id_a, target_id_b)
        current = mapped_rows.get(key)
        if current is None or quality > current[0]:
            mapped_rows[key] = (quality, result)

    feature_fields = list(raw_rows[0].keys()) if raw_rows else []
    fieldnames = [
        "source_id",
        "target_id_a",
        "target_id_b",
        "mapping_min_iou",
        "parent_mapping_iou",
        "daughter_a_mapping_iou",
        "daughter_b_mapping_iou",
        *feature_fields,
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        ordered_rows = sorted(
            mapped_rows.values(),
            key=lambda item: (
                int(item[1]["source_id"]),
                int(item[1]["target_id_a"]),
                int(item[1]["target_id_b"]),
            ),
        )
        for _, result in ordered_rows:
            writer.writerow(result)
    return {
        "output": str(output),
        "minimum_mapping_iou": min_iou,
        "raw_candidate_rows": len(raw_rows),
        "fully_mapped_rows": fully_mapped,
        "linked_rows_before_deduplication": linked,
        "unique_ultrack_node_pairs": len(mapped_rows),
        "weight_or_selection_applied": False,
        "ground_truth_used": False,
        "status": "PASS",
    }


def read_ctc_track_table(path: Path) -> dict[int, tuple[int, int, int]]:
    """Read the CTC ``track_id start end parent_id`` lineage table."""
    tracks: dict[int, tuple[int, int, int]] = {}
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 4:
                raise ValueError(
                    f"Expected four columns in {path}:{line_number}, found {fields}"
                )
            track_id, start, end, parent_id = (int(value) for value in fields)
            if track_id in tracks:
                raise ValueError(f"Duplicate CTC track ID {track_id} in {path}")
            if start > end:
                raise ValueError(
                    f"Invalid CTC interval for track {track_id}: {start} > {end}"
                )
            tracks[track_id] = (start, end, parent_id)
    return tracks


def nearest_candidate_to_ctc_marker(
    rows: list[dict[str, str]],
    labels: np.ndarray,
    ground_truth: np.ndarray,
    gt_track_id: int,
    z_scale: float,
) -> dict[str, object]:
    """Match a CTC TRA marker to a candidate by anisotropic center distance."""
    marker_indices = np.argwhere(ground_truth == gt_track_id)
    if marker_indices.size == 0:
        raise ValueError(f"CTC track {gt_track_id} has no marker voxels")
    center_zyx = marker_indices.mean(axis=0)
    marker_point = np.asarray(
        [center_zyx[2], center_zyx[1], center_zyx[0] * z_scale],
        dtype=np.float64,
    )
    best_row: dict[str, str] | None = None
    best_rank: tuple[float, int, int] | None = None
    for row in rows:
        distance = float(np.linalg.norm(point(row) - marker_point))
        rank = (distance, -int(row["voxel_count"]), int(row["candidate_id"]))
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_row = row
    if best_row is None or best_rank is None:
        return {
            "candidate_id": -1,
            "center_distance": math.inf,
            "marker_intersection_voxels": 0,
            "center_x": float(marker_point[0]),
            "center_y": float(marker_point[1]),
            "center_z_voxel": float(center_zyx[0]),
            "center_z_scaled": float(marker_point[2]),
        }
    candidate_id = int(best_row["candidate_id"])
    marker_intersection = int(
        np.count_nonzero((ground_truth == gt_track_id) & (labels == candidate_id))
    )
    return {
        "candidate_id": candidate_id,
        "center_distance": best_rank[0],
        "marker_intersection_voxels": marker_intersection,
        "center_x": float(marker_point[0]),
        "center_y": float(marker_point[1]),
        "center_z_voxel": float(center_zyx[0]),
        "center_z_scaled": float(marker_point[2]),
    }


def write_ctc_oracle_reports(
    artifacts: list[ShadowArtifact],
    ctc_tra_dir: Path,
    mapping: dict[tuple[str, str, int], dict[str, object]],
    database_path: str,
    raw_feature_path: Path,
    mapping_minimum_iou: float,
    maximum_center_distance: float,
    candidate_output: Path,
    division_output: Path,
) -> dict[str, object]:
    """Audit candidate and graph reachability against CTC labels after solving.

    These reports are diagnostic only. Ground truth is loaded after Ultrack has
    already segmented, linked, and solved the tracking graph.
    """
    import sqlalchemy as sqla
    from sqlalchemy.orm import Session
    from ultrack.core.database import LinkDB, NodeDB

    if not 0.0 <= mapping_minimum_iou <= 1.0:
        raise ValueError(
            f"Mapping IoU must be in [0, 1], found {mapping_minimum_iou}"
        )
    if maximum_center_distance <= 0.0:
        raise ValueError(
            f"CTC center distance must be positive, found {maximum_center_distance}"
        )
    ctc_tra_dir = ctc_tra_dir.resolve()
    track_table_path = ctc_tra_dir / "man_track.txt"
    if not track_table_path.is_file():
        raise FileNotFoundError(f"Missing CTC lineage table: {track_table_path}")
    tracks = read_ctc_track_table(track_table_path)

    candidate_fields = [
        "frame",
        "frame_index",
        "gt_track_id",
        "gt_marker_voxels",
        "gt_center_x",
        "gt_center_y",
        "gt_center_z_voxel",
        "gt_center_z_scaled",
        "gt_start",
        "gt_end",
        "gt_parent_id",
        "best_any_hypothesis",
        "best_any_candidate_id",
        "best_any_center_distance",
        "best_any_marker_intersection_voxels",
        "best_split_candidate_id",
        "best_split_center_distance",
        "best_primary_split_candidate_id",
        "best_primary_split_center_distance",
        "best_merged_candidate_id",
        "best_merged_center_distance",
    ]
    candidate_rows: list[dict[str, object]] = []
    object_records: dict[tuple[str, int], dict[str, object]] = {}
    frame_reports: list[dict[str, object]] = []

    for artifact in artifacts:
        if artifact.split_labels is None or artifact.merged_labels is None:
            raise ValueError("CTC oracle requires loaded split and merged labels")
        gt_path = ctc_tra_dir / f"man_track{artifact.frame_index:03d}.tif"
        if not gt_path.is_file():
            raise FileNotFoundError(f"Missing CTC tracking label image: {gt_path}")
        ground_truth = np.asarray(tifffile.imread(gt_path))
        if ground_truth.shape != artifact.split_labels.shape:
            raise ValueError(
                f"CTC shape {ground_truth.shape} in {gt_path} does not match "
                f"shadow shape {artifact.split_labels.shape}"
            )
        split_rows = [
            row for row in artifact.candidates if row["hypothesis"] == "split"
        ]
        primary_rows = [
            row
            for row in artifact.candidates
            if row["hypothesis"] == "split"
            and int(row["is_primary_component"]) == 1
        ]
        merged_rows = [
            row for row in artifact.candidates if row["hypothesis"] == "merged"
        ]
        gt_counts = np.bincount(
            ground_truth.reshape(-1).astype(np.int64, copy=False)
        )
        gt_ids = (np.flatnonzero(gt_counts[1:]) + 1).tolist()
        frame_rows: list[dict[str, object]] = []
        for gt_track_id in gt_ids:
            split = nearest_candidate_to_ctc_marker(
                split_rows,
                artifact.split_labels,
                ground_truth,
                gt_track_id,
                artifact.z_scale,
            )
            primary = nearest_candidate_to_ctc_marker(
                primary_rows,
                artifact.split_labels,
                ground_truth,
                gt_track_id,
                artifact.z_scale,
            )
            merged = nearest_candidate_to_ctc_marker(
                merged_rows,
                artifact.merged_labels,
                ground_truth,
                gt_track_id,
                artifact.z_scale,
            )
            best_hypothesis, best = min(
                (("split", split), ("merged", merged)),
                key=lambda item: (
                    float(item[1]["center_distance"]),
                    -int(item[1]["marker_intersection_voxels"]),
                    item[0] != "split",
                ),
            )
            start, end, parent_id = tracks.get(gt_track_id, (-1, -1, -1))
            result: dict[str, object] = {
                "frame": artifact.frame,
                "frame_index": artifact.frame_index,
                "gt_track_id": gt_track_id,
                "gt_marker_voxels": int(gt_counts[gt_track_id]),
                "gt_center_x": split["center_x"],
                "gt_center_y": split["center_y"],
                "gt_center_z_voxel": split["center_z_voxel"],
                "gt_center_z_scaled": split["center_z_scaled"],
                "gt_start": start,
                "gt_end": end,
                "gt_parent_id": parent_id,
                "best_any_hypothesis": best_hypothesis,
                "best_any_candidate_id": int(best["candidate_id"]),
                "best_any_center_distance": float(best["center_distance"]),
                "best_any_marker_intersection_voxels": int(
                    best["marker_intersection_voxels"]
                ),
                "best_split_candidate_id": int(split["candidate_id"]),
                "best_split_center_distance": float(split["center_distance"]),
                "best_primary_split_candidate_id": int(primary["candidate_id"]),
                "best_primary_split_center_distance": float(
                    primary["center_distance"]
                ),
                "best_merged_candidate_id": int(merged["candidate_id"]),
                "best_merged_center_distance": float(merged["center_distance"]),
            }
            frame_rows.append(result)
            candidate_rows.append(result)
            object_records[(artifact.frame, gt_track_id)] = result
        frame_reports.append(
            {
                "frame": artifact.frame,
                "ground_truth_objects": len(frame_rows),
                "best_any_center_pass": sum(
                    float(row["best_any_center_distance"])
                    <= maximum_center_distance
                    for row in frame_rows
                ),
                "primary_split_center_pass": sum(
                    float(row["best_primary_split_center_distance"])
                    <= maximum_center_distance
                    for row in frame_rows
                ),
            }
        )

    candidate_output.parent.mkdir(parents=True, exist_ok=True)
    with candidate_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields)
        writer.writeheader()
        writer.writerows(candidate_rows)

    engine = sqla.create_engine(database_path)
    with Session(engine) as session:
        temporal_edges = {
            (int(source), int(target))
            for source, target in session.query(LinkDB.source_id, LinkDB.target_id).all()
        }
        selected_edges = {
            (int(parent_id), int(node_id))
            for node_id, parent_id, selected in session.query(
                NodeDB.id, NodeDB.parent_id, NodeDB.selected
            ).all()
            if bool(selected) and parent_id is not None and int(parent_id) >= 0
        }

    artifact_by_index = {artifact.frame_index: artifact for artifact in artifacts}
    pair_lookup = {
        artifact.frame: {
            tuple(sorted((int(pair["daughter_a"]), int(pair["daughter_b"]))))
            for pair in artifact.pairs
        }
        for artifact in artifacts
    }
    temporal_pair_lookup = {
        (
            row["parent_frame"],
            row["child_frame"],
            int(row["parent_candidate_id"]),
            *sorted((int(row["daughter_a"]), int(row["daughter_b"]))),
        )
        for row in read_csv(raw_feature_path)
    }
    children_by_event: dict[tuple[int, int], list[int]] = defaultdict(list)
    for child_id, (start, _end, parent_id) in tracks.items():
        if parent_id != 0 and start in artifact_by_index and start - 1 in artifact_by_index:
            children_by_event[(parent_id, start)].append(child_id)

    division_fields = [
        "division_frame",
        "parent_gt_id",
        "daughter_a_gt_id",
        "daughter_b_gt_id",
        "parent_candidate_id",
        "daughter_a_candidate_id",
        "daughter_b_candidate_id",
        "parent_candidate_center_distance",
        "daughter_a_candidate_center_distance",
        "daughter_b_candidate_center_distance",
        "cell_lumen_triplet_center_pass",
        "same_frame_pair_exists",
        "temporal_candidate_pair_exists",
        "parent_ultrack_node_id",
        "daughter_a_ultrack_node_id",
        "daughter_b_ultrack_node_id",
        "parent_mapping_iou",
        "daughter_a_mapping_iou",
        "daughter_b_mapping_iou",
        "ultrack_mapping_iou_pass",
        "both_temporal_edges_exist",
        "pair_variable_reachable",
        "both_edges_selected",
    ]
    division_rows: list[dict[str, object]] = []
    non_binary_events = 0

    def mapped_candidate(frame: str, candidate_id: int) -> dict[str, object] | None:
        if candidate_id < 1:
            return None
        return mapping.get((frame, "split", candidate_id))

    for (parent_gt_id, division_frame), daughter_ids in sorted(
        children_by_event.items(), key=lambda item: (item[0][1], item[0][0])
    ):
        daughter_ids = sorted(daughter_ids)
        if len(daughter_ids) != 2:
            non_binary_events += 1
            continue
        parent_frame = artifact_by_index[division_frame - 1].frame
        child_frame = artifact_by_index[division_frame].frame
        parent = object_records.get((parent_frame, parent_gt_id))
        daughter_a = object_records.get((child_frame, daughter_ids[0]))
        daughter_b = object_records.get((child_frame, daughter_ids[1]))
        if parent is None or daughter_a is None or daughter_b is None:
            continue
        parent_candidate_id = int(parent["best_primary_split_candidate_id"])
        daughter_a_candidate_id = int(daughter_a["best_primary_split_candidate_id"])
        daughter_b_candidate_id = int(daughter_b["best_primary_split_candidate_id"])
        candidate_triplet = (parent, daughter_a, daughter_b)
        triplet_pass = all(
            float(item["best_primary_split_center_distance"])
            <= maximum_center_distance
            for item in candidate_triplet
        )
        pair_key = tuple(sorted((daughter_a_candidate_id, daughter_b_candidate_id)))
        pair_exists = daughter_a_candidate_id > 0 and daughter_b_candidate_id > 0 and (
            pair_key in pair_lookup[child_frame]
        )
        temporal_pair_exists = (
            parent_candidate_id > 0
            and daughter_a_candidate_id > 0
            and daughter_b_candidate_id > 0
            and (
                parent_frame,
                child_frame,
                parent_candidate_id,
                *pair_key,
            )
            in temporal_pair_lookup
        )

        parent_mapping = mapped_candidate(parent_frame, parent_candidate_id)
        daughter_a_mapping = mapped_candidate(child_frame, daughter_a_candidate_id)
        daughter_b_mapping = mapped_candidate(child_frame, daughter_b_candidate_id)
        mapped_triplet = (parent_mapping, daughter_a_mapping, daughter_b_mapping)
        mapping_pass = all(
            item is not None and float(item["iou"]) >= mapping_minimum_iou
            for item in mapped_triplet
        )
        node_ids = [
            int(item["ultrack_node_id"]) if item is not None else -1
            for item in mapped_triplet
        ]
        parent_node_id, daughter_a_node_id, daughter_b_node_id = node_ids
        both_edges = (
            parent_node_id >= 0
            and daughter_a_node_id >= 0
            and daughter_b_node_id >= 0
            and daughter_a_node_id != daughter_b_node_id
            and (parent_node_id, daughter_a_node_id) in temporal_edges
            and (parent_node_id, daughter_b_node_id) in temporal_edges
        )
        both_selected = both_edges and (
            (parent_node_id, daughter_a_node_id) in selected_edges
            and (parent_node_id, daughter_b_node_id) in selected_edges
        )
        division_rows.append(
            {
                "division_frame": division_frame,
                "parent_gt_id": parent_gt_id,
                "daughter_a_gt_id": daughter_ids[0],
                "daughter_b_gt_id": daughter_ids[1],
                "parent_candidate_id": parent_candidate_id,
                "daughter_a_candidate_id": daughter_a_candidate_id,
                "daughter_b_candidate_id": daughter_b_candidate_id,
                "parent_candidate_center_distance": parent[
                    "best_primary_split_center_distance"
                ],
                "daughter_a_candidate_center_distance": daughter_a[
                    "best_primary_split_center_distance"
                ],
                "daughter_b_candidate_center_distance": daughter_b[
                    "best_primary_split_center_distance"
                ],
                "cell_lumen_triplet_center_pass": int(triplet_pass),
                "same_frame_pair_exists": int(pair_exists),
                "temporal_candidate_pair_exists": int(temporal_pair_exists),
                "parent_ultrack_node_id": parent_node_id,
                "daughter_a_ultrack_node_id": daughter_a_node_id,
                "daughter_b_ultrack_node_id": daughter_b_node_id,
                "parent_mapping_iou": (
                    float(parent_mapping["iou"]) if parent_mapping is not None else 0.0
                ),
                "daughter_a_mapping_iou": (
                    float(daughter_a_mapping["iou"])
                    if daughter_a_mapping is not None
                    else 0.0
                ),
                "daughter_b_mapping_iou": (
                    float(daughter_b_mapping["iou"])
                    if daughter_b_mapping is not None
                    else 0.0
                ),
                "ultrack_mapping_iou_pass": int(mapping_pass),
                "both_temporal_edges_exist": int(both_edges),
                "pair_variable_reachable": int(
                    triplet_pass
                    and temporal_pair_exists
                    and mapping_pass
                    and both_edges
                ),
                "both_edges_selected": int(both_selected),
            }
        )

    division_output.parent.mkdir(parents=True, exist_ok=True)
    with division_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=division_fields)
        writer.writeheader()
        writer.writerows(division_rows)

    return {
        "candidate_output": str(candidate_output),
        "division_output": str(division_output),
        "maximum_center_distance": maximum_center_distance,
        "mapping_minimum_iou": mapping_minimum_iou,
        "ctc_tra_labels_are_center_markers_not_shape_masks": True,
        "ground_truth_objects": len(candidate_rows),
        "best_any_center_pass": sum(
            float(row["best_any_center_distance"]) <= maximum_center_distance
            for row in candidate_rows
        ),
        "primary_split_center_pass": sum(
            float(row["best_primary_split_center_distance"])
            <= maximum_center_distance
            for row in candidate_rows
        ),
        "binary_division_events": len(division_rows),
        "cell_lumen_triplet_center_pass": sum(
            int(row["cell_lumen_triplet_center_pass"]) for row in division_rows
        ),
        "same_frame_pair_exists": sum(
            int(row["same_frame_pair_exists"]) for row in division_rows
        ),
        "temporal_candidate_pair_exists": sum(
            int(row["temporal_candidate_pair_exists"]) for row in division_rows
        ),
        "both_temporal_edges_exist": sum(
            int(row["both_temporal_edges_exist"]) for row in division_rows
        ),
        "pair_variable_reachable": sum(
            int(row["pair_variable_reachable"]) for row in division_rows
        ),
        "both_edges_selected": sum(
            int(row["both_edges_selected"]) for row in division_rows
        ),
        "non_binary_events_skipped": non_binary_events,
        "frames": frame_reports,
        "ground_truth_used_for_inference": False,
        "status": "PASS",
    }


def run_ultrack(paths: list[Path], args: argparse.Namespace) -> dict[str, object]:
    reports = [validate_artifact(path, connectivity=not args.skip_connectivity) for path in paths]
    artifacts = ordered_artifacts(paths, arrays=True)
    foreground, contours = stack_ultrack_inputs(artifacts)

    repo = args.ultrack_repo.resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        import ultrack
        from ultrack.config import MainConfig
    except Exception as exc:
        raise RuntimeError(
            "The shadow adapter is valid, but this Python environment cannot import the local "
            f"Ultrack repo at {repo}. Install Ultrack's declared dependencies in a dedicated "
            "environment before using run-ultrack. The adapter does not install them automatically. "
            f"Original import error: {type(exc).__name__}: {exc}"
        ) from exc

    working_dir = args.working_dir.resolve()
    working_dir.mkdir(parents=True, exist_ok=True)
    ascii_staging_used = not _path_is_ascii(working_dir)
    runtime_working_dir = (
        Path(tempfile.mkdtemp(prefix="cell_lumen_ultrack_"))
        if ascii_staging_used
        else working_dir
    )
    config = MainConfig()
    config.data_config.working_dir = runtime_working_dir
    config.segmentation_config.min_area = args.min_area
    config.segmentation_config.max_area = args.max_area
    config.linking_config.max_distance = args.max_distance
    config.tracking_config.window_size = args.window_size
    config.tracking_config.overlap_size = args.overlap_size
    config.tracking_config.solver_name = args.solver

    solve_kwargs: dict[str, object] = {}
    division_pair_rows = 0
    if args.division_pair_node_scores is not None:
        import pandas as pd

        pair_score_path = args.division_pair_node_scores.resolve()
        pair_scores = pd.read_csv(pair_score_path)
        required = {"source_id", "target_id_a", "target_id_b", "weight"}
        missing = sorted(required - set(pair_scores.columns))
        if missing:
            raise ValueError(
                f"Division pair node score table is missing columns: {missing}"
            )
        solve_kwargs["division_pair_potentials"] = pair_scores
        division_pair_rows = len(pair_scores)

    ultrack.track(
        config,
        foreground=foreground,
        contours=contours,
        scale=(artifacts[0].z_scale, 1.0, 1.0),
        overwrite="all",
        solve_kwargs=solve_kwargs,
    )
    tracks, graph = ultrack.to_tracks_layer(config, include_parents=True)
    tracks_path = runtime_working_dir / "tracks.csv"
    graph_path = runtime_working_dir / "graph.json"
    tracks.to_csv(tracks_path, index=False)
    graph_path.write_text(json.dumps(graph, indent=2, default=int) + "\n")
    mapping_path = runtime_working_dir / "candidate_node_mapping.csv"
    mapping_summary: dict[str, object] | None = None
    mapping: dict[tuple[str, str, int], dict[str, object]] = {}
    if not args.skip_candidate_node_mapping:
        mapping_summary, mapping = write_candidate_node_mapping(
            artifacts,
            config.data_config.database_path,
            mapping_path,
        )

    raw_feature_path = runtime_working_dir / "temporal_division_features.csv"
    mapped_feature_path = runtime_working_dir / "mapped_division_pair_features.csv"
    raw_feature_summary: dict[str, object] | None = None
    mapped_feature_summary: dict[str, object] | None = None
    if not args.skip_temporal_division_features:
        if args.skip_candidate_node_mapping:
            raise ValueError(
                "Temporal division features require candidate-node mapping. "
                "Remove --skip-candidate-node-mapping or also pass "
                "--skip-temporal-division-features."
            )
        # Exhaustive daughter-pair features are a research audit, not part of
        # Ultrack's tracking solve. Dense Biohub frames can create hundreds of
        # thousands of pair rows even in a five-frame smoke test, so production
        # tracking may explicitly skip this independent post-solve artifact.
        raw_feature_summary = write_temporal_features(
            [artifact.path for artifact in artifacts],
            raw_feature_path,
            (
                args.pair_candidate_distance
                if args.pair_candidate_distance is not None
                else args.max_distance
            ),
        )
        mapped_feature_summary = write_mapped_division_features(
            raw_feature_path,
            mapping,
            config.data_config.database_path,
            mapped_feature_path,
            args.mapping_min_iou,
        )
    ctc_oracle_summary: dict[str, object] | None = None
    if args.ctc_tra_dir is not None:
        if mapping_summary is None or raw_feature_summary is None:
            raise ValueError(
                "CTC oracle reports require candidate mapping and temporal division "
                "features; do not use either --skip-* option."
            )
        ctc_oracle_summary = write_ctc_oracle_reports(
            artifacts,
            args.ctc_tra_dir,
            mapping,
            config.data_config.database_path,
            raw_feature_path,
            args.mapping_min_iou,
            args.ctc_center_distance,
            runtime_working_dir / "ctc_candidate_oracle.csv",
            runtime_working_dir / "ctc_division_oracle.csv",
        )

    if ascii_staging_used:
        for source in runtime_working_dir.iterdir():
            if source.is_file():
                shutil.copy2(source, working_dir / source.name)
        shutil.rmtree(runtime_working_dir)
        if mapping_summary is not None:
            mapping_summary["output"] = str(working_dir / mapping_path.name)
        if raw_feature_summary is not None:
            raw_feature_summary["output"] = str(working_dir / raw_feature_path.name)
        if mapped_feature_summary is not None:
            mapped_feature_summary["output"] = str(working_dir / mapped_feature_path.name)
        if ctc_oracle_summary is not None:
            ctc_oracle_summary["candidate_output"] = str(
                working_dir / "ctc_candidate_oracle.csv"
            )
            ctc_oracle_summary["division_output"] = str(
                working_dir / "ctc_division_oracle.csv"
            )
    tracks_path = working_dir / "tracks.csv"
    graph_path = working_dir / "graph.json"
    return {
        "working_dir": str(working_dir),
        "ascii_staging_used": ascii_staging_used,
        "tracks_csv": str(tracks_path),
        "graph_json": str(graph_path),
        "track_rows": len(tracks),
        "division_pair_rows": division_pair_rows,
        "candidate_node_mapping": mapping_summary,
        "raw_division_features": raw_feature_summary,
        "mapped_division_features": mapped_feature_summary,
        "ctc_oracle": ctc_oracle_summary,
        "validation": reports,
        "status": "PASS",
    }


def add_artifact_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("artifacts", nargs="+", type=Path, help="Frame artifact directories")
    parser.add_argument(
        "--skip-connectivity",
        action="store_true",
        help="Skip the expensive independent 6-neighbor audit",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Audit shadow files and topology")
    add_artifact_argument(validate)

    prepare = subparsers.add_parser("prepare", help="Create a TZYX Ultrack input NPZ")
    add_artifact_argument(prepare)
    prepare.add_argument("--output", type=Path, required=True)

    temporal = subparsers.add_parser(
        "temporal-features", help="Export exhaustive cross-frame q_(p,a,b) feature rows"
    )
    temporal.add_argument("artifacts", nargs="+", type=Path)
    temporal.add_argument("--output", type=Path, required=True)
    temporal.add_argument(
        "--max-parent-distance",
        type=float,
        help=(
            "Optionally add all daughter pairs that are both within this anisotropic "
            "distance of a parent. Omit to retain merged-root pairs only."
        ),
    )

    run = subparsers.add_parser("run-ultrack", help="Run the local Ultrack repo when installed")
    add_artifact_argument(run)
    default_repo = Path(__file__).resolve().parents[2] / "Ultrack"
    run.add_argument("--ultrack-repo", type=Path, default=default_repo)
    run.add_argument("--working-dir", type=Path, required=True)
    run.add_argument(
        "--division-pair-node-scores",
        type=Path,
        help=(
            "Optional calibrated source_id,target_id_a,target_id_b,weight CSV "
            "already mapped to Ultrack hierarchy node IDs"
        ),
    )
    run.add_argument("--min-area", type=int, default=100)
    run.add_argument("--max-area", type=int, default=1_000_000)
    run.add_argument("--max-distance", type=float, default=15.0)
    run.add_argument(
        "--pair-candidate-distance",
        type=float,
        help=(
            "Parent-to-daughter radius for temporal-neighborhood pair features. "
            "Defaults to --max-distance."
        ),
    )
    run.add_argument("--mapping-min-iou", type=float, default=0.5)
    run.add_argument(
        "--skip-candidate-node-mapping",
        action="store_true",
        help=(
            "Skip the independent Cell Lumen mask-to-Ultrack hierarchy IoU audit. "
            "Tracking and track export still run."
        ),
    )
    run.add_argument(
        "--skip-temporal-division-features",
        action="store_true",
        help=(
            "Skip exhaustive post-solve daughter-pair feature tables. This does not "
            "change Ultrack segmentation, linking, or ILP selection."
        ),
    )
    run.add_argument(
        "--ctc-tra-dir",
        type=Path,
        help=(
            "Optional CTC TRA directory containing man_track.txt and man_trackNNN.tif. "
            "Used only for post-solve candidate and graph reachability audits."
        ),
    )
    run.add_argument(
        "--ctc-center-distance",
        type=float,
        default=15.0,
        help=(
            "Maximum anisotropic center distance for a CTC TRA candidate hit. "
            "XY uses pixels and Z is multiplied by each artifact's z_scale."
        ),
    )
    run.add_argument("--window-size", type=int)
    run.add_argument("--overlap-size", type=int, default=1)
    run.add_argument("--solver", choices=("", "CBC", "GUROBI"), default="")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "validate":
            result: object = [
                validate_artifact(path, connectivity=not args.skip_connectivity)
                for path in args.artifacts
            ]
        elif args.command == "prepare":
            result = prepare_npz(
                args.artifacts, args.output, connectivity=not args.skip_connectivity
            )
        elif args.command == "temporal-features":
            result = write_temporal_features(
                args.artifacts, args.output, args.max_parent_distance
            )
        elif args.command == "run-ultrack":
            result = run_ultrack(args.artifacts, args)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
