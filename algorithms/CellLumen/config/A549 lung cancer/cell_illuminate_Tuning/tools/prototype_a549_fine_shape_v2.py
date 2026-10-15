#!/usr/bin/env python3
"""Spacing aware body anchored FineShape v2 for visual review.

FineShape v1 is intentionally kept unchanged so the July 23 visual result stays
exactly reproducible.  This opt-in v2 replaces whole-component acceptance with
voxel-wise evidence growth.  It uses the existing automatic ellipsoid only as
an anchor, never reads a manual size CSV, and never changes the Cell Lumen body
CSV.

The important distinction is that the automatic body and exterior growth use
two different coordinate descriptions:

* ``z_scale`` reconstructs the already validated AutoShape ellipsoid exactly.
* ``voxel_size_*`` measures new growth in physical acquisition units.

That separation prevents a FineShape experiment from silently changing the
validated body while still making a 1.0 micron Z step more expensive than a
0.126 micron XY step.
"""

from __future__ import annotations

import argparse
import csv
import heapq
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence


def read_tiff(path: Path) -> np.ndarray:
    # Pillow reads the microscope's private calibration tags without printing
    # one warning per page, which keeps the live FineShape log readable.  Its
    # decoded uint16 stack is byte-identical to OpenCV for the A549 source.
    with Image.open(path) as image:
        volume = np.stack(
            [np.asarray(page) for page in ImageSequence.Iterator(image)],
            axis=0,
        )
    if volume.ndim != 3 or volume.size == 0:
        raise RuntimeError(f"Could not read a 3D TIFF stack from {path}: shape={volume.shape}")
    return volume


def write_tiff(path: Path, volume: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pages = [np.ascontiguousarray(page) for page in volume]
    if not cv2.imwritemulti(str(path), pages):
        raise RuntimeError(f"Could not write TIFF stack: {path}")


def read_cell(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise RuntimeError(f"Expected one automatic body in {path}, found {len(rows)}")
    row = rows[0]
    return {
        key: float(row[key])
        for key in ("x", "y", "z", "majorRadius", "bRadius", "minorRadius")
    }


def automatic_body(
    shape: tuple[int, int, int],
    cell: dict[str, float],
    z_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild the frozen AutoShape ellipsoid and its outside radial distance."""

    zz, yy, xx = np.indices(shape, dtype=np.float32)
    normalized_radius = np.sqrt(
        ((xx - cell["x"]) / cell["majorRadius"]) ** 2
        + ((yy - cell["y"]) / cell["bRadius"]) ** 2
        + (((zz - cell["z"]) * z_scale) / cell["minorRadius"]) ** 2
    )
    body = normalized_radius <= 1.0
    minimum_radius = min(cell["majorRadius"], cell["bRadius"], cell["minorRadius"])
    approximate_distance = np.maximum(normalized_radius - 1.0, 0.0) * minimum_radius
    return body, approximate_distance


def local_contrast(raw: np.ndarray, signal_sigma: float, background_sigma: float) -> np.ndarray:
    """Compute the same per-XY-slice local contrast used by FineShape v1."""

    result = []
    for raw_slice in raw.astype(np.float32):
        signal = cv2.GaussianBlur(
            raw_slice,
            (0, 0),
            signal_sigma,
            signal_sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
        background = cv2.GaussianBlur(
            raw_slice,
            (0, 0),
            background_sigma,
            background_sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
        result.append(np.maximum(signal - background, 0.0))
    contrast = np.stack(result)
    positive = contrast[contrast > 0.0]
    normalizer = float(np.percentile(positive, 99.5)) if positive.size else 1.0
    return np.clip(contrast / max(normalizer, 1.0e-6), 0.0, 1.0)


def box_counts(mask: np.ndarray, radius: int) -> np.ndarray:
    """Count supporting voxels in an XY square without blurring across Z."""

    size = max(0, int(radius)) * 2 + 1
    result = np.empty(mask.shape, dtype=np.float32)
    for z_index, mask_slice in enumerate(mask):
        result[z_index] = cv2.boxFilter(
            mask_slice.astype(np.float32),
            ddepth=-1,
            ksize=(size, size),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
    return result


def build_cross_z_evidence(
    low: np.ndarray,
    high: np.ndarray,
    contrast: np.ndarray,
    axial_profile: np.ndarray,
    *,
    radius: int,
    voxel_size_y: float,
    voxel_size_x: float,
    min_overlap: float,
    min_high_voxels: int,
    min_high_fraction: float,
    min_correlation: float,
    min_axial_profile_fraction: float,
    max_centroid_shift: float,
    min_area_ratio: float,
    max_area_ratio: float,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Build a gate for every adjacent-Z edge using two-slice local evidence.

    A direct low-threshold contact is not enough.  Both slices must contain a
    locally overlapping footprint, recurrent high evidence, a plausible area
    ratio, and a small XY centroid shift.  These tests describe image evidence;
    none of them encodes a fixed A549 radius or a maximum cell size.
    """

    z_count, rows, cols = low.shape
    if z_count < 2:
        return np.zeros((0, rows, cols), dtype=bool), {
            "candidate_cross_z_edges": 0,
            "accepted_cross_z_edges": 0,
        }

    radius = max(0, int(radius))
    size = radius * 2 + 1
    yy, xx = np.indices((rows, cols), dtype=np.float32)
    allowed = np.zeros((z_count - 1, rows, cols), dtype=bool)
    candidate_edges = 0

    def local_sum(image: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(
            image.astype(np.float32),
            ddepth=-1,
            ksize=(size, size),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )

    for z_index in range(z_count - 1):
        first = low[z_index]
        second = low[z_index + 1]
        direct = first & second
        candidate_edges += int(np.count_nonzero(direct))
        if not np.any(direct):
            continue

        count_first = local_sum(first)
        count_second = local_sum(second)
        overlap_count = local_sum(first & second)
        high_count = local_sum(high[z_index]) + local_sum(high[z_index + 1])

        # Real axial structure should persist coherently across adjacent optical
        # slices.  A sparse accidental bridge can satisfy Boolean overlap while
        # its local intensity pattern remains uncorrelated.  Local Pearson
        # correlation tests that missing evidence without assuming any cell
        # radius or hard Z range.
        first_signal = contrast[z_index].astype(np.float32)
        second_signal = contrast[z_index + 1].astype(np.float32)
        sample_count = float(size * size)
        sum_first = local_sum(first_signal)
        sum_second = local_sum(second_signal)
        sum_first_squared = local_sum(first_signal * first_signal)
        sum_second_squared = local_sum(second_signal * second_signal)
        sum_product = local_sum(first_signal * second_signal)
        covariance = sum_product - (sum_first * sum_second / sample_count)
        variance_first = sum_first_squared - (sum_first * sum_first / sample_count)
        variance_second = sum_second_squared - (sum_second * sum_second / sample_count)
        correlation = covariance / np.sqrt(
            np.maximum(variance_first * variance_second, 1.0e-12)
        )

        minimum_count = np.maximum(np.minimum(count_first, count_second), 1.0)
        overlap_fraction = overlap_count / minimum_count
        high_fraction = high_count / np.maximum(count_first + count_second, 1.0)
        area_ratio = count_second / np.maximum(count_first, 1.0)

        first_x = local_sum(first.astype(np.float32) * xx) / np.maximum(count_first, 1.0)
        first_y = local_sum(first.astype(np.float32) * yy) / np.maximum(count_first, 1.0)
        second_x = local_sum(second.astype(np.float32) * xx) / np.maximum(count_second, 1.0)
        second_y = local_sum(second.astype(np.float32) * yy) / np.maximum(count_second, 1.0)
        centroid_shift = np.sqrt(
            ((first_x - second_x) * voxel_size_x) ** 2
            + ((first_y - second_y) * voxel_size_y) ** 2
        )

        allowed[z_index] = (
            direct
            & (overlap_fraction >= min_overlap)
            & (high_count >= max(0, min_high_voxels))
            & (high_fraction >= min_high_fraction)
            & (correlation >= min_correlation)
            & (
                min(float(axial_profile[z_index]), float(axial_profile[z_index + 1]))
                >= min_axial_profile_fraction
            )
            & (centroid_shift <= max_centroid_shift)
            & (area_ratio >= min_area_ratio)
            & (area_ratio <= max_area_ratio)
        )

    return allowed, {
        "candidate_cross_z_edges": candidate_edges,
        "accepted_cross_z_edges": int(np.count_nonzero(allowed)),
    }


def normalized_axial_profile(contrast: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Measure the data-driven axial signal envelope inside the body footprint.

    This profile is deliberately derived from the current TIFF rather than from
    a fixed Z radius.  It tells the cross-Z gate whether an adjacent slice pair
    lies inside the acquisition's coherent object signal or only in the weak
    axial tail.  It never crops XY-only protrusions and does not change the
    automatic body.
    """

    body_xy = np.any(body, axis=0)
    if not np.any(body_xy):
        return np.ones(contrast.shape[0], dtype=np.float32)
    profile = np.mean(contrast[:, body_xy], axis=1).astype(np.float32)
    maximum = float(np.max(profile)) if profile.size else 0.0
    if maximum <= 1.0e-12:
        return np.ones(contrast.shape[0], dtype=np.float32)
    return profile / maximum


def grow_evidence_paths(
    candidate: np.ndarray,
    strong: np.ndarray,
    anchor: np.ndarray,
    cross_z_allowed: np.ndarray,
    *,
    voxel_size_z: float,
    voxel_size_y: float,
    voxel_size_x: float,
    max_weak_distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grow one voxel at a time while tracking unsupported physical distance.

    Strong local evidence resets the weak-distance budget to zero.  A merely
    low-threshold step consumes its true physical length.  This makes one Z step
    cost roughly eight times one XY step for A549 and prevents a single hidden
    bridge from admitting an entire low-threshold component at once.
    """

    z_count, rows, cols = candidate.shape
    best_weak = np.full(candidate.shape, np.inf, dtype=np.float32)
    predecessor = np.zeros(candidate.shape, dtype=np.uint8)
    queue: list[tuple[float, int, int, int]] = []

    for z, y, x in np.argwhere(anchor):
        z_i, y_i, x_i = int(z), int(y), int(x)
        initial = 0.0 if strong[z_i, y_i, x_i] else min(
            max_weak_distance,
            min(voxel_size_x, voxel_size_y),
        )
        if initial < best_weak[z_i, y_i, x_i]:
            best_weak[z_i, y_i, x_i] = initial
            heapq.heappush(queue, (initial, z_i, y_i, x_i))

    # The predecessor codes point from a grown voxel back toward the body.
    neighbors = (
        (-1, 0, 0, voxel_size_z, 1),
        (1, 0, 0, voxel_size_z, 2),
        (0, -1, 0, voxel_size_y, 3),
        (0, 1, 0, voxel_size_y, 4),
        (0, 0, -1, voxel_size_x, 5),
        (0, 0, 1, voxel_size_x, 6),
    )

    while queue:
        weak_distance, z, y, x = heapq.heappop(queue)
        if weak_distance > float(best_weak[z, y, x]) + 1.0e-7:
            continue
        for dz, dy, dx, step, predecessor_code in neighbors:
            nz, ny, nx = z + dz, y + dy, x + dx
            if not (0 <= nz < z_count and 0 <= ny < rows and 0 <= nx < cols):
                continue
            if not candidate[nz, ny, nx]:
                continue
            if dz != 0:
                pair_index = min(z, nz)
                if not cross_z_allowed[pair_index, y, x]:
                    continue

            new_weak = 0.0 if strong[nz, ny, nx] else weak_distance + step
            if new_weak > max_weak_distance + 1.0e-7:
                continue
            if new_weak + 1.0e-7 >= float(best_weak[nz, ny, nx]):
                continue
            best_weak[nz, ny, nx] = new_weak
            predecessor[nz, ny, nx] = predecessor_code
            heapq.heappush(queue, (new_weak, nz, ny, nx))

    reached = np.isfinite(best_weak)
    return reached, best_weak, predecessor


def label_and_filter_branches(
    reached: np.ndarray,
    high: np.ndarray,
    contrast: np.ndarray,
    distance_from_body: np.ndarray,
    best_weak: np.ndarray,
    local_low_counts: np.ndarray,
    cross_z_allowed: np.ndarray,
    *,
    min_high_voxels: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int | str]]]:
    """Label reached branches and retain only branches with repeated high evidence."""

    labels = np.zeros(reached.shape, dtype=np.uint16)
    accepted = np.zeros(reached.shape, dtype=bool)
    visited = np.zeros(reached.shape, dtype=bool)
    z_count, rows, cols = reached.shape
    metrics: list[dict[str, float | int | str]] = []
    branch_id = 0
    neighbors = (
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    )

    for seed_z, seed_y, seed_x in np.argwhere(reached):
        seed = (int(seed_z), int(seed_y), int(seed_x))
        if visited[seed]:
            continue
        branch_id += 1
        queue = deque([seed])
        visited[seed] = True
        coordinates: list[tuple[int, int, int]] = []
        cross_z_links = 0
        while queue:
            z, y, x = queue.popleft()
            coordinates.append((z, y, x))
            for dz, dy, dx in neighbors:
                nz, ny, nx = z + dz, y + dy, x + dx
                if not (0 <= nz < z_count and 0 <= ny < rows and 0 <= nx < cols):
                    continue
                if visited[nz, ny, nx] or not reached[nz, ny, nx]:
                    continue
                if dz != 0 and not cross_z_allowed[min(z, nz), y, x]:
                    continue
                visited[nz, ny, nx] = True
                if dz != 0:
                    cross_z_links += 1
                queue.append((nz, ny, nx))

        coords = np.asarray(coordinates, dtype=np.int32)
        index = (coords[:, 0], coords[:, 1], coords[:, 2])
        high_voxels = int(np.count_nonzero(high[index]))
        is_accepted = high_voxels >= max(1, int(min_high_voxels))
        if is_accepted:
            accepted[index] = True
            labels[index] = branch_id

        # Unlike v1, every vector below is indexed by the same explicit coords.
        # This avoids the BFS-order versus C-order mismatch that made v1's
        # far-coordinate PCA diagnostic unreliable.
        branch_distances = distance_from_body[index]
        branch_weak = best_weak[index]
        metrics.append({
            "branch": branch_id,
            "voxels": int(len(coords)),
            "high_voxels": high_voxels,
            "high_fraction": float(high_voxels / max(len(coords), 1)),
            "min_body_distance": float(np.min(branch_distances)),
            "max_body_distance": float(np.max(branch_distances)),
            "mean_contrast": float(np.mean(contrast[index])),
            "z_min": int(np.min(coords[:, 0])),
            "z_max": int(np.max(coords[:, 0])),
            "z_span_slices": int(np.max(coords[:, 0]) - np.min(coords[:, 0]) + 1),
            "cross_z_links": cross_z_links,
            "max_weak_distance": float(np.max(branch_weak)),
            "minimum_xy_support": int(np.min(local_low_counts[index])),
            "accepted": int(is_accepted),
            "reason": "geodesic_evidence_path" if is_accepted else "insufficient_high_evidence",
        })

    return accepted, labels, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cell-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument("--voxel-size-z", type=float, default=1.0)
    parser.add_argument("--voxel-size-y", type=float, default=1.0)
    parser.add_argument("--voxel-size-x", type=float, default=1.0)
    parser.add_argument("--signal-sigma", type=float, default=1.0)
    parser.add_argument("--background-sigma", type=float, default=12.0)
    parser.add_argument("--high-percentile", type=float, default=97.0)
    parser.add_argument("--low-percentile", type=float, default=92.0)
    parser.add_argument("--anchor-distance", type=float, default=2.5)
    parser.add_argument("--boundary-detail-distance", type=float, default=6.0)
    parser.add_argument("--min-high-voxels", type=int, default=3)
    parser.add_argument("--min-far-voxels", type=int, default=5)
    parser.add_argument("--min-far-linearity", type=float, default=1.4)
    parser.add_argument("--connectivity-mode", choices=("six3d", "slice2d"), default="six3d")
    parser.add_argument("--axial-margin-voxels", type=float, default=-1.0)
    parser.add_argument("--local-density-radius", type=int, default=1)
    parser.add_argument("--min-lateral-support-voxels", type=int, default=2)
    parser.add_argument("--strong-local-min-high-voxels", type=int, default=2)
    parser.add_argument("--strong-local-min-high-fraction", type=float, default=0.10)
    parser.add_argument("--max-weak-distance", type=float, default=1.0)
    parser.add_argument("--cross-z-radius", type=int, default=2)
    parser.add_argument("--cross-z-min-overlap", type=float, default=0.25)
    parser.add_argument("--cross-z-min-high-voxels", type=int, default=2)
    parser.add_argument("--cross-z-min-high-fraction", type=float, default=0.10)
    parser.add_argument("--cross-z-min-correlation", type=float, default=0.30)
    parser.add_argument("--cross-z-min-axial-profile-fraction", type=float, default=0.30)
    parser.add_argument("--cross-z-max-centroid-shift", type=float, default=0.50)
    parser.add_argument("--cross-z-min-area-ratio", type=float, default=0.33)
    parser.add_argument("--cross-z-max-area-ratio", type=float, default=3.0)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for name in ("z_scale", "voxel_size_z", "voxel_size_y", "voxel_size_x"):
        if not float(getattr(args, name)) > 0.0:
            raise ValueError(f"{name} must be positive")
    if args.low_percentile > args.high_percentile:
        raise ValueError("low_percentile must not exceed high_percentile")
    if args.max_weak_distance < 0.0:
        raise ValueError("max_weak_distance must be nonnegative")
    if not 0.0 <= args.cross_z_min_overlap <= 1.0:
        raise ValueError("cross_z_min_overlap must be between zero and one")
    if not 0.0 <= args.cross_z_min_high_fraction <= 1.0:
        raise ValueError("cross_z_min_high_fraction must be between zero and one")
    if not -1.0 <= args.cross_z_min_correlation <= 1.0:
        raise ValueError("cross_z_min_correlation must be between minus one and one")
    if not 0.0 <= args.cross_z_min_axial_profile_fraction <= 1.0:
        raise ValueError("cross_z_min_axial_profile_fraction must be between zero and one")
    if not 0.0 < args.cross_z_min_area_ratio <= args.cross_z_max_area_ratio:
        raise ValueError("cross-Z area ratio limits are invalid")


def main() -> None:
    args = parse_args()
    validate_args(args)

    raw = read_tiff(args.raw)
    cell = read_cell(args.cell_csv)
    body, distance_from_body = automatic_body(raw.shape, cell, args.z_scale)
    contrast = local_contrast(raw, args.signal_sigma, args.background_sigma)
    positive = contrast[contrast > 0.0]
    if positive.size == 0:
        raise RuntimeError("Local contrast volume has no positive values")
    high_threshold = float(np.percentile(positive, args.high_percentile))
    low_threshold = float(np.percentile(positive, args.low_percentile))
    high = contrast >= high_threshold
    low = contrast >= low_threshold
    axial_profile = normalized_axial_profile(contrast, body)

    outside_support = low & ~body
    if args.axial_margin_voxels >= 0.0:
        # This remains a diagnostic option only.  The v2 YAML leaves it disabled
        # because a fixed axial crop would encode an unknown future cell size.
        z_coordinates = np.arange(raw.shape[0], dtype=np.float32)[:, None, None]
        axial_limit = cell["minorRadius"] + args.axial_margin_voxels * args.z_scale
        outside_support &= np.abs((z_coordinates - cell["z"]) * args.z_scale) <= axial_limit

    local_low_counts = box_counts(low, args.local_density_radius)
    local_high_counts = box_counts(high, args.local_density_radius)
    local_high_fraction = local_high_counts / np.maximum(local_low_counts, 1.0)
    strong = high | (
        (local_high_counts >= args.strong_local_min_high_voxels)
        & (local_high_fraction >= args.strong_local_min_high_fraction)
    )
    candidate = outside_support & (
        (local_low_counts >= args.min_lateral_support_voxels) | strong
    )
    anchor = candidate & (distance_from_body <= args.anchor_distance) & strong

    if args.connectivity_mode == "slice2d":
        cross_z_allowed = np.zeros((max(raw.shape[0] - 1, 0), raw.shape[1], raw.shape[2]), dtype=bool)
        cross_z_stats: dict[str, float | int] = {
            "candidate_cross_z_edges": 0,
            "accepted_cross_z_edges": 0,
        }
    else:
        cross_z_allowed, cross_z_stats = build_cross_z_evidence(
            low,
            high,
            contrast,
            axial_profile,
            radius=args.cross_z_radius,
            voxel_size_y=args.voxel_size_y,
            voxel_size_x=args.voxel_size_x,
            min_overlap=args.cross_z_min_overlap,
            min_high_voxels=args.cross_z_min_high_voxels,
            min_high_fraction=args.cross_z_min_high_fraction,
            min_correlation=args.cross_z_min_correlation,
            min_axial_profile_fraction=args.cross_z_min_axial_profile_fraction,
            max_centroid_shift=args.cross_z_max_centroid_shift,
            min_area_ratio=args.cross_z_min_area_ratio,
            max_area_ratio=args.cross_z_max_area_ratio,
        )

    reached, best_weak, predecessor = grow_evidence_paths(
        candidate,
        strong,
        anchor,
        cross_z_allowed,
        voxel_size_z=args.voxel_size_z,
        voxel_size_y=args.voxel_size_y,
        voxel_size_x=args.voxel_size_x,
        max_weak_distance=args.max_weak_distance,
    )
    protrusion, branch_labels, branch_metrics = label_and_filter_branches(
        reached,
        high,
        contrast,
        distance_from_body,
        best_weak,
        local_low_counts,
        cross_z_allowed,
        min_high_voxels=args.min_high_voxels,
    )
    protrusion &= ~body
    union = body | protrusion
    rejected_high = high & ~union

    rejected_reason = np.zeros(raw.shape, dtype=np.uint8)
    rejected_reason[outside_support & ~candidate] = 1
    rejected_reason[candidate & ~reached] = 2
    rejected_reason[reached & ~protrusion] = 3

    growth_cost = np.zeros(raw.shape, dtype=np.uint16)
    finite = np.isfinite(best_weak)
    if np.any(finite):
        scaled = np.clip(best_weak[finite] / max(args.max_weak_distance, 1.0e-6), 0.0, 1.0)
        growth_cost[finite] = 1 + np.round(scaled * 65534.0).astype(np.uint16)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tiff(args.output_dir / "body_mask.tif", body.astype(np.uint8) * 255)
    write_tiff(args.output_dir / "protrusion_mask.tif", protrusion.astype(np.uint8) * 255)
    write_tiff(args.output_dir / "union_mask.tif", union.astype(np.uint8) * 255)
    write_tiff(args.output_dir / "rejected_high_mask.tif", rejected_high.astype(np.uint8) * 255)
    write_tiff(args.output_dir / "local_contrast.tif", np.round(contrast * 65535.0).astype(np.uint16))
    write_tiff(args.output_dir / "branch_labels.tif", branch_labels)
    write_tiff(args.output_dir / "growth_cost.tif", growth_cost)
    write_tiff(args.output_dir / "growth_predecessor.tif", predecessor)
    write_tiff(args.output_dir / "rejected_reason.tif", rejected_reason)

    fields = list(branch_metrics[0].keys()) if branch_metrics else ["branch"]
    for filename in ("branch_metrics.csv", "component_metrics.csv"):
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(branch_metrics)

    accepted_metrics = [row for row in branch_metrics if int(row["accepted"])]
    protrusion_z = np.argwhere(protrusion)[:, 0] if np.any(protrusion) else np.asarray([], dtype=int)
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "value"])
        values = (
            ("algorithm", "anisotropic_geodesic_v2"),
            ("source", args.raw),
            ("model_z_scale", args.z_scale),
            ("voxel_size_z", args.voxel_size_z),
            ("voxel_size_y", args.voxel_size_y),
            ("voxel_size_x", args.voxel_size_x),
            ("high_percentile", args.high_percentile),
            ("low_percentile", args.low_percentile),
            ("high_threshold", high_threshold),
            ("low_threshold", low_threshold),
            ("max_weak_distance", args.max_weak_distance),
            ("cross_z_min_axial_profile_fraction", args.cross_z_min_axial_profile_fraction),
            ("body_voxels", int(body.sum())),
            ("candidate_voxels", int(candidate.sum())),
            ("reached_voxels", int(reached.sum())),
            ("protrusion_voxels", int(protrusion.sum())),
            ("union_voxels", int(union.sum())),
            ("branches", len(branch_metrics)),
            ("accepted_branches", len(accepted_metrics)),
            ("protrusion_z_min", int(protrusion_z.min()) if protrusion_z.size else -1),
            ("protrusion_z_max", int(protrusion_z.max()) if protrusion_z.size else -1),
            ("candidate_cross_z_edges", cross_z_stats["candidate_cross_z_edges"]),
            ("accepted_cross_z_edges", cross_z_stats["accepted_cross_z_edges"]),
        )
        for key, value in values:
            writer.writerow([key, value])

    with (args.output_dir / "axial_profile.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["z", "normalized_body_footprint_contrast"])
        for z_index, value in enumerate(axial_profile):
            writer.writerow([z_index, float(value)])

    print("FineShape 3D anisotropic geodesic v2 completed", flush=True)
    print(
        "Physical spacing: "
        f"z={args.voxel_size_z:g}, y={args.voxel_size_y:g}, x={args.voxel_size_x:g}; "
        f"AutoShape model_z_scale={args.z_scale:g}",
        flush=True,
    )
    print(
        f"Thresholds: high={high_threshold:.6f}, low={low_threshold:.6f}; "
        f"max_weak_distance={args.max_weak_distance:g}",
        flush=True,
    )
    print(
        "Cross-Z evidence: "
        f"accepted={cross_z_stats['accepted_cross_z_edges']}, "
        f"candidate={cross_z_stats['candidate_cross_z_edges']}",
        flush=True,
    )
    print(
        "3D voxels: "
        f"body={int(body.sum())}, protrusions={int(protrusion.sum())}, union={int(union.sum())}",
        flush=True,
    )
    print(
        f"Evidence branches: accepted={len(accepted_metrics)}, total={len(branch_metrics)}",
        flush=True,
    )
    print(f"FineShape output: {args.output_dir / 'union_mask.tif'}", flush=True)


if __name__ == "__main__":
    main()
