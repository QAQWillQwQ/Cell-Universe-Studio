#!/usr/bin/env python3
"""Reproduce and compare A549 sequence-02 Cell Lumen center estimators.

This audit intentionally rebuilds the selected v009 seeded-watershed support
from the raw TIFF stack instead of reading an unpublished debug artifact.  It
then evaluates the established contrast-weighted center, the whole-label
geometric center, uniform blends, and robust marginal mid-quantile centers.

The robust estimator is defined independently on x and y as

    center_j = 0.5 * (Q_p(j) + Q_(1-p)(j))

over the final seed-owned watershed voxels.  Z stays on the established
contrast-weighted path in the reported ``midq_xy_weighted_z`` candidates.  The
separation is deliberate: A549 has only 28 raw z slices with 7x anisotropic
spacing, and the full-mask geometric z center has a different bias from x/y.

Quantiles use NumPy/type-7 linear interpolation, but are computed from integer
coordinate histograms.  Therefore the same definition is streamable in C++:
one label scan builds O(X + Y + Z) counters, followed by cumulative-rank
lookups; no voxel-coordinate vector or sort is required in production.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


DEFAULT_RAW_DIR = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/In_Use/"
    "A549 Lung Cancer cells embedded in a Matrigel matrix/02"
)
DEFAULT_RUN_DIR = Path(
    "/Volumes/T9/🦠Cell Universe/🟣Output/"
    "☣A549_LunCaner_AllRun 0723.2026/⚡️Cell_illuminate_A549/"
    "run_009_candidate_v009_full02_20260723"
)
DEFAULT_P_VALUES = (0.05, 0.075, 0.10, 0.125, 0.15)


@dataclass(frozen=True)
class WatershedSettings:
    signal_sigma: float = 4.0
    background_sigma: float = 35.0
    seed_percentile: float = 99.0
    mask_percentile: float = 94.0
    seed_threshold_floor: float = 0.05
    mask_threshold_floor: float = 0.012
    max_grow_distance: float = 95.0
    z_scale: float = 7.0


@dataclass
class FrameSupport:
    frame: int
    seed_xyz: np.ndarray
    weighted_xyz: np.ndarray
    geometric_xyz: np.ndarray
    midquantile_xyz: dict[float, np.ndarray]
    foreground_voxels: int
    assigned_voxels: int
    logged_assigned_voxels: int | None
    normalizer: float
    seed_threshold: float
    mask_threshold: float


def floor_percentile(values: np.ndarray, fraction: float, exclude_zeros: bool) -> float:
    """Match CellLumen.cpp percentileFromValues/stackPercentile exactly."""

    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if exclude_zeros:
        flat = flat[flat != 0.0]
    if flat.size == 0:
        return 0.0
    fraction = float(np.clip(fraction, 0.0, 1.0))
    index = int(math.floor(fraction * float(flat.size - 1)))
    return float(np.partition(flat, index)[index])


def load_raw_stack(path: Path) -> np.ndarray:
    """Use the same TIFF/color conversion path as Cell Lumen's C++ loader."""

    ok, slices = cv2.imreadmulti(
        str(path), flags=cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR
    )
    if not ok or not slices:
        raise RuntimeError(f"Could not read TIFF stack: {path}")
    converted: list[np.ndarray] = []
    for image in slices:
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        converted.append(image.astype(np.float32, copy=False))
    return np.stack(converted, axis=0)


def build_local_contrast(volume: np.ndarray, settings: WatershedSettings) -> tuple[np.ndarray, float]:
    contrast: list[np.ndarray] = []
    for image in volume:
        signal = cv2.GaussianBlur(
            image,
            (0, 0),
            settings.signal_sigma,
            settings.signal_sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
        background = cv2.GaussianBlur(
            image,
            (0, 0),
            settings.background_sigma,
            settings.background_sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
        contrast.append(np.maximum(signal - background, 0.0))
    stacked = np.stack(contrast, axis=0).astype(np.float32, copy=False)
    normalizer = floor_percentile(stacked, 0.995, exclude_zeros=True)
    if normalizer <= 1.0e-6:
        normalizer = max(1.0, float(np.max(stacked)))
    return np.clip(stacked / normalizer, 0.0, 1.0), normalizer


def _find(parent: list[int], item: int) -> int:
    root = item
    while parent[root] != root:
        root = parent[root]
    while parent[item] != item:
        nxt = parent[item]
        parent[item] = root
        item = nxt
    return root


def _union(parent: list[int], lhs: int, rhs: int) -> None:
    lhs_root = _find(parent, lhs)
    rhs_root = _find(parent, rhs)
    if lhs_root != rhs_root:
        parent[rhs_root] = lhs_root


def _overlap_slices(length: int, delta: int) -> tuple[slice, slice]:
    """Return previous/current slices whose indices differ by ``delta``."""

    if delta >= 0:
        return slice(delta, length), slice(0, length - delta)
    return slice(0, length + delta), slice(-delta, length)


def seed_connected_component_26(candidate: np.ndarray, seed_zyx: np.ndarray) -> np.ndarray:
    """Return the exact 26-connected 3-D component containing the seed.

    OpenCV labels each z plane with 8-connectivity.  A tiny union-find graph
    then joins plane components across all nine x/y offsets in adjacent planes.
    This avoids SciPy and is substantially faster than a Python voxel BFS while
    preserving the C++ watershed grower's 26-neighbour connectivity.
    """

    if candidate.ndim != 3:
        raise ValueError(f"Expected a 3-D mask, got shape {candidate.shape}")
    global_labels: list[np.ndarray] = []
    parent: list[int] = []
    previous: np.ndarray | None = None
    height, width = candidate.shape[1:]

    for plane in candidate:
        component_count, local = cv2.connectedComponents(
            plane.astype(np.uint8, copy=False), connectivity=8
        )
        foreground_components = component_count - 1
        offset = len(parent)
        parent.extend(range(offset, offset + foreground_components))
        current = np.full(local.shape, -1, dtype=np.int32)
        foreground = local > 0
        current[foreground] = local[foreground] - 1 + offset

        if previous is not None and foreground_components > 0:
            # Decode pair codes immediately, so the base only needs to exceed
            # the component ids that exist at this plane.
            code_base = len(parent) + 1
            for dy in (-1, 0, 1):
                prev_y, curr_y = _overlap_slices(height, dy)
                for dx in (-1, 0, 1):
                    prev_x, curr_x = _overlap_slices(width, dx)
                    lhs = previous[prev_y, prev_x]
                    rhs = current[curr_y, curr_x]
                    valid = (lhs >= 0) & (rhs >= 0)
                    if not np.any(valid):
                        continue
                    codes = np.unique(
                        lhs[valid].astype(np.int64) * code_base
                        + rhs[valid].astype(np.int64)
                    )
                    for code in codes.tolist():
                        _union(parent, int(code // code_base), int(code % code_base))

        global_labels.append(current)
        previous = current

    seed_id = int(global_labels[int(seed_zyx[0])][int(seed_zyx[1]), int(seed_zyx[2])])
    if seed_id < 0:
        raise RuntimeError(f"Selected watershed seed is outside candidate mask: {seed_zyx}")
    roots = np.array([_find(parent, index) for index in range(len(parent))], dtype=np.int32)
    seed_root = roots[seed_id]
    selected = np.zeros(candidate.shape, dtype=bool)
    for z, labels in enumerate(global_labels):
        foreground = labels >= 0
        selected[z, foreground] = roots[labels[foreground]] == seed_root
    return selected


def histogram_type7_quantile(histogram: np.ndarray, fraction: float) -> float:
    """Type-7 linear quantile from a streamable integer histogram."""

    count = int(np.sum(histogram, dtype=np.int64))
    if count <= 0:
        raise ValueError("Cannot compute a quantile from an empty histogram")
    fraction = float(np.clip(fraction, 0.0, 1.0))
    rank = fraction * float(count - 1)
    lower_rank = int(math.floor(rank))
    upper_rank = int(math.ceil(rank))
    cumulative = np.cumsum(histogram, dtype=np.int64)
    lower_value = int(np.searchsorted(cumulative, lower_rank + 1, side="left"))
    upper_value = int(np.searchsorted(cumulative, upper_rank + 1, side="left"))
    interpolation = rank - float(lower_rank)
    return float(lower_value + interpolation * (upper_value - lower_value))


def midquantile_center_from_mask(mask: np.ndarray, fraction: float) -> np.ndarray:
    """Compute x/y/z marginal mid-quantiles using only coordinate histograms."""

    # Counts along each axis are exactly what a streaming C++ implementation
    # would accumulate while scanning the final label once.
    hist_x = np.sum(mask, axis=(0, 1), dtype=np.int64)
    hist_y = np.sum(mask, axis=(0, 2), dtype=np.int64)
    hist_z = np.sum(mask, axis=(1, 2), dtype=np.int64)
    center = []
    for histogram in (hist_x, hist_y, hist_z):
        low = histogram_type7_quantile(histogram, fraction)
        high = histogram_type7_quantile(histogram, 1.0 - fraction)
        center.append(0.5 * (low + high))
    return np.asarray(center, dtype=np.float64)


def parse_logged_assigned_voxels(log_path: Path) -> int | None:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        r"\[CellLumen SeededWatershed\].*?assigned_voxels=(\d+)", text
    )
    return int(match.group(1)) if match else None


def reproduce_support(
    frame: int,
    raw_path: Path,
    log_path: Path,
    p_values: Sequence[float],
    settings: WatershedSettings,
) -> FrameSupport:
    volume = load_raw_stack(raw_path)
    contrast, normalizer = build_local_contrast(volume, settings)
    seed_threshold = max(
        settings.seed_threshold_floor,
        floor_percentile(
            contrast, settings.seed_percentile / 100.0, exclude_zeros=True
        ),
    )
    mask_threshold = max(
        settings.mask_threshold_floor,
        floor_percentile(
            contrast, settings.mask_percentile / 100.0, exclude_zeros=True
        ),
    )
    mask_threshold = min(mask_threshold, seed_threshold * 0.95)

    # v009 has one accepted marker on every frame.  Because contrast is clipped
    # at one, C++'s value/z/y/x stable ordering selects the first interior voxel
    # on the top plateau.  The audit verifies the resulting assigned count
    # against each frozen run log below.
    interior = contrast[1:-1, 1:-1, 1:-1]
    top_value = float(np.max(interior))
    seed_zyx = np.argwhere(interior == top_value)[0] + 1
    if top_value < seed_threshold:
        raise RuntimeError(
            f"Frame {frame}: highest interior contrast {top_value} is below "
            f"seed threshold {seed_threshold}"
        )

    z_grid, y_grid, x_grid = np.indices(contrast.shape)
    scaled_distance_sq = (
        (x_grid - int(seed_zyx[2])) ** 2
        + (y_grid - int(seed_zyx[1])) ** 2
        + ((z_grid - int(seed_zyx[0])) * settings.z_scale) ** 2
    )
    foreground = contrast >= mask_threshold
    grow_candidate = foreground & (
        scaled_distance_sq <= settings.max_grow_distance**2
    )
    label_mask = seed_connected_component_26(grow_candidate, seed_zyx)
    coords_zyx = np.argwhere(label_mask).astype(np.float64)
    if coords_zyx.size == 0:
        raise RuntimeError(f"Frame {frame}: reproduced watershed label is empty")

    geometric_xyz = np.mean(coords_zyx, axis=0)[[2, 1, 0]]
    weights = np.maximum(contrast[label_mask] - mask_threshold, 1.0e-4)
    weighted_zyx = np.average(coords_zyx, axis=0, weights=weights)
    weighted_xyz = weighted_zyx[[2, 1, 0]]
    midquantiles = {
        fraction: midquantile_center_from_mask(label_mask, fraction)
        for fraction in p_values
    }
    return FrameSupport(
        frame=frame,
        seed_xyz=seed_zyx[[2, 1, 0]].astype(np.float64),
        weighted_xyz=weighted_xyz,
        geometric_xyz=geometric_xyz,
        midquantile_xyz=midquantiles,
        foreground_voxels=int(np.count_nonzero(foreground)),
        assigned_voxels=int(coords_zyx.shape[0]),
        logged_assigned_voxels=parse_logged_assigned_voxels(log_path),
        normalizer=normalizer,
        seed_threshold=seed_threshold,
        mask_threshold=mask_threshold,
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_run_centers(run_dir: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    frame_metrics = read_csv_rows(run_dir / "frame_metrics.csv")
    predictions: list[np.ndarray] = []
    gt_centers: list[np.ndarray] = []
    for expected_frame, metric in enumerate(frame_metrics):
        frame = int(metric["frame"])
        if frame != expected_frame:
            raise ValueError(
                f"Expected consecutive frame {expected_frame}, got frame {frame}"
            )
        rows = read_csv_rows(run_dir / "seq02" / f"frame{frame:03d}.csv")
        if len(rows) != 1:
            raise ValueError(
                f"Expected one v009 detection at frame {frame}, got {len(rows)}"
            )
        prediction = np.array(
            [float(rows[0][axis]) for axis in ("x", "y", "z")], dtype=np.float64
        )
        error = np.array(
            [float(metric["dx"]), float(metric["dy"]), float(metric["dz_raw"])],
            dtype=np.float64,
        )
        predictions.append(prediction)
        gt_centers.append(prediction - error)
    return np.stack(predictions), np.stack(gt_centers), frame_metrics


def estimator_metrics(
    centers: np.ndarray, gt: np.ndarray, z_scale: float
) -> dict[str, float]:
    errors_raw = centers - gt
    errors_scaled = errors_raw * np.array([1.0, 1.0, z_scale])
    distances = np.linalg.norm(errors_scaled, axis=1)
    result: dict[str, float] = {"frames": int(centers.shape[0])}
    for index, axis in enumerate(("x", "y", "z_scaled")):
        values = errors_scaled[:, index]
        result[f"mean_error_{axis}"] = float(np.mean(values))
        result[f"mae_{axis}"] = float(np.mean(np.abs(values)))
        result[f"rmse_{axis}"] = float(np.sqrt(np.mean(values**2)))
        result[f"max_abs_error_{axis}"] = float(np.max(np.abs(values)))
    result["mean_error_z_raw"] = float(np.mean(errors_raw[:, 2]))
    result["mae_z_raw"] = float(np.mean(np.abs(errors_raw[:, 2])))
    result["mean_distance"] = float(np.mean(distances))
    result["median_distance"] = float(np.median(distances))
    result["rms_distance"] = float(np.sqrt(np.mean(distances**2)))
    result["max_distance"] = float(np.max(distances))
    if centers.shape[0] >= 3:
        scaled_centers = centers * np.array([1.0, 1.0, z_scale])
        acceleration = np.diff(scaled_centers, n=2, axis=0)
        result["trajectory_acceleration_rms"] = float(
            np.sqrt(np.mean(np.sum(acceleration**2, axis=1)))
        )
    else:
        result["trajectory_acceleration_rms"] = 0.0
    if centers.shape[0] >= 4:
        jerk = np.diff(scaled_centers, n=3, axis=0)
        result["trajectory_jerk_rms"] = float(
            np.sqrt(np.mean(np.sum(jerk**2, axis=1)))
        )
    else:
        result["trajectory_jerk_rms"] = 0.0
    return result


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(materialized[0]))
        writer.writeheader()
        writer.writerows(materialized)


def format_p(fraction: float) -> str:
    return f"{fraction:.3f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: RUN_DIR/center_analysis_robust_midquantile_20260723",
    )
    parser.add_argument(
        "--p-values", type=float, nargs="+", default=list(DEFAULT_P_VALUES)
    )
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument(
        "--existing-geometric-blend",
        type=float,
        default=0.15,
        help="Effective v009 whole-label geometric blend used for reproduction QA.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    p_values = tuple(sorted(set(float(value) for value in args.p_values)))
    if not p_values or any(value < 0.0 or value >= 0.5 for value in p_values):
        raise ValueError(f"p-values must be in [0, 0.5): {p_values}")
    output_dir = args.output_dir or (
        args.run_dir / "center_analysis_robust_midquantile_20260723"
    )
    settings = WatershedSettings(z_scale=float(args.z_scale))
    predictions, gt_centers, _ = load_run_centers(args.run_dir)

    supports: list[FrameSupport] = []
    for frame in range(predictions.shape[0]):
        support = reproduce_support(
            frame=frame,
            raw_path=args.raw_dir / f"t{frame:03d}.tif",
            log_path=args.run_dir / "seq02" / f"f{frame:03d}_run.log",
            p_values=p_values,
            settings=settings,
        )
        supports.append(support)
        logged = support.logged_assigned_voxels
        delta = None if logged is None else support.assigned_voxels - logged
        print(
            f"frame={frame:03d} assigned={support.assigned_voxels} "
            f"logged={logged} delta={delta}",
            flush=True,
        )

    weighted = np.stack([support.weighted_xyz for support in supports])
    geometric = np.stack([support.geometric_xyz for support in supports])
    existing_blend = float(np.clip(args.existing_geometric_blend, 0.0, 1.0))
    reproduced_v009 = (1.0 - existing_blend) * weighted + existing_blend * geometric
    reproduction_delta = reproduced_v009 - predictions
    reproduction_max_abs = float(np.max(np.abs(reproduction_delta)))

    estimators: list[tuple[str, float | None, np.ndarray]] = [
        ("run009_existing", existing_blend, predictions),
        ("contrast_weighted", 0.0, weighted),
        ("uniform_blend_0.70", 0.70, 0.30 * weighted + 0.70 * geometric),
        ("whole_label_geometric", 1.0, geometric),
    ]
    geometric_xy_weighted_z = geometric.copy()
    geometric_xy_weighted_z[:, 2] = weighted[:, 2]
    estimators.append(("geometric_xy_weighted_z", None, geometric_xy_weighted_z))
    for fraction in p_values:
        centers = np.stack(
            [support.midquantile_xyz[fraction] for support in supports]
        )
        # The audit deliberately leaves z on the established weighted path.
        centers[:, 2] = weighted[:, 2]
        estimators.append(
            (f"midq_xy_weighted_z_p{format_p(fraction)}", fraction, centers)
        )

    summary_rows: list[dict[str, object]] = []
    frame_rows: list[dict[str, object]] = []
    for estimator_name, parameter, centers in estimators:
        summary = estimator_metrics(centers, gt_centers, settings.z_scale)
        summary_rows.append(
            {
                "estimator": estimator_name,
                "parameter": "" if parameter is None else parameter,
                **summary,
            }
        )
        errors_raw = centers - gt_centers
        errors_scaled = errors_raw * np.array([1.0, 1.0, settings.z_scale])
        distances = np.linalg.norm(errors_scaled, axis=1)
        for frame in range(centers.shape[0]):
            support = supports[frame]
            frame_rows.append(
                {
                    "frame": frame,
                    "estimator": estimator_name,
                    "parameter": "" if parameter is None else parameter,
                    "center_x": centers[frame, 0],
                    "center_y": centers[frame, 1],
                    "center_z_raw": centers[frame, 2],
                    "gt_x": gt_centers[frame, 0],
                    "gt_y": gt_centers[frame, 1],
                    "gt_z_raw": gt_centers[frame, 2],
                    "dx": errors_raw[frame, 0],
                    "dy": errors_raw[frame, 1],
                    "dz_raw": errors_raw[frame, 2],
                    "dz_scaled": errors_scaled[frame, 2],
                    "distance_scaled": distances[frame],
                    "assigned_voxels": support.assigned_voxels,
                    "logged_assigned_voxels": ""
                    if support.logged_assigned_voxels is None
                    else support.logged_assigned_voxels,
                }
            )

    source_rows: list[dict[str, object]] = []
    for frame, support in enumerate(supports):
        row: dict[str, object] = {
            "frame": frame,
            "seed_x": support.seed_xyz[0],
            "seed_y": support.seed_xyz[1],
            "seed_z_raw": support.seed_xyz[2],
            "weighted_x": support.weighted_xyz[0],
            "weighted_y": support.weighted_xyz[1],
            "weighted_z_raw": support.weighted_xyz[2],
            "geometric_x": support.geometric_xyz[0],
            "geometric_y": support.geometric_xyz[1],
            "geometric_z_raw": support.geometric_xyz[2],
            "foreground_voxels": support.foreground_voxels,
            "assigned_voxels": support.assigned_voxels,
            "logged_assigned_voxels": ""
            if support.logged_assigned_voxels is None
            else support.logged_assigned_voxels,
            "assigned_voxel_delta": ""
            if support.logged_assigned_voxels is None
            else support.assigned_voxels - support.logged_assigned_voxels,
            "contrast_normalizer": support.normalizer,
            "seed_threshold": support.seed_threshold,
            "mask_threshold": support.mask_threshold,
            "run009_reproduction_dx": reproduction_delta[frame, 0],
            "run009_reproduction_dy": reproduction_delta[frame, 1],
            "run009_reproduction_dz_raw": reproduction_delta[frame, 2],
        }
        for fraction in p_values:
            center = support.midquantile_xyz[fraction]
            prefix = f"midq_p{format_p(fraction)}"
            row[f"{prefix}_x"] = center[0]
            row[f"{prefix}_y"] = center[1]
            row[f"{prefix}_z_raw"] = center[2]
        source_rows.append(row)

    blend_rows: list[dict[str, object]] = []
    for blend in np.arange(0.0, 1.0001, 0.05):
        centers = (1.0 - blend) * weighted + blend * geometric
        blend_rows.append(
            {"geometric_blend": float(blend), **estimator_metrics(centers, gt_centers, settings.z_scale)}
        )

    write_csv(output_dir / "center_estimator_summary.csv", summary_rows)
    write_csv(output_dir / "center_estimator_frame_metrics_long.csv", frame_rows)
    write_csv(output_dir / "center_source_reproduction.csv", source_rows)
    write_csv(output_dir / "uniform_blend_sweep.csv", blend_rows)

    assigned_deltas = [
        support.assigned_voxels - support.logged_assigned_voxels
        for support in supports
        if support.logged_assigned_voxels is not None
    ]
    manifest = {
        "schema": "a549-center-estimator-audit-v1",
        "raw_dir": str(args.raw_dir),
        "run_dir": str(args.run_dir),
        "output_dir": str(output_dir),
        "frames": int(predictions.shape[0]),
        "p_values": list(p_values),
        "z_scale": settings.z_scale,
        "watershed_settings": settings.__dict__,
        "quantile_definition": {
            "formula": "0.5 * (Q_p + Q_(1-p)) independently per coordinate axis",
            "quantile_method": "Hyndman-Fan type 7 / linear interpolation at rank (N-1)*p",
            "reported_candidate_axes": "mid-quantile x/y; established contrast-weighted z",
            "streaming_implementation": (
                "Accumulate integer coordinate histograms histX[X], histY[Y], histZ[Z] "
                "during one final-label scan, then use cumulative counts to retrieve the two "
                "order statistics and linearly interpolate. Complexity O(N+X+Y+Z), memory "
                "O(X+Y+Z); no coordinate vector or sort."
            ),
        },
        "reproduction_qa": {
            "existing_geometric_blend": existing_blend,
            "max_abs_coordinate_difference_from_run009": reproduction_max_abs,
            "frames_with_logged_assigned_count": len(assigned_deltas),
            "max_abs_assigned_voxel_delta": max(map(abs, assigned_deltas), default=None),
            "all_logged_assigned_counts_exact": bool(assigned_deltas)
            and all(delta == 0 for delta in assigned_deltas),
        },
        "outputs": {
            "summary": str(output_dir / "center_estimator_summary.csv"),
            "per_frame_long": str(output_dir / "center_estimator_frame_metrics_long.csv"),
            "source_reproduction": str(output_dir / "center_source_reproduction.csv"),
            "uniform_blend_sweep": str(output_dir / "uniform_blend_sweep.csv"),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"\nWrote center analysis to: {output_dir}")
    print(
        f"Reproduction max |coordinate delta|={reproduction_max_abs:.9g}; "
        f"assigned-count max |delta|={max(map(abs, assigned_deltas), default='n/a')}"
    )
    print("\nEstimator summary (scaled-z distance):")
    for row in summary_rows:
        print(
            f"  {row['estimator']:<34} "
            f"mean={float(row['mean_distance']):.4f} "
            f"rms={float(row['rms_distance']):.4f} "
            f"max={float(row['max_distance']):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
