#!/usr/bin/env python3
"""Build temporal hypotheses from foreground not covered by baseline centers.

Cell Lumen can assign one intensity centroid to a merged bright region even
when a dim neighboring nucleus remains visible in the foreground.  This
GT-independent, opt-in postprocessor removes a physical-radius neighborhood
around every baseline center, extracts the remaining connected foreground
lobes, and retains only lobes supported by image-derived or baseline centers in
adjacent frames.  It never accepts GEFF annotations as input.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree

from build_biohub_temporal_peak_candidates import (
    FINAL_FIELDS,
    VOXEL_SCALE_ZYX_UM,
    Cell,
    image_array,
    read_final,
    resolve_config,
    sha256_files,
    write_csv,
)


@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    baseline_coverage_radius_um: float = 7.0
    minimum_component_voxels: int = 12
    maximum_component_voxels: int = 200000
    output_minimum_component_voxels: int = 0
    output_maximum_component_voxels: int = 2147483647
    output_minimum_baseline_distance_um: float = 0.0
    minimum_mean_intensity: float = 0.0
    maximum_uncovered_extent_um: float = 1000000000.0
    center_weight_floor: float = 1.0
    multi_center_enabled: bool = False
    multi_center_minimum_component_voxels: int = 1
    multi_center_cover_radius_um: float = 5.0
    multi_center_max_centers_per_component: int = 12
    temporal_radius_um: float = 7.0
    minimum_supported_sides: int = 2
    require_foreground_lobe_neighbor: bool = False
    require_baseline_neighbor: bool = False
    boundary_small_component_rescue_enabled: bool = False
    boundary_small_component_minimum_voxels: int = 1
    boundary_small_component_maximum_lateral_distance_um: float = 0.0
    boundary_small_component_minimum_mean_intensity: float = 0.0
    boundary_small_component_minimum_uncovered_extent_um: float = 0.0
    boundary_small_component_require_mixed_temporal_support: bool = False
    output_dedup_radius_um: float = 2.0
    max_lobes_per_frame: int = 300
    default_radius_voxels: float = 8.0


@dataclass(frozen=True)
class Lobe:
    frame: int
    lobe_id: int
    component_id: int
    center_ordinal: int
    z: float
    y: float
    x: float
    voxel_count: int
    mean_intensity: float
    max_distance_to_baseline_um: float
    nearest_baseline_um: float
    nearest_baseline_id: int

    @property
    def zyx(self) -> np.ndarray:
        return np.asarray((self.z, self.y, self.x), dtype=np.float64)

    @property
    def physical_zyx(self) -> np.ndarray:
        return self.zyx * VOXEL_SCALE_ZYX_UM


@dataclass(frozen=True)
class SupportPoint:
    physical_zyx: np.ndarray
    is_lobe: bool


def load_settings(config: Path) -> tuple[Settings, list[Path]]:
    resolved, sources = resolve_config(config)
    section = resolved.get("biohub_temporal_foreground_lobe_rescue", {})
    if not isinstance(section, dict):
        raise TypeError("biohub_temporal_foreground_lobe_rescue must be a YAML mapping")
    defaults = asdict(Settings())
    unknown = sorted(set(section) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown foreground-lobe settings: {', '.join(unknown)}")
    defaults.update(section)
    settings = Settings(**defaults)
    if not settings.enabled:
        raise RuntimeError(
            "Foreground-lobe rescue is disabled. Use a dedicated Biohub child YAML."
        )
    if settings.minimum_supported_sides not in (1, 2):
        raise ValueError("minimum_supported_sides must be 1 or 2")
    if settings.minimum_component_voxels < 1:
        raise ValueError("minimum_component_voxels must be positive")
    if settings.multi_center_minimum_component_voxels < 1:
        raise ValueError("multi_center_minimum_component_voxels must be positive")
    if settings.multi_center_cover_radius_um <= 0.0:
        raise ValueError("multi_center_cover_radius_um must be positive")
    if settings.multi_center_max_centers_per_component < 1:
        raise ValueError("multi_center_max_centers_per_component must be positive")
    if settings.output_minimum_baseline_distance_um < 0.0:
        raise ValueError("output_minimum_baseline_distance_um cannot be negative")
    if settings.boundary_small_component_minimum_voxels < 1:
        raise ValueError("boundary_small_component_minimum_voxels must be positive")
    if settings.boundary_small_component_maximum_lateral_distance_um < 0.0:
        raise ValueError(
            "boundary_small_component_maximum_lateral_distance_um cannot be negative"
        )
    if settings.boundary_small_component_minimum_uncovered_extent_um < 0.0:
        raise ValueError(
            "boundary_small_component_minimum_uncovered_extent_um cannot be negative"
        )
    return settings, sources


def lateral_boundary_distance_um(lobe: Lobe, shape_zyx: Sequence[int]) -> float:
    """Return physical distance to the nearest Y/X field-of-view boundary."""
    if len(shape_zyx) != 3:
        raise ValueError("Expected a three-dimensional ZYX volume shape")
    lateral = np.asarray((lobe.y, lobe.x), dtype=np.float64)
    lateral_limits = np.asarray(shape_zyx[1:], dtype=np.float64) - 1.0
    distances_voxels = np.minimum(lateral, lateral_limits - lateral)
    return float(np.min(distances_voxels * VOXEL_SCALE_ZYX_UM[1:]))


def nearest_baseline(point: np.ndarray, cells: Sequence[Cell]) -> tuple[int, float]:
    if not cells:
        return -1, math.inf
    points = np.asarray([cell.physical_zyx for cell in cells])
    distances = np.linalg.norm(points - point * VOXEL_SCALE_ZYX_UM, axis=1)
    index = int(np.argmin(distances))
    return cells[index].candidate_id, float(distances[index])


def component_centers(
    coordinates: np.ndarray,
    weights: np.ndarray,
    distance_to_baseline: np.ndarray,
    baseline: Sequence[Cell],
    settings: Settings,
) -> list[np.ndarray]:
    """Return deterministic physical-coverage hypotheses for one component.

    The legacy path emits only the intensity-weighted centroid.  When the
    opt-in multi-center switch is enabled, farthest-point sampling adds the
    minimum number of component voxels needed to cover the observed lobe up to
    ``multi_center_cover_radius_um`` (subject to a conservative per-component
    cap).  This represents a merged foreground ambiguity without lowering any
    image threshold or consulting annotations.
    """

    center = np.average(coordinates, axis=0, weights=weights)
    _, baseline_distance = nearest_baseline(center, baseline)
    if baseline_distance <= settings.baseline_coverage_radius_um:
        # Preserve the legacy fallback exactly when the new mode is disabled:
        # use the same anisotropic EDT and the same first-maximum tie break.
        center = coordinates[int(np.argmax(distance_to_baseline))]

    centers = [np.asarray(center, dtype=np.float64)]
    if (
        not settings.multi_center_enabled
        or len(coordinates) < settings.multi_center_minimum_component_voxels
        or settings.multi_center_max_centers_per_component == 1
    ):
        return centers

    physical_coordinates = coordinates * VOXEL_SCALE_ZYX_UM
    minimum_distance = np.linalg.norm(
        physical_coordinates - centers[0] * VOXEL_SCALE_ZYX_UM,
        axis=1,
    )
    while len(centers) < settings.multi_center_max_centers_per_component:
        farthest_index = int(np.argmax(minimum_distance))
        if minimum_distance[farthest_index] <= settings.multi_center_cover_radius_um:
            break
        next_center = coordinates[farthest_index]
        centers.append(next_center.copy())
        distance_to_next = np.linalg.norm(
            physical_coordinates - next_center * VOXEL_SCALE_ZYX_UM,
            axis=1,
        )
        minimum_distance = np.minimum(minimum_distance, distance_to_next)
    return centers


def extract_lobes(
    raw: np.ndarray,
    foreground: np.ndarray,
    baseline: Sequence[Cell],
    frame: int,
    settings: Settings,
) -> tuple[list[Lobe], dict[str, object]]:
    center_seeds = np.zeros(raw.shape, dtype=bool)
    for cell in baseline:
        center = np.clip(
            np.rint(cell.zyx).astype(int),
            0,
            np.asarray(raw.shape, dtype=int) - 1,
        )
        center_seeds[tuple(center)] = True
    distance = ndimage.distance_transform_edt(~center_seeds, sampling=VOXEL_SCALE_ZYX_UM)
    uncovered = (foreground > 0) & (distance > settings.baseline_coverage_radius_um)
    labels, count = ndimage.label(uncovered, structure=np.ones((3, 3, 3), dtype=np.uint8))
    objects = ndimage.find_objects(labels)
    candidates: list[Lobe] = []
    rejected_small = 0
    rejected_large = 0
    rejected_center = 0
    multi_center_components = 0
    multi_center_hypotheses = 0
    next_lobe_id = 1
    for label_id, slices in enumerate(objects, start=1):
        if slices is None:
            continue
        local_labels = labels[slices]
        local_mask = local_labels == label_id
        voxel_count = int(np.count_nonzero(local_mask))
        if voxel_count < settings.minimum_component_voxels:
            rejected_small += 1
            continue
        if voxel_count > settings.maximum_component_voxels:
            rejected_large += 1
            continue
        coordinates = np.argwhere(local_mask).astype(np.float64)
        starts = np.asarray([part.start for part in slices], dtype=np.float64)
        coordinates += starts
        intensities = np.asarray(raw[slices], dtype=np.float64)[local_mask]
        local_minimum = float(np.min(intensities))
        weights = np.maximum(
            settings.center_weight_floor,
            intensities - local_minimum + settings.center_weight_floor,
        )
        local_distance = np.asarray(distance[slices])[local_mask]
        centers = component_centers(
            coordinates,
            weights,
            local_distance,
            baseline,
            settings,
        )
        if len(centers) > 1:
            multi_center_components += 1
            multi_center_hypotheses += len(centers) - 1
        for center_ordinal, center in enumerate(centers):
            baseline_id, baseline_distance = nearest_baseline(center, baseline)
            if baseline_distance <= settings.baseline_coverage_radius_um:
                rejected_center += 1
                continue
            candidates.append(
                Lobe(
                    frame=frame,
                    lobe_id=next_lobe_id,
                    component_id=label_id,
                    center_ordinal=center_ordinal,
                    z=float(center[0]),
                    y=float(center[1]),
                    x=float(center[2]),
                    voxel_count=voxel_count,
                    mean_intensity=float(np.mean(intensities)),
                    max_distance_to_baseline_um=float(
                        np.max(distance[slices][local_mask])
                    ),
                    nearest_baseline_um=baseline_distance,
                    nearest_baseline_id=baseline_id,
                )
            )
            next_lobe_id += 1
    candidates.sort(key=lambda item: (item.voxel_count, item.mean_intensity), reverse=True)
    candidates = candidates[: settings.max_lobes_per_frame]
    return candidates, {
        "uncovered_foreground_voxels": int(np.count_nonzero(uncovered)),
        "connected_components": int(count),
        "rejected_small": rejected_small,
        "rejected_large": rejected_large,
        "rejected_center": rejected_center,
        "multi_center_components": multi_center_components,
        "multi_center_hypotheses": multi_center_hypotheses,
        "lobes_after_filter": len(candidates),
    }


def support_distance(
    lobe: Lobe,
    neighbor_lobes: Sequence[Lobe],
    neighbor_baseline: Sequence[Cell],
    radius_um: float,
    require_lobe: bool,
) -> tuple[float, bool]:
    points: list[SupportPoint] = [
        SupportPoint(item.physical_zyx, True) for item in neighbor_lobes
    ]
    if not require_lobe:
        points.extend(SupportPoint(item.physical_zyx, False) for item in neighbor_baseline)
    if not points:
        return math.inf, False
    tree = cKDTree(np.asarray([point.physical_zyx for point in points]))
    distance, index = tree.query(lobe.physical_zyx, k=1)
    if distance > radius_um:
        return math.inf, False
    return float(distance), points[int(index)].is_lobe


def build(args: argparse.Namespace) -> dict[str, object]:
    settings, config_sources = load_settings(args.config)
    sample = args.sample.resolve()
    shadow_root = args.shadow_root.resolve()
    baseline_root = args.base_final_root.resolve()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    array = image_array(sample)
    if args.first_frame < 0 or args.last_frame >= array.shape[0]:
        raise IndexError("Requested frame interval is outside the sample")

    baseline: dict[int, list[Cell]] = {}
    lobes: dict[int, list[Lobe]] = {}
    frame_rows: list[dict[str, object]] = []
    source_files: list[Path] = [*config_sources, Path(__file__).resolve()]
    for frame in range(args.first_frame, args.last_frame + 1):
        baseline_path = baseline_root / f"t{frame:03d}.csv"
        foreground_path = shadow_root / f"t{frame:03d}" / "foreground.tif"
        baseline[frame] = read_final(baseline_path, frame)
        raw = np.asarray(array[frame])
        foreground = np.asarray(tifffile.imread(foreground_path))
        lobes[frame], audit = extract_lobes(raw, foreground, baseline[frame], frame, settings)
        frame_rows.append({"frame": frame, **audit})
        source_files.extend((baseline_path, foreground_path))

    selected: dict[int, list[Lobe]] = {}
    audit_rows: list[dict[str, object]] = []
    volume_shape_zyx = tuple(int(value) for value in array.shape[1:])
    for frame in range(args.first_frame, args.last_frame + 1):
        for lobe in lobes[frame]:
            left_distance, left_is_lobe = support_distance(
                lobe,
                lobes.get(frame - 1, []),
                baseline.get(frame - 1, []),
                settings.temporal_radius_um,
                settings.require_foreground_lobe_neighbor,
            )
            right_distance, right_is_lobe = support_distance(
                lobe,
                lobes.get(frame + 1, []),
                baseline.get(frame + 1, []),
                settings.temporal_radius_um,
                settings.require_foreground_lobe_neighbor,
            )
            supported_sides = int(math.isfinite(left_distance)) + int(math.isfinite(right_distance))
            has_baseline_neighbor = not left_is_lobe or not right_is_lobe
            lateral_boundary_um = lateral_boundary_distance_um(lobe, volume_shape_zyx)
            mixed_temporal_support = left_is_lobe != right_is_lobe
            # Cropping can leave a genuine boundary nucleus with a very small
            # visible foreground volume. This opt-in exception retains only
            # small edge lobes backed by strong, heterogeneous temporal
            # evidence; it never lowers the global component-size threshold.
            boundary_small_component_rescue = (
                settings.boundary_small_component_rescue_enabled
                and lobe.voxel_count
                >= settings.boundary_small_component_minimum_voxels
                and lateral_boundary_um
                <= settings.boundary_small_component_maximum_lateral_distance_um
                and lobe.mean_intensity
                >= settings.boundary_small_component_minimum_mean_intensity
                and lobe.max_distance_to_baseline_um
                >= settings.boundary_small_component_minimum_uncovered_extent_um
                and supported_sides >= settings.minimum_supported_sides
                and (
                    not settings.boundary_small_component_require_mixed_temporal_support
                    or mixed_temporal_support
                )
            )
            # Keep a broad image-derived graph for temporal support. Compact
            # limits apply only to nodes entering the output pool, because a
            # weak neighboring lobe can be valid evidence without itself being
            # a sufficiently strong candidate.
            decision = "selected"
            if (
                lobe.voxel_count < settings.output_minimum_component_voxels
                and not boundary_small_component_rescue
            ):
                decision = "output_component_small"
            elif lobe.voxel_count > settings.output_maximum_component_voxels:
                decision = "output_component_large"
            elif (
                lobe.nearest_baseline_um
                < settings.output_minimum_baseline_distance_um
            ):
                # A smaller extraction radius may reveal the complete shape of
                # a dim neighbor, but points still covered by an existing
                # candidate are redundant and must not enter the output pool.
                decision = "output_baseline_distance"
            elif lobe.mean_intensity < settings.minimum_mean_intensity:
                decision = "mean_intensity"
            elif lobe.max_distance_to_baseline_um > settings.maximum_uncovered_extent_um:
                decision = "uncovered_extent"
            elif supported_sides < settings.minimum_supported_sides:
                decision = "temporal_support"
            elif settings.require_baseline_neighbor and not has_baseline_neighbor:
                decision = "baseline_neighbor"
            accepted = decision == "selected"
            if accepted:
                selected.setdefault(frame, []).append(lobe)
            audit_rows.append(
                {
                    **asdict(lobe),
                    "left_support_um": left_distance,
                    "left_support_is_lobe": int(left_is_lobe),
                    "right_support_um": right_distance,
                    "right_support_is_lobe": int(right_is_lobe),
                    "supported_sides": supported_sides,
                    "has_baseline_neighbor": int(has_baseline_neighbor),
                    "lateral_boundary_distance_um": lateral_boundary_um,
                    "mixed_temporal_support": int(mixed_temporal_support),
                    "boundary_small_component_rescue": int(
                        boundary_small_component_rescue
                    ),
                    "selected": int(accepted),
                    "decision": decision,
                }
            )

    candidate_root = output / args.sample_name / "temporal_foreground_lobe_candidate_cells"
    output_files: list[Path] = []
    base_count = 0
    selected_count = 0
    selected_by_frame: dict[str, int] = {}
    for frame in range(args.first_frame, args.last_frame + 1):
        source = baseline_root / f"t{frame:03d}.csv"
        with source.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        base_count += len(rows)
        accepted: list[Lobe] = []
        for lobe in selected.get(frame, []):
            if accepted and min(
                np.linalg.norm(lobe.physical_zyx - other.physical_zyx)
                for other in accepted
            ) <= settings.output_dedup_radius_um:
                continue
            accepted.append(lobe)
        selected_by_frame[str(frame)] = len(accepted)
        for ordinal, lobe in enumerate(accepted, start=1):
            selected_count += 1
            nearest = next(
                (cell for cell in baseline[frame] if cell.candidate_id == lobe.nearest_baseline_id),
                None,
            )
            radii = (
                (nearest.major_radius, nearest.b_radius, nearest.minor_radius)
                if nearest is not None
                else (settings.default_radius_voxels,) * 3
            )
            rows.append(
                {
                    "file": f"t{frame:03d}.tif",
                    "name": f"t{frame:03d}_foreground_lobe_{ordinal:04d}",
                    "x": f"{lobe.x:.9g}",
                    "y": f"{lobe.y:.9g}",
                    "z": f"{lobe.z:.9g}",
                    "majorRadius": f"{radii[0]:.9g}",
                    "bRadius": f"{radii[1]:.9g}",
                    "minorRadius": f"{radii[2]:.9g}",
                }
            )
        destination = candidate_root / f"t{frame:03d}.csv"
        write_csv(destination, FINAL_FIELDS, rows)
        output_files.append(destination)

    if not audit_rows:
        raise RuntimeError("No foreground lobes were generated")
    write_csv(output / "foreground_lobe_audit.csv", list(audit_rows[0]), audit_rows)
    write_csv(output / "frame_lobe_audit.csv", list(frame_rows[0]), frame_rows)
    manifest = {
        "schema": "biohub_cell_lumen_temporal_foreground_lobes_v2",
        "sample": args.sample_name,
        "source_zarr": str(sample),
        "config": str(args.config.resolve()),
        "resolved_config_chain": [str(path) for path in config_sources],
        "settings": asdict(settings),
        "frame_interval": [args.first_frame, args.last_frame],
        "shadow_root": str(shadow_root),
        "base_final_root": str(baseline_root),
        "source_files_sha256": sha256_files(source_files),
        "candidate_files_sha256": sha256_files(output_files),
        "base_candidate_count": base_count,
        "all_foreground_lobes": len(audit_rows),
        "selected_foreground_lobes": selected_count,
        "total_candidate_count": base_count + selected_count,
        "selected_by_frame": selected_by_frame,
        "candidate_root": str(candidate_root),
        "lobe_audit_csv": str(output / "foreground_lobe_audit.csv"),
        "frame_audit_csv": str(output / "frame_lobe_audit.csv"),
        "ground_truth_used_for_inference": False,
        "legacy_outputs_modified": False,
        "important_limitation": (
            "Foreground lobes are high-recall hypotheses; graph selection is still required."
        ),
        "status": "PASS",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "biohub_temporal_foreground_lobe_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--shadow-root", type=Path, required=True)
    parser.add_argument("--base-final-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-name", required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=99)
    return parser


def main() -> int:
    result = build(build_parser().parse_args())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
