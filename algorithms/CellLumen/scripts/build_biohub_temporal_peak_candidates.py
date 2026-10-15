#!/usr/bin/env python3
"""Build GT-independent temporal local-peak hypotheses for Biohub volumes.

This opt-in postprocessor addresses a specific detector failure mode: a valid
foreground component can contain a weak nucleus while its intensity-weighted
centroid is pulled toward a brighter neighbor.  It finds local 3D response
peaks inside Cell Lumen foreground, then retains only peaks that are absent from
the baseline centers and have mutually consistent temporal neighbors.

Ground truth is intentionally not accepted as an input.  GEFF is used only by
the separate evaluation script after these hypotheses have been written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import tifffile
import yaml
import zarr
from scipy import ndimage
from scipy.spatial import cKDTree


VOXEL_SCALE_ZYX_UM = np.asarray((1.625, 0.40625, 0.40625), dtype=np.float64)
FINAL_FIELDS = (
    "file",
    "name",
    "x",
    "y",
    "z",
    "majorRadius",
    "bRadius",
    "minorRadius",
)


@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    foreground_required: bool = True
    small_sigma_zyx: tuple[float, float, float] = (0.7, 1.25, 1.25)
    background_sigma_zyx: tuple[float, float, float] = (2.0, 6.0, 6.0)
    local_max_radius_um: float = 1.8
    nms_radius_um: float = 1.8
    minimum_raw_percentile: float = 85.0
    minimum_response_percentile: float = 70.0
    max_peaks_per_frame: int = 700
    novelty_radius_um: float = 7.0
    novelty_before_peak_limit: bool = False
    temporal_radius_um: float = 6.0
    require_mutual_nearest: bool = True
    minimum_supported_sides: int = 2
    output_dedup_radius_um: float = 1.5
    default_radius_voxels: float = 8.0


@dataclass(frozen=True)
class Cell:
    frame: int
    candidate_id: int
    x: float
    y: float
    z: float
    major_radius: float
    b_radius: float
    minor_radius: float

    @property
    def zyx(self) -> np.ndarray:
        return np.asarray((self.z, self.y, self.x), dtype=np.float64)

    @property
    def physical_zyx(self) -> np.ndarray:
        return self.zyx * VOXEL_SCALE_ZYX_UM


@dataclass(frozen=True)
class Peak:
    frame: int
    peak_id: int
    z: float
    y: float
    x: float
    response: float
    smoothed_intensity: float
    nearest_baseline_um: float
    nearest_baseline_id: int

    @property
    def zyx(self) -> np.ndarray:
        return np.asarray((self.z, self.y, self.x), dtype=np.float64)

    @property
    def physical_zyx(self) -> np.ndarray:
        return self.zyx * VOXEL_SCALE_ZYX_UM


def deep_merge(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    merged = dict(base)
    for key, value in override.items():
        if key == "base_config":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)  # type: ignore[arg-type]
        else:
            merged[key] = value
    return merged


def resolve_config(path: Path, chain: tuple[Path, ...] = ()) -> tuple[dict[str, object], list[Path]]:
    path = path.resolve()
    if path in chain:
        raise ValueError(f"Circular base_config chain: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Expected a YAML mapping: {path}")
    reference = raw.get("base_config")
    if reference is None:
        return dict(raw), [path]
    base, sources = resolve_config((path.parent / str(reference)).resolve(), chain + (path,))
    return deep_merge(base, raw), sources + [path]


def load_settings(config: Path) -> tuple[Settings, list[Path]]:
    resolved, sources = resolve_config(config)
    section = resolved.get("biohub_temporal_peak_rescue", {})
    if not isinstance(section, dict):
        raise TypeError("biohub_temporal_peak_rescue must be a YAML mapping")
    defaults = asdict(Settings())
    unknown = sorted(set(section) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown temporal peak settings: {', '.join(unknown)}")
    defaults.update(section)
    for key in ("small_sigma_zyx", "background_sigma_zyx"):
        value = tuple(float(item) for item in defaults[key])
        if len(value) != 3:
            raise ValueError(f"{key} must contain z, y, x values")
        defaults[key] = value
    settings = Settings(**defaults)
    if not settings.enabled:
        raise RuntimeError(
            "Temporal peak rescue is disabled. Use a Biohub child YAML that sets "
            "biohub_temporal_peak_rescue.enabled: true."
        )
    if settings.minimum_supported_sides not in (1, 2):
        raise ValueError("minimum_supported_sides must be 1 or 2")
    if settings.max_peaks_per_frame < 1:
        raise ValueError("max_peaks_per_frame must be positive")
    for percentile in (settings.minimum_raw_percentile, settings.minimum_response_percentile):
        if not 0.0 <= percentile <= 100.0:
            raise ValueError("Peak percentiles must be in [0, 100]")
    return settings, sources


def image_array(sample: Path):
    sample = sample.resolve()
    array = zarr.open_array(sample / "0", mode="r")
    if array.ndim != 4 or np.dtype(array.dtype) != np.dtype(np.uint16):
        raise ValueError(f"Expected uint16 TZYX Biohub array, found {array.shape} {array.dtype}")
    return array


def read_final(path: Path, frame: int) -> list[Cell]:
    cells: list[Cell] = []
    with path.open(newline="") as handle:
        for candidate_id, row in enumerate(csv.DictReader(handle), start=1):
            cells.append(
                Cell(
                    frame=frame,
                    candidate_id=candidate_id,
                    x=float(row["x"]),
                    y=float(row["y"]),
                    z=float(row["z"]),
                    major_radius=float(row["majorRadius"]),
                    b_radius=float(row["bRadius"]),
                    minor_radius=float(row["minorRadius"]),
                )
            )
    return cells


def physical_ball(radius_um: float) -> np.ndarray:
    radii = np.maximum(1, np.ceil(radius_um / VOXEL_SCALE_ZYX_UM).astype(int))
    zz, yy, xx = np.meshgrid(
        np.arange(-radii[0], radii[0] + 1),
        np.arange(-radii[1], radii[1] + 1),
        np.arange(-radii[2], radii[2] + 1),
        indexing="ij",
    )
    distance_sq = (
        (zz * VOXEL_SCALE_ZYX_UM[0]) ** 2
        + (yy * VOXEL_SCALE_ZYX_UM[1]) ** 2
        + (xx * VOXEL_SCALE_ZYX_UM[2]) ** 2
    )
    return distance_sq <= radius_um**2


def nearest_baseline(point: np.ndarray, cells: Sequence[Cell]) -> tuple[int, float]:
    if not cells:
        return -1, math.inf
    physical = np.asarray([cell.physical_zyx for cell in cells])
    distances = np.linalg.norm(physical - point * VOXEL_SCALE_ZYX_UM, axis=1)
    index = int(np.argmin(distances))
    return cells[index].candidate_id, float(distances[index])


def suppress_peaks(
    coordinates: np.ndarray,
    responses: np.ndarray,
    radius_um: float,
    limit: int,
) -> list[int]:
    order = np.argsort(responses)[::-1]
    selected: list[int] = []
    selected_points: list[np.ndarray] = []
    for index in order:
        point = coordinates[index].astype(np.float64) * VOXEL_SCALE_ZYX_UM
        if selected_points and min(np.linalg.norm(point - other) for other in selected_points) < radius_um:
            continue
        selected.append(int(index))
        selected_points.append(point)
        if len(selected) >= limit:
            break
    return selected


def extract_peaks(
    raw: np.ndarray,
    foreground: np.ndarray,
    baseline: Sequence[Cell],
    frame: int,
    settings: Settings,
    footprint: np.ndarray,
) -> tuple[list[Peak], dict[str, object]]:
    image = raw.astype(np.float32, copy=False)
    smooth = ndimage.gaussian_filter(image, settings.small_sigma_zyx, mode="nearest")
    background = ndimage.gaussian_filter(image, settings.background_sigma_zyx, mode="nearest")
    response = smooth - background
    eligible = foreground > 0 if settings.foreground_required else np.ones(raw.shape, dtype=bool)
    if not np.any(eligible):
        return [], {"eligible_voxels": 0, "raw_threshold": math.inf, "response_threshold": math.inf}
    raw_threshold = float(np.percentile(smooth[eligible], settings.minimum_raw_percentile))
    response_threshold = float(
        np.percentile(response[eligible], settings.minimum_response_percentile)
    )
    maxima = ndimage.maximum_filter(response, footprint=footprint, mode="nearest")
    mask = (
        eligible
        & (smooth >= raw_threshold)
        & (response >= response_threshold)
        & np.isclose(response, maxima, rtol=0.0, atol=1.0e-6)
    )
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        return [], {
            "eligible_voxels": int(np.count_nonzero(eligible)),
            "raw_threshold": raw_threshold,
            "response_threshold": response_threshold,
            "local_maxima_before_nms": 0,
        }
    responses = response[tuple(coordinates.T)]
    novelty_prefiltered = 0
    if settings.novelty_before_peak_limit and len(coordinates):
        # Biohub dim-cell hypotheses can rank below hundreds of ordinary peaks
        # that are already represented by baseline centers.  Filtering those
        # represented peaks before the per-frame cap preserves weak novel peaks
        # without lowering any global image threshold.  This path is opt-in so
        # historical EXP023 behavior remains exactly reproducible.
        baseline_points = np.asarray(
            [cell.physical_zyx for cell in baseline], dtype=np.float64
        ).reshape((-1, 3))
        if len(baseline_points):
            distances, _ = cKDTree(baseline_points).query(
                coordinates.astype(np.float64) * VOXEL_SCALE_ZYX_UM,
                k=1,
            )
            keep = distances > settings.novelty_radius_um
            novelty_prefiltered = int(np.count_nonzero(~keep))
            coordinates = coordinates[keep]
            responses = responses[keep]
        if coordinates.size == 0:
            return [], {
                "eligible_voxels": int(np.count_nonzero(eligible)),
                "raw_threshold": raw_threshold,
                "response_threshold": response_threshold,
                "local_maxima_before_nms": int(np.count_nonzero(mask)),
                "novelty_prefiltered_before_limit": novelty_prefiltered,
                "peaks_after_nms": 0,
            }
    selected = suppress_peaks(
        coordinates,
        responses,
        settings.nms_radius_um,
        settings.max_peaks_per_frame,
    )
    peaks: list[Peak] = []
    for peak_id, index in enumerate(selected, start=1):
        z, y, x = (float(value) for value in coordinates[index])
        baseline_id, baseline_distance = nearest_baseline(coordinates[index], baseline)
        peaks.append(
            Peak(
                frame=frame,
                peak_id=peak_id,
                z=z,
                y=y,
                x=x,
                response=float(responses[index]),
                smoothed_intensity=float(smooth[tuple(coordinates[index])]),
                nearest_baseline_um=baseline_distance,
                nearest_baseline_id=baseline_id,
            )
        )
    return peaks, {
        "eligible_voxels": int(np.count_nonzero(eligible)),
        "raw_threshold": raw_threshold,
        "response_threshold": response_threshold,
        "local_maxima_before_nms": int(np.count_nonzero(mask)),
        "novelty_prefiltered_before_limit": novelty_prefiltered,
        "peaks_after_nms": len(peaks),
    }


def temporal_support(
    current: Sequence[Peak],
    neighbor: Sequence[Peak],
    radius_um: float,
    require_mutual: bool,
) -> list[float]:
    if not current or not neighbor:
        return [math.inf] * len(current)
    current_points = np.asarray([peak.physical_zyx for peak in current])
    neighbor_points = np.asarray([peak.physical_zyx for peak in neighbor])
    neighbor_tree = cKDTree(neighbor_points)
    distances, indices = neighbor_tree.query(current_points, k=1)
    if not require_mutual:
        return [float(distance) if distance <= radius_um else math.inf for distance in distances]
    current_tree = cKDTree(current_points)
    _, reverse = current_tree.query(neighbor_points, k=1)
    return [
        float(distance)
        if distance <= radius_um and int(reverse[int(index)]) == current_index
        else math.inf
        for current_index, (distance, index) in enumerate(zip(distances, indices))
    ]


def sha256_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted({path.resolve() for path in paths}, key=str):
        digest.update(str(path).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def build(args: argparse.Namespace) -> dict[str, object]:
    settings, config_sources = load_settings(args.config)
    sample = args.sample.resolve()
    shadow_root = args.shadow_root.resolve()
    baseline_root = args.base_final_root.resolve()
    if args.first_frame < 0 or args.last_frame < args.first_frame:
        raise ValueError("Invalid frame interval")
    array = image_array(sample)
    if args.last_frame >= array.shape[0]:
        raise IndexError(f"Frame {args.last_frame} is outside sample shape {array.shape}")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")

    footprint = physical_ball(settings.local_max_radius_um)
    baseline: dict[int, list[Cell]] = {}
    peaks: dict[int, list[Peak]] = {}
    frame_audit: list[dict[str, object]] = []
    source_files: list[Path] = list(config_sources)
    for frame in range(args.first_frame, args.last_frame + 1):
        baseline_path = baseline_root / f"t{frame:03d}.csv"
        foreground_path = shadow_root / f"t{frame:03d}" / "foreground.tif"
        if not baseline_path.is_file() or not foreground_path.is_file():
            raise FileNotFoundError(f"Missing frame inputs for t{frame:03d}")
        baseline[frame] = read_final(baseline_path, frame)
        raw = np.asarray(array[frame])
        foreground = np.asarray(tifffile.imread(foreground_path))
        if foreground.shape != raw.shape:
            raise ValueError(f"Foreground shape {foreground.shape} != raw shape {raw.shape}")
        peaks[frame], audit = extract_peaks(
            raw,
            foreground,
            baseline[frame],
            frame,
            settings,
            footprint,
        )
        frame_audit.append({"frame": frame, **audit})
        source_files.extend((baseline_path, foreground_path))

    selected_by_frame: dict[int, list[tuple[Peak, float, float]]] = {}
    rejection_counts = {
        "all_peaks": 0,
        "represented_by_baseline": 0,
        "insufficient_temporal_support": 0,
        "selected": 0,
    }
    peak_audit_rows: list[dict[str, object]] = []
    for frame in range(args.first_frame, args.last_frame + 1):
        current = peaks[frame]
        left = temporal_support(
            current,
            peaks.get(frame - 1, []),
            settings.temporal_radius_um,
            settings.require_mutual_nearest,
        )
        right = temporal_support(
            current,
            peaks.get(frame + 1, []),
            settings.temporal_radius_um,
            settings.require_mutual_nearest,
        )
        for peak, left_distance, right_distance in zip(current, left, right):
            rejection_counts["all_peaks"] += 1
            supported_sides = int(math.isfinite(left_distance)) + int(math.isfinite(right_distance))
            reason = "selected"
            selected = True
            if peak.nearest_baseline_um <= settings.novelty_radius_um:
                reason = "represented_by_baseline"
                selected = False
            elif supported_sides < settings.minimum_supported_sides:
                reason = "insufficient_temporal_support"
                selected = False
            if selected:
                selected_by_frame.setdefault(frame, []).append(
                    (peak, left_distance, right_distance)
                )
                rejection_counts["selected"] += 1
            else:
                rejection_counts[reason] += 1
            peak_audit_rows.append(
                {
                    **asdict(peak),
                    "left_support_um": left_distance,
                    "right_support_um": right_distance,
                    "supported_sides": supported_sides,
                    "selected": int(selected),
                    "decision": reason,
                }
            )

    candidate_root = output / args.sample_name / "temporal_peak_candidate_cells"
    output_files: list[Path] = []
    base_candidate_count = 0
    selected_count = 0
    for frame in range(args.first_frame, args.last_frame + 1):
        source = baseline_root / f"t{frame:03d}.csv"
        with source.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        base_candidate_count += len(rows)
        accepted: list[Peak] = []
        for peak, _, _ in sorted(
            selected_by_frame.get(frame, []),
            key=lambda item: item[0].response,
            reverse=True,
        ):
            if accepted and min(
                np.linalg.norm(peak.physical_zyx - other.physical_zyx)
                for other in accepted
            ) <= settings.output_dedup_radius_um:
                continue
            accepted.append(peak)
        for ordinal, peak in enumerate(accepted, start=1):
            selected_count += 1
            nearest = next(
                (cell for cell in baseline[frame] if cell.candidate_id == peak.nearest_baseline_id),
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
                    "name": f"t{frame:03d}_temporal_peak_{ordinal:04d}",
                    "x": f"{peak.x:.9g}",
                    "y": f"{peak.y:.9g}",
                    "z": f"{peak.z:.9g}",
                    "majorRadius": f"{radii[0]:.9g}",
                    "bRadius": f"{radii[1]:.9g}",
                    "minorRadius": f"{radii[2]:.9g}",
                }
            )
        destination = candidate_root / f"t{frame:03d}.csv"
        write_csv(destination, FINAL_FIELDS, rows)
        output_files.append(destination)

    write_csv(output / "temporal_peak_audit.csv", list(peak_audit_rows[0]), peak_audit_rows)
    write_csv(output / "frame_peak_audit.csv", list(frame_audit[0]), frame_audit)
    manifest = {
        "schema": "biohub_cell_lumen_temporal_peak_hypotheses_v1",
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
        "base_candidate_count": base_candidate_count,
        "selected_temporal_peak_hypotheses": selected_count,
        "total_candidate_count": base_candidate_count + selected_count,
        "selected_by_frame": {
            str(frame): len(items) for frame, items in sorted(selected_by_frame.items())
        },
        "filter_counts": rejection_counts,
        "candidate_root": str(candidate_root),
        "peak_audit_csv": str(output / "temporal_peak_audit.csv"),
        "frame_audit_csv": str(output / "frame_peak_audit.csv"),
        "ground_truth_used_for_inference": False,
        "legacy_outputs_modified": False,
        "important_limitation": (
            "These are high-recall local-peak hypotheses. A temporal graph optimizer "
            "must select final nodes before competition submission."
        ),
        "status": "PASS",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "biohub_temporal_peak_manifest.json").write_text(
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
