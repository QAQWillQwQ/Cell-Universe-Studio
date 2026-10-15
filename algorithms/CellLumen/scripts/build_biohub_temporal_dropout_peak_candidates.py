#!/usr/bin/env python3
"""Recover short Biohub foreground dropouts with motion-guided local peaks.

This opt-in postprocessor never reads GEFF annotations. It first identifies a
short gap between mutually nearest Cell Lumen anchors, requires compatible
motion support before and after the gap, and interpolates the missing center.
The interpolation is not emitted directly: a candidate is retained only when
the raw missing frame contains a sufficiently strong local DoG maximum near
the prediction. This preserves image evidence while avoiding global threshold
relaxation for a small number of transiently dim nuclei.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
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
    minimum_gap_span_frames: int = 2
    maximum_gap_span_frames: int = 4
    support_lookaround_frames: int = 3
    support_neighbors_per_side: int = 3
    require_mutual_gap_endpoints: bool = True
    max_motion_per_frame_um: float = 10.0
    max_velocity_residual_um_per_frame: float = 1.5
    prediction_novelty_radius_um: float = 7.0
    local_peak_search_radius_um: float = 4.0
    small_sigma_zyx: tuple[float, float, float] = (0.7, 1.25, 1.25)
    background_sigma_zyx: tuple[float, float, float] = (2.0, 6.0, 6.0)
    minimum_smooth_percentile: float = 85.0
    minimum_response_percentile: float = 95.0
    require_peak_outside_foreground: bool = True
    maximum_peak_to_foreground_distance_um: float = 7.0
    output_dedup_radius_um: float = 2.0
    max_candidates_per_frame: int = 5
    default_radius_voxels: float = 8.0


@dataclass(frozen=True)
class Support:
    frame: int
    candidate_id: int
    velocity_residual_um_per_frame: float
    speed_um_per_frame: float


@dataclass(frozen=True)
class GapPair:
    left_frame: int
    left_index: int
    right_frame: int
    right_index: int
    span: int
    endpoint_speed_um_per_frame: float
    velocity_physical_zyx: np.ndarray
    left_support: Support
    right_support: Support


@dataclass(frozen=True)
class Prediction:
    frame: int
    physical_zyx: np.ndarray
    pair: GapPair
    prediction_novelty_um: float

    @property
    def zyx(self) -> np.ndarray:
        return self.physical_zyx / VOXEL_SCALE_ZYX_UM


@dataclass(frozen=True)
class PeakCandidate:
    frame: int
    z: float
    y: float
    x: float
    score: float
    prediction: Prediction
    peak_response: float
    peak_smooth: float
    peak_raw: float
    peak_novelty_um: float
    peak_foreground: bool
    peak_to_foreground_um: float

    @property
    def zyx(self) -> np.ndarray:
        return np.asarray((self.z, self.y, self.x), dtype=np.float64)

    @property
    def physical_zyx(self) -> np.ndarray:
        return self.zyx * VOXEL_SCALE_ZYX_UM


def load_settings(config: Path) -> tuple[Settings, list[Path]]:
    resolved, sources = resolve_config(config)
    section = resolved.get("biohub_temporal_dropout_peak_rescue", {})
    if not isinstance(section, dict):
        raise TypeError("biohub_temporal_dropout_peak_rescue must be a YAML mapping")
    defaults = asdict(Settings())
    unknown = sorted(set(section) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown dropout-peak settings: {', '.join(unknown)}")
    defaults.update(section)
    for key in ("small_sigma_zyx", "background_sigma_zyx"):
        values = tuple(float(value) for value in defaults[key])
        if len(values) != 3:
            raise ValueError(f"{key} must contain z, y, x values")
        defaults[key] = values
    settings = Settings(**defaults)
    if not settings.enabled:
        raise RuntimeError(
            "Dropout-peak rescue is disabled. Use a sample-specific Biohub YAML."
        )
    if settings.minimum_gap_span_frames < 2:
        raise ValueError("minimum_gap_span_frames must be at least 2")
    if settings.maximum_gap_span_frames < settings.minimum_gap_span_frames:
        raise ValueError("maximum_gap_span_frames must not be smaller than the minimum")
    if settings.support_lookaround_frames < 1:
        raise ValueError("support_lookaround_frames must be positive")
    if settings.support_neighbors_per_side < 1:
        raise ValueError("support_neighbors_per_side must be positive")
    if not 0.0 <= settings.minimum_smooth_percentile <= 100.0:
        raise ValueError("minimum_smooth_percentile must be in [0, 100]")
    if not 0.0 <= settings.minimum_response_percentile <= 100.0:
        raise ValueError("minimum_response_percentile must be in [0, 100]")
    if settings.max_candidates_per_frame < 1:
        raise ValueError("max_candidates_per_frame must be positive")
    return settings, sources


def physical_points(cells: Sequence[Cell]) -> np.ndarray:
    return np.asarray(
        [cell.physical_zyx for cell in cells], dtype=np.float64
    ).reshape((-1, 3))


def nearest_distance(point: np.ndarray, tree: cKDTree) -> float:
    distance, _ = tree.query(point, k=1)
    return float(distance)


def best_support(
    endpoint: np.ndarray,
    gap_velocity: np.ndarray,
    endpoint_frame: int,
    direction: int,
    anchors: dict[int, list[Cell]],
    points: dict[int, np.ndarray],
    trees: dict[int, cKDTree],
    settings: Settings,
) -> Support | None:
    choices: list[Support] = []
    for offset in range(1, settings.support_lookaround_frames + 1):
        frame = endpoint_frame + direction * offset
        if frame not in anchors or not anchors[frame]:
            continue
        count = min(settings.support_neighbors_per_side, len(anchors[frame]))
        distances, indices = trees[frame].query(endpoint, k=count)
        for distance, index in zip(np.atleast_1d(distances), np.atleast_1d(indices)):
            speed = float(distance) / float(offset)
            if speed > settings.max_motion_per_frame_um:
                continue
            neighbor = points[frame][int(index)]
            velocity = (
                (endpoint - neighbor) / float(offset)
                if direction < 0
                else (neighbor - endpoint) / float(offset)
            )
            choices.append(
                Support(
                    frame=frame,
                    candidate_id=anchors[frame][int(index)].candidate_id,
                    velocity_residual_um_per_frame=float(
                        np.linalg.norm(velocity - gap_velocity)
                    ),
                    speed_um_per_frame=speed,
                )
            )
    if not choices:
        return None
    return min(
        choices,
        key=lambda item: (
            item.velocity_residual_um_per_frame,
            item.speed_um_per_frame,
            abs(item.frame - endpoint_frame),
        ),
    )


def build_gap_pairs(
    anchors: dict[int, list[Cell]],
    settings: Settings,
    first_frame: int,
    last_frame: int,
) -> tuple[list[GapPair], list[dict[str, object]]]:
    points = {frame: physical_points(cells) for frame, cells in anchors.items()}
    trees = {frame: cKDTree(frame_points) for frame, frame_points in points.items()}
    accepted: list[GapPair] = []
    audit: list[dict[str, object]] = []
    for span in range(
        settings.minimum_gap_span_frames,
        settings.maximum_gap_span_frames + 1,
    ):
        start = first_frame + settings.support_lookaround_frames
        stop = last_frame - span - settings.support_lookaround_frames
        for left_frame in range(start, stop + 1):
            right_frame = left_frame + span
            left_points = points[left_frame]
            right_points = points[right_frame]
            distances, right_indices = trees[right_frame].query(left_points, k=1)
            _, reverse = trees[left_frame].query(right_points, k=1)
            for left_index, (distance, raw_right_index) in enumerate(
                zip(distances, right_indices)
            ):
                right_index = int(raw_right_index)
                mutual = int(reverse[right_index]) == left_index
                speed = float(distance) / float(span)
                decision = "selected"
                gap_velocity = (
                    right_points[right_index] - left_points[left_index]
                ) / float(span)
                left_support = best_support(
                    left_points[left_index],
                    gap_velocity,
                    left_frame,
                    -1,
                    anchors,
                    points,
                    trees,
                    settings,
                )
                right_support = best_support(
                    right_points[right_index],
                    gap_velocity,
                    right_frame,
                    1,
                    anchors,
                    points,
                    trees,
                    settings,
                )
                if settings.require_mutual_gap_endpoints and not mutual:
                    decision = "endpoint_not_mutual"
                elif speed > settings.max_motion_per_frame_um:
                    decision = "endpoint_motion"
                elif left_support is None or right_support is None:
                    decision = "missing_outer_support"
                elif max(
                    left_support.velocity_residual_um_per_frame,
                    right_support.velocity_residual_um_per_frame,
                ) > settings.max_velocity_residual_um_per_frame:
                    decision = "velocity_residual"
                pair = None
                if decision == "selected":
                    assert left_support is not None and right_support is not None
                    pair = GapPair(
                        left_frame=left_frame,
                        left_index=left_index,
                        right_frame=right_frame,
                        right_index=right_index,
                        span=span,
                        endpoint_speed_um_per_frame=speed,
                        velocity_physical_zyx=gap_velocity,
                        left_support=left_support,
                        right_support=right_support,
                    )
                    accepted.append(pair)
                audit.append(
                    {
                        "left_frame": left_frame,
                        "left_candidate_id": anchors[left_frame][left_index].candidate_id,
                        "right_frame": right_frame,
                        "right_candidate_id": anchors[right_frame][right_index].candidate_id,
                        "span": span,
                        "mutual_nearest": int(mutual),
                        "endpoint_distance_um": float(distance),
                        "endpoint_speed_um_per_frame": speed,
                        "left_support_frame": -1 if left_support is None else left_support.frame,
                        "left_support_candidate_id": (
                            -1 if left_support is None else left_support.candidate_id
                        ),
                        "left_velocity_residual_um_per_frame": (
                            math.inf
                            if left_support is None
                            else left_support.velocity_residual_um_per_frame
                        ),
                        "right_support_frame": -1 if right_support is None else right_support.frame,
                        "right_support_candidate_id": (
                            -1 if right_support is None else right_support.candidate_id
                        ),
                        "right_velocity_residual_um_per_frame": (
                            math.inf
                            if right_support is None
                            else right_support.velocity_residual_um_per_frame
                        ),
                        "selected": int(pair is not None),
                        "decision": decision,
                    }
                )
    return accepted, audit


def local_peak(
    response: np.ndarray,
    prediction_zyx: np.ndarray,
    radius_um: float,
) -> np.ndarray:
    shape = np.asarray(response.shape, dtype=np.int64)
    radii = np.ceil(radius_um / VOXEL_SCALE_ZYX_UM).astype(np.int64)
    center = np.clip(np.rint(prediction_zyx).astype(np.int64), 0, shape - 1)
    lower = np.maximum(0, center - radii)
    upper = np.minimum(shape, center + radii + 1)
    coordinates = np.indices(tuple(upper - lower)).reshape(3, -1).T + lower
    inside = (
        np.linalg.norm(
            (coordinates - prediction_zyx) * VOXEL_SCALE_ZYX_UM,
            axis=1,
        )
        <= radius_um
    )
    coordinates = coordinates[inside]
    values = response[tuple(coordinates.T)]
    return coordinates[int(np.argmax(values))]


def select_peaks(
    predictions: dict[int, list[Prediction]],
    sample: Path,
    shadow_root: Path,
    base: dict[int, list[Cell]],
    anchors: dict[int, list[Cell]],
    settings: Settings,
) -> tuple[dict[int, list[PeakCandidate]], list[dict[str, object]], Counter[str]]:
    array = image_array(sample)
    selected: dict[int, list[PeakCandidate]] = {}
    audit: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    for frame, frame_predictions in sorted(predictions.items()):
        raw = np.asarray(array[frame], dtype=np.float32)
        smooth = ndimage.gaussian_filter(
            raw, settings.small_sigma_zyx, mode="nearest"
        )
        response = smooth - ndimage.gaussian_filter(
            raw, settings.background_sigma_zyx, mode="nearest"
        )
        smooth_threshold = float(
            np.percentile(smooth, settings.minimum_smooth_percentile)
        )
        response_threshold = float(
            np.percentile(response, settings.minimum_response_percentile)
        )
        foreground = (
            np.asarray(tifffile.imread(shadow_root / f"t{frame:03d}" / "foreground.tif"))
            > 0
        )
        foreground_distance = ndimage.distance_transform_edt(
            ~foreground, sampling=VOXEL_SCALE_ZYX_UM
        )
        base_tree = cKDTree(physical_points(base[frame]))
        provisional: list[PeakCandidate] = []
        frame_audit: list[dict[str, object]] = []
        for prediction in frame_predictions:
            peak_zyx = local_peak(
                response,
                prediction.zyx,
                settings.local_peak_search_radius_um,
            )
            voxel = tuple(int(value) for value in peak_zyx)
            peak_physical = peak_zyx * VOXEL_SCALE_ZYX_UM
            peak_novelty = nearest_distance(peak_physical, base_tree)
            peak_response = float(response[voxel])
            peak_smooth = float(smooth[voxel])
            peak_raw = float(raw[voxel])
            is_foreground = bool(foreground[voxel])
            distance_to_foreground = float(foreground_distance[voxel])
            decision = "selected"
            if peak_novelty <= settings.prediction_novelty_radius_um:
                decision = "peak_already_represented"
            elif peak_response < response_threshold:
                decision = "response_percentile"
            elif peak_smooth < smooth_threshold:
                decision = "smooth_percentile"
            elif settings.require_peak_outside_foreground and is_foreground:
                decision = "inside_existing_foreground"
            elif distance_to_foreground > settings.maximum_peak_to_foreground_distance_um:
                decision = "too_far_from_foreground"
            score = (
                (peak_response - response_threshold) / (abs(response_threshold) + 1.0e-6)
                - 0.05
                * (
                    prediction.pair.left_support.velocity_residual_um_per_frame
                    + prediction.pair.right_support.velocity_residual_um_per_frame
                )
            )
            candidate = PeakCandidate(
                frame=frame,
                z=float(peak_zyx[0]),
                y=float(peak_zyx[1]),
                x=float(peak_zyx[2]),
                score=float(score),
                prediction=prediction,
                peak_response=peak_response,
                peak_smooth=peak_smooth,
                peak_raw=peak_raw,
                peak_novelty_um=peak_novelty,
                peak_foreground=is_foreground,
                peak_to_foreground_um=distance_to_foreground,
            )
            if decision == "selected":
                provisional.append(candidate)
            row = {
                "frame": frame,
                "left_frame": prediction.pair.left_frame,
                "left_candidate_id": anchors[prediction.pair.left_frame][
                    prediction.pair.left_index
                ].candidate_id,
                "right_frame": prediction.pair.right_frame,
                "right_candidate_id": anchors[prediction.pair.right_frame][
                    prediction.pair.right_index
                ].candidate_id,
                "span": prediction.pair.span,
                "prediction_z": float(prediction.zyx[0]),
                "prediction_y": float(prediction.zyx[1]),
                "prediction_x": float(prediction.zyx[2]),
                "prediction_novelty_um": prediction.prediction_novelty_um,
                "peak_z": candidate.z,
                "peak_y": candidate.y,
                "peak_x": candidate.x,
                "peak_distance_to_prediction_um": float(
                    np.linalg.norm(candidate.physical_zyx - prediction.physical_zyx)
                ),
                "peak_novelty_um": peak_novelty,
                "peak_raw": peak_raw,
                "peak_smooth": peak_smooth,
                "smooth_threshold": smooth_threshold,
                "peak_response": peak_response,
                "response_threshold": response_threshold,
                "peak_foreground": int(is_foreground),
                "peak_to_foreground_um": distance_to_foreground,
                "score": score,
                "selected": 0,
                "decision": decision,
            }
            frame_audit.append(row)

        provisional.sort(key=lambda item: item.score, reverse=True)
        accepted: list[PeakCandidate] = []
        for candidate in provisional:
            if accepted and min(
                np.linalg.norm(candidate.physical_zyx - other.physical_zyx)
                for other in accepted
            ) < settings.output_dedup_radius_um:
                decision = "output_dedup"
            elif len(accepted) >= settings.max_candidates_per_frame:
                decision = "frame_quota"
            else:
                accepted.append(candidate)
                decision = "selected"
            for row in frame_audit:
                if (
                    row["decision"] == "selected"
                    and row["peak_z"] == candidate.z
                    and row["peak_y"] == candidate.y
                    and row["peak_x"] == candidate.x
                    and row["left_frame"] == candidate.prediction.pair.left_frame
                    and row["right_frame"] == candidate.prediction.pair.right_frame
                ):
                    row["decision"] = decision
                    row["selected"] = int(decision == "selected")
                    break
        selected[frame] = accepted
        for row in frame_audit:
            counts[str(row["decision"])] += 1
        audit.extend(frame_audit)
    return selected, audit, counts


def build(args: argparse.Namespace) -> dict[str, object]:
    settings, config_sources = load_settings(args.config)
    sample = args.sample.resolve()
    shadow_root = args.shadow_root.resolve()
    base_root = args.base_final_root.resolve()
    anchor_root = args.anchor_final_root.resolve()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    array = image_array(sample)
    if args.first_frame < 0 or args.last_frame >= array.shape[0]:
        raise IndexError("Requested frame interval is outside the sample")

    base: dict[int, list[Cell]] = {}
    anchors: dict[int, list[Cell]] = {}
    source_files: list[Path] = [*config_sources, Path(__file__).resolve()]
    for metadata in (sample / "zarr.json", sample / "0" / "zarr.json"):
        if metadata.is_file():
            source_files.append(metadata)
    for frame in range(args.first_frame, args.last_frame + 1):
        base_path = base_root / f"t{frame:03d}.csv"
        anchor_path = anchor_root / f"t{frame:03d}.csv"
        foreground_path = shadow_root / f"t{frame:03d}" / "foreground.tif"
        chunk_path = sample / "0" / "c" / str(frame) / "0" / "0" / "0"
        for required in (base_path, anchor_path, foreground_path, chunk_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing dropout-peak input: {required}")
        base[frame] = read_final(base_path, frame)
        anchors[frame] = read_final(anchor_path, frame)
        source_files.extend((base_path, anchor_path, foreground_path, chunk_path))

    pairs, pair_audit = build_gap_pairs(
        anchors, settings, args.first_frame, args.last_frame
    )
    base_trees = {
        frame: cKDTree(physical_points(cells)) for frame, cells in base.items()
    }
    predictions: dict[int, list[Prediction]] = defaultdict(list)
    prediction_filter_counts: Counter[str] = Counter()
    for pair in pairs:
        left = anchors[pair.left_frame][pair.left_index].physical_zyx
        for offset in range(1, pair.span):
            frame = pair.left_frame + offset
            point = left + pair.velocity_physical_zyx * float(offset)
            novelty = nearest_distance(point, base_trees[frame])
            if novelty <= settings.prediction_novelty_radius_um:
                prediction_filter_counts["prediction_already_represented"] += 1
                continue
            predictions[frame].append(
                Prediction(
                    frame=frame,
                    physical_zyx=point,
                    pair=pair,
                    prediction_novelty_um=novelty,
                )
            )
            prediction_filter_counts["prediction_novel"] += 1

    selected, peak_audit, peak_filter_counts = select_peaks(
        predictions, sample, shadow_root, base, anchors, settings
    )
    candidate_root = output / args.sample_name / "temporal_dropout_peak_candidate_cells"
    output_files: list[Path] = []
    base_count = 0
    selected_count = 0
    selected_by_frame: dict[str, int] = {}
    for frame in range(args.first_frame, args.last_frame + 1):
        source = base_root / f"t{frame:03d}.csv"
        with source.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        base_count += len(rows)
        accepted = selected.get(frame, [])
        selected_by_frame[str(frame)] = len(accepted)
        for ordinal, candidate in enumerate(accepted, start=1):
            selected_count += 1
            nearest = min(
                base[frame],
                key=lambda cell: np.linalg.norm(
                    cell.physical_zyx - candidate.physical_zyx
                ),
                default=None,
            )
            radii = (
                (nearest.major_radius, nearest.b_radius, nearest.minor_radius)
                if nearest is not None
                else (settings.default_radius_voxels,) * 3
            )
            rows.append(
                {
                    "file": f"t{frame:03d}.tif",
                    "name": f"t{frame:03d}_dropout_peak_{ordinal:04d}",
                    "x": f"{candidate.x:.9g}",
                    "y": f"{candidate.y:.9g}",
                    "z": f"{candidate.z:.9g}",
                    "majorRadius": f"{radii[0]:.9g}",
                    "bRadius": f"{radii[1]:.9g}",
                    "minorRadius": f"{radii[2]:.9g}",
                }
            )
        destination = candidate_root / f"t{frame:03d}.csv"
        write_csv(destination, FINAL_FIELDS, rows)
        output_files.append(destination)

    output.mkdir(parents=True, exist_ok=True)
    if not pair_audit or not peak_audit:
        raise RuntimeError("No dropout trajectory or peak hypotheses were generated")
    pair_audit_path = output / "dropout_trajectory_pair_audit.csv"
    peak_audit_path = output / "dropout_peak_audit.csv"
    write_csv(pair_audit_path, list(pair_audit[0]), pair_audit)
    write_csv(peak_audit_path, list(peak_audit[0]), peak_audit)
    manifest = {
        "schema": "biohub_cell_lumen_temporal_dropout_peaks_v1",
        "sample": args.sample_name,
        "source_zarr": str(sample),
        "config": str(args.config.resolve()),
        "resolved_config_chain": [str(path) for path in config_sources],
        "settings": asdict(settings),
        "frame_interval": [args.first_frame, args.last_frame],
        "shadow_root": str(shadow_root),
        "base_final_root": str(base_root),
        "anchor_final_root": str(anchor_root),
        "source_files_sha256": sha256_files(source_files),
        "candidate_files_sha256": sha256_files(output_files),
        "accepted_gap_pairs": len(pairs),
        "prediction_filter_counts": dict(prediction_filter_counts),
        "peak_filter_counts": dict(peak_filter_counts),
        "base_candidate_count": base_count,
        "selected_dropout_peak_hypotheses": selected_count,
        "total_candidate_count": base_count + selected_count,
        "selected_by_frame": selected_by_frame,
        "candidate_root": str(candidate_root),
        "trajectory_pair_audit_csv": str(pair_audit_path),
        "dropout_peak_audit_csv": str(peak_audit_path),
        "ground_truth_used_for_inference": False,
        "legacy_outputs_modified": False,
        "important_limitation": (
            "Dropout peaks are image-backed hypotheses; temporal graph optimization "
            "must still select final competition nodes."
        ),
        "status": "PASS",
    }
    (output / "biohub_temporal_dropout_peak_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--shadow-root", type=Path, required=True)
    parser.add_argument("--base-final-root", type=Path, required=True)
    parser.add_argument("--anchor-final-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-name", required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=99)
    return parser


def main() -> int:
    manifest = build(build_parser().parse_args())
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
