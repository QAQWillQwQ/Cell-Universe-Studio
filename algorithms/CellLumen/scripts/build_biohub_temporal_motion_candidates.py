#!/usr/bin/env python3
"""Select dim Biohub peak hypotheses using multi-frame motion consistency.

This opt-in postprocessor does not lower Cell Lumen's image thresholds.  It
starts from local peaks generated without ground truth, asks whether a peak is
compatible with constant-velocity anchors on both temporal sides, and limits
the number retained inside each foreground component.  GEFF annotations are
intentionally not accepted as input; they belong only in downstream audits.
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
    read_final,
    resolve_config,
    sha256_files,
    write_csv,
)


@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    maximum_offset_frames: int = 3
    neighbors_per_side: int = 12
    max_motion_per_frame_um: float = 10.0
    max_acceleration_residual_um: float = 2.25
    maximum_response_rank: int = 140
    novelty_radius_um: float = 7.0
    minimum_foreground_component_baseline_count: int = 3
    component_quota_per_baseline: float = 1.0
    output_dedup_radius_um: float = 1.0
    default_radius_voxels: float = 8.0


@dataclass(frozen=True)
class Peak:
    frame: int
    peak_id: int
    response_rank: int
    z: float
    y: float
    x: float
    response: float
    smoothed_intensity: float

    @property
    def zyx(self) -> np.ndarray:
        return np.asarray((self.z, self.y, self.x), dtype=np.float64)

    @property
    def physical_zyx(self) -> np.ndarray:
        return self.zyx * VOXEL_SCALE_ZYX_UM


@dataclass(frozen=True)
class MotionEvidence:
    residual_um: float
    left_offset: int
    right_offset: int


def load_settings(config: Path) -> tuple[Settings, list[Path]]:
    resolved, sources = resolve_config(config)
    section = resolved.get("biohub_temporal_motion_rescue", {})
    if not isinstance(section, dict):
        raise TypeError("biohub_temporal_motion_rescue must be a YAML mapping")
    defaults = asdict(Settings())
    unknown = sorted(set(section) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown temporal motion settings: {', '.join(unknown)}")
    defaults.update(section)
    settings = Settings(**defaults)
    if not settings.enabled:
        raise RuntimeError(
            "Temporal motion rescue is disabled. Use a dedicated Biohub child YAML."
        )
    if settings.maximum_offset_frames < 1:
        raise ValueError("maximum_offset_frames must be positive")
    if settings.neighbors_per_side < 1:
        raise ValueError("neighbors_per_side must be positive")
    if settings.maximum_response_rank < 1:
        raise ValueError("maximum_response_rank must be positive")
    if settings.component_quota_per_baseline <= 0.0:
        raise ValueError("component_quota_per_baseline must be positive")
    return settings, sources


def read_peak_audit(path: Path, first_frame: int, last_frame: int) -> dict[int, list[Peak]]:
    grouped: dict[int, list[Peak]] = {
        frame: [] for frame in range(first_frame, last_frame + 1)
    }
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        frame = int(row["frame"])
        if first_frame <= frame <= last_frame:
            grouped[frame].append(
                Peak(
                    frame=frame,
                    peak_id=int(row["peak_id"]),
                    response_rank=0,
                    z=float(row["z"]),
                    y=float(row["y"]),
                    x=float(row["x"]),
                    response=float(row["response"]),
                    smoothed_intensity=float(row["smoothed_intensity"]),
                )
            )
    for frame, peaks in grouped.items():
        ordered = sorted(peaks, key=lambda peak: peak.response, reverse=True)
        grouped[frame] = [
            Peak(
                frame=peak.frame,
                peak_id=peak.peak_id,
                response_rank=rank,
                z=peak.z,
                y=peak.y,
                x=peak.x,
                response=peak.response,
                smoothed_intensity=peak.smoothed_intensity,
            )
            for rank, peak in enumerate(ordered, start=1)
        ]
    return grouped


def physical_points(cells: Sequence[Cell]) -> np.ndarray:
    return np.asarray([cell.physical_zyx for cell in cells], dtype=np.float64).reshape((-1, 3))


def nearest_distance(points: np.ndarray, cells: Sequence[Cell]) -> np.ndarray:
    if not len(points) or not cells:
        return np.full(len(points), math.inf, dtype=np.float64)
    distances, _ = cKDTree(physical_points(cells)).query(points, k=1)
    return np.asarray(distances, dtype=np.float64)


def motion_evidence(
    frame: int,
    peaks: Sequence[Peak],
    anchors: dict[int, list[Cell]],
    settings: Settings,
) -> list[MotionEvidence]:
    if not peaks:
        return []
    points = np.asarray([peak.physical_zyx for peak in peaks], dtype=np.float64)
    best = np.full(len(peaks), math.inf, dtype=np.float64)
    best_left = np.zeros(len(peaks), dtype=np.int32)
    best_right = np.zeros(len(peaks), dtype=np.int32)
    for left_offset in range(1, settings.maximum_offset_frames + 1):
        left_cells = anchors.get(frame - left_offset, [])
        if not left_cells:
            continue
        left_all = physical_points(left_cells)
        left_k = min(settings.neighbors_per_side, len(left_all))
        _, left_indices = cKDTree(left_all).query(points, k=left_k)
        left_indices = np.asarray(left_indices, dtype=np.int64).reshape((len(points), left_k))
        left = left_all[left_indices]
        for right_offset in range(1, settings.maximum_offset_frames + 1):
            right_cells = anchors.get(frame + right_offset, [])
            if not right_cells:
                continue
            right_all = physical_points(right_cells)
            right_k = min(settings.neighbors_per_side, len(right_all))
            _, right_indices = cKDTree(right_all).query(points, k=right_k)
            right_indices = np.asarray(right_indices, dtype=np.int64).reshape(
                (len(points), right_k)
            )
            right = right_all[right_indices]

            # A candidate is scored by how closely it lies on a constant-
            # velocity interpolation between independently detected anchors.
            # The vectorized pair search keeps this generic while avoiding a
            # greedy nearest-neighbor identity commitment in crowded regions.
            predicted = (
                right_offset * left[:, :, None, :]
                + left_offset * right[:, None, :, :]
            ) / float(left_offset + right_offset)
            residual = np.linalg.norm(predicted - points[:, None, None, :], axis=3)
            endpoint_speed = np.linalg.norm(
                right[:, None, :, :] - left[:, :, None, :], axis=3
            ) / float(left_offset + right_offset)
            left_speed = np.linalg.norm(
                points[:, None, :] - left, axis=2
            ) / float(left_offset)
            right_speed = np.linalg.norm(
                right - points[:, None, :], axis=2
            ) / float(right_offset)
            valid = (
                (endpoint_speed <= settings.max_motion_per_frame_um)
                & (left_speed[:, :, None] <= settings.max_motion_per_frame_um)
                & (right_speed[:, None, :] <= settings.max_motion_per_frame_um)
            )
            residual = np.where(valid, residual, math.inf)
            pair_best = np.min(residual, axis=(1, 2))
            improved = pair_best < best
            best[improved] = pair_best[improved]
            best_left[improved] = left_offset
            best_right[improved] = right_offset
    return [
        MotionEvidence(float(residual), int(left), int(right))
        for residual, left, right in zip(best, best_left, best_right)
    ]


def foreground_component_metadata(
    foreground_path: Path,
    peaks: Sequence[Peak],
    baseline: Sequence[Cell],
) -> tuple[np.ndarray, np.ndarray]:
    foreground = np.asarray(tifffile.imread(foreground_path)) > 0
    labels, _ = ndimage.label(
        foreground, structure=np.ones((3, 3, 3), dtype=np.uint8)
    )
    counts = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    shape = np.asarray(labels.shape, dtype=np.int64)
    for cell in baseline:
        voxel = np.clip(np.rint(cell.zyx).astype(np.int64), 0, shape - 1)
        label = int(labels[tuple(voxel)])
        if label > 0:
            counts[label] += 1
    peak_labels = np.zeros(len(peaks), dtype=np.int32)
    peak_counts = np.zeros(len(peaks), dtype=np.int32)
    for index, peak in enumerate(peaks):
        voxel = np.clip(np.rint(peak.zyx).astype(np.int64), 0, shape - 1)
        label = int(labels[tuple(voxel)])
        peak_labels[index] = label
        if label > 0:
            peak_counts[index] = counts[label]
    return peak_labels, peak_counts


def build(args: argparse.Namespace) -> dict[str, object]:
    settings, config_sources = load_settings(args.config)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    base_root = args.base_final_root.resolve()
    anchor_root = args.anchor_final_root.resolve()
    shadow_root = args.shadow_root.resolve()
    peak_audit = args.peak_audit.resolve()
    peaks_by_frame = read_peak_audit(peak_audit, args.first_frame, args.last_frame)

    base: dict[int, list[Cell]] = {}
    anchors: dict[int, list[Cell]] = {}
    source_files: list[Path] = [*config_sources, peak_audit, Path(__file__).resolve()]
    for frame in range(args.first_frame, args.last_frame + 1):
        base_path = base_root / f"t{frame:03d}.csv"
        anchor_path = anchor_root / f"t{frame:03d}.csv"
        foreground_path = shadow_root / f"t{frame:03d}" / "foreground.tif"
        if not base_path.is_file() or not anchor_path.is_file() or not foreground_path.is_file():
            raise FileNotFoundError(f"Missing temporal-motion input for t{frame:03d}")
        base[frame] = read_final(base_path, frame)
        anchors[frame] = read_final(anchor_path, frame)
        source_files.extend((base_path, anchor_path, foreground_path))

    selected_by_frame: dict[int, list[tuple[Peak, MotionEvidence, int, int]]] = {}
    audit_rows: list[dict[str, object]] = []
    filter_counts: dict[str, int] = {
        "all_peaks": 0,
        "response_rank": 0,
        "represented_by_anchor": 0,
        "duplicate_of_base": 0,
        "motion_inconsistent": 0,
        "insufficient_component_occupancy": 0,
        "component_quota": 0,
        "selected": 0,
    }
    for frame in range(args.first_frame, args.last_frame + 1):
        peaks = peaks_by_frame[frame]
        evidence = motion_evidence(frame, peaks, anchors, settings)
        points = np.asarray([peak.physical_zyx for peak in peaks], dtype=np.float64).reshape((-1, 3))
        anchor_novelty = nearest_distance(points, anchors[frame])
        base_distance = nearest_distance(points, base[frame])
        foreground_path = shadow_root / f"t{frame:03d}" / "foreground.tif"
        component_ids, component_counts = foreground_component_metadata(
            foreground_path, peaks, anchors[frame]
        )
        provisional: dict[int, list[int]] = {}
        decisions = ["selected"] * len(peaks)
        for index, (peak, item) in enumerate(zip(peaks, evidence)):
            filter_counts["all_peaks"] += 1
            if peak.response_rank > settings.maximum_response_rank:
                decisions[index] = "response_rank"
            elif anchor_novelty[index] <= settings.novelty_radius_um:
                decisions[index] = "represented_by_anchor"
            elif base_distance[index] <= settings.output_dedup_radius_um:
                # EXP027 and motion rescue intentionally keep alternative
                # hypotheses inside the same ambiguous merged region. Only
                # coordinate-level duplicates of the expanded base pool are
                # removed here; the 7 um semantic coverage radius applies to
                # the frozen Cell Lumen anchors above, not to peer hypotheses.
                decisions[index] = "duplicate_of_base"
            elif item.residual_um > settings.max_acceleration_residual_um:
                decisions[index] = "motion_inconsistent"
            elif component_counts[index] < settings.minimum_foreground_component_baseline_count:
                decisions[index] = "insufficient_component_occupancy"
            else:
                provisional.setdefault(int(component_ids[index]), []).append(index)

        accepted_indices: set[int] = set()
        for component_id, indices in provisional.items():
            baseline_count = int(component_counts[indices[0]])
            quota = max(1, int(math.ceil(
                settings.component_quota_per_baseline * baseline_count
            )))
            ordered = sorted(
                indices,
                key=lambda index: (evidence[index].residual_um, -peaks[index].response),
            )
            accepted_indices.update(ordered[:quota])
            for index in ordered[quota:]:
                decisions[index] = "component_quota"

        accepted: list[tuple[Peak, MotionEvidence, int, int]] = []
        for index in sorted(
            accepted_indices,
            key=lambda item: (evidence[item].residual_um, -peaks[item].response),
        ):
            peak = peaks[index]
            if accepted and min(
                np.linalg.norm(peak.physical_zyx - other[0].physical_zyx)
                for other in accepted
            ) <= settings.output_dedup_radius_um:
                decisions[index] = "component_quota"
                continue
            accepted.append(
                (peak, evidence[index], int(component_ids[index]), int(component_counts[index]))
            )
        selected_by_frame[frame] = accepted

        for index, (peak, item) in enumerate(zip(peaks, evidence)):
            decision = decisions[index]
            if index in accepted_indices and decision == "selected":
                filter_counts["selected"] += 1
            else:
                filter_counts[decision] += 1
            audit_rows.append(
                {
                    **asdict(peak),
                    "nearest_anchor_um": float(anchor_novelty[index]),
                    "nearest_base_um": float(base_distance[index]),
                    "foreground_component_id": int(component_ids[index]),
                    "foreground_component_baseline_count": int(component_counts[index]),
                    "motion_residual_um": item.residual_um,
                    "motion_left_offset": item.left_offset,
                    "motion_right_offset": item.right_offset,
                    "selected": int(decision == "selected" and index in accepted_indices),
                    "decision": decision,
                }
            )

    candidate_root = output / args.sample_name / "temporal_motion_candidate_cells"
    output_files: list[Path] = []
    base_count = 0
    selected_count = 0
    selected_counts: dict[str, int] = {}
    for frame in range(args.first_frame, args.last_frame + 1):
        source = base_root / f"t{frame:03d}.csv"
        with source.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        base_count += len(rows)
        accepted = selected_by_frame.get(frame, [])
        selected_counts[str(frame)] = len(accepted)
        for ordinal, (peak, _, _, _) in enumerate(accepted, start=1):
            selected_count += 1
            nearest = min(
                base[frame],
                key=lambda cell: np.linalg.norm(cell.physical_zyx - peak.physical_zyx),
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
                    "name": f"t{frame:03d}_temporal_motion_{ordinal:04d}",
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

    if not audit_rows:
        raise RuntimeError("No temporal peaks were available for motion scoring")
    write_csv(output / "temporal_motion_audit.csv", list(audit_rows[0]), audit_rows)
    manifest = {
        "schema": "biohub_cell_lumen_temporal_motion_hypotheses_v1",
        "sample": args.sample_name,
        "config": str(args.config.resolve()),
        "resolved_config_chain": [str(path) for path in config_sources],
        "settings": asdict(settings),
        "frame_interval": [args.first_frame, args.last_frame],
        "peak_audit": str(peak_audit),
        "base_final_root": str(base_root),
        "anchor_final_root": str(anchor_root),
        "shadow_root": str(shadow_root),
        "source_files_sha256": sha256_files(source_files),
        "candidate_files_sha256": sha256_files(output_files),
        "base_candidate_count": base_count,
        "selected_temporal_motion_hypotheses": selected_count,
        "total_candidate_count": base_count + selected_count,
        "selected_by_frame": selected_counts,
        "filter_counts": filter_counts,
        "candidate_root": str(candidate_root),
        "motion_audit_csv": str(output / "temporal_motion_audit.csv"),
        "ground_truth_used_for_inference": False,
        "legacy_outputs_modified": False,
        "important_limitation": (
            "Motion-consistent peaks remain hypotheses; graph optimization must "
            "select final competition nodes."
        ),
        "status": "PASS",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "biohub_temporal_motion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--peak-audit", type=Path, required=True)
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
