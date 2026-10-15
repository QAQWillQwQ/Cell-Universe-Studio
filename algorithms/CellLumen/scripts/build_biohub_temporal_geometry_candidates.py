#!/usr/bin/env python3
"""Recover Biohub detector dropouts with symmetric tracklet geometry.

This opt-in postprocessor predicts a missing center from either a two-sided
midpoint or a three-frame one-sided constant-velocity tracklet. Predictions
must be novel relative to the input candidate pool and remain close to Cell
Lumen foreground in the target frame. GEFF annotations are never accepted as
input; they belong only in the separate downstream evaluator.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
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
    midpoint_enabled: bool = True
    one_sided_extrapolation_enabled: bool = True
    midpoint_neighbors: int = 5
    tracklet_neighbors: int = 3
    max_motion_per_frame_um: float = 10.0
    max_motion_residual_um: float = 2.0
    prediction_novelty_radius_um: float = 4.0
    maximum_prediction_to_foreground_um: float = 7.0
    project_near_boundary_predictions: bool = False
    maximum_boundary_projection_um: float = 0.0
    output_dedup_radius_um: float = 2.0
    default_radius_voxels: float = 8.0


@dataclass(frozen=True)
class Proposal:
    proposal_id: int
    frame: int
    kind: str
    physical_zyx: np.ndarray
    motion_residual_um: float
    support_residual_sum_um: float
    speed_um_per_frame: float

    @property
    def zyx(self) -> np.ndarray:
        return self.physical_zyx / VOXEL_SCALE_ZYX_UM


def load_settings(config: Path) -> tuple[Settings, list[Path]]:
    resolved, sources = resolve_config(config)
    section = resolved.get("biohub_temporal_geometry_rescue", {})
    if not isinstance(section, dict):
        raise TypeError("biohub_temporal_geometry_rescue must be a YAML mapping")
    defaults = asdict(Settings())
    unknown = sorted(set(section) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown temporal-geometry settings: {', '.join(unknown)}")
    defaults.update(section)
    settings = Settings(**defaults)
    if not settings.enabled:
        raise RuntimeError(
            "Temporal-geometry rescue is disabled. Use a sample-specific Biohub YAML."
        )
    if settings.midpoint_neighbors < 1 or settings.tracklet_neighbors < 1:
        raise ValueError("Temporal neighbor counts must be positive")
    if settings.max_motion_per_frame_um <= 0.0:
        raise ValueError("max_motion_per_frame_um must be positive")
    if settings.max_motion_residual_um < 0.0:
        raise ValueError("max_motion_residual_um cannot be negative")
    if settings.prediction_novelty_radius_um < 0.0:
        raise ValueError("prediction_novelty_radius_um cannot be negative")
    if settings.maximum_prediction_to_foreground_um < 0.0:
        raise ValueError("maximum_prediction_to_foreground_um cannot be negative")
    if settings.maximum_boundary_projection_um < 0.0:
        raise ValueError("maximum_boundary_projection_um cannot be negative")
    if settings.output_dedup_radius_um <= 0.0:
        raise ValueError("output_dedup_radius_um must be positive")
    if not settings.midpoint_enabled and not settings.one_sided_extrapolation_enabled:
        raise ValueError("At least one temporal geometry mode must be enabled")
    return settings, sources


def physical_points(cells: Sequence[Cell]) -> np.ndarray:
    return np.asarray(
        [cell.physical_zyx for cell in cells], dtype=np.float64
    ).reshape((-1, 3))


def midpoint_proposals(
    frame: int,
    points: dict[int, np.ndarray],
    trees: dict[int, cKDTree],
    settings: Settings,
    next_id: int,
) -> tuple[list[Proposal], int]:
    left = points[frame - 1]
    right = points[frame + 1]
    count = min(settings.midpoint_neighbors, len(right))
    _, indices = trees[frame + 1].query(left, k=count)
    indices = np.asarray(indices, dtype=np.int64).reshape((len(left), count))
    left_repeated = np.repeat(left, count, axis=0)
    right_selected = right[indices.reshape(-1)]
    velocity = (right_selected - left_repeated) / 2.0
    predictions = (left_repeated + right_selected) / 2.0
    left_residual = trees[frame - 2].query(left_repeated - velocity, k=1)[0]
    right_residual = trees[frame + 2].query(right_selected + velocity, k=1)[0]
    speeds = np.linalg.norm(velocity, axis=1)
    proposals: list[Proposal] = []
    for prediction, left_error, right_error, speed in zip(
        predictions, left_residual, right_residual, speeds
    ):
        proposals.append(
            Proposal(
                proposal_id=next_id,
                frame=frame,
                kind="midpoint",
                physical_zyx=prediction,
                motion_residual_um=max(float(left_error), float(right_error)),
                support_residual_sum_um=float(left_error + right_error),
                speed_um_per_frame=float(speed),
            )
        )
        next_id += 1
    return proposals, next_id


def one_sided_proposals(
    frame: int,
    direction: int,
    points: dict[int, np.ndarray],
    trees: dict[int, cKDTree],
    settings: Settings,
    next_id: int,
) -> tuple[list[Proposal], int]:
    endpoint_frame = frame - direction
    middle_frame = frame - 2 * direction
    support_frame = frame - 3 * direction
    endpoints = points[endpoint_frame]
    middle = points[middle_frame]
    count = min(settings.tracklet_neighbors, len(middle))
    _, indices = trees[middle_frame].query(endpoints, k=count)
    indices = np.asarray(indices, dtype=np.int64).reshape((len(endpoints), count))
    endpoint_repeated = np.repeat(endpoints, count, axis=0)
    middle_selected = middle[indices.reshape(-1)]
    # endpoint-middle always points from the older support toward the target
    # for a past tracklet and from the future support back toward the target
    # for a future tracklet. Keeping this expression symmetric is important:
    # only the frame indices, not the vector arithmetic, change by direction.
    velocity = endpoint_repeated - middle_selected
    predictions = endpoint_repeated + velocity
    expected_support = middle_selected - velocity
    residuals = trees[support_frame].query(expected_support, k=1)[0]
    speeds = np.linalg.norm(velocity, axis=1)
    kind = "forward" if direction == 1 else "backward"
    proposals: list[Proposal] = []
    for prediction, residual, speed in zip(predictions, residuals, speeds):
        proposals.append(
            Proposal(
                proposal_id=next_id,
                frame=frame,
                kind=kind,
                physical_zyx=prediction,
                motion_residual_um=float(residual),
                support_residual_sum_um=float(residual),
                speed_um_per_frame=float(speed),
            )
        )
        next_id += 1
    return proposals, next_id


def spatial_nms(
    proposals: Sequence[Proposal], radius_um: float
) -> tuple[list[Proposal], set[int]]:
    accepted: list[Proposal] = []
    rejected: set[int] = set()
    bins: dict[tuple[int, int, int], list[int]] = {}
    for proposal in sorted(
        proposals,
        key=lambda item: (
            item.motion_residual_um,
            item.support_residual_sum_um,
            item.speed_um_per_frame,
            item.kind,
            item.proposal_id,
        ),
    ):
        key = tuple(np.floor(proposal.physical_zyx / radius_um).astype(int))
        duplicate = False
        for offset in itertools.product((-1, 0, 1), repeat=3):
            neighbor_key = tuple(key[axis] + offset[axis] for axis in range(3))
            for accepted_index in bins.get(neighbor_key, []):
                if (
                    np.linalg.norm(
                        accepted[accepted_index].physical_zyx - proposal.physical_zyx
                    )
                    <= radius_um
                ):
                    duplicate = True
                    break
            if duplicate:
                break
        if duplicate:
            rejected.add(proposal.proposal_id)
            continue
        bins.setdefault(key, []).append(len(accepted))
        accepted.append(proposal)
    return accepted, rejected


def build(args: argparse.Namespace) -> dict[str, object]:
    settings, config_sources = load_settings(args.config)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    base_root = args.base_final_root.resolve()
    shadow_root = args.shadow_root.resolve()
    output.mkdir(parents=True, exist_ok=True)

    cells: dict[int, list[Cell]] = {}
    points: dict[int, np.ndarray] = {}
    trees: dict[int, cKDTree] = {}
    source_files: list[Path] = [*config_sources, Path(__file__).resolve()]
    for frame in range(args.first_frame, args.last_frame + 1):
        base_path = base_root / f"t{frame:03d}.csv"
        foreground_path = shadow_root / f"t{frame:03d}" / "foreground.tif"
        if not base_path.is_file() or not foreground_path.is_file():
            raise FileNotFoundError(f"Missing temporal-geometry input for t{frame:03d}")
        cells[frame] = read_final(base_path, frame)
        if not cells[frame]:
            raise RuntimeError(f"No base candidates are available for t{frame:03d}")
        points[frame] = physical_points(cells[frame])
        trees[frame] = cKDTree(points[frame])
        source_files.extend((base_path, foreground_path))

    audit_fields = [
        "frame",
        "proposal_id",
        "kind",
        "z",
        "y",
        "x",
        "motion_residual_um",
        "support_residual_sum_um",
        "speed_um_per_frame",
        "nearest_base_um",
        "foreground_distance_um",
        "boundary_projection_um",
        "selected",
        "decision",
    ]
    audit_path = output / "temporal_geometry_audit.csv"
    audit_temporary = audit_path.with_suffix(".csv.tmp")
    filter_counts: Counter[str] = Counter()
    selected_by_frame: dict[str, int] = {}
    selected_by_kind: Counter[str] = Counter()
    output_files: list[Path] = []
    base_count = 0
    selected_count = 0
    next_id = 1
    candidate_root = output / args.sample_name / "temporal_geometry_candidate_cells"

    with audit_temporary.open("w", newline="") as audit_handle:
        audit_writer = csv.DictWriter(audit_handle, fieldnames=audit_fields)
        audit_writer.writeheader()
        for frame in range(args.first_frame, args.last_frame + 1):
            proposals: list[Proposal] = []
            if (
                settings.midpoint_enabled
                and frame - 2 >= args.first_frame
                and frame + 2 <= args.last_frame
            ):
                generated, next_id = midpoint_proposals(
                    frame, points, trees, settings, next_id
                )
                proposals.extend(generated)
            if settings.one_sided_extrapolation_enabled:
                if frame - 3 >= args.first_frame:
                    generated, next_id = one_sided_proposals(
                        frame, 1, points, trees, settings, next_id
                    )
                    proposals.extend(generated)
                if frame + 3 <= args.last_frame:
                    generated, next_id = one_sided_proposals(
                        frame, -1, points, trees, settings, next_id
                    )
                    proposals.extend(generated)

            foreground = np.asarray(
                tifffile.imread(shadow_root / f"t{frame:03d}" / "foreground.tif")
            ) > 0
            foreground_distance = ndimage.distance_transform_edt(
                ~foreground, sampling=VOXEL_SCALE_ZYX_UM
            )
            shape = np.asarray(foreground.shape, dtype=np.int64)
            eligible: list[Proposal] = []
            audit_data: dict[int, tuple[Proposal, float, float, float, str]] = {}
            for proposal in proposals:
                effective = proposal
                voxel = proposal.zyx
                decision = "eligible"
                foreground_gap = math.inf
                boundary_projection = 0.0
                if proposal.speed_um_per_frame > settings.max_motion_per_frame_um:
                    decision = "motion_speed"
                elif proposal.motion_residual_um > settings.max_motion_residual_um:
                    decision = "motion_residual"
                else:
                    if np.any(voxel < 0.0) or np.any(voxel > shape - 1):
                        clipped = np.clip(voxel, 0.0, shape - 1)
                        boundary_projection = float(
                            np.linalg.norm(
                                (clipped - voxel) * VOXEL_SCALE_ZYX_UM
                            )
                        )
                        if (
                            settings.project_near_boundary_predictions
                            and boundary_projection
                            <= settings.maximum_boundary_projection_um
                        ):
                            effective = replace(
                                proposal,
                                physical_zyx=clipped * VOXEL_SCALE_ZYX_UM,
                            )
                            voxel = clipped
                        else:
                            decision = "out_of_bounds"
                    nearest_base = float(
                        trees[frame].query(effective.physical_zyx, k=1)[0]
                    )
                    if (
                        decision == "eligible"
                        and nearest_base <= settings.prediction_novelty_radius_um
                    ):
                        decision = "represented_by_base"
                    elif decision == "eligible":
                        index = np.rint(voxel).astype(np.int64)
                        foreground_gap = float(foreground_distance[tuple(index)])
                        if (
                            foreground_gap
                            > settings.maximum_prediction_to_foreground_um
                        ):
                            decision = "foreground_distance"
                if decision in ("motion_speed", "motion_residual"):
                    nearest_base = float(
                        trees[frame].query(effective.physical_zyx, k=1)[0]
                    )
                if decision == "eligible":
                    eligible.append(effective)
                audit_data[proposal.proposal_id] = (
                    effective,
                    nearest_base,
                    foreground_gap,
                    boundary_projection,
                    decision,
                )

            accepted, nms_rejected = spatial_nms(
                eligible, settings.output_dedup_radius_um
            )
            accepted_ids = {proposal.proposal_id for proposal in accepted}
            for proposal in proposals:
                effective, nearest_base, foreground_gap, boundary_projection, decision = audit_data[
                    proposal.proposal_id
                ]
                if proposal.proposal_id in nms_rejected:
                    decision = "output_dedup"
                elif proposal.proposal_id in accepted_ids:
                    decision = "selected"
                filter_counts[decision] += 1
                z, y, x = effective.zyx
                audit_writer.writerow(
                    {
                        "frame": frame,
                        "proposal_id": proposal.proposal_id,
                        "kind": proposal.kind,
                        "z": z,
                        "y": y,
                        "x": x,
                        "motion_residual_um": proposal.motion_residual_um,
                        "support_residual_sum_um": proposal.support_residual_sum_um,
                        "speed_um_per_frame": proposal.speed_um_per_frame,
                        "nearest_base_um": nearest_base,
                        "foreground_distance_um": foreground_gap,
                        "boundary_projection_um": boundary_projection,
                        "selected": int(decision == "selected"),
                        "decision": decision,
                    }
                )

            source = base_root / f"t{frame:03d}.csv"
            with source.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            base_count += len(rows)
            selected_by_frame[str(frame)] = len(accepted)
            for ordinal, proposal in enumerate(accepted, start=1):
                selected_count += 1
                selected_by_kind[proposal.kind] += 1
                _, nearest_index = trees[frame].query(proposal.physical_zyx, k=1)
                nearest = cells[frame][int(nearest_index)]
                z, y, x = proposal.zyx
                rows.append(
                    {
                        "file": f"t{frame:03d}.tif",
                        "name": f"t{frame:03d}_temporal_geometry_{ordinal:04d}",
                        "x": f"{x:.9g}",
                        "y": f"{y:.9g}",
                        "z": f"{z:.9g}",
                        "majorRadius": f"{nearest.major_radius:.9g}",
                        "bRadius": f"{nearest.b_radius:.9g}",
                        "minorRadius": f"{nearest.minor_radius:.9g}",
                    }
                )
            destination = candidate_root / f"t{frame:03d}.csv"
            write_csv(destination, FINAL_FIELDS, rows)
            output_files.append(destination)
    audit_temporary.replace(audit_path)

    manifest = {
        "schema": "biohub_cell_lumen_temporal_geometry_hypotheses_v1",
        "sample": args.sample_name,
        "config": str(args.config.resolve()),
        "resolved_config_chain": [str(path) for path in config_sources],
        "settings": asdict(settings),
        "frame_interval": [args.first_frame, args.last_frame],
        "base_final_root": str(base_root),
        "shadow_root": str(shadow_root),
        "source_files_sha256": sha256_files(source_files),
        "candidate_files_sha256": sha256_files(output_files),
        "base_candidate_count": base_count,
        "selected_temporal_geometry_hypotheses": selected_count,
        "total_candidate_count": base_count + selected_count,
        "selected_by_frame": selected_by_frame,
        "selected_by_kind": dict(selected_by_kind),
        "filter_counts": dict(filter_counts),
        "candidate_root": str(candidate_root),
        "temporal_geometry_audit_csv": str(audit_path),
        "ground_truth_used_for_inference": False,
        "legacy_outputs_modified": False,
        "important_limitation": (
            "Temporal geometry outputs are high-recall hypotheses; graph selection "
            "must choose final competition nodes."
        ),
        "status": "PASS",
    }
    (output / "biohub_temporal_geometry_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--shadow-root", type=Path, required=True)
    parser.add_argument("--base-final-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-name", required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=99)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.first_frame < 0 or args.last_frame < args.first_frame:
        raise ValueError("Invalid frame interval")
    print(json.dumps(build(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
