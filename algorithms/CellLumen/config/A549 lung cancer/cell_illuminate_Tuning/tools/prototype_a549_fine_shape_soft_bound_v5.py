#!/usr/bin/env python3
"""Shrinkable ellipsoid FineShape V5 prototype for A549 visual review.

V4 proved that a TIFF-derived membrane contour can move inside the automatic
Cell Lumen ellipsoid, but it also showed that a weak connected contour can
swallow distant noise.  This opt-in V5 keeps both useful facts without making
the old ellipsoid a mandatory filled body:

1. V4 reconstructs an irregular evidence body from the measured TIFF slices.
2. The automatic Cell Lumen ellipsoid is rebuilt only as an upper-bound mask.
3. The final body is the intersection of those two independent masks.
4. V2 spacing-aware geodesic growth is restarted from the clipped body so
   exterior protrusions remain possible and are not clipped by the ellipsoid.

The V1 through V4 scripts remain unchanged.  The experimental switch is false
unless ``--shrinkable-ellipsoid-enabled`` is explicitly supplied.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import prototype_a549_fine_shape_v2 as core
import prototype_a549_fine_shape_center_only_v4 as center_only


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
    parser.add_argument("--cross-z-min-correlation", type=float, default=0.40)
    parser.add_argument("--cross-z-min-axial-profile-fraction", type=float, default=0.35)
    parser.add_argument("--cross-z-max-centroid-shift", type=float, default=0.50)
    parser.add_argument("--cross-z-min-area-ratio", type=float, default=0.33)
    parser.add_argument("--cross-z-max-area-ratio", type=float, default=3.0)

    # These V4 parameters control the independent TIFF evidence proposal.  The
    # proposal is saved before clipping so every V5 decision remains auditable.
    parser.add_argument("--center-body-close-radius-pixels", type=int, default=2)
    parser.add_argument("--center-body-min-slice-area", type=int, default=20)
    parser.add_argument("--center-body-seed-tolerance-pixels", type=float, default=20.0)
    parser.add_argument("--center-body-propagation-dilation-pixels", type=int, default=3)
    parser.add_argument("--center-body-min-overlap", type=float, default=0.12)
    parser.add_argument("--center-body-min-area-ratio", type=float, default=0.15)
    parser.add_argument("--center-body-max-area-ratio", type=float, default=4.0)
    parser.add_argument("--center-body-min-axial-evidence-fraction", type=float, default=0.30)

    # This new path must never activate merely because a script was discovered.
    # The scale is relative to the automatic per-frame radii, never a manual or
    # dataset-fixed radius.  A value of one uses the exact automatic ellipsoid.
    parser.add_argument(
        "--shrinkable-ellipsoid-enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument("--upper-bound-scale", type=float, default=1.0)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    center_only.validate_args(args)
    if not args.shrinkable_ellipsoid_enabled:
        raise ValueError(
            "V5 is default-off; pass --shrinkable-ellipsoid-enabled explicitly"
        )
    if not np.isfinite(args.upper_bound_scale) or args.upper_bound_scale <= 0.0:
        raise ValueError("upper_bound_scale must be a finite positive number")


def build_masks(
    raw: np.ndarray,
    cell: dict[str, float],
    contrast: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, float | int]]]:
    """Return evidence, upper bound, clipped body, axial evidence and metrics."""

    evidence_body, axial_evidence, source_metrics = center_only.center_only_body(
        contrast,
        low,
        high,
        center_x=cell["x"],
        center_y=cell["y"],
        center_z=cell["z"],
        close_radius=args.center_body_close_radius_pixels,
        min_slice_area=args.center_body_min_slice_area,
        seed_tolerance=args.center_body_seed_tolerance_pixels,
        propagation_dilation=args.center_body_propagation_dilation_pixels,
        min_overlap=args.center_body_min_overlap,
        min_area_ratio=args.center_body_min_area_ratio,
        max_area_ratio=args.center_body_max_area_ratio,
        min_axial_evidence_fraction=args.center_body_min_axial_evidence_fraction,
        min_lateral_support_voxels=args.min_lateral_support_voxels,
        local_density_radius=args.local_density_radius,
    )

    # Copy the automatic cell record before scaling.  This keeps the source CSV
    # immutable and makes it explicit that the ellipsoid is only an upper bound.
    bounded_cell = dict(cell)
    for key in ("majorRadius", "bRadius", "minorRadius"):
        bounded_cell[key] *= float(args.upper_bound_scale)
    upper_bound, _ = core.automatic_body(raw.shape, bounded_cell, args.z_scale)
    body = evidence_body & upper_bound
    if not np.any(body):
        raise RuntimeError(
            "V5 evidence and automatic upper bound do not overlap; no body remains"
        )

    metrics_by_z = {int(row["z"]): row for row in source_metrics}
    metrics: list[dict[str, float | int]] = []
    for z_index in sorted(metrics_by_z):
        source = metrics_by_z[z_index]
        evidence_area = int(np.count_nonzero(evidence_body[z_index]))
        upper_bound_area = int(np.count_nonzero(upper_bound[z_index]))
        clipped_area = int(np.count_nonzero(body[z_index]))
        metrics.append({
            **source,
            "evidence_area": evidence_area,
            "upper_bound_area": upper_bound_area,
            "clipped_area": clipped_area,
            "evidence_retained_fraction": (
                clipped_area / max(evidence_area, 1)
            ),
        })
    return evidence_body, upper_bound, body, axial_evidence, metrics


def main() -> None:
    args = parse_args()
    validate_args(args)
    raw = core.read_tiff(args.raw)
    cell = core.read_cell(args.cell_csv)
    contrast = core.local_contrast(raw, args.signal_sigma, args.background_sigma)
    positive = contrast[contrast > 0.0]
    if positive.size == 0:
        raise RuntimeError("Local contrast volume has no positive values")
    high_threshold = float(np.percentile(positive, args.high_percentile))
    low_threshold = float(np.percentile(positive, args.low_percentile))
    high = contrast >= high_threshold
    low = contrast >= low_threshold

    evidence_body, upper_bound, body, body_axial_evidence, body_slice_metrics = build_masks(
        raw,
        cell,
        contrast,
        low,
        high,
        args,
    )

    # Recompute all V2 growth inputs from the clipped body.  Reusing distances
    # or anchors from the larger evidence proposal would allow rejected noise to
    # seed a protrusion and would silently defeat the upper-bound intersection.
    distance_from_body = center_only.lateral_distance_from_body(body)
    axial_profile = core.normalized_axial_profile(contrast, body)
    local_low_counts = core.box_counts(low, args.local_density_radius)
    local_high_counts = core.box_counts(high, args.local_density_radius)
    local_high_fraction = local_high_counts / np.maximum(local_low_counts, 1.0)
    strong = high | (
        (local_high_counts >= args.strong_local_min_high_voxels)
        & (local_high_fraction >= args.strong_local_min_high_fraction)
    )
    outside_support = low & ~body
    candidate = outside_support & (
        (local_low_counts >= args.min_lateral_support_voxels) | strong
    )
    anchor = candidate & (distance_from_body <= args.anchor_distance) & strong

    if args.connectivity_mode == "slice2d":
        cross_z_allowed = np.zeros(
            (max(raw.shape[0] - 1, 0), raw.shape[1], raw.shape[2]),
            dtype=bool,
        )
        cross_z_stats: dict[str, float | int] = {
            "candidate_cross_z_edges": 0,
            "accepted_cross_z_edges": 0,
        }
    else:
        cross_z_allowed, cross_z_stats = core.build_cross_z_evidence(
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

    reached, best_weak, predecessor = core.grow_evidence_paths(
        candidate,
        strong,
        anchor,
        cross_z_allowed,
        voxel_size_z=args.voxel_size_z,
        voxel_size_y=args.voxel_size_y,
        voxel_size_x=args.voxel_size_x,
        max_weak_distance=args.max_weak_distance,
    )
    protrusion, branch_labels, branch_metrics = core.label_and_filter_branches(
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
        scaled = np.clip(
            best_weak[finite] / max(args.max_weak_distance, 1.0e-6),
            0.0,
            1.0,
        )
        growth_cost[finite] = 1 + np.round(scaled * 65534.0).astype(np.uint16)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # These three masks expose the full V5 decision instead of hiding clipping
    # inside a single output.  They are essential for future generalization.
    core.write_tiff(
        args.output_dir / "body_evidence_mask.tif",
        evidence_body.astype(np.uint8) * 255,
    )
    core.write_tiff(
        args.output_dir / "body_upper_bound_mask.tif",
        upper_bound.astype(np.uint8) * 255,
    )
    core.write_tiff(args.output_dir / "body_mask.tif", body.astype(np.uint8) * 255)
    core.write_tiff(
        args.output_dir / "protrusion_mask.tif",
        protrusion.astype(np.uint8) * 255,
    )
    core.write_tiff(args.output_dir / "union_mask.tif", union.astype(np.uint8) * 255)
    core.write_tiff(
        args.output_dir / "rejected_high_mask.tif",
        rejected_high.astype(np.uint8) * 255,
    )
    core.write_tiff(
        args.output_dir / "local_contrast.tif",
        np.round(contrast * 65535.0).astype(np.uint16),
    )
    core.write_tiff(args.output_dir / "branch_labels.tif", branch_labels)
    core.write_tiff(args.output_dir / "growth_cost.tif", growth_cost)
    core.write_tiff(args.output_dir / "growth_predecessor.tif", predecessor)
    core.write_tiff(args.output_dir / "rejected_reason.tif", rejected_reason)

    fields = list(branch_metrics[0].keys()) if branch_metrics else ["branch"]
    for filename in ("branch_metrics.csv", "component_metrics.csv"):
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(branch_metrics)
    with (args.output_dir / "body_slice_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(body_slice_metrics[0].keys()))
        writer.writeheader()
        writer.writerows(body_slice_metrics)

    evidence_z = np.argwhere(evidence_body)[:, 0]
    body_z = np.argwhere(body)[:, 0]
    protrusion_z = (
        np.argwhere(protrusion)[:, 0]
        if np.any(protrusion)
        else np.asarray([], dtype=int)
    )
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "value"])
        values = (
            ("algorithm", "shrinkable_ellipsoid_soft_bound_v5"),
            ("source", args.raw),
            ("shrinkable_ellipsoid_enabled", int(args.shrinkable_ellipsoid_enabled)),
            ("upper_bound_scale", args.upper_bound_scale),
            ("center_x", cell["x"]),
            ("center_y", cell["y"]),
            ("center_z", cell["z"]),
            ("high_threshold", high_threshold),
            ("low_threshold", low_threshold),
            ("evidence_body_voxels", int(evidence_body.sum())),
            ("evidence_body_z_min", int(evidence_z.min())),
            ("evidence_body_z_max", int(evidence_z.max())),
            ("upper_bound_voxels", int(upper_bound.sum())),
            ("body_voxels", int(body.sum())),
            ("body_retained_evidence_fraction", int(body.sum()) / max(int(evidence_body.sum()), 1)),
            ("body_z_min", int(body_z.min())),
            ("body_z_max", int(body_z.max())),
            ("protrusion_voxels", int(protrusion.sum())),
            ("protrusion_z_min", int(protrusion_z.min()) if protrusion_z.size else -1),
            ("protrusion_z_max", int(protrusion_z.max()) if protrusion_z.size else -1),
            ("union_voxels", int(union.sum())),
            ("candidate_cross_z_edges", cross_z_stats["candidate_cross_z_edges"]),
            ("accepted_cross_z_edges", cross_z_stats["accepted_cross_z_edges"]),
        )
        writer.writerows(values)
    with (args.output_dir / "axial_profile.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "z",
            "normalized_body_contour_evidence",
            "normalized_clipped_body_footprint_contrast",
        ])
        for z_index in range(raw.shape[0]):
            writer.writerow([
                z_index,
                float(body_axial_evidence[z_index]),
                float(axial_profile[z_index]),
            ])

    print("FineShape shrinkable ellipsoid V5 completed", flush=True)
    print(
        "Body rule: V4 TIFF evidence INTERSECT automatic ellipsoid upper bound; "
        "the ellipsoid is not a mandatory filled body",
        flush=True,
    )
    print(
        f"Thresholds: high={high_threshold:.6f}, low={low_threshold:.6f}; "
        f"upper bound scale={args.upper_bound_scale:g}",
        flush=True,
    )
    print(
        "3D voxels: "
        f"evidence={int(evidence_body.sum())}, clipped body={int(body.sum())}, "
        f"protrusions={int(protrusion.sum())}, union={int(union.sum())}",
        flush=True,
    )
    print(f"FineShape output: {args.output_dir / 'union_mask.tif'}", flush=True)


if __name__ == "__main__":
    main()
