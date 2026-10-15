#!/usr/bin/env python3
"""Center-only irregular FineShape body reconstruction for visual review.

This opt-in prototype intentionally ignores every radius stored in the Cell
Lumen CSV.  The CSV center identifies which image object belongs to the cell;
the TIFF decides the boundary.  A closed bright membrane is allowed to enclose
a dim center, and every Z slice is selected by overlap with its neighboring
slice rather than by an ellipsoid equation.

The frozen V1, V2, and V3 paths remain unchanged.  This script reuses only the
generic local-contrast and spacing-aware protrusion helpers from V2.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

import prototype_a549_fine_shape_v2 as core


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
    # Kept for command compatibility with the shared Studio process builder.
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

    # These tolerances describe local optical continuity, not a cell radius.
    parser.add_argument("--center-body-close-radius-pixels", type=int, default=2)
    parser.add_argument("--center-body-min-slice-area", type=int, default=20)
    parser.add_argument("--center-body-seed-tolerance-pixels", type=float, default=20.0)
    parser.add_argument("--center-body-propagation-dilation-pixels", type=int, default=3)
    parser.add_argument("--center-body-min-overlap", type=float, default=0.12)
    parser.add_argument("--center-body-min-area-ratio", type=float, default=0.15)
    parser.add_argument("--center-body-max-area-ratio", type=float, default=4.0)
    parser.add_argument("--center-body-min-axial-evidence-fraction", type=float, default=0.30)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    core.validate_args(args)
    if args.center_body_close_radius_pixels < 0:
        raise ValueError("center_body_close_radius_pixels must be nonnegative")
    if args.center_body_min_slice_area < 1:
        raise ValueError("center_body_min_slice_area must be positive")
    if args.center_body_seed_tolerance_pixels < 0.0:
        raise ValueError("center_body_seed_tolerance_pixels must be nonnegative")
    if not 0.0 <= args.center_body_min_overlap <= 1.0:
        raise ValueError("center_body_min_overlap must be between zero and one")
    if not 0.0 < args.center_body_min_area_ratio <= args.center_body_max_area_ratio:
        raise ValueError("center-only area ratio limits are invalid")
    if not 0.0 <= args.center_body_min_axial_evidence_fraction <= 1.0:
        raise ValueError("center_body_min_axial_evidence_fraction must be between zero and one")


def _slice_regions(
    support: np.ndarray,
    contrast: np.ndarray,
    *,
    close_radius: int,
    min_area: int,
) -> list[dict[str, object]]:
    """Return filled irregular contours supported by one measured XY slice."""

    binary = support.astype(np.uint8) * 255
    radius = max(0, int(close_radius))
    if radius:
        kernel_size = radius * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        # Closing repairs only submicron membrane gaps.  It does not impose a
        # circular outline and therefore preserves real inward concavities.
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    rows, cols = binary.shape
    regions: list[dict[str, object]] = []
    contours = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )[0]
    for contour in contours:
        contour_area = float(cv2.contourArea(contour))
        if contour_area < float(min_area):
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if x <= 0 or y <= 0 or x + width >= cols or y + height >= rows:
            # A center-selected cell touching the volume boundary is ambiguous.
            # Rejecting it is safer than filling a frame-wide noise contour.
            continue
        region_u8 = np.zeros(binary.shape, dtype=np.uint8)
        cv2.drawContours(region_u8, [contour], -1, 1, thickness=-1)
        region = region_u8.astype(bool)
        area = int(np.count_nonzero(region))
        evidence = float(np.sum(contrast[region]) / max(np.sqrt(area), 1.0))
        regions.append({
            "mask": region,
            "contour": contour,
            "area": area,
            "evidence": evidence,
        })
    return regions


def _select_center_region(
    regions: list[dict[str, object]],
    center_x: float,
    center_y: float,
    tolerance: float,
) -> dict[str, object] | None:
    """Select a membrane that encloses the center, even if the center is dim."""

    ranked: list[tuple[tuple[float, ...], dict[str, object]]] = []
    for region in regions:
        contour = np.asarray(region["contour"])
        signed_distance = float(
            cv2.pointPolygonTest(contour, (center_x, center_y), True)
        )
        contains_center = signed_distance >= 0.0
        if not contains_center and -signed_distance > tolerance:
            continue
        ranked.append((
            (
                1.0 if contains_center else 0.0,
                float(region["evidence"]),
                signed_distance,
                float(region["area"]),
            ),
            region,
        ))
    return max(ranked, key=lambda item: item[0])[1] if ranked else None


def center_only_body(
    contrast: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    *,
    center_x: float,
    center_y: float,
    center_z: float,
    close_radius: int,
    min_slice_area: int,
    seed_tolerance: float,
    propagation_dilation: int,
    min_overlap: float,
    min_area_ratio: float,
    max_area_ratio: float,
    min_axial_evidence_fraction: float,
    min_lateral_support_voxels: int,
    local_density_radius: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int]]]:
    """Build an irregular 3D body using only center identity and TIFF evidence."""

    local_low_counts = core.box_counts(low, local_density_radius)
    supported = low & (
        (local_low_counts >= max(1, int(min_lateral_support_voxels))) | high
    )
    regions_by_z = [
        _slice_regions(
            supported[z_index],
            contrast[z_index],
            close_radius=close_radius,
            min_area=min_slice_area,
        )
        for z_index in range(contrast.shape[0])
    ]

    seed_z = int(np.clip(round(center_z), 0, contrast.shape[0] - 1))
    selected: dict[int, dict[str, object]] = {}
    seed = _select_center_region(
        regions_by_z[seed_z],
        center_x,
        center_y,
        seed_tolerance,
    )
    if seed is None:
        raise RuntimeError(
            "Center-only body could not find a supported membrane around the detected center slice"
        )
    selected[seed_z] = seed

    dilation_radius = max(0, int(propagation_dilation))
    dilation_size = dilation_radius * 2 + 1
    dilation_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (dilation_size, dilation_size),
    )
    for direction in (-1, 1):
        previous_z = seed_z
        z_index = seed_z + direction
        while 0 <= z_index < contrast.shape[0]:
            previous = np.asarray(selected[previous_z]["mask"], dtype=bool)
            previous_area = int(np.count_nonzero(previous))
            dilated = cv2.dilate(
                previous.astype(np.uint8),
                dilation_kernel,
            ).astype(bool)
            candidates: list[tuple[tuple[float, ...], dict[str, object]]] = []
            for region in regions_by_z[z_index]:
                mask = np.asarray(region["mask"], dtype=bool)
                area = int(region["area"])
                area_ratio = area / max(previous_area, 1)
                if not min_area_ratio <= area_ratio <= max_area_ratio:
                    continue
                overlap = int(np.count_nonzero(mask & dilated))
                overlap_fraction = overlap / max(1, min(area, previous_area))
                if overlap_fraction < min_overlap:
                    continue
                signed_center_distance = float(
                    cv2.pointPolygonTest(
                        np.asarray(region["contour"]),
                        (center_x, center_y),
                        True,
                    )
                )
                candidates.append((
                    (
                        overlap_fraction,
                        1.0 if signed_center_distance >= 0.0 else 0.0,
                        float(region["evidence"]),
                    ),
                    region,
                ))
            if not candidates:
                break
            selected[z_index] = max(candidates, key=lambda item: item[0])[1]
            previous_z = z_index
            z_index += direction

    evidence = np.zeros(contrast.shape[0], dtype=np.float32)
    for z_index, region in selected.items():
        evidence[z_index] = float(region["evidence"])
    evidence_peak = float(np.max(evidence))
    evidence_limit = evidence_peak * float(min_axial_evidence_fraction)

    # Keep the evidence-supported run containing the detected Z center.  This
    # rejects weak PSF tails without using minorRadius or a fixed Z crop.
    retained = np.zeros(contrast.shape[0], dtype=bool)
    if evidence[seed_z] >= evidence_limit:
        retained[seed_z] = True
        for direction in (-1, 1):
            z_index = seed_z + direction
            while 0 <= z_index < contrast.shape[0] and evidence[z_index] >= evidence_limit:
                retained[z_index] = True
                z_index += direction

    body = np.zeros(contrast.shape, dtype=bool)
    metrics: list[dict[str, float | int]] = []
    for z_index, region in selected.items():
        is_retained = bool(retained[z_index])
        if is_retained:
            body[z_index] = np.asarray(region["mask"], dtype=bool)
        metrics.append({
            "z": z_index,
            "area": int(region["area"]),
            "axial_evidence": float(region["evidence"]),
            "normalized_axial_evidence": (
                float(region["evidence"]) / max(evidence_peak, 1.0e-12)
            ),
            "retained": int(is_retained),
        })
    if not np.any(body):
        raise RuntimeError("Center-only axial evidence gate rejected every body slice")
    return body, evidence / max(evidence_peak, 1.0e-12), metrics


def lateral_distance_from_body(body: np.ndarray) -> np.ndarray:
    """Measure outside distance per XY slice without importing a fixed radius."""

    distance = np.full(body.shape, np.finfo(np.float32).max, dtype=np.float32)
    for z_index, body_slice in enumerate(body):
        if not np.any(body_slice):
            continue
        outside = (~body_slice).astype(np.uint8)
        distance[z_index] = cv2.distanceTransform(
            outside,
            cv2.DIST_L2,
            cv2.DIST_MASK_PRECISE,
        )
    return distance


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

    body, body_axial_evidence, body_slice_metrics = center_only_body(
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
    distance_from_body = lateral_distance_from_body(body)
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
    core.write_tiff(args.output_dir / "body_mask.tif", body.astype(np.uint8) * 255)
    core.write_tiff(args.output_dir / "protrusion_mask.tif", protrusion.astype(np.uint8) * 255)
    core.write_tiff(args.output_dir / "union_mask.tif", union.astype(np.uint8) * 255)
    core.write_tiff(args.output_dir / "rejected_high_mask.tif", rejected_high.astype(np.uint8) * 255)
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

    body_z = np.argwhere(body)[:, 0]
    protrusion_z = np.argwhere(protrusion)[:, 0] if np.any(protrusion) else np.asarray([], dtype=int)
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "value"])
        values = (
            ("algorithm", "center_only_slice_propagation_v4"),
            ("source", args.raw),
            ("csv_radius_fields_used", 0),
            ("center_x", cell["x"]),
            ("center_y", cell["y"]),
            ("center_z", cell["z"]),
            ("high_threshold", high_threshold),
            ("low_threshold", low_threshold),
            ("center_body_min_axial_evidence_fraction", args.center_body_min_axial_evidence_fraction),
            ("body_voxels", int(body.sum())),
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
        writer.writerow(["z", "normalized_body_contour_evidence", "normalized_body_footprint_contrast"])
        for z_index in range(raw.shape[0]):
            writer.writerow([
                z_index,
                float(body_axial_evidence[z_index]),
                float(axial_profile[z_index]),
            ])

    print("FineShape center-only irregular body v4 completed", flush=True)
    print(
        "CSV fields used: x, y, z only; majorRadius, bRadius, minorRadius ignored",
        flush=True,
    )
    print(
        f"Thresholds: high={high_threshold:.6f}, low={low_threshold:.6f}; "
        f"body axial evidence fraction={args.center_body_min_axial_evidence_fraction:g}",
        flush=True,
    )
    print(
        "3D voxels: "
        f"body={int(body.sum())}, protrusions={int(protrusion.sum())}, union={int(union.sum())}",
        flush=True,
    )
    print(f"FineShape output: {args.output_dir / 'union_mask.tif'}", flush=True)


if __name__ == "__main__":
    main()
