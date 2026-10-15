#!/usr/bin/env python3
"""Prototype body anchored A549 fine shape masks for visual review.

This script is deliberately separate from the production Cell Lumen path. It
uses the validated automatic ellipsoid only as a spatial anchor, then tests
whether lower contrast exterior voxels form a continuous, evidence supported
path back to that body. It never reads the manual shape CSV or changes the
existing detection CSV.
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def read_tiff(path: Path) -> np.ndarray:
    ok, pages = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
    if not ok or not pages:
        raise RuntimeError(f"Could not read TIFF stack: {path}")
    return np.stack(pages)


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
    return {key: float(row[key]) for key in
            ("x", "y", "z", "majorRadius", "bRadius", "minorRadius")}


def automatic_body(shape: tuple[int, int, int],
                   cell: dict[str, float],
                   z_scale: float) -> tuple[np.ndarray, np.ndarray]:
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    normalized_radius = np.sqrt(
        ((xx - cell["x"]) / cell["majorRadius"]) ** 2
        + ((yy - cell["y"]) / cell["bRadius"]) ** 2
        + (((zz - cell["z"]) * z_scale) / cell["minorRadius"]) ** 2
    )
    body = normalized_radius <= 1.0
    # This is a spacing aware radial approximation, not a manual size prior.
    # It is used only to rank how far a candidate lies outside the already
    # estimated body and avoids a SciPy dependency in the review prototype.
    minimum_radius = min(cell["majorRadius"], cell["bRadius"], cell["minorRadius"])
    approximate_distance = np.maximum(normalized_radius - 1.0, 0.0) * minimum_radius
    return body, approximate_distance


def local_contrast(raw: np.ndarray, signal_sigma: float, background_sigma: float) -> np.ndarray:
    result = []
    for raw_slice in raw.astype(np.float32):
        signal = cv2.GaussianBlur(raw_slice, (0, 0), signal_sigma, signal_sigma,
                                  borderType=cv2.BORDER_REPLICATE)
        background = cv2.GaussianBlur(raw_slice, (0, 0), background_sigma, background_sigma,
                                      borderType=cv2.BORDER_REPLICATE)
        result.append(np.maximum(signal - background, 0.0))
    contrast = np.stack(result)
    positive = contrast[contrast > 0.0]
    normalizer = float(np.percentile(positive, 99.5)) if positive.size else 1.0
    return np.clip(contrast / max(normalizer, 1.0e-6), 0.0, 1.0)


def component_linearity(coords: np.ndarray, z_scale: float) -> tuple[float, float]:
    if len(coords) < 3:
        return 1.0, 1.0
    physical = coords[:, [2, 1, 0]].astype(np.float64)
    physical[:, 2] *= z_scale
    centered = physical - physical.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(len(coords), 1)
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
    first_over_second = float(eigenvalues[0] / max(eigenvalues[1], 1.0e-6))
    second_over_third = float(eigenvalues[1] / max(eigenvalues[2], 1.0e-6))
    return first_over_second, second_over_third


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cell-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument("--signal-sigma", type=float, default=4.0)
    parser.add_argument("--background-sigma", type=float, default=35.0)
    parser.add_argument("--high-percentile", type=float, default=94.0)
    parser.add_argument("--low-percentile", type=float, default=88.0)
    parser.add_argument("--anchor-distance", type=float, default=2.5)
    parser.add_argument("--boundary-detail-distance", type=float, default=6.0)
    parser.add_argument("--min-high-voxels", type=int, default=3)
    parser.add_argument("--min-far-voxels", type=int, default=5)
    parser.add_argument("--min-far-linearity", type=float, default=1.6)
    parser.add_argument("--connectivity-mode", choices=("six3d", "slice2d"), default="six3d")
    parser.add_argument("--axial-margin-voxels", type=float, default=-1.0)
    args = parser.parse_args()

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

    outside_support = low & ~body
    if args.axial_margin_voxels >= 0.0:
        z_coordinates = np.arange(raw.shape[0], dtype=np.float32)[:, None, None]
        axial_limit = cell["minorRadius"] + args.axial_margin_voxels * args.z_scale
        outside_support &= np.abs((z_coordinates - cell["z"]) * args.z_scale) <= axial_limit
    accepted = np.zeros_like(body)
    rows: list[dict[str, float | int | str]] = []
    visited = np.zeros_like(body)
    anchor_seeds = np.argwhere(outside_support & (distance_from_body <= args.anchor_distance))
    neighbors = (((0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
                 if args.connectivity_mode == "slice2d" else
                 ((-1, 0, 0), (1, 0, 0), (0, -1, 0),
                  (0, 1, 0), (0, 0, -1), (0, 0, 1)))
    z_count, rows_count, cols_count = body.shape
    label_id = 0
    for seed_z, seed_y, seed_x in anchor_seeds:
        if visited[seed_z, seed_y, seed_x]:
            continue
        label_id += 1
        queue = deque([(int(seed_z), int(seed_y), int(seed_x))])
        visited[seed_z, seed_y, seed_x] = True
        coordinate_rows: list[tuple[int, int, int]] = []
        while queue:
            z, y, x = queue.popleft()
            coordinate_rows.append((z, y, x))
            for dz, dy, dx in neighbors:
                nz, ny, nx = z + dz, y + dy, x + dx
                if not (0 <= nz < z_count and 0 <= ny < rows_count and 0 <= nx < cols_count):
                    continue
                if visited[nz, ny, nx] or not outside_support[nz, ny, nx]:
                    continue
                visited[nz, ny, nx] = True
                queue.append((nz, ny, nx))

        coords = np.asarray(coordinate_rows, dtype=np.int32)
        component = np.zeros_like(body)
        component[coords[:, 0], coords[:, 1], coords[:, 2]] = True
        component_distances = distance_from_body[component]
        minimum_distance = float(component_distances.min())
        maximum_distance = float(component_distances.max())
        anchored = minimum_distance <= args.anchor_distance
        high_voxels = int(np.count_nonzero(component & high))
        far_coords = coords[component_distances > args.boundary_detail_distance]
        line_ratio, sheet_ratio = component_linearity(far_coords, args.z_scale)
        mean_contrast = float(contrast[component].mean())
        has_far_extension = len(far_coords) >= args.min_far_voxels

        # Near body fragments refine the jagged real boundary. Longer exterior
        # structures need line shaped covariance in addition to a reliable high
        # contrast segment, which blocks broad accidental background bridges.
        accepted_reason = ""
        if anchored and high_voxels >= args.min_high_voxels:
            if not has_far_extension:
                accepted_reason = "boundary_detail"
            elif line_ratio >= args.min_far_linearity and mean_contrast >= low_threshold:
                accepted_reason = "attached_linear_extension"
        if accepted_reason:
            accepted |= component

        rows.append({
            "component": label_id,
            "voxels": int(len(coords)),
            "far_voxels": int(len(far_coords)),
            "high_voxels": high_voxels,
            "min_body_distance": minimum_distance,
            "max_body_distance": maximum_distance,
            "mean_contrast": mean_contrast,
            "linearity_1_over_2": line_ratio,
            "sheetness_2_over_3": sheet_ratio,
            "accepted": int(bool(accepted_reason)),
            "reason": accepted_reason or "rejected",
        })

    protrusion = accepted & ~body
    union = body | protrusion
    rejected_high = high & ~union
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tiff(args.output_dir / "body_mask.tif", body.astype(np.uint8) * 255)
    write_tiff(args.output_dir / "protrusion_mask.tif", protrusion.astype(np.uint8) * 255)
    write_tiff(args.output_dir / "union_mask.tif", union.astype(np.uint8) * 255)
    write_tiff(args.output_dir / "rejected_high_mask.tif", rejected_high.astype(np.uint8) * 255)
    write_tiff(args.output_dir / "local_contrast.tif",
               np.round(contrast * 65535.0).astype(np.uint16))

    fields = list(rows[0].keys()) if rows else ["component"]
    with (args.output_dir / "component_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "value"])
        for key, value in (
            ("source", args.raw),
            ("high_percentile", args.high_percentile),
            ("low_percentile", args.low_percentile),
            ("signal_sigma", args.signal_sigma),
            ("background_sigma", args.background_sigma),
            ("connectivity_mode", args.connectivity_mode),
            ("axial_margin_voxels", args.axial_margin_voxels),
            ("high_threshold", high_threshold),
            ("low_threshold", low_threshold),
            ("body_voxels", int(body.sum())),
            ("protrusion_voxels", int(protrusion.sum())),
            ("union_voxels", int(union.sum())),
            ("anchored_components", label_id),
            ("accepted_components", int(sum(int(row["accepted"]) for row in rows))),
            ("rejected_anchored_components", int(sum(not int(row["accepted"]) for row in rows))),
        ):
            writer.writerow([key, value])

    # These concise progress lines are consumed by Cell Genesis Studio's
    # existing live log dialog.  Keeping the evidence visible is important for
    # this experimental topology layer because it must remain independently
    # reviewable and must never silently replace the verified ellipsoid result.
    accepted_components = int(sum(int(row["accepted"]) for row in rows))
    print("FineShape 3D visual review completed", flush=True)
    print(
        "Parameters: "
        f"signal_sigma={args.signal_sigma:g}, "
        f"background_sigma={args.background_sigma:g}, "
        f"high_percentile={args.high_percentile:g}, "
        f"low_percentile={args.low_percentile:g}, "
        f"connectivity={args.connectivity_mode}",
        flush=True,
    )
    print(
        f"Thresholds: high={high_threshold:.6f}, low={low_threshold:.6f}",
        flush=True,
    )
    print(
        "3D voxels: "
        f"body={int(body.sum())}, protrusions={int(protrusion.sum())}, "
        f"union={int(union.sum())}",
        flush=True,
    )
    print(
        f"Connected candidates: accepted={accepted_components}, total={label_id}",
        flush=True,
    )
    print(f"FineShape output: {args.output_dir / 'union_mask.tif'}", flush=True)


if __name__ == "__main__":
    main()
