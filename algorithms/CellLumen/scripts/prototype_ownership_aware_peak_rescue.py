#!/usr/bin/env python3
"""Build GT-blind second-peak proposals from a frozen center CSV and ledger.

This is an offline prototype for a default-off Cell Lumen recall gate.  It
never reads annotations.  The input center CSV and multiscale ledger must
already exist; the only image input is the corresponding raw TIFF volume.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Center:
    index: int
    x: float
    y: float
    z_raw: float
    major_radius: float


@dataclass
class Proposal:
    ledger_index: int
    owner_index: int
    seed_x: float
    seed_y: float
    seed_z_raw: float
    nearest_distance: float
    owner_major_radius: float
    dog_prominence: float
    local_raw_snr: float
    persistent_scales: int
    support_voxels: int
    support_span: float
    represented_by_existing: bool
    left_peak_x: float = 0.0
    left_peak_y: float = 0.0
    left_peak_z_raw: float = 0.0
    right_peak_x: float = 0.0
    right_peak_y: float = 0.0
    right_peak_z_raw: float = 0.0
    peak_separation: float = 0.0
    peak_balance: float = 0.0
    valley_ratio: float = 1.0
    pair_score: float = 0.0
    gate_pass: bool = False
    selected: bool = False
    reject_reason: str = ""


def physical_distance(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
    z_scale: float,
) -> float:
    return math.dist(
        (left[0], left[1], left[2] * z_scale),
        (right[0], right[1], right[2] * z_scale),
    )


def read_centers(path: Path) -> list[Center]:
    centers: list[Center] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            centers.append(
                Center(
                    index=index,
                    x=float(row["x"]),
                    y=float(row["y"]),
                    z_raw=float(row["z"]),
                    major_radius=max(
                        float(row["majorRadius"]),
                        float(row["bRadius"]),
                        float(row["minorRadius"]),
                    ),
                )
            )
    if not centers:
        raise ValueError(f"center CSV has no rows: {path}")
    return centers


def read_ledger(path: Path, centers: list[Center], z_scale: float) -> list[Proposal]:
    proposals: list[Proposal] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            seed = (
                float(row["seed_x"]),
                float(row["seed_y"]),
                float(row["seed_z_raw"]),
            )
            owner = min(
                centers,
                key=lambda center: physical_distance(
                    seed, (center.x, center.y, center.z_raw), z_scale
                ),
            )
            proposals.append(
                Proposal(
                    ledger_index=index,
                    owner_index=owner.index,
                    seed_x=seed[0],
                    seed_y=seed[1],
                    seed_z_raw=seed[2],
                    nearest_distance=physical_distance(
                        seed, (owner.x, owner.y, owner.z_raw), z_scale
                    ),
                    owner_major_radius=owner.major_radius,
                    dog_prominence=float(row["dog_prominence"]),
                    local_raw_snr=float(row["local_raw_snr"]),
                    persistent_scales=int(row["persistent_scale_count"]),
                    support_voxels=int(row["support_voxels"]),
                    support_span=float(row["support_physical_span"]),
                    represented_by_existing=row["represented_by_existing"] == "1",
                )
            )
    return proposals


def load_contrast(path: Path, signal_sigma: float, background_sigma: float) -> np.ndarray:
    ok, slices = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
    if not ok or not slices:
        raise ValueError(f"could not read TIFF stack: {path}")
    result: list[np.ndarray] = []
    for source in slices:
        raw = source.astype(np.float32, copy=False)
        signal = (
            cv2.GaussianBlur(raw, (0, 0), signal_sigma, borderType=cv2.BORDER_REPLICATE)
            if signal_sigma > 0.0
            else raw
        )
        background = cv2.GaussianBlur(
            raw, (0, 0), background_sigma, borderType=cv2.BORDER_REPLICATE
        )
        result.append(np.maximum(signal - background, 0.0))
    return np.stack(result, axis=0)


def half_space_peak(
    contrast: np.ndarray,
    center: tuple[float, float, float],
    pair_axis: np.ndarray,
    pair_midpoint: np.ndarray,
    select_left: bool,
    radius_xy: int,
    radius_z: int,
    z_scale: float,
) -> tuple[np.ndarray, float] | None:
    z_count, rows, cols = contrast.shape
    cx, cy, cz = center
    x0 = max(0, int(round(cx)) - radius_xy)
    x1 = min(cols - 1, int(round(cx)) + radius_xy)
    y0 = max(0, int(round(cy)) - radius_xy)
    y1 = min(rows - 1, int(round(cy)) + radius_xy)
    z0 = max(0, int(round(cz)) - radius_z)
    z1 = min(z_count - 1, int(round(cz)) + radius_z)
    zz, yy, xx = np.mgrid[z0 : z1 + 1, y0 : y1 + 1, x0 : x1 + 1]
    physical = np.stack((xx, yy, zz * z_scale), axis=-1).astype(np.float32)
    signed = np.tensordot(physical - pair_midpoint, pair_axis, axes=([-1], [0]))
    owned = signed <= 0.0 if select_left else signed > 0.0
    values = contrast[z0 : z1 + 1, y0 : y1 + 1, x0 : x1 + 1]
    if not np.any(owned):
        return None
    masked = np.where(owned, values, -np.inf)
    flat_index = int(np.argmax(masked))
    value = float(masked.flat[flat_index])
    if not math.isfinite(value) or value <= 1.0e-6:
        return None
    local_z, local_y, local_x = np.unravel_index(flat_index, masked.shape)
    return np.array((x0 + local_x, y0 + local_y, z0 + local_z), dtype=float), value


def line_minimum(
    contrast: np.ndarray, left: np.ndarray, right: np.ndarray, samples: int = 33
) -> float:
    z_count, rows, cols = contrast.shape
    minimum = math.inf
    for fraction in np.linspace(0.0, 1.0, samples):
        point = left + fraction * (right - left)
        x = min(cols - 1, max(0, int(round(float(point[0])))))
        y = min(rows - 1, max(0, int(round(float(point[1])))))
        z = min(z_count - 1, max(0, int(round(float(point[2])))))
        minimum = min(minimum, float(contrast[z, y, x]))
    return minimum


def measure_pair(
    proposal: Proposal,
    owner: Center,
    contrast: np.ndarray,
    args: argparse.Namespace,
) -> None:
    min_distance = max(args.min_distance, args.min_distance_radius_ratio * owner.major_radius)
    max_distance = min(args.max_distance, args.max_distance_radius_ratio * owner.major_radius)
    if proposal.nearest_distance < min_distance:
        proposal.reject_reason = "near_owner"
        return
    if proposal.nearest_distance > max_distance:
        proposal.reject_reason = "far_owner"
        return
    if proposal.dog_prominence < args.min_dog_prominence:
        proposal.reject_reason = "dog_prominence"
        return
    if proposal.local_raw_snr < args.min_local_raw_snr:
        proposal.reject_reason = "local_raw_snr"
        return

    left = np.array((owner.x, owner.y, owner.z_raw * args.z_scale), dtype=float)
    right = np.array(
        (proposal.seed_x, proposal.seed_y, proposal.seed_z_raw * args.z_scale),
        dtype=float,
    )
    axis = right - left
    if float(np.dot(axis, axis)) <= 1.0e-6:
        proposal.reject_reason = "zero_axis"
        return
    midpoint = (left + right) * 0.5
    left_peak = half_space_peak(
        contrast,
        (owner.x, owner.y, owner.z_raw),
        axis,
        midpoint,
        True,
        args.search_radius_xy,
        args.search_radius_z,
        args.z_scale,
    )
    right_peak = half_space_peak(
        contrast,
        (proposal.seed_x, proposal.seed_y, proposal.seed_z_raw),
        axis,
        midpoint,
        False,
        args.search_radius_xy,
        args.search_radius_z,
        args.z_scale,
    )
    if left_peak is None or right_peak is None:
        proposal.reject_reason = "missing_local_peak"
        return
    left_point, left_value = left_peak
    right_point, right_value = right_peak
    proposal.left_peak_x = float(left_point[0])
    proposal.left_peak_y = float(left_point[1])
    proposal.left_peak_z_raw = float(left_point[2])
    proposal.right_peak_x = float(right_point[0])
    proposal.right_peak_y = float(right_point[1])
    proposal.right_peak_z_raw = float(right_point[2])
    proposal.peak_separation = physical_distance(
        tuple(left_point), tuple(right_point), args.z_scale
    )
    stronger = max(left_value, right_value)
    weaker = min(left_value, right_value)
    proposal.peak_balance = weaker / max(stronger, 1.0e-6)
    valley = line_minimum(contrast, left_point, right_point)
    proposal.valley_ratio = valley / max(weaker, 1.0e-6)
    proposal.pair_score = (
        proposal.peak_balance
        * max(0.0, 1.0 - proposal.valley_ratio)
        * math.sqrt(max(1.0, proposal.peak_separation))
        * math.sqrt(max(1.0, proposal.dog_prominence))
    )
    if proposal.peak_separation < args.min_peak_separation:
        proposal.reject_reason = "peak_separation"
        return
    if proposal.peak_balance < args.min_peak_balance:
        proposal.reject_reason = "peak_balance"
        return
    if proposal.valley_ratio > args.max_valley_ratio:
        proposal.reject_reason = "valley_ratio"
        return
    proposal.gate_pass = True


def select_proposals(
    proposals: list[Proposal], center_count: int, args: argparse.Namespace
) -> None:
    per_owner: dict[int, list[Proposal]] = {}
    for proposal in proposals:
        if proposal.gate_pass:
            per_owner.setdefault(proposal.owner_index, []).append(proposal)
    ranked: list[Proposal] = []
    for owner_rows in per_owner.values():
        owner_rows.sort(key=lambda row: row.pair_score, reverse=True)
        ranked.extend(owner_rows[: args.max_per_owner])
    ranked.sort(key=lambda row: row.pair_score, reverse=True)
    max_added = max(
        args.min_added,
        min(args.max_added, int(math.ceil(center_count * args.max_added_fraction))),
    )
    selected_points: list[tuple[float, float, float]] = []
    for proposal in ranked:
        point = (proposal.seed_x, proposal.seed_y, proposal.seed_z_raw)
        if any(
            physical_distance(point, existing, args.z_scale) < args.nms_distance
            for existing in selected_points
        ):
            proposal.reject_reason = "selected_nms"
            continue
        proposal.selected = True
        selected_points.append(point)
        if len(selected_points) >= max_added:
            break


def write_proposals(path: Path, proposals: list[Proposal]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(Proposal.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for proposal in proposals:
            writer.writerow(vars(proposal))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument("--signal-sigma", type=float, default=1.0)
    parser.add_argument("--background-sigma", type=float, default=8.0)
    parser.add_argument("--search-radius-xy", type=int, default=8)
    parser.add_argument("--search-radius-z", type=int, default=3)
    parser.add_argument("--min-distance", type=float, default=6.0)
    parser.add_argument("--min-distance-radius-ratio", type=float, default=0.30)
    parser.add_argument("--max-distance", type=float, default=42.0)
    parser.add_argument("--max-distance-radius-ratio", type=float, default=2.0)
    parser.add_argument("--min-dog-prominence", type=float, default=1.0)
    parser.add_argument("--min-local-raw-snr", type=float, default=1.5)
    parser.add_argument("--min-peak-separation", type=float, default=6.0)
    parser.add_argument("--min-peak-balance", type=float, default=0.15)
    parser.add_argument("--max-valley-ratio", type=float, default=0.85)
    parser.add_argument("--max-per-owner", type=int, default=1)
    parser.add_argument("--min-added", type=int, default=2)
    parser.add_argument("--max-added", type=int, default=24)
    parser.add_argument("--max-added-fraction", type=float, default=0.04)
    parser.add_argument("--nms-distance", type=float, default=8.0)
    args = parser.parse_args()
    if args.z_scale <= 0.0:
        raise ValueError("z-scale must be positive")
    centers = read_centers(args.cells)
    proposals = read_ledger(args.ledger, centers, args.z_scale)
    contrast = load_contrast(args.image, args.signal_sigma, args.background_sigma)
    for proposal in proposals:
        measure_pair(proposal, centers[proposal.owner_index], contrast, args)
    select_proposals(proposals, len(centers), args)
    write_proposals(args.output, proposals)
    print(
        "[OwnershipAwarePeakRescue Prototype] diagnostic_only=1 output_changed=0 "
        f"centers={len(centers)} ledger={len(proposals)} "
        f"gate_pass={sum(row.gate_pass for row in proposals)} "
        f"selected={sum(row.selected for row in proposals)} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
