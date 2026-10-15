#!/usr/bin/env python3
"""Experimental shared marker controlled 3D segmentation for Cell Lumen.

This sibling prototype is intentionally disconnected from the production
FineShape entry point.  Runtime prediction accepts only a raw TIFF, Cell Lumen
candidate CSV, acquisition spacing and explicit numeric controls.  It has no
ground truth argument and no image writer.  Official SEG labels are read only
by a separate offline evaluator after a complete prediction has returned.

Unlike the older per-candidate body builder, every marker competes in one
foreground and gradient field.  Candidate consolidation is separately
audited and defaults to diagnostic only.  Applying consolidation never drops
a detector candidate: each raw candidate remains in the group provenance and
each applied group receives at least one unique marker and one owned voxel.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageSequence


@dataclass(frozen=True)
class Candidate:
    source_index: int
    name: str
    x: float
    y: float
    z: float
    radius_a: float
    radius_b: float
    radius_c: float
    theta_x: float = 0.0
    theta_y: float = 0.0
    theta_z: float = 0.0


@dataclass(frozen=True, order=True)
class Roi:
    z0: int
    z1: int
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.z1 - self.z0, self.y1 - self.y0, self.x1 - self.x0

    @property
    def slices(self) -> tuple[slice, slice, slice]:
        return (
            slice(self.z0, self.z1),
            slice(self.y0, self.y1),
            slice(self.x0, self.x1),
        )


@dataclass(frozen=True)
class CandidateEvidence:
    candidate: Candidate
    roi: Roi
    bound: np.ndarray
    foreground: np.ndarray
    basin_id: int


@dataclass(frozen=True)
class PairEvidence:
    left_index: int
    right_index: int
    physical_distance: float
    radius_distance_ratio: float
    line_low_ratio: float
    line_median_ratio: float
    proposal_iou: float
    proposal_containment: float
    shared_basin: bool
    accepted: bool
    reason: str


@dataclass(frozen=True)
class MarkerGroup:
    diagnostic_group_id: int
    candidate_indices: tuple[int, ...]
    candidate_names: tuple[str, ...]
    accepted_pair_indices: tuple[int, ...]


@dataclass(frozen=True)
class SharedMarkerSettings:
    # z_scale is Cell Lumen's physical Z/XY metric.  The three voxel sizes are
    # kept explicit so this prototype can later use microscope calibration
    # without changing a validated PCA body reconstruction.
    z_scale: float = 7.0
    voxel_size_z: float = 1.0
    voxel_size_y: float = 1.0
    voxel_size_x: float = 1.0
    signal_sigma_xy: float = 1.0
    background_sigma_xy: float = 12.0
    normalization_background_percentile: float = 50.0
    normalization_high_percentile: float = 99.8
    foreground_raw_fraction: float = 0.08
    foreground_raw_strong_fraction: float = 0.18
    foreground_contrast_percentile: float = 20.0
    foreground_bound_scale: float = 2.0
    foreground_close_xy: int = 2
    foreground_close_z: int = 0
    marker_proposal_scale: float = 1.5
    marker_group_distance_radius_ratio: float = 1.5
    marker_group_line_low_ratio: float = 0.05
    marker_group_line_median_ratio: float = 0.25
    marker_group_min_proposal_containment: float = 0.08
    marker_group_max_global_nn_ratio: float = 2.5
    marker_group_max_span_radius_ratio: float = 3.5
    apply_marker_grouping: bool = False
    gradient_sigma_z: float = 0.35
    gradient_sigma_xy: float = 1.0
    gradient_low_signal_weight: float = 0.30
    max_foreground_voxels: int = 4_000_000


@dataclass(frozen=True)
class SharedMarkerResult:
    labels: np.ndarray
    candidates: tuple[Candidate, ...]
    diagnostic_groups: tuple[MarkerGroup, ...]
    applied_groups: tuple[MarkerGroup, ...]
    pair_evidence: tuple[PairEvidence, ...]
    candidate_to_diagnostic_group: tuple[int, ...]
    candidate_to_applied_label: tuple[int, ...]
    marker_voxels_zyx: tuple[tuple[int, int, int], ...]
    foreground_voxels: int
    owned_voxels_by_label: tuple[int, ...]
    snapped_marker_count: int
    forced_marker_count: int
    elapsed_seconds: float


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def _numeric(row: dict[str, str], names: Iterable[str], default: float | None = None) -> float:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            parsed = float(value)
            if not np.isfinite(parsed):
                raise ValueError(f"Non-finite candidate field {name}: {value!r}")
            return parsed
    if default is not None:
        return float(default)
    raise ValueError(f"Missing candidate field: {'/'.join(names)}")


def read_candidates(path: Path) -> tuple[Candidate, ...]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Cell Lumen CSV contains no candidates: {path}")
    candidates: list[Candidate] = []
    names: set[str] = set()
    for source_index, row in enumerate(rows, start=1):
        name = str(row.get("name") or f"cell_{source_index:04d}")
        if name in names:
            raise RuntimeError(f"Duplicate Cell Lumen candidate name: {name}")
        names.add(name)
        radius_a = _numeric(row, ("majorRadius", "aRadius", "radiusA"))
        radius_b = _numeric(row, ("bRadius", "radiusB"), radius_a)
        radius_c = _numeric(row, ("minorRadius", "cRadius", "radiusC"))
        if min(radius_a, radius_b, radius_c) <= 0.0:
            raise RuntimeError(f"Candidate {name} has a non-positive PCA radius")
        candidates.append(Candidate(
            source_index=source_index,
            name=name,
            x=_numeric(row, ("x", "center_x")),
            y=_numeric(row, ("y", "center_y")),
            z=_numeric(row, ("z", "center_z")),
            radius_a=radius_a,
            radius_b=radius_b,
            radius_c=radius_c,
            theta_x=_numeric(row, ("theta_x", "thetaX"), 0.0),
            theta_y=_numeric(row, ("theta_y", "thetaY"), 0.0),
            theta_z=_numeric(row, ("theta_z", "thetaZ"), 0.0),
        ))
    return tuple(candidates)


def read_tiff(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        volume = np.stack(
            [np.asarray(page) for page in ImageSequence.Iterator(image)], axis=0
        )
    if volume.ndim != 3 or volume.size == 0:
        raise RuntimeError(f"Expected one 3D TIFF stack, found {volume.shape}: {path}")
    return volume


def validate_settings(settings: SharedMarkerSettings) -> None:
    positive = (
        "z_scale", "voxel_size_z", "voxel_size_y", "voxel_size_x",
        "signal_sigma_xy", "background_sigma_xy", "foreground_bound_scale",
        "marker_proposal_scale", "marker_group_distance_radius_ratio",
        "marker_group_max_global_nn_ratio", "marker_group_max_span_radius_ratio",
        "gradient_sigma_z", "gradient_sigma_xy",
    )
    for name in positive:
        value = float(getattr(settings, name))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    percentile_names = (
        "normalization_background_percentile", "normalization_high_percentile",
        "foreground_contrast_percentile",
    )
    for name in percentile_names:
        value = float(getattr(settings, name))
        if not np.isfinite(value) or value < 0.0 or value > 100.0:
            raise ValueError(f"{name} must be between 0 and 100")
    if (
        settings.normalization_background_percentile
        >= settings.normalization_high_percentile
    ):
        raise ValueError("normalization background must be below high percentile")
    fractions = (
        "foreground_raw_fraction", "foreground_raw_strong_fraction",
        "marker_group_line_low_ratio",
        "marker_group_line_median_ratio", "marker_group_min_proposal_containment",
        "gradient_low_signal_weight",
    )
    for name in fractions:
        value = float(getattr(settings, name))
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
    if settings.background_sigma_xy <= settings.signal_sigma_xy:
        raise ValueError("background sigma must be larger than signal sigma")
    if settings.max_foreground_voxels < 1:
        raise ValueError("max_foreground_voxels must be positive")


def _scientific_modules():
    """Load optional prototype dependencies with an actionable message.

    The production FineShape Python currently has no SciPy contract.  Keeping
    these imports lazy lets normal Cell Lumen and its unit tests run unchanged
    while the shared watershed is reviewed in the Napari environment.
    """

    try:
        from scipy import ndimage as ndi  # type: ignore
        from skimage.segmentation import watershed  # type: ignore
    except Exception as exc:  # pragma: no cover - environment-specific message
        raise RuntimeError(
            "Shared marker prototype needs compatible scipy and scikit-image; "
            "run it with the Cell Genesis Studio Napari Python environment"
        ) from exc
    return ndi, watershed


def rotation_matrix(candidate: Candidate) -> np.ndarray:
    cx, sx = math.cos(candidate.theta_x), math.sin(candidate.theta_x)
    cy, sy = math.cos(candidate.theta_y), math.sin(candidate.theta_y)
    cz, sz = math.cos(candidate.theta_z), math.sin(candidate.theta_z)
    return np.asarray((
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    ), dtype=np.float64)


def ellipsoid_bound(
    shape: tuple[int, int, int],
    candidate: Candidate,
    z_scale: float,
    scale: float,
) -> tuple[Roi, np.ndarray]:
    z_count, rows, cols = shape
    maximum = max(candidate.radius_a, candidate.radius_b, candidate.radius_c) * scale
    z_radius = maximum / z_scale
    roi = Roi(
        max(0, int(math.floor(candidate.z - z_radius - 1.0))),
        min(z_count, int(math.ceil(candidate.z + z_radius + 1.0)) + 1),
        max(0, int(math.floor(candidate.y - maximum - 1.0))),
        min(rows, int(math.ceil(candidate.y + maximum + 1.0)) + 1),
        max(0, int(math.floor(candidate.x - maximum - 1.0))),
        min(cols, int(math.ceil(candidate.x + maximum + 1.0)) + 1),
    )
    if min(roi.shape) <= 0:
        raise RuntimeError(f"Candidate lies outside raw TIFF: {candidate.name}")
    zz, yy, xx = np.indices(roi.shape, dtype=np.float64)
    world = np.stack((
        xx + roi.x0 - candidate.x,
        yy + roi.y0 - candidate.y,
        (zz + roi.z0 - candidate.z) * z_scale,
    ), axis=-1)
    local = world @ rotation_matrix(candidate)
    normalized = (
        (local[..., 0] / (candidate.radius_a * scale)) ** 2
        + (local[..., 1] / (candidate.radius_b * scale)) ** 2
        + (local[..., 2] / (candidate.radius_c * scale)) ** 2
    )
    return roi, normalized <= 1.0


def _intersect_roi(left: Roi, right: Roi) -> Roi | None:
    overlap = Roi(
        max(left.z0, right.z0), min(left.z1, right.z1),
        max(left.y0, right.y0), min(left.y1, right.y1),
        max(left.x0, right.x0), min(left.x1, right.x1),
    )
    return overlap if min(overlap.shape) > 0 else None


def _relative(container: Roi, child: Roi) -> tuple[slice, slice, slice]:
    return (
        slice(child.z0 - container.z0, child.z1 - container.z0),
        slice(child.y0 - container.y0, child.y1 - container.y0),
        slice(child.x0 - container.x0, child.x1 - container.x0),
    )


def normalized_raw_field(raw: np.ndarray, settings: SharedMarkerSettings) -> np.ndarray:
    values = raw.astype(np.float32, copy=False)
    background = float(np.percentile(values, settings.normalization_background_percentile))
    high = float(np.percentile(values, settings.normalization_high_percentile))
    return np.clip((values - background) / max(high - background, 1.0e-6), 0.0, 1.0)


def local_contrast_field(
    normalized_raw: np.ndarray, settings: SharedMarkerSettings, ndi
) -> np.ndarray:
    signal = ndi.gaussian_filter(
        normalized_raw,
        sigma=(0.0, settings.signal_sigma_xy, settings.signal_sigma_xy),
        mode="nearest",
    )
    background = ndi.gaussian_filter(
        normalized_raw,
        sigma=(0.0, settings.background_sigma_xy, settings.background_sigma_xy),
        mode="nearest",
    )
    contrast = np.maximum(signal - background, 0.0).astype(np.float32)
    positive = contrast[contrast > 0.0]
    normalizer = float(np.percentile(positive, 99.5)) if positive.size else 1.0
    return np.clip(contrast / max(normalizer, 1.0e-6), 0.0, 1.0)


def build_foreground(
    raw_field: np.ndarray,
    contrast: np.ndarray,
    candidates: tuple[Candidate, ...],
    settings: SharedMarkerSettings,
    ndi,
) -> tuple[np.ndarray, np.ndarray, list[tuple[Roi, np.ndarray]]]:
    bound_union = np.zeros(raw_field.shape, dtype=bool)
    proposal_bounds: list[tuple[Roi, np.ndarray]] = []
    for candidate in candidates:
        roi, bound = ellipsoid_bound(
            raw_field.shape, candidate, settings.z_scale,
            settings.foreground_bound_scale,
        )
        bound_union[roi.slices] |= bound
        proposal_bounds.append(ellipsoid_bound(
            raw_field.shape, candidate, settings.z_scale,
            settings.marker_proposal_scale,
        ))

    positive = contrast[contrast > 0.0]
    contrast_threshold = (
        float(np.percentile(positive, settings.foreground_contrast_percentile))
        if positive.size else 1.0
    )
    # Weak raw signal is admitted only when local contrast agrees.  Very
    # bright pixels remain eligible by themselves so a smooth cell core does
    # not disappear merely because its local derivative is small.  The older
    # raw OR contrast gate made nearly every positive contrast noise voxel a
    # body voxel on early CE frames.
    image_evidence = (
        (
            (raw_field >= settings.foreground_raw_fraction)
            & (contrast >= contrast_threshold)
        )
        | (raw_field >= settings.foreground_raw_strong_fraction)
    )
    foreground = bound_union & image_evidence
    close_shape = (
        settings.foreground_close_z * 2 + 1,
        settings.foreground_close_xy * 2 + 1,
        settings.foreground_close_xy * 2 + 1,
    )
    if max(close_shape) > 1:
        foreground = ndi.binary_closing(foreground, structure=np.ones(close_shape, bool))
    foreground_voxels = int(np.count_nonzero(foreground))
    if foreground_voxels > settings.max_foreground_voxels:
        raise RuntimeError(
            f"Shared foreground has {foreground_voxels} voxels, safety limit is "
            f"{settings.max_foreground_voxels}"
        )
    return foreground, bound_union, proposal_bounds


def _candidate_point(candidate: Candidate, shape: tuple[int, int, int]) -> np.ndarray:
    return np.asarray((
        np.clip(candidate.z, 0.0, shape[0] - 1.0),
        np.clip(candidate.y, 0.0, shape[1] - 1.0),
        np.clip(candidate.x, 0.0, shape[2] - 1.0),
    ), dtype=np.float64)


def _nearest_neighbor_distances(
    candidates: tuple[Candidate, ...], settings: SharedMarkerSettings
) -> np.ndarray:
    points = np.asarray([(c.z, c.y, c.x) for c in candidates], dtype=np.float64)
    scale = np.asarray((settings.z_scale, 1.0, 1.0), dtype=np.float64)
    distances = np.linalg.norm((points[:, None] - points[None, :]) * scale, axis=2)
    np.fill_diagonal(distances, np.inf)
    return np.min(distances, axis=1)


def _line_ratios(
    raw_field: np.ndarray,
    left: Candidate,
    right: Candidate,
    physical_distance: float,
    settings: SharedMarkerSettings,
) -> tuple[float, float]:
    left_point = _candidate_point(left, raw_field.shape)
    right_point = _candidate_point(right, raw_field.shape)
    sample_count = max(3, int(math.ceil(physical_distance / 2.0)))
    fractions = np.linspace(0.0, 1.0, sample_count)
    points = left_point[None, :] * (1.0 - fractions[:, None]) + right_point[None, :] * fractions[:, None]
    indices = np.rint(points).astype(np.int64)
    indices[:, 0] = np.clip(indices[:, 0], 0, raw_field.shape[0] - 1)
    indices[:, 1] = np.clip(indices[:, 1], 0, raw_field.shape[1] - 1)
    indices[:, 2] = np.clip(indices[:, 2], 0, raw_field.shape[2] - 1)
    line = raw_field[indices[:, 0], indices[:, 1], indices[:, 2]]

    peak_values: list[float] = []
    for point in (left_point, right_point):
        z, y, x = np.rint(point).astype(int)
        local = raw_field[
            max(0, z - 1):min(raw_field.shape[0], z + 2),
            max(0, y - 5):min(raw_field.shape[1], y + 6),
            max(0, x - 5):min(raw_field.shape[2], x + 6),
        ]
        peak_values.append(float(np.percentile(local, 90.0)))
    reference = max(min(peak_values), 0.03)
    # The minimum is deliberately a strict veto while the median is the
    # broader support gate.  A single dark saddle is enough to keep two nearby
    # markers separate, which is safer than merging adjacent true cells.
    return float(np.min(line)) / reference, float(np.percentile(line, 50.0)) / reference


def _proposal_overlap(
    left: CandidateEvidence, right: CandidateEvidence
) -> tuple[float, float]:
    overlap = _intersect_roi(left.roi, right.roi)
    left_count = int(np.count_nonzero(left.foreground))
    right_count = int(np.count_nonzero(right.foreground))
    if overlap is None or min(left_count, right_count) == 0:
        return 0.0, 0.0
    left_overlap = left.foreground[_relative(left.roi, overlap)]
    right_overlap = right.foreground[_relative(right.roi, overlap)]
    intersection = int(np.count_nonzero(left_overlap & right_overlap))
    union = left_count + right_count - intersection
    return (
        intersection / max(union, 1),
        intersection / max(min(left_count, right_count), 1),
    )


def candidate_evidence(
    candidates: tuple[Candidate, ...],
    foreground: np.ndarray,
    proposal_bounds: list[tuple[Roi, np.ndarray]],
    basin_labels: np.ndarray,
    settings: SharedMarkerSettings,
) -> tuple[CandidateEvidence, ...]:
    result: list[CandidateEvidence] = []
    for candidate, (roi, bound) in zip(candidates, proposal_bounds):
        local = foreground[roi.slices] & bound
        point = np.rint(_candidate_point(candidate, foreground.shape)).astype(int)
        basin_id = int(basin_labels[tuple(point)])
        if basin_id == 0 and np.any(local):
            coords = np.argwhere(local)
            global_coords = coords + np.asarray((roi.z0, roi.y0, roi.x0))
            spacing = np.asarray((settings.z_scale, 1.0, 1.0))
            distances = np.linalg.norm((global_coords - point) * spacing, axis=1)
            nearest = global_coords[int(np.argmin(distances))]
            basin_id = int(basin_labels[tuple(nearest)])
        result.append(CandidateEvidence(candidate, roi, bound, local, basin_id))
    return tuple(result)


def build_marker_groups(
    raw_field: np.ndarray,
    evidence: tuple[CandidateEvidence, ...],
    settings: SharedMarkerSettings,
) -> tuple[tuple[MarkerGroup, ...], tuple[PairEvidence, ...], tuple[int, ...]]:
    candidates = tuple(item.candidate for item in evidence)
    nearest = _nearest_neighbor_distances(candidates, settings)
    pair_rows: list[PairEvidence] = []
    accepted_edge_indices: list[int] = []

    for left_index in range(len(candidates)):
        left = candidates[left_index]
        left_point = np.asarray((left.z, left.y, left.x), dtype=np.float64)
        for right_index in range(left_index + 1, len(candidates)):
            right = candidates[right_index]
            right_point = np.asarray((right.z, right.y, right.x), dtype=np.float64)
            physical_distance = float(np.linalg.norm(
                (right_point - left_point)
                * np.asarray((settings.z_scale, 1.0, 1.0))
            ))
            radius_ratio = physical_distance / max(
                min(left.radius_a, left.radius_b, left.radius_c,
                    right.radius_a, right.radius_b, right.radius_c),
                1.0e-6,
            )
            # Far pairs cannot pass the merge gate, so avoid expensive line and
            # sparse proposal comparisons for the quadratic remainder.
            if radius_ratio > settings.marker_group_distance_radius_ratio:
                continue
            low_ratio, median_ratio = _line_ratios(
                raw_field, left, right, physical_distance, settings
            )
            proposal_iou, containment = _proposal_overlap(
                evidence[left_index], evidence[right_index]
            )
            shared_basin = bool(
                evidence[left_index].basin_id > 0
                and evidence[left_index].basin_id == evidence[right_index].basin_id
            )
            density_limit = settings.marker_group_max_global_nn_ratio * max(
                min(nearest[left_index], nearest[right_index]), 1.0e-6
            )
            tests = (
                (shared_basin, "different_foreground_basin"),
                (physical_distance <= density_limit, "dense_field_distance_guard"),
                (low_ratio >= settings.marker_group_line_low_ratio, "deep_line_valley"),
                (median_ratio >= settings.marker_group_line_median_ratio, "weak_line_support"),
                (
                    containment >= settings.marker_group_min_proposal_containment,
                    "little_shared_proposal_evidence",
                ),
            )
            accepted = all(test for test, _reason in tests)
            reason = "accepted" if accepted else next(
                reason for test, reason in tests if not test
            )
            pair_rows.append(PairEvidence(
                left_index=left_index,
                right_index=right_index,
                physical_distance=physical_distance,
                radius_distance_ratio=radius_ratio,
                line_low_ratio=low_ratio,
                line_median_ratio=median_ratio,
                proposal_iou=proposal_iou,
                proposal_containment=containment,
                shared_basin=shared_basin,
                accepted=accepted,
                reason=reason,
            ))
            if accepted:
                accepted_edge_indices.append(len(pair_rows) - 1)

    # Strongest shared evidence is considered first.  The maximum span guard
    # blocks a chain of individually plausible pairs from bridging two cells.
    union_find = UnionFind(len(candidates))
    members: dict[int, set[int]] = {index: {index} for index in range(len(candidates))}
    used_edges: set[int] = set()
    for pair_index in sorted(
        accepted_edge_indices,
        key=lambda index: (
            -pair_rows[index].proposal_containment,
            -pair_rows[index].line_median_ratio,
            pair_rows[index].physical_distance,
            pair_rows[index].left_index,
            pair_rows[index].right_index,
        ),
    ):
        pair = pair_rows[pair_index]
        left_root = union_find.find(pair.left_index)
        right_root = union_find.find(pair.right_index)
        if left_root == right_root:
            used_edges.add(pair_index)
            continue
        combined = sorted(members[left_root] | members[right_root])
        points = np.asarray([
            (candidates[index].z * settings.z_scale,
             candidates[index].y, candidates[index].x)
            for index in combined
        ])
        maximum_span = 0.0
        if len(points) > 1:
            maximum_span = float(np.max(np.linalg.norm(
                points[:, None] - points[None, :], axis=2
            )))
        median_radius = float(np.median([
            min(candidates[index].radius_a, candidates[index].radius_b,
                candidates[index].radius_c)
            for index in combined
        ]))
        if maximum_span > settings.marker_group_max_span_radius_ratio * median_radius:
            continue
        union_find.union(left_root, right_root)
        new_root = union_find.find(left_root)
        members[new_root] = set(combined)
        members.pop(max(left_root, right_root), None)
        used_edges.add(pair_index)

    grouped: dict[int, list[int]] = {}
    for index in range(len(candidates)):
        grouped.setdefault(union_find.find(index), []).append(index)
    groups: list[MarkerGroup] = []
    mapping = [0] * len(candidates)
    for group_id, root in enumerate(sorted(grouped), start=1):
        indices = tuple(sorted(grouped[root]))
        edge_indices = tuple(sorted(
            pair_index for pair_index in used_edges
            if pair_rows[pair_index].left_index in indices
            and pair_rows[pair_index].right_index in indices
        ))
        groups.append(MarkerGroup(
            diagnostic_group_id=group_id,
            candidate_indices=indices,
            candidate_names=tuple(candidates[index].name for index in indices),
            accepted_pair_indices=edge_indices,
        ))
        for index in indices:
            mapping[index] = group_id
    if any(group_id <= 0 for group_id in mapping):
        raise RuntimeError("Marker grouping lost a Cell Lumen candidate")
    return tuple(groups), tuple(pair_rows), tuple(mapping)


def _applied_groups(
    candidates: tuple[Candidate, ...],
    diagnostic_groups: tuple[MarkerGroup, ...],
    apply_grouping: bool,
) -> tuple[MarkerGroup, ...]:
    if apply_grouping:
        return diagnostic_groups
    return tuple(
        MarkerGroup(
            diagnostic_group_id=index + 1,
            candidate_indices=(index,),
            candidate_names=(candidate.name,),
            accepted_pair_indices=(),
        )
        for index, candidate in enumerate(candidates)
    )


def place_markers(
    foreground: np.ndarray,
    applied_groups: tuple[MarkerGroup, ...],
    evidence: tuple[CandidateEvidence, ...],
    settings: SharedMarkerSettings,
) -> tuple[np.ndarray, tuple[tuple[int, int, int], ...], int, int]:
    markers = np.zeros(foreground.shape, dtype=np.int32)
    used: set[tuple[int, int, int]] = set()
    marker_voxels: list[tuple[int, int, int]] = []
    snapped = 0
    forced = 0
    spacing = np.asarray((settings.z_scale, 1.0, 1.0), dtype=np.float64)

    for label_id, group in enumerate(applied_groups, start=1):
        group_placed = False
        for candidate_index in group.candidate_indices:
            item = evidence[candidate_index]
            point = np.rint(_candidate_point(item.candidate, foreground.shape)).astype(int)
            point_tuple = tuple(int(value) for value in point)
            if foreground[point_tuple] and point_tuple not in used:
                chosen = point_tuple
            else:
                coords = np.argwhere(item.foreground)
                if coords.size:
                    global_coords = coords + np.asarray((item.roi.z0, item.roi.y0, item.roi.x0))
                    distances = np.linalg.norm((global_coords - point) * spacing, axis=1)
                    order = np.argsort(distances, kind="stable")
                    chosen = next((
                        tuple(int(value) for value in global_coords[position])
                        for position in order
                        if tuple(int(value) for value in global_coords[position]) not in used
                    ), None)
                else:
                    chosen = None
                if chosen is None:
                    # Reserving the rounded candidate voxel is an explicit low
                    # confidence fallback.  It keeps candidate provenance and
                    # label completeness instead of silently deleting a center.
                    chosen = point_tuple
                    foreground[chosen] = True
                    forced += 1
                else:
                    snapped += 1
            markers[chosen] = label_id
            used.add(chosen)
            marker_voxels.append(chosen)
            group_placed = True
        if not group_placed:
            raise RuntimeError(f"Applied marker group {label_id} has no marker")
    return markers, tuple(marker_voxels), snapped, forced


def segment_arrays(
    raw: np.ndarray,
    candidates: tuple[Candidate, ...],
    settings: SharedMarkerSettings = SharedMarkerSettings(),
) -> SharedMarkerResult:
    """Return 3D labels without accepting GT or any output destination."""

    validate_settings(settings)
    if raw.ndim != 3 or raw.size == 0:
        raise ValueError(f"Raw volume must be non-empty 3D, found {raw.shape}")
    if not candidates:
        raise ValueError("At least one Cell Lumen candidate is required")
    start = time.perf_counter()
    ndi, watershed = _scientific_modules()
    raw_field = normalized_raw_field(raw, settings)
    contrast = local_contrast_field(raw_field, settings, ndi)
    foreground, _bound_union, proposal_bounds = build_foreground(
        raw_field, contrast, candidates, settings, ndi
    )
    basin_structure = ndi.generate_binary_structure(3, 1)
    basin_labels, _basin_count = ndi.label(foreground, structure=basin_structure)
    evidence = candidate_evidence(
        candidates, foreground, proposal_bounds, basin_labels, settings
    )
    diagnostic_groups, pair_rows, diagnostic_mapping = build_marker_groups(
        raw_field, evidence, settings
    )
    applied_groups = _applied_groups(
        candidates, diagnostic_groups, settings.apply_marker_grouping
    )
    applied_mapping = [0] * len(candidates)
    for label_id, group in enumerate(applied_groups, start=1):
        for candidate_index in group.candidate_indices:
            applied_mapping[candidate_index] = label_id
    if any(label_id <= 0 for label_id in applied_mapping):
        raise RuntimeError("Applied ownership mapping lost a candidate")

    markers, marker_voxels, snapped, forced = place_markers(
        foreground, applied_groups, evidence, settings
    )
    gradient = ndi.gaussian_gradient_magnitude(
        raw_field,
        sigma=(settings.gradient_sigma_z,
               settings.gradient_sigma_xy, settings.gradient_sigma_xy),
        mode="nearest",
    ).astype(np.float32)
    gradient += settings.gradient_low_signal_weight * (1.0 - raw_field)
    labels = watershed(
        gradient,
        markers=markers,
        mask=foreground,
        connectivity=basin_structure,
    ).astype(np.uint16, copy=False)
    owned = tuple(
        int(np.count_nonzero(labels == label_id))
        for label_id in range(1, len(applied_groups) + 1)
    )
    if any(count <= 0 for count in owned):
        raise RuntimeError("Shared watershed left one applied marker group empty")
    if len(marker_voxels) != len(candidates):
        raise RuntimeError("Shared watershed did not retain every raw candidate marker")
    return SharedMarkerResult(
        labels=labels,
        candidates=candidates,
        diagnostic_groups=diagnostic_groups,
        applied_groups=applied_groups,
        pair_evidence=pair_rows,
        candidate_to_diagnostic_group=diagnostic_mapping,
        candidate_to_applied_label=tuple(applied_mapping),
        marker_voxels_zyx=marker_voxels,
        foreground_voxels=int(np.count_nonzero(foreground)),
        owned_voxels_by_label=owned,
        snapped_marker_count=snapped,
        forced_marker_count=forced,
        elapsed_seconds=time.perf_counter() - start,
    )


def segment_tiff_and_csv(
    raw_path: Path,
    cell_csv_path: Path,
    settings: SharedMarkerSettings = SharedMarkerSettings(),
) -> SharedMarkerResult:
    """Read runtime inputs and return labels entirely in memory."""

    raw = read_tiff(raw_path)
    candidates = read_candidates(cell_csv_path)
    return segment_arrays(raw, candidates, settings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cell-csv", type=Path, required=True)
    parser.add_argument("--apply-marker-grouping", action="store_true")
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument("--foreground-raw-fraction", type=float, default=0.08)
    parser.add_argument("--foreground-contrast-percentile", type=float, default=20.0)
    parser.add_argument("--foreground-bound-scale", type=float, default=2.0)
    parser.add_argument("--max-foreground-voxels", type=int, default=4_000_000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = replace(
        SharedMarkerSettings(),
        apply_marker_grouping=bool(args.apply_marker_grouping),
        z_scale=float(args.z_scale),
        foreground_raw_fraction=float(args.foreground_raw_fraction),
        foreground_contrast_percentile=float(args.foreground_contrast_percentile),
        foreground_bound_scale=float(args.foreground_bound_scale),
        max_foreground_voxels=int(args.max_foreground_voxels),
    )
    result = segment_tiff_and_csv(args.raw, args.cell_csv, settings)
    print(
        "Shared marker 3D audit completed in memory: "
        f"raw candidates={len(result.candidates)} diagnostic groups="
        f"{len(result.diagnostic_groups)} applied labels={len(result.applied_groups)} "
        f"foreground={result.foreground_voxels} snapped={result.snapped_marker_count} "
        f"forced={result.forced_marker_count} time={result.elapsed_seconds:.3f}s",
        flush=True,
    )
    for label_id, group in enumerate(result.applied_groups, start=1):
        print(
            f"group {label_id}: candidates={','.join(group.candidate_names)} "
            f"owned={result.owned_voxels_by_label[label_id - 1]}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
