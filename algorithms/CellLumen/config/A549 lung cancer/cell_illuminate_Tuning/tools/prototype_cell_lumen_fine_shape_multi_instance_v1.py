#!/usr/bin/env python3
"""Generic opt-in multi-instance Cell Lumen FineShape segmentation.

This executable generalizes the measured-body ideas reviewed in the A549 V4/V5
prototypes without modifying those frozen single-cell scripts. It reads every
Cell Lumen candidate, computes local contrast once, reconstructs a center-led
TIFF evidence body, clips that body with the candidate's rotation-aware PCA
ellipsoid, and assigns every accepted voxel to exactly one final instance.

Candidate reconciliation is deliberately separate from segmentation. In the
default diagnostic mode it records duplicate evidence proposals but never
changes the validated detector CSV or the number of output labels. Applying a
merge requires an additional explicit flag and writes a new reconciled CSV.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import prototype_a549_fine_shape_v2 as core
import prototype_a549_fine_shape_center_only_v4 as center_only


AXIAL_EVIDENCE_GATE_EMPTY_ERROR = (
    "Center-only axial evidence gate rejected every body slice"
)
SUPPORTED_MEMBRANE_EMPTY_ERROR = (
    "Center-only body could not find a supported membrane around the detected center slice"
)
ROTATED_BOUND_EMPTY_ERRORS = frozenset((
    "TIFF evidence does not overlap the rotated PCA upper-bound ROI",
    "TIFF evidence does not overlap the rotated PCA upper bound",
))
SAFE_GEOMETRY_FALLBACK_CONFIDENCE = "low"
IRREGULAR_SUPPORT_SCHEMA = "cell_lumen_irregular_support_rle_v1"

# The controller may choose among these authored evidence levels, but it may
# never invent a dataset name, read GT, or optimize a percentile for one frame.
# Candidate-local evidence ratios decide how far down this finite ladder one
# cell is allowed to travel. Existing YAMLs never enter this path.
ADAPTIVE_EVIDENCE_PERCENTILE_LADDER = (
    (88.0, 94.0),
    (80.0, 92.0),
    (70.0, 88.0),
    (60.0, 82.0),
)


@dataclass(frozen=True)
class Candidate:
    source_index: int
    name: str
    row: dict[str, str]
    x: float
    y: float
    z: float
    radius_a: float
    radius_b: float
    radius_c: float
    theta_x: float
    theta_y: float
    theta_z: float


@dataclass
class Proposal:
    candidate: Candidate
    evidence_roi: "Roi"
    evidence: np.ndarray
    segmentation_roi: "Roi"
    union: np.ndarray
    score: np.ndarray
    candidate_axial_seed_fallback_used: bool
    candidate_axial_seed_normal_fraction: float
    candidate_axial_seed_fallback_fraction: float
    candidate_axial_seed_applied_fraction: float
    # Legacy constructor fields remain accepted for older focused tests. New
    # production proposals leave them unset because union is the measured body.
    upper_bound: np.ndarray | None = None
    body: np.ndarray | None = None
    candidate_safe_geometry_fallback_used: bool = False
    candidate_safe_geometry_fallback_reason: str = ""
    candidate_safe_geometry_fallback_confidence: str = "measured"
    candidate_local_evidence_fallback_used: bool = False
    candidate_local_evidence_low_threshold: float = float("nan")
    candidate_local_evidence_high_threshold: float = float("nan")
    candidate_local_evidence_original_error: str = ""
    candidate_adaptive_evidence_used: bool = False
    candidate_adaptive_start_prior_occupancy: float = float("nan")
    candidate_adaptive_final_prior_occupancy: float = float("nan")
    candidate_adaptive_original_low_percentile: float = float("nan")
    candidate_adaptive_original_high_percentile: float = float("nan")
    candidate_adaptive_selected_low_percentile: float = float("nan")
    candidate_adaptive_selected_high_percentile: float = float("nan")
    candidate_adaptive_steps_tried: int = 0
    candidate_adaptive_steps_accepted: int = 0
    candidate_adaptive_center_connected_support: float = float("nan")
    candidate_adaptive_shell_leakage: float = float("nan")
    candidate_adaptive_interior_contrast_support: float = float("nan")
    candidate_adaptive_added_neighbor_overlap: float = float("nan")
    candidate_adaptive_post_neighbor_overlap: float = float("nan")
    candidate_adaptive_stop_reason: str = "disabled"
    candidate_adaptive_last_error: str = ""
    candidate_raw_intensity_completion_used: bool = False
    candidate_raw_intensity_completion_threshold: float = float("nan")
    candidate_raw_intensity_completion_original_voxels: int = 0
    candidate_raw_intensity_completion_added_voxels: int = 0
    candidate_raw_intensity_completion_method: str = "disabled"
    irregular_support_halo_completion_used: bool = False
    irregular_support_halo_completion_threshold: float = float("nan")
    irregular_support_halo_completion_background: float = float("nan")
    irregular_support_halo_completion_original_voxels: int = 0
    irregular_support_halo_completion_added_voxels: int = 0
    irregular_support_halo_completion_original_z_slices: int = 0
    irregular_support_halo_completion_final_z_slices: int = 0
    irregular_support_halo_completion_method: str = "disabled"
    irregular_support_sidecar_used: bool = False
    irregular_support_merged_label: int = 0
    error: str = ""


@dataclass(frozen=True, order=True)
class Roi:
    """Half-open ZYX bounds for one sparse proposal array.

    Multi-instance volumes can contain hundreds of cells. Keeping one full
    boolean and float volume per candidate multiplies memory by the candidate
    count even though each proposal occupies only a small local neighborhood.
    Every Proposal array below therefore carries explicit global bounds and is
    stored only inside those bounds.
    """

    z0: int
    z1: int
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.z1 - self.z0, self.y1 - self.y0, self.x1 - self.x0)

    @property
    def slices(self) -> tuple[slice, slice, slice]:
        return (
            slice(self.z0, self.z1),
            slice(self.y0, self.y1),
            slice(self.x0, self.x1),
        )

    def is_empty(self) -> bool:
        return self.z0 >= self.z1 or self.y0 >= self.y1 or self.x0 >= self.x1


@dataclass(frozen=True)
class PreparedCenterOnlySupport:
    """Candidate-invariant contours stored as compact per-region masks."""

    shape: tuple[int, int, int]
    regions_by_z: tuple[tuple[dict[str, object], ...], ...]


@dataclass(frozen=True)
class IrregularSupportEntry:
    """One validated sparse connected-body mask from Cell Lumen."""

    candidate_name: str
    merged_label: int
    voxel_count: int
    roi: Roi
    mask: np.ndarray


def intersect_roi(left: Roi, right: Roi) -> Roi | None:
    overlap = Roi(
        max(left.z0, right.z0),
        min(left.z1, right.z1),
        max(left.y0, right.y0),
        min(left.y1, right.y1),
        max(left.x0, right.x0),
        min(left.x1, right.x1),
    )
    return None if overlap.is_empty() else overlap


def union_rois(rois: list[Roi]) -> Roi:
    if not rois:
        raise ValueError("Cannot form a union ROI from an empty list")
    return Roi(
        min(roi.z0 for roi in rois),
        max(roi.z1 for roi in rois),
        min(roi.y0 for roi in rois),
        max(roi.y1 for roi in rois),
        min(roi.x0 for roi in rois),
        max(roi.x1 for roi in rois),
    )


def relative_slices(container: Roi, child: Roi) -> tuple[slice, slice, slice]:
    """Return slices that place a global child ROI inside its container ROI."""

    if (
        child.z0 < container.z0
        or child.z1 > container.z1
        or child.y0 < container.y0
        or child.y1 > container.y1
        or child.x0 < container.x0
        or child.x1 > container.x1
    ):
        raise ValueError(f"ROI {child} is not contained by {container}")
    return (
        slice(child.z0 - container.z0, child.z1 - container.z0),
        slice(child.y0 - container.y0, child.y1 - container.y0),
        slice(child.x0 - container.x0, child.x1 - container.x0),
    )


def crop_nonzero(mask: np.ndarray) -> tuple[Roi, np.ndarray]:
    """Crop one global mask to its exact nonzero bounds without copying a volume."""

    z_indices = np.flatnonzero(np.any(mask, axis=(1, 2)))
    if z_indices.size == 0:
        raise RuntimeError("Cannot create a sparse ROI from an empty mask")
    y_indices = np.flatnonzero(np.any(mask, axis=(0, 2)))
    x_indices = np.flatnonzero(np.any(mask, axis=(0, 1)))
    roi = Roi(
        int(z_indices[0]),
        int(z_indices[-1]) + 1,
        int(y_indices[0]),
        int(y_indices[-1]) + 1,
        int(x_indices[0]),
        int(x_indices[-1]) + 1,
    )
    # Copy only the compact local proposal. The center-only helper currently
    # returns a full volume, which becomes eligible for release immediately
    # after this crop instead of being retained once per candidate.
    return roi, np.asarray(mask[roi.slices], dtype=bool).copy()


def crop_nonzero_inside_roi(
    mask: np.ndarray, container: Roi
) -> tuple[Roi, np.ndarray]:
    """Crop one already-local mask and retain its global coordinate system."""

    local_roi, cropped = crop_nonzero(mask)
    return Roi(
        container.z0 + local_roi.z0,
        container.z0 + local_roi.z1,
        container.y0 + local_roi.y0,
        container.y0 + local_roi.y1,
        container.x0 + local_roi.x0,
        container.x0 + local_roi.x1,
    ), cropped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cell-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--z-scale", type=float, default=1.0)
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
    parser.add_argument("--center-body-close-radius-pixels", type=int, default=2)
    parser.add_argument("--center-body-min-slice-area", type=int, default=20)
    parser.add_argument("--center-body-seed-tolerance-pixels", type=float, default=20.0)
    parser.add_argument("--center-body-propagation-dilation-pixels", type=int, default=3)
    parser.add_argument("--center-body-min-overlap", type=float, default=0.12)
    parser.add_argument("--center-body-min-area-ratio", type=float, default=0.15)
    parser.add_argument("--center-body-max-area-ratio", type=float, default=4.0)
    parser.add_argument("--center-body-min-axial-evidence-fraction", type=float, default=0.30)
    parser.add_argument(
        "--candidate-axial-seed-fallback-enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--candidate-axial-seed-fallback-fraction",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--candidate-safe-geometry-fallback-enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--candidate-safe-geometry-fallback-scale",
        type=float,
        default=0.60,
    )
    parser.add_argument(
        "--candidate-local-evidence-fallback-enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--candidate-local-evidence-roi-scale",
        type=float,
        default=1.50,
    )
    parser.add_argument(
        "--candidate-local-evidence-low-percentile",
        type=float,
        default=65.0,
    )
    parser.add_argument(
        "--candidate-local-evidence-high-percentile",
        type=float,
        default=90.0,
    )
    parser.add_argument(
        "--candidate-local-evidence-min-positive-voxels",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--candidate-local-evidence-min-slice-area-fraction",
        type=float,
        default=0.08,
    )
    parser.add_argument(
        "--candidate-adaptive-evidence-controller-enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--candidate-adaptive-evidence-target-prior-occupancy",
        type=float,
        default=0.75,
    )
    parser.add_argument(
        "--candidate-adaptive-evidence-min-occupancy-gain",
        type=float,
        default=0.03,
    )
    parser.add_argument(
        "--candidate-adaptive-evidence-max-shell-leakage",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--candidate-adaptive-evidence-min-interior-contrast-support",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--candidate-adaptive-evidence-max-added-neighbor-overlap",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-xy-sigma",
        type=float,
        default=1.20,
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-z-sigma",
        type=float,
        default=0.60,
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-prior-scale",
        type=float,
        default=1.00,
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-shell-scale",
        type=float,
        default=1.35,
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-close-radius-pixels",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--ownership-axial-taper-enabled",
        action="store_true",
        default=False,
        help=(
            "Shrink each final instance's Z tail slices to its own measured "
            "edge isolevel instead of leaving a flat cap. Default off."
        ),
    )
    parser.add_argument(
        "--reconciliation-connected-body-enabled",
        action="store_true",
        default=False,
        help=(
            "Group every candidate whose accepted body lies in one connected "
            "foreground component into a single instance. Default off."
        ),
    )
    parser.add_argument(
        "--ownership-axial-taper-all-slices",
        action="store_true",
        default=False,
        help=(
            "Apply the taper isolevel to every slice instead of only the two "
            "end slices. Measured to cost object recall on sparse CE slices."
        ),
    )
    parser.add_argument(
        "--ownership-axial-taper-level-source",
        choices=("completion_threshold", "outline_median"),
        default="completion_threshold",
    )
    parser.add_argument(
        "--candidate-adaptive-evidence-core-quality-gate-enabled",
        action="store_true",
        default=False,
        help=(
            "Let only the frame's own bright-core class descend the evidence "
            "relaxation ladder. Default off keeps existing output."
        ),
    )
    parser.add_argument(
        "--candidate-adaptive-evidence-core-percentile",
        type=float,
        default=75.0,
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-half-max-enabled",
        action="store_true",
        default=False,
        help=(
            "Replace the shell triangle rule with the candidate's own "
            "core-to-halo half maximum. Default off keeps existing output."
        ),
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-core-percentile",
        type=float,
        default=50.0,
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-background-percentile",
        type=float,
        default=25.0,
    )
    parser.add_argument(
        "--candidate-raw-intensity-completion-half-max-fraction",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--ownership-axial-tail-trim-enabled",
        action="store_true",
        default=False,
        help=(
            "Keep only the data-adaptive main Z body of each final ownership "
            "label; disabled by default"
        ),
    )
    parser.add_argument(
        "--surface-continuous-bound-v3-sidecar-enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--irregular-support-sidecar-enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument("--irregular-support-sidecar", type=Path)
    parser.add_argument(
        "--irregular-support-halo-completion-enabled",
        action="store_true",
        default=False,
        help=(
            "Grow proposal support through a candidate-local raw-intensity "
            "halo without using a PCA shape gate; disabled by default"
        ),
    )
    parser.add_argument(
        "--surface-continuous-bound-v3-evidence-only-enabled",
        action="store_true",
        default=False,
        help=(
            "Mark validated irregular/halo sources so the display-only "
            "continuous surface does not clip them back to a PCA ellipsoid"
        ),
    )
    parser.add_argument(
        "--audit-no-output",
        action="store_true",
        default=False,
        help=(
            "Run the complete proposal, reconciliation and ownership pipeline "
            "without creating TIFF, NPZ or CSV products"
        ),
    )
    parser.add_argument("--upper-bound-scale", type=float, default=1.0)
    parser.add_argument("--multi-instance-enabled", action="store_true", default=False)
    parser.add_argument("--competitive-ownership-enabled", action="store_true", default=False)
    parser.add_argument("--reconciliation-enabled", action="store_true", default=False)
    parser.add_argument("--reconciliation-diagnostic-only", action="store_true", default=False)
    parser.add_argument("--reconciliation-apply", action="store_true", default=False)
    parser.add_argument("--reconciliation-min-evidence-iou", type=float, default=0.95)
    parser.add_argument("--reconciliation-min-evidence-containment", type=float, default=0.98)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    center_only.validate_args(args)
    if not args.multi_instance_enabled:
        raise ValueError("Multi-instance FineShape is default-off; pass --multi-instance-enabled")
    if not args.competitive_ownership_enabled:
        raise ValueError("Multi-instance output requires --competitive-ownership-enabled")
    if args.upper_bound_scale <= 0.0 or not np.isfinite(args.upper_bound_scale):
        raise ValueError("upper_bound_scale must be finite and positive")
    validate_candidate_axial_seed_fallback(args)
    validate_candidate_local_evidence_fallback(args)
    validate_candidate_adaptive_evidence_controller(args)
    validate_candidate_safe_geometry_fallback(args)
    validate_candidate_raw_intensity_completion(args)
    if args.irregular_support_sidecar_enabled and args.irregular_support_sidecar is None:
        raise ValueError(
            "--irregular-support-sidecar-enabled requires --irregular-support-sidecar"
        )
    if (
        args.surface_continuous_bound_v3_evidence_only_enabled
        and not args.surface_continuous_bound_v3_sidecar_enabled
    ):
        raise ValueError(
            "Evidence-only continuous surface requires "
            "--surface-continuous-bound-v3-sidecar-enabled"
        )
    for name in ("reconciliation_min_evidence_iou", "reconciliation_min_evidence_containment"):
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between zero and one")
    if args.reconciliation_apply and (
        not args.reconciliation_enabled or args.reconciliation_diagnostic_only
    ):
        raise ValueError(
            "Reconciliation apply requires --reconciliation-enabled without diagnostic-only"
        )


def validate_candidate_axial_seed_fallback(args: argparse.Namespace) -> None:
    """Validate the opt-in retry without changing the default-off path."""

    if not args.candidate_axial_seed_fallback_enabled:
        return
    normal_fraction = float(args.center_body_min_axial_evidence_fraction)
    fallback_fraction = float(args.candidate_axial_seed_fallback_fraction)
    if (
        not np.isfinite(fallback_fraction)
        or fallback_fraction < 0.0
        or fallback_fraction >= normal_fraction
    ):
        raise ValueError(
            "candidate_axial_seed_fallback_fraction must be finite and in "
            "[0, center_body_min_axial_evidence_fraction); 0.20 is the "
            "recommended Pavac late-frame starting value"
        )


def validate_candidate_safe_geometry_fallback(args: argparse.Namespace) -> None:
    """Validate the explicit last-resort geometry without enabling it implicitly."""

    if not args.candidate_safe_geometry_fallback_enabled:
        return
    scale = float(args.candidate_safe_geometry_fallback_scale)
    if not np.isfinite(scale) or scale <= 0.0 or scale > 1.0:
        raise ValueError(
            "candidate_safe_geometry_fallback_scale must be finite and in (0, 1]"
        )


def validate_candidate_local_evidence_fallback(args: argparse.Namespace) -> None:
    """Validate the opt-in per-candidate threshold retry."""

    if not args.candidate_local_evidence_fallback_enabled:
        return
    roi_scale = float(args.candidate_local_evidence_roi_scale)
    low_percentile = float(args.candidate_local_evidence_low_percentile)
    high_percentile = float(args.candidate_local_evidence_high_percentile)
    min_positive = int(args.candidate_local_evidence_min_positive_voxels)
    area_fraction = float(args.candidate_local_evidence_min_slice_area_fraction)
    if not np.isfinite(roi_scale) or roi_scale < 1.0 or roi_scale > 4.0:
        raise ValueError(
            "candidate_local_evidence_roi_scale must be finite and in [1, 4]"
        )
    if (
        not np.isfinite(low_percentile)
        or not np.isfinite(high_percentile)
        or low_percentile < 0.0
        or high_percentile > 100.0
        or low_percentile >= high_percentile
    ):
        raise ValueError(
            "candidate-local evidence percentiles must satisfy "
            "0 <= low < high <= 100"
        )
    if min_positive < 1:
        raise ValueError(
            "candidate_local_evidence_min_positive_voxels must be positive"
        )
    if not np.isfinite(area_fraction) or area_fraction <= 0.0 or area_fraction > 1.0:
        raise ValueError(
            "candidate_local_evidence_min_slice_area_fraction must be in (0, 1]"
        )


def validate_candidate_adaptive_evidence_controller(
    args: argparse.Namespace,
) -> None:
    """Validate the default-off controller's dimensionless safety ratios."""

    if not args.candidate_adaptive_evidence_controller_enabled:
        return
    values = {
        "candidate_adaptive_evidence_target_prior_occupancy": (
            float(args.candidate_adaptive_evidence_target_prior_occupancy),
            False,
        ),
        "candidate_adaptive_evidence_min_occupancy_gain": (
            float(args.candidate_adaptive_evidence_min_occupancy_gain),
            True,
        ),
        "candidate_adaptive_evidence_max_shell_leakage": (
            float(args.candidate_adaptive_evidence_max_shell_leakage),
            True,
        ),
        "candidate_adaptive_evidence_min_interior_contrast_support": (
            float(args.candidate_adaptive_evidence_min_interior_contrast_support),
            True,
        ),
        "candidate_adaptive_evidence_max_added_neighbor_overlap": (
            float(args.candidate_adaptive_evidence_max_added_neighbor_overlap),
            True,
        ),
    }
    for name, (value, allow_zero) in values.items():
        lower_ok = value >= 0.0 if allow_zero else value > 0.0
        if not np.isfinite(value) or not lower_ok or value > 1.0:
            interval = "[0, 1]" if allow_zero else "(0, 1]"
            raise ValueError(f"{name} must be finite and in {interval}")


def validate_candidate_raw_intensity_completion(
    args: argparse.Namespace,
) -> None:
    """Validate the opt-in raw-brightness boundary completion path."""

    if not args.candidate_raw_intensity_completion_enabled:
        return
    xy_sigma = float(args.candidate_raw_intensity_completion_xy_sigma)
    z_sigma = float(args.candidate_raw_intensity_completion_z_sigma)
    prior_scale = float(args.candidate_raw_intensity_completion_prior_scale)
    shell_scale = float(args.candidate_raw_intensity_completion_shell_scale)
    close_radius = int(
        args.candidate_raw_intensity_completion_close_radius_pixels
    )
    if not np.isfinite(xy_sigma) or xy_sigma < 0.0:
        raise ValueError(
            "candidate_raw_intensity_completion_xy_sigma must be finite and nonnegative"
        )
    if not np.isfinite(z_sigma) or z_sigma < 0.0:
        raise ValueError(
            "candidate_raw_intensity_completion_z_sigma must be finite and nonnegative"
        )
    if not np.isfinite(prior_scale) or prior_scale <= 0.0:
        raise ValueError(
            "candidate_raw_intensity_completion_prior_scale must be finite and positive"
        )
    if not np.isfinite(shell_scale) or shell_scale <= prior_scale:
        raise ValueError(
            "candidate_raw_intensity_completion_shell_scale must be larger than prior scale"
        )
    if close_radius < 0:
        raise ValueError(
            "candidate_raw_intensity_completion_close_radius_pixels cannot be negative"
        )
    if not getattr(
        args, "candidate_raw_intensity_completion_half_max_enabled", False
    ):
        return
    core_percentile = float(getattr(args, "candidate_raw_intensity_completion_core_percentile", 50.0))
    background_percentile = float(
        args.candidate_raw_intensity_completion_background_percentile
    )
    half_max_fraction = float(
        args.candidate_raw_intensity_completion_half_max_fraction
    )
    if not 0.0 <= core_percentile <= 100.0:
        raise ValueError(
            "candidate_raw_intensity_completion_core_percentile must be within 0..100"
        )
    if not 0.0 <= background_percentile <= 100.0:
        raise ValueError(
            "candidate_raw_intensity_completion_background_percentile must be within 0..100"
        )
    if background_percentile >= core_percentile:
        raise ValueError(
            "candidate_raw_intensity_completion_background_percentile must be below "
            "the core percentile"
        )
    if not 0.0 < half_max_fraction < 1.0:
        raise ValueError(
            "candidate_raw_intensity_completion_half_max_fraction must be within 0..1"
        )


def _row_float(row: dict[str, str], names: tuple[str, ...], default: float | None = None) -> float:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            parsed = float(value)
            if not np.isfinite(parsed):
                raise ValueError(f"Non-finite {name}: {value!r}")
            return parsed
    if default is not None:
        return float(default)
    raise ValueError(f"Missing required numeric field: {'/'.join(names)}")


def read_candidates(path: Path) -> tuple[list[str], list[Candidate]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or ())
        rows = [dict(row) for row in reader]
    if not rows:
        raise RuntimeError(f"Cell Lumen CSV contains no candidates: {path}")
    candidates: list[Candidate] = []
    seen_names: set[str] = set()
    for source_index, row in enumerate(rows, start=1):
        name = str(row.get("name") or f"cell_{source_index:04d}")
        if name in seen_names:
            raise RuntimeError(f"Duplicate Cell Lumen candidate name: {name}")
        seen_names.add(name)
        radius_a = _row_float(row, ("majorRadius", "aRadius", "radiusA"))
        radius_b = _row_float(row, ("bRadius", "radiusB"), radius_a)
        radius_c = _row_float(row, ("minorRadius", "cRadius", "radiusC"))
        if min(radius_a, radius_b, radius_c) <= 0.0:
            raise RuntimeError(f"Candidate {name} has a non-positive radius")
        candidates.append(Candidate(
            source_index=source_index,
            name=name,
            row=row,
            x=_row_float(row, ("x", "center_x")),
            y=_row_float(row, ("y", "center_y")),
            z=_row_float(row, ("z", "center_z")),
            radius_a=radius_a,
            radius_b=radius_b,
            radius_c=radius_c,
            theta_x=_row_float(row, ("theta_x", "thetaX"), 0.0),
            theta_y=_row_float(row, ("theta_y", "thetaY"), 0.0),
            theta_z=_row_float(row, ("theta_z", "thetaZ"), 0.0),
        ))
    return fieldnames, candidates


def _sidecar_int(row: dict[str, str], name: str) -> int:
    raw_value = row.get(name)
    if raw_value in (None, ""):
        raise ValueError(f"Irregular support sidecar is missing {name}")
    value = float(raw_value)
    if not np.isfinite(value) or not value.is_integer():
        raise ValueError(
            f"Irregular support sidecar {name} must be an integer, found {raw_value!r}"
        )
    return int(value)


def load_irregular_support_sidecar(
    path: Path,
    expected_shape: tuple[int, int, int],
    expected_frame: str,
    candidate_names: set[str],
) -> dict[str, IrregularSupportEntry]:
    """Read strict versioned RLE; any stale/corrupt file fails as one unit."""

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "schema_version", "frame", "z_slices", "rows", "cols",
            "cell_name", "merged_label", "support_voxels", "run_count",
            "z", "y", "x0", "x1",
        }
        if not required.issubset(set(reader.fieldnames or ())):
            missing = sorted(required - set(reader.fieldnames or ()))
            raise ValueError(
                f"Irregular support sidecar missing columns: {','.join(missing)}"
            )
        rows = [dict(row) for row in reader]
    if not rows:
        return {}

    z_slices, image_rows, image_cols = expected_shape
    grouped: dict[str, list[tuple[int, int, int, int]]] = {}
    metadata: dict[str, tuple[int, int, int]] = {}
    merged_label_owners: dict[int, str] = {}
    for row in rows:
        if row.get("schema_version") != IRREGULAR_SUPPORT_SCHEMA:
            raise ValueError(
                "Irregular support sidecar schema mismatch: "
                f"{row.get('schema_version')!r}"
            )
        if row.get("frame") != expected_frame:
            raise ValueError(
                "Irregular support sidecar frame mismatch: "
                f"expected {expected_frame!r}, found {row.get('frame')!r}"
            )
        dimensions = (
            _sidecar_int(row, "z_slices"),
            _sidecar_int(row, "rows"),
            _sidecar_int(row, "cols"),
        )
        if dimensions != expected_shape:
            raise ValueError(
                "Irregular support sidecar volume mismatch: "
                f"expected {expected_shape}, found {dimensions}"
            )
        name = str(row.get("cell_name") or "")
        if not name or name not in candidate_names:
            raise ValueError(
                f"Irregular support sidecar has stale candidate {name!r}"
            )
        merged_label = _sidecar_int(row, "merged_label")
        support_voxels = _sidecar_int(row, "support_voxels")
        run_count = _sidecar_int(row, "run_count")
        if merged_label <= 0 or support_voxels <= 0 or run_count <= 0:
            raise ValueError("Irregular support metadata must be positive")
        previous_owner = merged_label_owners.setdefault(merged_label, name)
        if previous_owner != name:
            raise ValueError(
                f"Irregular support merged label {merged_label} has multiple owners"
            )
        previous_metadata = metadata.setdefault(
            name, (merged_label, support_voxels, run_count)
        )
        if previous_metadata != (merged_label, support_voxels, run_count):
            raise ValueError(
                f"Irregular support metadata changed within candidate {name!r}"
            )
        z = _sidecar_int(row, "z")
        y = _sidecar_int(row, "y")
        x0 = _sidecar_int(row, "x0")
        x1 = _sidecar_int(row, "x1")
        if not (
            0 <= z < z_slices and 0 <= y < image_rows and
            0 <= x0 <= x1 < image_cols
        ):
            raise ValueError(
                f"Irregular support run is outside volume: {(z, y, x0, x1)}"
            )
        grouped.setdefault(name, []).append((z, y, x0, x1))

    entries: dict[str, IrregularSupportEntry] = {}
    for name, runs in grouped.items():
        merged_label, expected_voxels, expected_runs = metadata[name]
        if len(runs) != expected_runs:
            raise ValueError(
                f"Irregular support run count mismatch for {name!r}: "
                f"expected {expected_runs}, found {len(runs)}"
            )
        z0 = min(run[0] for run in runs)
        z1 = max(run[0] for run in runs) + 1
        y0 = min(run[1] for run in runs)
        y1 = max(run[1] for run in runs) + 1
        x0 = min(run[2] for run in runs)
        x1 = max(run[3] for run in runs) + 1
        roi = Roi(z0, z1, y0, y1, x0, x1)
        mask = np.zeros(roi.shape, dtype=bool)
        for z, y, run_x0, run_x1 in runs:
            target = mask[z - z0, y - y0, run_x0 - x0:run_x1 - x0 + 1]
            if np.any(target):
                raise ValueError(
                    f"Irregular support has overlapping RLE runs for {name!r}"
                )
            target[...] = True
        measured_voxels = int(np.count_nonzero(mask))
        if measured_voxels != expected_voxels:
            raise ValueError(
                f"Irregular support voxel count mismatch for {name!r}: "
                f"expected {expected_voxels}, found {measured_voxels}"
            )
        entries[name] = IrregularSupportEntry(
            candidate_name=name,
            merged_label=merged_label,
            voxel_count=measured_voxels,
            roi=roi,
            mask=mask,
        )
    return entries


def build_irregular_support_proposal(
    candidate: Candidate,
    support: IrregularSupportEntry,
    z_scale: float,
) -> Proposal:
    """Use the accepted connected support without an ellipsoid shape gate."""

    if candidate.name != support.candidate_name:
        raise ValueError("Irregular support candidate identity mismatch")
    zz, yy, xx = np.indices(support.roi.shape, dtype=np.float32)
    physical_distance = np.sqrt(
        (xx + support.roi.x0 - candidate.x) ** 2
        + (yy + support.roi.y0 - candidate.y) ** 2
        + ((zz + support.roi.z0 - candidate.z) * z_scale) ** 2
    )
    # Exact image support wins ownership against a fallback ellipsoid wherever
    # they overlap; the tiny distance term keeps deterministic ordering if two
    # independently validated supports ever touch after later extensions.
    score = np.full(support.roi.shape, np.inf, dtype=np.float32)
    score[support.mask] = -2.0 + physical_distance[support.mask] * 1.0e-6
    return Proposal(
        candidate=candidate,
        evidence_roi=support.roi,
        evidence=support.mask.copy(),
        segmentation_roi=support.roi,
        union=support.mask.copy(),
        score=score,
        candidate_axial_seed_fallback_used=False,
        candidate_axial_seed_normal_fraction=float("nan"),
        candidate_axial_seed_fallback_fraction=float("nan"),
        candidate_axial_seed_applied_fraction=float("nan"),
        irregular_support_sidecar_used=True,
        irregular_support_merged_label=support.merged_label,
    )


def rotation_matrix(candidate: Candidate) -> np.ndarray:
    cx, sx = np.cos(candidate.theta_x), np.sin(candidate.theta_x)
    cy, sy = np.cos(candidate.theta_y), np.sin(candidate.theta_y)
    cz, sz = np.cos(candidate.theta_z), np.sin(candidate.theta_z)
    return np.asarray([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ], dtype=np.float64)


def rotated_ellipsoid_upper_bound(
    shape: tuple[int, int, int],
    candidate: Candidate,
    z_scale: float,
    upper_bound_scale: float,
) -> tuple[Roi, np.ndarray, np.ndarray]:
    """Return one local PCA ellipsoid in Cell Lumen's scaled-Z coordinates."""

    z_count, rows, cols = shape
    maximum_radius = max(candidate.radius_a, candidate.radius_b, candidate.radius_c)
    raw_z_radius = maximum_radius * upper_bound_scale / z_scale
    z0 = max(0, int(np.floor(candidate.z - raw_z_radius - 1)))
    z1 = min(z_count, int(np.ceil(candidate.z + raw_z_radius + 1)) + 1)
    y0 = max(0, int(np.floor(candidate.y - maximum_radius * upper_bound_scale - 1)))
    y1 = min(rows, int(np.ceil(candidate.y + maximum_radius * upper_bound_scale + 1)) + 1)
    x0 = max(0, int(np.floor(candidate.x - maximum_radius * upper_bound_scale - 1)))
    x1 = min(cols, int(np.ceil(candidate.x + maximum_radius * upper_bound_scale + 1)) + 1)
    roi = Roi(z0, z1, y0, y1, x0, x1)
    if roi.is_empty():
        raise RuntimeError(f"Candidate {candidate.name} lies outside the TIFF volume")
    zz, yy, xx = np.indices((z1 - z0, y1 - y0, x1 - x0), dtype=np.float64)
    world = np.stack((
        xx + x0 - candidate.x,
        yy + y0 - candidate.y,
        (zz + z0 - candidate.z) * z_scale,
    ), axis=-1)
    local = world @ rotation_matrix(candidate)
    normalized = np.sqrt(
        (local[..., 0] / (candidate.radius_a * upper_bound_scale)) ** 2
        + (local[..., 1] / (candidate.radius_b * upper_bound_scale)) ** 2
        + (local[..., 2] / (candidate.radius_c * upper_bound_scale)) ** 2
    )
    local_upper = normalized <= 1.0
    return roi, local_upper, normalized.astype(np.float32)


def smooth_raw_intensity_for_completion(
    raw: np.ndarray,
    xy_sigma: float,
    z_sigma: float,
) -> np.ndarray:
    """Return a small anisotropic blur without introducing a SciPy dependency."""

    smoothed_xy = np.stack([
        cv2.GaussianBlur(
            raw_slice.astype(np.float32),
            (0, 0),
            float(xy_sigma),
            float(xy_sigma),
            borderType=cv2.BORDER_REPLICATE,
        )
        if xy_sigma > 0.0
        else raw_slice.astype(np.float32)
        for raw_slice in raw
    ])
    if z_sigma <= 0.0 or raw.shape[0] <= 1:
        return smoothed_xy

    radius = max(1, int(np.ceil(4.0 * float(z_sigma))))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / float(z_sigma)) ** 2)
    weights /= np.sum(weights)
    padded = np.pad(
        smoothed_xy,
        ((radius, radius), (0, 0), (0, 0)),
        mode="reflect" if raw.shape[0] > 1 else "edge",
    )
    smoothed = np.zeros_like(smoothed_xy, dtype=np.float32)
    for offset, weight in enumerate(weights):
        smoothed += np.float32(weight) * padded[
            offset:offset + raw.shape[0]
        ]
    return smoothed


def triangle_intensity_threshold(
    values: np.ndarray,
    raw: np.ndarray,
) -> float:
    """Choose one candidate-local threshold from its histogram geometry.

    OpenCV's triangle rule locates the histogram tail-to-mode separation. It
    does not require a configured intensity, percentile, frame number or data
    set name. Integer TIFFs use their native bit range, which keeps uint8 CE
    behavior exact while still allowing uint16 input through the same 256-bin
    deterministic rule.
    """

    samples = np.asarray(values, dtype=np.float32).reshape(-1)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        raise RuntimeError("Raw-intensity completion shell has no finite voxels")
    sample_min = float(np.min(samples))
    sample_max = float(np.max(samples))
    if sample_max <= sample_min + 1.0e-12:
        return sample_min

    if np.issubdtype(raw.dtype, np.integer):
        limits = np.iinfo(raw.dtype)
        scale_low = float(limits.min)
        scale_high = float(limits.max)
    else:
        finite_raw = np.asarray(raw, dtype=np.float32)
        finite_raw = finite_raw[np.isfinite(finite_raw)]
        if finite_raw.size == 0:
            raise RuntimeError("Raw-intensity completion TIFF has no finite voxels")
        scale_low = float(np.min(finite_raw))
        scale_high = float(np.max(finite_raw))
    if scale_high <= scale_low + 1.0e-12:
        return sample_min

    scaled = np.clip(
        np.rint((samples - scale_low) * (255.0 / (scale_high - scale_low))),
        0.0,
        255.0,
    ).astype(np.uint8)
    threshold_bin, _unused = cv2.threshold(
        scaled.reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE,
    )
    return scale_low + (
        float(threshold_bin) * (scale_high - scale_low) / 255.0
    )


def core_halo_half_max_threshold(
    local_intensity: np.ndarray,
    body: np.ndarray,
    halo: np.ndarray,
    core_percentile: float,
    background_percentile: float,
    half_max_fraction: float,
) -> float:
    """Return one candidate-local half-maximum between its core and its halo.

    The triangle rule separates a histogram tail from its mode, so in a crowded
    embryo it lands well above the real membrane and each accepted body ends up
    narrower than the object a human traces. A diffraction-blurred edge instead
    sits near the half point between the object's own interior brightness and
    the background immediately around it, which is what this rule measures.
    Both operands come from the candidate's own smoothed voxels: no percentile
    of the whole frame, configured intensity, frame number, data set name or
    reference segmentation is involved. NaN means the candidate cannot support
    the measurement and the caller keeps the existing triangle threshold.
    """

    body_values = local_intensity[body]
    halo_values = local_intensity[halo]
    if body_values.size == 0 or halo_values.size == 0:
        return float("nan")
    core = float(np.percentile(body_values, core_percentile))
    background = float(np.percentile(halo_values, background_percentile))
    if not np.isfinite(core) or not np.isfinite(background):
        return float("nan")
    if core <= background:
        # A candidate that is not brighter than its own surroundings has no
        # measurable edge; the caller must not widen it from noise.
        return float("nan")
    return background + half_max_fraction * (core - background)


def close_and_fill_completion_slices(
    mask: np.ndarray,
    radius: int,
) -> np.ndarray:
    """Close photon-scale XY gaps and fill enclosed holes on each raw Z slice."""

    result = np.empty_like(mask, dtype=bool)
    kernel = None
    if radius > 0:
        size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    for z_index, source_slice in enumerate(mask):
        closed = np.asarray(source_slice, dtype=np.uint8)
        if kernel is not None:
            closed = cv2.morphologyEx(
                closed,
                cv2.MORPH_CLOSE,
                kernel,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        # A zero pad guarantees a background flood-fill seed even if the local
        # ellipsoid is clipped by the TIFF boundary.
        flood = np.pad(closed, 1, mode="constant", constant_values=0)
        cv2.floodFill(flood, None, (0, 0), 1)
        holes = flood[1:-1, 1:-1] == 0
        result[z_index] = (closed != 0) | holes
    return result


def merge_raw_intensity_completion(
    proposal: Proposal,
    completion_roi: Roi,
    completion: np.ndarray,
    completion_score: np.ndarray,
    threshold: float,
    method: str = "triangle_local_histogram",
) -> None:
    """Union one local completion into a proposal without deleting evidence."""

    combined_roi = union_rois([proposal.segmentation_roi, completion_roi])
    combined_union = np.zeros(combined_roi.shape, dtype=bool)
    combined_score = np.full(combined_roi.shape, np.inf, dtype=np.float32)

    original_target = relative_slices(combined_roi, proposal.segmentation_roi)
    combined_union[original_target] = proposal.union
    np.copyto(
        combined_score[original_target],
        proposal.score,
        where=proposal.union,
    )
    original_voxels = int(np.count_nonzero(proposal.union))

    completion_target = relative_slices(combined_roi, completion_roi)
    existing_in_completion = combined_union[completion_target]
    added_voxels = int(np.count_nonzero(completion & ~existing_in_completion))
    combined_union[completion_target] |= completion
    np.minimum(
        combined_score[completion_target],
        completion_score,
        out=combined_score[completion_target],
        where=completion,
    )

    proposal.segmentation_roi = combined_roi
    proposal.union = combined_union
    proposal.score = combined_score
    proposal.candidate_raw_intensity_completion_used = added_voxels > 0
    proposal.candidate_raw_intensity_completion_threshold = float(threshold)
    proposal.candidate_raw_intensity_completion_original_voxels = original_voxels
    proposal.candidate_raw_intensity_completion_added_voxels = added_voxels
    proposal.candidate_raw_intensity_completion_method = method


def complete_proposals_from_raw_intensity(
    raw: np.ndarray,
    proposals: list[Proposal],
    args: argparse.Namespace,
) -> None:
    """Complete dim CE boundaries from raw brightness inside each PCA prior.

    Positive difference-of-Gaussians is excellent for locating a bright core,
    but a real cell's dim outer rim can have negative local contrast and is
    therefore unreachable by percentile relaxation alone. This opt-in pass
    keeps every measured voxel, estimates a new threshold independently from
    each candidate's raw-intensity histogram, and adds only supported voxels
    inside the original rotation-aware PCA body. Existing YAMLs remain exact
    because callers enter this function only when the explicit switch is on.
    """

    if not args.candidate_raw_intensity_completion_enabled:
        return
    smoothed = smooth_raw_intensity_for_completion(
        raw,
        float(args.candidate_raw_intensity_completion_xy_sigma),
        float(args.candidate_raw_intensity_completion_z_sigma),
    )
    prior_scale = float(args.candidate_raw_intensity_completion_prior_scale)
    shell_scale = float(args.candidate_raw_intensity_completion_shell_scale)
    close_radius = int(
        args.candidate_raw_intensity_completion_close_radius_pixels
    )
    for proposal in proposals:
        if proposal.irregular_support_sidecar_used:
            # The support sidecar already contains the accepted image body.
            # Raw completion is ellipsoid-bounded, so applying it here would
            # silently reintroduce the shape assumption this path removes.
            proposal.candidate_raw_intensity_completion_method = (
                "skipped_exact_irregular_support"
            )
            continue
        outer_roi, outer_mask, outer_score = rotated_ellipsoid_upper_bound(
            raw.shape,
            proposal.candidate,
            args.z_scale,
            shell_scale,
        )
        local_intensity = smoothed[outer_roi.slices]
        threshold = triangle_intensity_threshold(
            local_intensity[outer_mask],
            raw,
        )
        method = "triangle_local_histogram"
        # outer_score is normalized by shell_scale. Multiplication restores
        # distance in units of the candidate's unscaled PCA radii, which keeps
        # cross-candidate ownership scores comparable.
        base_distance = outer_score * np.float32(shell_scale)
        prior = base_distance <= np.float32(prior_scale)
        if getattr(
            args, "candidate_raw_intensity_completion_half_max_enabled", False
        ):
            body = np.zeros(outer_roi.shape, dtype=bool)
            body_roi = intersect_roi(outer_roi, proposal.segmentation_roi)
            if body_roi is not None:
                body[relative_slices(outer_roi, body_roi)] = proposal.union[
                    relative_slices(proposal.segmentation_roi, body_roi)
                ]
            halo = outer_mask & ~prior & ~body
            half_max = core_halo_half_max_threshold(
                local_intensity,
                body,
                halo,
                float(getattr(
                    args,
                    "candidate_raw_intensity_completion_core_percentile",
                    50.0,
                )),
                float(getattr(
                    args,
                    "candidate_raw_intensity_completion_background_percentile",
                    25.0,
                )),
                float(getattr(
                    args,
                    "candidate_raw_intensity_completion_half_max_fraction",
                    0.5,
                )),
            )
            if np.isfinite(half_max):
                # Only ever relax. A candidate whose own edge measurement lands
                # above the triangle threshold keeps the wider accepted body.
                threshold = min(threshold, half_max)
                method = "core_halo_half_max"
        completion = prior & (local_intensity >= threshold)
        completion = close_and_fill_completion_slices(
            completion,
            close_radius,
        ) & prior
        if not np.any(completion):
            proposal.candidate_raw_intensity_completion_threshold = threshold
            proposal.candidate_raw_intensity_completion_original_voxels = int(
                np.count_nonzero(proposal.union)
            )
            proposal.candidate_raw_intensity_completion_added_voxels = 0
            proposal.candidate_raw_intensity_completion_method = (
                f"{method}_empty"
            )
            continue
        completion_roi, compact_completion = crop_nonzero_inside_roi(
            completion,
            outer_roi,
        )
        compact_score = base_distance[
            relative_slices(outer_roi, completion_roi)
        ].copy()
        merge_raw_intensity_completion(
            proposal,
            completion_roi,
            compact_completion,
            compact_score,
            threshold,
            method,
        )


def expand_roi_by_physical_margin(
    roi: Roi,
    shape: tuple[int, int, int],
    xy_margin: int,
    z_margin: int,
) -> Roi:
    """Expand one compact proposal while staying inside the measured volume."""

    z_count, rows, cols = (int(value) for value in shape)
    return Roi(
        max(0, roi.z0 - int(z_margin)),
        min(z_count, roi.z1 + int(z_margin)),
        max(0, roi.y0 - int(xy_margin)),
        min(rows, roi.y1 + int(xy_margin)),
        max(0, roi.x0 - int(xy_margin)),
        min(cols, roi.x1 + int(xy_margin)),
    )


def support_lateral_thickness(mask: np.ndarray) -> float:
    """Estimate branch/body half-width from its own measured XY support."""

    slice_radii: list[float] = []
    for source_slice in np.asarray(mask, dtype=bool):
        if not np.any(source_slice):
            continue
        distance = cv2.distanceTransform(
            source_slice.astype(np.uint8),
            cv2.DIST_L2,
            cv2.DIST_MASK_PRECISE,
        )
        positive = distance[distance > 0.0]
        if positive.size:
            slice_radii.append(float(np.max(positive)))
    if not slice_radii:
        return 1.0
    # A high-but-robust slice radius follows the body width rather than its
    # length, so a long filament does not receive an unbounded search box.
    return max(1.0, float(np.percentile(slice_radii, 75.0)))


def adaptive_background_halo_threshold(
    local_intensity: np.ndarray,
    core: np.ndarray,
    border_width: int,
) -> tuple[float, float, float]:
    """Separate a fading body halo from its own local acquisition background.

    The threshold is an upper Tukey fence measured on the proposal's outer
    shell. It therefore follows camera noise and local haze instead of using a
    TIFF-bit-depth value, dataset name, frame number or annotation. The core's
    lower quartile is only a safety ceiling, never a shape prior.
    """

    values = np.asarray(local_intensity, dtype=np.float32)
    seed = np.asarray(core, dtype=bool)
    if values.shape != seed.shape or not np.any(seed):
        raise RuntimeError("Irregular halo completion requires nonempty aligned support")
    width = max(1, int(border_width))
    border = np.zeros(values.shape, dtype=bool)
    border[:, :width, :] = True
    border[:, -width:, :] = True
    border[:, :, :width] = True
    border[:, :, -width:] = True
    if values.shape[0] > 2:
        border[0] = True
        border[-1] = True
    background_samples = values[border & np.isfinite(values)]
    core_samples = values[seed & np.isfinite(values)]
    if background_samples.size < 8 or core_samples.size == 0:
        raise RuntimeError("Irregular halo completion has insufficient local samples")
    q25, background, q75 = (
        float(value)
        for value in np.percentile(background_samples, (25.0, 50.0, 75.0))
    )
    fence = q75 + 1.5 * max(0.0, q75 - q25)
    core_floor = float(np.percentile(core_samples, 25.0))
    if not np.isfinite(fence) or not np.isfinite(core_floor):
        raise RuntimeError("Irregular halo completion measured a nonfinite threshold")
    if core_floor <= background:
        # The seed is not distinguishable from its local shell. Keeping the
        # exact prior support is safer than manufacturing an exterior body.
        return float("inf"), background, core_floor
    # The working volume is float32. Advance by one representable float32 step
    # so a constant background value cannot compare equal after dtype casting.
    below_core = float(np.nextafter(np.float32(core_floor), np.float32(-np.inf)))
    above_background = float(
        np.nextafter(np.float32(background), np.float32(np.inf))
    )
    threshold = min(fence, below_core)
    threshold = max(threshold, above_background)
    return float(threshold), background, core_floor


def connected_hysteresis_from_support(
    support: np.ndarray,
    eligible: np.ndarray,
) -> np.ndarray:
    """Return the 26-connected eligible component anchored to exact support."""

    connected = np.asarray(support, dtype=bool).copy()
    allowed = np.asarray(eligible, dtype=bool) | connected
    if connected.shape != allowed.shape:
        raise ValueError("Irregular halo support and eligible masks must align")
    kernel = np.ones((3, 3), dtype=np.uint8)
    previous_count = -1
    while previous_count != int(np.count_nonzero(connected)):
        previous_count = int(np.count_nonzero(connected))
        lateral = np.stack(
            [
                cv2.dilate(source.astype(np.uint8), kernel).astype(bool)
                for source in connected
            ]
        )
        neighborhood = lateral.copy()
        neighborhood[1:] |= lateral[:-1]
        neighborhood[:-1] |= lateral[1:]
        connected |= allowed & neighborhood
    return connected


def touches_opposite_interior_xy_faces(
    component: np.ndarray,
    roi: Roi,
    volume_shape: tuple[int, int, int],
) -> bool:
    """Detect a weak foreground network that percolates through its search box."""

    _z_count, rows, cols = (int(value) for value in volume_shape)
    touches_y = (
        roi.y0 > 0
        and roi.y1 < rows
        and bool(np.any(component[:, 0, :]))
        and bool(np.any(component[:, -1, :]))
    )
    touches_x = (
        roi.x0 > 0
        and roi.x1 < cols
        and bool(np.any(component[:, :, 0]))
        and bool(np.any(component[:, :, -1]))
    )
    return touches_y or touches_x


def merge_irregular_support_halo(
    proposal: Proposal,
    completion_roi: Roi,
    completion: np.ndarray,
    completion_score: np.ndarray,
    threshold: float,
    background: float,
) -> None:
    """Union a raw connected halo and expose it as the continuous evidence."""

    combined_roi = union_rois([proposal.segmentation_roi, completion_roi])
    combined_union = np.zeros(combined_roi.shape, dtype=bool)
    combined_score = np.full(combined_roi.shape, np.inf, dtype=np.float32)
    original_target = relative_slices(combined_roi, proposal.segmentation_roi)
    combined_union[original_target] = proposal.union
    np.copyto(
        combined_score[original_target],
        proposal.score,
        where=proposal.union,
    )
    original_voxels = int(np.count_nonzero(proposal.union))
    original_z_slices = int(np.count_nonzero(np.any(proposal.union, axis=(1, 2))))

    completion_target = relative_slices(combined_roi, completion_roi)
    already_present = combined_union[completion_target]
    added_voxels = int(np.count_nonzero(completion & ~already_present))
    combined_union[completion_target] |= completion
    np.minimum(
        combined_score[completion_target],
        completion_score,
        out=combined_score[completion_target],
        where=completion,
    )

    proposal.segmentation_roi = combined_roi
    proposal.union = combined_union
    proposal.score = combined_score
    proposal.irregular_support_halo_completion_used = added_voxels > 0
    proposal.irregular_support_halo_completion_threshold = float(threshold)
    proposal.irregular_support_halo_completion_background = float(background)
    proposal.irregular_support_halo_completion_original_voxels = original_voxels
    proposal.irregular_support_halo_completion_added_voxels = added_voxels
    proposal.irregular_support_halo_completion_original_z_slices = original_z_slices
    proposal.irregular_support_halo_completion_final_z_slices = int(
        np.count_nonzero(np.any(combined_union, axis=(1, 2)))
    )
    proposal.irregular_support_halo_completion_method = (
        "local_background_hysteresis_26_connected"
        if added_voxels > 0
        else "local_background_hysteresis_no_growth"
    )


def complete_irregular_support_halos_from_raw_intensity(
    raw: np.ndarray,
    proposals: list[Proposal],
    args: argparse.Namespace,
) -> None:
    """Grow curved/branched bodies through significant fading raw halo pixels.

    This path has no PCA intersection. Search extent follows each proposal's
    measured lateral thickness, Z distance is converted through the configured
    physical scale, and publication requires 3D connectivity back to the
    existing support. The option is default-off so every older YAML remains
    byte compatible.
    """

    if not getattr(args, "irregular_support_halo_completion_enabled", False):
        return
    smoothed = smooth_raw_intensity_for_completion(
        raw,
        float(args.candidate_raw_intensity_completion_xy_sigma),
        float(args.candidate_raw_intensity_completion_z_sigma),
    )
    close_radius = int(args.candidate_raw_intensity_completion_close_radius_pixels)
    z_scale = max(float(args.z_scale), 1.0e-6)
    for proposal in proposals:
        thickness = support_lateral_thickness(proposal.union)
        xy_margin = max(2, int(np.ceil(3.0 * thickness)))
        z_margin = max(1, int(np.ceil(float(xy_margin) / z_scale)))
        search_roi = expand_roi_by_physical_margin(
            proposal.segmentation_roi,
            tuple(int(value) for value in raw.shape),
            xy_margin,
            z_margin,
        )
        local_core = np.zeros(search_roi.shape, dtype=bool)
        local_core[
            relative_slices(search_roi, proposal.segmentation_roi)
        ] = proposal.union
        local_intensity = smoothed[search_roi.slices]
        try:
            threshold, background, core_floor = adaptive_background_halo_threshold(
                local_intensity,
                local_core,
                max(1, int(np.ceil(thickness))),
            )
        except RuntimeError:
            proposal.irregular_support_halo_completion_method = (
                "local_background_hysteresis_insufficient_evidence"
            )
            continue
        if not np.isfinite(threshold):
            proposal.irregular_support_halo_completion_threshold = threshold
            proposal.irregular_support_halo_completion_background = background
            proposal.irregular_support_halo_completion_original_voxels = int(
                np.count_nonzero(proposal.union)
            )
            proposal.irregular_support_halo_completion_original_z_slices = int(
                np.count_nonzero(np.any(proposal.union, axis=(1, 2)))
            )
            proposal.irregular_support_halo_completion_final_z_slices = (
                proposal.irregular_support_halo_completion_original_z_slices
            )
            proposal.irregular_support_halo_completion_method = (
                "local_background_hysteresis_seed_not_above_shell"
            )
            continue
        def component_at(level: float) -> np.ndarray:
            eligible = np.isfinite(local_intensity) & (local_intensity >= level)
            if close_radius > 0:
                eligible = close_and_fill_completion_slices(
                    eligible,
                    close_radius,
                )
            return connected_hysteresis_from_support(local_core, eligible)

        completion = component_at(threshold)
        if touches_opposite_interior_xy_faces(
            completion,
            search_roi,
            tuple(int(value) for value in raw.shape),
        ):
            # A low weak threshold can connect camera texture across the whole
            # local box. Raise it only as far as needed to recover a bounded
            # component; this topology search adapts continuously between the
            # measured shell and the candidate's own lower-core intensity.
            low = float(threshold)
            high = max(low, float(core_floor))
            bounded: np.ndarray | None = None
            bounded_threshold = high
            for _iteration in range(10):
                probe = 0.5 * (low + high)
                candidate_component = component_at(probe)
                if touches_opposite_interior_xy_faces(
                    candidate_component,
                    search_roi,
                    tuple(int(value) for value in raw.shape),
                ):
                    low = probe
                else:
                    high = probe
                    bounded = candidate_component
                    bounded_threshold = probe
            if bounded is None:
                bounded = local_core.copy()
                bounded_threshold = float(core_floor)
            completion = bounded
            threshold = bounded_threshold
        compact_roi, compact_completion = crop_nonzero_inside_roi(
            completion,
            search_roi,
        )
        zz, yy, xx = np.indices(compact_roi.shape, dtype=np.float32)
        physical_distance = np.sqrt(
            (xx + compact_roi.x0 - proposal.candidate.x) ** 2
            + (yy + compact_roi.y0 - proposal.candidate.y) ** 2
            + ((zz + compact_roi.z0 - proposal.candidate.z) * z_scale) ** 2
        )
        compact_score = physical_distance / np.float32(max(thickness, 1.0))
        merge_irregular_support_halo(
            proposal,
            compact_roi,
            compact_completion,
            compact_score.astype(np.float32),
            threshold,
            background,
        )
        # Keep the surrounding acquisition shell only in the derived surface
        # operand. Scientific ownership remains compact, while Studio receives
        # enough raw background on every side to place a non-planar intensity
        # zero crossing instead of capping the cropped support at its ROI face.
        proposal.evidence_roi = search_roi
        proposal.evidence = completion.copy()


def build_proposal(
    raw: np.ndarray,
    contrast: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    candidate: Candidate,
    args: argparse.Namespace,
    prepared_support: PreparedCenterOnlySupport | None = None,
) -> Proposal:
    (
        evidence_global,
        _axial_evidence,
        _metrics,
        fallback_used,
        applied_axial_fraction,
    ) = center_only_body_with_candidate_axial_seed_fallback(
        contrast,
        low,
        high,
        candidate,
        args,
        prepared_support,
    )
    evidence_roi, evidence = crop_nonzero(evidence_global)
    upper_roi, upper_local, score_local = rotated_ellipsoid_upper_bound(
        raw.shape, candidate, args.z_scale, args.upper_bound_scale
    )
    segmentation_roi = intersect_roi(evidence_roi, upper_roi)
    if segmentation_roi is None:
        raise RuntimeError("TIFF evidence does not overlap the rotated PCA upper-bound ROI")
    evidence_segmentation = evidence[relative_slices(evidence_roi, segmentation_roi)]
    upper = upper_local[relative_slices(upper_roi, segmentation_roi)].copy()
    score = score_local[relative_slices(upper_roi, segmentation_roi)].copy()
    body = evidence_segmentation & upper
    if not np.any(body):
        raise RuntimeError("TIFF evidence does not overlap the rotated PCA upper bound")
    # Ownership needs only the accepted body and its normalized PCA score.
    # Cropping again after the evidence/PCA intersection prevents wide optical
    # evidence contours from keeping large all-false margins for hundreds of
    # candidates. The measured evidence itself stays separately compact for
    # reconciliation and the optional V3 display sidecar.
    accepted_roi, accepted_body = crop_nonzero_inside_roi(body, segmentation_roi)
    accepted_score = score[relative_slices(segmentation_roi, accepted_roi)].copy()
    # Pavac V1 intentionally stops at the measured body. The A549 protrusion
    # path remains available in its frozen V5 script; adding exterior growth to
    # crowded multi-cell fields requires a separate cross-instance validation.
    return Proposal(
        candidate=candidate,
        evidence_roi=evidence_roi,
        evidence=evidence,
        segmentation_roi=accepted_roi,
        union=accepted_body,
        score=accepted_score,
        candidate_axial_seed_fallback_used=fallback_used,
        candidate_axial_seed_normal_fraction=float(
            args.center_body_min_axial_evidence_fraction
        ),
        candidate_axial_seed_fallback_fraction=float(
            args.candidate_axial_seed_fallback_fraction
        ),
        candidate_axial_seed_applied_fraction=applied_axial_fraction,
        candidate_safe_geometry_fallback_used=False,
        candidate_safe_geometry_fallback_reason="",
        candidate_safe_geometry_fallback_confidence="measured",
    )


def build_candidate_local_evidence_proposal(
    raw: np.ndarray,
    contrast: np.ndarray,
    candidate: Candidate,
    args: argparse.Namespace,
    original_error: str,
) -> Proposal:
    """Retry one known evidence failure with thresholds measured near the cell.

    Some low-quality acquisitions contain strong camera edges that dominate
    frame-wide contrast percentiles even after the center detector correctly
    removes those edges. This opt-in retry estimates thresholds only inside a
    loose rotation-aware PCA neighborhood, then runs the same contour, axial
    continuity, hard upper-bound and competitive-ownership stages. It does not
    accept a disconnected bright point and it never changes the detector CSV.
    """

    search_scale = (
        float(args.upper_bound_scale)
        * float(args.candidate_local_evidence_roi_scale)
    )
    search_roi, search_mask, _ = rotated_ellipsoid_upper_bound(
        raw.shape,
        candidate,
        args.z_scale,
        search_scale,
    )
    local_contrast = np.asarray(contrast[search_roi.slices], dtype=np.float32)
    positive = local_contrast[(local_contrast > 0.0) & search_mask]
    if positive.size < int(args.candidate_local_evidence_min_positive_voxels):
        raise RuntimeError(
            "Candidate-local evidence neighborhood has too few positive contrast voxels"
        )
    low_threshold = float(np.percentile(
        positive,
        float(args.candidate_local_evidence_low_percentile),
    ))
    high_threshold = float(np.percentile(
        positive,
        float(args.candidate_local_evidence_high_percentile),
    ))
    local_low = (local_contrast >= low_threshold) & search_mask
    local_high = (local_contrast >= high_threshold) & search_mask

    # Scale the smallest accepted contour with the candidate's own PCA size.
    # This keeps weak small cells eligible without globally lowering the normal
    # 20-pixel A549/Pavac contour floor for every candidate in the frame.
    minimum_radius = min(
        candidate.radius_a,
        candidate.radius_b,
        candidate.radius_c,
    )
    scaled_min_area = int(round(
        np.pi
        * minimum_radius
        * minimum_radius
        * float(args.candidate_local_evidence_min_slice_area_fraction)
    ))
    local_min_slice_area = min(
        int(args.center_body_min_slice_area),
        max(3, scaled_min_area),
    )
    common_arguments = {
        "center_x": candidate.x - search_roi.x0,
        "center_y": candidate.y - search_roi.y0,
        "center_z": candidate.z - search_roi.z0,
        "close_radius": args.center_body_close_radius_pixels,
        "min_slice_area": local_min_slice_area,
        "seed_tolerance": args.center_body_seed_tolerance_pixels,
        "propagation_dilation": args.center_body_propagation_dilation_pixels,
        "min_overlap": args.center_body_min_overlap,
        "min_area_ratio": args.center_body_min_area_ratio,
        "max_area_ratio": args.center_body_max_area_ratio,
        "min_lateral_support_voxels": args.min_lateral_support_voxels,
        "local_density_radius": args.local_density_radius,
    }
    normal_fraction = float(args.center_body_min_axial_evidence_fraction)
    axial_fallback_used = False
    applied_fraction = normal_fraction
    try:
        body_local, _axial_evidence, _metrics = center_only.center_only_body(
            local_contrast,
            local_low,
            local_high,
            min_axial_evidence_fraction=normal_fraction,
            **common_arguments,
        )
    except RuntimeError as exc:
        if (
            not args.candidate_axial_seed_fallback_enabled
            or str(exc) != AXIAL_EVIDENCE_GATE_EMPTY_ERROR
        ):
            raise
        applied_fraction = float(args.candidate_axial_seed_fallback_fraction)
        body_local, _axial_evidence, _metrics = center_only.center_only_body(
            local_contrast,
            local_low,
            local_high,
            min_axial_evidence_fraction=applied_fraction,
            **common_arguments,
        )
        axial_fallback_used = True

    evidence_roi, evidence = crop_nonzero_inside_roi(body_local, search_roi)
    upper_roi, upper_local, score_local = rotated_ellipsoid_upper_bound(
        raw.shape,
        candidate,
        args.z_scale,
        args.upper_bound_scale,
    )
    segmentation_roi = intersect_roi(evidence_roi, upper_roi)
    if segmentation_roi is None:
        raise RuntimeError(
            "Candidate-local evidence does not overlap the rotated PCA upper-bound ROI"
        )
    evidence_segmentation = evidence[
        relative_slices(evidence_roi, segmentation_roi)
    ]
    upper = upper_local[relative_slices(upper_roi, segmentation_roi)]
    score = score_local[relative_slices(upper_roi, segmentation_roi)]
    body = evidence_segmentation & upper
    if not np.any(body):
        raise RuntimeError(
            "Candidate-local evidence does not overlap the rotated PCA upper bound"
        )
    accepted_roi, accepted_body = crop_nonzero_inside_roi(body, segmentation_roi)
    accepted_score = score[relative_slices(segmentation_roi, accepted_roi)].copy()
    return Proposal(
        candidate=candidate,
        evidence_roi=evidence_roi,
        evidence=evidence,
        segmentation_roi=accepted_roi,
        union=accepted_body,
        score=accepted_score,
        candidate_axial_seed_fallback_used=axial_fallback_used,
        candidate_axial_seed_normal_fraction=normal_fraction,
        candidate_axial_seed_fallback_fraction=float(
            args.candidate_axial_seed_fallback_fraction
        ),
        candidate_axial_seed_applied_fraction=applied_fraction,
        candidate_safe_geometry_fallback_used=False,
        candidate_safe_geometry_fallback_reason="",
        candidate_safe_geometry_fallback_confidence="locally_measured",
        candidate_local_evidence_fallback_used=True,
        candidate_local_evidence_low_threshold=low_threshold,
        candidate_local_evidence_high_threshold=high_threshold,
        candidate_local_evidence_original_error=original_error,
        error=original_error,
    )


def is_candidate_safe_geometry_fallback_error(exc: Exception) -> bool:
    """Return true only for measured-body failures with a safe geometric escape.

    Unknown exceptions still abort the frame. In particular, malformed input,
    invalid geometry and programming errors must never be hidden by the
    completeness fallback.
    """

    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc)
    return bool(
        message == AXIAL_EVIDENCE_GATE_EMPTY_ERROR
        or message == SUPPORTED_MEMBRANE_EMPTY_ERROR
        or message in ROTATED_BOUND_EMPTY_ERRORS
    )


def candidate_center_voxel(
    shape: tuple[int, int, int], candidate: Candidate
) -> tuple[int, int, int]:
    """Return the nearest in-volume ZYX voxel for a valid detected center."""

    z_count, rows, cols = shape
    if not (
        0.0 <= candidate.z <= z_count - 1
        and 0.0 <= candidate.y <= rows - 1
        and 0.0 <= candidate.x <= cols - 1
    ):
        raise RuntimeError(
            f"Candidate {candidate.name} center lies outside the TIFF volume"
        )
    return (
        int(np.clip(np.rint(candidate.z), 0, z_count - 1)),
        int(np.clip(np.rint(candidate.y), 0, rows - 1)),
        int(np.clip(np.rint(candidate.x), 0, cols - 1)),
    )


def build_candidate_safe_geometry_fallback(
    raw_shape: tuple[int, int, int],
    candidate: Candidate,
    reason: str,
    args: argparse.Namespace,
) -> Proposal:
    """Build a conservative rotation-aware PCA proposal for one known failure.

    This path intentionally does not pretend that missing local-contrast
    evidence was measured. It shrinks the original PCA prior, clips it to the
    TIFF bounds, marks it low confidence, and reserves the nearest detected
    center voxel with the best local ownership score. All other voxels still
    compete normally with neighboring measured and fallback proposals.
    """

    fallback_scale = (
        float(args.upper_bound_scale)
        * float(args.candidate_safe_geometry_fallback_scale)
    )
    roi, mask, score = rotated_ellipsoid_upper_bound(
        raw_shape,
        candidate,
        args.z_scale,
        fallback_scale,
    )
    center_z, center_y, center_x = candidate_center_voxel(raw_shape, candidate)
    center_local = (
        center_z - roi.z0,
        center_y - roi.y0,
        center_x - roi.x0,
    )
    # Very small or strongly anisotropic ellipsoids can miss the nearest voxel
    # after discretization. The detected center remains the most defensible
    # one-voxel anchor and prevents a valid CSV candidate from disappearing.
    mask[center_local] = True
    score[center_local] = -1.0
    if not np.any(mask):
        raise RuntimeError(
            f"Safe geometry fallback for {candidate.name} produced no in-volume voxel"
        )
    local_mask = np.asarray(mask, dtype=bool).copy()
    return Proposal(
        candidate=candidate,
        evidence_roi=roi,
        evidence=local_mask,
        segmentation_roi=roi,
        union=local_mask,
        score=np.asarray(score, dtype=np.float32),
        candidate_axial_seed_fallback_used=False,
        candidate_axial_seed_normal_fraction=float(
            args.center_body_min_axial_evidence_fraction
        ),
        candidate_axial_seed_fallback_fraction=float(
            args.candidate_axial_seed_fallback_fraction
        ),
        candidate_axial_seed_applied_fraction=float(
            args.center_body_min_axial_evidence_fraction
        ),
        candidate_safe_geometry_fallback_used=True,
        candidate_safe_geometry_fallback_reason=reason,
        candidate_safe_geometry_fallback_confidence=(
            SAFE_GEOMETRY_FALLBACK_CONFIDENCE
        ),
        error=reason,
    )


def build_candidate_proposal_with_safe_fallback(
    raw: np.ndarray,
    contrast: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    candidate: Candidate,
    args: argparse.Namespace,
    prepared_support: PreparedCenterOnlySupport | None = None,
) -> Proposal:
    """Keep exact default failure behavior and recover only when requested."""

    try:
        return build_proposal(
            raw,
            contrast,
            low,
            high,
            candidate,
            args,
            prepared_support,
        )
    except Exception as exc:
        original_exception = exc

    local_exception: Exception | None = None
    if (
        getattr(args, "candidate_local_evidence_fallback_enabled", False)
        and is_candidate_safe_geometry_fallback_error(original_exception)
    ):
        try:
            return build_candidate_local_evidence_proposal(
                raw,
                contrast,
                candidate,
                args,
                str(original_exception),
            )
        except Exception as exc:
            local_exception = exc

    if (
        not args.candidate_safe_geometry_fallback_enabled
        or not is_candidate_safe_geometry_fallback_error(original_exception)
    ):
        if local_exception is not None:
            raise local_exception
        raise original_exception
    fallback_reason = str(original_exception)
    if local_exception is not None:
        fallback_reason += f"; local evidence retry: {local_exception}"
    return build_candidate_safe_geometry_fallback(
        raw.shape,
        candidate,
        fallback_reason,
        args,
    )


def proposal_adaptive_evidence_ratios(
    proposal: Proposal,
    raw_shape: tuple[int, int, int],
    args: argparse.Namespace,
) -> tuple[float, float, float]:
    """Measure GT-blind occupancy, connected support and shell leakage.

    Evidence is the center-led contour body before the hard PCA crop. The
    accepted union is therefore evidence inside the rotated PCA prior. These
    dimensionless ratios compare one candidate only with its own measured body
    and prior, so cell size, frame size and dataset name never enter routing.
    """

    prior_roi, prior_mask, _score = rotated_ellipsoid_upper_bound(
        raw_shape,
        proposal.candidate,
        args.z_scale,
        args.upper_bound_scale,
    )
    prior_voxels = max(1, int(np.count_nonzero(prior_mask)))
    evidence_voxels = max(1, int(np.count_nonzero(proposal.evidence)))
    overlap = intersect_roi(proposal.evidence_roi, prior_roi)
    if overlap is None:
        supported_voxels = 0
    else:
        evidence_overlap = proposal.evidence[
            relative_slices(proposal.evidence_roi, overlap)
        ]
        prior_overlap = prior_mask[relative_slices(prior_roi, overlap)]
        supported_voxels = int(np.count_nonzero(evidence_overlap & prior_overlap))
    occupancy = int(np.count_nonzero(proposal.union)) / prior_voxels
    center_connected_support = supported_voxels / evidence_voxels
    # "Shell leakage" is intentionally narrow: it is the fraction of the
    # center-led contour evidence outside the rotated PCA prior. It cannot by
    # itself detect a contour that fills dim background inside that prior; the
    # separate interior-contrast guard below covers that failure mode.
    shell_leakage = 1.0 - center_connected_support
    return occupancy, center_connected_support, shell_leakage


def proposal_interior_contrast_support(
    proposal: Proposal,
    low: np.ndarray,
) -> float:
    """Measure accepted voxels backed by the current low-contrast mask."""

    accepted_voxels = max(1, int(np.count_nonzero(proposal.union)))
    low_inside = low[proposal.segmentation_roi.slices]
    return int(np.count_nonzero(proposal.union & low_inside)) / accepted_voxels


def proposal_added_neighbor_overlap(
    baseline: Proposal,
    current: Proposal,
    trial: Proposal,
    baseline_coverage: np.ndarray,
) -> float:
    """Return the fraction of newly proposed voxels claimed by a neighbor.

    Neighbor coverage is frozen at the normal baseline so candidate iteration
    order cannot change a decision. The current candidate's original proposal
    is subtracted explicitly; only added voxels are measured.
    """

    comparison_roi = union_rois([
        baseline.segmentation_roi,
        current.segmentation_roi,
        trial.segmentation_roi,
    ])
    current_mask = np.zeros(comparison_roi.shape, dtype=bool)
    current_mask[relative_slices(
        comparison_roi,
        current.segmentation_roi,
    )] = current.union
    trial_mask = np.zeros(comparison_roi.shape, dtype=bool)
    trial_mask[relative_slices(
        comparison_roi,
        trial.segmentation_roi,
    )] = trial.union
    added = trial_mask & ~current_mask
    added_voxels = int(np.count_nonzero(added))
    if added_voxels == 0:
        return 0.0

    own_baseline = np.zeros(comparison_roi.shape, dtype=np.int32)
    own_baseline[relative_slices(
        comparison_roi,
        baseline.segmentation_roi,
    )] = baseline.union.astype(np.int32)
    other_baseline = (
        baseline_coverage[comparison_roi.slices].astype(np.int32)
        - own_baseline
    ) > 0
    return int(np.count_nonzero(added & other_baseline)) / added_voxels


def proposal_post_adaptation_neighbor_overlap(
    baseline: Proposal,
    proposal: Proposal,
    final_coverage: np.ndarray,
) -> float:
    """QA simultaneous relaxations against the complete adapted proposal set."""

    comparison_roi = union_rois([
        baseline.segmentation_roi,
        proposal.segmentation_roi,
    ])
    baseline_mask = np.zeros(comparison_roi.shape, dtype=bool)
    baseline_mask[relative_slices(
        comparison_roi,
        baseline.segmentation_roi,
    )] = baseline.union
    proposal_mask = np.zeros(comparison_roi.shape, dtype=bool)
    proposal_mask[relative_slices(
        comparison_roi,
        proposal.segmentation_roi,
    )] = proposal.union
    added = proposal_mask & ~baseline_mask
    added_voxels = int(np.count_nonzero(added))
    if added_voxels == 0:
        return 0.0
    other_final = (
        final_coverage[comparison_roi.slices].astype(np.int32)
        - proposal_mask.astype(np.int32)
    ) > 0
    return int(np.count_nonzero(added & other_final)) / added_voxels


def candidate_core_contrast(proposal: Proposal, contrast: np.ndarray, percentile: float) -> float:
    """Return one candidate's own interior brightness from its accepted body."""

    if not np.any(proposal.union):
        return 0.0
    local = contrast[proposal.segmentation_roi.slices]
    return float(np.percentile(local[proposal.union], percentile))


def frame_core_quality_gate(
    proposals: list[Proposal],
    contrast: np.ndarray,
    percentile: float,
) -> tuple[np.ndarray, float]:
    """Split this frame's candidates into a bright-core and a dim-core class.

    A false or duplicated center underfills its PCA prior for exactly the same
    reason a real but dim cell does, so occupancy alone cannot tell them apart
    and the relaxation ladder grows both into cell-sized bodies. Measuring each
    candidate's own interior brightness and letting Otsu split that population
    adds a second, independent piece of evidence. Otsu is used because it reads
    the separation out of this frame's own histogram: no absolute intensity,
    percentile of a reference data set, frame number or data set name enters
    the decision, so the same rule transfers to another acquisition. A blocked
    candidate only keeps its measured baseline body; it is never deleted.
    """

    cores = np.asarray(
        [candidate_core_contrast(proposal, contrast, percentile) for proposal in proposals],
        dtype=np.float64,
    )
    maximum = float(cores.max()) if cores.size else 0.0
    if cores.size < 4 or maximum <= 0.0:
        # Too few candidates to describe a population; keep legacy behavior.
        return np.ones(cores.shape, dtype=bool), 0.0
    scaled = np.rint(cores * (255.0 / maximum)).astype(np.uint8)
    threshold_bin, _unused = cv2.threshold(
        scaled.reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    # OpenCV's own binarization keeps values strictly above the returned
    # threshold, so the dim class must be compared the same way. Using >= here
    # would leave the brightest dim-class candidate on the bright side.
    allowed = scaled > int(threshold_bin)
    return allowed, float(threshold_bin) * maximum / 255.0



_PROGRESS_LAST = [0.0]


def report_progress(stage: str, done: int, total: int, *, every: float = 0.8) -> None:
    """Print how far a long per candidate stage has got.

    Purely informational. The GUI streams this script's stdout into the busy
    dialog, and without it a late frame with hundreds of candidates sat silent
    for a long time with nothing to show the user it was still working.
    """

    now = time.monotonic()
    finished = done >= total
    if not finished and now - _PROGRESS_LAST[0] < every:
        return
    _PROGRESS_LAST[0] = now
    print(f"{stage}: {done}/{total}", flush=True)


def build_candidate_adaptive_evidence_proposals(
    raw: np.ndarray,
    contrast: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    candidates: list[Candidate],
    args: argparse.Namespace,
    prepared_support: PreparedCenterOnlySupport,
) -> tuple[list[Proposal], list[dict[str, object]]]:
    """Adapt underfilled candidates through one finite GT-blind ladder.

    The exact normal proposal is always built first and remains the fallback.
    Lower percentile masks are tried only for a candidate whose accepted
    evidence underfills its own PCA prior. A trial is kept only when occupancy
    grows enough and neither shell leakage nor added overlap crosses the
    configured safety bound. No detector candidate can be deleted here.
    """

    baseline_proposals: list[Proposal] = []
    candidate_total = len(candidates)
    failures: list[dict[str, object]] = []
    for candidate_index, candidate in enumerate(candidates, start=1):
        report_progress("FineShape candidate bodies", candidate_index, candidate_total)
        try:
            baseline_proposals.append(build_candidate_proposal_with_safe_fallback(
                raw,
                contrast,
                low,
                high,
                candidate,
                args,
                prepared_support,
            ))
        except Exception as exc:
            failures.append({
                "source_index": candidate.source_index,
                "name": candidate.name,
                "error": str(exc),
            })
    if failures:
        return baseline_proposals, failures

    coverage_dtype = (
        np.uint16
        if len(baseline_proposals) < np.iinfo(np.uint16).max
        else np.uint32
    )
    baseline_coverage = np.zeros(raw.shape, dtype=coverage_dtype)
    for proposal in baseline_proposals:
        baseline_coverage[proposal.segmentation_roi.slices] += (
            proposal.union.astype(coverage_dtype)
        )

    target = float(args.candidate_adaptive_evidence_target_prior_occupancy)
    minimum_gain = float(args.candidate_adaptive_evidence_min_occupancy_gain)
    maximum_leakage = float(args.candidate_adaptive_evidence_max_shell_leakage)
    minimum_interior_support = float(
        args.candidate_adaptive_evidence_min_interior_contrast_support
    )
    maximum_overlap = float(
        args.candidate_adaptive_evidence_max_added_neighbor_overlap
    )
    proposals = list(baseline_proposals)
    audits: list[dict[str, object]] = []
    active: set[int] = set()
    for index, proposal in enumerate(proposals):
        report_progress("FineShape evidence pass", index + 1, len(proposals))
        occupancy, support, leakage = proposal_adaptive_evidence_ratios(
            proposal,
            raw.shape,
            args,
        )
        interior_support = proposal_interior_contrast_support(proposal, low)
        audits.append({
            "start_occupancy": occupancy,
            "final_occupancy": occupancy,
            "selected_low": float(args.low_percentile),
            "selected_high": float(args.high_percentile),
            "steps_tried": 0,
            "steps_accepted": 0,
            "support": support,
            "leakage": leakage,
            "interior_support": interior_support,
            "overlap": 0.0,
            "post_overlap": 0.0,
            "stop_reason": (
                "baseline_sufficient" if occupancy >= target else "ladder_exhausted"
            ),
            "last_error": "",
        })
        if occupancy < target:
            active.add(index)

    if getattr(
        args, "candidate_adaptive_evidence_core_quality_gate_enabled", False
    ) and active:
        # Underfilling the PCA prior is not by itself evidence that a candidate
        # is a real dim cell. Candidates in this frame's dim-core class keep
        # their baseline measured body instead of descending the ladder, which
        # stops spurious centers from being inflated to cell size while real
        # bright cells still relax exactly as before.
        allowed, gate_threshold = frame_core_quality_gate(
            proposals,
            contrast,
            float(getattr(args, "candidate_adaptive_evidence_core_percentile", 75.0)),
        )
        for index in tuple(sorted(active)):
            if not allowed[index]:
                active.discard(index)
                audits[index]["stop_reason"] = "core_quality_gate_blocked"
                audits[index]["core_quality_gate_threshold"] = gate_threshold

    positive = contrast[contrast > 0.0]
    if positive.size == 0:
        raise RuntimeError("Local contrast volume has no positive values")
    used_ladder_step = False
    for low_percentile, high_percentile in ADAPTIVE_EVIDENCE_PERCENTILE_LADDER:
        # The controller is a one-way relaxation. A ladder level that is not
        # below both configured baseline percentiles is never considered.
        if (
            low_percentile >= float(args.low_percentile)
            or high_percentile >= float(args.high_percentile)
        ):
            continue
        if not active:
            break
        used_ladder_step = True
        low_threshold = float(np.percentile(positive, low_percentile))
        high_threshold = float(np.percentile(positive, high_percentile))
        trial_low = contrast >= low_threshold
        trial_high = contrast >= high_threshold
        trial_support = prepare_center_only_support(
            contrast,
            trial_low,
            trial_high,
            args,
        )
        for index in tuple(sorted(active)):
            audit = audits[index]
            audit["steps_tried"] = int(audit["steps_tried"]) + 1
            try:
                trial = build_proposal(
                    raw,
                    contrast,
                    trial_low,
                    trial_high,
                    candidates[index],
                    args,
                    trial_support,
                )
            except Exception as exc:
                # A lower evidence level is only an optional measured proposal.
                # The complete normal candidate remains available if it fails.
                audit["last_error"] = str(exc)
                continue

            occupancy, support, leakage = proposal_adaptive_evidence_ratios(
                trial,
                raw.shape,
                args,
            )
            interior_support = proposal_interior_contrast_support(
                trial,
                trial_low,
            )
            overlap = proposal_added_neighbor_overlap(
                baseline_proposals[index],
                proposals[index],
                trial,
                baseline_coverage,
            )
            if interior_support < minimum_interior_support:
                audit["stop_reason"] = "interior_contrast_support_bound"
                active.remove(index)
                continue
            if leakage > maximum_leakage:
                audit["stop_reason"] = "shell_leakage_bound"
                active.remove(index)
                continue
            if overlap > maximum_overlap:
                audit["stop_reason"] = "neighbor_overlap_bound"
                active.remove(index)
                continue
            gain = occupancy - float(audit["final_occupancy"])
            if gain < minimum_gain:
                continue

            proposals[index] = trial
            audit["final_occupancy"] = occupancy
            audit["selected_low"] = low_percentile
            audit["selected_high"] = high_percentile
            audit["steps_accepted"] = int(audit["steps_accepted"]) + 1
            audit["support"] = support
            audit["leakage"] = leakage
            audit["interior_support"] = interior_support
            audit["overlap"] = overlap
            if occupancy >= target:
                audit["stop_reason"] = "target_occupancy_reached"
                active.remove(index)

    if not used_ladder_step:
        for index in active:
            audits[index]["stop_reason"] = "no_lower_ladder_step"

    # Frozen baseline overlap makes each ladder trial independent of candidate
    # iteration order, but two independently accepted trials may expand into
    # the same formerly empty region. Build the final set in a deterministic
    # raw-evidence priority order and globally recheck every already selected
    # adaptive proposal after each addition. The lower-quality conflicting
    # trial returns to its exact normal proposal; no detector candidate is
    # removed and no GT, dataset name or frame number participates in ranking.
    tentative_proposals = list(proposals)
    tentative_indices = [
        index
        for index, (baseline, proposal) in enumerate(zip(
            baseline_proposals,
            tentative_proposals,
        ))
        if proposal is not baseline
    ]
    tentative_indices.sort(key=lambda index: (
        -float(audits[index]["interior_support"]),
        float(audits[index]["leakage"]),
        -(
            float(audits[index]["final_occupancy"])
            - float(audits[index]["start_occupancy"])
        ),
        int(candidates[index].source_index),
    ))

    proposals = list(baseline_proposals)
    final_coverage = baseline_coverage.copy()
    selected_adaptive_indices: list[int] = []
    for index in tentative_indices:
        baseline = baseline_proposals[index]
        trial = tentative_proposals[index]

        # Temporarily replace this candidate's normal coverage with its trial.
        # The subtraction is safe because final_coverage still contains the
        # exact baseline proposal until this candidate is considered.
        final_coverage[baseline.segmentation_roi.slices] -= (
            baseline.union.astype(coverage_dtype)
        )
        final_coverage[trial.segmentation_roi.slices] += (
            trial.union.astype(coverage_dtype)
        )

        trial_post_overlap = proposal_post_adaptation_neighbor_overlap(
            baseline,
            trial,
            final_coverage,
        )
        affected_post_overlaps = {
            selected_index: proposal_post_adaptation_neighbor_overlap(
                baseline_proposals[selected_index],
                proposals[selected_index],
                final_coverage,
            )
            for selected_index in selected_adaptive_indices
        }
        violating_selected = [
            selected_index
            for selected_index, overlap in affected_post_overlaps.items()
            if overlap > maximum_overlap
        ]
        if trial_post_overlap > maximum_overlap or violating_selected:
            # Restore the exact switch-off proposal. The measured violation is
            # kept in audit even though the final selected set is now safe.
            final_coverage[trial.segmentation_roi.slices] -= (
                trial.union.astype(coverage_dtype)
            )
            final_coverage[baseline.segmentation_roi.slices] += (
                baseline.union.astype(coverage_dtype)
            )
            occupancy, support, leakage = proposal_adaptive_evidence_ratios(
                baseline,
                raw.shape,
                args,
            )
            audit = audits[index]
            audit["final_occupancy"] = occupancy
            audit["selected_low"] = float(args.low_percentile)
            audit["selected_high"] = float(args.high_percentile)
            audit["support"] = support
            audit["leakage"] = leakage
            audit["interior_support"] = proposal_interior_contrast_support(
                baseline,
                low,
            )
            audit["post_overlap"] = max(
                [trial_post_overlap]
                + [affected_post_overlaps[item] for item in violating_selected]
            )
            audit["stop_reason"] = "post_adaptation_overlap_rollback"
            if violating_selected:
                conflict_names = ",".join(
                    candidates[item].name for item in violating_selected
                )
                audit["last_error"] = (
                    f"post adaptation conflict with {conflict_names}"
                )
            continue

        proposals[index] = trial
        selected_adaptive_indices.append(index)
        audits[index]["post_overlap"] = trial_post_overlap
        for selected_index, overlap in affected_post_overlaps.items():
            audits[selected_index]["post_overlap"] = overlap

    # This assertion checks the complete final proposal set, not only the
    # candidate currently being considered. An unexpected internal accounting
    # error aborts honestly instead of silently dropping an instance.
    for index in selected_adaptive_indices:
        post_overlap = proposal_post_adaptation_neighbor_overlap(
            baseline_proposals[index],
            proposals[index],
            final_coverage,
        )
        audits[index]["post_overlap"] = post_overlap
        if post_overlap > maximum_overlap:
            raise RuntimeError(
                "Adaptive evidence global overlap QA failed for "
                f"{candidates[index].name}: {post_overlap:g} > "
                f"{maximum_overlap:g}"
            )

    for proposal, baseline, audit in zip(proposals, baseline_proposals, audits):
        proposal.candidate_adaptive_evidence_used = proposal is not baseline
        proposal.candidate_adaptive_start_prior_occupancy = float(
            audit["start_occupancy"]
        )
        proposal.candidate_adaptive_final_prior_occupancy = float(
            audit["final_occupancy"]
        )
        proposal.candidate_adaptive_original_low_percentile = float(
            args.low_percentile
        )
        proposal.candidate_adaptive_original_high_percentile = float(
            args.high_percentile
        )
        proposal.candidate_adaptive_selected_low_percentile = float(
            audit["selected_low"]
        )
        proposal.candidate_adaptive_selected_high_percentile = float(
            audit["selected_high"]
        )
        proposal.candidate_adaptive_steps_tried = int(audit["steps_tried"])
        proposal.candidate_adaptive_steps_accepted = int(audit["steps_accepted"])
        proposal.candidate_adaptive_center_connected_support = float(
            audit["support"]
        )
        proposal.candidate_adaptive_shell_leakage = float(audit["leakage"])
        proposal.candidate_adaptive_interior_contrast_support = float(
            audit["interior_support"]
        )
        proposal.candidate_adaptive_added_neighbor_overlap = float(
            audit["overlap"]
        )
        proposal.candidate_adaptive_post_neighbor_overlap = float(
            audit["post_overlap"]
        )
        proposal.candidate_adaptive_stop_reason = str(audit["stop_reason"])
        proposal.candidate_adaptive_last_error = str(audit["last_error"])
    return proposals, []


def center_only_body_with_candidate_axial_seed_fallback(
    contrast: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    candidate: Candidate,
    args: argparse.Namespace,
    prepared_support: PreparedCenterOnlySupport | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int]], bool, float]:
    """Retry only the known empty axial seed gate with an explicit lower limit."""

    normal_fraction = float(args.center_body_min_axial_evidence_fraction)
    common_arguments = {
        "center_x": candidate.x,
        "center_y": candidate.y,
        "center_z": candidate.z,
        "close_radius": args.center_body_close_radius_pixels,
        "min_slice_area": args.center_body_min_slice_area,
        "seed_tolerance": args.center_body_seed_tolerance_pixels,
        "propagation_dilation": args.center_body_propagation_dilation_pixels,
        "min_overlap": args.center_body_min_overlap,
        "min_area_ratio": args.center_body_min_area_ratio,
        "max_area_ratio": args.center_body_max_area_ratio,
        "min_lateral_support_voxels": args.min_lateral_support_voxels,
        "local_density_radius": args.local_density_radius,
    }

    def build_at_fraction(
        fraction: float,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int]]]:
        if prepared_support is None:
            return center_only.center_only_body(
                contrast,
                low,
                high,
                min_axial_evidence_fraction=fraction,
                **common_arguments,
            )
        return center_only_body_from_prepared_support(
            contrast,
            prepared_support,
            candidate,
            args,
            fraction,
        )

    try:
        body, axial_evidence, metrics = build_at_fraction(normal_fraction)
        return body, axial_evidence, metrics, False, normal_fraction
    except RuntimeError as exc:
        if (
            not args.candidate_axial_seed_fallback_enabled
            or str(exc) != AXIAL_EVIDENCE_GATE_EMPTY_ERROR
        ):
            raise

    fallback_fraction = float(args.candidate_axial_seed_fallback_fraction)
    # A dim center slice can sit below the normal axial fraction in late dense
    # frames even while the same center-led contour run has valid TIFF evidence.
    # This opt-in retry changes only that one threshold. Every other exception,
    # and a retry that still fails, continues to abort the complete frame.
    body, axial_evidence, metrics = build_at_fraction(fallback_fraction)
    return body, axial_evidence, metrics, True, fallback_fraction


def prepare_center_only_support(
    contrast: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    args: argparse.Namespace,
) -> PreparedCenterOnlySupport:
    """Compute the candidate-invariant lateral support once per frame.

    The original center-only helper recomputed this full float box-filtered
    volume for every detector row. At embryo scale that repeated allocation can
    push one otherwise bounded candidate over the process memory limit. A bool
    support volume is sufficient after thresholding and is shared read-only.
    """

    local_low_counts = core.box_counts(low, args.local_density_radius)
    supported = low & (
        (local_low_counts >= max(1, int(args.min_lateral_support_voxels))) | high
    )
    regions_by_z: list[tuple[dict[str, object], ...]] = []
    for z_index in range(contrast.shape[0]):
        compact_regions: list[dict[str, object]] = []
        for region in center_only._slice_regions(
            supported[z_index],
            contrast[z_index],
            close_radius=args.center_body_close_radius_pixels,
            min_area=args.center_body_min_slice_area,
        ):
            mask = np.asarray(region["mask"], dtype=bool)
            y_indices, x_indices = np.nonzero(mask)
            y0, y1 = int(y_indices.min()), int(y_indices.max()) + 1
            x0, x1 = int(x_indices.min()), int(x_indices.max()) + 1
            compact_regions.append({
                "mask": mask[y0:y1, x0:x1].copy(),
                "y0": y0,
                "y1": y1,
                "x0": x0,
                "x1": x1,
                "contour": region["contour"],
                "area": region["area"],
                "evidence": region["evidence"],
            })
        regions_by_z.append(tuple(compact_regions))
    return PreparedCenterOnlySupport(
        shape=tuple(int(value) for value in contrast.shape),
        regions_by_z=tuple(regions_by_z),
    )


def center_only_body_from_prepared_support(
    contrast: np.ndarray,
    prepared_support: PreparedCenterOnlySupport,
    candidate: Candidate,
    args: argparse.Namespace,
    min_axial_evidence_fraction: float,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int]]]:
    """Run the unchanged contour/axial logic without a full support recount."""

    if prepared_support.shape != tuple(contrast.shape):
        raise ValueError("Prepared center-only support shape does not match contrast")
    regions_by_z = prepared_support.regions_by_z

    def overlap_with_dilated(
        region: dict[str, object],
        dilated: np.ndarray,
        previous_bounds: tuple[int, int, int, int],
    ) -> int:
        y0 = max(int(region["y0"]), previous_bounds[0])
        y1 = min(int(region["y1"]), previous_bounds[1])
        x0 = max(int(region["x0"]), previous_bounds[2])
        x1 = min(int(region["x1"]), previous_bounds[3])
        if y0 >= y1 or x0 >= x1:
            return 0
        region_local = np.asarray(region["mask"], dtype=bool)[
            y0 - int(region["y0"]):y1 - int(region["y0"]),
            x0 - int(region["x0"]):x1 - int(region["x0"]),
        ]
        previous_local = dilated[
            y0 - previous_bounds[0]:y1 - previous_bounds[0],
            x0 - previous_bounds[2]:x1 - previous_bounds[2],
        ]
        return int(np.count_nonzero(region_local & previous_local))
    seed_z = int(np.clip(round(candidate.z), 0, contrast.shape[0] - 1))
    selected: dict[int, dict[str, object]] = {}
    seed = center_only._select_center_region(
        regions_by_z[seed_z],
        candidate.x,
        candidate.y,
        args.center_body_seed_tolerance_pixels,
    )
    if seed is None:
        raise RuntimeError(SUPPORTED_MEMBRANE_EMPTY_ERROR)
    selected[seed_z] = seed

    dilation_radius = max(0, int(args.center_body_propagation_dilation_pixels))
    dilation_size = dilation_radius * 2 + 1
    dilation_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (dilation_size, dilation_size),
    )
    for direction in (-1, 1):
        previous_z = seed_z
        z_index = seed_z + direction
        while 0 <= z_index < contrast.shape[0]:
            previous_region = selected[previous_z]
            previous = np.asarray(previous_region["mask"], dtype=bool)
            previous_area = int(previous_region["area"])
            previous_bounds = (
                max(0, int(previous_region["y0"]) - dilation_radius),
                min(contrast.shape[1], int(previous_region["y1"]) + dilation_radius),
                max(0, int(previous_region["x0"]) - dilation_radius),
                min(contrast.shape[2], int(previous_region["x1"]) + dilation_radius),
            )
            # Pad only the compact previous contour before dilation. This is
            # byte-equivalent to dilating the full slice with a zero border.
            padded_previous = cv2.copyMakeBorder(
                previous.astype(np.uint8),
                min(dilation_radius, int(previous_region["y0"])),
                min(dilation_radius, contrast.shape[1] - int(previous_region["y1"])),
                min(dilation_radius, int(previous_region["x0"])),
                min(dilation_radius, contrast.shape[2] - int(previous_region["x1"])),
                cv2.BORDER_CONSTANT,
                value=0,
            )
            dilated = cv2.dilate(padded_previous, dilation_kernel).astype(bool)
            candidates: list[tuple[tuple[float, ...], dict[str, object]]] = []
            for region in regions_by_z[z_index]:
                area = int(region["area"])
                area_ratio = area / max(previous_area, 1)
                if not args.center_body_min_area_ratio <= area_ratio <= args.center_body_max_area_ratio:
                    continue
                overlap = overlap_with_dilated(region, dilated, previous_bounds)
                overlap_fraction = overlap / max(1, min(area, previous_area))
                if overlap_fraction < args.center_body_min_overlap:
                    continue
                signed_center_distance = float(cv2.pointPolygonTest(
                    np.asarray(region["contour"]),
                    (candidate.x, candidate.y),
                    True,
                ))
                candidates.append(((
                    overlap_fraction,
                    1.0 if signed_center_distance >= 0.0 else 0.0,
                    float(region["evidence"]),
                ), region))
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
    retained = np.zeros(contrast.shape[0], dtype=bool)
    if evidence[seed_z] >= evidence_limit:
        retained[seed_z] = True
        for direction in (-1, 1):
            z_index = seed_z + direction
            while 0 <= z_index < contrast.shape[0] and evidence[z_index] >= evidence_limit:
                retained[z_index] = True
                z_index += direction

    selected_slices: list[tuple[int, dict[str, object]]] = []
    metrics: list[dict[str, float | int]] = []
    for z_index, region in selected.items():
        is_retained = bool(retained[z_index])
        if is_retained:
            selected_slices.append((z_index, region))
        metrics.append({
            "z": z_index,
            "area": int(region["area"]),
            "axial_evidence": float(region["evidence"]),
            "normalized_axial_evidence": (
                float(region["evidence"]) / max(evidence_peak, 1.0e-12)
            ),
            "retained": int(is_retained),
        })
    if not selected_slices:
        raise RuntimeError(AXIAL_EVIDENCE_GATE_EMPTY_ERROR)
    # One full bool body is returned for compatibility with the frozen helper,
    # then build_proposal immediately crops and releases it. Unlike the old
    # implementation, no full per-contour masks or float support count are
    # created for each candidate.
    body = np.zeros(contrast.shape, dtype=bool)
    for z_index, region in selected_slices:
        body[
            z_index,
            int(region["y0"]):int(region["y1"]),
            int(region["x0"]):int(region["x1"]),
        ] = np.asarray(region["mask"], dtype=bool)
    return body, evidence / max(evidence_peak, 1.0e-12), metrics


def evidence_pair_metrics(left: Proposal, right: Proposal) -> tuple[int, int, int, float, float]:
    left_count = int(np.count_nonzero(left.evidence))
    right_count = int(np.count_nonzero(right.evidence))
    overlap = intersect_roi(left.evidence_roi, right.evidence_roi)
    if overlap is None:
        intersection = 0
    else:
        # Evidence proposals have independent local origins. Pair metrics must
        # align their common global ROI before Boolean comparison; comparing the
        # compact arrays directly either broadcasts incorrectly or measures
        # unrelated voxels that happen to share local indices.
        left_overlap = left.evidence[relative_slices(left.evidence_roi, overlap)]
        right_overlap = right.evidence[relative_slices(right.evidence_roi, overlap)]
        intersection = int(np.count_nonzero(left_overlap & right_overlap))
    union = left_count + right_count - intersection
    iou = intersection / max(union, 1)
    containment = intersection / max(min(left_count, right_count), 1)
    return left_count, right_count, intersection, iou, containment


class UnionFind:
    def __init__(self, size: int):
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


def label_connected_bodies(shape: tuple[int, int, int], mask: np.ndarray) -> np.ndarray:
    """Label a 3D foreground with OpenCV per slice plus a union find across Z.

    SciPy is deliberately not imported anywhere in this script, so the axial
    joins are done here instead of with ndimage.label.
    """

    z_count = int(shape[0])
    per_slice = np.zeros(shape, dtype=np.int32)
    offset = 1
    for z_index in range(z_count):
        count, labeled = cv2.connectedComponents(
            mask[z_index].astype(np.uint8), connectivity=8
        )
        labeled = labeled.astype(np.int32)
        labeled[labeled > 0] += offset - 1
        per_slice[z_index] = labeled
        offset += count - 1
    union = UnionFind(offset + 1)
    for z_index in range(z_count - 1):
        lower, upper = per_slice[z_index], per_slice[z_index + 1]
        both = (lower > 0) & (upper > 0)
        if not np.any(both):
            continue
        for left, right in set(zip(lower[both].tolist(), upper[both].tolist())):
            union.union(int(left), int(right))
    roots = np.zeros(offset + 1, dtype=np.int32)
    for index in range(1, offset):
        roots[index] = union.find(index)
    return roots[per_slice]


def connected_body_component_of_each(
    proposals: list[Proposal], shape: tuple[int, int, int]
) -> list[int]:
    """Return which connected foreground body each candidate's own body sits in.

    An irregular cell is one bright connected region. Every candidate whose
    accepted body lives inside the same region is describing that same cell, no
    matter how the seeded watershed happened to cut it, and no matter whether
    the cell is a long tadpole, a branched star or a round blob. This is why the
    grouping asks nothing about elongation, seed alignment or bridge shape, the
    three gates that made the existing reconciler reject exactly the branched
    and round over splits it was meant to fix.
    """

    foreground = np.zeros(shape, dtype=bool)
    for proposal in proposals:
        foreground[proposal.segmentation_roi.slices] |= proposal.union
    labels = label_connected_bodies(shape, foreground)
    components: list[int] = []
    for proposal in proposals:
        local = labels[proposal.segmentation_roi.slices][proposal.union]
        local = local[local > 0]
        if local.size == 0:
            components.append(0)
            continue
        values, counts = np.unique(local, return_counts=True)
        components.append(int(values[int(np.argmax(counts))]))
    return components


def reconciliation_groups(
    proposals: list[Proposal],
    args: argparse.Namespace,
    shape: tuple[int, int, int] | None = None,
) -> tuple[list[list[int]], list[dict[str, object]]]:
    union_find = UnionFind(len(proposals))
    rows: list[dict[str, object]] = []
    connected_body = None
    if getattr(args, "reconciliation_connected_body_enabled", False) and shape is not None:
        connected_body = connected_body_component_of_each(
            proposals, tuple(int(v) for v in shape)
        )
        for index in range(1, len(proposals)):
            for earlier in range(index):
                if (
                    connected_body[index] > 0
                    and connected_body[index] == connected_body[earlier]
                ):
                    union_find.union(earlier, index)
                    break
    for left_index in range(len(proposals)):
        for right_index in range(left_index + 1, len(proposals)):
            left, right = proposals[left_index], proposals[right_index]
            left_count, right_count, intersection, iou, containment = evidence_pair_metrics(left, right)
            flagged = bool(
                args.reconciliation_enabled
                and iou >= args.reconciliation_min_evidence_iou
                and containment >= args.reconciliation_min_evidence_containment
            )
            if flagged:
                union_find.union(left_index, right_index)
            if intersection > 0 or flagged:
                rows.append({
                    "left_name": left.candidate.name,
                    "right_name": right.candidate.name,
                    "left_evidence_voxels": left_count,
                    "right_evidence_voxels": right_count,
                    "intersection_voxels": intersection,
                    "evidence_iou": iou,
                    "evidence_containment": containment,
                    "merge_candidate": int(flagged),
                    "applied": int(flagged and args.reconciliation_apply),
                })
    grouped: dict[int, list[int]] = {}
    for index in range(len(proposals)):
        grouped.setdefault(union_find.find(index), []).append(index)
    return [grouped[key] for key in sorted(grouped)], rows


def select_unique_group_anchors(
    proposals: list[Proposal], effective_groups: list[list[int]]
) -> list[tuple[int, int, int]]:
    """Choose one unique proposed voxel per output group in stable order.

    This is used only after an opt-in completeness path (safe geometry or the
    adaptive evidence controller) has run. A safe fallback center carries score
    -1, so it is selected first unless an earlier instance owns that voxel. A
    nearby proposed voxel then preserves non-overlap and candidate completeness.
    """

    used: set[tuple[int, int, int]] = set()
    anchors: list[tuple[int, int, int]] = []
    for member_indices in effective_groups:
        choices: list[tuple[float, int, int, int]] = []
        for index in member_indices:
            proposal = proposals[index]
            for local_z, local_y, local_x in np.argwhere(proposal.union):
                choices.append((
                    float(proposal.score[local_z, local_y, local_x]),
                    int(local_z) + proposal.segmentation_roi.z0,
                    int(local_y) + proposal.segmentation_roi.y0,
                    int(local_x) + proposal.segmentation_roi.x0,
                ))
        choices.sort()
        anchor = next(
            (
                (global_z, global_y, global_x)
                for _score, global_z, global_y, global_x in choices
                if (global_z, global_y, global_x) not in used
            ),
            None,
        )
        if anchor is None:
            raise RuntimeError(
                "Safe geometry fallback could not reserve a unique ownership anchor"
            )
        used.add(anchor)
        anchors.append(anchor)
    return anchors


def assign_ownership(
    proposals: list[Proposal],
    groups: list[list[int]],
    apply_reconciliation: bool,
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    best_score = np.full(shape, np.inf, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.uint16)
    body_labels = np.zeros(shape, dtype=np.uint16)
    instance_rows: list[dict[str, object]] = []
    effective_groups = groups if apply_reconciliation else [[index] for index in range(len(proposals))]
    preserve_fallback_instances = any(
        proposal.candidate_safe_geometry_fallback_used
        or proposal.candidate_adaptive_stop_reason != "disabled"
        or proposal.candidate_raw_intensity_completion_method != "disabled"
        or proposal.irregular_support_halo_completion_method != "disabled"
        or proposal.irregular_support_sidecar_used
        for proposal in proposals
    )
    reserved_anchors = (
        select_unique_group_anchors(proposals, effective_groups)
        if preserve_fallback_instances
        else []
    )
    for label_id, member_indices in enumerate(effective_groups, start=1):
        group_roi = union_rois([
            proposals[index].segmentation_roi for index in member_indices
        ])
        group_mask = np.zeros(group_roi.shape, dtype=bool)
        group_score = np.full(group_roi.shape, np.inf, dtype=np.float32)
        for index in member_indices:
            proposal = proposals[index]
            target = relative_slices(group_roi, proposal.segmentation_roi)
            group_mask[target] |= proposal.union
            # A member's normalized ellipsoid radius is meaningful only where
            # that member actually proposed a voxel. Otherwise a small score
            # outside its mask could incorrectly influence another member's
            # union when reconciliation combines them into one group.
            np.minimum(
                group_score[target],
                proposal.score,
                out=group_score[target],
                where=proposal.union,
            )

        global_best = best_score[group_roi.slices]
        global_labels = labels[group_roi.slices]
        global_body_labels = body_labels[group_roi.slices]
        take = group_mask & (group_score < global_best)
        # Stable label order wins exact ties, making output byte deterministic.
        global_labels[take] = label_id
        global_body_labels[take] = label_id
        global_best[take] = group_score[take]
        members = [proposals[index].candidate.name for index in member_indices]
        representative = proposals[member_indices[-1]].candidate
        instance_rows.append({
            "label_id": label_id,
            "representative_name": representative.name,
            "source_names": "|".join(members),
            "source_indices": "|".join(str(proposals[index].candidate.source_index) for index in member_indices),
            "source_count": len(member_indices),
            "candidate_axial_seed_fallback_used": int(any(
                proposals[index].candidate_axial_seed_fallback_used
                for index in member_indices
            )),
            "candidate_axial_seed_normal_fraction": "|".join(
                f"{proposals[index].candidate_axial_seed_normal_fraction:g}"
                for index in member_indices
            ),
            "candidate_axial_seed_fallback_fraction": "|".join(
                f"{proposals[index].candidate_axial_seed_fallback_fraction:g}"
                for index in member_indices
            ),
            "candidate_axial_seed_applied_fraction": "|".join(
                f"{proposals[index].candidate_axial_seed_applied_fraction:g}"
                for index in member_indices
            ),
            "candidate_safe_geometry_fallback_used": int(any(
                proposals[index].candidate_safe_geometry_fallback_used
                for index in member_indices
            )),
            "candidate_safe_geometry_fallback_reason": "|".join(
                proposals[index].candidate_safe_geometry_fallback_reason
                for index in member_indices
                if proposals[index].candidate_safe_geometry_fallback_used
            ),
            "candidate_safe_geometry_fallback_confidence": "|".join(
                proposals[index].candidate_safe_geometry_fallback_confidence
                for index in member_indices
            ),
            "candidate_local_evidence_fallback_used": int(any(
                proposals[index].candidate_local_evidence_fallback_used
                for index in member_indices
            )),
            "candidate_local_evidence_low_threshold": "|".join(
                f"{proposals[index].candidate_local_evidence_low_threshold:g}"
                for index in member_indices
            ),
            "candidate_local_evidence_high_threshold": "|".join(
                f"{proposals[index].candidate_local_evidence_high_threshold:g}"
                for index in member_indices
            ),
            "candidate_local_evidence_original_error": "|".join(
                proposals[index].candidate_local_evidence_original_error
                for index in member_indices
                if proposals[index].candidate_local_evidence_fallback_used
            ),
            "irregular_support_sidecar_used": int(any(
                proposals[index].irregular_support_sidecar_used
                for index in member_indices
            )),
            "irregular_support_merged_labels": "|".join(
                str(proposals[index].irregular_support_merged_label)
                for index in member_indices
                if proposals[index].irregular_support_sidecar_used
            ),
            "ownership_anchor_reserved": int(preserve_fallback_instances),
        })
        if any(
            proposals[index].candidate_adaptive_stop_reason != "disabled"
            for index in member_indices
        ):
            # Adaptive audit columns exist only for an explicitly enabled run.
            # This keeps every legacy instance CSV byte-identical when off.
            instance_rows[-1].update({
                "candidate_adaptive_evidence_used": int(any(
                    proposals[index].candidate_adaptive_evidence_used
                    for index in member_indices
                )),
                "candidate_adaptive_start_prior_occupancy": "|".join(
                    f"{proposals[index].candidate_adaptive_start_prior_occupancy:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_final_prior_occupancy": "|".join(
                    f"{proposals[index].candidate_adaptive_final_prior_occupancy:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_original_low_percentile": "|".join(
                    f"{proposals[index].candidate_adaptive_original_low_percentile:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_original_high_percentile": "|".join(
                    f"{proposals[index].candidate_adaptive_original_high_percentile:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_selected_low_percentile": "|".join(
                    f"{proposals[index].candidate_adaptive_selected_low_percentile:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_selected_high_percentile": "|".join(
                    f"{proposals[index].candidate_adaptive_selected_high_percentile:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_steps_tried": "|".join(
                    str(proposals[index].candidate_adaptive_steps_tried)
                    for index in member_indices
                ),
                "candidate_adaptive_steps_accepted": "|".join(
                    str(proposals[index].candidate_adaptive_steps_accepted)
                    for index in member_indices
                ),
                "candidate_adaptive_center_connected_support": "|".join(
                    f"{proposals[index].candidate_adaptive_center_connected_support:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_shell_leakage": "|".join(
                    f"{proposals[index].candidate_adaptive_shell_leakage:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_interior_contrast_support": "|".join(
                    f"{proposals[index].candidate_adaptive_interior_contrast_support:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_added_neighbor_overlap": "|".join(
                    f"{proposals[index].candidate_adaptive_added_neighbor_overlap:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_post_neighbor_overlap": "|".join(
                    f"{proposals[index].candidate_adaptive_post_neighbor_overlap:g}"
                    for index in member_indices
                ),
                "candidate_adaptive_stop_reason": "|".join(
                    proposals[index].candidate_adaptive_stop_reason
                    for index in member_indices
                ),
                "candidate_adaptive_last_error": "|".join(
                    proposals[index].candidate_adaptive_last_error
                    for index in member_indices
                    if proposals[index].candidate_adaptive_last_error
                ),
            })
        if any(
            proposals[index].candidate_raw_intensity_completion_method != "disabled"
            for index in member_indices
        ):
            instance_rows[-1].update({
                "candidate_raw_intensity_completion_used": int(any(
                    proposals[index].candidate_raw_intensity_completion_used
                    for index in member_indices
                )),
                "candidate_raw_intensity_completion_threshold": "|".join(
                    f"{proposals[index].candidate_raw_intensity_completion_threshold:g}"
                    for index in member_indices
                ),
                "candidate_raw_intensity_completion_original_voxels": "|".join(
                    str(proposals[index].candidate_raw_intensity_completion_original_voxels)
                    for index in member_indices
                ),
                "candidate_raw_intensity_completion_added_voxels": "|".join(
                    str(proposals[index].candidate_raw_intensity_completion_added_voxels)
                    for index in member_indices
                ),
                "candidate_raw_intensity_completion_method": "|".join(
                    proposals[index].candidate_raw_intensity_completion_method
                    for index in member_indices
                ),
            })
        if any(
            proposals[index].irregular_support_halo_completion_method != "disabled"
            for index in member_indices
        ):
            instance_rows[-1].update({
                "irregular_support_halo_completion_used": int(any(
                    proposals[index].irregular_support_halo_completion_used
                    for index in member_indices
                )),
                "irregular_support_halo_completion_threshold": "|".join(
                    f"{proposals[index].irregular_support_halo_completion_threshold:g}"
                    for index in member_indices
                ),
                "irregular_support_halo_completion_background": "|".join(
                    f"{proposals[index].irregular_support_halo_completion_background:g}"
                    for index in member_indices
                ),
                "irregular_support_halo_completion_original_voxels": "|".join(
                    str(proposals[index].irregular_support_halo_completion_original_voxels)
                    for index in member_indices
                ),
                "irregular_support_halo_completion_added_voxels": "|".join(
                    str(proposals[index].irregular_support_halo_completion_added_voxels)
                    for index in member_indices
                ),
                "irregular_support_halo_completion_original_z_slices": "|".join(
                    str(proposals[index].irregular_support_halo_completion_original_z_slices)
                    for index in member_indices
                ),
                "irregular_support_halo_completion_final_z_slices": "|".join(
                    str(proposals[index].irregular_support_halo_completion_final_z_slices)
                    for index in member_indices
                ),
                "irregular_support_halo_completion_method": "|".join(
                    proposals[index].irregular_support_halo_completion_method
                    for index in member_indices
                ),
            })
    if preserve_fallback_instances:
        # Competition remains authoritative for every other voxel. Restoring
        # unique in-proposal anchors afterwards guarantees that a low-confidence
        # fallback cannot make itself or a neighboring measured instance empty.
        for label_id, (global_z, global_y, global_x) in enumerate(
            reserved_anchors, start=1
        ):
            labels[global_z, global_y, global_x] = label_id
            body_labels[global_z, global_y, global_x] = label_id
    # An earlier instance may lose contested voxels to a later lower-score
    # instance. Metrics are measured only after every competition is complete.
    # Count every label in one streamed pass instead of scanning the complete
    # 3D volume once per cell. The old O(cell_count * voxel_count) loop became
    # the dominant cost for Drosophila frames with several thousand cells.
    # Per-Z bincount also avoids one full-volume uint16 -> int64 conversion.
    max_label_id = max(
        (int(row["label_id"]) for row in instance_rows),
        default=0,
    )
    owned_counts = np.zeros(max_label_id + 1, dtype=np.int64)
    for label_slice in labels:
        owned_counts += np.bincount(
            label_slice.reshape(-1),
            minlength=max_label_id + 1,
        )[: max_label_id + 1]
    for row in instance_rows:
        row["owned_voxels"] = int(owned_counts[int(row["label_id"])])
    return labels, body_labels, instance_rows


def trim_ownership_axial_tails(
    labels: np.ndarray,
    body_labels: np.ndarray,
    instance_rows: list[dict[str, object]],
    enabled: bool,
) -> int:
    """Remove weak Z tail slices without removing a final center instance.

    A rotated PCA bound can intersect a bright neighboring structure several
    slices away from the candidate's main body.  The resulting small axial
    tail is valid intensity support but not part of that instance.  This
    opt-in pass measures only each final label's own per-slice areas, selects
    the high-area class with Otsu's histogram rule, and retains the contiguous
    class interval around that label's maximum-area slice.  No configured
    area fraction, frame number, data set name or reference segmentation is
    involved.  The maximum-area slice is always retained, so every input label
    remains nonempty.  With ``enabled=False`` the arrays and audit rows are
    untouched to preserve existing output byte-for-byte.
    """

    if not enabled:
        return 0
    if labels.shape != body_labels.shape:
        raise ValueError("Ownership and body label volumes must have the same shape")
    if labels.ndim != 3:
        raise ValueError(f"Ownership labels must be 3D, found {labels.shape}")

    max_label_id = max(
        (int(row["label_id"]) for row in instance_rows),
        default=0,
    )
    slice_areas = np.zeros(
        (labels.shape[0], max_label_id + 1),
        dtype=np.int64,
    )
    for z_index, label_slice in enumerate(labels):
        slice_areas[z_index] = np.bincount(
            label_slice.reshape(-1),
            minlength=max_label_id + 1,
        )[: max_label_id + 1]

    total_trimmed = 0
    for row in instance_rows:
        label_id = int(row["label_id"])
        areas = slice_areas[:, label_id]
        maximum = int(np.max(areas))
        if maximum <= 0:
            raise RuntimeError(
                f"Ownership axial trim received empty label {label_id}"
            )
        scaled = np.rint(
            areas.astype(np.float64) * (255.0 / float(maximum))
        ).astype(np.uint8)
        threshold_bin, _unused = cv2.threshold(
            scaled.reshape(-1, 1),
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        )
        accepted = scaled >= int(threshold_bin)
        peak_z = int(np.argmax(areas))
        keep = np.zeros(labels.shape[0], dtype=bool)
        keep[peak_z] = True
        for z_index in range(peak_z - 1, -1, -1):
            if areas[z_index] <= 0 or not accepted[z_index]:
                break
            keep[z_index] = True
        for z_index in range(peak_z + 1, labels.shape[0]):
            if areas[z_index] <= 0 or not accepted[z_index]:
                break
            keep[z_index] = True

        original_slices = int(np.count_nonzero(areas))
        kept_slices = int(np.count_nonzero(keep & (areas > 0)))
        trimmed = 0
        for z_index in np.flatnonzero((areas > 0) & ~keep):
            owned = labels[z_index] == label_id
            trimmed += int(np.count_nonzero(owned))
            labels[z_index][owned] = 0
            body_labels[z_index][body_labels[z_index] == label_id] = 0
        total_trimmed += trimmed
        row.update({
            "ownership_axial_tail_trim_used": int(trimmed > 0),
            "ownership_axial_tail_trim_threshold_fraction": (
                float(threshold_bin) / 255.0
            ),
            "ownership_axial_tail_trim_original_slices": original_slices,
            "ownership_axial_tail_trim_kept_slices": kept_slices,
            "ownership_axial_tail_trimmed_voxels": trimmed,
            "owned_voxels": int(row["owned_voxels"]) - trimmed,
        })
        if int(row["owned_voxels"]) <= 0:
            raise RuntimeError(
                f"Ownership axial trim emptied label {label_id}"
            )
    return total_trimmed


def instance_completion_level(row: dict[str, object]) -> float:
    """Return the boundary level the completion stage already measured.

    ``assign_ownership`` joins the per-source values with a pipe, so a grouped
    instance can carry several thresholds. The smallest one is the outermost
    accepted boundary of that group, which is the level its widest slice sits
    on. NaN means no source measured a level and the caller falls back.
    """

    text = str(row.get("candidate_raw_intensity_completion_threshold", ""))
    values = []
    for part in text.split("|"):
        try:
            value = float(part)
        except ValueError:
            continue
        if np.isfinite(value):
            values.append(value)
    return min(values) if values else float("nan")


def taper_ownership_axial_caps(
    labels: np.ndarray,
    body_labels: np.ndarray,
    instance_rows: list[dict[str, object]],
    smoothed: np.ndarray | None,
    enabled: bool,
    all_slices: bool = False,
    level_source: str = "completion_threshold",
) -> int:
    """Round each instance's top and bottom by its own measured edge isolevel.

    Every stage before this one works on one XY slice at a time, so a body is a
    stack of filled 2D contours and its last slice keeps almost the full width
    of the widest slice. The axial tail trim then removes the low-area slices,
    which cuts the cap even flatter. Neither behavior is what the acquisition
    shows: the same object seen further from focus is dimmer and narrower.

    This pass measures the intensity on the outline of the instance's own
    widest slice, which is that cell's edge level, and then keeps only voxels
    at or above that level on every other slice. It is an isosurface rule, so
    it makes no sphere or ellipsoid assumption and works for an irregular body;
    the level comes from the cell's own pixels, not from a configured
    intensity, a percentile of a reference data set, a frame number or a data
    set name. The widest slice is never modified, so no instance can be
    emptied. With ``enabled=False`` nothing is touched.
    """

    if not enabled:
        return 0
    if smoothed is None:
        raise ValueError("Ownership axial taper requires the smoothed raw volume")
    if labels.shape != smoothed.shape:
        raise ValueError("Ownership axial taper needs matching label and image shapes")

    max_label_id = max((int(row["label_id"]) for row in instance_rows), default=0)
    slice_areas = np.zeros((labels.shape[0], max_label_id + 1), dtype=np.int64)
    for z_index, label_slice in enumerate(labels):
        slice_areas[z_index] = np.bincount(
            label_slice.reshape(-1),
            minlength=max_label_id + 1,
        )[: max_label_id + 1]

    total_removed = 0
    for row in instance_rows:
        label_id = int(row["label_id"])
        areas = slice_areas[:, label_id]
        peak_z = int(np.argmax(areas))
        peak_mask = labels[peak_z] == label_id
        if not np.any(peak_mask):
            continue
        # The outline is the one pixel ring the cell loses under erosion, so
        # its intensity is the level the accepted boundary already sits on.
        eroded = cv2.erode(
            peak_mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
        outline = peak_mask & ~eroded
        if not np.any(outline):
            outline = peak_mask
        edge_level = float(np.median(smoothed[peak_z][outline]))
        if level_source == "completion_threshold":
            # The completion stage already measured this cell's own boundary
            # level on its raw histogram. Reusing it makes the cap the same
            # isosurface as the accepted lateral boundary, whereas the outline
            # median sits one ring inside that boundary and over-shrinks.
            measured = instance_completion_level(row)
            if np.isfinite(measured):
                edge_level = measured
        present = np.flatnonzero(areas > 0)
        # Only the two end slices carry the artificial flat cap. Touching the
        # interior as well was measured to cost object recall, because a GT
        # slice is usually not the cell's own widest slice.
        targets = (
            [int(z) for z in present]
            if all_slices
            else [int(present[0]), int(present[-1])]
        )
        removed = 0
        for z_index in targets:
            if z_index == peak_z or areas[z_index] <= 0:
                continue
            owned = labels[z_index] == label_id
            drop = owned & (smoothed[z_index] < np.float32(edge_level))
            count = int(np.count_nonzero(drop))
            if count == 0:
                continue
            labels[z_index][drop] = 0
            body_labels[z_index][drop & (body_labels[z_index] == label_id)] = 0
            removed += count
        total_removed += removed
        row.update({
            "ownership_axial_taper_used": int(removed > 0),
            "ownership_axial_taper_edge_level": edge_level,
            "ownership_axial_taper_level_source": level_source,
            "ownership_axial_taper_removed_voxels": removed,
            "owned_voxels": int(row["owned_voxels"]) - removed,
        })
        if int(row["owned_voxels"]) <= 0:
            raise RuntimeError(f"Ownership axial taper emptied label {label_id}")
    return total_removed


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else ["empty"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_reconciled_csv(
    path: Path,
    fieldnames: list[str],
    proposals: list[Proposal],
    groups: list[list[int]],
) -> None:
    rows: list[dict[str, str]] = []
    for member_indices in groups:
        # Keeping the last member matches the frame-28 manual correction while
        # avoiding any geometry synthesis disguised as a detector output.
        representative = proposals[member_indices[-1]].candidate
        rows.append(dict(representative.row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_continuous_bound_v3_sidecar(
    path: Path,
    proposals: list[Proposal],
    groups: list[list[int]],
    apply_reconciliation: bool,
    args: argparse.Namespace,
) -> None:
    """Save compact pre-bound evidence for the display-only continuous mesh.

    The scientific label TIFF contains the hard evidence/PCA intersection, so
    it cannot recover the two continuous operands needed to remove artificial
    planar caps. This optional numeric sidecar stores each sparse evidence ROI
    and the original rotated PCA geometry without pickle or full-frame masks.
    """

    if not proposals:
        raise ValueError("FineShape V3 sidecar requires at least one proposal")
    effective_groups = (
        groups if apply_reconciliation else [[index] for index in range(len(proposals))]
    )
    rois = np.asarray(
        [
            [
                proposal.evidence_roi.z0,
                proposal.evidence_roi.z1,
                proposal.evidence_roi.y0,
                proposal.evidence_roi.y1,
                proposal.evidence_roi.x0,
                proposal.evidence_roi.x1,
            ]
            for proposal in proposals
        ],
        dtype=np.int32,
    )
    evidence_shapes = np.asarray(
        [proposal.evidence.shape for proposal in proposals],
        dtype=np.int32,
    )
    packed_parts = [
        np.packbits(
            np.asarray(proposal.evidence, dtype=np.uint8).reshape(-1),
            bitorder="big",
        )
        for proposal in proposals
    ]
    evidence_offsets = np.zeros(len(packed_parts) + 1, dtype=np.int64)
    evidence_offsets[1:] = np.cumsum(
        [part.size for part in packed_parts],
        dtype=np.int64,
    )
    evidence_packed = np.concatenate(packed_parts).astype(np.uint8, copy=False)
    geometry = np.asarray(
        [
            [
                proposal.candidate.x,
                proposal.candidate.y,
                proposal.candidate.z,
                proposal.candidate.radius_a,
                proposal.candidate.radius_b,
                proposal.candidate.radius_c,
                proposal.candidate.theta_x,
                proposal.candidate.theta_y,
                proposal.candidate.theta_z,
            ]
            for proposal in proposals
        ],
        dtype=np.float64,
    )
    group_label_ids = np.arange(1, len(effective_groups) + 1, dtype=np.int32)
    group_offsets = np.zeros(len(effective_groups) + 1, dtype=np.int64)
    group_offsets[1:] = np.cumsum(
        [len(group) for group in effective_groups],
        dtype=np.int64,
    )
    group_source_positions = np.asarray(
        [index for group in effective_groups for index in group],
        dtype=np.int32,
    )
    # Version 1 remains byte-for-byte unchanged unless the explicit evidence-
    # only surface option is enabled. Version 2 keeps the connected binary mask
    # as a topology guard and also records the candidate-local raw threshold.
    # Studio can then interpolate the real intensity falloff across sparse Z
    # slices instead of smoothing a terraced binary label. All arrays remain
    # numeric so the reader can keep allow_pickle=False.
    evidence_only_enabled = bool(getattr(
        args,
        "surface_continuous_bound_v3_evidence_only_enabled",
        False,
    ))
    payload = dict(
        format_version=np.asarray(2 if evidence_only_enabled else 1, dtype=np.int32),
        rois=rois,
        evidence_shapes=evidence_shapes,
        evidence_offsets=evidence_offsets,
        evidence_packed=evidence_packed,
        geometry=geometry,
        group_label_ids=group_label_ids,
        group_offsets=group_offsets,
        group_source_positions=group_source_positions,
        z_scale=np.asarray(args.z_scale, dtype=np.float64),
        upper_bound_scale=np.asarray(args.upper_bound_scale, dtype=np.float64),
    )
    if evidence_only_enabled:
        raw_intensity_flags = np.asarray(
            [
                proposal.irregular_support_halo_completion_method.startswith(
                    "local_background_hysteresis_"
                )
                and np.isfinite(proposal.irregular_support_halo_completion_threshold)
                and np.isfinite(proposal.irregular_support_halo_completion_background)
                for proposal in proposals
            ],
            dtype=np.uint8,
        )
        payload["raw_intensity_flags"] = raw_intensity_flags
        payload["evidence_only_flags"] = np.asarray(
            [
                proposal.irregular_support_sidecar_used
                or bool(raw_intensity_flags[index])
                for index, proposal in enumerate(proposals)
            ],
            dtype=np.uint8,
        )
        payload["raw_thresholds"] = np.asarray(
            [
                proposal.irregular_support_halo_completion_threshold
                if raw_intensity_flags[index]
                else float("nan")
                for index, proposal in enumerate(proposals)
            ],
            dtype=np.float64,
        )
        payload["raw_backgrounds"] = np.asarray(
            [
                proposal.irregular_support_halo_completion_background
                if raw_intensity_flags[index]
                else float("nan")
                for index, proposal in enumerate(proposals)
            ],
            dtype=np.float64,
        )
        payload["raw_xy_sigma"] = np.asarray(
            args.candidate_raw_intensity_completion_xy_sigma,
            dtype=np.float64,
        )
        payload["raw_z_sigma"] = np.asarray(
            args.candidate_raw_intensity_completion_z_sigma,
            dtype=np.float64,
        )
    np.savez_compressed(path, **payload)


def main() -> None:
    args = parse_args()
    validate_args(args)
    raw = core.read_tiff(args.raw)
    fieldnames, candidates = read_candidates(args.cell_csv)
    irregular_supports: dict[str, IrregularSupportEntry] = {}
    irregular_support_fallback_reason = "disabled"
    if args.irregular_support_sidecar_enabled:
        try:
            irregular_supports = load_irregular_support_sidecar(
                args.irregular_support_sidecar,
                tuple(int(value) for value in raw.shape),
                args.raw.stem,
                {candidate.name for candidate in candidates},
            )
            irregular_support_fallback_reason = (
                "none" if irregular_supports else "empty_sidecar"
            )
        except Exception as exc:
            # Sidecar geometry is optional and experimental. A missing, stale
            # or damaged file can never make a working legacy FineTopology
            # frame disappear; all candidates return to the old ellipsoid path.
            irregular_supports = {}
            irregular_support_fallback_reason = (
                f"{type(exc).__name__}:{exc}"
            )
        print(
            "[FineShape IrregularSupport] "
            f"enabled=1 accepted={len(irregular_supports)} "
            f"fallback_reason={irregular_support_fallback_reason}",
            flush=True,
        )
    contrast = core.local_contrast(raw, args.signal_sigma, args.background_sigma)
    positive = contrast[contrast > 0.0]
    if positive.size == 0:
        raise RuntimeError("Local contrast volume has no positive values")
    high_threshold = float(np.percentile(positive, args.high_percentile))
    low_threshold = float(np.percentile(positive, args.low_percentile))
    high = contrast >= high_threshold
    low = contrast >= low_threshold
    print("FineShape stage: preparing shared support field...", flush=True)
    prepared_support = prepare_center_only_support(contrast, low, high, args)

    if args.candidate_adaptive_evidence_controller_enabled:
        proposals, failures = build_candidate_adaptive_evidence_proposals(
            raw,
            contrast,
            low,
            high,
            candidates,
            args,
            prepared_support,
        )
        if irregular_supports:
            measured_by_name = {
                proposal.candidate.name: proposal for proposal in proposals
            }
            proposals = []
            for candidate in candidates:
                support = irregular_supports.get(candidate.name)
                if support is not None:
                    proposals.append(build_irregular_support_proposal(
                        candidate, support, args.z_scale
                    ))
                elif candidate.name in measured_by_name:
                    proposals.append(measured_by_name[candidate.name])
            failures = [
                failure for failure in failures
                if str(failure.get("name")) not in irregular_supports
            ]
    else:
        # Keep the original path structurally separate. Merely installing the
        # controller cannot change an existing A549, Pavac or CE YAML.
        proposals = []
        failures = []
        for candidate_index, candidate in enumerate(candidates, start=1):
            report_progress("FineShape candidate bodies", candidate_index, len(candidates))
            support = irregular_supports.get(candidate.name)
            if support is not None:
                proposals.append(build_irregular_support_proposal(
                    candidate, support, args.z_scale
                ))
                continue
            try:
                proposals.append(build_candidate_proposal_with_safe_fallback(
                    raw,
                    contrast,
                    low,
                    high,
                    candidate,
                    args,
                    prepared_support,
                ))
            except Exception as exc:
                failures.append({
                    "source_index": candidate.source_index,
                    "name": candidate.name,
                    "error": str(exc),
                })
    if not proposals:
        raise RuntimeError("Every multi-instance FineShape candidate failed")
    if failures:
        # Candidate loss is never silent. The current scientific contract keeps
        # the detector list complete, so a failed proposal aborts rather than
        # presenting an incomplete label volume as a successful segmentation.
        raise RuntimeError(f"{len(failures)} candidates failed: {failures}")

    print(f"FineShape stage: reconciling {len(proposals)} proposals...", flush=True)
    groups, pair_rows = reconciliation_groups(proposals, args, raw.shape)
    # Evidence identity is intentionally measured before completion. Dim raw
    # boundary pixels may improve a body's surface, but cannot manufacture a
    # duplicate-center merge that the original TIFF evidence did not support.
    complete_proposals_from_raw_intensity(raw, proposals, args)
    complete_irregular_support_halos_from_raw_intensity(raw, proposals, args)
    apply_reconciliation = bool(args.reconciliation_enabled and args.reconciliation_apply)
    print("FineShape stage: assigning per voxel ownership...", flush=True)
    labels, body_labels, instance_rows = assign_ownership(
        proposals, groups, apply_reconciliation, raw.shape
    )
    print("FineShape stage: trimming axial tails...", flush=True)
    axial_tail_trimmed_voxels = trim_ownership_axial_tails(
        labels,
        body_labels,
        instance_rows,
        bool(args.ownership_axial_tail_trim_enabled),
    )
    # The cap taper runs after the trim so the trim's own output is unchanged
    # whenever the taper switch is off. It reuses the completion smoothing so
    # the cap is measured on the same volume the accepted boundary came from.
    axial_taper_removed_voxels = 0
    if getattr(args, "ownership_axial_taper_enabled", False):
        axial_taper_removed_voxels = taper_ownership_axial_caps(
            labels,
            body_labels,
            instance_rows,
            smooth_raw_intensity_for_completion(
                raw,
                float(args.candidate_raw_intensity_completion_xy_sigma),
                float(args.candidate_raw_intensity_completion_z_sigma),
            ),
            True,
            bool(getattr(args, "ownership_axial_taper_all_slices", False)),
            str(getattr(args, "ownership_axial_taper_level_source", "completion_threshold")),
        )
    if any(int(row["owned_voxels"]) <= 0 for row in instance_rows):
        raise RuntimeError("Competitive ownership left at least one final instance empty")

    if args.audit_no_output:
        # This switch exists for memory/correctness acceptance on real frames
        # when disk is constrained. It intentionally stops before mkdir and
        # every writer, while exercising the exact production proposals,
        # reconciliation and cross-candidate competitive ownership above.
        # Keep the failure-reason histogram in stdout so cross-dataset tuning
        # can distinguish weak membrane evidence from a rotated-bound mismatch
        # without creating the normal instance_metrics.csv audit product.
        safe_fallback_reasons: dict[str, int] = {}
        for proposal in proposals:
            reason = proposal.candidate_safe_geometry_fallback_reason
            if reason:
                safe_fallback_reasons[reason] = safe_fallback_reasons.get(reason, 0) + 1
        print("Cell Lumen multi-instance FineShape no-output audit completed", flush=True)
        print(
            f"Candidates={len(candidates)}, output instances={len(instance_rows)}, "
            f"owned voxels={int(np.count_nonzero(labels))}, "
            f"irregular supports={sum(int(p.irregular_support_sidecar_used) for p in proposals)}, "
            f"local evidence fallbacks={sum(int(p.candidate_local_evidence_fallback_used) for p in proposals)}, "
            f"safe fallbacks={sum(int(p.candidate_safe_geometry_fallback_used) for p in proposals)}",
            flush=True,
        )
        print(
            "Safe fallback reasons="
            + (str(dict(sorted(safe_fallback_reasons.items()))) if safe_fallback_reasons else "{}"),
            flush=True,
        )
        if args.candidate_adaptive_evidence_controller_enabled:
            adaptive_stops: dict[str, int] = {}
            for proposal in proposals:
                reason = proposal.candidate_adaptive_stop_reason
                adaptive_stops[reason] = adaptive_stops.get(reason, 0) + 1
            print(
                "Adaptive evidence="
                f"{sum(int(p.candidate_adaptive_evidence_used) for p in proposals)}, "
                f"stops={dict(sorted(adaptive_stops.items()))}",
                flush=True,
            )
        if args.candidate_raw_intensity_completion_enabled:
            print(
                "Raw-intensity completion="
                f"{sum(int(p.candidate_raw_intensity_completion_used) for p in proposals)}, "
                f"added_voxels={sum(p.candidate_raw_intensity_completion_added_voxels for p in proposals)}",
                flush=True,
            )
        if args.irregular_support_halo_completion_enabled:
            print(
                "Irregular support halo completion="
                f"{sum(int(p.irregular_support_halo_completion_used) for p in proposals)}, "
                f"added_voxels={sum(p.irregular_support_halo_completion_added_voxels for p in proposals)}, "
                "z_slices="
                f"{sum(p.irregular_support_halo_completion_original_z_slices for p in proposals)}"
                "->"
                f"{sum(p.irregular_support_halo_completion_final_z_slices for p in proposals)}",
                flush=True,
            )
        if args.ownership_axial_tail_trim_enabled:
            print(
                "Ownership axial tail trim="
                f"{sum(int(row['ownership_axial_tail_trim_used']) for row in instance_rows)}, "
                f"trimmed_voxels={axial_tail_trimmed_voxels}",
                flush=True,
            )
        if getattr(args, "ownership_axial_taper_enabled", False):
            print(
                "Ownership axial cap taper="
                f"{sum(int(row.get('ownership_axial_taper_used', 0)) for row in instance_rows)}, "
                f"removed_voxels={axial_taper_removed_voxels}",
                flush=True,
            )
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    core.write_tiff(args.output_dir / "instance_labels.tif", labels)
    core.write_tiff(args.output_dir / "body_instance_labels.tif", body_labels)
    core.write_tiff(
        args.output_dir / "protrusion_instance_labels.tif",
        np.zeros(raw.shape, dtype=np.uint16),
    )
    core.write_tiff(
        args.output_dir / "union_mask.tif",
        (labels > 0).astype(np.uint8) * 255,
    )
    core.write_tiff(
        args.output_dir / "local_contrast.tif",
        np.round(contrast * 65535.0).astype(np.uint16),
    )
    write_csv(args.output_dir / "instance_map.csv", instance_rows)
    write_csv(args.output_dir / "instance_metrics.csv", instance_rows)
    write_csv(
        args.output_dir / "reconciliation_pairs.csv",
        pair_rows,
        fields=[
            "left_name", "right_name", "left_evidence_voxels", "right_evidence_voxels",
            "intersection_voxels", "evidence_iou", "evidence_containment",
            "merge_candidate", "applied",
        ],
    )
    if apply_reconciliation:
        write_reconciled_csv(
            args.output_dir / "reconciled_cells.csv",
            fieldnames,
            proposals,
            groups,
        )
        provenance_rows = [row for row in instance_rows if int(row["source_count"]) > 1]
        write_csv(args.output_dir / "reconciliation_provenance.csv", provenance_rows)
    if args.surface_continuous_bound_v3_sidecar_enabled:
        # This file is only a source for a derived display/export mesh. The
        # integer labels, detector CSV and competitive ownership stay unchanged.
        write_continuous_bound_v3_sidecar(
            args.output_dir / "instance_surface_sources_v3.npz",
            proposals,
            groups,
            apply_reconciliation,
            args,
        )

    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "value"])
        writer.writerows((
            ("algorithm", "cell_lumen_multi_instance_fine_shape_v1"),
            ("source", args.raw),
            ("source_candidates", len(candidates)),
            ("successful_proposals", len(proposals)),
            ("output_instances", len(instance_rows)),
            ("model_z_scale", args.z_scale),
            ("voxel_size_z", args.voxel_size_z),
            ("voxel_size_y", args.voxel_size_y),
            ("voxel_size_x", args.voxel_size_x),
            ("high_threshold", high_threshold),
            ("low_threshold", low_threshold),
            ("body_voxels", int(np.count_nonzero(body_labels))),
            ("protrusion_voxels", 0),
            ("union_voxels", int(np.count_nonzero(labels))),
            ("reconciliation_enabled", int(args.reconciliation_enabled)),
            ("reconciliation_apply", int(apply_reconciliation)),
            ("reconciliation_groups", sum(1 for group in groups if len(group) > 1)),
            ("candidate_axial_seed_fallback_enabled", int(
                args.candidate_axial_seed_fallback_enabled
            )),
            ("candidate_axial_seed_normal_fraction",
                args.center_body_min_axial_evidence_fraction),
            ("candidate_axial_seed_fallback_fraction",
                args.candidate_axial_seed_fallback_fraction),
            ("candidate_axial_seed_fallback_used_count", sum(
                int(proposal.candidate_axial_seed_fallback_used)
                for proposal in proposals
            )),
            ("candidate_safe_geometry_fallback_enabled", int(
                args.candidate_safe_geometry_fallback_enabled
            )),
            ("candidate_safe_geometry_fallback_scale",
                args.candidate_safe_geometry_fallback_scale),
            ("candidate_safe_geometry_fallback_used_count", sum(
                int(proposal.candidate_safe_geometry_fallback_used)
                for proposal in proposals
            )),
            ("candidate_safe_geometry_fallback_source_names", "|".join(
                proposal.candidate.name
                for proposal in proposals
                if proposal.candidate_safe_geometry_fallback_used
            )),
            ("candidate_safe_geometry_fallback_reasons", "|".join(
                f"{proposal.candidate.name}:{proposal.candidate_safe_geometry_fallback_reason}"
                for proposal in proposals
                if proposal.candidate_safe_geometry_fallback_used
            )),
            ("candidate_safe_geometry_fallback_confidence",
                SAFE_GEOMETRY_FALLBACK_CONFIDENCE),
            ("irregular_support_sidecar_enabled", int(
                args.irregular_support_sidecar_enabled
            )),
            ("irregular_support_sidecar_used_count", sum(
                int(proposal.irregular_support_sidecar_used)
                for proposal in proposals
            )),
            ("irregular_support_sidecar_schema", IRREGULAR_SUPPORT_SCHEMA),
            ("irregular_support_sidecar_fallback_reason",
                irregular_support_fallback_reason),
            ("candidate_local_evidence_fallback_enabled", int(
                args.candidate_local_evidence_fallback_enabled
            )),
            ("candidate_local_evidence_roi_scale",
                args.candidate_local_evidence_roi_scale),
            ("candidate_local_evidence_low_percentile",
                args.candidate_local_evidence_low_percentile),
            ("candidate_local_evidence_high_percentile",
                args.candidate_local_evidence_high_percentile),
            ("candidate_local_evidence_fallback_used_count", sum(
                int(proposal.candidate_local_evidence_fallback_used)
                for proposal in proposals
            )),
            ("candidate_local_evidence_source_names", "|".join(
                proposal.candidate.name
                for proposal in proposals
                if proposal.candidate_local_evidence_fallback_used
            )),
            ("surface_continuous_bound_v3_sidecar_enabled", int(
                args.surface_continuous_bound_v3_sidecar_enabled
            )),
            # V1 intentionally exports measured bodies only. Record that fact
            # in the scientific sidecar so an empty protrusion volume cannot be
            # misread later as a failed attempt to model A549-like appendages.
            ("protrusion_growth_enabled", 0),
        ))
        if args.candidate_adaptive_evidence_controller_enabled:
            writer.writerows((
                ("candidate_adaptive_evidence_controller_enabled", 1),
                ("candidate_adaptive_evidence_percentile_ladder", "|".join(
                    f"{low:g}/{high:g}"
                    for low, high in ADAPTIVE_EVIDENCE_PERCENTILE_LADDER
                )),
                ("candidate_adaptive_evidence_target_prior_occupancy",
                    args.candidate_adaptive_evidence_target_prior_occupancy),
                ("candidate_adaptive_evidence_min_occupancy_gain",
                    args.candidate_adaptive_evidence_min_occupancy_gain),
                ("candidate_adaptive_evidence_max_shell_leakage",
                    args.candidate_adaptive_evidence_max_shell_leakage),
                ("candidate_adaptive_evidence_min_interior_contrast_support",
                    args.candidate_adaptive_evidence_min_interior_contrast_support),
                ("candidate_adaptive_evidence_max_added_neighbor_overlap",
                    args.candidate_adaptive_evidence_max_added_neighbor_overlap),
                ("candidate_adaptive_evidence_used_count", sum(
                    int(proposal.candidate_adaptive_evidence_used)
                    for proposal in proposals
                )),
                ("candidate_adaptive_evidence_stop_reasons", "|".join(
                    f"{proposal.candidate.name}:{proposal.candidate_adaptive_stop_reason}"
                    for proposal in proposals
                )),
            ))
        if args.candidate_raw_intensity_completion_enabled:
            writer.writerows((
                ("candidate_raw_intensity_completion_enabled", 1),
                ("candidate_raw_intensity_completion_threshold_method",
                    "triangle_local_histogram"),
                ("candidate_raw_intensity_completion_xy_sigma",
                    args.candidate_raw_intensity_completion_xy_sigma),
                ("candidate_raw_intensity_completion_z_sigma",
                    args.candidate_raw_intensity_completion_z_sigma),
                ("candidate_raw_intensity_completion_prior_scale",
                    args.candidate_raw_intensity_completion_prior_scale),
                ("candidate_raw_intensity_completion_shell_scale",
                    args.candidate_raw_intensity_completion_shell_scale),
                ("candidate_raw_intensity_completion_close_radius_pixels",
                    args.candidate_raw_intensity_completion_close_radius_pixels),
                ("candidate_raw_intensity_completion_used_count", sum(
                    int(proposal.candidate_raw_intensity_completion_used)
                    for proposal in proposals
                )),
                ("candidate_raw_intensity_completion_added_voxels", sum(
                    proposal.candidate_raw_intensity_completion_added_voxels
                    for proposal in proposals
                )),
            ))
        if args.irregular_support_halo_completion_enabled:
            writer.writerows((
                ("irregular_support_halo_completion_enabled", 1),
                ("irregular_support_halo_completion_threshold_method",
                    "local_background_tukey_hysteresis"),
                ("irregular_support_halo_completion_used_count", sum(
                    int(proposal.irregular_support_halo_completion_used)
                    for proposal in proposals
                )),
                ("irregular_support_halo_completion_added_voxels", sum(
                    proposal.irregular_support_halo_completion_added_voxels
                    for proposal in proposals
                )),
                ("irregular_support_halo_completion_original_z_slices", sum(
                    proposal.irregular_support_halo_completion_original_z_slices
                    for proposal in proposals
                )),
                ("irregular_support_halo_completion_final_z_slices", sum(
                    proposal.irregular_support_halo_completion_final_z_slices
                    for proposal in proposals
                )),
                ("surface_continuous_bound_v3_evidence_only_enabled", int(
                    args.surface_continuous_bound_v3_evidence_only_enabled
                )),
            ))
        if args.ownership_axial_tail_trim_enabled:
            writer.writerows((
                ("ownership_axial_tail_trim_enabled", 1),
                ("ownership_axial_tail_trim_threshold_method", "otsu_area_profile"),
                ("ownership_axial_tail_trim_used_count", sum(
                    int(row["ownership_axial_tail_trim_used"])
                    for row in instance_rows
                )),
                ("ownership_axial_tail_trimmed_voxels", axial_tail_trimmed_voxels),
            ))
        if getattr(args, "ownership_axial_taper_enabled", False):
            # This block writes through the same csv writer as every other
            # summary section above. An earlier edit invented a summary_rows
            # list that does not exist here, which raised NameError after all
            # computation had finished and made Studio report exit code 1.
            writer.writerows((
                ("ownership_axial_taper_instances", sum(
                    int(row.get("ownership_axial_taper_used", 0))
                    for row in instance_rows
                )),
                ("ownership_axial_taper_removed_voxels", axial_taper_removed_voxels),
            ))

    ratio = args.voxel_size_z / max(0.5 * (args.voxel_size_x + args.voxel_size_y), 1.0e-12)
    print("Cell Lumen multi-instance FineShape V1 completed", flush=True)
    print(
        f"Candidates={len(candidates)}, output instances={len(instance_rows)}, "
        f"owned voxels={int(np.count_nonzero(labels))}",
        flush=True,
    )
    print(
        f"Model z scale={args.z_scale:g}; acquisition z/xy ratio={ratio:g}; "
        f"difference={abs(ratio - args.z_scale):g}",
        flush=True,
    )
    print(f"FineShape output: {args.output_dir / 'instance_labels.tif'}", flush=True)


if __name__ == "__main__":
    main()
