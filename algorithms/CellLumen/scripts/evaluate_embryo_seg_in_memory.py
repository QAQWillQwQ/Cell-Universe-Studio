#!/usr/bin/env python3
"""Run CE FineShape and evaluate the five official SEG slices in memory.

The prediction function in this module has no GT argument and imports no SEG
data.  The caller loads one official label image only after a complete 3D
prediction volume has returned.  This makes the offline accuracy audit useful
without creating a route for GT to influence Cell Lumen or FineShape.

No image writer is imported or called.  Results are printed to stdout only;
TIFF, NPZ, preview and prediction CSV output is intentionally unsupported.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
FINE_SHAPE_TOOLS = (
    REPO_ROOT
    / "C++/config/A549 lung cancer/cell_illuminate_Tuning/tools"
)
if str(FINE_SHAPE_TOOLS) not in sys.path:
    sys.path.insert(0, str(FINE_SHAPE_TOOLS))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as fine_shape  # noqa: E402
from evaluate_embryo_seg_slices import (  # noqa: E402
    DEFAULT_GT_DIR,
    SliceKey,
    SliceMetric,
    aggregate_metrics,
    discover_seg_slices,
    evaluate_arrays,
    read_label_tiff,
)


DEFAULT_DATASET_DIR = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/"
    "C.elegans_developing embryo_Fluo-N3DH-CE_Training 1.54G"
)
DEFAULT_CENTER_AUDIT_DIR = Path(
    "/Volumes/T9/🦠Cell Universe/🟣Output/"
    "🪐Ultimate_Goal/Algorithm_Output/CE_SAFE_GEOM_V1/full195"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "C++/config/C.elegans developing embryo/cell_Luminate_BestYaml/"
    "C_elegans_FineTopologySafeGeometryFallback_EXPERIMENTAL_v1.yaml"
)


# YAML names are translated explicitly so this audit executes the same
# FineTopology controls that Studio passes to the standalone Python process.
# Display-only V3 mesh options are intentionally absent because this evaluator
# measures the scientific integer ownership labels before surface rendering.
FINE_TOPOLOGY_ARGUMENTS: dict[str, tuple[str, type]] = {
    "fineTopologyMultiInstanceEnabled": ("multi_instance_enabled", bool),
    "fineTopologyCompetitiveOwnershipEnabled": (
        "competitive_ownership_enabled",
        bool,
    ),
    "fineTopologyCandidateReconciliationEnabled": (
        "reconciliation_enabled",
        bool,
    ),
    "fineTopologyCandidateReconciliationDiagnosticOnly": (
        "reconciliation_diagnostic_only",
        bool,
    ),
    "fineTopologyCandidateReconciliationApplyEnabled": (
        "reconciliation_apply",
        bool,
    ),
    "fineTopologyReconciliationMinEvidenceIoU": (
        "reconciliation_min_evidence_iou",
        float,
    ),
    "fineTopologyReconciliationMinEvidenceContainment": (
        "reconciliation_min_evidence_containment",
        float,
    ),
    "fineTopologyZScale": ("z_scale", float),
    "fineTopologyCandidateRawIntensityCompletionHalfMaxEnabled": (
        "candidate_raw_intensity_completion_half_max_enabled",
        bool,
    ),
    "fineTopologyCandidateRawIntensityCompletionHalfMaxFraction": (
        "candidate_raw_intensity_completion_half_max_fraction",
        float,
    ),
    "fineTopologyCandidateRawIntensityCompletionCorePercentile": (
        "candidate_raw_intensity_completion_core_percentile",
        float,
    ),
    "fineTopologyCandidateRawIntensityCompletionBackgroundPercentile": (
        "candidate_raw_intensity_completion_background_percentile",
        float,
    ),
    "fineTopologyCandidateAdaptiveEvidenceCoreQualityGateEnabled": (
        "candidate_adaptive_evidence_core_quality_gate_enabled",
        bool,
    ),
    "fineTopologyCandidateReconciliationConnectedBodyEnabled": (
        "reconciliation_connected_body_enabled",
        bool,
    ),
    "fineTopologyOwnershipAxialTaperEnabled": (
        "ownership_axial_taper_enabled",
        bool,
    ),
    "fineTopologyOwnershipAxialTaperAllSlices": (
        "ownership_axial_taper_all_slices",
        bool,
    ),
    "fineTopologySignalSigma": ("signal_sigma", float),
    "fineTopologyBackgroundSigma": ("background_sigma", float),
    "fineTopologyHighPercentile": ("high_percentile", float),
    "fineTopologyLowPercentile": ("low_percentile", float),
    "fineTopologyShrinkableEllipsoidUpperBoundScale": (
        "upper_bound_scale",
        float,
    ),
    "fineTopologyV2LocalDensityRadius": ("local_density_radius", int),
    "fineTopologyV2MinLateralSupportVoxels": (
        "min_lateral_support_voxels",
        int,
    ),
    "fineTopologyCenterBodyCloseRadiusPixels": (
        "center_body_close_radius_pixels",
        int,
    ),
    "fineTopologyCenterBodyMinSliceArea": ("center_body_min_slice_area", int),
    "fineTopologyCenterBodySeedTolerancePixels": (
        "center_body_seed_tolerance_pixels",
        float,
    ),
    "fineTopologyCenterBodyPropagationDilationPixels": (
        "center_body_propagation_dilation_pixels",
        int,
    ),
    "fineTopologyCenterBodyMinOverlap": ("center_body_min_overlap", float),
    "fineTopologyCenterBodyMinAreaRatio": (
        "center_body_min_area_ratio",
        float,
    ),
    "fineTopologyCenterBodyMaxAreaRatio": (
        "center_body_max_area_ratio",
        float,
    ),
    "fineTopologyCenterBodyMinAxialEvidenceFraction": (
        "center_body_min_axial_evidence_fraction",
        float,
    ),
    "fineTopologyCandidateAxialSeedFallbackEnabled": (
        "candidate_axial_seed_fallback_enabled",
        bool,
    ),
    "fineTopologyCandidateAxialSeedFallbackFraction": (
        "candidate_axial_seed_fallback_fraction",
        float,
    ),
    "fineTopologyCandidateLocalEvidenceFallbackEnabled": (
        "candidate_local_evidence_fallback_enabled",
        bool,
    ),
    "fineTopologyCandidateLocalEvidenceRoiScale": (
        "candidate_local_evidence_roi_scale",
        float,
    ),
    "fineTopologyCandidateLocalEvidenceLowPercentile": (
        "candidate_local_evidence_low_percentile",
        float,
    ),
    "fineTopologyCandidateLocalEvidenceHighPercentile": (
        "candidate_local_evidence_high_percentile",
        float,
    ),
    "fineTopologyCandidateLocalEvidenceMinPositiveVoxels": (
        "candidate_local_evidence_min_positive_voxels",
        int,
    ),
    "fineTopologyCandidateLocalEvidenceMinSliceAreaFraction": (
        "candidate_local_evidence_min_slice_area_fraction",
        float,
    ),
    "fineTopologyCandidateAdaptiveEvidenceControllerEnabled": (
        "candidate_adaptive_evidence_controller_enabled",
        bool,
    ),
    "fineTopologyCandidateAdaptiveEvidenceTargetPriorOccupancy": (
        "candidate_adaptive_evidence_target_prior_occupancy",
        float,
    ),
    "fineTopologyCandidateAdaptiveEvidenceMinOccupancyGain": (
        "candidate_adaptive_evidence_min_occupancy_gain",
        float,
    ),
    "fineTopologyCandidateAdaptiveEvidenceMaxShellLeakage": (
        "candidate_adaptive_evidence_max_shell_leakage",
        float,
    ),
    "fineTopologyCandidateAdaptiveEvidenceMinInteriorContrastSupport": (
        "candidate_adaptive_evidence_min_interior_contrast_support",
        float,
    ),
    "fineTopologyCandidateAdaptiveEvidenceMaxAddedNeighborOverlap": (
        "candidate_adaptive_evidence_max_added_neighbor_overlap",
        float,
    ),
    "fineTopologyCandidateSafeGeometryFallbackEnabled": (
        "candidate_safe_geometry_fallback_enabled",
        bool,
    ),
    "fineTopologyCandidateSafeGeometryFallbackScale": (
        "candidate_safe_geometry_fallback_scale",
        float,
    ),
    "fineTopologyCandidateRawIntensityCompletionEnabled": (
        "candidate_raw_intensity_completion_enabled",
        bool,
    ),
    "fineTopologyCandidateRawIntensityCompletionXYSigma": (
        "candidate_raw_intensity_completion_xy_sigma",
        float,
    ),
    "fineTopologyCandidateRawIntensityCompletionZSigma": (
        "candidate_raw_intensity_completion_z_sigma",
        float,
    ),
    "fineTopologyCandidateRawIntensityCompletionPriorScale": (
        "candidate_raw_intensity_completion_prior_scale",
        float,
    ),
    "fineTopologyCandidateRawIntensityCompletionShellScale": (
        "candidate_raw_intensity_completion_shell_scale",
        float,
    ),
    "fineTopologyCandidateRawIntensityCompletionCloseRadiusPixels": (
        "candidate_raw_intensity_completion_close_radius_pixels",
        int,
    ),
    "fineTopologyOwnershipAxialTailTrimEnabled": (
        "ownership_axial_tail_trim_enabled",
        bool,
    ),
}


def find_fine_topology_mapping(document: object) -> dict[str, object] | None:
    """Find one YAML mapping that owns FineTopology controls.

    CE experimental wrappers keep these fields in ``fine_topology`` while the
    older Pavac wrappers keep them in ``cell_lumen``. Runtime meaning comes
    from the field names, not either container name, so the offline regression
    reader follows the same container-independent rule as Studio.
    """

    if not isinstance(document, dict):
        return None
    if any(
        isinstance(key, str) and key.startswith("fineTopology")
        for key in document
    ):
        return document
    for value in document.values():
        found = find_fine_topology_mapping(value)
        if found is not None:
            return found
    return None


def read_fine_topology(
    config_path: Path,
    _seen: set[Path] | None = None,
) -> dict[str, object]:
    """Read the same relative base-config chain that Studio resolves."""

    resolved = config_path.resolve()
    seen = set() if _seen is None else set(_seen)
    if resolved in seen:
        raise ValueError(f"FineTopology base_config cycle at {config_path}")
    seen.add(resolved)
    with config_path.open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError(f"FineTopology config must contain a YAML mapping: {config_path}")
    merged: dict[str, object] = {}
    base_name = document.get("base_config")
    if base_name not in (None, ""):
        if not isinstance(base_name, str):
            raise TypeError(f"base_config must be a path string: {config_path}")
        base_path = (config_path.parent / base_name).resolve()
        merged.update(read_fine_topology(base_path, seen))
    section = find_fine_topology_mapping(document)
    if section is None:
        return merged
    merged.update(section)
    return merged


def _default_fine_shape_args(raw_path: Path, cell_csv: Path) -> argparse.Namespace:
    """Use production argparse defaults without calling the output-writing main."""

    previous_argv = sys.argv
    try:
        sys.argv = [
            "prototype_cell_lumen_fine_shape_multi_instance_v1.py",
            "--raw",
            str(raw_path),
            "--cell-csv",
            str(cell_csv),
            "--output-dir",
            "<in-memory-output-disabled>",
            "--multi-instance-enabled",
            "--competitive-ownership-enabled",
        ]
        return fine_shape.parse_args()
    finally:
        sys.argv = previous_argv


def make_fine_shape_args(
    raw_path: Path,
    cell_csv: Path,
    config_path: Path,
) -> argparse.Namespace:
    args = _default_fine_shape_args(raw_path, cell_csv)
    section = read_fine_topology(config_path)
    for yaml_name, (argument_name, value_type) in FINE_TOPOLOGY_ARGUMENTS.items():
        if yaml_name not in section:
            continue
        value = section[yaml_name]
        if value_type is bool:
            if not isinstance(value, bool):
                raise TypeError(f"{yaml_name} must be true or false, found {value!r}")
            parsed = value
        else:
            if isinstance(value, bool):
                raise TypeError(f"{yaml_name} must be numeric, found {value!r}")
            parsed = value_type(value)
        setattr(args, argument_name, parsed)
    fine_shape.validate_args(args)
    return args


def predict_labels_in_memory(
    raw_path: Path,
    cell_csv: Path,
    config_path: Path,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Return scientific labels without accepting, reading or writing GT."""

    args = make_fine_shape_args(raw_path, cell_csv, config_path)
    raw = fine_shape.core.read_tiff(raw_path)
    _fieldnames, candidates = fine_shape.read_candidates(cell_csv)
    contrast = fine_shape.core.local_contrast(
        raw,
        args.signal_sigma,
        args.background_sigma,
    )
    positive = contrast[contrast > 0.0]
    if positive.size == 0:
        raise RuntimeError("Local contrast volume has no positive values")
    high_threshold = float(np.percentile(positive, args.high_percentile))
    low_threshold = float(np.percentile(positive, args.low_percentile))
    high = contrast >= high_threshold
    low = contrast >= low_threshold
    prepared_support = fine_shape.prepare_center_only_support(
        contrast,
        low,
        high,
        args,
    )

    if args.candidate_adaptive_evidence_controller_enabled:
        proposals, failures = (
            fine_shape.build_candidate_adaptive_evidence_proposals(
                raw,
                contrast,
                low,
                high,
                candidates,
                args,
                prepared_support,
            )
        )
    else:
        # Keep the same explicit switch-off branch as the production entry
        # point so this evaluator can also prove legacy label hashes unchanged.
        proposals = []
        failures = []
        for candidate in candidates:
            try:
                proposals.append(
                    fine_shape.build_candidate_proposal_with_safe_fallback(
                        raw,
                        contrast,
                        low,
                        high,
                        candidate,
                        args,
                        prepared_support,
                    )
                )
            except Exception as exc:
                failures.append({"name": candidate.name, "error": str(exc)})
    if failures:
        raise RuntimeError(f"{len(failures)} FineShape candidates failed: {failures}")
    if not proposals:
        raise RuntimeError("Every FineShape candidate failed")

    groups, _pair_rows = fine_shape.reconciliation_groups(proposals, args, raw.shape)
    fine_shape.complete_proposals_from_raw_intensity(raw, proposals, args)
    apply_reconciliation = bool(
        args.reconciliation_enabled and args.reconciliation_apply
    )
    labels, _body_labels, instance_rows = fine_shape.assign_ownership(
        proposals,
        groups,
        apply_reconciliation,
        raw.shape,
    )
    fine_shape.trim_ownership_axial_tails(
        labels,
        _body_labels,
        instance_rows,
        bool(args.ownership_axial_tail_trim_enabled),
    )
    # The taper runs after the trim so the existing trim output is untouched
    # when the taper switch is off. It needs the same smoothed volume the
    # boundary completion uses, so a flat cap is measured on the same data the
    # accepted boundary came from.
    if bool(getattr(args, "ownership_axial_taper_enabled", False)):
        fine_shape.taper_ownership_axial_caps(
            labels,
            _body_labels,
            instance_rows,
            fine_shape.smooth_raw_intensity_for_completion(
                raw,
                float(args.candidate_raw_intensity_completion_xy_sigma),
                float(args.candidate_raw_intensity_completion_z_sigma),
            ),
            True,
            bool(getattr(args, "ownership_axial_taper_all_slices", False)),
            str(getattr(args, "ownership_axial_taper_level_source", "completion_threshold")),
        )
    if not apply_reconciliation and len(instance_rows) != len(candidates):
        raise RuntimeError(
            "Offline CE baseline must preserve one instance per detector candidate"
        )
    if apply_reconciliation and len(instance_rows) > len(candidates):
        raise RuntimeError(
            "FineShape reconciliation created more shapes than detector candidates"
        )
    if any(int(row["owned_voxels"]) <= 0 for row in instance_rows):
        raise RuntimeError("Competitive ownership left a candidate instance empty")
    return labels, instance_rows


def evaluate_key_in_memory(
    key: SliceKey,
    raw_path: Path,
    cell_csv: Path,
    config_path: Path,
    min_iou: float,
    *,
    predictor: Callable[
        [Path, Path, Path],
        tuple[np.ndarray, list[dict[str, object]]],
    ] = predict_labels_in_memory,
    gt_reader: Callable[[Path], np.ndarray] = read_label_tiff,
) -> tuple[SliceMetric, list[dict[str, object]]]:
    """Predict first, then allow the offline-only GT reader to run."""

    labels, instance_rows = predictor(raw_path, cell_csv, config_path)
    if labels.ndim != 3:
        raise ValueError(f"FineShape prediction must be 3D, found {labels.shape}")
    if key.z_index < 0 or key.z_index >= labels.shape[0]:
        raise IndexError(
            f"Prediction has {labels.shape[0]} Z slices, requested {key.z_index}"
        )
    prediction = np.asarray(labels[key.z_index]).copy()

    # This is the first GT read in the complete frame path.  Prediction is a
    # detached array by this point, so SEG can only measure it, never alter it.
    gt = gt_reader(key.gt_path)
    if gt.ndim != 2:
        raise ValueError(f"Official SEG must be one 2D label image: {key.gt_path}")
    metric = evaluate_arrays(
        gt,
        prediction,
        frame=key.frame,
        z_index=key.z_index,
        gt_path=key.gt_path,
        prediction_path=Path("<in-memory-fineshape-labels>"),
        min_iou=min_iou,
    )
    return metric, instance_rows


def render_frame_path(template: str, frame: int) -> Path:
    try:
        return Path(template.format(frame=frame, frame03=f"{frame:03d}"))
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"Invalid frame path template {template!r}: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    parser.add_argument(
        "--raw-template",
        default=str(DEFAULT_DATASET_DIR / "01/t{frame03}.tif"),
    )
    parser.add_argument(
        "--cell-csv-template",
        default=str(
            DEFAULT_CENTER_AUDIT_DIR
            / "f{frame03}/cell_lumen_f{frame03}.csv"
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--min-instance-iou", type=float, default=0.5)
    args = parser.parse_args()

    metrics: list[SliceMetric] = []
    for key in discover_seg_slices(args.gt_dir):
        raw_path = render_frame_path(args.raw_template, key.frame)
        cell_csv = render_frame_path(args.cell_csv_template, key.frame)
        if not raw_path.is_file():
            raise FileNotFoundError(f"Missing raw frame: {raw_path}")
        if not cell_csv.is_file():
            raise FileNotFoundError(f"Missing detector CSV: {cell_csv}")
        metric, instance_rows = evaluate_key_in_memory(
            key,
            raw_path,
            cell_csv,
            args.config,
            args.min_instance_iou,
        )
        metrics.append(metric)
        safe_count = sum(
            int(row["candidate_safe_geometry_fallback_used"])
            for row in instance_rows
        )
        axial_count = sum(
            int(row["candidate_axial_seed_fallback_used"])
            for row in instance_rows
        )
        print(
            f"f{metric.frame:03d} z{metric.z_index:03d} "
            f"union Dice={metric.union_dice:.6f} IoU={metric.union_iou:.6f} "
            f"objects={metric.matched_objects}/{metric.gt_objects} "
            f"recall={metric.object_recall:.6f} "
            f"matched IoU={metric.mean_matched_iou:.6f} "
            f"pred objects={metric.pred_objects} candidates={len(instance_rows)} "
            f"axial={axial_count} safe={safe_count}",
            flush=True,
        )
        del instance_rows
        gc.collect()

    total = aggregate_metrics(metrics)
    print(
        "TOTAL "
        f"slices={total['slices']} union Dice={total['union_dice']:.6f} "
        f"IoU={total['union_iou']:.6f} objects={total['matched_objects']}/"
        f"{total['gt_objects']} recall={total['object_recall']:.6f} "
        f"matched IoU={total['mean_matched_iou']:.6f} "
        f"pred objects={total['pred_objects']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
