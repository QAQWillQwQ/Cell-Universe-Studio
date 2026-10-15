#!/usr/bin/env python3
"""Build the standalone, pixel-routed Cell Lumen stage YAML, version 3.

Version 3 differs from version 2 only in which CE FineTopology wrapper it
materializes. The CE shape source moves from the V4 axial tail trim to the
V5 wrapper, which adds a candidate-local half maximum boundary and an end
slice cap taper. Both are opt-in switches, so every other data set profile
in this file is byte identical to the stage v2 output.

This builder expands every inherited source YAML so the review artifact has no
machine-specific base_config dependency. Runtime routing rules contain only
GT-free image measurements. The script writes YAML only; it never writes image
stacks, masks, NPZ files, or evaluation annotations.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml


REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPO
    / "C++"
    / "config"
    / "🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v3.yaml"
)


def merge_maps(base: Any, override: Any) -> Any:
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key == "base_config":
            continue
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = merge_maps(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_effective(path: Path) -> dict[str, Any]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    base = document.get("base_config")
    if base:
        return merge_maps(load_effective((path.parent / base).resolve()), document)
    return document


def profile(expanded: dict[str, Any], source: str, note: str) -> dict[str, Any]:
    result = copy.deepcopy(expanded)
    if not all(key in result for key in ("cellType", "cell", "simulation", "prob")):
        raise ValueError(f"profile is not an expanded runnable config: {source}")
    result.setdefault("cell_lumen", {})[
        "legacyDatasetPathInferenceDisabled"
    ] = True
    result.pop("base_config", None)
    return {
        "source_baseline": source,
        "stage_note": note,
        "expanded_config": result,
    }


def feature(name: str, minimum: float, maximum: float) -> dict[str, Any]:
    return {"feature": name, "min": minimum, "max": maximum}


def rule(name: str, *features: dict[str, Any]) -> dict[str, Any]:
    return {"profile": name, "features": list(features)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    a549_path = REPO / "C++/config/A549 lung cancer/A549_cell_illuminate_FineShape_ShrinkableEllipsoid_v5_20260811.yaml"
    pavac_path = REPO / "C++/config/Dr.Pavac's Datasets/CellLuminate_pavac_ComprehensiveBest/AdaptivePeakShape_08052026.1212_FineTopologyMultiInstance_ContinuousBoundV3_v1.yaml"
    ce_path = REPO / "C++/config/C.elegans developing embryo/cell_Luminate_BestYaml/C_elegans_DensityAuto_Best.yaml"
    ce_shape_path = REPO / "C++/config/C.elegans developing embryo/cell_Luminate_BestYaml/C_elegans_FineTopologyHalfMaxBoundaryAxialTaper_EXPERIMENTAL_v5.yaml"
    dros_path = REPO / "C++/config/Drosophila embryo/config_DrosophilaEmbryo.yaml"
    mda_path = REPO / "C++/config/MDA231/MDA231_IrregularConnectedBody_AdaptiveEvidenceV4_HaloRawSurface_STUDIO_EXPERIMENTAL_v1.yaml"
    original_path = REPO / "C++/config/Dr.Pavac's Datasets/Original_LowQuiality_Dataset/Cell_illuminate_yaml/LowQualityTailRoute_FineTopologyContinuousBoundV3_LatePeakXYRefine_EXPERIMENTAL_v2.yaml"

    a549 = load_effective(a549_path)
    pavac = load_effective(pavac_path)
    ce = load_effective(ce_path)
    ce_shape = load_effective(ce_shape_path)
    dros = load_effective(dros_path)
    mda = load_effective(mda_path)
    original = load_effective(original_path)

    # The same Pavac profile must accept a full acquisition and an externally
    # cropped acquisition. The crop route is armed only by ROI/edge pixel
    # continuity evidence in C++; no path, dataset name, frame number, or GT is
    # available to this profile. Sparse occupancy tightens the watershed mask
    # smoothly, while crowded fields return to the broader support endpoint.
    pavac_lumen = pavac.setdefault("cell_lumen", {})
    pavac_lumen.update(
        {
            "seededWatershedContrastNormalizerQuantile": 0.995,
            "seededWatershedCropContextAdaptationEnabled": True,
            "seededWatershedCropContextNormalizerQuantile": 0.989,
            "seededWatershedCropContextMaskPercentile": 88.0,
            "seededWatershedCropContextMaskDensityRoutingEnabled": True,
            "seededWatershedCropContextSparseMaskPercentile": 94.0,
            "seededWatershedCropContextMaskDensityRatioLow": 0.35,
            "seededWatershedCropContextMaskDensityRatioHigh": 0.50,
            "seededWatershedCropContextMinEdgeContinuity": 0.80,
            "finalMultiscaleCandidateRescueEnabled": True,
            "finalMultiscaleCandidateRescueRequireCropContext": True,
            "finalMultiscaleCandidateRescueMaxAdded": 1,
            "finalMultiscaleCandidateRescueMaxExistingDistance": 14.0,
        }
    )

    # The CE wrapper deliberately keeps Studio-only switches in an independent
    # top-level mapping so the proven C++ density profiles remain unchanged.
    # Materialize those switches inside each unified expanded profile here;
    # Studio will select the same profile that C++ selected from raw pixels.
    ce_geometry = ce_shape.get("fine_topology", {})
    if ce_geometry.get("fineTopologyPrototypeEnabled") is not True:
        raise ValueError("CE V5 FineTopology wrapper is not explicitly enabled")
    ce_names = [
        "F001_084_cell_lumen_v107_density_guarded_no_miss",
        "F085_120_temporal_repair_verified",
        "F121_170_deterministic_split_verified",
        "F170_174_late_baseline_verified",
    ]
    ce_profiles: dict[str, dict[str, Any]] = {}
    for name in ce_names:
        expanded = copy.deepcopy(ce["profiles"][name]["expanded_config"])
        expanded["cell_lumen"] = merge_maps(
            expanded.get("cell_lumen", {}), ce_geometry
        )
        # Keep the exclusive-ownership refinement off in production. The
        # full-sequence audit found that it can create a new miss on a frame
        # that was previously complete (f180), and a current-source rebuild
        # also changes the four-cell first frame from 4 outputs to 7. The
        # feature remains available as a default-off diagnostic option.
        expanded["cell_lumen"][
            "seededWatershedLowRescueRefineExclusiveOwnershipEnabled"
        ] = False
        ce_profiles[name] = expanded

    # The early-body collapse must work when biologists have only an image.
    # Keep its established density/valley safeguards but derive cluster scale
    # from current candidates, never a developer-specific initial CSV.
    ce_early_lumen = ce_profiles[ce_names[0]].setdefault("cell_lumen", {})
    ce_early_lumen["initialPriorCsvPath"] = ""
    ce_early_lumen["initialPriorClusterCollapseImageScaleEnabled"] = True
    ce_early_lumen["initialPriorClusterCollapseImageRadiusScale"] = 2.0
    ce_early_lumen[
        "initialPriorClusterCollapseImageNearestNeighborScale"
    ] = 1.5
    # Large early nuclei commonly create several false Z lobes. Keep the
    # high-recall add-only paths for denser frames, but do not immediately
    # undo the measured-body collapse while the published candidate set is
    # still sparse.
    ce_early_lumen["finalZPeakSplitMinCells"] = 1000
    ce_early_lumen["finalZProfileRescueMinCells"] = 1000
    ce_early_lumen["initialPriorClusterCollapseAmbiguousAddbackMinCells"] = 35
    ce_early_lumen["initialPriorClusterCollapseMaxCells"] = 80
    # Density centroids can be pulled between axial lobes inside one large
    # early nucleus.  Keep the signal-weighted candidate geometry instead;
    # it preserves the measured bright body without using a reference CSV.
    ce_early_lumen["initialPriorClusterCollapseDensityCentroidEnabled"] = False
    ce_early_lumen["initialPriorClusterCollapseAmbiguousAddbackMaxCells"] = 85
    ce_early_lumen["initialPriorClusterCollapseAmbiguousAddbackMaxPerGroup"] = 2
    ce_early_lumen["initialPriorClusterCollapseSkipAboveGroupCount"] = 90
    ce_early_lumen["finalLowDensityArtifactFilterEnabled"] = True
    ce_early_lumen["finalLowDensityArtifactFilterMinCells"] = 1
    ce_early_lumen["finalLowDensityArtifactFilterMaxCells"] = 40
    ce_early_lumen["finalLowDensityArtifactMaxMeanRatio"] = 0.75
    ce_early_lumen["finalLowDensityArtifactMaxVoxelRatio"] = 1.15
    ce_early_lumen["finalLowDensityArtifactMinNearestDistance"] = 40.0
    ce_early_lumen["finalLowDensityArtifactMaxMajorRadiusRatio"] = 0.55
    ce_early_lumen["finalLowDensityArtifactMaxMinorRadiusRatio"] = 0.55
    ce_early_lumen["finalMutualEllipsoidDuplicateFilterEnabled"] = True
    ce_early_lumen["finalMutualEllipsoidDuplicateFilterMinCells"] = 1
    ce_early_lumen["finalMutualEllipsoidDuplicateFilterMaxCells"] = 40
    ce_early_lumen["finalMutualEllipsoidDuplicateDeepOverlapEnabled"] = True
    ce_early_lumen[
        "finalMutualEllipsoidDuplicateDeepOverlapMaxDistanceRatio"
    ] = 0.45
    ce_early_lumen["finalMutualEllipsoidDuplicateRequireImageFitted"] = False
    ce_early_lumen["finalMutualEllipsoidDuplicatePreferSupportMass"] = True
    ce_early_lumen["finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled"] = False

    # In the crowded late embryo, valid nuclei can be closer than the sparse
    # profile's fixed rescue separation. Publish additional image-supported
    # low-threshold bodies at a smaller spacing; the independent GT audit runs
    # only after prediction and is not an input to this setting.
    ce_late_lumen = ce_profiles[ce_names[3]].setdefault("cell_lumen", {})
    # Late nuclei are often genuine close pairs.  Let the primary watershed
    # retain separate locally supported peaks instead of adding a broad cloud
    # of post-hoc fine peaks after ownership has already been decided.
    ce_late_lumen["seededWatershedMinSeedDistance"] = 20.0
    ce_late_lumen["seededWatershedCloseSeedMinDistance"] = 10.0
    ce_late_lumen["seededWatershedMinValleyDrop"] = 1.0
    ce_late_lumen["seededWatershedMaxSeeds"] = 650
    ce_late_lumen["seededWatershedLowRescueMinDistance"] = 14.0
    ce_late_lumen["seededWatershedLowRescueClusterDistance"] = 20.0
    ce_late_lumen["seededWatershedLowRescueMaxAdded"] = 32
    ce_late_lumen["seededWatershedLowRescueClosePeakOverflowEnabled"] = False
    ce_late_lumen["finalZPeakSplitEnabled"] = True
    ce_late_lumen["finalZPeakSplitMinCells"] = 280
    ce_late_lumen["finalZPeakSplitMaxCells"] = 500
    ce_late_lumen["finalZPeakSplitMaxAdded"] = 64
    ce_late_lumen["finalZPeakSplitAddOnlyEnabled"] = True
    ce_late_lumen["finalZPeakSplitAddOnlyBestChildOnly"] = True
    ce_late_lumen["finalZPeakSplitMinMajorRadius"] = 18.0
    ce_late_lumen["finalZPeakSplitRadiusXY"] = 22.0
    ce_late_lumen["finalZPeakSplitQuantile"] = 0.76
    ce_late_lumen["finalZPeakSplitMinPeakScoreFraction"] = 0.42
    ce_late_lumen["finalZPeakSplitLocal3DFallbackEnabled"] = True
    ce_late_lumen["finalZPeakSplitPreferLocal3D"] = True
    ce_late_lumen["finalZPeakSplitLocal3DCentroidRadiusXY"] = 12.0
    ce_late_lumen["finalZPeakSplitLocal3DCentroidHalfWindowScaled"] = 18.0
    ce_late_lumen["finalZPeakSplitMinSeparationScaled"] = 16.0
    ce_late_lumen["finalZPeakSplitMaxSeparationScaled"] = 58.0
    ce_late_lumen["finalZPeakSplitMaxCenterShiftXY"] = 32.0
    ce_late_lumen["finalZPeakSplitRadiusScale"] = 0.82
    ce_late_lumen["finalZPeakSplitPrioritizeCandidates"] = True
    ce_late_lumen["finalZPeakSplitPriorityMinPeakShiftScaled"] = 8.0
    ce_late_lumen["finalZPeakSplitPriorityScoreWeight"] = 0.02
    ce_late_lumen["finalZPeakSplitBeforeCollapseEnabled"] = True
    ce_late_lumen["finalFinePeakRescueEnabled"] = False

    profiles: dict[str, dict[str, Any]] = {
        "PAVAC_V3_DEFAULT": profile(
            pavac,
            "Pavac ContinuousBoundV3 v1 plus image-evidenced crop context v3",
            "Full acquisitions keep the baseline. A continuous acquisition-edge crop cue enables density-routed watershed support and one ledger-backed close-peak rescue.",
        ),
        "ORIGINAL_TAIL_ROUTE_V3": profile(
            original,
            "Original TailRoute ContinuousBoundV3 late-peak XY refine experimental v2",
            "Image-derived boundary repair and raw-tail late Z-peak XY refine stay opt-in inside this profile.",
        ),
        "A549_V5": profile(
            a549,
            "A549 shrinkable ellipsoid V5",
            "C++ profile keeps V5 settings; Studio stage surface is still fixed generic V3.",
        ),
        "DROS_BEST": profile(
            dros,
            "Drosophila standalone best v006 effective config",
            "Uses authored z scaling 5 after live profile replacement.",
        ),
        "MDA_PAVAC_V3_STAGE": profile(
            mda,
            "MDA231 safe full24 adaptive connected-body V4 with raw halo surface",
            "Pixel-selected profile applies the zero-new-miss V4 connected-body audit, grows accepted irregular support through local raw halo evidence, and renders a continuous physical-Z surface while preserving the default ellipsoid path elsewhere.",
        ),
    }
    for name in ce_names:
        profiles[name] = profile(
            ce_profiles[name],
            f"CE density auto profile {name} plus raw completion and axial-tail FineTopology v4",
            "Center stage is selected by raw pixels; Studio follows the same profile for GT-blind raw-boundary completion and per-instance axial-tail cleanup.",
        )

    # Intervals are deliberately multi-feature and non-overlapping on the
    # 29-frame raw-image audit. These are pilot-stage bounds, not a claim of
    # complete cross-dataset validation. An unmatched or tied input keeps the
    # Pavac default and prints the measured values for review.
    selector_rules = [
        rule(
            "ORIGINAL_TAIL_ROUTE_V3",
            feature("foreground_voxel_fraction", 0.85, 1.0),
            feature("intensity_median_position", 0.60, 1.0),
            feature("foreground_global_dispersion", 0.49, 0.58),
            feature("local_contrast_projection_largest_component_fraction", 0.90, 1.0),
        ),
        # Late low-quality acquisitions can lose the high-pedestal signature
        # while retaining two constant camera padding strips. This second raw
        # pixel signature selects the same boundary-aware behavior without
        # reading a dataset name, path or frame number.
        rule(
            "ORIGINAL_TAIL_ROUTE_V3",
            feature("acquisition_lateral_padding_side_count", 2.0, 4.0),
            feature("acquisition_lateral_padding_transition_confidence", 0.25, 1.0),
            feature("foreground_global_dispersion", 0.33, 0.41),
            feature("local_contrast_projection_largest_component_fraction", 0.60, 0.78),
        ),
        rule(
            "DROS_BEST",
            feature("foreground_global_elongation", 2.10, 2.60),
            feature("foreground_voxel_fraction", 0.09, 0.18),
            feature("intensity_log_dynamic_range", 2.80, 3.20),
            feature("z_range_projection_foreground_fraction", 0.45, 0.60),
        ),
        rule(
            "A549_V5",
            feature("foreground_global_dispersion", 0.14, 0.22),
            feature("foreground_global_flatness", 1.15, 1.40),
            feature("local_contrast_projection_foreground_fraction", 0.12, 0.22),
            feature("local_contrast_projection_largest_component_fraction", 0.35, 0.52),
        ),
        rule(
            "PAVAC_V3_DEFAULT",
            feature("foreground_global_dispersion", 0.24, 0.33),
            feature("foreground_global_elongation", 1.55, 2.05),
            feature("foreground_voxel_fraction", 0.008, 0.10),
            feature("foreground_global_flatness", 1.04, 1.34),
        ),
        rule(
            "MDA_PAVAC_V3_STAGE",
            feature("foreground_global_dispersion", 0.40, 0.47),
            feature("foreground_global_elongation", 0.90, 1.20),
            feature("foreground_global_flatness", 1.25, 1.80),
            feature("z_range_projection_foreground_fraction", 0.02, 0.075),
        ),
    ]

    ce_common = [
        feature("foreground_global_dispersion", 0.32, 0.48),
        # Mid-density embryo frames can briefly flatten above 1.15 while the
        # acquisition and intensity signatures remain CE-like.  Keep this
        # image-derived family gate broad enough that the tail-fraction stage
        # selector remains authoritative instead of falling back to Pavac.
        feature("foreground_global_flatness", 0.98, 1.25),
        feature("intensity_median_position", 0.0, 0.025),
        feature("z_range_projection_foreground_fraction", 0.20, 0.45),
    ]
    selector_rules.extend(
        [
            rule(
                ce_names[0],
                *ce_common,
                feature("raw_normalized_tail_fraction_10", 0.0, 0.149999999),
            ),
            rule(
                ce_names[1],
                *ce_common,
                feature("raw_normalized_tail_fraction_10", 0.15, 0.174999999),
            ),
            rule(
                ce_names[2],
                *ce_common,
                feature("raw_normalized_tail_fraction_10", 0.175, 0.214999999),
            ),
            rule(
                ce_names[3],
                *ce_common,
                feature("raw_normalized_tail_fraction_10", 0.215, 1.0),
            ),
        ]
    )

    fine_topology = {
        key: copy.deepcopy(value)
        for key, value in pavac.get("cell_lumen", {}).items()
        if key.startswith("fineTopology")
    }
    # A weak membrane candidate must not abort an otherwise valid center run.
    # This opt-in fallback keeps the center and emits a clearly lower-confidence
    # PCA proposal at 0.60 scale; it is not claimed as a measured fine boundary.
    fine_topology["fineTopologyCandidateSafeGeometryFallbackEnabled"] = True
    fine_topology["fineTopologyCandidateSafeGeometryFallbackScale"] = 0.60
    document = {
        # This remains the fail-closed display fallback for an unmatched or a
        # profile without an explicit topology. Current Studio reads the C++
        # pixel-selected profile after center detection and prefers its spec.
        "cell_lumen": fine_topology,
        "unified_density_profile_yaml": {
            "name": "Cell Lumen current best unified pixel dispatch stage v3",
            "generated_on": "2026-08-25",
            "status": "HUMAN_REVIEW_STAGE_NOT_FULLY_VALIDATED",
            "default_profile": "PAVAC_V3_DEFAULT",
            "runtime_density_profile_selection_enabled": False,
            "density_profile_selection_metric": "disabled_for_standalone_stage",
            "standalone_runtime_profile_selection_enabled": True,
            # Tracking locks physical Z calibration at startup, but the
            # embryo's raw pixel tail still evolves strongly from sparse to
            # dense phases. Re-evaluate these same image-only rules before
            # each frame so tracking and one-frame Studio runs use the same
            # phase profile without consulting frame number or dataset name.
            "tracking_runtime_profile_reselection_enabled": True,
            "standalone_runtime_profile_min_raw_feature_rules": 4,
            "standalone_runtime_profile_min_pilot_feature_rules": 0,
            "standalone_runtime_profile_soft_fallback_enabled": True,
            "standalone_runtime_profile_soft_fallback_min_score": 0.72,
            "standalone_runtime_profile_soft_fallback_min_margin": 0.06,
            # Dense multiscale ledgers are an offline observer. Keeping them
            # enabled in the production dispatcher adds seconds of work and a
            # large CSV per frame without changing output centers.
            "standalone_candidate_ledger_enabled": False,
            "standalone_candidate_ledger_write_csv": False,
            "standalone_candidate_ledger_sigma_xy": [0.5, 0.8, 1.2, 2.0, 3.5],
            "standalone_candidate_ledger_peak_percentile": 99.5,
            "standalone_candidate_ledger_ready_dog_prominence": 5.0,
            "standalone_candidate_ledger_ready_local_snr": 4.0,
            "standalone_candidate_ledger_min_support_voxels": 10,
            "standalone_candidate_ledger_min_support_physical_span": 6.0,
            "standalone_candidate_ledger_min_persistent_scales": 2,
            "standalone_candidate_ledger_existing_center_distance": 8.0,
            "standalone_runtime_profile_rules": selector_rules,
            "ambiguity_fallback": "Exact pixel intervals win. With no exact match, a normalized nearby signature needs score >=0.72 and winner margin >=0.06; otherwise PAVAC_V3_DEFAULT stays unchanged.",
            "runtime_evidence": "Raw TIFF pixels only for current rules. A pilot runs only if a future rule explicitly uses pilot features. No path, dataset name, frame number or GT is read.",
            "fine_shape_dispatch": "Studio follows the exact profile selected by C++ raw-pixel evidence. Missing profile topology keeps generic V3.",
            "validation_limit": "Routing intervals separate the current audit. The CE V5 shape audit on the five official SEG slices is union Dice 0.774931, IoU 0.632561, 92 of 102 objects and mean matched IoU 0.719078, against V4 union Dice 0.773602, IoU 0.630791, 91 of 102 and 0.713221. End slice area over widest slice area on frame 78 fell from 0.418 to 0.247 and caps above half width fell from 33 to 13.8 percent. This is not 90 percent. Roughly a fifth of predicted pixels on these slices belong to instances that match no GT cell, and those come from detector centers FineShape must preserve, so union Dice cannot pass about 0.907 even with a perfect boundary.",
            "pavac_center_validation": "Latest-mtime manual CSV audit after frozen prediction: 36 frames, 1190/1190 centers matched, 0 miss. The 127 unmatched detections are only unmatched against available sparse annotations and are not asserted biological extras.",
        },
        "profiles": profiles,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Current best unified Cell Lumen dispatch, stage v3.\n"
        "# Only the CE FineTopology source changed from stage v2: it now expands\n"
        "# the V5 half maximum boundary and end slice cap taper wrapper.\n"
        "# New behavior is enabled only by this YAML; original best files stay unchanged.\n"
        "# Runtime rules use image measurements only. Unknown or ambiguous input keeps Pavac.\n"
        "# This file is standalone and contains no base_config or GT-derived runtime lookup.\n\n"
    )
    args.output.write_text(
        header
        + yaml.safe_dump(
            document,
            sort_keys=False,
            allow_unicode=True,
            width=120,
        ),
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
