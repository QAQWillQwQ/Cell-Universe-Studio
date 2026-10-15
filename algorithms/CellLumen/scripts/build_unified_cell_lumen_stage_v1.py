#!/usr/bin/env python3
"""Build the standalone, pixel-routed Cell Lumen stage YAML.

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
    / "🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v1.yaml"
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
    ce_safe_path = REPO / "C++/config/C.elegans developing embryo/cell_Luminate_BestYaml/C_elegans_FineTopologySafeGeometryFallback_EXPERIMENTAL_v1.yaml"
    dros_path = REPO / "C++/config/Drosophila embryo/config_DrosophilaEmbryo.yaml"
    original_path = REPO / "C++/config/Dr.Pavac's Datasets/Original_LowQuiality_Dataset/Cell_illuminate_yaml/LowQualityTailRoute_FineTopologyContinuousBoundV3_EXPERIMENTAL_v1.yaml"

    a549 = load_effective(a549_path)
    pavac = load_effective(pavac_path)
    ce = load_effective(ce_path)
    ce_safe = load_effective(ce_safe_path)
    dros = load_effective(dros_path)
    original = load_effective(original_path)

    ce_geometry = ce_safe.get("cell_lumen", {})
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
        ce_profiles[name] = expanded

    profiles: dict[str, dict[str, Any]] = {
        "PAVAC_V3_DEFAULT": profile(
            pavac,
            "Pavac ContinuousBoundV3 v1",
            "Conservative fallback and current Pavac multi-instance baseline.",
        ),
        "ORIGINAL_TAIL_ROUTE_V3": profile(
            original,
            "Original TailRoute ContinuousBoundV3 experimental v1",
            "Image-derived acquisition-boundary repair stays opt-in inside this profile.",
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
            pavac,
            "Pavac ContinuousBoundV3 v1 fallback for MDA stage",
            "MDA has a distinct pixel route but no independently verified best profile yet.",
        ),
    }
    for name in ce_names:
        profiles[name] = profile(
            ce_profiles[name],
            f"CE density auto profile {name} plus safe geometry fallback",
            "Stage is selected by raw image occupancy, not frame number or GT.",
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
        feature("foreground_global_flatness", 0.98, 1.15),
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
        # Studio currently reads one static FineTopology spec before C++ emits
        # the selected profile. Use the generic V3 spec for this stage and state
        # the limitation plainly instead of pretending A549 V5 follows routing.
        "cell_lumen": fine_topology,
        "unified_density_profile_yaml": {
            "name": "Cell Lumen current best unified pixel dispatch stage v1",
            "generated_on": "2026-08-15",
            "status": "HUMAN_REVIEW_STAGE_NOT_FULLY_VALIDATED",
            "default_profile": "PAVAC_V3_DEFAULT",
            "runtime_density_profile_selection_enabled": False,
            "density_profile_selection_metric": "disabled_for_standalone_stage",
            "standalone_runtime_profile_selection_enabled": True,
            "standalone_runtime_profile_min_raw_feature_rules": 4,
            "standalone_runtime_profile_min_pilot_feature_rules": 0,
            "standalone_runtime_profile_rules": selector_rules,
            "ambiguity_fallback": "No match or more than one exact match keeps PAVAC_V3_DEFAULT.",
            "runtime_evidence": "Raw TIFF pixels plus an output-free pilot. No path, dataset name, frame number or GT is read by rules.",
            "fine_shape_stage_limit": "Studio uses one fixed generic ContinuousBoundV3 spec. A549 V5 topology does not dynamically follow selected profile yet.",
            "validation_limit": "Intervals separate the current 29-frame audit only. Human review across full datasets is still required.",
        },
        "profiles": profiles,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Current best unified Cell Lumen dispatch, stage v1.\n"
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
