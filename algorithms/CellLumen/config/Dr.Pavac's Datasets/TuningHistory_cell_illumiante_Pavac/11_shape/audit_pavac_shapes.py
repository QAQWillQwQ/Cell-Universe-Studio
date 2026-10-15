#!/usr/bin/env python3
"""Audit Pavac ellipsoid radii without treating every Human CSV row as shape truth.

The audit spatially matches detections to Human CSV rows in physical pixel space.
It reports whole-frame shape differences separately from a conservative target set.
The conservative set requires evidence that a Human ellipsoid was changed beyond
the behavior reproduced by several Cell Lumen shape variants.  Manual additions
with default radii and rows explicitly marked as low shape confidence are excluded.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment


WORKSPACE = Path("/Users/wangyiding/CellUniverse")
PAVAC = WORKSPACE / "C++/config/Dr.Pavac's Datasets"
OUTPUT = Path(
    "/Volumes/T9/🦠Cell Universe/🟣Output/⚡️CellLumen_AllRun🧪/"
    "❇️Pavac_Dataset"
)
HERE = Path(__file__).resolve().parent

GT_PATHS = {
    "pos0_f001": PAVAC / "Pos0/Human/1_5_pos0_Yiding.csv",
    "pos0_f020": PAVAC / "Pos0/Human/Initial_020.csv",
    "pos0_f035": PAVAC / "Pos0/Human/Initial_035.csv",
    "pos0_f070": PAVAC / "Pos0/Human/Initial_070.csv",
    "pos0_f086": PAVAC / "Pos0/Human/86_80cells_pos0.csv",
    "pos0_f107": PAVAC / "Pos0/Human/107_98cells_pos0.csv",
    "pos1_f001": PAVAC / "Pos1/Human/1_9_pos1_Yiding.csv",
    "pos1_f002": PAVAC / "Pos1/Human/2_pos1_YidingMannual.csv",
    "pos1_f003": PAVAC / "Pos1/Human/Initial_003.csv",
    "pos1_f004": PAVAC / "Pos1/Human/Initial_004.csv",
    "pos1_f010": PAVAC / "Pos1/Human/Initial_010.csv",
    "pos1_f011": PAVAC / "Pos1/Human/Initial_011.csv",
    "pos1_f013": PAVAC / "Pos1/Human/Initial_013.csv",
    "pos1_f025": PAVAC / "Pos1/Human/Initial_025.csv",
    "pos1_f030": PAVAC / "Pos1/Human/Initial_030.csv",
    "pos1_f035": PAVAC / "Pos1/Human/Initial_035.csv",
    "pos1_f040": PAVAC / "Pos1/Human/Initial_040.csv",
    "pos1_f050": PAVAC / "Pos1/Human/Initial_050.csv",
    "pos1_f055": PAVAC / "Pos1/Human/Initial_055.csv",
    "pos1_f057": PAVAC / "Pos1/Human/Initial_057.csv",
    "pos1_f149": PAVAC / "Pos1/Human/149_Yiding_Unfinished_07292026.2240.csv",
}

REGRESSION = OUTPUT / "Regression/20260731_v007_adaptive_bridge"
V007_OUTPUTS = {
    key: REGRESSION / f"{key}/initial.csv" for key in GT_PATHS
}

# These are the newest available outputs that actually exercise the v009 shape-once
# correction or the v028 center profile.  Frames without one of these outputs use
# v007 only as a supplemental whole-GT baseline, never as proof of manual editing.
CURRENT_OUTPUTS = {
    "pos0_f086": OUTPUT
    / "Experiments/20260731_center_zero_miss/v028_density300_z100_f086/initial.csv",
    "pos0_f107": OUTPUT
    / "Experiments/20260731_center_zero_miss/v009_pos0_f107/initial.csv",
    "pos1_f025": OUTPUT
    / "Diagnostics/20260731_v009_density_band_valley_shape_once/pos1_f025/initial.csv",
    "pos1_f050": OUTPUT
    / "Diagnostics/20260731_v009_density_band_valley_shape_once/pos1_f050/initial.csv",
    "pos1_f055": OUTPUT
    / "Diagnostics/20260731_v009_density_band_valley_shape_once/pos1_f055/initial.csv",
}

# The two local runs intentionally expose legacy PCA radii before the final image
# refit.  They are useful as one side of a multi-version comparison, but are not
# by themselves treated as the original Human CSV source.
SHAPE_VARIANTS = {
    "pos0_f086": {
        "legacy_no_final_refit": Path("/private/tmp/pavac_shape_legacy_f086/initial.csv"),
        "v007_double_refit": V007_OUTPUTS["pos0_f086"],
        "v009_shape_once": OUTPUT
        / "Experiments/20260731_center_zero_miss/v009_pos0_f086/initial.csv",
        "v028_shape_once": CURRENT_OUTPUTS["pos0_f086"],
    },
    "pos0_f107": {
        "legacy_no_final_refit": Path("/private/tmp/pavac_shape_legacy_f107/initial.csv"),
        "v007_double_refit": V007_OUTPUTS["pos0_f107"],
        "v009_shape_once": CURRENT_OUTPUTS["pos0_f107"],
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def live_gt(path: Path) -> list[dict[str, str]]:
    return [
        row
        for row in read_csv(path)
        if str(row.get("isTrash", "0")).strip().casefold() not in {"1", "true"}
    ]


def gt_center(row: dict[str, str]) -> np.ndarray:
    # Human CSV displayZ is the raw microscope Z coordinate.  One Z step is
    # approximately four XY pixels (0.650 / 0.163), so center matching uses 4Z.
    return np.array(
        [float(row["x"]), float(row["y"]), 4.0 * float(row["displayZ"])],
        dtype=float,
    )


def output_center(row: dict[str, str]) -> np.ndarray:
    return np.array(
        [float(row["x"]), float(row["y"]), 4.0 * float(row["z"])],
        dtype=float,
    )


def gt_axes(row: dict[str, str]) -> np.ndarray:
    # cRadius is the C radius in Cell Lumen's scaled Z space.  displayCRadius is
    # only for Napari display and must not be compared directly with minorRadius.
    return np.array(
        [float(row["aRadius"]), float(row["bRadius"]), float(row["cRadius"])],
        dtype=float,
    )


def output_axes(row: dict[str, str]) -> np.ndarray:
    return np.array(
        [float(row["majorRadius"]), float(row["bRadius"]), float(row["minorRadius"])],
        dtype=float,
    )


def spatial_matches(
    gt_rows: list[dict[str, str]], output_rows: list[dict[str, str]]
) -> list[dict[str, object]]:
    if not gt_rows or not output_rows:
        return []
    gt_points = np.stack([gt_center(row) for row in gt_rows])
    out_points = np.stack([output_center(row) for row in output_rows])
    distances = np.linalg.norm(gt_points[:, None, :] - out_points[None, :, :], axis=2)
    gt_indices, out_indices = linear_sum_assignment(distances)
    matches: list[dict[str, object]] = []
    for gt_index, out_index in zip(gt_indices, out_indices):
        matches.append(
            {
                "gt_index": int(gt_index),
                "output_index": int(out_index),
                "distance": float(distances[gt_index, out_index]),
                "gt": gt_rows[gt_index],
                "output": output_rows[out_index],
            }
        )
    return matches


def ratio_record(match: dict[str, object]) -> dict[str, object]:
    gt = match["gt"]
    output = match["output"]
    ratios = output_axes(output) / gt_axes(gt)
    return {
        "gt_name": gt["name"],
        "output_name": output["name"],
        "center_distance_scaled_px": float(match["distance"]),
        "a_ratio_output_over_gt": float(ratios[0]),
        "b_ratio_output_over_gt": float(ratios[1]),
        "c_ratio_output_over_gt": float(ratios[2]),
        "volume_ratio_output_over_gt": float(np.prod(ratios)),
        "linear_volume_scale": float(np.prod(ratios) ** (1.0 / 3.0)),
        "rms_log_axis_error": float(np.sqrt(np.mean(np.log(ratios) ** 2))),
        "max_abs_axis_fraction_error": float(np.max(np.abs(ratios - 1.0))),
    }


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def summarize(records: list[dict[str, object]]) -> dict[str, object]:
    if not records:
        return {"n": 0}
    fields = {
        "a_ratio": "a_ratio_output_over_gt",
        "b_ratio": "b_ratio_output_over_gt",
        "c_ratio": "c_ratio_output_over_gt",
        "volume_ratio": "volume_ratio_output_over_gt",
        "linear_volume_scale": "linear_volume_scale",
        "rms_log_axis_error": "rms_log_axis_error",
    }
    result: dict[str, object] = {"n": len(records)}
    for label, field in fields.items():
        values = [float(record[field]) for record in records]
        result[f"{label}_median"] = percentile(values, 50)
        result[f"{label}_q25"] = percentile(values, 25)
        result[f"{label}_q75"] = percentile(values, 75)
    for axis in ("a", "b", "c"):
        values = [abs(float(record[f"{axis}_ratio_output_over_gt"]) - 1.0) for record in records]
        result[f"{axis}_median_abs_fraction_error"] = percentile(values, 50)
    return result


def frame_metrics(
    frame_key: str, output_path: Path, *, center_limit: float = 6.0
) -> tuple[dict[str, object], list[dict[str, object]]]:
    gt_rows = live_gt(GT_PATHS[frame_key])
    output_rows = read_csv(output_path)
    matches = spatial_matches(gt_rows, output_rows)
    records = [ratio_record(match) for match in matches if float(match["distance"]) <= center_limit]
    summary = summarize(records)
    summary.update(
        {
            "frame": frame_key,
            "gt_count": len(gt_rows),
            "output_count": len(output_rows),
            "shape_match_center_limit_scaled_px": center_limit,
            "shape_matched_count": len(records),
            "output_path": str(output_path),
        }
    )
    return summary, records


def build_primary_targets() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    targets: list[dict[str, object]] = []
    untouched: list[dict[str, object]] = []
    for frame_key, variants in SHAPE_VARIANTS.items():
        gt_rows = live_gt(GT_PATHS[frame_key])
        evidence_by_gt: dict[int, dict[str, dict[str, object]]] = {
            index: {} for index in range(len(gt_rows))
        }
        for variant_name, path in variants.items():
            output_rows = read_csv(path)
            for match in spatial_matches(gt_rows, output_rows):
                if float(match["distance"]) > 3.0:
                    continue
                evidence_by_gt[int(match["gt_index"])][variant_name] = ratio_record(match)

        for gt_index, evidence in evidence_by_gt.items():
            if not evidence:
                continue
            gt = gt_rows[gt_index]
            best_name, best = min(
                evidence.items(), key=lambda item: float(item[1]["rms_log_axis_error"])
            )
            if float(best["rms_log_axis_error"]) <= 0.05:
                untouched.append(
                    {
                        "frame": frame_key,
                        "gt_name": gt["name"],
                        "reason": "One available Cell Lumen variant reproduces all three GT radii within about 5% in log space; this row is not safe manual-shape truth.",
                        "closest_variant": best_name,
                        "closest_variant_rms_log_axis_error": float(
                            best["rms_log_axis_error"]
                        ),
                    }
                )
                continue

            legacy = evidence.get("legacy_no_final_refit")
            if legacy is None:
                continue
            legacy_ratios = np.array(
                [
                    float(legacy["a_ratio_output_over_gt"]),
                    float(legacy["b_ratio_output_over_gt"]),
                    float(legacy["c_ratio_output_over_gt"]),
                ]
            )
            # Primary targets are deliberately conservative.  The GT radii must
            # be far from every reproduced Cell Lumen variant, while the legacy
            # PCA ellipsoid is clearly larger on at least two axes.  This avoids
            # treating untouched rows or a small global calibration change as a
            # manual resize signal.
            if (
                float(best["rms_log_axis_error"]) >= 0.30
                and float(legacy["volume_ratio_output_over_gt"]) >= 1.8
                and int(np.count_nonzero(legacy_ratios >= 1.20)) >= 2
            ):
                targets.append(
                    {
                        "tier": "primary_demonstrated_manual_shape",
                        "frame": frame_key,
                        "gt_name": gt["name"],
                        "gt_axes_scaled_px": [float(value) for value in gt_axes(gt)],
                        "best_reproduced_variant": best_name,
                        "best_variant_rms_log_axis_error": float(
                            best["rms_log_axis_error"]
                        ),
                        "legacy_axis_ratios_over_gt": [
                            float(value) for value in legacy_ratios
                        ],
                        "legacy_volume_ratio_over_gt": float(
                            legacy["volume_ratio_output_over_gt"]
                        ),
                        "selection_reason": "GT center matches the same image object, no tested Cell Lumen shape variant reproduces the GT radii, and legacy PCA is substantially larger on at least two axes.",
                    }
                )
    return targets, untouched


def build_secondary_targets() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    secondary: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []

    # M011 is the only Human row with a nonzero saved rotation.  That proves the
    # ellipsoid was manually manipulated, although no before-radii snapshot exists.
    f002 = live_gt(GT_PATHS["pos1_f002"])
    for row in f002:
        rotation = [float(row.get(key) or 0.0) for key in ("theta_x", "theta_y", "theta_z")]
        if any(abs(value) > 1.0e-6 for value in rotation):
            secondary.append(
                {
                    "tier": "secondary_explicit_manual_rotation",
                    "frame": "pos1_f002",
                    "gt_name": row["name"],
                    "gt_axes_scaled_px": [float(value) for value in gt_axes(row)],
                    "rotation_radians": rotation,
                    "selection_reason": "Nonzero saved rotation cannot come from the axis-aligned Cell Lumen CSV import and proves manual shape manipulation.",
                }
            )

    # Frame 149 contains a conspicuous manual default triplet repeated in most M
    # rows.  Only rows changed on at least two axes by >=10% are retained as strong
    # manual-edit evidence.  One-axis changes are recorded as partial and excluded
    # from full 3-axis fitting targets.
    f149 = live_gt(GT_PATHS["pos1_f149"])
    manual_rows = [row for row in f149 if row["name"].startswith("M")]
    rounded_counts: dict[tuple[float, float, float], int] = {}
    for row in manual_rows:
        key = tuple(round(float(value), 6) for value in gt_axes(row))
        rounded_counts[key] = rounded_counts.get(key, 0) + 1
    default_axes_tuple = max(rounded_counts, key=rounded_counts.get)
    default_axes = np.asarray(default_axes_tuple, dtype=float)
    for row in manual_rows:
        ratios = gt_axes(row) / default_axes
        changed = np.abs(ratios - 1.0) >= 0.10
        record = {
            "frame": "pos1_f149",
            "gt_name": row["name"],
            "gt_axes_scaled_px": [float(value) for value in gt_axes(row)],
            "manual_default_axes_scaled_px": [float(value) for value in default_axes],
            "axis_ratios_to_manual_default": [float(value) for value in ratios],
        }
        if int(np.count_nonzero(changed)) >= 2:
            record.update(
                {
                    "tier": "secondary_nondefault_manual_ellipsoid",
                    "selection_reason": "Manual M row differs from the repeated frame-149 default on at least two axes by 10% or more.",
                }
            )
            secondary.append(record)
        elif int(np.count_nonzero(changed)) == 1:
            record.update(
                {
                    "reason": "Only one axis differs from the repeated manual default; this may be a partial edit and is not complete 3-axis truth.",
                    "exclusion_class": "partial_manual_shape_edit",
                }
            )
            exclusions.append(record)
        else:
            record.update(
                {
                    "reason": "Radii remain at the repeated manual default and are not image-derived shape truth.",
                    "exclusion_class": "manual_default_shape",
                }
            )
            exclusions.append(record)

    # The two frame-55 division-core rows explicitly say shape confidence is low.
    for row in live_gt(GT_PATHS["pos1_f055"]):
        if "shape confidence is low" in row.get("notes", "").casefold():
            exclusions.append(
                {
                    "frame": "pos1_f055",
                    "gt_name": row["name"],
                    "exclusion_class": "explicit_low_shape_confidence",
                    "reason": row.get("notes", ""),
                }
            )
    return secondary, exclusions


def target_metrics(
    targets: list[dict[str, object]], output_paths: dict[str, Path]
) -> tuple[dict[str, object], list[dict[str, object]]]:
    target_names_by_frame: dict[str, set[str]] = {}
    for target in targets:
        target_names_by_frame.setdefault(str(target["frame"]), set()).add(
            str(target["gt_name"])
        )

    all_records: list[dict[str, object]] = []
    per_frame: dict[str, object] = {}
    for frame_key, target_names in sorted(target_names_by_frame.items()):
        output_path = output_paths.get(frame_key)
        if output_path is None or not output_path.exists():
            per_frame[frame_key] = {
                "target_count": len(target_names),
                "matched_count": 0,
                "reason": "No selected current output exists for this frame.",
            }
            continue
        gt_rows = live_gt(GT_PATHS[frame_key])
        output_rows = read_csv(output_path)
        records: list[dict[str, object]] = []
        for match in spatial_matches(gt_rows, output_rows):
            if float(match["distance"]) > 10.0:
                continue
            if str(match["gt"]["name"]) not in target_names:
                continue
            record = ratio_record(match)
            record["frame"] = frame_key
            record["output_path"] = str(output_path)
            records.append(record)
        all_records.extend(records)
        per_frame[frame_key] = {
            "target_count": len(target_names),
            "matched_count": len(records),
            **summarize(records),
        }
    return {"overall": summarize(all_records), "per_frame": per_frame}, all_records


def fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "n/a"
        return f"{float(value):.{digits}f}"
    return str(value)


def main() -> None:
    missing = [str(path) for path in GT_PATHS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing GT files:\n" + "\n".join(missing))

    v007_metrics: list[dict[str, object]] = []
    for frame_key, path in sorted(V007_OUTPUTS.items()):
        if path.exists():
            summary, _records = frame_metrics(frame_key, path)
            v007_metrics.append(summary)

    current_metrics: list[dict[str, object]] = []
    current_records: dict[str, list[dict[str, object]]] = {}
    for frame_key, path in sorted(CURRENT_OUTPUTS.items()):
        if path.exists():
            summary, records = frame_metrics(frame_key, path)
            current_metrics.append(summary)
            current_records[frame_key] = records

    primary, untouched = build_primary_targets()
    secondary, exclusions = build_secondary_targets()

    # Use current v009/v028 outputs when available and v007 only as a fallback so
    # every selected primary target can be quantified without pretending the mixed
    # output set is one final configuration.
    best_available = dict(V007_OUTPUTS)
    best_available.update(CURRENT_OUTPUTS)
    primary_metrics, primary_records = target_metrics(primary, best_available)
    secondary_metrics, secondary_records = target_metrics(secondary, best_available)

    report_data = {
        "audit_date": "2026-08-01",
        "coordinate_convention": {
            "center": "GT (x,y,4*displayZ) versus output (x,y,4*z)",
            "shape": "GT (aRadius,bRadius,cRadius) versus output (majorRadius,bRadius,minorRadius)",
            "warning": "displayCRadius is cRadius/4 for Napari only and is not used for Cell Lumen shape comparison.",
        },
        "selection_policy": {
            "primary": "Same image object within 3 scaled pixels; no tested Cell Lumen variant within RMS log-axis error 0.30; legacy PCA volume at least 1.8 times GT; legacy PCA at least 20% larger on two axes.",
            "secondary": "Explicit manual rotation, or a frame-149 M ellipsoid changed from the repeated manual default on at least two axes by 10%.",
            "excluded": "Rows reproduced by an algorithm variant, repeated manual defaults, one-axis partial edits, and explicit low-shape-confidence annotations.",
        },
        "primary_targets": primary,
        "secondary_targets": secondary,
        "algorithm_reproduced_rows_excluded": untouched,
        "other_exclusions": exclusions,
        "current_v009_v028_whole_gt_metrics": current_metrics,
        "v007_all_gt_supplemental_metrics": v007_metrics,
        "primary_target_metrics_best_available": primary_metrics,
        "secondary_target_metrics_best_available": secondary_metrics,
        "primary_target_match_records": primary_records,
        "secondary_target_match_records": secondary_records,
    }

    json_path = HERE / "PAVAC_SHAPE_GT_AUDIT_20260801.json"
    json_path.write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    primary_by_frame: dict[str, list[str]] = {}
    for target in primary:
        primary_by_frame.setdefault(str(target["frame"]), []).append(
            str(target["gt_name"])
        )
    secondary_by_frame: dict[str, list[str]] = {}
    for target in secondary:
        secondary_by_frame.setdefault(str(target["frame"]), []).append(
            str(target["gt_name"])
        )

    lines = [
        "# Pavac shape GT audit, 2026-08-01",
        "",
        "This audit does **not** assume every radius in a Human CSV is correct. Centers are matched spatially with Z weighted by the microscope voxel ratio. Cell Lumen `minorRadius` is compared with Human `cRadius`; `displayCRadius` is only a Napari display value.",
        "",
        "## Conservative target selection",
        "",
        f"Primary demonstrated manual-shape targets: **{len(primary)}** cells.",
        f"Secondary manual-edit targets: **{len(secondary)}** cells.",
        f"Rows excluded because a Cell Lumen variant already reproduces their radii: **{len(untouched)}**.",
        "",
        "Primary targets require the same image object within 3 scaled pixels, no tested Cell Lumen variant close to the GT radii, and a clearly oversized legacy PCA ellipsoid on at least two axes. This is deliberately stricter than simply selecting every M row.",
        "",
    ]
    for frame_key, names in sorted(primary_by_frame.items()):
        lines.extend(
            [
                f"### {frame_key}: {len(names)} primary targets",
                "",
                ", ".join(names),
                "",
            ]
        )
    for frame_key, names in sorted(secondary_by_frame.items()):
        lines.extend(
            [
                f"### {frame_key}: {len(names)} secondary targets",
                "",
                ", ".join(names),
                "",
            ]
        )

    lines.extend(
        [
            "## Current v009 and v028 whole-GT shape measurements",
            "",
            "These whole-frame numbers are diagnostic only because many Human radii were never manually refined.",
            "",
            "| Frame | Shape matches | A ratio | B ratio | C ratio | Volume ratio | Linear volume scale |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in current_metrics:
        lines.append(
            "| {frame} | {matches}/{gt} | {a} | {b} | {c} | {v} | {s} |".format(
                frame=row["frame"],
                matches=row["shape_matched_count"],
                gt=row["gt_count"],
                a=fmt(row.get("a_ratio_median")),
                b=fmt(row.get("b_ratio_median")),
                c=fmt(row.get("c_ratio_median")),
                v=fmt(row.get("volume_ratio_median")),
                s=fmt(row.get("linear_volume_scale_median")),
            )
        )

    overall = primary_metrics["overall"]
    lines.extend(
        [
            "",
            "## Primary target result with best available current output",
            "",
            f"Matched {fmt(overall.get('n'))} primary targets. Median output/GT ratios are A={fmt(overall.get('a_ratio_median'))}, B={fmt(overall.get('b_ratio_median'))}, C={fmt(overall.get('c_ratio_median'))}, volume={fmt(overall.get('volume_ratio_median'))}, and equivalent linear size={fmt(overall.get('linear_volume_scale_median'))}.",
            "",
            "## Important exclusions",
            "",
            "- Frame 149 has 93 M rows at the exact repeated manual default and 25 one-axis-only edits. They are not complete three-axis shape truth.",
            "- Frame 55 M009 and M010 explicitly say center GT only and low shape confidence.",
            "- Manual M names alone do not prove accurate radii; only explicit edit evidence is retained.",
            "- v007 is used only as a supplemental baseline for frames without a newer v009/v028 output. It is not presented as one unified final configuration.",
            "",
            "The JSON file beside this report contains every target, exclusion reason, per-frame metric, and matched-cell ratio.",
            "",
        ]
    )
    md_path = HERE / "PAVAC_SHAPE_GT_AUDIT_20260801.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(md_path)
    print(json_path)


if __name__ == "__main__":
    main()
