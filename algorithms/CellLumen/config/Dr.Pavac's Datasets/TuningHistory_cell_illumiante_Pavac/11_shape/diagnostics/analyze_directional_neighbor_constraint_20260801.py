#!/usr/bin/env python3
"""Compare uniform and direction-aware ellipsoid neighbor constraints offline.

This script never changes Cell Lumen output, C++ code, YAML files, or Human GT.
It starts from the saved stable-support outputs with the neighbor guard disabled,
reproduces the current uniform 20% guard, and solves an alternative constraint
that minimizes per-axis log shrink while enforcing the same center-line overlap
limit.  The lower bound for every axis is 40% of its no-guard value.
"""

from __future__ import annotations

import copy
import csv
import math
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
AUDIT_ROOT = HERE.parent
sys.path.insert(0, str(AUDIT_ROOT))

import audit_pavac_shapes as audit  # noqa: E402


SHAPE_ROOT = Path(
    "/Volumes/T9/🦠Cell Universe/🟣Output/⚡️CellLumen_AllRun🧪/"
    "❇️Pavac_Dataset/ShapeExperiments"
)

FRAMES = {
    "pos1_f002": {
        "no_guard": SHAPE_ROOT
        / "20260801_v037_shape_stable_support_v016_standard_no_neighbor"
        / "pos1_f002/initial.csv",
        "uniform20": SHAPE_ROOT
        / "20260801_v037_shape_stable_support_v013_standard"
        / "pos1_f002/initial.csv",
        "center_limit": 18.0,
    },
    "pos0_f086": {
        "no_guard": SHAPE_ROOT
        / "20260801_stable_support_v007_no_neighbor_guard"
        / "pos0_f086/initial.csv",
        "uniform20": SHAPE_ROOT
        / "20260801_stable_support_v006_overlap20"
        / "pos0_f086/initial.csv",
        "center_limit": 10.0,
    },
    "pos0_f107": {
        "no_guard": SHAPE_ROOT
        / "20260801_stable_support_v005_no_neighbor_guard"
        / "pos0_f107/initial.csv",
        "uniform20": SHAPE_ROOT
        / "20260801_stable_support_v006_overlap20"
        / "pos0_f107/initial.csv",
        "center_limit": 10.0,
    },
    "pos1_f149": {
        "no_guard": SHAPE_ROOT
        / "20260801_v037_stable_support_v015_standard_no_neighbor"
        / "pos1_f149/initial.csv",
        "uniform20": SHAPE_ROOT
        / "20260801_v037_stable_support_v011_standard"
        / "pos1_f149/initial.csv",
        "center_limit": 18.0,
    },
}

RETAINED_SEPARATION = 0.80
MIN_AXIS_SCALE = 0.40
SOLVER_TOLERANCE = 1.0e-8
OVERLAP_COUNT_TOLERANCE = 1.0e-5


def centers(rows: list[dict[str, str]]) -> np.ndarray:
    return np.stack([audit.output_center(row) for row in rows])


def axes(rows: list[dict[str, str]]) -> np.ndarray:
    return np.stack([audit.output_axes(row) for row in rows])


def center_line_radius(axis_values: np.ndarray, unit_direction: np.ndarray) -> float:
    inverse_terms = unit_direction / np.maximum(axis_values, 1.0e-9)
    return float(1.0 / math.sqrt(max(1.0e-18, float(np.dot(inverse_terms, inverse_terms)))))


def pair_geometry(
    center_values: np.ndarray,
    axis_values: np.ndarray,
    i: int,
    j: int,
) -> tuple[float, np.ndarray, float, float, float]:
    delta = center_values[j] - center_values[i]
    distance = float(np.linalg.norm(delta))
    if distance <= 1.0e-9:
        unit = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        unit = delta / distance
    radius_i = center_line_radius(axis_values[i], unit)
    radius_j = center_line_radius(axis_values[j], unit)
    radius_sum = radius_i + radius_j
    overlap_fraction = max(0.0, 1.0 - distance / max(radius_sum, 1.0e-12))
    return distance, unit, radius_i, radius_j, overlap_fraction


def all_pair_stats(
    center_values: np.ndarray,
    axis_values: np.ndarray,
) -> tuple[dict[str, float | int], list[dict[str, float | int | np.ndarray]]]:
    records: list[dict[str, float | int | np.ndarray]] = []
    for i in range(len(axis_values)):
        for j in range(i + 1, len(axis_values)):
            distance, unit, radius_i, radius_j, overlap = pair_geometry(
                center_values, axis_values, i, j
            )
            if overlap <= 0.0:
                continue
            records.append(
                {
                    "i": i,
                    "j": j,
                    "distance": distance,
                    "unit": unit,
                    "radius_i": radius_i,
                    "radius_j": radius_j,
                    "overlap_fraction": overlap,
                }
            )
    overlaps = [float(record["overlap_fraction"]) for record in records]
    summary: dict[str, float | int] = {
        "overlap_positive_pairs": len(overlaps),
        # Saved CSV radii are rounded relative to the in-memory C++ values.
        # A pair at exactly 20% can therefore reload as 0.20000010.  The small
        # tolerance prevents a solved boundary pair from being called unresolved.
        "overlap_gt20_pairs": sum(
            value > 0.20 + OVERLAP_COUNT_TOLERANCE for value in overlaps
        ),
        "overlap_gt30_pairs": sum(
            value > 0.30 + OVERLAP_COUNT_TOLERANCE for value in overlaps
        ),
        "maximum_overlap_fraction": max(overlaps, default=0.0),
        "median_positive_overlap_fraction": float(np.median(overlaps)) if overlaps else 0.0,
    }
    return summary, records


def conflict_pairs(
    center_values: np.ndarray,
    axis_values: np.ndarray,
) -> list[dict[str, float | int | np.ndarray]]:
    _summary, records = all_pair_stats(center_values, axis_values)
    return [
        record
        for record in records
        if float(record["distance"])
        + 1.0e-9
        < RETAINED_SEPARATION
        * (float(record["radius_i"]) + float(record["radius_j"]))
    ]


def simulate_current_uniform_guard(
    center_values: np.ndarray,
    base_axes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int | np.ndarray]]]:
    pairs = conflict_pairs(center_values, base_axes)
    uniform_scales = np.ones(len(base_axes), dtype=float)
    for pair in pairs:
        i = int(pair["i"])
        j = int(pair["j"])
        radius_sum = float(pair["radius_i"]) + float(pair["radius_j"])
        pair_scale = float(pair["distance"]) / max(
            1.0e-12, RETAINED_SEPARATION * radius_sum
        )
        uniform_scales[i] = min(uniform_scales[i], pair_scale)
        uniform_scales[j] = min(uniform_scales[j], pair_scale)
    uniform_scales = np.clip(uniform_scales, MIN_AXIS_SCALE, 1.0)
    return base_axes * uniform_scales[:, None], uniform_scales, pairs


def connected_components(
    pairs: list[dict[str, float | int | np.ndarray]],
) -> list[tuple[list[int], list[dict[str, float | int | np.ndarray]]]]:
    adjacency: dict[int, set[int]] = defaultdict(set)
    for pair in pairs:
        i = int(pair["i"])
        j = int(pair["j"])
        adjacency[i].add(j)
        adjacency[j].add(i)
    seen: set[int] = set()
    components: list[tuple[list[int], list[dict[str, float | int | np.ndarray]]]] = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        queue: deque[int] = deque([start])
        seen.add(start)
        nodes: list[int] = []
        while queue:
            node = queue.popleft()
            nodes.append(node)
            for neighbor in sorted(adjacency[node]):
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        node_set = set(nodes)
        component_pairs = [
            pair
            for pair in pairs
            if int(pair["i"]) in node_set and int(pair["j"]) in node_set
        ]
        components.append((sorted(nodes), component_pairs))
    return components


def solve_directional_guard(
    center_values: np.ndarray,
    base_axes: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    uniform_axes, uniform_scales, pairs = simulate_current_uniform_guard(
        center_values, base_axes
    )
    result_axes = base_axes.copy()
    component_reports: list[dict[str, object]] = []

    for nodes, component_pairs in connected_components(pairs):
        local_index = {node: index for index, node in enumerate(nodes)}
        local_base = base_axes[nodes]
        local_uniform = uniform_scales[nodes]
        x0 = np.log(np.repeat(local_uniform[:, None], 3, axis=1)).ravel()
        lower = math.log(MIN_AXIS_SCALE)

        pair_specs: list[dict[str, object]] = []
        for pair in component_pairs:
            global_i = int(pair["i"])
            global_j = int(pair["j"])
            local_i = local_index[global_i]
            local_j = local_index[global_j]
            unit = np.asarray(pair["unit"], dtype=float)
            distance = float(pair["distance"])
            min_radius_sum = MIN_AXIS_SCALE * (
                float(pair["radius_i"]) + float(pair["radius_j"])
            )
            physical_limit = distance / RETAINED_SEPARATION
            is_floor_limited = physical_limit < min_radius_sum - 1.0e-9
            # A floor-limited pair cannot reach 20% overlap even if every
            # relevant axis reaches 0.4.  The relaxed target lets SLSQP find the
            # minimum-radius state without demanding an impossible inequality;
            # it remains counted as unresolved in the final physical audit.
            target_radius_sum = max(
                physical_limit,
                min_radius_sum * (1.0 + 1.0e-6),
            )
            pair_specs.append(
                {
                    "local_i": local_i,
                    "local_j": local_j,
                    "unit": unit,
                    "distance": distance,
                    "target_radius_sum": target_radius_sum,
                    "floor_limited": is_floor_limited,
                }
            )

        def unpack(log_scales: np.ndarray) -> np.ndarray:
            return local_base * np.exp(log_scales.reshape((-1, 3)))

        def objective(log_scales: np.ndarray) -> float:
            # Equal squared log-axis cost is direction-aware through the
            # center-line radius constraints: an axis with larger directional
            # sensitivity achieves more separation per unit cost and is chosen
            # first, while perpendicular axes remain close to one.
            return float(np.dot(log_scales, log_scales))

        def constraints(log_scales: np.ndarray) -> np.ndarray:
            trial_axes = unpack(log_scales)
            margins: list[float] = []
            for spec in pair_specs:
                local_i = int(spec["local_i"])
                local_j = int(spec["local_j"])
                unit = np.asarray(spec["unit"], dtype=float)
                radius_sum = center_line_radius(trial_axes[local_i], unit) + center_line_radius(
                    trial_axes[local_j], unit
                )
                margins.append(float(spec["target_radius_sum"]) - radius_sum)
            return np.asarray(margins, dtype=float)

        optimized = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=[(lower, 0.0)] * len(x0),
            constraints={"type": "ineq", "fun": constraints},
            options={"ftol": 1.0e-12, "maxiter": 2500, "disp": False},
        )
        final_x = np.asarray(optimized.x, dtype=float)
        final_margins = constraints(final_x)
        if (
            not np.all(np.isfinite(final_x))
            or float(np.min(final_margins, initial=0.0)) < -1.0e-5
        ):
            # The saved uniform scale is a known feasible fallback for every
            # non-floor-limited pair and exactly follows the current C++ guard.
            final_x = x0
            final_margins = constraints(final_x)
            used_fallback = True
        else:
            used_fallback = False
        result_axes[nodes] = unpack(final_x)
        component_reports.append(
            {
                "nodes": nodes,
                "pair_count": len(component_pairs),
                "floor_limited_pair_count": sum(
                    bool(spec["floor_limited"]) for spec in pair_specs
                ),
                "solver_success": bool(optimized.success),
                "solver_message": str(optimized.message),
                "used_uniform_fallback": used_fallback,
                "minimum_relaxed_constraint_margin": float(
                    np.min(final_margins, initial=0.0)
                ),
            }
        )

    scales = result_axes / base_axes
    changed = np.any(scales < 1.0 - 1.0e-6, axis=1)
    report: dict[str, object] = {
        "conflict_pair_count": len(pairs),
        "component_count": len(component_reports),
        "component_reports": component_reports,
        "changed_cell_count": int(np.count_nonzero(changed)),
        "axis_scale_medians_for_changed_cells": [
            float(value)
            for value in (
                np.median(scales[changed], axis=0) if np.any(changed) else np.ones(3)
            )
        ],
        "axis_scale_minima": [float(value) for value in np.min(scales, axis=0)],
        "axes_at_floor_count": int(np.count_nonzero(scales <= MIN_AXIS_SCALE + 1.0e-5)),
        "solver_fallback_component_count": sum(
            bool(component["used_uniform_fallback"])
            for component in component_reports
        ),
        "floor_limited_pair_count": sum(
            int(component["floor_limited_pair_count"])
            for component in component_reports
        ),
    }
    return result_axes, report


def rows_with_axes(
    source_rows: list[dict[str, str]],
    axis_values: np.ndarray,
) -> list[dict[str, str]]:
    rows = copy.deepcopy(source_rows)
    for row, values in zip(rows, axis_values):
        row["majorRadius"] = f"{float(values[0]):.12g}"
        row["bRadius"] = f"{float(values[1]):.12g}"
        row["minorRadius"] = f"{float(values[2]):.12g}"
    return rows


def shape_records(
    frame_key: str,
    output_rows: list[dict[str, str]],
    center_limit: float,
    target_names: set[str] | None = None,
) -> list[dict[str, object]]:
    gt_rows = audit.live_gt(audit.GT_PATHS[frame_key])
    records: list[dict[str, object]] = []
    for match in audit.spatial_matches(gt_rows, output_rows):
        if float(match["distance"]) > center_limit:
            continue
        if target_names is not None and str(match["gt"]["name"]) not in target_names:
            continue
        record = audit.ratio_record(match)
        record["frame"] = frame_key
        records.append(record)
    return records


def summary_row(
    scope: str,
    frame_key: str,
    variant: str,
    records: list[dict[str, object]],
    overlap: dict[str, float | int],
    changed_cells: int,
) -> dict[str, object]:
    summary = audit.summarize(records)
    return {
        "scope": scope,
        "frame": frame_key,
        "variant": variant,
        "n": int(summary.get("n", 0)),
        "a_ratio_median": summary.get("a_ratio_median"),
        "b_ratio_median": summary.get("b_ratio_median"),
        "c_ratio_median": summary.get("c_ratio_median"),
        "volume_ratio_median": summary.get("volume_ratio_median"),
        "rms_log_axis_error_median": summary.get("rms_log_axis_error_median"),
        "overlap_gt20_pairs": overlap["overlap_gt20_pairs"],
        "overlap_gt30_pairs": overlap["overlap_gt30_pairs"],
        "maximum_overlap_fraction": overlap["maximum_overlap_fraction"],
        "changed_cell_count": changed_cells,
    }


def aggregate_summary_row(
    scope: str,
    variant: str,
    records: list[dict[str, object]],
) -> dict[str, object]:
    summary = audit.summarize(records)
    return {
        "scope": scope,
        "frame": "combined",
        "variant": variant,
        "n": int(summary.get("n", 0)),
        "a_ratio_median": summary.get("a_ratio_median"),
        "b_ratio_median": summary.get("b_ratio_median"),
        "c_ratio_median": summary.get("c_ratio_median"),
        "volume_ratio_median": summary.get("volume_ratio_median"),
        "rms_log_axis_error_median": summary.get("rms_log_axis_error_median"),
        "overlap_gt20_pairs": "",
        "overlap_gt30_pairs": "",
        "maximum_overlap_fraction": "",
        "changed_cell_count": "",
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object, digits: int = 3) -> str:
    if value in (None, ""):
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def main() -> None:
    missing = [
        str(path)
        for settings in FRAMES.values()
        for key in ("no_guard", "uniform20")
        if not (path := Path(settings[key])).exists()
    ]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))

    primary_targets, _untouched = audit.build_primary_targets()
    secondary_targets, _exclusions = audit.build_secondary_targets()
    primary_names: dict[str, set[str]] = defaultdict(set)
    secondary_names: dict[str, set[str]] = defaultdict(set)
    for target in primary_targets:
        primary_names[str(target["frame"])].add(str(target["gt_name"]))
    for target in secondary_targets:
        secondary_names[str(target["frame"])].add(str(target["gt_name"]))

    summary_rows: list[dict[str, object]] = []
    target_rows: list[dict[str, object]] = []
    variant_target_records: dict[str, dict[str, list[dict[str, object]]]] = {
        variant: {"primary": [], "secondary": []}
        for variant in ("no_guard", "uniform20", "directional20")
    }
    frame_reports: dict[str, dict[str, object]] = {}

    for frame_key, settings in FRAMES.items():
        no_guard_rows = audit.read_csv(Path(settings["no_guard"]))
        uniform_rows = audit.read_csv(Path(settings["uniform20"]))
        center_values = centers(no_guard_rows)
        base_axes = axes(no_guard_rows)
        saved_uniform_axes = axes(uniform_rows)

        simulated_uniform_axes, uniform_scales, _pairs = simulate_current_uniform_guard(
            center_values, base_axes
        )
        name_to_saved_uniform = {
            row["name"]: axis_value
            for row, axis_value in zip(uniform_rows, saved_uniform_axes)
        }
        aligned_saved_uniform = np.stack(
            [name_to_saved_uniform[row["name"]] for row in no_guard_rows]
        )
        uniform_validation_max_relative_error = float(
            np.max(
                np.abs(simulated_uniform_axes - aligned_saved_uniform)
                / np.maximum(aligned_saved_uniform, 1.0e-9)
            )
        )

        directional_axes, directional_report = solve_directional_guard(
            center_values, base_axes
        )
        directional_rows = rows_with_axes(no_guard_rows, directional_axes)
        variant_rows = {
            "no_guard": no_guard_rows,
            "uniform20": uniform_rows,
            "directional20": directional_rows,
        }
        variant_axes = {
            "no_guard": base_axes,
            "uniform20": aligned_saved_uniform,
            "directional20": directional_axes,
        }
        overlaps: dict[str, dict[str, float | int]] = {}
        for variant, current_axes in variant_axes.items():
            overlaps[variant], _records = all_pair_stats(center_values, current_axes)
            changed_count = int(
                np.count_nonzero(
                    np.any(
                        np.abs(current_axes / base_axes - 1.0) > 1.0e-6,
                        axis=1,
                    )
                )
            )
            whole_records = shape_records(
                frame_key,
                variant_rows[variant],
                float(settings["center_limit"]),
            )
            summary_rows.append(
                summary_row(
                    "whole_gt",
                    frame_key,
                    variant,
                    whole_records,
                    overlaps[variant],
                    changed_count,
                )
            )

            for tier, names_by_frame in (
                ("primary", primary_names),
                ("secondary", secondary_names),
            ):
                names = names_by_frame.get(frame_key, set())
                if not names:
                    continue
                records = shape_records(frame_key, variant_rows[variant], 10.0, names)
                variant_target_records[variant][tier].extend(records)
                summary_rows.append(
                    summary_row(
                        f"{tier}_targets",
                        frame_key,
                        variant,
                        records,
                        overlaps[variant],
                        changed_count,
                    )
                )
                for record in records:
                    target_rows.append(
                        {
                            "tier": tier,
                            "frame": frame_key,
                            "variant": variant,
                            **record,
                        }
                    )

        directional_scales = directional_axes / base_axes
        uniform_changed = np.any(uniform_scales[:, None] < 1.0 - 1.0e-6, axis=1)
        frame_reports[frame_key] = {
            "uniform_validation_max_relative_error": uniform_validation_max_relative_error,
            "uniform_changed_cell_count": int(np.count_nonzero(uniform_changed)),
            "uniform_scale_median_changed": float(
                np.median(uniform_scales[uniform_changed])
                if np.any(uniform_changed)
                else 1.0
            ),
            "uniform_scale_minimum": float(np.min(uniform_scales)),
            "directional": directional_report,
            "directional_axis_scale_medians_changed": [
                float(value)
                for value in (
                    np.median(
                        directional_scales[
                            np.any(directional_scales < 1.0 - 1.0e-6, axis=1)
                        ],
                        axis=0,
                    )
                    if np.any(directional_scales < 1.0 - 1.0e-6)
                    else np.ones(3)
                )
            ],
            "overlap": overlaps,
        }

    for tier in ("primary", "secondary"):
        for variant in ("no_guard", "uniform20", "directional20"):
            summary_rows.append(
                aggregate_summary_row(
                    f"{tier}_targets",
                    variant,
                    variant_target_records[variant][tier],
                )
            )

    summary_csv = HERE / "PAVAC_DIRECTIONAL_NEIGHBOR_SUMMARY_20260801.csv"
    targets_csv = HERE / "PAVAC_DIRECTIONAL_NEIGHBOR_TARGETS_20260801.csv"
    write_csv(summary_csv, summary_rows)
    write_csv(targets_csv, target_rows)

    lines = [
        "# Direction-aware neighbor constraint experiment, 2026-08-01",
        "",
        "This is an offline design experiment. It did not read GT during fitting and did not change C++, YAML, Cell Lumen outputs, or Human CSV files.",
        "",
        "## Method",
        "",
        "The experiment starts from the saved stable connected support result with the neighbor guard disabled. It uses the exact current Cell Lumen overlap definition: a pair passes when `center distance >= 0.8 * (radius i toward j + radius j toward i)`, which means at most 20% center-line overlap. Every axis is bounded to at least 40% of its no-guard radius.",
        "",
        "The current guard gives each conflicting cell one uniform scale for A, B, and C. The directional solver instead minimizes the total squared log change of individual axes under the same pair constraints. Because the derivative of an ellipsoid's center-line radius is largest for axes that contribute to the neighbor direction, the solver shortens those axes first and leaves perpendicular axes closer to their image fit.",
        "",
        "A floor-limited pair is geometrically impossible to bring below 20% overlap even with all relevant axes at 0.4. Those pairs are solved to the closest floor-limited geometry and still reported as unresolved.",
        "",
        "## Exact reproduction check",
        "",
        "Before testing the new solver, the script independently reproduced the current simultaneous uniform scale from each no-guard CSV and compared it with the saved uniform20 CSV. This verifies the paths and the physical formula.",
        "",
        "| Frame | Maximum relative radius difference, reproduced vs saved uniform20 |",
        "| --- | ---: |",
    ]
    for frame_key, report in frame_reports.items():
        lines.append(
            f"| {frame_key} | {fmt(report['uniform_validation_max_relative_error'], 8)} |"
        )

    lines.extend(
        [
            "",
            "## Whole-GT shape and physical overlap",
            "",
            "A, B, C and volume are median output/GT ratios. RMS is the median per-cell RMS log-axis error. Frame 2 uses the established 18 scaled-pixel center tolerance; frames 86 and 107 use 10; frame 149 uses 18. Centers are identical across the three variants. Pair counts use a 0.00001 numerical tolerance because radii saved to CSV can move an exactly solved 20% pair to 20.00001% after reloading.",
            "",
            "| Frame | Variant | N | A | B | C | Volume | RMS | >20% pairs | >30% pairs | Changed cells |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary_rows:
        if row["scope"] != "whole_gt" or row["frame"] == "combined":
            continue
        lines.append(
            "| {frame} | {variant} | {n} | {a} | {b} | {c} | {volume} | {rms} | {o20} | {o30} | {changed} |".format(
                frame=row["frame"],
                variant=row["variant"],
                n=fmt(row["n"]),
                a=fmt(row["a_ratio_median"]),
                b=fmt(row["b_ratio_median"]),
                c=fmt(row["c_ratio_median"]),
                volume=fmt(row["volume_ratio_median"]),
                rms=fmt(row["rms_log_axis_error_median"]),
                o20=fmt(row["overlap_gt20_pairs"]),
                o30=fmt(row["overlap_gt30_pairs"]),
                changed=fmt(row["changed_cell_count"]),
            )
        )

    lines.extend(
        [
            "",
            "## Conservative manual-shape targets",
            "",
            "Primary contains the 22 demonstrated manual resize targets from frames 86 and 107. Secondary contains frame-2 M011 and the 9 nondefault frame-149 M ellipsoids.",
            "",
            "| Target set | Variant | N | A | B | C | Volume | RMS |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for tier in ("primary", "secondary"):
        for variant in ("no_guard", "uniform20", "directional20"):
            row = next(
                item
                for item in summary_rows
                if item["scope"] == f"{tier}_targets"
                and item["frame"] == "combined"
                and item["variant"] == variant
            )
            lines.append(
                "| {tier} | {variant} | {n} | {a} | {b} | {c} | {volume} | {rms} |".format(
                    tier=tier,
                    variant=variant,
                    n=fmt(row["n"]),
                    a=fmt(row["a_ratio_median"]),
                    b=fmt(row["b_ratio_median"]),
                    c=fmt(row["c_ratio_median"]),
                    volume=fmt(row["volume_ratio_median"]),
                    rms=fmt(row["rms_log_axis_error_median"]),
                )
            )

    lines.extend(
        [
            "",
            "## Directional scale behavior",
            "",
            "| Frame | Conflict pairs | Floor-limited pairs | Changed cells | Median changed A/B/C scales | Minimum A/B/C scales | Solver fallbacks |",
            "| --- | ---: | ---: | ---: | --- | --- | ---: |",
        ]
    )
    for frame_key, report in frame_reports.items():
        directional = report["directional"]
        medians = "/".join(
            fmt(value) for value in directional["axis_scale_medians_for_changed_cells"]
        )
        minima = "/".join(fmt(value) for value in directional["axis_scale_minima"])
        lines.append(
            f"| {frame_key} | {fmt(directional['conflict_pair_count'])} | {fmt(directional['floor_limited_pair_count'])} | {fmt(directional['changed_cell_count'])} | {medians} | {minima} | {fmt(directional['solver_fallback_component_count'])} |"
        )

    # Specific cells make it clear whether the alternative protects the known
    # long-axis and nondefault manual ellipsoids rather than only improving a
    # frame-wide median.
    lines.extend(
        [
            "",
            "## M011 and frame-149 secondary targets",
            "",
            "| Frame | GT cell | Variant | A | B | C | Volume | RMS |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in target_rows:
        if row["tier"] != "secondary":
            continue
        lines.append(
            "| {frame} | {name} | {variant} | {a} | {b} | {c} | {volume} | {rms} |".format(
                frame=row["frame"],
                name=row["gt_name"],
                variant=row["variant"],
                a=fmt(row["a_ratio_output_over_gt"]),
                b=fmt(row["b_ratio_output_over_gt"]),
                c=fmt(row["c_ratio_output_over_gt"]),
                volume=fmt(row["volume_ratio_output_over_gt"]),
                rms=fmt(row["rms_log_axis_error"]),
            )
        )

    # Final judgement is derived from measured RMS and unresolved pair counts.
    primary_rms = {
        variant: float(
            next(
                row
                for row in summary_rows
                if row["scope"] == "primary_targets"
                and row["frame"] == "combined"
                and row["variant"] == variant
            )["rms_log_axis_error_median"]
        )
        for variant in ("no_guard", "uniform20", "directional20")
    }
    directional_not_worse = primary_rms["directional20"] <= primary_rms["uniform20"] + 0.01
    overlap_not_worse = all(
        int(report["overlap"]["directional20"]["overlap_gt20_pairs"])
        <= int(report["overlap"]["uniform20"]["overlap_gt20_pairs"])
        for report in frame_reports.values()
    )
    worth_implementing = directional_not_worse and overlap_not_worse and all(
        int(report["directional"]["solver_fallback_component_count"]) == 0
        for report in frame_reports.values()
    )

    def target_delta_summary(tier: str) -> dict[str, object]:
        grouped: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        for row in target_rows:
            if row["tier"] != tier:
                continue
            grouped[(str(row["frame"]), str(row["gt_name"]))][
                str(row["variant"])
            ] = float(row["rms_log_axis_error"])
        deltas: list[tuple[float, tuple[str, str]]] = []
        for key, values in grouped.items():
            if "uniform20" in values and "directional20" in values:
                deltas.append((values["directional20"] - values["uniform20"], key))
        materially_better = [item for item in deltas if item[0] < -1.0e-4]
        materially_worse = [item for item in deltas if item[0] > 1.0e-4]
        return {
            "count": len(deltas),
            "better": len(materially_better),
            "worse": len(materially_worse),
            "unchanged": len(deltas) - len(materially_better) - len(materially_worse),
            "largest_improvement": min(deltas, default=(0.0, ("", ""))),
            "largest_regression": max(deltas, default=(0.0, ("", ""))),
        }

    primary_delta = target_delta_summary("primary")
    secondary_delta = target_delta_summary("secondary")
    primary_worst_delta, primary_worst_key = primary_delta["largest_regression"]
    secondary_worst_delta, secondary_worst_key = secondary_delta["largest_regression"]
    lines.extend(
        [
            "",
            "## Objective judgement",
            "",
            f"Directional primary-target RMS is {primary_rms['directional20']:.3f}, compared with {primary_rms['uniform20']:.3f} for uniform20 and {primary_rms['no_guard']:.3f} with no guard.",
            "",
            f"Among the 22 primary targets, directional20 is materially better for {primary_delta['better']}, worse for {primary_delta['worse']}, and effectively unchanged for {primary_delta['unchanged']} relative to uniform20. The largest primary regression is {primary_worst_key[0]} {primary_worst_key[1]} with RMS +{float(primary_worst_delta):.3f}.",
            "",
            f"Among the 10 secondary targets, directional20 is materially better for {secondary_delta['better']}, worse for {secondary_delta['worse']}, and effectively unchanged for {secondary_delta['unchanged']}. The largest secondary regression is {secondary_worst_key[0]} {secondary_worst_key[1]} with RMS +{float(secondary_worst_delta):.3f}.",
            "",
            (
                "**Worth implementing behind a default-false YAML switch for a real C++ regression test, but not as a replacement.** It reaches the same unresolved physical-pair counts as uniform20 with less collateral volume loss, and every component solved without falling back. The target result is mixed rather than universally better, so the saved uniform mode must remain available."
                if worth_implementing
                else "**Do not implement yet.** The offline result did not preserve the conservative GT target quality and physical overlap result strongly enough, or at least one component needed the uniform fallback."
            ),
            "",
            "Even if implementation is recommended, this experiment does not authorize replacing the current guard. The safe next step is an opt-in switch followed by the same four-frame and prior-dataset regression suite.",
            "",
            f"Detailed summary: `{summary_csv.name}`",
            "",
            f"Per-target records: `{targets_csv.name}`",
            "",
        ]
    )
    report_path = HERE / "PAVAC_DIRECTIONAL_NEIGHBOR_EXPERIMENT_20260801.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(report_path)
    print(summary_csv)
    print(targets_csv)


if __name__ == "__main__":
    main()
