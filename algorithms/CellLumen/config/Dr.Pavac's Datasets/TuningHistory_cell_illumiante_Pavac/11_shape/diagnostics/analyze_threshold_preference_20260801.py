#!/usr/bin/env python3
"""Compare standard and high local-noise shape thresholds on trusted Pavac cells.

This diagnostic never changes detections or Human CSV files.  It spatially
matches the 22 conservative shape targets, extracts image evidence from saved
Cell Lumen logs, and checks whether a simple frame-independent local feature can
predict which threshold range gives the smaller shape error.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import re
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
AUDIT_DIR = HERE.parent
AUDIT_SCRIPT = AUDIT_DIR / "audit_pavac_shapes.py"
OUTPUT_ROOT = Path(
    "/Volumes/T9/🦠Cell Universe/🟣Output/⚡️CellLumen_AllRun🧪/"
    "❇️Pavac_Dataset"
)
SHAPE_ROOT = OUTPUT_ROOT / "ShapeExperiments"


def load_audit_module():
    spec = importlib.util.spec_from_file_location("pavac_shape_audit", AUDIT_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {AUDIT_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNS = {
    "pos0_f086": {
        "standard": SHAPE_ROOT
        / "20260801_stable_support_v006_overlap20/pos0_f086",
        "high": SHAPE_ROOT
        / "20260801_v037_stable_support_v009_high_noise_range/pos0_f086",
    },
    "pos0_f107": {
        "standard": SHAPE_ROOT
        / "20260801_stable_support_v006_overlap20/pos0_f107",
        "high": SHAPE_ROOT
        / "20260801_v037_stable_support_v009_high_noise_range/pos0_f107",
    },
}


STABLE_RE = re.compile(
    r"\[CellLumen StableShapeSupport\] cell_index=(?P<index>\d+) "
    r"status=(?P<status>\S+) threshold_level=(?P<level>-?\d+) "
    r"noise_multiplier=(?P<noise>[-+0-9.eE]+) "
    r"support_voxels=(?P<support>\d+).*?"
    r"fitted_a=(?P<a>[-+0-9.eE]+) fitted_b=(?P<b>[-+0-9.eE]+) "
    r"fitted_c=(?P<c>[-+0-9.eE]+)"
)
CELL_RE = re.compile(
    r"\[Cell\] name=(?P<name>\S+).*? vox=(?P<vox>\d+) "
    r"meanI=(?P<mean>[-+0-9.eE]+).*?"
    r"top10MinusShell=(?P<contrast>[-+0-9.eE]+)"
)


def parse_log(path: Path) -> tuple[dict[int, dict[str, float | str]], dict[str, dict[str, float]]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    stable: dict[int, dict[str, float | str]] = {}
    for match in STABLE_RE.finditer(text):
        values = match.groupdict()
        stable[int(values["index"])] = {
            "status": values["status"],
            "threshold_level": float(values["level"]),
            "noise_multiplier": float(values["noise"]),
            "support_voxels": float(values["support"]),
            "fitted_a": float(values["a"]),
            "fitted_b": float(values["b"]),
            "fitted_c": float(values["c"]),
        }
    cells: dict[str, dict[str, float]] = {}
    for match in CELL_RE.finditer(text):
        values = match.groupdict()
        cells[values["name"]] = {
            "segmentation_voxels": float(values["vox"]),
            "mean_intensity": float(values["mean"]),
            "top10_minus_shell": float(values["contrast"]),
        }
    return stable, cells


def directional_radius(axes: np.ndarray, direction: np.ndarray) -> float:
    axes = np.maximum(np.asarray(axes, dtype=float), 1.0e-6)
    direction = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm <= 1.0e-9:
        return float("nan")
    unit = direction / norm
    return float(1.0 / math.sqrt(float(np.sum((unit / axes) ** 2))))


def old_neighbor_evidence(audit, frame_key: str, old_path: Path, target_gt: dict[str, str]) -> dict[str, object]:
    outputs = audit.read_csv(old_path)
    if not outputs:
        return {}
    gt_point = audit.gt_center(target_gt)
    points = np.stack([audit.output_center(row) for row in outputs])
    distances = np.linalg.norm(points - gt_point[None, :], axis=1)
    target_index = int(np.argmin(distances))
    target_row = outputs[target_index]
    target_point = points[target_index]
    target_axes = audit.output_axes(target_row)
    other_indices = [index for index in range(len(outputs)) if index != target_index]
    nearest_index = min(
        other_indices,
        key=lambda index: float(np.linalg.norm(points[index] - target_point)),
    )
    neighbor_row = outputs[nearest_index]
    delta = points[nearest_index] - target_point
    distance = float(np.linalg.norm(delta))
    target_directional = directional_radius(target_axes, delta)
    neighbor_directional = directional_radius(audit.output_axes(neighbor_row), -delta)
    radius_sum = target_directional + neighbor_directional
    return {
        "old_output_name": target_row["name"],
        "old_center_match_distance_scaled_px": float(distances[target_index]),
        "old_a": float(target_axes[0]),
        "old_b": float(target_axes[1]),
        "old_c": float(target_axes[2]),
        "old_volume_proxy": float(np.prod(target_axes)),
        "nearest_old_output_name": neighbor_row["name"],
        "nearest_distance_scaled_px": distance,
        "nearest_directional_radius_sum": radius_sum,
        "nearest_normalized_distance_old_directional": (
            distance / radius_sum if radius_sum > 1.0e-9 else float("nan")
        ),
    }


def value_text(value: object) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.8g}"
    return str(value)


def best_threshold(rows: list[dict[str, object]], feature: str) -> dict[str, object] | None:
    samples = [
        (float(row[feature]), str(row["preferred_threshold"]), str(row["gt_name"]))
        for row in rows
        if isinstance(row.get(feature), (int, float))
        and math.isfinite(float(row[feature]))
    ]
    if len(samples) < 2:
        return None
    values = sorted(set(value for value, _label, _name in samples))
    cuts = [values[0] - 1.0e-9, values[-1] + 1.0e-9]
    cuts.extend((left + right) * 0.5 for left, right in zip(values, values[1:]))
    best: dict[str, object] | None = None
    for cut in cuts:
        for high_if in ("le", "ge"):
            errors: list[str] = []
            for value, label, name in samples:
                predict_high = value <= cut if high_if == "le" else value >= cut
                prediction = "high" if predict_high else "standard"
                if prediction != label:
                    errors.append(name)
            candidate = {
                "feature": feature,
                "threshold": float(cut),
                "high_if": high_if,
                "correct": len(samples) - len(errors),
                "total": len(samples),
                "accuracy": (len(samples) - len(errors)) / len(samples),
                "errors": errors,
            }
            if best is None or float(candidate["accuracy"]) > float(best["accuracy"]):
                best = candidate
    return best


def main() -> None:
    audit = load_audit_module()
    primary, _untouched = audit.build_primary_targets()
    old_paths = {
        "pos0_f086": audit.CURRENT_OUTPUTS["pos0_f086"],
        "pos0_f107": audit.CURRENT_OUTPUTS["pos0_f107"],
    }

    rows: list[dict[str, object]] = []
    for frame_key in ("pos0_f086", "pos0_f107"):
        frame_targets = [target for target in primary if target["frame"] == frame_key]
        target_names = {str(target["gt_name"]) for target in frame_targets}
        gt_rows = audit.live_gt(audit.GT_PATHS[frame_key])
        gt_by_name = {row["name"]: row for row in gt_rows}

        variant_records: dict[str, dict[str, dict[str, object]]] = {}
        variant_rows: dict[str, list[dict[str, str]]] = {}
        variant_stable: dict[str, dict[int, dict[str, float | str]]] = {}
        variant_cells: dict[str, dict[str, dict[str, float]]] = {}
        for variant, directory in RUNS[frame_key].items():
            output_path = directory / "initial.csv"
            outputs = audit.read_csv(output_path)
            variant_rows[variant] = outputs
            stable, cells = parse_log(directory / "run.log")
            variant_stable[variant] = stable
            variant_cells[variant] = cells
            records: dict[str, dict[str, object]] = {}
            for match in audit.spatial_matches(gt_rows, outputs):
                name = str(match["gt"]["name"])
                if name not in target_names or float(match["distance"]) > 10.0:
                    continue
                record = audit.ratio_record(match)
                record["output_index"] = int(match["output_index"])
                records[name] = record
            variant_records[variant] = records

        for target in frame_targets:
            name = str(target["gt_name"])
            gt = gt_by_name[name]
            standard = variant_records["standard"][name]
            high = variant_records["high"][name]
            standard_index = int(standard["output_index"])
            high_index = int(high["output_index"])
            standard_name = str(standard["output_name"])
            high_name = str(high["output_name"])
            standard_support = variant_stable["standard"].get(standard_index, {})
            high_support = variant_stable["high"].get(high_index, {})
            image = variant_cells["standard"].get(standard_name, {})
            old = old_neighbor_evidence(audit, frame_key, old_paths[frame_key], gt)
            gt_axes = audit.gt_axes(gt)
            standard_axes = audit.output_axes(variant_rows["standard"][standard_index])
            high_axes = audit.output_axes(variant_rows["high"][high_index])
            standard_rms = float(standard["rms_log_axis_error"])
            high_rms = float(high["rms_log_axis_error"])
            standard_voxels = float(standard_support.get("support_voxels", float("nan")))
            high_voxels = float(high_support.get("support_voxels", float("nan")))
            old_volume = float(old.get("old_volume_proxy", float("nan")))
            axis_shrink = high_axes / np.maximum(standard_axes, 1.0e-9)
            row: dict[str, object] = {
                "frame": frame_key,
                "gt_name": name,
                "preferred_threshold": "high" if high_rms < standard_rms else "standard",
                "rms_standard": standard_rms,
                "rms_high": high_rms,
                "rms_high_minus_standard": high_rms - standard_rms,
                "meanI": float(image.get("mean_intensity", float("nan"))),
                "top10MinusShell": float(image.get("top10_minus_shell", float("nan"))),
                "segmentation_voxels": float(image.get("segmentation_voxels", float("nan"))),
                "stable_support_voxels_standard": standard_voxels,
                "stable_support_voxels_high": high_voxels,
                "support_ratio_high_over_standard": high_voxels / standard_voxels,
                "support_standard_over_old_volume": standard_voxels / old_volume,
                "support_high_over_old_volume": high_voxels / old_volume,
                "standard_noise_multiplier": float(standard_support.get("noise_multiplier", float("nan"))),
                "high_noise_multiplier": float(high_support.get("noise_multiplier", float("nan"))),
                "gt_a": float(gt_axes[0]),
                "gt_b": float(gt_axes[1]),
                "gt_c": float(gt_axes[2]),
                "standard_a": float(standard_axes[0]),
                "standard_b": float(standard_axes[1]),
                "standard_c": float(standard_axes[2]),
                "high_a": float(high_axes[0]),
                "high_b": float(high_axes[1]),
                "high_c": float(high_axes[2]),
                "high_a_over_standard_a": float(axis_shrink[0]),
                "high_b_over_standard_b": float(axis_shrink[1]),
                "high_c_over_standard_c": float(axis_shrink[2]),
                "high_c_shrink_relative_to_xy": float(
                    axis_shrink[2] / math.sqrt(axis_shrink[0] * axis_shrink[1])
                ),
                "standard_volume_ratio": float(standard["volume_ratio_output_over_gt"]),
                "high_volume_ratio": float(high["volume_ratio_output_over_gt"]),
                **old,
            }
            rows.append(row)

    fields = list(rows[0].keys())
    csv_path = HERE / "PAVAC_22_TARGET_THRESHOLD_FEATURES_20260801.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value_text(value) for key, value in row.items()})

    runtime_features = [
        "meanI",
        "top10MinusShell",
        "segmentation_voxels",
        "stable_support_voxels_standard",
        "support_ratio_high_over_standard",
        "support_standard_over_old_volume",
        "old_volume_proxy",
        "nearest_distance_scaled_px",
        "nearest_normalized_distance_old_directional",
        "high_c_shrink_relative_to_xy",
    ]
    thresholds = [result for feature in runtime_features if (result := best_threshold(rows, feature))]
    thresholds.sort(key=lambda result: (-float(result["accuracy"]), str(result["feature"])))

    groups = {label: [row for row in rows if row["preferred_threshold"] == label] for label in ("high", "standard")}
    lines = [
        "# Pavac 22 target local threshold evidence, 2026-08-01",
        "",
        "This is a read-only diagnostic. Human CSV files were used only after detection for shape error measurement.",
        "",
        "## Result",
        "",
        f"High threshold has lower RMS error for **{len(groups['high'])}/22** targets; standard threshold is better for **{len(groups['standard'])}/22**.",
        "",
        "The saved logs do not contain the exact ellipsoid immediately before the stable-support pass. Therefore `old_a/b/c` and the normalized neighbor distance use the closest saved pre-experiment baseline available: v028 for frame 86 and v009 for frame 107. They are useful proxies, not exact same-run internal inputs.",
        "",
        "## Group feature overlap",
        "",
        "| Feature | High preferred median [min, max] | Standard preferred median [min, max] |",
        "| --- | ---: | ---: |",
    ]
    for feature in runtime_features:
        cells: list[str] = []
        for label in ("high", "standard"):
            values = [float(row[feature]) for row in groups[label] if math.isfinite(float(row[feature]))]
            cells.append(f"{median(values):.3f} [{min(values):.3f}, {max(values):.3f}]")
        lines.append(f"| {feature} | {cells[0]} | {cells[1]} |")

    lines.extend(
        [
            "",
            "## Best one-feature thresholds on these 22 cells",
            "",
            "These are descriptive in-sample thresholds, not validated rules. With only 22 selected cells, apparent accuracy can overfit.",
            "",
            "| Feature | Apparent accuracy | Rule for high threshold | Misclassified targets |",
            "| --- | ---: | --- | --- |",
        ]
    )
    for result in thresholds:
        operator = "<=" if result["high_if"] == "le" else ">="
        lines.append(
            f"| {result['feature']} | {result['correct']}/{result['total']} ({100.0 * float(result['accuracy']):.1f}%) | {operator} {float(result['threshold']):.4g} | {', '.join(result['errors']) or 'none'} |"
        )

    lines.extend(
        [
            "",
            "## Evidence-based conclusion",
            "",
        ]
    )
    best = thresholds[0]
    if float(best["accuracy"]) >= 0.95:
        lines.append(
            f"A strong candidate separator exists in this small audit: `{best['feature']}` reaches {best['correct']}/{best['total']}. It still requires held-out frame validation before runtime use."
        )
    else:
        lines.append(
            f"No single local feature cleanly separates the two threshold choices. The best descriptive split is `{best['feature']}` at only {best['correct']}/{best['total']} ({100.0 * float(best['accuracy']):.1f}%), and the group ranges overlap. A hard switch from one scalar would not be evidence-based."
        )
    old_size_cross_frame: list[str] = []
    for train_frame, test_frame in (("pos0_f086", "pos0_f107"), ("pos0_f107", "pos0_f086")):
        train_rows = [row for row in rows if row["frame"] == train_frame]
        test_rows = [row for row in rows if row["frame"] == test_frame]
        learned = best_threshold(train_rows, "old_volume_proxy")
        if learned is None:
            continue
        cut = float(learned["threshold"])
        high_if = str(learned["high_if"])
        errors: list[str] = []
        for row in test_rows:
            value = float(row["old_volume_proxy"])
            predict_high = value <= cut if high_if == "le" else value >= cut
            prediction = "high" if predict_high else "standard"
            if prediction != row["preferred_threshold"]:
                errors.append(str(row["gt_name"]))
        old_size_cross_frame.append(
            f"- Train on {train_frame}, test on {test_frame}: {len(test_rows) - len(errors)}/{len(test_rows)} correct; errors: {', '.join(errors) or 'none'}."
        )
    lines.extend(
        [
            "",
            "## Cross-frame check for the apparent old-size separator",
            "",
            *old_size_cross_frame,
            "",
            "The combined 21/22 size split is therefore not a clean held-out result. The exact pre-support ellipsoid was not logged, the proxy is itself an older algorithm output, and target preference is imbalanced by frame (14/16 high in frame 86 but only 2/6 high in frame 107). Old local size is the strongest lead, but it is not yet safe as a hard runtime gate.",
            "",
            "A safer next design is to evaluate both connected supports and choose using multi-level stability, boundary contact, centroid drift, and neighbor feasibility together. The choice should remain image-only and default off until held-out GT frames confirm it.",
            "",
            f"Detailed cell data: `{csv_path.name}`.",
            "",
        ]
    )
    md_path = HERE / "PAVAC_22_TARGET_THRESHOLD_FEATURES_20260801.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
