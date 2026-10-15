#!/usr/bin/env python3
"""Offline audit for the experimental C. elegans shared marker prototype.

Prediction is completed from raw TIFF and Cell Lumen CSV before this module
opens the corresponding official 2D SEG slice.  No prediction image, TIFF or
NPZ can be written.  Ground truth is used only to report accuracy and to count
diagnostic groups that accidentally join candidates located in different
annotated cells.
"""

from __future__ import annotations

import argparse
import gc
import resource
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_embryo_seg_slices import (  # noqa: E402
    DEFAULT_GT_DIR,
    SliceMetric,
    aggregate_metrics,
    discover_seg_slices,
    evaluate_arrays,
    read_label_tiff,
)
from prototype_ce_shared_marker_watershed_v1 import (  # noqa: E402
    MarkerGroup,
    SharedMarkerResult,
    SharedMarkerSettings,
    segment_tiff_and_csv,
)


DEFAULT_DATASET_DIR = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/"
    "C.elegans_developing embryo_Fluo-N3DH-CE_Training 1.54G"
)
DEFAULT_CENTER_AUDIT_DIR = Path(
    "/Volumes/T9/🦠Cell Universe/🟣Output/"
    "CE_CenterAudit_GT_20260814_StandaloneWrapper_v1"
)


def render_path(template: str, frame: int) -> Path:
    try:
        return Path(template.format(frame=frame, frame03=f"{frame:03d}"))
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"Invalid frame path template {template!r}: {exc}") from exc


def candidate_gt_label(candidate, gt: np.ndarray, z_index: int, z_scale: float) -> int:
    """Attribute one candidate only when its PCA body can meet this GT slice."""

    if abs(candidate.z - z_index) * z_scale > candidate.radius_c * 1.5:
        return 0
    x, y = int(round(candidate.x)), int(round(candidate.y))
    if y < 0 or y >= gt.shape[0] or x < 0 or x >= gt.shape[1]:
        return 0
    return int(gt[y, x])


def cross_gt_merges(
    result: SharedMarkerResult,
    groups: tuple[MarkerGroup, ...],
    gt: np.ndarray,
    z_index: int,
    z_scale: float,
) -> list[tuple[int, tuple[int, ...], tuple[str, ...]]]:
    """Offline-only error attribution; this result never changes prediction."""

    errors: list[tuple[int, tuple[int, ...], tuple[str, ...]]] = []
    for group_id, group in enumerate(groups, start=1):
        labels = tuple(sorted({
            candidate_gt_label(
                result.candidates[index], gt, z_index, z_scale
            )
            for index in group.candidate_indices
        } - {0}))
        if len(labels) > 1:
            errors.append((group_id, labels, group.candidate_names))
    return errors


def evaluate_prediction(
    result: SharedMarkerResult,
    gt_path: Path,
    frame: int,
    z_index: int,
    min_iou: float,
) -> tuple[SliceMetric, np.ndarray]:
    if result.labels.ndim != 3 or z_index >= result.labels.shape[0]:
        raise ValueError(
            f"Prediction {result.labels.shape} has no raw Z slice {z_index}"
        )
    prediction = np.asarray(result.labels[z_index]).copy()
    # First GT read occurs only after the detached 3D prediction is complete.
    gt = read_label_tiff(gt_path)
    if gt.ndim != 2:
        raise ValueError(f"Official SEG must be one 2D image: {gt_path}")
    metric = evaluate_arrays(
        gt,
        prediction,
        frame=frame,
        z_index=z_index,
        gt_path=gt_path,
        prediction_path=Path("<in-memory-shared-marker-labels>"),
        min_iou=min_iou,
    )
    return metric, gt


def _rss_megabytes() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes, Linux reports KiB.
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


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
            DEFAULT_CENTER_AUDIT_DIR / "f{frame03}/cell_lumen_f{frame03}.csv"
        ),
    )
    parser.add_argument("--apply-marker-grouping", action="store_true")
    parser.add_argument("--min-instance-iou", type=float, default=0.5)
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument("--foreground-raw-fraction", type=float, default=0.08)
    parser.add_argument("--foreground-contrast-percentile", type=float, default=20.0)
    parser.add_argument("--foreground-bound-scale", type=float, default=2.0)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()

    settings = replace(
        SharedMarkerSettings(),
        apply_marker_grouping=bool(args.apply_marker_grouping),
        z_scale=float(args.z_scale),
        foreground_raw_fraction=float(args.foreground_raw_fraction),
        foreground_contrast_percentile=float(args.foreground_contrast_percentile),
        foreground_bound_scale=float(args.foreground_bound_scale),
    )
    metrics: list[SliceMetric] = []
    total_raw_candidates = 0
    total_diagnostic_groups = 0
    total_applied_groups = 0
    total_cross_merges = 0
    total_seconds = 0.0

    for key in discover_seg_slices(args.gt_dir):
        raw_path = render_path(args.raw_template, key.frame)
        cell_csv = render_path(args.cell_csv_template, key.frame)
        result = segment_tiff_and_csv(raw_path, cell_csv, settings)
        metric, gt = evaluate_prediction(
            result, key.gt_path, key.frame, key.z_index, args.min_instance_iou
        )
        metrics.append(metric)
        merge_errors = cross_gt_merges(
            result,
            result.applied_groups,
            gt,
            key.z_index,
            settings.z_scale,
        )
        total_raw_candidates += len(result.candidates)
        total_diagnostic_groups += len(result.diagnostic_groups)
        total_applied_groups += len(result.applied_groups)
        total_cross_merges += len(merge_errors)
        total_seconds += result.elapsed_seconds
        print(
            f"f{key.frame:03d} z{key.z_index:03d} raw candidates="
            f"{len(result.candidates)} diagnostic groups="
            f"{len(result.diagnostic_groups)} applied labels="
            f"{len(result.applied_groups)} retained="
            f"{len(result.marker_voxels_zyx)}/{len(result.candidates)} "
            f"cross GT merges={len(merge_errors)} union Dice="
            f"{metric.union_dice:.6f} coverage="
            f"{metric.union_intersection / max(metric.union_gt_area, 1):.6f} "
            f"precision={metric.union_intersection / max(metric.union_pred_area, 1):.6f} "
            f"objects={metric.matched_objects}/"
            f"{metric.gt_objects} pred objects={metric.pred_objects} "
            f"time={result.elapsed_seconds:.3f}s rss={_rss_megabytes():.1f}MB",
            flush=True,
        )
        if args.details:
            for label_id, group in enumerate(result.applied_groups, start=1):
                print(
                    f"  group {label_id}: {','.join(group.candidate_names)} "
                    f"owned={result.owned_voxels_by_label[label_id - 1]}",
                    flush=True,
                )
            for group_id, labels, names in merge_errors:
                print(
                    f"  OFFLINE CROSS MERGE group {group_id}: GT={labels} "
                    f"candidates={','.join(names)}",
                    flush=True,
                )
        del result, gt
        gc.collect()

    total = aggregate_metrics(metrics)
    total_intersection = sum(metric.union_intersection for metric in metrics)
    total_gt_area = sum(metric.union_gt_area for metric in metrics)
    total_pred_area = sum(metric.union_pred_area for metric in metrics)
    print(
        "TOTAL "
        f"raw candidates={total_raw_candidates} diagnostic groups="
        f"{total_diagnostic_groups} applied labels={total_applied_groups} "
        f"cross GT merges={total_cross_merges} slices={total['slices']} "
        f"union Dice={total['union_dice']:.6f} coverage="
        f"{total_intersection / max(total_gt_area, 1):.6f} precision="
        f"{total_intersection / max(total_pred_area, 1):.6f} objects="
        f"{total['matched_objects']}/{total['gt_objects']} recall="
        f"{total['object_recall']:.6f} pred objects={total['pred_objects']} "
        f"time={total_seconds:.3f}s peak_rss={_rss_megabytes():.1f}MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
