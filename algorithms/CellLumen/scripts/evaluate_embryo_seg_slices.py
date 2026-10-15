#!/usr/bin/env python3
"""Offline C. elegans 2D SEG evaluator for saved 3D instance labels.

This audit is deliberately disconnected from Cell Lumen execution. It reads
official ``man_seg_FRAME_Z.tif`` label images only after segmentation has been
saved, selects the named raw Z slice from an existing ``instance_labels.tif``,
and reports foreground and deterministic one-to-one instance agreement. Ground
truth is never passed to the detector or used to create or modify predictions.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageSequence


SEG_NAME = re.compile(r"^man_seg_(?P<frame>\d+)_(?P<z>\d+)\.tif{1,2}$", re.IGNORECASE)
DEFAULT_GT_DIR = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/"
    "C.elegans_developing embryo_Fluo-N3DH-CE_Training 1.54G/"
    "GroundTruth_Embryo/SEG"
)


@dataclass(frozen=True)
class SliceKey:
    frame: int
    z_index: int
    gt_path: Path


@dataclass(frozen=True)
class PairMetric:
    gt_label: int
    pred_label: int
    intersection: int
    gt_area: int
    pred_area: int
    iou: float
    dice: float


@dataclass(frozen=True)
class SliceMetric:
    frame: int
    z_index: int
    gt_path: Path
    prediction_path: Path
    gt_objects: int
    pred_objects: int
    matched_objects: int
    recalled_objects: int
    union_intersection: int
    union_gt_area: int
    union_pred_area: int
    union_iou: float
    union_dice: float
    object_recall: float
    mean_matched_iou: float
    mean_matched_dice: float
    pairs: tuple[PairMetric, ...]


def parse_seg_name(path: Path) -> SliceKey:
    match = SEG_NAME.fullmatch(path.name)
    if match is None:
        raise ValueError(
            f"SEG filename must be man_seg_FRAME_Z.tif, found {path.name!r}"
        )
    return SliceKey(
        frame=int(match.group("frame")),
        z_index=int(match.group("z")),
        gt_path=path,
    )


def discover_seg_slices(gt_dir: Path) -> list[SliceKey]:
    slices = [parse_seg_name(path) for path in gt_dir.glob("man_seg_*.tif")]
    if not slices:
        raise RuntimeError(f"No man_seg_FRAME_Z.tif files found in {gt_dir}")
    return sorted(slices, key=lambda item: (item.frame, item.z_index, item.gt_path.name))


def read_label_tiff(path: Path) -> np.ndarray:
    """Read integer labels with Pillow without producing any derived image."""

    with Image.open(path) as image:
        pages = [np.asarray(page.copy()) for page in ImageSequence.Iterator(image)]
    if not pages:
        raise RuntimeError(f"TIFF has no pages: {path}")
    labels = pages[0] if len(pages) == 1 else np.stack(pages, axis=0)
    if labels.ndim not in (2, 3):
        raise ValueError(f"Label TIFF must be 2D or 3D, found shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"Label TIFF must have integer dtype, found {labels.dtype}")
    if np.any(labels < 0):
        raise ValueError(f"Label TIFF cannot contain negative labels: {path}")
    return labels


def prediction_slice(labels: np.ndarray, z_index: int) -> np.ndarray:
    if labels.ndim == 2:
        if z_index != 0:
            raise IndexError(
                f"2D prediction has only Z index 0, requested raw Z {z_index}"
            )
        return labels
    if z_index < 0 or z_index >= labels.shape[0]:
        raise IndexError(
            f"Prediction has {labels.shape[0]} Z slices, requested raw Z {z_index}"
        )
    return labels[z_index]


def _instance_statistics(
    gt: np.ndarray, pred: np.ndarray
) -> tuple[list[int], list[int], dict[tuple[int, int], int], dict[int, int], dict[int, int]]:
    if gt.shape != pred.shape:
        raise ValueError(f"GT/prediction XY shapes differ: {gt.shape} vs {pred.shape}")
    gt_flat = np.asarray(gt, dtype=np.int64).reshape(-1)
    pred_flat = np.asarray(pred, dtype=np.int64).reshape(-1)
    gt_labels, gt_counts = np.unique(gt_flat[gt_flat > 0], return_counts=True)
    pred_labels, pred_counts = np.unique(pred_flat[pred_flat > 0], return_counts=True)
    gt_areas = {int(label): int(count) for label, count in zip(gt_labels, gt_counts)}
    pred_areas = {int(label): int(count) for label, count in zip(pred_labels, pred_counts)}
    both = (gt_flat > 0) & (pred_flat > 0)
    intersections: dict[tuple[int, int], int] = {}
    if np.any(both):
        pairs, pair_counts = np.unique(
            np.stack((gt_flat[both], pred_flat[both]), axis=1),
            axis=0,
            return_counts=True,
        )
        intersections = {
            (int(pair[0]), int(pair[1])): int(count)
            for pair, count in zip(pairs, pair_counts)
        }
    return (
        sorted(gt_areas),
        sorted(pred_areas),
        intersections,
        gt_areas,
        pred_areas,
    )


class _FlowEdge:
    __slots__ = ("to", "reverse", "capacity", "cost")

    def __init__(self, to: int, reverse: int, capacity: int, cost: float) -> None:
        self.to = to
        self.reverse = reverse
        self.capacity = capacity
        self.cost = cost


def _maximum_cardinality_maximum_score_matching(
    left_count: int,
    right_count: int,
    edges: list[tuple[float, int, int]],
) -> tuple[list[int], int]:
    """Return maximum-cardinality pairs, then maximize their total score."""

    source = 0
    left_base = 1
    right_base = left_base + left_count
    sink = right_base + right_count
    graph: list[list[_FlowEdge]] = [[] for _ in range(sink + 1)]

    def add_edge(start: int, end: int, capacity: int, cost: float) -> None:
        graph[start].append(_FlowEdge(end, len(graph[end]), capacity, cost))
        graph[end].append(_FlowEdge(start, len(graph[start]) - 1, 0, -cost))

    for left_index in range(left_count):
        add_edge(source, left_base + left_index, 1, 0.0)
    for right_index in range(right_count):
        add_edge(right_base + right_index, sink, 1, 0.0)
    # Cost 1-IoU is nonnegative. Augmenting until no path first maximizes match
    # count; minimum cost among that cardinality then maximizes summed IoU.
    for score, left_index, right_index in sorted(
        edges, key=lambda edge: (edge[1], edge[2], -edge[0])
    ):
        add_edge(
            left_base + left_index,
            right_base + right_index,
            1,
            1.0 - score,
        )

    potentials = [0.0] * len(graph)
    flow = 0
    while True:
        distances = [math.inf] * len(graph)
        previous_node = [-1] * len(graph)
        previous_edge = [-1] * len(graph)
        distances[source] = 0.0
        queue: list[tuple[float, int]] = [(0.0, source)]
        while queue:
            current_distance, node = heapq.heappop(queue)
            if current_distance > distances[node] + 1.0e-12:
                continue
            for edge_index, edge in enumerate(graph[node]):
                if edge.capacity <= 0:
                    continue
                next_distance = (
                    current_distance
                    + edge.cost
                    + potentials[node]
                    - potentials[edge.to]
                )
                if next_distance < distances[edge.to] - 1.0e-12:
                    distances[edge.to] = next_distance
                    previous_node[edge.to] = node
                    previous_edge[edge.to] = edge_index
                    heapq.heappush(queue, (next_distance, edge.to))
        if previous_node[sink] == -1:
            break
        for node, distance in enumerate(distances):
            if math.isfinite(distance):
                potentials[node] += distance
        node = sink
        while node != source:
            parent = previous_node[node]
            edge = graph[parent][previous_edge[node]]
            edge.capacity -= 1
            graph[node][edge.reverse].capacity += 1
            node = parent
        flow += 1

    partners = [-1] * left_count
    for left_index in range(left_count):
        for edge in graph[left_base + left_index]:
            if right_base <= edge.to < right_base + right_count and edge.capacity == 0:
                partners[left_index] = edge.to - right_base
                break
    return partners, flow


def deterministic_instance_matching(
    gt: np.ndarray,
    pred: np.ndarray,
    min_iou: float,
) -> tuple[PairMetric, ...]:
    """Maximum-cardinality, maximum-IoU bipartite matching with stable ties.

    Candidate edges below ``min_iou`` do not count as detected objects. Among
    maximum-cardinality solutions, a minimum-cost flow maximizes total IoU;
    sorted integer labels provide reproducible resolution for exact ties.
    """

    if not np.isfinite(min_iou) or min_iou < 0.0 or min_iou > 1.0:
        raise ValueError("min_iou must be finite and between zero and one")
    gt_labels, pred_labels, intersections, gt_areas, pred_areas = _instance_statistics(
        gt, pred
    )
    if not gt_labels or not pred_labels:
        return ()

    edges: list[tuple[float, int, int]] = []
    score_by_pair: dict[tuple[int, int], float] = {}
    for gt_index, gt_label in enumerate(gt_labels):
        for pred_index, pred_label in enumerate(pred_labels):
            intersection = intersections.get((gt_label, pred_label), 0)
            if intersection <= 0:
                continue
            union = gt_areas[gt_label] + pred_areas[pred_label] - intersection
            iou = intersection / max(union, 1)
            if iou + 1.0e-15 >= min_iou:
                edges.append((iou, gt_index, pred_index))
                score_by_pair[(gt_index, pred_index)] = iou
    partners, _matched = _maximum_cardinality_maximum_score_matching(
        len(gt_labels), len(pred_labels), edges
    )
    metrics: list[PairMetric] = []
    for gt_index, pred_index in enumerate(partners):
        if pred_index < 0:
            continue
        gt_label = gt_labels[gt_index]
        pred_label = pred_labels[pred_index]
        iou = score_by_pair[(gt_index, pred_index)]
        intersection = intersections[(gt_label, pred_label)]
        gt_area, pred_area = gt_areas[gt_label], pred_areas[pred_label]
        metrics.append(PairMetric(
            gt_label=gt_label,
            pred_label=pred_label,
            intersection=intersection,
            gt_area=gt_area,
            pred_area=pred_area,
            iou=iou,
            dice=(2.0 * intersection) / max(gt_area + pred_area, 1),
        ))
    return tuple(metrics)


def evaluate_arrays(
    gt: np.ndarray,
    pred: np.ndarray,
    *,
    frame: int = 0,
    z_index: int = 0,
    gt_path: Path = Path("<memory-gt>"),
    prediction_path: Path = Path("<memory-prediction>"),
    min_iou: float = 0.5,
) -> SliceMetric:
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    if gt.ndim != 2 or pred.ndim != 2:
        raise ValueError("evaluate_arrays requires two 2D label arrays")
    pairs = deterministic_instance_matching(gt, pred, min_iou)
    gt_mask, pred_mask = gt > 0, pred > 0
    intersection = int(np.count_nonzero(gt_mask & pred_mask))
    gt_area = int(np.count_nonzero(gt_mask))
    pred_area = int(np.count_nonzero(pred_mask))
    union = gt_area + pred_area - intersection
    gt_objects = int(np.unique(gt[gt_mask]).size)
    pred_objects = int(np.unique(pred[pred_mask]).size)
    recalled = len({pair.gt_label for pair in pairs})
    return SliceMetric(
        frame=frame,
        z_index=z_index,
        gt_path=gt_path,
        prediction_path=prediction_path,
        gt_objects=gt_objects,
        pred_objects=pred_objects,
        matched_objects=len(pairs),
        recalled_objects=recalled,
        union_intersection=intersection,
        union_gt_area=gt_area,
        union_pred_area=pred_area,
        union_iou=(intersection / union if union else 1.0),
        union_dice=(2.0 * intersection / (gt_area + pred_area) if gt_area + pred_area else 1.0),
        object_recall=(recalled / gt_objects if gt_objects else 1.0),
        mean_matched_iou=(sum(pair.iou for pair in pairs) / len(pairs) if pairs else 0.0),
        mean_matched_dice=(sum(pair.dice for pair in pairs) / len(pairs) if pairs else 0.0),
        pairs=pairs,
    )


def resolve_prediction_path(template: str, key: SliceKey) -> Path:
    try:
        rendered = template.format(
            frame=key.frame,
            frame03=f"{key.frame:03d}",
            z=key.z_index,
            z03=f"{key.z_index:03d}",
        )
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"Invalid prediction template {template!r}: {exc}") from exc
    return Path(rendered).expanduser()


def evaluate_files(
    key: SliceKey,
    prediction_path: Path,
    min_iou: float,
    reader: Callable[[Path], np.ndarray] = read_label_tiff,
) -> SliceMetric:
    gt = reader(key.gt_path)
    prediction = reader(prediction_path)
    if gt.ndim != 2:
        raise ValueError(f"Official SEG must be one 2D label image: {key.gt_path}")
    pred = prediction_slice(prediction, key.z_index)
    return evaluate_arrays(
        gt,
        pred,
        frame=key.frame,
        z_index=key.z_index,
        gt_path=key.gt_path,
        prediction_path=prediction_path,
        min_iou=min_iou,
    )


def aggregate_metrics(metrics: list[SliceMetric]) -> dict[str, float | int]:
    if not metrics:
        raise ValueError("Cannot aggregate an empty metric list")
    intersection = sum(metric.union_intersection for metric in metrics)
    gt_area = sum(metric.union_gt_area for metric in metrics)
    pred_area = sum(metric.union_pred_area for metric in metrics)
    matched = sum(metric.matched_objects for metric in metrics)
    gt_objects = sum(metric.gt_objects for metric in metrics)
    union = gt_area + pred_area - intersection
    all_pairs = [pair for metric in metrics for pair in metric.pairs]
    return {
        "slices": len(metrics),
        "gt_objects": gt_objects,
        "pred_objects": sum(metric.pred_objects for metric in metrics),
        "matched_objects": matched,
        "union_iou": intersection / union if union else 1.0,
        "union_dice": 2.0 * intersection / (gt_area + pred_area) if gt_area + pred_area else 1.0,
        "object_recall": matched / gt_objects if gt_objects else 1.0,
        "mean_matched_iou": sum(pair.iou for pair in all_pairs) / len(all_pairs) if all_pairs else 0.0,
        "mean_matched_dice": sum(pair.dice for pair in all_pairs) / len(all_pairs) if all_pairs else 0.0,
    }


def write_csv_report(path: Path, metrics: list[SliceMetric]) -> None:
    """Write numeric audit rows only; image output is intentionally impossible."""

    if path.suffix.lower() != ".csv":
        raise ValueError("Offline SEG report output must use a .csv suffix")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "frame", "z_index", "gt_path", "prediction_path", "gt_objects",
        "pred_objects", "matched_objects", "union_iou", "union_dice",
        "object_recall", "mean_matched_iou", "mean_matched_dice",
    ]
    value_by_field = {
        "gt_path": lambda metric: str(metric.gt_path),
        "prediction_path": lambda metric: str(metric.prediction_path),
    }
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for metric in metrics:
            writer.writerow({
                field: (
                    value_by_field[field](metric)
                    if field in value_by_field
                    else getattr(metric, field)
                )
                for field in fields
            })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    parser.add_argument(
        "--prediction-template",
        required=True,
        help=(
            "Existing instance_labels.tif path or template using {frame}, "
            "{frame03}, {z}, or {z03}"
        ),
    )
    parser.add_argument("--min-instance-iou", type=float, default=0.5)
    parser.add_argument("--csv-report", type=Path)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()

    metrics: list[SliceMetric] = []
    for key in discover_seg_slices(args.gt_dir):
        prediction_path = resolve_prediction_path(args.prediction_template, key)
        if not prediction_path.is_file():
            raise FileNotFoundError(
                f"Missing instance_labels.tif for frame {key.frame}: {prediction_path}"
            )
        metric = evaluate_files(key, prediction_path, args.min_instance_iou)
        metrics.append(metric)
        print(
            f"f{metric.frame:03d} z{metric.z_index:03d} "
            f"union Dice={metric.union_dice:.6f} IoU={metric.union_iou:.6f} "
            f"objects={metric.matched_objects}/{metric.gt_objects} "
            f"recall={metric.object_recall:.6f} "
            f"matched IoU={metric.mean_matched_iou:.6f} "
            f"Dice={metric.mean_matched_dice:.6f}"
        )
        if args.details:
            for pair in metric.pairs:
                print(
                    f"  GT {pair.gt_label} -> pred {pair.pred_label}: "
                    f"IoU={pair.iou:.6f} Dice={pair.dice:.6f}"
                )

    total = aggregate_metrics(metrics)
    print(
        "TOTAL "
        f"slices={total['slices']} union Dice={total['union_dice']:.6f} "
        f"IoU={total['union_iou']:.6f} objects={total['matched_objects']}/"
        f"{total['gt_objects']} recall={total['object_recall']:.6f} "
        f"matched IoU={total['mean_matched_iou']:.6f} "
        f"Dice={total['mean_matched_dice']:.6f}"
    )
    if args.csv_report is not None:
        write_csv_report(args.csv_report, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
