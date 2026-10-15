#!/usr/bin/env python3
"""Validate one CellUniverse embryo frame against GT centers.

This helper is intentionally independent from the algorithm. It only reads the
saved cells.csv and the official GT centroid CSV, then performs one-to-one
center matching within a configurable distance threshold. It can also write the
next-frame initial CSV by reusing the accepted CellUniverse ellipsoids and only
changing the file column.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GT = (
    SCRIPT_DIR.parent
    / "config"
    / "C.elegans developing embryo"
    / "initial.csv_C.elegan"
    / "ground_truth"
    / "embryo_FixedGroundTruth.csv"
)


def read_prediction(path: Path, frame: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    expected_file = f"t{frame:03d}.tif"
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("file") != expected_file:
                continue
            if str(row.get("isTrash", "0")).lower() in {"1", "true", "yes"}:
                continue
            rows.append(
                {
                    "name": row["name"],
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z"]),
                    "row": row,
                }
            )
    return rows


def read_gt(path: Path, frame: int, z_scale: float = 7.0) -> list[dict[str, object]]:
    if z_scale <= 0.0:
        raise ValueError("z_scale must be positive")
    rows: list[dict[str, object]] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["frame"]) != frame:
                continue
            # Cell Lumen writes the original TIFF slice coordinate.  The fixed
            # embryo GT stores both that coordinate and a seven-times
            # interpolated display coordinate.  Keep both points in raw-slice
            # space here and apply z_scale once in point_distance; comparing a
            # prediction directly with z_interp was the source of false misses.
            if row.get("z_raw") not in {None, ""}:
                z_raw = float(row["z_raw"])
            elif row.get("z_interp") not in {None, ""}:
                z_raw = float(row["z_interp"]) / z_scale
            else:
                raise KeyError("GT row has neither z_raw nor z_interp")
            rows.append(
                {
                    "label": row["label_id"],
                    "parent": row["parent_label"],
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": z_raw,
                    "z_raw": z_raw,
                    "z_interp": (
                        float(row["z_interp"])
                        if row.get("z_interp") not in {None, ""}
                        else z_raw * z_scale
                    ),
                }
            )
    return rows


def point_distance(
    a: dict[str, object],
    b: dict[str, object],
    z_scale: float = 1.0,
) -> float:
    """Return XY-equivalent distance for two points expressed in raw Z slices.

    The default stays at 1.0 for older audit scripts which imported this helper
    for already-scaled points.  Center matching below explicitly defaults to
    the embryo acquisition scale of 7.0.
    """
    if z_scale <= 0.0:
        raise ValueError("z_scale must be positive")
    dx = float(a["x"]) - float(b["x"])
    dy = float(a["y"]) - float(b["y"])
    dz = (float(a["z"]) - float(b["z"])) * z_scale
    return math.sqrt(dx * dx + dy * dy + dz * dz)


class _FlowEdge:
    __slots__ = ("to", "reverse", "capacity", "cost")

    def __init__(self, to: int, reverse: int, capacity: int, cost: float) -> None:
        self.to = to
        self.reverse = reverse
        self.capacity = capacity
        self.cost = cost


def _minimum_cost_maximum_matching(
    pred_count: int,
    gt_count: int,
    candidate_edges: list[tuple[float, int, int]],
) -> tuple[list[int], list[int], int]:
    """Find maximum match count, then the smallest total distance.

    Successive shortest augmenting paths continue until no path remains, which
    first guarantees maximum cardinality.  Nonnegative physical distances are
    the path costs, so the resulting maximum-cardinality flow also has minimum
    total distance.  Sorted insertion and stable node ordering make equal-cost
    cases reproducible for audit reports.
    """
    source = 0
    pred_base = 1
    gt_base = pred_base + pred_count
    sink = gt_base + gt_count
    graph: list[list[_FlowEdge]] = [[] for _ in range(sink + 1)]

    def add_edge(start: int, end: int, capacity: int, cost: float) -> None:
        graph[start].append(_FlowEdge(end, len(graph[end]), capacity, cost))
        graph[end].append(_FlowEdge(start, len(graph[start]) - 1, 0, -cost))

    for pred_index in range(pred_count):
        add_edge(source, pred_base + pred_index, 1, 0.0)
    for gt_index in range(gt_count):
        add_edge(gt_base + gt_index, sink, 1, 0.0)
    for distance, pred_index, gt_index in sorted(
        candidate_edges,
        key=lambda edge: (edge[1], edge[0], edge[2]),
    ):
        add_edge(pred_base + pred_index, gt_base + gt_index, 1, distance)

    node_count = sink + 1
    potentials = [0.0] * node_count
    flow = 0
    while True:
        distances = [math.inf] * node_count
        previous_node = [-1] * node_count
        previous_edge = [-1] * node_count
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
            edge_index = previous_edge[node]
            edge = graph[parent][edge_index]
            edge.capacity -= 1
            graph[node][edge.reverse].capacity += 1
            node = parent
        flow += 1

    pair_pred = [-1] * pred_count
    pair_gt = [-1] * gt_count
    for pred_index in range(pred_count):
        pred_node = pred_base + pred_index
        for edge in graph[pred_node]:
            if gt_base <= edge.to < gt_base + gt_count and edge.capacity == 0:
                gt_index = edge.to - gt_base
                pair_pred[pred_index] = gt_index
                pair_gt[gt_index] = pred_index
                break
    return pair_pred, pair_gt, flow


def match_centers(
    pred: list[dict[str, object]],
    gt: list[dict[str, object]],
    threshold: float,
    z_scale: float = 7.0,
) -> tuple[list[int], list[int], int]:
    if threshold < 0.0:
        raise ValueError("threshold must be nonnegative")
    if z_scale <= 0.0:
        raise ValueError("z_scale must be positive")
    candidate_edges: list[tuple[float, int, int]] = []
    for pred_index, pred_row in enumerate(pred):
        for gt_index, gt_row in enumerate(gt):
            distance = point_distance(pred_row, gt_row, z_scale=z_scale)
            if distance <= threshold:
                candidate_edges.append((distance, pred_index, gt_index))
    return _minimum_cost_maximum_matching(len(pred), len(gt), candidate_edges)


def write_next_initial(pred: list[dict[str, object]], frame: int, path: Path) -> None:
    if not pred:
        raise ValueError("Cannot write initial CSV from an empty prediction")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(pred[0]["row"].keys())  # type: ignore[index, union-attr]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for pred_row in pred:
            row = dict(pred_row["row"])  # type: ignore[arg-type]
            row["file"] = f"t{frame + 1:03d}.tif"
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument(
        "--gt",
        type=Path,
        default=DEFAULT_GT,
    )
    parser.add_argument("--threshold", type=float, default=20.0)
    parser.add_argument(
        "--z-scale",
        type=float,
        default=7.0,
        help="XY-equivalent spacing between adjacent raw TIFF Z slices (default: 7)",
    )
    parser.add_argument("--next-initial", type=Path)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()

    pred = read_prediction(args.cells, args.frame)
    gt = read_gt(args.gt, args.frame, z_scale=args.z_scale)
    pair_pred, pair_gt, matched = match_centers(
        pred,
        gt,
        args.threshold,
        z_scale=args.z_scale,
    )
    matched_distances = [
        point_distance(pred[pred_index], gt[gt_index], z_scale=args.z_scale)
        for pred_index, gt_index in enumerate(pair_pred)
        if gt_index != -1
    ]
    missing = [index for index, partner in enumerate(pair_gt) if partner == -1]
    extra = [index for index, partner in enumerate(pair_pred) if partner == -1]

    mean_dist = sum(matched_distances) / len(matched_distances) if matched_distances else float("nan")
    max_dist = max(matched_distances) if matched_distances else float("nan")
    print(
        f"frame={args.frame} pred={len(pred)} gt={len(gt)} "
        f"matched<={args.threshold:g}={matched} missing={len(missing)} extra={len(extra)} "
        f"mean={mean_dist:.4f} max={max_dist:.4f}"
    )

    if args.details:
        for gt_index in missing:
            gt_row = gt[gt_index]
            nearest = min(
                (
                    point_distance(pred_row, gt_row, z_scale=args.z_scale),
                    pred_row["name"],
                    pred_row["x"],
                    pred_row["y"],
                    pred_row["z"],
                )
                for pred_row in pred
            )
            print(
                f"MISSING label={gt_row['label']} parent={gt_row['parent']} "
                f"gt=({gt_row['x']:.3f},{gt_row['y']:.3f},{gt_row['z']:.3f}) "
                f"nearest={nearest[1]} d={nearest[0]:.3f} "
                f"pred=({nearest[2]:.3f},{nearest[3]:.3f},{nearest[4]:.3f})"
            )
        for pred_index in extra:
            pred_row = pred[pred_index]
            nearest = min(
                (
                    point_distance(pred_row, gt_row, z_scale=args.z_scale),
                    gt_row["label"],
                    gt_row["parent"],
                    gt_row["x"],
                    gt_row["y"],
                    gt_row["z"],
                )
                for gt_row in gt
            )
            print(
                f"EXTRA name={pred_row['name']} "
                f"pred=({pred_row['x']:.3f},{pred_row['y']:.3f},{pred_row['z']:.3f}) "
                f"nearest_label={nearest[1]} parent={nearest[2]} d={nearest[0]:.3f} "
                f"gt=({nearest[3]:.3f},{nearest[4]:.3f},{nearest[5]:.3f})"
            )

    if args.next_initial is not None and not missing and not extra:
        write_next_initial(pred, args.frame, args.next_initial)
        print(f"next_initial={args.next_initial}")

    return 0 if not missing and not extra else 1


if __name__ == "__main__":
    raise SystemExit(main())
