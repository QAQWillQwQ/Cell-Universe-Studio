#!/usr/bin/env python3
"""Audit saved MDA231 centers against dense CTC TRA labels.

This evaluator is deliberately separate from Cell Lumen. It reads official
labels only after a detector run and never exposes GT coordinates to candidate
generation. Two centroid interpretations are reported because a few dense TRA
labels contain disconnected islands: the arithmetic centroid of every voxel,
and the centroid of the largest 26-connected component.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as error:  # pragma: no cover - environment guidance only
    raise SystemExit(
        "validate_mda231_centers.py requires OpenCV and NumPy; "
        "use CellUniverse analysis Python environment"
    ) from error

from validate_pavac_centers import (
    center_distance,
    match_centers,
    read_detection,
)


@dataclass(frozen=True)
class FrameMetrics:
    frame: int
    gt: int
    detected: int
    matched: int
    missing: int
    extra: int
    mean_distance: float
    max_distance: float
    missing_labels: tuple[int, ...]


def read_tiff_volume(path: Path) -> np.ndarray:
    """Read one small CTC stack without creating any image artifact."""

    success, slices = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
    if not success or not slices:
        raise ValueError(f"Cannot read TIFF stack: {path}")
    shape = slices[0].shape
    if any(image.shape != shape for image in slices):
        raise ValueError(f"TIFF slices have inconsistent shapes: {path}")
    return np.stack(slices)


def _largest_component_centroid(mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Return ZYX centroid, size and component count for a 26-connected mask."""

    if mask.ndim != 3 or not np.any(mask):
        raise ValueError("A nonempty 3D label mask is required")
    points = {tuple(int(value) for value in point) for point in np.argwhere(mask)}
    largest: list[tuple[int, int, int]] = []
    component_count = 0
    while points:
        component_count += 1
        # Stable seed selection makes equal-sized disconnected components
        # deterministic across Python versions and hash randomization.
        seed = min(points)
        points.remove(seed)
        queue = [seed]
        component = [seed]
        for z, y, x in queue:
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dz == 0 and dy == 0 and dx == 0:
                            continue
                        neighbor = (z + dz, y + dy, x + dx)
                        if neighbor in points:
                            points.remove(neighbor)
                            queue.append(neighbor)
                            component.append(neighbor)
        if len(component) > len(largest) or (
            len(component) == len(largest)
            and component
            and (not largest or min(component) < min(largest))
        ):
            largest = component
    coordinates = np.asarray(largest, dtype=np.float64)
    return coordinates.mean(axis=0), len(largest), component_count


def read_tra_centers(
    path: Path,
    centroid_mode: str,
) -> list[dict[str, object]]:
    """Derive evaluator-only centers from one official dense TRA volume."""

    return tra_centers_from_labels(read_tiff_volume(path), centroid_mode)


def tra_centers_from_labels(
    labels: np.ndarray,
    centroid_mode: str,
) -> list[dict[str, object]]:
    """Derive centers from an in-memory label volume without file output."""

    if centroid_mode not in {"arithmetic", "largest-component"}:
        raise ValueError(f"Unknown centroid mode: {centroid_mode}")
    if labels.ndim != 3:
        raise ValueError(f"Expected one 3D TRA label volume, got {labels.shape}")
    rows: list[dict[str, object]] = []
    for label_value in np.unique(labels):
        label = int(label_value)
        if label == 0:
            continue
        mask = labels == label
        all_coordinates = np.argwhere(mask).astype(np.float64)
        arithmetic_zyx = all_coordinates.mean(axis=0)
        largest_zyx, largest_size, component_count = _largest_component_centroid(mask)
        selected_zyx = (
            arithmetic_zyx
            if centroid_mode == "arithmetic"
            else largest_zyx
        )
        rows.append(
            {
                "name": f"label_{label}",
                "label": label,
                "x": float(selected_zyx[2]),
                "y": float(selected_zyx[1]),
                "z": float(selected_zyx[0]),
                "arithmetic_x": float(arithmetic_zyx[2]),
                "arithmetic_y": float(arithmetic_zyx[1]),
                "arithmetic_z": float(arithmetic_zyx[0]),
                "largest_component_x": float(largest_zyx[2]),
                "largest_component_y": float(largest_zyx[1]),
                "largest_component_z": float(largest_zyx[0]),
                "voxel_count": int(all_coordinates.shape[0]),
                "largest_component_voxels": largest_size,
                "component_count": component_count,
                "radii": (0.0, 0.0, 0.0),
            }
        )
    return rows


def analyze_frame(
    frame: int,
    tra_path: Path,
    detection_path: Path,
    centroid_mode: str,
    threshold: float,
    z_scale: float,
    output_z_scale: float,
) -> FrameMetrics:
    gt_rows = read_tra_centers(tra_path, centroid_mode)
    detections = read_detection(detection_path, output_z_scale)
    detection_match, gt_match = match_centers(
        detections,
        gt_rows,
        threshold,
        z_scale,
        0.0,
        "max-cardinality-min-distance",
    )
    distances = [
        center_distance(detections[index], gt_rows[partner], z_scale)
        for index, partner in enumerate(detection_match)
        if partner >= 0
    ]
    missing_labels = tuple(
        int(gt_rows[index]["label"])
        for index, partner in enumerate(gt_match)
        if partner < 0
    )
    matched = len(gt_rows) - len(missing_labels)
    return FrameMetrics(
        frame=frame,
        gt=len(gt_rows),
        detected=len(detections),
        matched=matched,
        missing=len(missing_labels),
        extra=len(detections) - matched,
        mean_distance=(sum(distances) / len(distances) if distances else math.nan),
        max_distance=max(distances, default=math.nan),
        missing_labels=missing_labels,
    )


def _print_metrics(sequence: str, mode: str, metrics: FrameMetrics) -> None:
    labels = ",".join(str(label) for label in metrics.missing_labels) or "none"
    print(
        f"sequence={sequence} frame={metrics.frame:03d} mode={mode} "
        f"gt={metrics.gt} detected={metrics.detected} matched={metrics.matched} "
        f"missing={metrics.missing} extra={metrics.extra} "
        f"center_mean={metrics.mean_distance:.3f} "
        f"center_max={metrics.max_distance:.3f} missing_labels={labels}"
    )


def detection_path_for_frame(
    detections_root: Path,
    sequence: str,
    frame: int,
    template: str,
) -> Path:
    return detections_root / template.format(sequence=sequence, frame=frame)


def analyze_dataset(
    dataset_root: Path,
    detections_root: Path,
    sequences: tuple[str, ...],
    frames: tuple[int, ...],
    detection_template: str,
    threshold: float,
    z_scale: float,
    output_z_scale: float,
) -> int:
    missing_files: list[Path] = []
    totals = {
        mode: {"frames": 0, "gt": 0, "detected": 0, "matched": 0, "extra": 0}
        for mode in ("arithmetic", "largest-component")
    }
    for sequence in sequences:
        for frame in frames:
            tra_path = (
                dataset_root
                / f"{sequence}_GT"
                / "TRA"
                / f"man_track{frame:03d}.tif"
            )
            detection_path = detection_path_for_frame(
                detections_root,
                sequence,
                frame,
                detection_template,
            )
            if not tra_path.is_file() or not detection_path.is_file():
                missing_files.append(
                    tra_path if not tra_path.is_file() else detection_path
                )
                continue
            for mode in ("arithmetic", "largest-component"):
                metrics = analyze_frame(
                    frame,
                    tra_path,
                    detection_path,
                    mode,
                    threshold,
                    z_scale,
                    output_z_scale,
                )
                _print_metrics(sequence, mode, metrics)
                total = totals[mode]
                total["frames"] += 1
                total["gt"] += metrics.gt
                total["detected"] += metrics.detected
                total["matched"] += metrics.matched
                total["extra"] += metrics.extra

    for path in missing_files:
        print(f"missing_input={path}")
    for mode, total in totals.items():
        missing = total["gt"] - total["matched"]
        print(
            f"TOTAL mode={mode} frames={total['frames']} gt={total['gt']} "
            f"detected={total['detected']} matched={total['matched']} "
            f"missing={missing} extra={total['extra']}"
        )
    if missing_files:
        return 2
    return 0 if all(total["matched"] == total["gt"] for total in totals.values()) else 1


def _parse_int_list(text: str) -> tuple[int, ...]:
    values: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            values.extend(range(int(start_text), int(end_text) + 1))
        else:
            values.append(int(token))
    return tuple(dict.fromkeys(values))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--detections-root", type=Path, required=True)
    parser.add_argument("--sequences", default="01,02")
    parser.add_argument("--frames", default="0-11")
    parser.add_argument(
        "--detection-template",
        default="seq{sequence}_f{frame:03d}/cells.csv",
    )
    parser.add_argument("--threshold", type=float, default=12.0)
    parser.add_argument(
        "--z-scale",
        type=float,
        default=6.0 / 1.242,
        help="Raw Z slice spacing in XY-pixel units (default: 6/1.242).",
    )
    parser.add_argument("--output-z-scale", type=float, default=4.0)
    args = parser.parse_args()
    sequences = tuple(value.strip() for value in args.sequences.split(",") if value.strip())
    frames = _parse_int_list(args.frames)
    if not sequences or not frames:
        raise ValueError("At least one sequence and frame are required")
    return analyze_dataset(
        args.dataset_root,
        args.detections_root,
        sequences,
        frames,
        args.detection_template,
        args.threshold,
        args.z_scale,
        args.output_z_scale,
    )


if __name__ == "__main__":
    raise SystemExit(main())
