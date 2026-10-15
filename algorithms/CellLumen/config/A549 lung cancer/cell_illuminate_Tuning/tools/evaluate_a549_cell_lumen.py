#!/usr/bin/env python3
"""Evaluate A549 Cell Lumen CSV output against CTC TRA and SEG ground truth.

The evaluator is deliberately downstream-only: it reads detector output and
ground truth but never launches Cell Lumen or changes a detector configuration.
Keeping this boundary explicit prevents a tuning run from accidentally using
ground-truth centers as an inference prior.

The expected detector layout is::

    RUN_DIR/seq02/frame000.csv
    RUN_DIR/seq02/frame001.csv
    ...

Each CSV must contain ``file,name,x,y,z,majorRadius,bRadius,minorRadius``.
Cell Lumen writes ``z`` in raw slice coordinates.  Center distances therefore
scale only the z delta (7 by default), while x and y remain in pixel units.
Radii are already expressed in the corresponding scaled coordinate system.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


CPP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GT_DIR = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/In_Use/"
    "A549 Lung Cancer cells embedded in a Matrigel matrix/"
    "Fluo-C3DH-A549_Training_DataSet/02_GT"
)
DEFAULT_MANUAL_CSV = (
    CPP_ROOT
    / "config"
    / "A549 lung cancer"
    / "initial_A549_000_manual_shapes_scaledZ_for_CellUniverse.csv"
)
DEFAULT_PREDICTION_TEMPLATE = "{run_dir}/{sequence}/frame{frame03}.csv"
REQUIRED_PREDICTION_COLUMNS = (
    "file",
    "name",
    "x",
    "y",
    "z",
    "majorRadius",
    "bRadius",
    "minorRadius",
)


class EvaluationError(RuntimeError):
    """A user-facing input or evaluation error."""


@dataclass(frozen=True)
class Prediction:
    """One axis-aligned Cell Lumen ellipsoid."""

    name: str
    x: float
    y: float
    z_raw: float
    major_radius: float
    b_radius: float
    minor_radius: float

    @property
    def radii(self) -> tuple[float, float, float]:
        return (self.major_radius, self.b_radius, self.minor_radius)


@dataclass(frozen=True)
class GroundTruthObject:
    """Centroid of one non-zero CTC TRA label."""

    label: int
    x: float
    y: float
    z_raw: float


@dataclass(frozen=True)
class PairError:
    """Signed coordinate errors and their scaled Euclidean norm."""

    gt_index: int
    pred_index: int
    dx: float
    dy: float
    dz_raw: float
    dz_scaled: float
    distance: float


@dataclass
class FrameEvaluation:
    """CSV row plus unrounded values needed for aggregate metrics."""

    row: dict[str, object]
    matched_errors: list[PairError]
    shape_records: list[dict[str, object]]
    seg_counts: dict[str, object] | None


FRAME_FIELDS = [
    "frame",
    "status",
    "prediction_csv",
    "prediction_csv_exists",
    "detected",
    "gt",
    "matched",
    "extra",
    "miss",
    "nearest_gt_label",
    "nearest_pred_name",
    "nearest_is_matched",
    "dx",
    "dy",
    "dz_raw",
    "dz_scaled",
    "distance",
    "matched_mean_distance",
    "matched_max_distance",
    "prior_radius_a",
    "prior_radius_b",
    "prior_radius_c",
    "pred_radius_a",
    "pred_radius_b",
    "pred_radius_c",
    "radius_rel_error_a",
    "radius_rel_error_b",
    "radius_rel_error_c",
    "radius_abs_rel_error_a",
    "radius_abs_rel_error_b",
    "radius_abs_rel_error_c",
    "axis_mean_abs_radius_rel_error",
    "axis_max_abs_radius_rel_error",
    "prior_radius_small",
    "prior_radius_middle",
    "prior_radius_large",
    "pred_radius_small",
    "pred_radius_middle",
    "pred_radius_large",
    "radius_rel_error_small",
    "radius_rel_error_middle",
    "radius_rel_error_large",
    "radius_abs_rel_error_small",
    "radius_abs_rel_error_middle",
    "radius_abs_rel_error_large",
    "mean_abs_radius_rel_error",
    "max_abs_radius_rel_error",
    "prior_volume",
    "predicted_volume",
    "predicted_volume_ratio",
    "seg_available",
    "seg_gt_voxels",
    "seg_pred_voxels",
    "seg_intersection_voxels",
    "seg_dice",
    "seg_iou",
    "seg_precision",
    "seg_recall",
    "shape_only_pred_voxels",
    "shape_only_gt_voxels",
    "shape_only_intersection_voxels",
    "shape_only_dice",
    "shape_only_matched_seg_labels",
    "shape_only_missing_seg_labels",
    "tra_centered_shape_only_pred_voxels",
    "tra_centered_shape_only_intersection_voxels",
    "tra_centered_shape_only_dice",
]


def parse_frame_spec(text: str) -> list[int]:
    """Parse comma-separated frame numbers and inclusive ranges."""

    frames: list[int] = []
    for raw_chunk in text.split(","):
        chunk = raw_chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            raw_start, raw_end = chunk.split("-", 1)
            try:
                start = int(raw_start)
                end = int(raw_end)
            except ValueError as exc:
                raise EvaluationError(f"Invalid frame range: {chunk!r}") from exc
            if end < start:
                raise EvaluationError(f"Frame range ends before it starts: {chunk!r}")
            frames.extend(range(start, end + 1))
        else:
            try:
                frames.append(int(chunk))
            except ValueError as exc:
                raise EvaluationError(f"Invalid frame number: {chunk!r}") from exc
    frames = sorted(set(frames))
    if not frames:
        raise EvaluationError("The frame specification selected no frames.")
    if frames[0] < 0:
        raise EvaluationError("Frame numbers must be non-negative.")
    return frames


def prediction_path_for_frame(
    template: str,
    run_dir: Path,
    sequence: str,
    frame: int,
) -> Path:
    """Expand the prediction template with documented placeholders."""

    try:
        expanded = template.format(
            run_dir=str(run_dir),
            sequence=sequence,
            frame=frame,
            frame03=f"{frame:03d}",
        )
    except (KeyError, ValueError) as exc:
        raise EvaluationError(
            "Invalid --prediction-template. Supported fields are "
            "{run_dir}, {sequence}, {frame}, and {frame03}."
        ) from exc
    return Path(expanded)


def finite_float(value: object, *, field: str, source: Path, row_number: int) -> float:
    """Parse a finite numeric CSV field and preserve a useful error location."""

    try:
        result = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise EvaluationError(
            f"{source}: row {row_number} has invalid {field!r}: {value!r}"
        ) from exc
    if not math.isfinite(result):
        raise EvaluationError(
            f"{source}: row {row_number} has non-finite {field!r}: {value!r}"
        )
    return result


def read_predictions(path: Path) -> list[Prediction]:
    """Read and strictly validate one Cell Lumen frame CSV."""

    try:
        handle = path.open(newline="", encoding="utf-8-sig")
    except OSError as exc:
        raise EvaluationError(f"Cannot open prediction CSV {path}: {exc}") from exc

    predictions: list[Prediction] = []
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise EvaluationError(f"Prediction CSV has no header: {path}")
        missing = [name for name in REQUIRED_PREDICTION_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise EvaluationError(
                f"Prediction CSV {path} is missing required columns: {', '.join(missing)}. "
                f"Found: {', '.join(reader.fieldnames)}"
            )
        for row_number, row in enumerate(reader, start=2):
            if not any(str(value or "").strip() for value in row.values()):
                continue
            name = str(row["name"] or "").strip()
            if not name:
                raise EvaluationError(f"{path}: row {row_number} has an empty cell name.")
            radii = [
                finite_float(row[column], field=column, source=path, row_number=row_number)
                for column in ("majorRadius", "bRadius", "minorRadius")
            ]
            if any(radius <= 0.0 for radius in radii):
                raise EvaluationError(
                    f"{path}: row {row_number} has non-positive ellipsoid radii: {radii}"
                )
            predictions.append(
                Prediction(
                    name=name,
                    x=finite_float(row["x"], field="x", source=path, row_number=row_number),
                    y=finite_float(row["y"], field="y", source=path, row_number=row_number),
                    z_raw=finite_float(row["z"], field="z", source=path, row_number=row_number),
                    major_radius=radii[0],
                    b_radius=radii[1],
                    minor_radius=radii[2],
                )
            )
    return predictions


def find_column(fieldnames: Sequence[str], aliases: Sequence[str]) -> str | None:
    """Return the first exact, then case-insensitive, header alias."""

    for alias in aliases:
        if alias in fieldnames:
            return alias
    lower_to_original = {name.lower(): name for name in fieldnames}
    for alias in aliases:
        if alias.lower() in lower_to_original:
            return lower_to_original[alias.lower()]
    return None


def read_manual_shape_prior(
    path: Path,
) -> tuple[tuple[float, float, float], tuple[float, float, float], int]:
    """Read only radii from the manual CSV; its x/y/z fields are never accessed.

    Axis-specific medians preserve the fixed a->x, b->y, c->scaled-z convention
    used by Cell Lumen's zero-rotation CSV output.  Sorted-radius medians are
    retained as an orientation-insensitive auxiliary diagnostic.  Neither path
    reads manual centers or turns them into detector/matching information.
    """

    try:
        handle = path.open(newline="", encoding="utf-8-sig")
    except OSError as exc:
        raise EvaluationError(f"Cannot open manual shape CSV {path}: {exc}") from exc

    axis_rows: list[tuple[float, float, float]] = []
    sorted_rows: list[tuple[float, float, float]] = []
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise EvaluationError(f"Manual shape CSV has no header: {path}")
        a_column = find_column(
            reader.fieldnames,
            ("aRadius", "majorRadius", "radiusA", "radius", "r"),
        )
        b_column = find_column(
            reader.fieldnames,
            ("bRadius", "radiusB", "middleRadius", "intermediateRadius"),
        )
        c_column = find_column(
            reader.fieldnames,
            ("cRadius", "minorRadius", "radiusC", "zRadius"),
        )
        if not a_column or not b_column or not c_column:
            raise EvaluationError(
                f"Manual shape CSV {path} must provide a/major, b, and c/minor radius "
                f"columns. Found: {', '.join(reader.fieldnames)}"
            )
        for row_number, row in enumerate(reader, start=2):
            if not any(str(value or "").strip() for value in row.values()):
                continue
            axis_radii = tuple(
                finite_float(row[column], field=column, source=path, row_number=row_number)
                for column in (a_column, b_column, c_column)
            )
            if any(radius <= 0.0 for radius in axis_radii):
                raise EvaluationError(
                    f"{path}: row {row_number} has non-positive manual radii: "
                    f"{axis_radii}"
                )
            axis_rows.append(axis_radii)
            sorted_rows.append(tuple(sorted(axis_radii)))
    if not axis_rows:
        raise EvaluationError(f"Manual shape CSV contains no data rows: {path}")
    axis_prior = tuple(
        float(statistics.median(row[axis] for row in axis_rows)) for axis in range(3)
    )
    sorted_prior = tuple(
        float(statistics.median(row[rank] for row in sorted_rows)) for rank in range(3)
    )
    return axis_prior, sorted_prior, len(axis_rows)


def read_tiff_volume(path: Path) -> np.ndarray:
    """Read a 2-D/3-D label TIFF using tifffile, then Pillow as a fallback.

    CTC label files are commonly multi-page TIFFs.  Pillow's ImageSequence is
    intentionally used in the fallback so a missing tifffile installation does
    not silently reduce a 3-D stack to its first page.  No skimage dependency is
    needed by this evaluator.
    """

    errors: list[str] = []
    try:
        import tifffile  # type: ignore

        volume = np.asarray(tifffile.imread(path))
    except Exception as exc:  # ImportError and decoder failures both permit fallback.
        errors.append(f"tifffile: {exc}")
        try:
            from PIL import Image, ImageSequence  # type: ignore

            with Image.open(path) as image:
                pages = [np.asarray(page.copy()) for page in ImageSequence.Iterator(image)]
            if not pages:
                raise ValueError("the TIFF contains no pages")
            volume = pages[0] if len(pages) == 1 else np.stack(pages, axis=0)
        except Exception as pillow_exc:
            errors.append(f"Pillow: {pillow_exc}")
            raise EvaluationError(
                f"Cannot read label TIFF {path}. " + " | ".join(errors)
            ) from pillow_exc

    # Treat a 2-D label image as a one-slice z stack so all later coordinate
    # code has one explicit z/y/x convention.
    if volume.ndim == 2:
        volume = volume[np.newaxis, ...]
    if volume.ndim != 3:
        raise EvaluationError(
            f"Expected a 2-D or 3-D label TIFF at {path}, got shape {volume.shape}."
        )
    return volume


def gt_objects_from_tra(volume: np.ndarray, source: Path) -> list[GroundTruthObject]:
    """Compute one raw-voxel centroid per non-zero TRA label."""

    objects: list[GroundTruthObject] = []
    for raw_label in np.unique(volume):
        label = int(raw_label)
        if label == 0:
            continue
        coordinates = np.argwhere(volume == raw_label)
        if coordinates.size == 0:
            continue
        z_raw, y, x = coordinates.mean(axis=0)
        objects.append(
            GroundTruthObject(label=label, x=float(x), y=float(y), z_raw=float(z_raw))
        )
    objects.sort(key=lambda item: item.label)
    if not objects:
        raise EvaluationError(f"TRA TIFF contains no non-zero labels: {source}")
    return objects


def pair_error(
    gt_index: int,
    pred_index: int,
    gt: GroundTruthObject,
    pred: Prediction,
    z_scale: float,
) -> PairError:
    """Calculate signed prediction-minus-GT errors in the scaled metric."""

    dx = pred.x - gt.x
    dy = pred.y - gt.y
    dz_raw = pred.z_raw - gt.z_raw
    dz_scaled = dz_raw * z_scale
    return PairError(
        gt_index=gt_index,
        pred_index=pred_index,
        dx=dx,
        dy=dy,
        dz_raw=dz_raw,
        dz_scaled=dz_scaled,
        distance=math.sqrt(dx * dx + dy * dy + dz_scaled * dz_scaled),
    )


def match_objects(
    gt_objects: Sequence[GroundTruthObject],
    predictions: Sequence[Prediction],
    z_scale: float,
    gate: float,
) -> tuple[list[PairError], PairError | None]:
    """Greedily match shortest center pairs inside a strict scaled-distance gate.

    A549 sequence 02 has one TRA object per frame, so the sorted-pair algorithm
    is identical to an optimal assignment for the target data.  Retaining the
    one-to-one logic still makes accidental duplicate detections count as extra.
    The nearest pair is returned even if it lies outside the gate, so tightening
    miss/extra correctness never removes dx/dy/dz diagnostics on failed frames.
    """

    all_pairs = [
        pair_error(gi, pi, gt, pred, z_scale)
        for gi, gt in enumerate(gt_objects)
        for pi, pred in enumerate(predictions)
    ]
    all_pairs.sort(key=lambda item: item.distance)
    nearest = all_pairs[0] if all_pairs else None
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[PairError] = []
    for candidate in all_pairs:
        if candidate.distance > gate:
            break
        if candidate.gt_index in used_gt or candidate.pred_index in used_pred:
            continue
        used_gt.add(candidate.gt_index)
        used_pred.add(candidate.pred_index)
        matches.append(candidate)
    return matches, nearest


def ellipsoid_volume(radii: Iterable[float]) -> float:
    a, b, c = radii
    return (4.0 / 3.0) * math.pi * a * b * c


def shape_record(
    prediction: Prediction,
    prior_axes: tuple[float, float, float],
    prior_sorted: tuple[float, float, float],
) -> dict[str, object]:
    """Return fixed-axis primary errors plus sorted-rank auxiliary errors."""

    pred_axes = prediction.radii
    axis_relative = tuple(
        (predicted - prior) / prior
        for predicted, prior in zip(pred_axes, prior_axes)
    )
    axis_absolute_relative = tuple(abs(value) for value in axis_relative)
    pred_sorted = tuple(sorted(prediction.radii))
    sorted_relative = tuple(
        (predicted - prior) / prior
        for predicted, prior in zip(pred_sorted, prior_sorted)
    )
    sorted_absolute_relative = tuple(abs(value) for value in sorted_relative)
    prior_volume = ellipsoid_volume(prior_sorted)
    predicted_volume = ellipsoid_volume(pred_sorted)
    return {
        "pred_axes": pred_axes,
        "axis_relative": axis_relative,
        "axis_absolute_relative": axis_absolute_relative,
        "axis_mean_absolute_relative": statistics.fmean(axis_absolute_relative),
        "axis_max_absolute_relative": max(axis_absolute_relative),
        "pred_sorted": pred_sorted,
        "sorted_relative": sorted_relative,
        "sorted_absolute_relative": sorted_absolute_relative,
        "sorted_mean_absolute_relative": statistics.fmean(sorted_absolute_relative),
        "sorted_max_absolute_relative": max(sorted_absolute_relative),
        "prior_volume": prior_volume,
        "predicted_volume": predicted_volume,
        "volume_ratio": predicted_volume / prior_volume,
    }


def mean_rank(records: Sequence[dict[str, object]], key: str, rank: int) -> float | None:
    if not records:
        return None
    return statistics.fmean(float(record[key][rank]) for record in records)  # type: ignore[index]


def safe_ratio(numerator: int | float, denominator: int | float) -> float:
    """Return zero for an empty predicted/GT set instead of JSON NaN."""

    return float(numerator) / float(denominator) if denominator else 0.0


def overlap_metrics(predicted: np.ndarray, ground_truth: np.ndarray) -> dict[str, object]:
    """Return overlap counts and standard foreground metrics."""

    pred_count = int(np.count_nonzero(predicted))
    gt_count = int(np.count_nonzero(ground_truth))
    intersection = int(np.count_nonzero(predicted & ground_truth))
    union = pred_count + gt_count - intersection
    return {
        "pred_voxels": pred_count,
        "gt_voxels": gt_count,
        "intersection_voxels": intersection,
        "dice": safe_ratio(2 * intersection, pred_count + gt_count),
        "iou": safe_ratio(intersection, union),
        "precision": safe_ratio(intersection, pred_count),
        "recall": safe_ratio(intersection, gt_count),
    }


def add_ellipsoid(
    output: np.ndarray,
    prediction: Prediction,
    z_scale: float,
    center: tuple[float, float, float] | None = None,
) -> None:
    """Rasterize one axis-aligned ellipsoid into a z/y/x boolean array.

    ``majorRadius`` maps to x, ``bRadius`` to y, and ``minorRadius`` to the
    scaled-z axis, matching Cell Lumen's documented a/b/c convention.  The z
    center remains in raw slices, so slice offsets are multiplied by z_scale.
    """

    if center is None:
        cx, cy, cz_raw = prediction.x, prediction.y, prediction.z_raw
    else:
        cx, cy, cz_raw = center
    rx = prediction.major_radius
    ry = prediction.b_radius
    rz_scaled = prediction.minor_radius
    rz_raw = rz_scaled / z_scale
    nz, ny, nx = output.shape

    x0 = max(0, int(math.floor(cx - rx)))
    x1 = min(nx - 1, int(math.ceil(cx + rx)))
    y0 = max(0, int(math.floor(cy - ry)))
    y1 = min(ny - 1, int(math.ceil(cy + ry)))
    z0 = max(0, int(math.floor(cz_raw - rz_raw)))
    z1 = min(nz - 1, int(math.ceil(cz_raw + rz_raw)))
    if x0 > x1 or y0 > y1 or z0 > z1:
        return

    x_term = ((np.arange(x0, x1 + 1, dtype=np.float64) - cx) / rx) ** 2
    y_term = ((np.arange(y0, y1 + 1, dtype=np.float64) - cy) / ry) ** 2
    z_term = (
        (np.arange(z0, z1 + 1, dtype=np.float64) - cz_raw)
        * z_scale
        / rz_scaled
    ) ** 2
    local = (
        z_term[:, np.newaxis, np.newaxis]
        + y_term[np.newaxis, :, np.newaxis]
        + x_term[np.newaxis, np.newaxis, :]
    ) <= 1.0
    output[z0 : z1 + 1, y0 : y1 + 1, x0 : x1 + 1] |= local


def segmentation_metrics(
    seg_volume: np.ndarray,
    predictions: Sequence[Prediction],
    gt_objects: Sequence[GroundTruthObject],
    matches: Sequence[PairError],
    z_scale: float,
) -> dict[str, object]:
    """Measure full predictions and center-normalized matched shapes.

    The full mask includes every prediction, so an extra ellipsoid lowers
    precision.  The primary shape-only mask includes matched predictions only
    and moves each to the centroid of its corresponding SEG label without
    changing any radius.  It is compared only with those matched SEG labels, so
    center error, extras, and unrelated missed labels cannot contaminate the
    radius/axis-aligned-shape diagnostic.  A TRA-centered auxiliary metric is
    retained to quantify the effect of TRA-versus-SEG annotation-center offsets.
    """

    gt_mask = seg_volume != 0
    predicted_mask = np.zeros(seg_volume.shape, dtype=bool)
    for prediction in predictions:
        add_ellipsoid(predicted_mask, prediction, z_scale)
    metrics = overlap_metrics(predicted_mask, gt_mask)

    shape_only_mask = np.zeros(seg_volume.shape, dtype=bool)
    tra_centered_shape_only_mask = np.zeros(seg_volume.shape, dtype=bool)
    matched_seg_mask = np.zeros(seg_volume.shape, dtype=bool)
    matched_seg_labels = 0
    missing_seg_labels = 0
    for match in matches:
        prediction = predictions[match.pred_index]
        gt = gt_objects[match.gt_index]
        label_mask = seg_volume == gt.label
        coordinates = np.argwhere(label_mask)
        if coordinates.size == 0:
            # CTC normally reuses TRA label IDs in SEG.  Record violations
            # explicitly instead of silently centering against an unrelated mask.
            missing_seg_labels += 1
            continue
        seg_z_raw, seg_y, seg_x = coordinates.mean(axis=0)
        matched_seg_mask |= label_mask
        add_ellipsoid(
            shape_only_mask,
            prediction,
            z_scale,
            center=(float(seg_x), float(seg_y), float(seg_z_raw)),
        )
        add_ellipsoid(
            tra_centered_shape_only_mask,
            prediction,
            z_scale,
            center=(gt.x, gt.y, gt.z_raw),
        )
        matched_seg_labels += 1
    shape_overlap = overlap_metrics(shape_only_mask, matched_seg_mask)
    tra_centered_shape_overlap = overlap_metrics(
        tra_centered_shape_only_mask,
        matched_seg_mask,
    )
    metrics.update(
        {
            "shape_only_pred_voxels": shape_overlap["pred_voxels"],
            "shape_only_gt_voxels": shape_overlap["gt_voxels"],
            "shape_only_intersection_voxels": shape_overlap["intersection_voxels"],
            "shape_only_dice": (
                shape_overlap["dice"] if matched_seg_labels > 0 else None
            ),
            "shape_only_matched_seg_labels": matched_seg_labels,
            "shape_only_missing_seg_labels": missing_seg_labels,
            "tra_centered_shape_only_pred_voxels": tra_centered_shape_overlap[
                "pred_voxels"
            ],
            "tra_centered_shape_only_intersection_voxels": (
                tra_centered_shape_overlap["intersection_voxels"]
            ),
            "tra_centered_shape_only_dice": (
                tra_centered_shape_overlap["dice"] if matched_seg_labels > 0 else None
            ),
        }
    )
    return metrics


def mean_or_none(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def status_for_counts(miss: int, extra: int) -> str:
    if miss == 0 and extra == 0:
        return "EXACT"
    if miss and extra:
        return "MISS_EXTRA"
    return "MISS" if miss else "EXTRA"


def evaluate_frame(
    frame: int,
    prediction_path: Path,
    tra_path: Path,
    seg_path: Path | None,
    prior_axes: tuple[float, float, float],
    prior_sorted: tuple[float, float, float],
    z_scale: float,
    gate: float,
) -> FrameEvaluation:
    """Evaluate one frame and return both report and aggregate details."""

    tra_volume = read_tiff_volume(tra_path)
    gt_objects = gt_objects_from_tra(tra_volume, tra_path)
    prediction_exists = prediction_path.is_file()
    predictions = read_predictions(prediction_path) if prediction_exists else []
    matches, nearest = match_objects(gt_objects, predictions, z_scale, gate)
    matched_gt = {match.gt_index for match in matches}
    matched_pred = {match.pred_index for match in matches}
    miss = len(gt_objects) - len(matched_gt)
    extra = len(predictions) - len(matched_pred)

    records = [
        shape_record(predictions[match.pred_index], prior_axes, prior_sorted)
        for match in matches
    ]
    prior_volume = ellipsoid_volume(prior_axes)
    row: dict[str, object] = {
        "frame": frame,
        "status": status_for_counts(miss, extra),
        "prediction_csv": str(prediction_path),
        "prediction_csv_exists": int(prediction_exists),
        "detected": len(predictions),
        "gt": len(gt_objects),
        "matched": len(matches),
        "extra": extra,
        "miss": miss,
        "nearest_gt_label": gt_objects[nearest.gt_index].label if nearest else None,
        "nearest_pred_name": predictions[nearest.pred_index].name if nearest else None,
        "nearest_is_matched": int(nearest in matches) if nearest else None,
        "dx": nearest.dx if nearest else None,
        "dy": nearest.dy if nearest else None,
        "dz_raw": nearest.dz_raw if nearest else None,
        "dz_scaled": nearest.dz_scaled if nearest else None,
        "distance": nearest.distance if nearest else None,
        "matched_mean_distance": mean_or_none(error.distance for error in matches),
        "matched_max_distance": max((error.distance for error in matches), default=None),
        "prior_radius_a": prior_axes[0],
        "prior_radius_b": prior_axes[1],
        "prior_radius_c": prior_axes[2],
        "pred_radius_a": mean_rank(records, "pred_axes", 0),
        "pred_radius_b": mean_rank(records, "pred_axes", 1),
        "pred_radius_c": mean_rank(records, "pred_axes", 2),
        "radius_rel_error_a": mean_rank(records, "axis_relative", 0),
        "radius_rel_error_b": mean_rank(records, "axis_relative", 1),
        "radius_rel_error_c": mean_rank(records, "axis_relative", 2),
        "radius_abs_rel_error_a": mean_rank(
            records, "axis_absolute_relative", 0
        ),
        "radius_abs_rel_error_b": mean_rank(
            records, "axis_absolute_relative", 1
        ),
        "radius_abs_rel_error_c": mean_rank(
            records, "axis_absolute_relative", 2
        ),
        "axis_mean_abs_radius_rel_error": mean_or_none(
            float(record["axis_mean_absolute_relative"]) for record in records
        ),
        "axis_max_abs_radius_rel_error": max(
            (float(record["axis_max_absolute_relative"]) for record in records),
            default=None,
        ),
        "prior_radius_small": prior_sorted[0],
        "prior_radius_middle": prior_sorted[1],
        "prior_radius_large": prior_sorted[2],
        "pred_radius_small": mean_rank(records, "pred_sorted", 0),
        "pred_radius_middle": mean_rank(records, "pred_sorted", 1),
        "pred_radius_large": mean_rank(records, "pred_sorted", 2),
        "radius_rel_error_small": mean_rank(records, "sorted_relative", 0),
        "radius_rel_error_middle": mean_rank(records, "sorted_relative", 1),
        "radius_rel_error_large": mean_rank(records, "sorted_relative", 2),
        "radius_abs_rel_error_small": mean_rank(
            records, "sorted_absolute_relative", 0
        ),
        "radius_abs_rel_error_middle": mean_rank(
            records, "sorted_absolute_relative", 1
        ),
        "radius_abs_rel_error_large": mean_rank(
            records, "sorted_absolute_relative", 2
        ),
        "mean_abs_radius_rel_error": mean_or_none(
            float(record["sorted_mean_absolute_relative"]) for record in records
        ),
        "max_abs_radius_rel_error": max(
            (float(record["sorted_max_absolute_relative"]) for record in records),
            default=None,
        ),
        "prior_volume": prior_volume,
        "predicted_volume": mean_or_none(
            float(record["predicted_volume"]) for record in records
        ),
        "predicted_volume_ratio": mean_or_none(
            float(record["volume_ratio"]) for record in records
        ),
        "seg_available": 0,
    }

    seg_counts: dict[str, object] | None = None
    if seg_path is not None and seg_path.is_file():
        seg_volume = read_tiff_volume(seg_path)
        if seg_volume.shape != tra_volume.shape:
            raise EvaluationError(
                f"SEG/TRA shape mismatch at frame {frame:03d}: "
                f"SEG {seg_volume.shape}, TRA {tra_volume.shape}."
            )
        seg_counts = segmentation_metrics(
            seg_volume,
            predictions,
            gt_objects,
            matches,
            z_scale,
        )
        row.update(
            {
                "seg_available": 1,
                "seg_gt_voxels": seg_counts["gt_voxels"],
                "seg_pred_voxels": seg_counts["pred_voxels"],
                "seg_intersection_voxels": seg_counts["intersection_voxels"],
                "seg_dice": seg_counts["dice"],
                "seg_iou": seg_counts["iou"],
                "seg_precision": seg_counts["precision"],
                "seg_recall": seg_counts["recall"],
                "shape_only_pred_voxels": seg_counts["shape_only_pred_voxels"],
                "shape_only_gt_voxels": seg_counts["shape_only_gt_voxels"],
                "shape_only_intersection_voxels": seg_counts[
                    "shape_only_intersection_voxels"
                ],
                "shape_only_dice": seg_counts["shape_only_dice"],
                "shape_only_matched_seg_labels": seg_counts[
                    "shape_only_matched_seg_labels"
                ],
                "shape_only_missing_seg_labels": seg_counts[
                    "shape_only_missing_seg_labels"
                ],
                "tra_centered_shape_only_pred_voxels": seg_counts[
                    "tra_centered_shape_only_pred_voxels"
                ],
                "tra_centered_shape_only_intersection_voxels": seg_counts[
                    "tra_centered_shape_only_intersection_voxels"
                ],
                "tra_centered_shape_only_dice": seg_counts[
                    "tra_centered_shape_only_dice"
                ],
            }
        )

    return FrameEvaluation(
        row=row,
        matched_errors=matches,
        shape_records=records,
        seg_counts=seg_counts,
    )


def display_float(value: object, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def print_frame_report(result: FrameEvaluation) -> None:
    """Print the requested compact real-time-readable frame report."""

    row = result.row
    nearest = (
        f"dx={display_float(row.get('dx'))} dy={display_float(row.get('dy'))} "
        f"dz_raw={display_float(row.get('dz_raw'))} "
        f"dz_scaled={display_float(row.get('dz_scaled'))} "
        f"distance={display_float(row.get('distance'))}"
    )
    shape = (
        f"shape_axis_abs_rel={display_float(row.get('axis_mean_abs_radius_rel_error'))} "
        f"shape_sorted_abs_rel={display_float(row.get('mean_abs_radius_rel_error'))} "
        f"volume_ratio={display_float(row.get('predicted_volume_ratio'))}"
    )
    seg = ""
    if row.get("seg_available"):
        seg = (
            f" SEG_dice={display_float(row.get('seg_dice'))}"
            f" shape_only_dice={display_float(row.get('shape_only_dice'))}"
        )
    csv_note = "" if row["prediction_csv_exists"] else " missing_csv=1"
    print(
        f"f{int(row['frame']):03d} {row['status']} "
        f"detected={row['detected']} GT={row['gt']} matched={row['matched']} "
        f"extra={row['extra']} miss={row['miss']} {nearest} {shape}{seg}{csv_note}",
        flush=True,
    )


def json_mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def build_summary(
    args: argparse.Namespace,
    frames: Sequence[int],
    results: Sequence[FrameEvaluation],
    prior_axes: tuple[float, float, float],
    prior_sorted: tuple[float, float, float],
    manual_rows: int,
    output_dir: Path,
    tra_dir: Path,
    seg_dir: Path | None,
) -> dict[str, object]:
    """Build a strict-JSON aggregate without NaN/Infinity sentinels."""

    rows = [result.row for result in results]
    total_gt = sum(int(row["gt"]) for row in rows)
    total_detected = sum(int(row["detected"]) for row in rows)
    total_matched = sum(int(row["matched"]) for row in rows)
    total_extra = sum(int(row["extra"]) for row in rows)
    total_miss = sum(int(row["miss"]) for row in rows)
    detection_precision = safe_ratio(total_matched, total_matched + total_extra)
    detection_recall = safe_ratio(total_matched, total_matched + total_miss)
    detection_f1 = safe_ratio(
        2.0 * detection_precision * detection_recall,
        detection_precision + detection_recall,
    )

    matched_errors = [
        error for result in results for error in result.matched_errors
    ]
    shape_records = [
        record for result in results for record in result.shape_records
    ]
    seg_results = [result for result in results if result.seg_counts is not None]
    seg_counts = [result.seg_counts for result in seg_results]
    assert all(counts is not None for counts in seg_counts)

    gt_voxels = sum(int(counts["gt_voxels"]) for counts in seg_counts if counts)
    pred_voxels = sum(int(counts["pred_voxels"]) for counts in seg_counts if counts)
    intersection = sum(
        int(counts["intersection_voxels"]) for counts in seg_counts if counts
    )
    union = gt_voxels + pred_voxels - intersection

    shape_only_valid = [
        counts
        for counts in seg_counts
        if counts and counts.get("shape_only_dice") is not None
    ]
    tra_centered_shape_only_valid = [
        counts
        for counts in seg_counts
        if counts and counts.get("tra_centered_shape_only_dice") is not None
    ]
    shape_only_gt_voxels = sum(
        int(counts["shape_only_gt_voxels"]) for counts in shape_only_valid
    )
    shape_only_pred_voxels = sum(
        int(counts["shape_only_pred_voxels"]) for counts in shape_only_valid
    )
    shape_only_intersection = sum(
        int(counts["shape_only_intersection_voxels"])
        for counts in shape_only_valid
    )
    tra_centered_shape_only_pred_voxels = sum(
        int(counts["tra_centered_shape_only_pred_voxels"])
        for counts in tra_centered_shape_only_valid
    )
    tra_centered_shape_only_intersection = sum(
        int(counts["tra_centered_shape_only_intersection_voxels"])
        for counts in tra_centered_shape_only_valid
    )
    summary: dict[str, object] = {
        "schema": "a549-cell-lumen-evaluation-v2",
        "inputs": {
            "run_dir": str(Path(args.run_dir).resolve()),
            "sequence": args.sequence,
            "prediction_template": args.prediction_template,
            "tra_dir": str(tra_dir),
            "seg_dir": str(seg_dir) if seg_dir is not None else None,
            "manual_shape_csv": str(Path(args.manual_csv).resolve()),
            "manual_centers_used": False,
        },
        "configuration": {
            "frames": list(frames),
            "z_scale": args.z_scale,
            "match_gate_scaled_units": args.match_gate,
            "match_gate_policy": (
                "one-to-one pairs beyond the gate remain unmatched; nearest-pair "
                "diagnostics are still reported"
            ),
            "exact_status_definition": "zero gated misses and zero gated extras",
            "segmentation_enabled": not args.skip_seg,
            "center_error_sign": "prediction minus GT",
            "coordinate_metric": "sqrt(dx^2 + dy^2 + (dz_raw*z_scale)^2)",
            "segmentation_shape": (
                "axis-aligned; majorRadius=x, bRadius=y, minorRadius=scaled-z"
            ),
            "shape_only_definition": (
                "matched prediction radii rasterized at the corresponding SEG-label "
                "centroid and compared only with matched SEG labels"
            ),
            "tra_centered_shape_only_definition": (
                "auxiliary matched prediction radii rasterized at the TRA centroid"
            ),
        },
        "outputs": {
            "frame_metrics_csv": str(output_dir / "frame_metrics.csv"),
            "summary_json": str(output_dir / "summary.json"),
        },
        "detection": {
            "frames_evaluated": len(results),
            "frames_with_prediction_csv": sum(
                int(row["prediction_csv_exists"]) for row in rows
            ),
            "frames_missing_prediction_csv": [
                int(row["frame"]) for row in rows if not row["prediction_csv_exists"]
            ],
            "frames_exact": sum(row["status"] == "EXACT" for row in rows),
            "total_detected": total_detected,
            "total_gt": total_gt,
            "matched": total_matched,
            "extra": total_extra,
            "miss": total_miss,
            "precision": detection_precision,
            "recall": detection_recall,
            "f1": detection_f1,
        },
        "center_error_matched": {
            "count": len(matched_errors),
            "mean_dx": json_mean(error.dx for error in matched_errors),
            "mean_dy": json_mean(error.dy for error in matched_errors),
            "mean_dz_raw": json_mean(error.dz_raw for error in matched_errors),
            "mean_dz_scaled": json_mean(error.dz_scaled for error in matched_errors),
            "mean_abs_dx": json_mean(abs(error.dx) for error in matched_errors),
            "mean_abs_dy": json_mean(abs(error.dy) for error in matched_errors),
            "mean_abs_dz_raw": json_mean(abs(error.dz_raw) for error in matched_errors),
            "mean_abs_dz_scaled": json_mean(
                abs(error.dz_scaled) for error in matched_errors
            ),
            "mean_distance": json_mean(error.distance for error in matched_errors),
            "max_distance": max(
                (error.distance for error in matched_errors), default=None
            ),
        },
        "shape_prior": {
            "manual_rows": manual_rows,
            "axis_convention": "a=x, b=y, c=scaled-z; zero rotation",
            "aggregation_if_multiple_rows": (
                "per-axis medians for primary metrics; median of each sorted rank "
                "for auxiliary metrics"
            ),
            "axis_radii": list(prior_axes),
            "sorted_radii": list(prior_sorted),
            "volume": ellipsoid_volume(prior_axes),
        },
        "shape_axis_matched": {
            "count": len(shape_records),
            "mean_predicted_axis_radii": [
                mean_rank(shape_records, "pred_axes", axis) for axis in range(3)
            ],
            "mean_signed_relative_error": [
                mean_rank(shape_records, "axis_relative", axis) for axis in range(3)
            ],
            "mean_absolute_relative_error_by_axis": [
                mean_rank(shape_records, "axis_absolute_relative", axis)
                for axis in range(3)
            ],
            "mean_absolute_relative_error": json_mean(
                float(record["axis_mean_absolute_relative"])
                for record in shape_records
            ),
            "max_absolute_relative_error": max(
                (
                    float(record["axis_max_absolute_relative"])
                    for record in shape_records
                ),
                default=None,
            ),
            "mean_predicted_volume": json_mean(
                float(record["predicted_volume"]) for record in shape_records
            ),
            "mean_predicted_volume_ratio": json_mean(
                float(record["volume_ratio"]) for record in shape_records
            ),
        },
        "shape_sorted_rank_auxiliary": {
            "count": len(shape_records),
            "mean_predicted_sorted_radii": [
                mean_rank(shape_records, "pred_sorted", rank) for rank in range(3)
            ],
            "mean_signed_relative_error": [
                mean_rank(shape_records, "sorted_relative", rank) for rank in range(3)
            ],
            "mean_absolute_relative_error_by_rank": [
                mean_rank(shape_records, "sorted_absolute_relative", rank)
                for rank in range(3)
            ],
            "mean_absolute_relative_error": json_mean(
                float(record["sorted_mean_absolute_relative"])
                for record in shape_records
            ),
            "max_absolute_relative_error": max(
                (
                    float(record["sorted_max_absolute_relative"])
                    for record in shape_records
                ),
                default=None,
            ),
            "mean_predicted_volume": json_mean(
                float(record["predicted_volume"]) for record in shape_records
            ),
            "mean_predicted_volume_ratio": json_mean(
                float(record["volume_ratio"]) for record in shape_records
            ),
        },
        "segmentation": {
            "available_frames": len(seg_results),
            "frames": [int(result.row["frame"]) for result in seg_results],
            "micro": {
                "gt_voxels": gt_voxels,
                "pred_voxels": pred_voxels,
                "intersection_voxels": intersection,
                "dice": safe_ratio(2 * intersection, gt_voxels + pred_voxels),
                "iou": safe_ratio(intersection, union),
                "precision": safe_ratio(intersection, pred_voxels),
                "recall": safe_ratio(intersection, gt_voxels),
            },
            "macro": {
                "dice": json_mean(float(counts["dice"]) for counts in seg_counts if counts),
                "iou": json_mean(float(counts["iou"]) for counts in seg_counts if counts),
                "precision": json_mean(
                    float(counts["precision"]) for counts in seg_counts if counts
                ),
                "recall": json_mean(
                    float(counts["recall"]) for counts in seg_counts if counts
                ),
                "shape_only_dice": json_mean(
                    float(counts["shape_only_dice"]) for counts in shape_only_valid
                ),
                "shape_only_frames": len(shape_only_valid),
                "tra_centered_shape_only_dice": json_mean(
                    float(counts["tra_centered_shape_only_dice"])
                    for counts in tra_centered_shape_only_valid
                ),
            },
            "shape_only_seg_centered": {
                "frames": len(shape_only_valid),
                "matched_seg_labels": sum(
                    int(counts["shape_only_matched_seg_labels"])
                    for counts in seg_counts
                    if counts
                ),
                "missing_seg_labels": sum(
                    int(counts["shape_only_missing_seg_labels"])
                    for counts in seg_counts
                    if counts
                ),
                "micro": {
                    "gt_voxels": shape_only_gt_voxels,
                    "pred_voxels": shape_only_pred_voxels,
                    "intersection_voxels": shape_only_intersection,
                    "dice": safe_ratio(
                        2 * shape_only_intersection,
                        shape_only_gt_voxels + shape_only_pred_voxels,
                    ),
                },
                "macro_dice": json_mean(
                    float(counts["shape_only_dice"]) for counts in shape_only_valid
                ),
            },
            "shape_only_tra_centered_auxiliary": {
                "frames": len(tra_centered_shape_only_valid),
                "micro": {
                    "gt_voxels": shape_only_gt_voxels,
                    "pred_voxels": tra_centered_shape_only_pred_voxels,
                    "intersection_voxels": tra_centered_shape_only_intersection,
                    "dice": safe_ratio(
                        2 * tra_centered_shape_only_intersection,
                        shape_only_gt_voxels
                        + tra_centered_shape_only_pred_voxels,
                    ),
                },
                "macro_dice": json_mean(
                    float(counts["tra_centered_shape_only_dice"])
                    for counts in tra_centered_shape_only_valid
                ),
            },
        },
    }
    return summary


def write_frame_csv(path: Path, results: Sequence[FrameEvaluation]) -> None:
    """Atomically replace the per-frame report."""

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FRAME_FIELDS, extrasaction="raise")
        writer.writeheader()
        for result in results:
            writer.writerow(result.row)
    temporary.replace(path)


def write_summary_json(path: Path, summary: dict[str, object]) -> None:
    """Atomically write strict JSON; allow_nan=False catches metric bugs."""

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate A549 Cell Lumen frame CSVs against 30-frame CTC TRA labels "
            "and optional sparse SEG labels."
        )
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Run root containing seq02/frameNNN.csv.",
    )
    parser.add_argument("--sequence", default="seq02")
    parser.add_argument("--frames", default="0-29", help="Example: 0-29 or 0,14,29")
    parser.add_argument(
        "--prediction-template",
        default=DEFAULT_PREDICTION_TEMPLATE,
        help=(
            "CSV path template. Fields: {run_dir}, {sequence}, {frame}, {frame03}."
        ),
    )
    parser.add_argument(
        "--gt-dir",
        default=str(DEFAULT_GT_DIR),
        help="CTC 02_GT directory containing TRA and optionally SEG.",
    )
    parser.add_argument(
        "--manual-csv",
        default=str(DEFAULT_MANUAL_CSV),
        help="Manual ellipsoid CSV used only as a radius/volume shape prior.",
    )
    parser.add_argument(
        "--z-scale",
        type=float,
        default=7.0,
        help="Scale applied to raw z coordinate differences (default: 7).",
    )
    parser.add_argument(
        "--match-gate",
        type=float,
        default=23.0,
        help=(
            "Strict one-to-one center-distance gate in scaled units (default: 23). "
            "Nearest-pair diagnostics remain available outside the gate."
        ),
    )
    parser.add_argument(
        "--skip-seg",
        action="store_true",
        help="Skip optional SEG overlap evaluation even if GT/SEG exists.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Report directory (default: RUN_DIR).",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser().resolve()
    gt_dir = Path(args.gt_dir).expanduser().resolve()
    tra_dir = gt_dir / "TRA"
    seg_dir = None if args.skip_seg else gt_dir / "SEG"
    manual_csv = Path(args.manual_csv).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else run_dir
    )
    if not run_dir.is_dir():
        raise EvaluationError(f"Run directory does not exist: {run_dir}")
    if not tra_dir.is_dir():
        raise EvaluationError(f"TRA directory does not exist: {tra_dir}")
    if args.z_scale <= 0.0 or not math.isfinite(args.z_scale):
        raise EvaluationError("--z-scale must be a positive finite number.")
    if args.match_gate <= 0.0 or not math.isfinite(args.match_gate):
        raise EvaluationError("--match-gate must be a positive finite number.")

    frames = parse_frame_spec(args.frames)
    prior_axes, prior_sorted, manual_rows = read_manual_shape_prior(manual_csv)
    prediction_paths = [
        prediction_path_for_frame(
            args.prediction_template,
            run_dir,
            args.sequence,
            frame,
        )
        for frame in frames
    ]
    if not any(path.is_file() for path in prediction_paths):
        example = prediction_paths[0]
        raise EvaluationError(
            "No prediction CSV was found for the selected frames. "
            f"First expected path: {example}"
        )

    results: list[FrameEvaluation] = []
    for frame, prediction_path in zip(frames, prediction_paths):
        tra_path = tra_dir / f"man_track{frame:03d}.tif"
        if not tra_path.is_file():
            raise EvaluationError(f"Missing TRA ground truth for frame {frame:03d}: {tra_path}")
        seg_path = seg_dir / f"man_seg{frame:03d}.tif" if seg_dir is not None else None
        result = evaluate_frame(
            frame=frame,
            prediction_path=prediction_path,
            tra_path=tra_path,
            seg_path=seg_path,
            prior_axes=prior_axes,
            prior_sorted=prior_sorted,
            z_scale=args.z_scale,
            gate=args.match_gate,
        )
        results.append(result)
        print_frame_report(result)

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        frame_csv = output_dir / "frame_metrics.csv"
        summary_path = output_dir / "summary.json"
        write_frame_csv(frame_csv, results)
        summary = build_summary(
            args=args,
            frames=frames,
            results=results,
            prior_axes=prior_axes,
            prior_sorted=prior_sorted,
            manual_rows=manual_rows,
            output_dir=output_dir,
            tra_dir=tra_dir,
            seg_dir=seg_dir,
        )
        write_summary_json(summary_path, summary)
    except OSError as exc:
        raise EvaluationError(f"Cannot write evaluation reports in {output_dir}: {exc}") from exc

    detection = summary["detection"]
    segmentation = summary["segmentation"]
    assert isinstance(detection, dict) and isinstance(segmentation, dict)
    print(
        "SUMMARY "
        f"matched={detection['matched']} extra={detection['extra']} miss={detection['miss']} "
        f"exact_frames={detection['frames_exact']}/{detection['frames_evaluated']} "
        f"SEG_frames={segmentation['available_frames']}"
    )
    print(f"WROTE {frame_csv}")
    print(f"WROTE {summary_path}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except EvaluationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
