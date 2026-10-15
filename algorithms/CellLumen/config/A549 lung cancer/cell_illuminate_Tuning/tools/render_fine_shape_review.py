#!/usr/bin/env python3
"""Render human review panels for A549 body and fine shape masks.

This diagnostic never changes Cell Lumen detections. It creates maximum
intensity projections with explicit colors for the automatic ellipsoid body,
accepted exterior structure, and rejected bright candidates so shape tuning
can be judged visually when no complete protrusion ground truth exists.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def read_tiff_stack(path: Path) -> np.ndarray:
    ok, pages = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
    if not ok or not pages:
        raise RuntimeError(f"Could not read TIFF stack: {path}")
    return np.stack(pages)


def read_single_cell(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly one cell in {path}, found {len(rows)}")
    return {key: float(value) for key, value in rows[0].items()
            if key not in {"file", "name"}}


def ellipsoid_mask(shape: tuple[int, int, int], cell: dict[str, float], z_scale: float) -> np.ndarray:
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    dz = (zz - cell["z"]) * z_scale
    distance = (
        ((xx - cell["x"]) / cell["majorRadius"]) ** 2
        + ((yy - cell["y"]) / cell["bRadius"]) ** 2
        + (dz / cell["minorRadius"]) ** 2
    )
    return distance <= 1.0


def normalize_projection(volume: np.ndarray) -> np.ndarray:
    projection = np.max(volume.astype(np.float32), axis=0)
    return normalize_image(projection)


def normalize_image(projection: np.ndarray) -> np.ndarray:
    low, high = np.percentile(projection, [1.0, 99.7])
    scaled = np.clip((projection - low) / max(high - low, 1.0e-6), 0.0, 1.0)
    gray = np.round(scaled * 255.0).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)


def contour_projection(mask: np.ndarray) -> np.ndarray:
    projected = np.max(mask.astype(np.uint8), axis=0)
    return contour_image(projected)


def contour_image(projected: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(projected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    result = np.zeros_like(projected)
    cv2.drawContours(result, contours, -1, 255, 1, cv2.LINE_AA)
    return result


def overlay(base: np.ndarray,
            body: np.ndarray,
            accepted: np.ndarray,
            rejected: np.ndarray | None = None) -> np.ndarray:
    image = base.copy()
    body_contour = contour_projection(body)
    accepted_contour = contour_projection(accepted)
    image[body_contour > 0] = (0, 255, 0)
    image[accepted_contour > 0] = (0, 165, 255)
    if rejected is not None:
        rejected_contour = contour_projection(rejected)
        image[rejected_contour > 0] = (255, 80, 80)
    return image


def add_title(image: np.ndarray, title: str) -> np.ndarray:
    bar = np.full((38, image.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(bar, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.64, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def orthogonal_pair(raw: np.ndarray,
                    body: np.ndarray,
                    accepted: np.ndarray,
                    rejected: np.ndarray | None,
                    axis: int,
                    title: str,
                    z_scale: float) -> np.ndarray:
    raw_projection = np.max(raw.astype(np.float32), axis=axis)
    body_projection = np.max(body.astype(np.uint8), axis=axis)
    accepted_projection = np.max(accepted.astype(np.uint8), axis=axis)
    rejected_projection = (np.max(rejected.astype(np.uint8), axis=axis)
                           if rejected is not None else None)
    if axis in (1, 2):
        scaled_height = max(1, int(round(raw_projection.shape[0] * z_scale)))
        # Scale the sampled Z grid before drawing contours. Scaling a contour
        # that was already one voxel wide would turn it into a misleading
        # seven screen pixel band for A549 even though the mask itself had not
        # become thicker.
        raw_projection = cv2.resize(
            raw_projection, (raw_projection.shape[1], scaled_height),
            interpolation=cv2.INTER_LINEAR)
        body_projection = cv2.resize(
            body_projection, (body_projection.shape[1], scaled_height),
            interpolation=cv2.INTER_NEAREST)
        accepted_projection = cv2.resize(
            accepted_projection, (accepted_projection.shape[1], scaled_height),
            interpolation=cv2.INTER_NEAREST)
        if rejected_projection is not None:
            rejected_projection = cv2.resize(
                rejected_projection, (rejected_projection.shape[1], scaled_height),
                interpolation=cv2.INTER_NEAREST)
    base = normalize_image(raw_projection)
    marked = base.copy()
    marked[contour_image(body_projection) > 0] = (0, 255, 0)
    marked[contour_image(accepted_projection) > 0] = (0, 165, 255)
    if rejected_projection is not None:
        marked[contour_image(rejected_projection) > 0] = (255, 80, 80)
    return np.hstack([add_title(base, f"{title} raw"),
                      add_title(marked, f"{title} marked")])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cell-csv", type=Path, required=True)
    parser.add_argument("--accepted-mask", type=Path, required=True)
    parser.add_argument("--rejected-mask", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orthogonal-output", type=Path)
    parser.add_argument("--z-scale", type=float, default=7.0)
    args = parser.parse_args()

    raw = read_tiff_stack(args.raw)
    accepted = read_tiff_stack(args.accepted_mask) > 0
    rejected = read_tiff_stack(args.rejected_mask) > 0 if args.rejected_mask else None
    if accepted.shape != raw.shape or (rejected is not None and rejected.shape != raw.shape):
        raise RuntimeError("Raw and mask stack shapes do not match")
    body = ellipsoid_mask(raw.shape, read_single_cell(args.cell_csv), args.z_scale)
    base = normalize_projection(raw)

    raw_panel = add_title(base, "Raw maximum intensity projection")
    body_panel = add_title(overlay(base, body, np.zeros_like(body)),
                           "Automatic body outline")
    mask_panel = add_title(overlay(base, body, accepted, rejected),
                           "Green body, orange candidate, blue rejected")
    union_panel = add_title(overlay(base, body | accepted, np.zeros_like(body)),
                            "Body plus candidate outer contour")
    panel = np.hstack([raw_panel, body_panel, mask_panel, union_panel])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), panel):
        raise RuntimeError(f"Could not write review image: {args.output}")

    if args.orthogonal_output:
        xy = orthogonal_pair(raw, body, accepted, rejected, 0, "XY MIP", args.z_scale)
        xz = orthogonal_pair(raw, body, accepted, rejected, 1, "XZ MIP", args.z_scale)
        yz = orthogonal_pair(raw, body, accepted, rejected, 2, "YZ MIP", args.z_scale)
        width = max(xy.shape[1], xz.shape[1], yz.shape[1])
        rows = []
        for row in (xy, xz, yz):
            if row.shape[1] < width:
                row = cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1],
                                         cv2.BORDER_CONSTANT, value=(24, 24, 24))
            rows.append(row)
        orthogonal = np.vstack(rows)
        args.orthogonal_output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.orthogonal_output), orthogonal):
            raise RuntimeError(f"Could not write orthogonal review: {args.orthogonal_output}")


if __name__ == "__main__":
    main()
