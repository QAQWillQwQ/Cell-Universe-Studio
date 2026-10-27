"""Fit smooth, closed glass geometry without changing the original artwork.

Thresholded alpha boundaries contain alternating horizontal and diagonal pixel
steps. Passing those steps to a refractive material creates hundreds of abrupt
surface normals. Periodic cubic splines remove that quantization; locally
weighted fitting retains the real pen tips, counters and narrow strokes.
SciPy/OpenCV are build tools only. Runtime consumes the bundled Bezier JSON.
"""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
from scipy.interpolate import BSpline, splprep
from scipy.spatial import cKDTree


def signed_area(points):
    points = np.asarray(points, dtype=float)
    following = np.roll(points, -1, axis=0)
    return float(np.sum(points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]) / 2)


def trace_contours(binary):
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        raise ValueError("The wordmark mask is empty")
    depths = []
    for index in range(len(contours)):
        depth, parent = 0, int(hierarchy[0, index, 3])
        while parent >= 0:
            depth += 1
            parent = int(hierarchy[0, parent, 3])
        depths.append(depth)
    return [contour.reshape(-1, 2).astype(float) for contour in contours], depths


def sample_curves(segments, step=.4):
    """Flatten for compatibility and geometry checks, never for native glass."""
    pieces = []
    for segment in np.asarray(segments, dtype=float):
        length_bound = np.linalg.norm(np.diff(segment, axis=0), axis=1).sum()
        count = max(3, int(np.ceil(length_bound / step)))
        t = np.linspace(0., 1., count, endpoint=False)[:, None]
        pieces.append((1-t)**3 * segment[0] + 3*(1-t)**2*t * segment[1]
                      + 3*(1-t)*t**2 * segment[2] + t**3 * segment[3])
    return np.concatenate(pieces)


def fit_closed_curve(points, *, smoothing=.55, max_deviation=1.5):
    """Return periodic cubics with a measured bound on boundary displacement.

    The smoothing budget alone only limits average error. Increasing weights
    where the curve moves too far protects a sharp pen tip from being rounded
    away to satisfy that average. No contour or small hole is discarded.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < 4 or not np.isfinite(points).all() or abs(signed_area(points)) < 1e-8:
        raise ValueError("A closed wordmark contour needs at least four finite, non-collinear points")
    closed = np.concatenate([points, points[:1]])
    distances = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    if np.any(distances <= 0):
        raise ValueError("Duplicate consecutive contour points")
    parameters = np.concatenate([[0.], np.cumsum(distances)])
    parameters /= parameters[-1]
    source_tree = cKDTree(points)
    for attempt in range(5):
        weights = np.ones(len(closed))
        budget = len(closed) * (smoothing * .65**attempt)**2
        for _ in range(8):
            tck, _ = splprep(closed.T, u=parameters, w=weights, s=budget, k=3, per=True)
            spline = BSpline(tck[0], np.asarray(tck[1]).T, 3)
            residual = np.linalg.norm(spline(parameters) - closed, axis=1)
            if residual.max() <= 1.1:
                break
            weights *= np.maximum(1., residual / .95)
        derivative = spline.derivative()
        knots = np.unique(tck[0][3:-3])
        segments = []
        for start, end in zip(knots[:-1], knots[1:]):
            a, b = spline(start), spline(end)
            interval = (end - start) / 3
            segments.append([a, a + derivative(start)*interval,
                             b - derivative(end)*interval, b])
        segments = np.round(np.asarray(segments), 6)
        segments[-1, -1] = segments[0, 0]
        samples = sample_curves(segments)
        error = max(float(source_tree.query(samples)[0].max()),
                    float(cKDTree(samples).query(points)[0].max()))
        if error <= max_deviation:
            return segments.tolist(), error
    raise ValueError(f"Cannot preserve a wordmark boundary within {max_deviation} pixels")


def make_row(binary):
    contours, depths = trace_contours(binary)
    # SwiftUI uses nonzero winding. Outer contours and their holes must have
    # opposite directions; a filled island inside a hole becomes positive.
    contours = [points if (signed_area(points) > 0) == (depth % 2 == 0) else points[::-1]
                for points, depth in zip(contours, depths)]
    for smoothing in (.55, .3, .15):
        fits = [fit_closed_curve(points, smoothing=smoothing) for points in contours]
        curves = [fit[0] for fit in fits]
        sampled = [sample_curves(curve) for curve in curves]
        rasterized = np.zeros_like(binary)
        cv2.fillPoly(rasterized, [np.round(points).astype('int32').reshape(-1, 1, 2)
                                 for points in sampled], 1)
        _, actual_depths = trace_contours(rasterized)
        if sorted(actual_depths) == sorted(depths):
            break
    else:
        raise ValueError("Smooth geometry changed a letter counter or disconnected a stroke")
    # The fallback also gets smooth geometry, approximated only after fitting.
    # Native glass receives the exact cubics and never uses this polygon data.
    outlines = [cv2.approxPolyDP(points.astype('float32').reshape(-1, 1, 2), .3, True)
                .reshape(-1, 2).round(4).tolist() for points in sampled]
    x, y, w, h = cv2.boundingRect(binary)
    intersection = np.logical_and(binary, rasterized).sum()
    union = np.logical_or(binary, rasterized).sum()
    return {"bounds": [x, y, w, h], "contours": outlines, "curves": curves,
            "contour_depths": depths,
            "quality": {"max_boundary_deviation_px": max(fit[1] for fit in fits),
                        "raster_iou": float(intersection / union),
                        "components": sum(depth % 2 == 0 for depth in depths),
                        "holes": sum(depth % 2 for depth in depths),
                        "cubic_segments": sum(map(len, curves)),
                        "source_vertices": sum(map(len, contours))}}


def main():
    root = Path(__file__).resolve().parents[1] / "src/celluniverse_napari_app/resources"
    source = root / "startup_clear"
    output = root / "startup_growing"
    output.mkdir(exist_ok=True)
    rows = []
    hashes = {}
    for index in range(2):
        path = source / f"row_{index}_alpha.png"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (941, 1672):
            raise ValueError(f"Unexpected glyph mask: {path}")
        binary = (mask >= 128).astype("uint8")
        rows.append(make_row(binary))
    document = {"schema": 2, "size": [1672, 941], "rows": rows,
                "fill_rule": "nonzero", "source_sha256": hashes,
                "curve_format": "Each closed contour has cubic segments [start, control1, control2, end].",
                "note": "Periodic cubic Bezier geometry only; native SwiftUI draws the glass material."}
    path = output / "glyph_paths.json"
    path.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    print(f"Wrote {path.name}: {sum(row['quality']['cubic_segments'] for row in rows)} cubic segments")
    for index, row in enumerate(rows):
        print(f"Row {index}: {json.dumps(row['quality'], sort_keys=True)}")


if __name__ == "__main__":
    main()
