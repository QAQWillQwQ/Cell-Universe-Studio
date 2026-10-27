"""Check smooth glass geometry, including the real bundled handwriting."""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "src/celluniverse_napari_app/resources"
spec = importlib.util.spec_from_file_location("startup_glyph_generator", ROOT / "scripts/prepare_startup_glyph_paths.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def rasterize(row, size, polygons=None):
    path = QtGui.QPainterPath()
    path.setFillRule(QtCore.Qt.WindingFill)
    if polygons is None:
        for contour in row["curves"]:
            path.moveTo(*contour[0][0])
            for start, first, second, end in contour:
                path.cubicTo(*first, *second, *end)
            path.closeSubpath()
    else:
        for contour in polygons:
            path.moveTo(*contour[0])
            for point in contour[1:]:
                path.lineTo(*point)
            path.closeSubpath()
    image = QtGui.QImage(*size, QtGui.QImage.Format_Grayscale8)
    image.fill(0)
    painter = QtGui.QPainter(image)
    painter.setPen(QtCore.Qt.NoPen)
    painter.setBrush(QtGui.QColor("white"))
    painter.drawPath(path)
    painter.end()
    pixels = image.bits()
    pixels.setsize(image.byteCount())
    return (np.frombuffer(pixels, dtype=np.uint8).reshape(size[1], image.bytesPerLine())[:, :size[0]] > 127).astype('uint8')


def topology(mask):
    _, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    depths = []
    for index in range(len(hierarchy[0])):
        depth, parent = 0, int(hierarchy[0, index, 3])
        while parent >= 0:
            depth += 1
            parent = int(hierarchy[0, parent, 3])
        depths.append(depth)
    return sorted(depths)


@pytest.mark.parametrize("index", [0, 1])
def test_bundled_cubics_preserve_handwriting_holes_and_continuous_normals(index):
    document = json.loads((RESOURCES / "startup_growing/glyph_paths.json").read_text())
    assert document["schema"] == 2
    row = document["rows"][index]
    source = (cv2.imread(str(RESOURCES / f"startup_clear/row_{index}_alpha.png"), 0) >= 128).astype('uint8')
    raw_contours, _ = generator.trace_contours(source)
    rendered = rasterize(row, tuple(document["size"]))
    # Compare the same renderer's geometric fill, not OpenCV's inclusive pixel
    # boundary with Qt's pixel-center coverage (which differ by half a pixel).
    baseline = rasterize(row, tuple(document["size"]), polygons=raw_contours)
    assert topology(rendered) == topology(source)
    assert np.logical_and(baseline, rendered).sum() / np.logical_or(baseline, rendered).sum() > .975
    for contour, depth, raw in zip(row["curves"], row["contour_depths"], raw_contours):
        curve = np.asarray(contour)
        following = np.roll(curve, -1, axis=0)
        assert np.max(np.abs(curve[:, 3] - following[:, 0])) < 1e-5
        incoming = curve[:, 3] - curve[:, 2]
        outgoing = following[:, 1] - following[:, 0]
        # Refraction must not inherit the old 45-degree pixel step normals.
        cosine = np.sum(incoming * outgoing, axis=1) / (
            np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1))
        assert np.all(cosine > .999999)
        sampled = generator.sample_curves(contour)
        assert (generator.signed_area(sampled) > 0) == (depth % 2 == 0)
        assert max(cKDTree(raw).query(sampled)[0].max(),
                   cKDTree(sampled).query(raw)[0].max()) <= 1.5


def test_small_counter_and_thin_connecting_stroke_survive_fitting():
    source = np.zeros((100, 160), dtype='uint8')
    cv2.rectangle(source, (10, 10), (55, 80), 1, -1)
    cv2.rectangle(source, (30, 40), (32, 42), 0, -1)
    cv2.circle(source, (90, 20), 12, 1, -1)
    cv2.circle(source, (135, 75), 12, 1, -1)
    cv2.line(source, (90, 20), (135, 75), 1, 3)
    row = generator.make_row(source)
    rendered = rasterize(row, (160, 100))
    assert topology(rendered) == topology(source)
    assert rendered[41, 31] == 0, "A small genuine letter counter must stay open"
    assert rendered[47, 112] == 1, "A thin joining stroke must not disappear"


def test_invalid_contour_fails_instead_of_silently_dropping_geometry():
    with pytest.raises(ValueError, match="non-collinear"):
        generator.fit_closed_curve([[0, 0], [1, 0], [2, 0], [3, 0]])
