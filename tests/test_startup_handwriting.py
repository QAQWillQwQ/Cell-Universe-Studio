"""Pen order and complete glyph coverage, independent of native material."""
import json
import hashlib
import struct
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui
from celluniverse_napari_app.startup.handwriting import Handwriting
from celluniverse_napari_app.startup.startup_growing_glass import PATHS, STROKES


@pytest.fixture(scope='module')
def writing():
    return Handwriting.load(json.loads(PATHS.read_text())['rows'], STROKES)


def raster(path):
    image = QtGui.QImage(1672, 941, QtGui.QImage.Format_Grayscale8)
    image.fill(0)
    painter = QtGui.QPainter(image)
    painter.setPen(QtCore.Qt.NoPen)
    painter.setBrush(QtGui.QColor('white'))
    painter.drawPath(path)
    painter.end()
    pixels = image.bits()
    pixels.setsize(image.byteCount())
    return np.frombuffer(pixels, np.uint8).reshape(941, 1672).copy() > 127


def interior(mask):
    """Exclude only a one pixel edge: Qt Boolean curves round differently."""
    return np.logical_and.reduce([np.roll(mask, (dy, dx), axis=(0, 1))
                                  for dy in (-1, 0, 1) for dx in (-1, 0, 1)])


def test_c_starts_at_curl_then_returns_left_instead_of_scanning(writing):
    beginning = writing.outline(.01)
    assert beginning.contains(QtCore.QPointF(286, 310))
    assert not beginning.contains(QtCore.QPointF(82, 430))
    route = writing.strokes[0][0]['path']
    xs = [route.pointAtPercent(t).x() for t in np.linspace(0, 1, 100)]
    assert max(xs)-min(xs) > 250
    assert any(a > b+5 for a, b in zip(xs, xs[1:])), 'The pen must travel back to the left'


def test_no_missing_strokes_at_completion_or_filled_letter_holes(writing):
    for row in (0, 1):
        expected = raster(writing.rows[row])
        swept = raster(writing.strokes[row][-1]['after'])
        # Ignore boundary rounding only, never missing ink in the interior.
        assert not np.any(interior(expected) & ~swept)
        assert not np.any(interior(swept) & ~expected)
    assert writing.outline(0).isEmpty()
    assert writing.outline(.7) == writing.rows[0]
    full = writing.outline(1)
    for point in ((340, 235), (377, 420), (1237, 762), (600, 900)):
        assert not full.contains(QtCore.QPointF(*point))


def test_dot_and_crossbar_are_written_after_letter_bodies(writing):
    assert writing.strokes[0][-1]['spec']['name'] == 'i dot in Universe'
    assert writing.strokes[1][-2]['spec']['name'] == 't crossbar'
    assert writing.strokes[1][-1]['spec']['name'] == 'i dot in Studio'
    for row, point in ((0, (1157, 340)), (1, (1162, 656))):
        dot = writing.strokes[row][-1]
        before = dot['before']
        assert not before.contains(QtCore.QPointF(*point))
        assert dot['after'].contains(QtCore.QPointF(*point))


def test_reveal_only_grows_within_finished_artwork(writing):
    full = raster(writing.outline(1))
    previous = raster(writing.outline(0))
    for fraction in (.01, .04, .12, .3, .55, .69, .7, .85, .99, 1.):
        current = raster(writing.outline(fraction))
        assert not np.any(interior(current) & ~full)
        assert not np.any(interior(previous) & ~current)
        previous = current


def test_shipped_vectors_match_the_current_pen_routes():
    # A stale asset would silently show the old order despite editing routes.
    data = STROKES.with_name('handwriting_paths.bin').read_bytes()
    assert data[:8] == b'CGSINK1\0'
    assert data[8:40] == hashlib.sha256(PATHS.read_bytes()+STROKES.read_bytes()).digest()
    assert struct.unpack_from('<I', data, 40)[0] == 481
    assert struct.unpack_from('<I', data, 44)[0] == 0  # Empty initial frame.
