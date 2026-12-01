"""Original left-to-right glass wordmark, sharing the handwriting window lifecycle."""
from PyQt5 import QtCore, QtGui

from .startup_growing_glass import StartupSplash as GrowingSplash, row_progress
from .startup_growing_glass import run_splash_process as run_glass_process


def glyph_path(rows, progress):
    """Portable geometry fallback, keeping counters and gaps transparent."""
    result = QtGui.QPainterPath()
    for row, fraction in zip(rows, row_progress(progress)):
        if fraction <= 0:
            continue
        shape = QtGui.QPainterPath()
        shape.setFillRule(QtCore.Qt.OddEvenFill)
        for points in row["contours"]:
            polygon = QtGui.QPolygonF([QtCore.QPointF(*xy) for xy in points])
            shape.addPolygon(polygon)
            shape.closeSubpath()
        x, y, w, h = row["bounds"]
        if fraction < 1:
            front = x + w * fraction
            envelope = QtGui.QPainterPath()
            envelope.addRoundedRect(QtCore.QRectF(x - h, y - 2, front - x + h, h + 4), 14, 14)
            shape = shape.intersected(envelope)
        result = result.united(shape)
    return result


class StartupSplash(GrowingSplash):
    design = "scan"

    def _make_outline(self, rows):
        return lambda fraction: glyph_path(rows, fraction * 100.)


def run_splash_process(arguments=None):
    return run_glass_process(arguments, splash_factory=StartupSplash, design="scan")
