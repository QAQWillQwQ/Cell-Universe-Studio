"""Authored pen routes shared by the portable preview and native glass.

The outline is the finished artwork; routes only decide *when* each part
appears. Fixed letter regions prevent a wide nib touching the next letter.
No horizontal frontier, font substitution or raster outline is involved.
"""
import json
from pathlib import Path

from PyQt5 import QtCore, QtGui


def curve_path(contours):
    result = QtGui.QPainterPath()
    result.setFillRule(QtCore.Qt.WindingFill)
    for contour in contours:
        result.moveTo(*contour[0][0])
        for _, first, second, end in contour:
            result.cubicTo(*first, *second, *end)
        result.closeSubpath()
    return result


def _nib(path, width):
    stroker = QtGui.QPainterPathStroker()
    stroker.setWidth(width)
    stroker.setCapStyle(QtCore.Qt.RoundCap)
    stroker.setJoinStyle(QtCore.Qt.RoundJoin)
    return stroker.createStroke(path)


class Handwriting:
    """Prepare fixed geometry once; vary only the active pen stroke."""

    def __init__(self, rows, document):
        if document['schema'] != 1 or document['size'] != [1672, 941]:
            raise ValueError('Unsupported handwriting routes')
        self.rows = [curve_path(row['curves']) for row in rows]
        self.split = float(document['row_split'])
        self.lift = float(document['pen_lift'])
        self.strokes = [[], []]
        self.totals = [0., 0.]
        for spec in document['strokes']:
            row = spec['row']
            path = QtGui.QPainterPath()
            path.moveTo(*spec['start'])
            for curve in spec['curves']:
                path.cubicTo(*curve)
            region = QtGui.QPainterPath()
            region.addRect(QtCore.QRectF(*spec['clip']))
            region = self.rows[row].intersected(region)
            dot = spec.get('kind') == 'dot'
            length = 90. if dot else path.length()
            if dot:
                sweep = QtGui.QPainterPath()
                sweep.addEllipse(QtCore.QPointF(*spec['start']), spec['width']/2, spec['width']/2)
            else:
                sweep = _nib(path, spec['width'])
            before = self.strokes[row][-1]['after'] if self.strokes[row] else QtGui.QPainterPath()
            self.strokes[row].append(dict(spec=spec, path=path, region=region, length=length,
                start=self.totals[row], before=before, after=before.united(region.intersected(sweep)), dot=dot))
            self.totals[row] += length + self.lift

    @classmethod
    def load(cls, rows, path):
        return cls(rows, json.loads(Path(path).read_text()))

    def outline(self, progress):
        value = max(0., min(1., float(progress)))
        result = QtGui.QPainterPath()
        result.setFillRule(QtCore.Qt.WindingFill)
        fractions = [min(1., value/self.split), max(0., (value-self.split)/(1-self.split))]
        for row, fraction in enumerate(fractions):
            if fraction <= 0:
                continue
            if fraction >= 1:
                result.addPath(self.rows[row])
                continue
            distance = fraction*self.totals[row]
            for stroke in self.strokes[row]:
                local = distance-stroke['start']
                if local < stroke['length']:
                    if local <= 0:
                        result.addPath(stroke['before'])
                        break
                    if stroke['dot']:
                        sweep = QtGui.QPainterPath()
                        radius = stroke['spec']['width']/2*(local/stroke['length'])**.5
                        sweep.addEllipse(QtCore.QPointF(*stroke['spec']['start']), radius, radius)
                    else:
                        # Qt5 has no trim API. Sample only the active route by
                        # arc length, at subpixel spacing, with round joins.
                        path = stroke['path']
                        partial = QtGui.QPainterPath(path.pointAtPercent(0))
                        count = max(1, int(local/1.5))
                        for index in range(1, count+1):
                            partial.lineTo(path.pointAtPercent(path.percentAtLength(local*index/count)))
                        sweep = _nib(partial, stroke['spec']['width'])
                    result.addPath(stroke['before'].united(stroke['region'].intersected(sweep)))
                    break
                if local <= stroke['length'] + self.lift or stroke is self.strokes[row][-1]:
                    result.addPath(stroke['after'])
                    break
        return result
