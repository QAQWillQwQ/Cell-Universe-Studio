"""Page navigation: AppKit material and symbols, ordinary Qt input."""
from PyQt5 import QtCore, QtGui, QtWidgets

from .native_glass import NativeGlassRegion


PAGE_APPEARANCE = {
    'home': ('house.fill', '#ffbd60'),
    'gallery': ('square.grid.2x2.fill', '#5aa7ff'),
    'initializer': ('circle.hexagongrid.fill', '#38d6be'),
    'lineage_creator': ('arrow.triangle.branch', '#b08aff'),
    'monitor': ('waveform.path.ecg', '#ff9864'),
    'diagnostics': ('magnifyingglass.circle.fill', '#42c9ea'),
    'video': ('film.fill', '#ff6579'),
}


class GlassNavButton(QtWidgets.QPushButton):
    def __init__(self, text, parent=None, *, page_key='home'):
        super().__init__(text, parent)
        self.page_key = page_key
        self.symbol, color = PAGE_APPEARANCE[page_key]
        self.accent = QtGui.QColor(color)
        self._compact = False
        self._material = NativeGlassRegion(self, role='navigation')
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAttribute(QtCore.Qt.WA_Hover, True)
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.toggled.connect(self._selection_changed)
        self.pressed.connect(self.update)
        self.released.connect(self.update)
        self.setFixedWidth(self.sizeHint().width())

    def _selection_changed(self, *_):
        self.setFixedWidth(self.sizeHint().width())
        self.updateGeometry()
        self.update()

    def set_compact(self, compact):
        if self._compact != bool(compact):
            self._compact = bool(compact)
            self.setFixedWidth(self.sizeHint().width())
            self.updateGeometry()
            self.update()

    def _label_font(self):
        font = QtGui.QFont(self.font())
        font.setPixelSize(13)
        font.setWeight(QtGui.QFont.DemiBold if self.isChecked() else QtGui.QFont.Normal)
        return font

    def _visible_label(self):
        return self.text() if not self._compact or self.isChecked() else ''

    def sizeHint(self):
        label = self._visible_label()
        # AppKit uses point sized SF text, not Qt's pixel sized font metrics.
        # Reserve a conservative native text budget, including NSTextField's
        # cell insets, instead of clipping the native label to Qt's estimate.
        width = QtGui.QFontMetrics(self._label_font()).horizontalAdvance(label)
        return QtCore.QSize(int(width * 1.35) + (64 if label else 38), 30)

    def minimumSizeHint(self):
        return self.sizeHint()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event):
        del event
        bounds = QtCore.QRectF(self.rect()).adjusted(1, 2, -1, -2)
        label = self._visible_label()
        if self._material.update(bounds, text=label, symbol=self.symbol,
                                 color=self.accent, active=self.isChecked(),
                                 hovered=self.underMouse() or self.hasFocus(), pressed=self.isDown()):
            return
        # Unsupported/offscreen/Minimal: flat controls, never simulated glass.
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        if self.isChecked() or self.underMouse():
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(self.palette().color(QtGui.QPalette.AlternateBase))
            painter.drawRoundedRect(bounds, 8, 8)
        painter.save()
        painter.translate(10 if label else (self.width()-18)/2, (self.height()-18)/2)
        painter.setPen(QtGui.QPen(self.accent, 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
        painter.setBrush(QtCore.Qt.NoBrush)
        self._paint_flat_icon(painter)
        painter.restore()
        if label:
            painter.setFont(self._label_font())
            painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
            painter.drawText(QtCore.QRectF(35, 0, self.width()-43, self.height()), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, label)

    def _paint_flat_icon(self, p):
        key = self.page_key
        if key == 'home':
            p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x,y) for x,y in [(1,8),(9,1),(17,8)]]))
            p.drawRect(QtCore.QRectF(4,8,10,9)); p.drawRect(QtCore.QRectF(8,12,3,5))
        elif key == 'gallery':
            for x in (1,11):
                for y in (1,11): p.drawRoundedRect(QtCore.QRectF(x,y,6,6),1,1)
        elif key == 'initializer':
            for x,y,r in [(6,6,5),(13,12,4)]: p.drawEllipse(QtCore.QPointF(x,y),r,r)
            p.drawPoint(QtCore.QPointF(6,6)); p.drawPoint(QtCore.QPointF(13,12))
        elif key == 'lineage_creator':
            p.drawLine(9,2,9,8); p.drawLine(3,8,15,8)
            p.drawLine(3,8,3,15); p.drawLine(15,8,15,15)
            for x,y in [(9,2),(3,15),(15,15)]: p.drawEllipse(QtCore.QPointF(x,y),2,2)
        elif key == 'diagnostics':
            p.drawEllipse(QtCore.QPointF(7,7),6,6); p.drawLine(12,12,18,18)
        elif key == 'monitor':
            p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x,y) for x,y in [(0,10),(4,10),(6,3),(9,16),(12,6),(14,10),(18,10)]]))
        else:
            p.drawRoundedRect(QtCore.QRectF(1,2,16,14),2,2)
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(7,6),QtCore.QPointF(12,9),QtCore.QPointF(7,12)]))
