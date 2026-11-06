"""Small viewer corner action backed by live macOS glass."""
from PyQt5 import QtCore, QtGui, QtWidgets

from .native_glass import NativeGlassRegion


class PreviousAnnotationButton(QtWidgets.QPushButton):
    """Annotation inventory access, with a default upward opening menu.

    This is an ordinary non-native Qt child. Its decoration attaches to the
    existing window so adding it never changes the Napari canvas hierarchy.
    """

    def __init__(self, parent=None):
        super().__init__("Previous Annotation Available", parent)
        self._material = NativeGlassRegion(self, role="annotation_available")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAttribute(QtCore.Qt.WA_Hover)
        self.setAutoFillBackground(False)
        self.setAccessibleName("Previous Annotation Available")
        self.setToolTip("Open previous annotations")
        self.pressed.connect(self.update)
        self.released.connect(self.update)
        self.setFixedHeight(38)

    def _label_font(self):
        font = QtGui.QFont(self.font())
        font.setPointSizeF(12)
        font.setWeight(QtGui.QFont.DemiBold)
        return font

    def sizeHint(self):
        metrics = QtGui.QFontMetrics(self._label_font())
        # AppKit's NSTextField includes insets beyond Qt's text metric.
        return QtCore.QSize(metrics.horizontalAdvance(self.text()) + 54, 38)

    def minimumSizeHint(self):
        return self.sizeHint()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def popup_above(self, menu):
        """Right align above the plate, keeping long inventories on screen."""
        menu.ensurePolished()
        size = menu.sizeHint()
        anchor = self.mapToGlobal(QtCore.QPoint(self.width(), 0))
        screen = QtWidgets.QApplication.screenAt(anchor) or self.screen()
        area = screen.availableGeometry()
        x = max(area.left(), min(anchor.x() - size.width(), area.right() - size.width() + 1))
        y = max(area.top(), anchor.y() - size.height() - 6)
        menu.popup(QtCore.QPoint(x, y))

    def paintEvent(self, event):
        del event
        bounds = QtCore.QRectF(self.rect()).adjusted(2, 2, -2, -2)
        accent = QtGui.QColor("#38e4d0")
        if self._material.update(bounds, text=self.text(), symbol="chevron.up", color=accent,
                                 hovered=self.underMouse(), pressed=self.isDown()):
            return
        # A plain, readable fallback for Minimal mode, Windows and older Macs.
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setBrush(self.palette().color(QtGui.QPalette.Button))
        painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.Mid), 1))
        painter.drawRoundedRect(bounds, 12, 12)
        painter.setFont(self._label_font())
        painter.setPen(self.palette().color(QtGui.QPalette.ButtonText))
        painter.drawText(bounds.adjusted(12, 0, -30, 0), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, self.text())
        center = QtCore.QPointF(self.width() - 19, self.height() / 2)
        painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.ButtonText), 1.6,
                                QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
        painter.drawPolyline(QtGui.QPolygonF([
            center + QtCore.QPointF(-4, 2), center + QtCore.QPointF(0, -2), center + QtCore.QPointF(4, 2),
        ]))
