"""Readable recent sources on a shared native glass surface."""
from PyQt5 import QtCore, QtGui, QtWidgets


class RecentFilesScroll(QtWidgets.QScrollArea):
    def sizeHint(self):
        layout = self.widget().layout() if self.widget() is not None else None
        if layout is not None and layout.count():
            row = layout.itemAt(0).widget()
            count = min(4, layout.count())
            height = count * row.sizeHint().height() + (count - 1) * layout.spacing()
            return QtCore.QSize(900, min(420, max(120, height)))
        return QtCore.QSize(900, 360)


class RecentFileButton(QtWidgets.QPushButton):
    """Keep three text lines inside the viewport, regardless of path length.

    Only the enclosing panel owns an AppKit material. Individual native button
    hosts inside a scrolling Qt viewport can cover adjacent rows when clipped.
    """
    def __init__(self, name, details, path, parent=None):
        super().__init__(parent)
        self.lines = (name, details, str(path))
        self.setText('\n'.join(self.lines))
        self.setObjectName('RecentTiffButton')
        self.setAccessibleName(f'{name}. {details}')
        self.setToolTip(str(path))
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.setFixedHeight(self.sizeHint().height())

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.FontChange, QtCore.QEvent.StyleChange):
            self.setFixedHeight(self.sizeHint().height())

    def sizeHint(self):
        return QtCore.QSize(480, self.fontMetrics().height() * 3 + 38)

    def minimumSizeHint(self):
        return QtCore.QSize(0, self.sizeHint().height())

    def text_rects(self):
        area = self.rect().adjusted(18, 14, -18, -14)
        height = self.fontMetrics().height()
        return [QtCore.QRect(area.x(), area.y() + i * (height + 5),
                             max(0, area.width()), height) for i in range(3)]

    def paintEvent(self, event):
        painter = QtWidgets.QStylePainter(self)
        option = QtWidgets.QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ''
        painter.drawControl(QtWidgets.QStyle.CE_PushButton, option)
        group = QtGui.QPalette.Active if self.isEnabled() else QtGui.QPalette.Disabled
        color = self.palette().color(group, QtGui.QPalette.ButtonText)
        for index, (text, rect) in enumerate(zip(self.lines, self.text_rects())):
            font = self.font()
            font.setBold(index == 0)
            painter.setFont(font)
            line_color = QtGui.QColor(color)
            if index == 2:
                line_color.setAlpha(175)
            painter.setPen(line_color)
            mode = QtCore.Qt.ElideMiddle if index == 2 else QtCore.Qt.ElideRight
            fitted = QtGui.QFontMetrics(font).elidedText(text, mode, rect.width())
            painter.drawText(rect, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, fitted)
