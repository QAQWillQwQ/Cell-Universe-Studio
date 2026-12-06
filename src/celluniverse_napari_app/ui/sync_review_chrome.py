"""Floating review controls: AppKit material, ordinary Qt input ownership."""
import math

from PyQt5 import QtCore, QtGui, QtWidgets

from .native_glass import NativeGlassRegion, measure_native_button_width
from .frame_number_input import FrameNumberInput
from .value_controls import MeasuredIntegerSlider


class ReviewToolbar(QtWidgets.QWidget):
    """Content-sized groups that wrap only when the complete row cannot fit."""
    layoutChanged = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.groups = []
        self._layout_timer = QtCore.QTimer(self)
        self._layout_timer.setSingleShot(True)
        self._layout_timer.timeout.connect(self.layoutChanged.emit)

    def add_group(self, group):
        group.setParent(self)
        self.groups.append(group)
        group.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.LayoutRequest:
            self._layout_timer.start(0)
        return False

    def arrange(self, available_width):
        x = y = row_height = width = 0
        gap = 10
        mask = QtGui.QRegion()
        for group in self.groups:
            group.ensurePolished()
            size = group.layout().sizeHint()
            if x and x + size.width() > available_width:
                y += row_height + gap
                x = row_height = 0
            rect = QtCore.QRect(x, y, size.width(), size.height())
            group.setGeometry(rect)
            mask = mask.united(QtGui.QRegion(rect))
            x += size.width() + gap
            width = max(width, x - gap)
            row_height = max(row_height, size.height())
        self.setMask(mask)  # Empty space between groups remains canvas input.
        return QtCore.QSize(width, y + row_height)


class ReviewGlassPanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._material = NativeGlassRegion(self, role="sync_toolbar")
        self.setAutoFillBackground(False)

    def paintEvent(self, event):
        if self._material.update(self.rect()):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(self.palette().color(QtGui.QPalette.Mid))
        painter.setBrush(self.palette().color(QtGui.QPalette.Window))
        painter.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 16, 16)


class ReviewPaneHeader(ReviewGlassPanel):
    """Content-sized pane chip, anchored away from the shared toolbar."""

    def event(self, event):
        result = super().event(event)
        if event.type() == QtCore.QEvent.LayoutRequest:
            self.parentWidget()._position_header()
        return result

    def preferred_rect(self, pane, review, height, canvas=None):
        canvas = canvas or pane
        area = QtCore.QRect(canvas.mapTo(pane, QtCore.QPoint()), canvas.size())
        outer_right = getattr(pane, "outer_right", False)
        editor = getattr(pane, "editor", None)
        drawer = getattr(editor, "control_panel", None)
        if drawer is not None and drawer.parent() is editor and not drawer.isHidden():
            covered = QtCore.QRect(drawer.mapTo(pane, QtCore.QPoint()), drawer.size())
            if area.intersects(covered):
                if outer_right:
                    area.setRight(min(area.right(), covered.left() - 1))
                else:
                    area.setLeft(max(area.left(), covered.right() + 1))
        layout = self.layout()
        margins = layout.contentsMargins()
        widths = []
        for index in range(layout.count()):
            item = layout.itemAt(index)
            widget = item.widget()
            if widget is None or widget.isHidden():
                continue
            if index == 0:
                # Wrap longer dataset names and event counts within the chip.
                widths.append(min(216, widget.fontMetrics().horizontalAdvance(widget.text()) + 12))
            else:
                widths.append(item.sizeHint().width())
        width = margins.left() + margins.right() + sum(widths) + max(0, len(widths)-1) * layout.spacing()
        width = min(width, max(1, area.width() - 20))
        x = area.right() - width - 9 if outer_right else area.left() + 10
        height = max(height, layout.heightForWidth(width))
        origin = pane.mapTo(review, QtCore.QPoint())
        rect = QtCore.QRect(x, area.top() + 10, width, height)
        toolbar = getattr(review, "toolbar_widget", None)
        if toolbar is not None:
            obstacles = [QtCore.QRect(group.mapTo(review, QtCore.QPoint()), group.size()).adjusted(-6, -6, 6, 6)
                         for group in toolbar.groups]
            # Whole chips move below the toolbar if the outer corner cannot
            # hold them; no text or expand button is covered by a toolbar.
            while any(rect.translated(origin).intersects(obstacle) for obstacle in obstacles):
                bottom = max(obstacle.bottom() for obstacle in obstacles
                             if rect.translated(origin).intersects(obstacle))
                rect.moveTop(bottom - origin.y() + 1)
        return rect

    def place(self, pane, review, height, canvas=None):
        self.setGeometry(self.preferred_rect(pane, review, height, canvas))
        self.layout().activate()
        self.raise_()


class ReviewGlassButton(QtWidgets.QPushButton):
    def __init__(self, text, symbol="", parent=None, *, accent="#90ddff"):
        super().__init__(text, parent)
        self.symbol = symbol
        self.accent = QtGui.QColor(accent)
        self._material = NativeGlassRegion(self, role="sync_button")
        # App-wide QPushButton padding/min-height must not enlarge a compact
        # native plate beyond its allocated pane-header rectangle.
        self.setStyleSheet("QPushButton { min-width: 0; min-height: 0; padding: 0; border: 0; background: transparent; }")
        font = QtGui.QFont(self.font())
        font.setPointSizeF(13)
        font.setWeight(QtGui.QFont.DemiBold)
        self.setFont(font)
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.setAttribute(QtCore.Qt.WA_Hover)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.pressed.connect(self.update)
        self.released.connect(self.update)
        self.toggled.connect(self.update)

    def sizeHint(self):
        if self.property("compactNativeIcon"):
            return QtCore.QSize(36, 36)
        native_width = measure_native_button_width(self, self.text(), self.symbol, 13.)
        if native_width is not None:
            width = math.ceil(native_width) + 2  # One point paint inset per side.
        else:
            width = math.ceil(QtGui.QFontMetricsF(self.font()).horizontalAdvance(self.text())) + (48 if self.symbol else 28)
        return QtCore.QSize(max(40, width), 40)

    def minimumSizeHint(self):
        return self.sizeHint()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.FontChange, QtCore.QEvent.StyleChange):
            self.updateGeometry()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event):
        if self._material.update(QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1),
                                 text=self.text(), symbol=self.symbol,
                                 color=self.accent,
                                 active=self.isChecked(), pressed=self.isDown(),
                                 hovered=self.underMouse() or self.hasFocus(),
                                 details={"fontSize": 13, "starLink": self.property("starLink") is True,
                                          "userGuide": self.property("userGuide") is True,
                                          "pointerInside": self.underMouse()}):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        bounds = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setPen(self.palette().color(QtGui.QPalette.Mid))
        painter.setBrush(self.palette().color(QtGui.QPalette.Highlight if self.isChecked() or self.isDown() else QtGui.QPalette.Button))
        radius = bounds.height() / 2 if self.property("userGuide") else 10
        painter.drawRoundedRect(bounds, radius, radius)
        painter.setFont(self.font())
        painter.setPen(self.palette().color(QtGui.QPalette.Active if self.isEnabled() else QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText))
        if self.text() or self.property("compactGlyph"):
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, self.text() or self.property("compactGlyph"))
        else:
            # A plain, recognizable expand glyph for Minimal/non-macOS mode.
            painter.setPen(QtGui.QPen(painter.pen().color(), 1.7))
            c = QtCore.QPointF(self.rect().center())
            for sign in (-1, 1):
                painter.drawLine(c + QtCore.QPointF(sign * 2, sign * 2), c + QtCore.QPointF(sign * 7, sign * 7))
                painter.drawLine(c + QtCore.QPointF(sign * 7, sign * 7), c + QtCore.QPointF(sign * 7, sign * 2))
                painter.drawLine(c + QtCore.QPointF(sign * 7, sign * 7), c + QtCore.QPointF(sign * 2, sign * 7))


class ReviewGlassLabel(QtWidgets.QLabel):
    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._material = NativeGlassRegion(self, role="sync_label")
        self.setTextFormat(QtCore.Qt.PlainText)
        self.setWordWrap(False)
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)

    def paintEvent(self, event):
        if self._material.update(self.rect(), text=self.text(),
                                 details={"fontSize": 12, "alignment": "left", "wrap": self.wordWrap()}):
            return
        if self.wordWrap():
            return super().paintEvent(event)
        painter = QtGui.QPainter(self)
        painter.setFont(self.font())
        painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
        text = self.fontMetrics().elidedText(self.text(), QtCore.Qt.ElideRight, self.width())
        painter.drawText(self.rect(), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, text)


class FrameInfoLabel(ReviewGlassLabel):
    """Keep the caption on the same AppKit decoration plane as its frosted panel."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        self.setWordWrap(True)


class ReviewStatusLabel(ReviewGlassLabel):
    def sizeHint(self):
        width = self.fontMetrics().horizontalAdvance(self.text())
        native = measure_native_button_width(self, self.text(), "", 12.)
        return QtCore.QSize(math.ceil(max(width, native or 0)) + 6, super().sizeHint().height())


class ReviewGlassContourSlider(MeasuredIntegerSlider):
    """Outline thickness rail; caption and value occupy separate widgets."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._track = NativeGlassRegion(self, role="timeline_track")
        self._handle = NativeGlassRegion(self, role="timeline_handle")
        self.setMinimumSize(100, 40)

    def sizeHint(self):
        return QtCore.QSize(126, 40)

    def _track_geometry(self):
        return 10., max(11., self.width() - 10.), self.height() / 2.

    def paintEvent(self, event):
        left, right, y = self._track_geometry()
        x = self._position_for_value(self.value())
        fraction = (self.value() - self._minimum) / (self._maximum - self._minimum)
        track = self._track.update(QtCore.QRectF(left, y-2, right-left, 4), details={"fraction": fraction})
        handle = self._handle.update(QtCore.QRectF(x-8, y-8, 16, 16),
                                    active=True, pressed=self._dragging, hovered=self.underMouse())
        if track and handle:
            return
        self._track.hide()
        self._handle.hide()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.Mid), 3, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, y), QtCore.QPointF(right, y))
        painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.Highlight), 3, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, y), QtCore.QPointF(x, y))
        painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
        painter.setBrush(self.palette().color(QtGui.QPalette.Button))
        painter.drawEllipse(QtCore.QPointF(x, y), 7, 7)


class ReviewGlassFrameInput(FrameNumberInput):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._material = NativeGlassRegion(self, role="sync_input")
        self.textChanged.connect(self.update)
        self.selectionChanged.connect(self.update)
        self.cursorPositionChanged.connect(self.update)

    def paintEvent(self, event):
        if self._material.update(self.rect(), text=self.text(), active=self.hasFocus(),
                                 details={"fontSize": 12, "inputFocused": self.hasFocus(),
                                          "selectionStart": self.selectionStart(),
                                          "selectionLength": len(self.selectedText()),
                                          "caretPosition": self.cursorPosition()}):
            return
        super().paintEvent(event)
