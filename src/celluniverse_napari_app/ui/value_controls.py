"""Display value widgets, color swatches and wheel-safe form controls.

These controls emit user intent; the editor owns cells, settings and saving.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .holographic_toggle import HolographicToggle
from .liquid_glass import (
    GlassDragDeformation,
    paint_liquid_glass,
    widget_uses_dark_glass as _widget_uses_dark_glass,
)
from .visual_style import fancy_effects_enabled


def _forward_wheel_to_parent_scroll_area(widget: QtWidgets.QWidget, event: QtGui.QWheelEvent) -> None:
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, QtWidgets.QAbstractScrollArea):
        parent = parent.parentWidget()
    if parent is None:
        event.ignore()
        return

    viewport = parent.viewport()
    local_position = viewport.mapFromGlobal(event.globalPos())
    forwarded = QtGui.QWheelEvent(
        QtCore.QPointF(local_position),
        event.globalPosF(),
        event.pixelDelta(),
        event.angleDelta(),
        event.buttons(),
        event.modifiers(),
        event.phase(),
        event.inverted(),
        event.source(),
    )
    QtWidgets.QApplication.sendEvent(viewport, forwarded)
    event.setAccepted(forwarded.isAccepted())


class WheelSafeSpinBox(QtWidgets.QSpinBox):
    """Keep wheel gestures available for scrolling the surrounding panel."""

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _forward_wheel_to_parent_scroll_area(self, event)


class WheelSafeDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    """Prevent a trackpad scroll from changing a floating point value."""

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _forward_wheel_to_parent_scroll_area(self, event)


class WheelSafeSlider(QtWidgets.QSlider):
    """Prevent wheel gestures from changing a value while the panel scrolls."""

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _forward_wheel_to_parent_scroll_area(self, event)


def _compact_float_text(value: float) -> str:
    """Format a live display value without wasting slider label space."""

    absolute = abs(float(value))
    if absolute >= 10000.0:
        return f"{value:.0f}"
    if absolute >= 1000.0:
        return f"{value:.1f}"
    return f"{value:.3f}"


class DatasetContrastRangeSlider(QtWidgets.QWidget):
    """Small two handle float slider with live values below both handles."""

    valuesChanged = QtCore.pyqtSignal(float, float)
    interactionFinished = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._minimum = 0.0
        self._maximum = 1.0
        self._low = 0.0
        self._high = 1.0
        self._active_handle: str | None = None
        self.setMinimumSize(210, 43)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAccessibleName("Contrast limits")

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(250, 43)

    def setRange(self, minimum: float, maximum: float) -> None:
        minimum = float(minimum)
        maximum = float(maximum)
        if not math.isfinite(minimum) or not math.isfinite(maximum) or maximum <= minimum:
            minimum, maximum = 0.0, 1.0
        self._minimum = minimum
        self._maximum = maximum
        self.setValues(self._low, self._high, emit=False)

    def setValues(self, low: float, high: float, *, emit: bool = False) -> None:
        low = float(np.clip(float(low), self._minimum, self._maximum))
        high = float(np.clip(float(high), self._minimum, self._maximum))
        gap = self._minimum_gap()
        if high <= low:
            if low + gap <= self._maximum:
                high = low + gap
            else:
                low = max(self._minimum, high - gap)
        changed = not math.isclose(low, self._low) or not math.isclose(high, self._high)
        self._low, self._high = low, high
        self.update()
        if emit and changed:
            self.valuesChanged.emit(low, high)

    def lowValue(self) -> float:
        return self._low

    def highValue(self) -> float:
        return self._high

    def _minimum_gap(self) -> float:
        return max((self._maximum - self._minimum) * 1.0e-9, 1.0e-12)

    def _track_geometry(self) -> tuple[float, float, float]:
        return 10.0, max(11.0, float(self.width()) - 10.0), 12.0

    def _position_for_value(self, value: float) -> float:
        left, right, _track_y = self._track_geometry()
        ratio = (float(value) - self._minimum) / (self._maximum - self._minimum)
        return left + float(np.clip(ratio, 0.0, 1.0)) * (right - left)

    def _value_for_position(self, x: float) -> float:
        left, right, _track_y = self._track_geometry()
        ratio = float(np.clip((float(x) - left) / max(1.0, right - left), 0.0, 1.0))
        return self._minimum + ratio * (self._maximum - self._minimum)

    def _set_active_position(self, x: float) -> None:
        value = self._value_for_position(x)
        gap = self._minimum_gap()
        if self._active_handle == "low":
            self.setValues(min(value, self._high - gap), self._high, emit=True)
        else:
            self.setValues(self._low, max(value, self._low + gap), emit=True)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return
        x = float(event.localPos().x())
        low_distance = abs(x - self._position_for_value(self._low))
        high_distance = abs(x - self._position_for_value(self._high))
        if math.isclose(low_distance, high_distance, abs_tol=1.0):
            midpoint = (self._position_for_value(self._low) + self._position_for_value(self._high)) * 0.5
            self._active_handle = "low" if x <= midpoint else "high"
        else:
            self._active_handle = "low" if low_distance < high_distance else "high"
        self.setFocus(QtCore.Qt.MouseFocusReason)
        self._set_active_position(x)
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._active_handle is None or not (event.buttons() & QtCore.Qt.LeftButton):
            super().mouseMoveEvent(event)
            return
        self._set_active_position(float(event.localPos().x()))
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or self._active_handle is None:
            super().mouseReleaseEvent(event)
            return
        self._set_active_position(float(event.localPos().x()))
        self._active_handle = None
        self.update()
        self.interactionFinished.emit()
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() not in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right):
            super().keyPressEvent(event)
            return
        if self._active_handle is None:
            self._active_handle = "low"
        step = (self._maximum - self._minimum) / 1000.0
        if event.modifiers() & QtCore.Qt.ShiftModifier:
            step *= 10.0
        direction = -1.0 if event.key() == QtCore.Qt.Key_Left else 1.0
        current = self._low if self._active_handle == "low" else self._high
        self._set_active_position(self._position_for_value(current + direction * step))
        self.interactionFinished.emit()
        event.accept()

    def _value_label_rects(
        self,
        painter: QtGui.QPainter,
        low_x: float,
        high_x: float,
        low_text: str,
        high_text: str,
    ) -> tuple[QtCore.QRectF, QtCore.QRectF]:
        metrics = painter.fontMetrics()
        low_width = max(48.0, float(metrics.horizontalAdvance(low_text)) + 10.0)
        high_width = max(48.0, float(metrics.horizontalAdvance(high_text)) + 10.0)
        low_left = float(np.clip(low_x - low_width / 2.0, 0.0, self.width() - low_width))
        high_left = float(np.clip(high_x - high_width / 2.0, 0.0, self.width() - high_width))
        if low_left + low_width + 4.0 > high_left:
            midpoint = (low_x + high_x) * 0.5
            low_left = max(0.0, midpoint - 3.0 - low_width)
            high_left = min(self.width() - high_width, midpoint + 3.0)
        return (
            QtCore.QRectF(low_left, 25.0, low_width, 16.0),
            QtCore.QRectF(high_left, 25.0, high_width, 16.0),
        )

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        left, right, track_y = self._track_geometry()
        low_x = self._position_for_value(self._low)
        high_x = self._position_for_value(self._high)
        track = QtGui.QColor(151, 163, 180, 95)
        active = self.palette().color(QtGui.QPalette.Highlight)
        handle = QtGui.QColor(224, 231, 239, 245)
        outline = QtGui.QColor(7, 12, 20, 190)

        painter.setPen(QtGui.QPen(track, 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(right, track_y))
        painter.setPen(QtGui.QPen(active, 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(low_x, track_y), QtCore.QPointF(high_x, track_y))
        for name, x in (("low", low_x), ("high", high_x)):
            radius = 7.5 if self._active_handle == name else 6.5
            painter.setPen(QtGui.QPen(outline, 1.4))
            painter.setBrush(handle if self._active_handle != name else active)
            painter.drawEllipse(QtCore.QPointF(x, track_y), radius, radius)

        label_font = QtGui.QFont(self.font())
        label_font.setPointSizeF(max(8.0, label_font.pointSizeF() - 1.0))
        label_font.setBold(True)
        painter.setFont(label_font)
        low_text = _compact_float_text(self._low)
        high_text = _compact_float_text(self._high)
        low_rect, high_rect = self._value_label_rects(
            painter, low_x, high_x, low_text, high_text
        )
        for rect, text in ((low_rect, low_text), (high_rect, high_text)):
            painter.setPen(QtCore.Qt.NoPen)
            if fancy_effects_enabled():
                painter.setBrush(QtGui.QColor(7, 11, 18, 150))
                painter.drawRoundedRect(rect, 5.0, 5.0)
                painter.setPen(QtGui.QColor(240, 244, 249, 240))
            else:
                painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
            painter.drawText(rect, QtCore.Qt.AlignCenter, text)


class DatasetGammaSlider(QtWidgets.QWidget):
    """Compact gamma slider that keeps its current numeric value visible."""

    valueChanged = QtCore.pyqtSignal(float)
    interactionFinished = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._minimum = 0.05
        self._maximum = 5.0
        self._value = 1.0
        self._dragging = False
        self._accent_color: QtGui.QColor | None = None
        self._deformation = GlassDragDeformation(self)
        self.setMinimumSize(210, 43)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAccessibleName("Gamma")

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(250, 43)

    def setValue(self, value: float, *, emit: bool = False) -> None:
        value = float(np.clip(float(value), self._minimum, self._maximum))
        changed = not math.isclose(value, self._value)
        self._value = value
        self.update()
        if emit and changed:
            self.valueChanged.emit(value)

    def value(self) -> float:
        return self._value

    def setAccentColor(self, color: QtGui.QColor | str | None) -> None:
        candidate = QtGui.QColor(color) if color is not None else QtGui.QColor()
        self._accent_color = candidate if candidate.isValid() else None
        self.update()

    def accentColor(self) -> QtGui.QColor:
        if self._accent_color is not None:
            return QtGui.QColor(self._accent_color)
        return self.palette().color(QtGui.QPalette.Highlight)

    def _format_value(self) -> str:
        return f"{self._value:.3f}"

    def _track_geometry(self) -> tuple[float, float, float]:
        return 10.0, max(11.0, float(self.width()) - 10.0), 12.0

    def _position_for_value(self, value: float) -> float:
        left, right, _track_y = self._track_geometry()
        ratio = (float(value) - self._minimum) / (self._maximum - self._minimum)
        return left + float(np.clip(ratio, 0.0, 1.0)) * (right - left)

    def _set_position(self, x: float) -> None:
        left, right, _track_y = self._track_geometry()
        ratio = float(np.clip((float(x) - left) / max(1.0, right - left), 0.0, 1.0))
        self.setValue(self._minimum + ratio * (self._maximum - self._minimum), emit=True)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self._dragging = True
        self.setFocus(QtCore.Qt.MouseFocusReason)
        self._deformation.begin(float(event.localPos().x()))
        self._set_position(float(event.localPos().x()))
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._dragging or not (event.buttons() & QtCore.Qt.LeftButton):
            super().mouseMoveEvent(event)
            return
        self._deformation.track(float(event.localPos().x()))
        self._set_position(float(event.localPos().x()))
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or not self._dragging:
            super().mouseReleaseEvent(event)
            return
        self._set_position(float(event.localPos().x()))
        self._dragging = False
        self._deformation.release()
        self.update()
        self.interactionFinished.emit()
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() not in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right):
            super().keyPressEvent(event)
            return
        step = 0.01 if not (event.modifiers() & QtCore.Qt.ShiftModifier) else 0.1
        direction = -1.0 if event.key() == QtCore.Qt.Key_Left else 1.0
        self.setValue(self._value + direction * step, emit=True)
        self.interactionFinished.emit()
        event.accept()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Reserve trackpad wheels for a surrounding scrollable panel."""

        _forward_wheel_to_parent_scroll_area(self, event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        widget_painter = QtGui.QPainter(self)
        widget_painter.setRenderHint(QtGui.QPainter.Antialiasing)
        left, right, track_y = self._track_geometry()
        value_x = self._position_for_value(self._value)
        track = QtGui.QColor(151, 163, 180, 95)
        active = self.accentColor()

        if not fancy_effects_enabled():
            # The accent still identifies the scientific layer this slider controls.
            widget_painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.Mid), 3.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
            widget_painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(right, track_y))
            widget_painter.setPen(QtGui.QPen(active, 3.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
            widget_painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(value_x, track_y))
            widget_painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.WindowText), 1.0))
            widget_painter.setBrush(self.palette().color(QtGui.QPalette.Base))
            widget_painter.drawEllipse(QtCore.QPointF(value_x, track_y), 6.0, 6.0)
            label_font = QtGui.QFont(self.font())
            label_font.setPointSizeF(max(8.0, label_font.pointSizeF() - 1.0))
            widget_painter.setFont(label_font)
            label_width = max(50.0, float(widget_painter.fontMetrics().horizontalAdvance(self._format_value())) + 10.0)
            label_left = float(np.clip(value_x - label_width / 2.0, 0.0, self.width() - label_width))
            widget_painter.drawText(QtCore.QRectF(label_left, 25.0, label_width, 16.0), QtCore.Qt.AlignCenter, self._format_value())
            return

        # Same idea as the timeline: the coloured track goes onto its own
        # layer so the handle has something real to bend. A radial gradient
        # ball cannot react to the track colour under it, which is why these
        # handles read as plastic beads.
        ratio = float(self.devicePixelRatioF())
        layer = QtGui.QImage(
            max(1, int(round(self.width() * ratio))),
            max(1, int(round(self.height() * ratio))),
            QtGui.QImage.Format_ARGB32,
        )
        layer.setDevicePixelRatio(ratio)
        layer.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(layer)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(track, 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(right, track_y))
        painter.setPen(QtGui.QPen(active, 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(value_x, track_y))
        painter.end()

        widget_painter.drawImage(0, 0, layer)
        painter = widget_painter

        radius = 9.5 if self._dragging else 8.0
        body = self._deformation.apply(
            QtCore.QRectF(
                value_x - radius, track_y - radius, radius * 2.0, radius * 2.0
            )
        )
        cast = QtGui.QColor(active)
        cast.setAlpha(96 if self._dragging else 64)
        paint_liquid_glass(
            painter,
            body,
            body.height() / 2.0,
            dark=_widget_uses_dark_glass(self),
            backdrop=layer,
            tint=cast,
            pressed=self._dragging,
        )

        label_font = QtGui.QFont(self.font())
        label_font.setPointSizeF(max(8.0, label_font.pointSizeF() - 1.0))
        label_font.setBold(True)
        painter.setFont(label_font)
        value_text = self._format_value()
        width = max(50.0, float(painter.fontMetrics().horizontalAdvance(value_text)) + 10.0)
        left_edge = float(np.clip(value_x - width / 2.0, 0.0, self.width() - width))
        rect = QtCore.QRectF(left_edge, 25.0, width, 16.0)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(7, 11, 18, 150))
        painter.drawRoundedRect(rect, 5.0, 5.0)
        painter.setPen(QtGui.QColor(240, 244, 249, 240))
        painter.drawText(rect, QtCore.Qt.AlignCenter, value_text)


class MeasuredIntegerSlider(DatasetGammaSlider):
    """Integer control drawn with a compact live measurement below its handle."""

    valueChanged = QtCore.pyqtSignal(int)

    def __init__(
        self,
        *,
        display_scale: float = 1.0,
        decimals: int = 0,
        accessible_name: str = "Value",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._display_scale = max(1.0e-12, float(display_scale))
        self._display_decimals = max(0, int(decimals))
        self.setAccessibleName(accessible_name)

    def setRange(self, minimum: int, maximum: int) -> None:
        self._minimum = float(int(minimum))
        self._maximum = float(max(int(minimum) + 1, int(maximum)))
        self.setValue(int(round(self._value)))

    def setValue(self, value: float, *, emit: bool = False) -> None:
        value = float(int(round(np.clip(float(value), self._minimum, self._maximum))))
        changed = not math.isclose(value, self._value)
        self._value = value
        self.update()
        if emit and changed:
            self.valueChanged.emit(int(value))

    def value(self) -> int:
        return int(round(self._value))

    def _format_value(self) -> str:
        value = self._value / self._display_scale
        return f"{value:.{self._display_decimals}f}"


class LiquidDisplayToggle(HolographicToggle):
    """Shared display switch, retaining the existing editor and replay API."""


class DisplayColorSwatchButton(QtWidgets.QToolButton):
    """Circular color menu used by the four compact display rows."""

    def __init__(
        self,
        color: str,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._swatch_color = QtGui.QColor(color)
        self.setObjectName("DisplayColorSwatchButton")
        self.setFixedSize(34, 34)
        self.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAccessibleName("Display color")

    def setSwatchColor(self, color: QtGui.QColor | str) -> None:
        candidate = QtGui.QColor(color)
        if candidate.isValid():
            self._swatch_color = candidate
            self.update()

    def swatchColor(self) -> QtGui.QColor:
        return QtGui.QColor(self._swatch_color)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        widget_painter = QtGui.QPainter(self)
        widget_painter.setRenderHint(QtGui.QPainter.Antialiasing)
        color = QtGui.QColor(self._swatch_color)
        if not self.isEnabled():
            color.setAlpha(85)

        if not fancy_effects_enabled():
            # Color is data here: remove the material, never the selected color.
            widget_painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.Mid), 1.0))
            widget_painter.setBrush(color)
            widget_painter.drawRoundedRect(QtCore.QRectF(6.0, 6.0, self.width() - 12.0, self.height() - 12.0), 4.0, 4.0)
            if self.hasFocus():
                widget_painter.setBrush(QtCore.Qt.NoBrush)
                widget_painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.Highlight), 1.5))
                widget_painter.drawRoundedRect(QtCore.QRectF(3.0, 3.0, self.width() - 6.0, self.height() - 6.0), 5.0, 5.0)
            return

        # The colour disc goes to its own layer so the glass above it has
        # something real to bend, same as the timeline knob. The old version
        # was a radial gradient pretending to be glass, which is why it read
        # as a plastic bead.
        ratio = float(self.devicePixelRatioF())
        layer = QtGui.QImage(
            max(1, int(round(self.width() * ratio))),
            max(1, int(round(self.height() * ratio))),
            QtGui.QImage.Format_ARGB32,
        )
        layer.setDevicePixelRatio(ratio)
        layer.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(layer)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        # Centred now. The old centre was pushed 1.5px left to make room for
        # the arrow that is gone.
        center = QtCore.QPointF(self.width() / 2.0, self.height() / 2.0)
        radius = 12.0
        disc = QtGui.QRadialGradient(
            QtCore.QPointF(center.x() - radius * 0.28, center.y() - radius * 0.32),
            radius * 1.7,
        )
        disc.setColorAt(0.0, QtGui.QColor(color).lighter(132))
        disc.setColorAt(0.58, color)
        disc.setColorAt(1.0, QtGui.QColor(color).darker(142))
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(disc)
        painter.drawEllipse(center, radius, radius)
        painter.end()

        widget_painter.drawImage(0, 0, layer)

        body = QtCore.QRectF(
            center.x() - radius, center.y() - radius, radius * 2.0, radius * 2.0
        )
        cast = QtGui.QColor(color)
        cast.setAlpha(104 if self.isDown() else 68)
        paint_liquid_glass(
            widget_painter,
            body,
            radius,
            dark=_widget_uses_dark_glass(self),
            backdrop=layer,
            tint=cast,
            pressed=self.isDown(),
        )

        # No dropdown marker of any kind. The ball is the control: clicking it
        # opens the colour list, and a 4px triangle parked off its edge only
        # ever read as a stray white speck.


class WheelSafeComboBox(QtWidgets.QComboBox):
    """Keep accidental panel scrolling from selecting a different option."""

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _forward_wheel_to_parent_scroll_area(self, event)


class ConfigHistoryComboBox(WheelSafeComboBox):
    """Show short YAML names while retaining complete paths for execution."""

    pathSelected = QtCore.pyqtSignal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(18)
        self.currentIndexChanged.connect(self._emit_selected_path)

    def text(self) -> str:
        data = self.currentData(QtCore.Qt.UserRole)
        return str(data or "")

    def setText(self, value: str) -> None:
        path = Path(value).expanduser().resolve(strict=False)
        text = str(path)
        previously_blocked = self.blockSignals(True)
        index = self.findData(text, role=QtCore.Qt.UserRole)
        if index < 0:
            self.insertItem(0, path.name, text)
            index = 0
        self.setCurrentIndex(index)
        self.blockSignals(previously_blocked)
        self.setToolTip(text)

    def set_paths(self, paths: list[Path], current: Path) -> None:
        current_text = str(current.expanduser().resolve(strict=False))
        self.blockSignals(True)
        self.clear()
        for path in paths:
            resolved = path.expanduser().resolve(strict=False)
            self.addItem(resolved.name, str(resolved))
            self.setItemData(
                self.count() - 1,
                str(resolved),
                QtCore.Qt.ToolTipRole,
            )
        self.blockSignals(False)
        self.setText(current_text)

    def _emit_selected_path(self, index: int) -> None:
        if index < 0:
            return
        path = str(self.itemData(index, QtCore.Qt.UserRole) or "")
        if path:
            self.setToolTip(path)
            self.pathSelected.emit(path)


def _collapse_hidden_form_rows(form: QtWidgets.QFormLayout) -> int:
    """Take hidden rows out of a form so they stop reserving height.

    Hiding a widget inside a QFormLayout does not give its row back. The row
    keeps its slot and its vertical spacing, so a form of hidden legacy
    controls still pushes everything below it down. That is where the empty
    band at the top of the Voxel panel came from, 56px of reserved nothing
    above the first visible row.

    takeRow is used rather than removeRow because the widgets are still live
    model state, read and written by the calibration code. They keep their
    parent, so taking the row only detaches them from the layout.
    """

    removed = 0
    for row in range(form.rowCount() - 1, -1, -1):
        entries = [
            form.itemAt(row, role)
            for role in (
                QtWidgets.QFormLayout.LabelRole,
                QtWidgets.QFormLayout.FieldRole,
                QtWidgets.QFormLayout.SpanningRole,
            )
        ]
        widgets = [item.widget() for item in entries if item is not None]
        widgets = [widget for widget in widgets if widget is not None]
        if not widgets or any(not widget.isHidden() for widget in widgets):
            continue
        form.takeRow(row)
        removed += 1
    return removed

