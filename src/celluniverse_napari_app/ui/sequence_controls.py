"""Playback buttons and frame/slice sliders shared by sequence views.

The caller supplies frame identities; these widgets never load TIFFs or GT.
"""
from __future__ import annotations

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .loading_indicators import GlowProgressBar
from .value_controls import WheelSafeSlider
from .native_timeline import NativeTimelineMaterial
from .native_glass import NativeGlassRegion


class _SequenceGlassButton(QtWidgets.QPushButton):
    """A live system glass plate; Qt owns clicks, shortcuts and focus."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._material = NativeGlassRegion(self, role="sequence_button")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAttribute(QtCore.Qt.WA_Hover)
        self.setAutoFillBackground(False)
        self.pressed.connect(self.update)
        self.released.connect(self.update)

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def _native(self, symbol):
        return self._material.update(
            QtCore.QRectF(self.rect()).adjusted(2, 2, -2, -2),
            symbol=symbol, hovered=self.underMouse() or self.hasFocus(),
            pressed=self.isDown(),
        )

    def _paint_plain_plate(self, painter):
        painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.Mid), 1))
        role = QtGui.QPalette.Highlight if self.isDown() else QtGui.QPalette.Button
        painter.setBrush(self.palette().color(role))
        bounds = QtCore.QRectF(self.rect()).adjusted(2, 2, -2, -2)
        painter.drawRoundedRect(bounds, bounds.height() / 2, bounds.height() / 2)


class SequenceStepButton(_SequenceGlassButton):
    """Compact previous or next frame button drawn as a clear triangle."""

    def __init__(self, direction: int, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.direction = -1 if direction < 0 else 1
        self.setFixedSize(32, 34)
        label = "Previous frame" if self.direction < 0 else "Next frame"
        self.setToolTip(label)
        self.setAccessibleName(label)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        if self._native("backward.end.fill" if self.direction < 0 else "forward.end.fill"):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self._paint_plain_plate(painter)
        color = self.palette().color(QtGui.QPalette.ButtonText)
        if not self.isEnabled():
            color.setAlpha(90)
        elif self.underMouse():
            color = self.palette().color(QtGui.QPalette.Highlight)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        center = QtCore.QPointF(self.width() / 2.0, self.height() / 2.0)
        half_width = 5.0
        half_height = 7.0
        if self.direction < 0:
            points = (
                QtCore.QPointF(center.x() - half_width, center.y()),
                QtCore.QPointF(center.x() + half_width, center.y() - half_height),
                QtCore.QPointF(center.x() + half_width, center.y() + half_height),
            )
        else:
            points = (
                QtCore.QPointF(center.x() + half_width, center.y()),
                QtCore.QPointF(center.x() - half_width, center.y() - half_height),
                QtCore.QPointF(center.x() - half_width, center.y() + half_height),
            )
        painter.drawPolygon(QtGui.QPolygonF(points))


class SequencePlayButton(_SequenceGlassButton):
    """Circular playback button with play, pause, and loading glyphs."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        self._playback_state = "play"
        super().__init__(parent)
        QtWidgets.QPushButton.setText(self, "Play")
        self.setFixedSize(38, 38)
        self._sync_accessibility()
        # A compact busy line fits inside the smaller playback plate. The
        # full loader orb remains reserved for the sequence loading overlay.
        self.loading_bar = GlowProgressBar(self)
        self.loading_bar.setMinimumWidth(0)
        self.loading_bar.setFixedSize(38, 36)
        self.loading_bar.move(0, 1)
        self.loading_bar.setRange(0, 0)
        self.loading_bar.setTextVisible(False)
        self.loading_bar.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.loading_bar.hide()

    def setText(self, text: str) -> None:
        lowered = str(text).strip().lower()
        if lowered == "pause":
            state = "pause"
        elif lowered.startswith(("loading", "preparing")):
            state = "loading"
        else:
            state = "play"
        self.set_playback_state(state)

    def set_playback_state(self, state: str) -> None:
        state = state if state in {"play", "pause", "loading"} else "play"
        self._playback_state = state
        visible_text = {"play": "Play", "pause": "Pause", "loading": "Loading..."}[state]
        QtWidgets.QPushButton.setText(self, visible_text)
        if hasattr(self, "loading_bar"):
            self.loading_bar.setVisible(state == "loading")
        self._sync_accessibility()
        self.update()

    def _sync_accessibility(self) -> None:
        if not hasattr(self, "setAccessibleName"):
            return
        state = self._playback_state
        label = "Pause sequence" if state == "pause" else "Play sequence"
        if state == "loading":
            label = "Loading full resolution frame"
        self.setToolTip(label)
        self.setAccessibleName(label)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        symbol = {"play": "play.fill", "pause": "pause.fill", "loading": ""}[self._playback_state]
        if self._native(symbol):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self._paint_plain_plate(painter)

        glyph = self.palette().color(QtGui.QPalette.ButtonText)
        if self.isDown():
            glyph = self.palette().color(QtGui.QPalette.HighlightedText)
        if not self.isEnabled():
            glyph.setAlpha(90)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(glyph)
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        if self._playback_state == "pause":
            painter.drawRoundedRect(QtCore.QRectF(cx - 6.0, cy - 8.0, 4.0, 16.0), 1.0, 1.0)
            painter.drawRoundedRect(QtCore.QRectF(cx + 2.0, cy - 8.0, 4.0, 16.0), 1.0, 1.0)
        elif self._playback_state == "loading":
            pass  # The compact busy progress line remains visible.
        else:
            painter.drawPolygon(
                QtGui.QPolygonF(
                    (
                        QtCore.QPointF(cx - 5.0, cy - 8.0),
                        QtCore.QPointF(cx + 8.0, cy),
                        QtCore.QPointF(cx - 5.0, cy + 8.0),
                    )
                )
            )


class SequenceTimelineSlider(WheelSafeSlider):
    """Timeline slider with frame ticks and start, current, and end values."""

    playPauseRequested = QtCore.pyqtSignal()
    previousFrameRequested = QtCore.pyqtSignal()
    nextFrameRequested = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None, *, playback_shortcuts=True) -> None:
        super().__init__(QtCore.Qt.Horizontal, parent)
        self._playback_shortcuts = playback_shortcuts
        self._frame_numbers: list[int] = []
        # Keep the timeline easy to use while giving more vertical room to the viewer.
        self.setMinimumHeight(46)
        self.setTracking(True)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        # Cocoa decorates the existing window; no separate Qt surface or
        # cached refraction image can retain a previous frame number.
        self._material = NativeTimelineMaterial(self)
        self._bubble_text = ""
        self._bubble_rect = QtCore.QRect()
        self.valueChanged.connect(self._position_value_bubble)
        self.rangeChanged.connect(self._position_value_bubble)
        QtCore.QTimer.singleShot(0, self._position_value_bubble)

    def set_frame_numbers(self, numbers: list[int]) -> None:
        self._frame_numbers = [int(number) for number in numbers]
        self._position_value_bubble()
        self.update()

    def displayed_frame_number(self, index: int | None = None) -> int:
        value = self.value() if index is None else int(index)
        if self._frame_numbers:
            position = min(max(0, value), len(self._frame_numbers) - 1)
            return self._frame_numbers[position]
        return value

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(520, 46)

    def _track_geometry(self) -> tuple[float, float, float]:
        left = 10.0
        right = max(left + 1.0, float(self.width()) - 10.0)
        return left, right, 21.0

    def _position_for_value(self, value: int) -> float:
        left, right, _ = self._track_geometry()
        span = max(1, self.maximum() - self.minimum())
        ratio = (int(value) - self.minimum()) / float(span)
        return left + np.clip(ratio, 0.0, 1.0) * (right - left)

    def _value_for_position(self, x: float) -> int:
        left, right, _ = self._track_geometry()
        if right <= left:
            return self.minimum()
        ratio = np.clip((float(x) - left) / (right - left), 0.0, 1.0)
        return int(round(self.minimum() + ratio * (self.maximum() - self.minimum())))

    def bubble_rect(self) -> QtCore.QRect:
        return QtCore.QRect(self._bubble_rect)

    def bubble_center_x(self) -> int:
        return self._bubble_rect.center().x()

    def bubble_text(self) -> str:
        return self._bubble_text

    def _position_value_bubble(self, *_args) -> None:
        if not hasattr(self, "_bubble_rect"):
            return
        current_text = str(self.displayed_frame_number())
        knob_font = QtGui.QFont(self.font())
        knob_font.setBold(True)
        metrics = QtGui.QFontMetrics(knob_font)
        bubble_width = max(46, metrics.horizontalAdvance(current_text) + 28)
        bubble_height = 28
        _left, _right, track_y = self._track_geometry()
        current_x = self._position_for_value(self.value())
        bubble_x = int(
            round(
                min(
                    max(2.0, current_x - bubble_width / 2.0),
                    max(2.0, float(self.width() - bubble_width - 2)),
                )
            )
        )
        # The knob straddles the track the way the iOS volume handle does,
        # so the live frame number rides inside the glass instead of
        # floating in a separate tag above it.
        bubble_y = int(round(track_y - bubble_height / 2.0))
        bubble_rect = QtCore.QRect(bubble_x, bubble_y, bubble_width, bubble_height)
        if current_text == self._bubble_text and bubble_rect == self._bubble_rect:
            return
        self._bubble_text = current_text
        self._bubble_rect = bubble_rect
        # Always invalidate the whole slider, never just the bubble's own
        # rectangle. A partial dirty region is what let a stale bubble
        # survive inside the parent's cached graphics-effect pixmap.
        self.update()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._position_value_bubble()

    def sliderChange(self, change: QtWidgets.QAbstractSlider.SliderChange) -> None:
        super().sliderChange(change)
        if not hasattr(self, "_bubble_rect"):
            return
        if change in (
            QtWidgets.QAbstractSlider.SliderValueChange,
            QtWidgets.QAbstractSlider.SliderRangeChange,
        ):
            # Playback blocks valueChanged while it synchronizes Napari. The
            # bubble still must follow the slider's authoritative value.
            self._position_value_bubble()
            self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self.setFocus(QtCore.Qt.MouseFocusReason)
        self.setSliderDown(True)
        self.setSliderPosition(self._value_for_position(event.localPos().x()))
        self.update()
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self.isSliderDown():
            super().mouseMoveEvent(event)
            return
        self.setSliderPosition(self._value_for_position(event.localPos().x()))
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or not self.isSliderDown():
            super().mouseReleaseEvent(event)
            return
        self.setSliderPosition(self._value_for_position(event.localPos().x()))
        self.setSliderDown(False)
        self._position_value_bubble()
        self.update()
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if not self._playback_shortcuts:
            QtWidgets.QSlider.keyPressEvent(self, event)
            return
        if event.modifiers() not in (QtCore.Qt.NoModifier, QtCore.Qt.KeypadModifier):
            super().keyPressEvent(event)
            return
        key = event.key()
        if key == QtCore.Qt.Key_Space:
            if not event.isAutoRepeat():
                self.playPauseRequested.emit()
            event.accept()
            return
        if key in (QtCore.Qt.Key_A, QtCore.Qt.Key_Left):
            self.previousFrameRequested.emit()
            event.accept()
            return
        if key in (QtCore.Qt.Key_D, QtCore.Qt.Key_Right):
            self.nextFrameRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self._playback_shortcuts:
            super().wheelEvent(event)
        else:
            QtWidgets.QSlider.wheelEvent(self, event)

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        # Qt has already composed the canvas and ancestor backgrounds here.
        # Source-clearing this child punches a rectangular hole through that
        # backing store, leaving a hard seam beside the playback buttons.
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        left, right, track_y = self._track_geometry()
        text = self.palette().color(QtGui.QPalette.WindowText)
        muted = self.palette().color(QtGui.QPalette.Mid)
        track = QtCore.QRectF(left, track_y - 2.0, right - left, 4.0)
        handle = QtCore.QRectF(self._bubble_rect)
        fraction = (self.value() - self.minimum()) / max(1, self.maximum() - self.minimum())
        native = self._material.update(track, handle, self._bubble_text, fraction)
        if not native:
            self._material.paint_plain(painter, track, handle, self._bubble_text, fraction)

        knob = QtCore.QRectF(self._bubble_rect)
        range_size = max(0, self.maximum() - self.minimum())
        tick_count = min(10, range_size)
        if tick_count > 0:
            label_every = 2 if (right - left) / tick_count >= 42.0 else 0
            tick_font = QtGui.QFont(self.font())
            tick_font.setPointSizeF(max(8.0, tick_font.pointSizeF() - 2.0))
            painter.setFont(tick_font)
            for tick in range(tick_count + 1):
                index = int(round(self.minimum() + range_size * tick / tick_count))
                x = self._position_for_value(index)
                painter.setPen(QtGui.QPen(muted, 1.0))
                painter.drawLine(QtCore.QPointF(x, track_y - 5.0), QtCore.QPointF(x, track_y + 5.0))
                if tick in (0, tick_count) or not label_every or tick % label_every:
                    continue
                label_box = QtCore.QRectF(x - 24.0, track_y + 11.0, 48.0, 14.0)
                # The knob carries the live number, so a scale label it
                # covers is just clutter fighting the glass for the pixel.
                if not knob.isEmpty() and knob.adjusted(-3, -3, 3, 3).intersects(label_box):
                    continue
                label = str(self.displayed_frame_number(index))
                painter.setPen(muted)
                painter.drawText(
                    label_box,
                    QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop,
                    label,
                )

        edge_font = QtGui.QFont(self.font())
        edge_font.setBold(True)
        painter.setFont(edge_font)
        painter.setPen(text)
        end_text = str(self.displayed_frame_number(self.maximum()))
        # The moving bubble already shows the current frame. Drawing minimum at
        # the same x position left a second stale-looking "0" after dragging.
        end_width = QtGui.QFontMetrics(edge_font).horizontalAdvance(end_text) + 4
        end_box = QtCore.QRectF(self.width() - end_width - 2, track_y - 8, end_width, 16)
        if not knob.adjusted(-3, -3, 3, 3).intersects(end_box):
            painter.drawText(end_box, QtCore.Qt.AlignCenter, end_text)

        painter.end()


class SliceTimelineSlider(SequenceTimelineSlider):
    """A shorter timeline used for the spatial Z slice in 2D view."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(46)
        self.setMaximumHeight(46)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(520, 46)

    def _track_geometry(self) -> tuple[float, float, float]:
        left = 10.0
        right = max(left + 1.0, float(self.width()) - 10.0)
        return left, right, 21.0

    def displayed_frame_number(self, index: int | None = None) -> int:
        return (self.value() if index is None else int(index)) + 1

