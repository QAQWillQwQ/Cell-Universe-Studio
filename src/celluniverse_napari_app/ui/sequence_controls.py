"""Playback buttons and frame/slice sliders shared by sequence views.

The caller supplies frame identities; these widgets never load TIFFs or GT.
"""
from __future__ import annotations

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .liquid_glass import (
    GlassDragDeformation,
    paint_liquid_glass,
    widget_uses_dark_glass as _widget_uses_dark_glass,
)
from .loading_indicators import GlowProgressBar
from .value_controls import WheelSafeSlider
from .visual_style import fancy_effects_enabled


class SequenceStepButton(QtWidgets.QPushButton):
    """Compact previous or next frame button drawn as a clear triangle."""

    def __init__(self, direction: int, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.direction = -1 if direction < 0 else 1
        self.setFixedSize(34, 52)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        label = "Previous frame" if self.direction < 0 else "Next frame"
        self.setToolTip(label)
        self.setAccessibleName(label)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        color = self.palette().color(QtGui.QPalette.ButtonText)
        if not self.isEnabled():
            color.setAlpha(90)
        elif self.underMouse():
            color = self.palette().color(QtGui.QPalette.Highlight)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        center = QtCore.QPointF(self.width() / 2.0, self.height() / 2.0)
        half_width = 9.0
        half_height = 12.0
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


class SequencePlayButton(QtWidgets.QPushButton):
    """Circular playback button with play, pause, and loading glyphs."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        self._playback_state = "play"
        super().__init__("Play", parent)
        self.setFixedSize(54, 54)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self._sync_accessibility()
        self.loading_bar = GlowProgressBar(self, with_orb=True, orb_size=42)
        self.loading_bar.setMinimumWidth(0)
        self.loading_bar.setFixedSize(50, 50)
        self.loading_bar.move(2, 1)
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
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        bounds = QtCore.QRectF(3.0, 3.0, self.width() - 6.0, self.height() - 6.0)
        dark = _widget_uses_dark_glass(self)
        # The accent colour bleeding into the glass is the refraction the
        # button was missing. It brightens on hover and press so the light
        # looks like it is actually bending around the control.
        cast = self.palette().color(QtGui.QPalette.Highlight)
        cast.setAlpha(56)
        if self.underMouse() and self.isEnabled():
            cast.setAlpha(104)
        if self.isDown():
            cast.setAlpha(168)
        if not self.isEnabled():
            cast.setAlpha(24)
        paint_liquid_glass(
            painter,
            bounds,
            bounds.height() / 2.0,
            dark=dark,
            tint=cast,
            pressed=self.isDown(),
        )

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
            painter.drawRoundedRect(QtCore.QRectF(cx - 9.0, cy - 12.0, 6.0, 24.0), 2.0, 2.0)
            painter.drawRoundedRect(QtCore.QRectF(cx + 3.0, cy - 12.0, 6.0, 24.0), 2.0, 2.0)
        elif self._playback_state == "loading":
            pass  # The native animated orb child replaces the old three dots.
        else:
            painter.drawPolygon(
                QtGui.QPolygonF(
                    (
                        QtCore.QPointF(cx - 7.0, cy - 12.0),
                        QtCore.QPointF(cx + 12.0, cy),
                        QtCore.QPointF(cx - 7.0, cy + 12.0),
                    )
                )
            )


class SequenceTimelineSlider(WheelSafeSlider):
    """Timeline slider with frame ticks and start, current, and end values."""

    playPauseRequested = QtCore.pyqtSignal()
    previousFrameRequested = QtCore.pyqtSignal()
    nextFrameRequested = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(QtCore.Qt.Horizontal, parent)
        self._frame_numbers: list[int] = []
        # Keep the timeline easy to use while giving more vertical room to the viewer.
        self.setMinimumHeight(46)
        self.setTracking(True)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        # The current-frame bubble is drawn by this widget's own paintEvent.
        # It deliberately has no child overlay widget of its own: a separate
        # translucent child is a second composited surface, and this slider
        # lives inside SequenceControls, which is both a native window
        # (WA_NativeWindow, for the Cocoa glass sibling) and the source of a
        # QGraphicsDropShadowEffect. Qt renders an effect's source subtree
        # into a cached offscreen pixmap and invalidates only the sub-rect a
        # child reports dirty, so the previously drawn bubble stayed in that
        # cache and composited alongside the new one -- two frame labels on
        # one bar, surviving both update() and repaint() on the child.
        # Painting the bubble here means one widget, one surface, one bubble.
        self._bubble_text = ""
        self._bubble_rect = QtCore.QRect()
        self._deformation = GlassDragDeformation(self)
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
        self._deformation.begin(event.localPos().x())
        self.setSliderPosition(self._value_for_position(event.localPos().x()))
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self.isSliderDown():
            super().mouseMoveEvent(event)
            return
        self._deformation.track(event.localPos().x())
        self.setSliderPosition(self._value_for_position(event.localPos().x()))
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or not self.isSliderDown():
            super().mouseReleaseEvent(event)
            return
        self.setSliderPosition(self._value_for_position(event.localPos().x()))
        self.setSliderDown(False)
        self._deformation.release()
        self._position_value_bubble()
        self.update()
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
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

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        widget_painter = QtGui.QPainter(self)
        # This widget paints over translucent native glass. Clear its previous
        # backing-store pixels first or the old value bubble remains visible
        # after the handle moves (for example both frame 0 and frame 7).
        widget_painter.setCompositionMode(QtGui.QPainter.CompositionMode_Source)
        widget_painter.fillRect(self.rect(), QtCore.Qt.transparent)
        widget_painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceOver)

        # Everything under the knob goes to its own layer first. The knob then
        # has something real to bend, which is what separates glass from a
        # gradient painted to look like glass.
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
        left, right, track_y = self._track_geometry()
        active = self.palette().color(QtGui.QPalette.Highlight)
        track = self.palette().color(QtGui.QPalette.Mid)
        text = self.palette().color(QtGui.QPalette.WindowText)
        muted = self.palette().color(QtGui.QPalette.Mid)
        background = self.palette().color(QtGui.QPalette.Base)
        current_x = self._position_for_value(self.value())

        painter.setPen(QtGui.QPen(track, 2.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(right, track_y))
        painter.setPen(QtGui.QPen(active, 3.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(current_x, track_y))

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
        painter.drawText(
            QtCore.QRectF(right - 24.0, track_y - 8.0, 48.0, 16.0),
            QtCore.Qt.AlignHCenter | QtCore.Qt.AlignVCenter,
            end_text,
        )

        painter.end()

        # Bar first, then the knob refracting the bar that is now behind it.
        widget_painter.drawImage(0, 0, layer)
        widget_painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self._paint_value_knob(widget_painter, layer, track_y, active)

    def _paint_value_knob(
        self,
        painter: QtGui.QPainter,
        layer: QtGui.QImage,
        track_y: float,
        active: QtGui.QColor,
    ) -> None:
        """Draw the glass handle carrying the current frame number.

        This shares the slider's one paintEvent, so the knob cannot outlive
        the surface it was drawn on: the whole widget rect is repainted every
        time, and the previous position is overwritten rather than left
        behind in a separate child surface or a cached effect pixmap.
        """

        if not self._bubble_rect or self._bubble_rect.isEmpty():
            return
        dark = _widget_uses_dark_glass(self)
        body = QtCore.QRectF(self._bubble_rect)
        if self.isSliderDown():
            body = body.adjusted(-1.0, -1.0, 1.0, 1.0)
        body = self._deformation.apply(body)
        radius = body.height() / 2.0

        cast = QtGui.QColor(active)
        cast.setAlpha(72 if self.isSliderDown() else 46)
        paint_liquid_glass(
            painter,
            body,
            radius,
            dark=dark,
            backdrop=layer,
            tint=cast,
            pressed=self.isSliderDown(),
        )

        knob_font = QtGui.QFont(self.font())
        knob_font.setBold(True)
        painter.setFont(knob_font)
        # Dark glass stays translucent, so the number needs a legible shadow
        # rather than a solid plate behind it.
        if fancy_effects_enabled():
            painter.setPen(QtGui.QColor(0, 0, 0, 120 if dark else 46))
            painter.drawText(
                body.adjusted(0.0, 1.0, 0.0, 1.0),
                QtCore.Qt.AlignCenter,
                self._bubble_text,
            )
            painter.setPen(
                QtGui.QColor(255, 255, 255, 246) if dark else QtGui.QColor(23, 32, 51)
            )
        else:
            painter.setPen(self.palette().color(QtGui.QPalette.ButtonText))
        painter.drawText(body, QtCore.Qt.AlignCenter, self._bubble_text)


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

