"""System glass decoration for timelines; Qt remains the input owner."""
from __future__ import annotations

import weakref

from PyQt5 import QtCore, QtGui

from .native_glass import NativeGlassRegion


class NativeTimelineMaterial:
    """Reuse two AppKit regions without creating native Qt canvas children.

    The rail and numbered handle use NSGlassEffectView on macOS 26. Elsewhere
    the caller draws a plain control, with no synthetic glass or refraction.
    """

    def __init__(self, slider):
        self._slider_ref = weakref.ref(slider)
        self.track = NativeGlassRegion(slider, role="timeline_track")
        self.handle = NativeGlassRegion(slider, role="timeline_handle")

    @property
    def slider(self):
        return self._slider_ref()

    def update(self, track, handle, text, fraction):
        slider = self.slider
        color = slider.palette().color(QtGui.QPalette.Highlight)
        details = {"fraction": min(1.0, max(0.0, float(fraction)))}
        track_active = self.track.update(track, color=color, details=details)
        handle_active = self.handle.update(
            handle, text=text, color=color, active=True,
            hovered=slider.underMouse(), pressed=slider.isSliderDown(),
            details={"fontSize": max(10.0, slider.font().pointSizeF())},
        )
        # Do not mix half a native control with half a painted control if a
        # region cannot be installed. Retrying on the next paint is harmless.
        if track_active != handle_active:
            self.track.hide()
            self.handle.hide()
        return track_active and handle_active

    def paint_plain(self, painter, track, handle, text, fraction):
        """Accessible, flat fallback for Minimal mode and older systems."""
        palette = self.slider.palette()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(palette.color(QtGui.QPalette.Mid))
        painter.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        fill = QtCore.QRectF(track)
        fill.setWidth(track.width() * min(1.0, max(0.0, float(fraction))))
        painter.setBrush(palette.color(QtGui.QPalette.Highlight))
        painter.drawRoundedRect(fill, track.height() / 2, track.height() / 2)
        painter.setPen(palette.color(QtGui.QPalette.Mid))
        painter.setBrush(palette.color(QtGui.QPalette.Button))
        painter.drawRoundedRect(handle, handle.height() / 2, handle.height() / 2)
        font = QtGui.QFont(self.slider.font())
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(palette.color(QtGui.QPalette.ButtonText))
        painter.drawText(handle, QtCore.Qt.AlignCenter, text)
