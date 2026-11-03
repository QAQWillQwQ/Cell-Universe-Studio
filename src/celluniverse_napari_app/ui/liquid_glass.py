"""Shared liquid glass painting for every surface in the app.

Kept out of initial_state_tool so the top navigation bar can use it without
importing that module, which pulls in napari and the whole editor.
"""

from __future__ import annotations

import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from .visual_style import fancy_effects_enabled, visual_style_controller


def _image_to_array(image: QtGui.QImage) -> np.ndarray:
    """Copy one ARGB32 image into a height by width by 4 uint8 array."""

    if image.format() != QtGui.QImage.Format_ARGB32:
        image = image.convertToFormat(QtGui.QImage.Format_ARGB32)
    height = image.height()
    stride = image.bytesPerLine()
    pointer = image.constBits()
    pointer.setsize(height * stride)
    raw = np.frombuffer(pointer, dtype=np.uint8).reshape(height, stride // 4, 4)
    return raw[:, : image.width(), :].copy()


def _array_to_image(array: np.ndarray) -> QtGui.QImage:
    array = np.ascontiguousarray(array, dtype=np.uint8)
    height, width = array.shape[:2]
    image = QtGui.QImage(
        array.data, width, height, width * 4, QtGui.QImage.Format_ARGB32
    )
    # The buffer belongs to a local array, so hand back an owning copy.
    return image.copy()


def refract_backdrop(
    backdrop: QtGui.QImage,
    body: QtCore.QRectF,
    *,
    edge_gain: float = 0.34,
    centre_gain: float = 0.16,
    dispersion: float = 0.010,
) -> QtGui.QImage | None:
    """Resample what sits behind the glass the way a real lens bends it.

    This is the part a painted gradient can never fake. Sampling is pulled
    toward the middle across the centre, which magnifies, and pushed well
    past the rim in the outer ring, which compresses whatever runs underneath
    into the bright edge band that reads as thickness. Red and blue are
    sampled at slightly different strengths so the rim carries the faint
    colour split real glass has.
    """

    rect = body.toAlignedRect()
    if rect.width() < 3 or rect.height() < 3:
        return None
    if backdrop.isNull() or backdrop.width() < 2 or backdrop.height() < 2:
        return None

    source = _image_to_array(backdrop)
    height, width = source.shape[:2]
    # The backdrop is stored in device pixels while the shape is measured in
    # logical ones, so on a Retina panel the two disagree by the scale factor.
    # Sample in logical space and only convert at lookup time.
    ratio = float(backdrop.devicePixelRatio()) or 1.0
    columns = max(1, int(round(rect.width() * ratio)))
    rows = max(1, int(round(rect.height() * ratio)))
    grid_x, grid_y = np.meshgrid(
        rect.left() + (np.arange(columns, dtype=np.float32) + 0.5) / ratio,
        rect.top() + (np.arange(rows, dtype=np.float32) + 0.5) / ratio,
    )
    centre_x = float(body.center().x())
    centre_y = float(body.center().y())
    half_w = max(1.0, body.width() / 2.0)
    half_h = max(1.0, body.height() / 2.0)
    unit_x = (grid_x - centre_x) / half_w
    unit_y = (grid_y - centre_y) / half_h
    distance = np.clip(np.hypot(unit_x, unit_y), 0.0, 1.0)
    # Flat through the middle, then bending hard only near the rim.
    scale = (
        1.0
        + edge_gain * np.power(distance, 4.0)
        - centre_gain * (1.0 - distance * distance)
    )

    def sample(bent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logical_x = centre_x + (grid_x - centre_x) * bent
        logical_y = centre_y + (grid_y - centre_y) * bent
        return (
            np.clip(np.rint(logical_x * ratio).astype(np.int32), 0, width - 1),
            np.clip(np.rint(logical_y * ratio).astype(np.int32), 0, height - 1),
        )

    patch = np.zeros((rows, columns, 4), dtype=np.uint8)
    # Stored little endian, so the channels run blue, green, red, alpha.
    for channel, spread in ((2, 1.0 + dispersion), (1, 1.0), (0, 1.0 - dispersion)):
        sample_x, sample_y = sample(scale * spread)
        patch[:, :, channel] = source[sample_y, sample_x, channel]
    sample_x, sample_y = sample(scale)
    patch[:, :, 3] = source[sample_y, sample_x, 3]
    refracted = _array_to_image(patch)
    refracted.setDevicePixelRatio(ratio)
    return refracted



def widget_uses_dark_glass(widget: QtWidgets.QWidget) -> bool:
    app = QtWidgets.QApplication.instance()
    if app is not None:
        configured = str(app.property("cellGenesisTheme") or "").strip().lower()
        if configured in {"dark", "light"}:
            return configured == "dark"
    return widget.palette().color(QtGui.QPalette.Window).lightnessF() < 0.5


def paint_liquid_glass(
    painter: QtGui.QPainter,
    body: QtCore.QRectF,
    radius: float,
    *,
    dark: bool,
    backdrop: QtGui.QImage | None = None,
    tint: QtGui.QColor | None = None,
    pressed: bool = False,
) -> None:
    """Paint one piece of glass over whatever already sits behind it.

    When a ``backdrop`` is given the shape genuinely refracts it, so the fill
    on top stays nearly clear. The old version leaned on a heavy white
    gradient instead, and a gradient that looks identical whatever is behind
    it is exactly what reads as plastic.
    """

    if not fancy_effects_enabled():
        palette = QtWidgets.QApplication.palette()
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setBrush(palette.color(QtGui.QPalette.Midlight if pressed else QtGui.QPalette.Button))
        painter.setPen(QtGui.QPen(palette.color(QtGui.QPalette.Mid), 1))
        painter.drawRoundedRect(body, min(4.0, radius), min(4.0, radius))
        painter.restore()
        return
    path = QtGui.QPainterPath()
    path.addRoundedRect(body, radius, radius)

    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)

    # Float the glass with a short, soft shadow.
    painter.setPen(QtCore.Qt.NoPen)
    for spread in (3.0, 2.0, 1.0):
        painter.setBrush(QtGui.QColor(0, 0, 0, 15 if dark else 10))
        painter.drawRoundedRect(
            body.adjusted(-spread, -spread + 2.0, spread, spread + 2.0),
            radius + spread,
            radius + spread,
        )

    refracted = refract_backdrop(backdrop, body) if backdrop is not None else None
    if refracted is not None:
        painter.save()
        painter.setClipPath(path)
        painter.drawImage(body.toAlignedRect().topLeft(), refracted)
        painter.restore()

    # With real refraction underneath the body only needs a breath of white,
    # concentrated where a curved surface would actually catch light.
    fill = QtGui.QLinearGradient(body.topLeft(), body.bottomLeft())
    if refracted is not None:
        if dark:
            fill.setColorAt(0.0, QtGui.QColor(255, 255, 255, 46))
            fill.setColorAt(0.42, QtGui.QColor(220, 234, 255, 8))
            fill.setColorAt(0.66, QtGui.QColor(214, 228, 252, 6))
            fill.setColorAt(1.0, QtGui.QColor(255, 255, 255, 34))
        else:
            fill.setColorAt(0.0, QtGui.QColor(255, 255, 255, 104))
            fill.setColorAt(0.42, QtGui.QColor(255, 255, 255, 20))
            fill.setColorAt(0.66, QtGui.QColor(250, 252, 255, 16))
            fill.setColorAt(1.0, QtGui.QColor(255, 255, 255, 88))
    elif dark:
        fill.setColorAt(0.0, QtGui.QColor(255, 255, 255, 54))
        fill.setColorAt(0.38, QtGui.QColor(214, 228, 250, 16))
        fill.setColorAt(0.62, QtGui.QColor(206, 222, 248, 14))
        fill.setColorAt(1.0, QtGui.QColor(255, 255, 255, 42))
    else:
        fill.setColorAt(0.0, QtGui.QColor(255, 255, 255, 132))
        fill.setColorAt(0.40, QtGui.QColor(255, 255, 255, 62))
        fill.setColorAt(0.62, QtGui.QColor(248, 251, 255, 58))
        fill.setColorAt(1.0, QtGui.QColor(255, 255, 255, 120))
    painter.setPen(QtCore.Qt.NoPen)
    painter.setBrush(QtGui.QBrush(fill))
    painter.drawPath(path)

    # Colour picked up from the surrounding UI, pooled along the bottom where
    # a lens gathers the light it bends.
    if tint is not None and tint.alpha() > 0:
        glow = QtGui.QRadialGradient(
            QtCore.QPointF(body.center().x(), body.bottom()),
            max(body.width(), body.height()),
        )
        glow.setColorAt(0.0, tint)
        faded = QtGui.QColor(tint)
        faded.setAlpha(0)
        glow.setColorAt(1.0, faded)
        painter.setBrush(QtGui.QBrush(glow))
        painter.drawPath(path)

    if pressed:
        painter.setBrush(QtGui.QColor(255, 255, 255, 30 if dark else 48))
        painter.drawPath(path)

    # Outer rim, brightest where light would enter along the top.
    rim = QtGui.QLinearGradient(body.topLeft(), body.bottomLeft())
    if dark:
        rim.setColorAt(0.0, QtGui.QColor(255, 255, 255, 196))
        rim.setColorAt(0.5, QtGui.QColor(206, 224, 250, 74))
        rim.setColorAt(1.0, QtGui.QColor(255, 255, 255, 142))
    else:
        rim.setColorAt(0.0, QtGui.QColor(255, 255, 255, 244))
        rim.setColorAt(0.5, QtGui.QColor(255, 255, 255, 140))
        rim.setColorAt(1.0, QtGui.QColor(202, 216, 240, 206))
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.setPen(QtGui.QPen(QtGui.QBrush(rim), 1.4))
    painter.drawPath(path)

    # Inner edge gives the glass a readable thickness.
    inner = body.adjusted(1.6, 1.6, -1.6, -1.6)
    if inner.width() > 2.0 and inner.height() > 2.0:
        painter.setPen(
            QtGui.QPen(QtGui.QColor(255, 255, 255, 44 if dark else 92), 1.0)
        )
        painter.drawRoundedRect(inner, max(1.0, radius - 1.6), max(1.0, radius - 1.6))

    # Specular streak across the upper third.
    highlight = body.adjusted(
        body.width() * 0.14,
        body.height() * 0.10,
        -body.width() * 0.14,
        -body.height() * 0.62,
    )
    if highlight.width() > 1.0 and highlight.height() > 1.0:
        sheen = QtGui.QLinearGradient(highlight.topLeft(), highlight.bottomLeft())
        sheen.setColorAt(0.0, QtGui.QColor(255, 255, 255, 116 if dark else 186))
        sheen.setColorAt(1.0, QtGui.QColor(255, 255, 255, 0))
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QBrush(sheen))
        painter.drawRoundedRect(
            highlight, highlight.height() / 2.0, highlight.height() / 2.0
        )

    # A second, dimmer catch along the bottom is what stops a clear shape
    # from looking like a flat cut out hole.
    footer = body.adjusted(
        body.width() * 0.22,
        body.height() * 0.70,
        -body.width() * 0.22,
        -body.height() * 0.08,
    )
    if footer.width() > 1.0 and footer.height() > 1.0:
        under = QtGui.QLinearGradient(footer.bottomLeft(), footer.topLeft())
        under.setColorAt(0.0, QtGui.QColor(255, 255, 255, 74 if dark else 120))
        under.setColorAt(1.0, QtGui.QColor(255, 255, 255, 0))
        painter.setBrush(QtGui.QBrush(under))
        painter.drawRoundedRect(footer, footer.height() / 2.0, footer.height() / 2.0)

    painter.restore()


class GlassDragDeformation(QtCore.QObject):
    """Track drag speed so a handle can stretch the way a real one does.

    Apple's sliders let the knob lag and stretch along the direction it is
    being pulled, then settle back once the finger stops. Keeping that state
    in its own small object means both the timeline and the display sliders
    can deform without either of them owning a timer of its own.
    """

    def __init__(self, owner: QtWidgets.QWidget) -> None:
        super().__init__(owner)
        self._owner = owner
        self._amount = 0.0
        self._last_x: float | None = None
        self._timer = QtCore.QTimer(owner)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._settle)
        visual_style_controller().styleChanged.connect(self._style_changed)

    def _style_changed(self, *_args):
        if not fancy_effects_enabled():
            self._timer.stop()
            self._amount = 0.0
            self._last_x = None
            self._owner.update()

    @property
    def amount(self) -> float:
        return self._amount

    def begin(self, x: float) -> None:
        self._last_x = float(x)

    def track(self, x: float) -> None:
        if not fancy_effects_enabled():
            return
        x = float(x)
        if self._last_x is None:
            self._last_x = x
            return
        travelled = abs(x - self._last_x)
        self._last_x = x
        # Cap it hard. A knob that stretches too far stops reading as glass
        # and starts reading as rubber.
        pull = min(0.5, travelled * 0.05)
        self._amount = max(self._amount * 0.6, pull)
        if not self._timer.isActive():
            self._timer.start()

    def release(self) -> None:
        self._last_x = None
        if self._amount > 0.0 and not self._timer.isActive():
            self._timer.start()

    def _settle(self) -> None:
        self._amount *= 0.72
        if self._amount < 0.01:
            self._amount = 0.0
            self._timer.stop()
        self._owner.update()

    def apply(self, body: QtCore.QRectF) -> QtCore.QRectF:
        if self._amount <= 0.0:
            return body
        # Stretch along the pull, give back a little height so the glass
        # keeps roughly the same area.
        grow_x = body.width() * self._amount * 0.20
        shrink_y = body.height() * self._amount * 0.13
        return body.adjusted(-grow_x, shrink_y / 2.0, grow_x, -shrink_y / 2.0)


def paint_glass_tool_button(
    button: QtWidgets.QAbstractButton,
    painter: QtGui.QPainter,
    *,
    radius: float | None = None,
) -> None:
    """Glass plate behind an overlay tool button, drawn before its glyph.

    These float over the 3D canvas, so the stylesheet rectangle they used to
    sit on read as a flat chip pasted onto the scene. Giving them the same
    body as every other glass surface is what makes the overlay look like one
    material instead of a tray of separate widgets.
    """

    dark = widget_uses_dark_glass(button)
    body = QtCore.QRectF(button.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
    if not fancy_effects_enabled():
        palette = button.palette()
        checked = button.isCheckable() and button.isChecked()
        painter.save()
        painter.setBrush(palette.color(QtGui.QPalette.Midlight if button.isDown() else QtGui.QPalette.Button))
        border = palette.color(QtGui.QPalette.Highlight if checked or button.hasFocus() else QtGui.QPalette.Mid)
        painter.setPen(QtGui.QPen(border, 2 if checked or button.hasFocus() else 1))
        painter.drawRoundedRect(body, 4, 4)
        painter.restore()
        return
    if body.width() <= 2.0 or body.height() <= 2.0:
        return
    corner = radius if radius is not None else min(11.0, body.height() / 2.0)
    accent_value = button.property("toolAccent")
    accent = (
        QtGui.QColor(str(accent_value))
        if accent_value
        else button.palette().color(QtGui.QPalette.Highlight)
    )
    tint = QtGui.QColor(accent)
    checked = bool(button.isChecked()) if button.isCheckable() else False
    if not button.isEnabled():
        tint.setAlpha(18)
    elif button.isDown():
        tint.setAlpha(150)
    elif checked:
        tint.setAlpha(112)
    elif button.underMouse():
        tint.setAlpha(74)
    else:
        tint.setAlpha(34)
    paint_liquid_glass(
        painter,
        body,
        corner,
        dark=dark,
        tint=tint,
        pressed=button.isDown(),
    )
