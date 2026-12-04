"""Qt rendition of the Home aurora for windows without the native renderer."""
import math

from PyQt5 import QtCore, QtGui


def _phase(seconds, period):
    return (1 - math.cos(seconds * math.pi / period)) / 2


def paint_aurora(painter, rect, seconds):
    # The light field contains only broad gradients. Interpolate a small image
    # and draw the fine grid at window resolution to keep large windows smooth.
    size = QtCore.QSizeF(rect.size()).scaled(320, 320, QtCore.Qt.KeepAspectRatio).toSize()
    field = QtGui.QImage(max(1, size.width()), max(1, size.height()), QtGui.QImage.Format_RGB32)
    light = QtGui.QPainter(field)
    light.scale(field.width(), field.height())
    bounds = QtCore.QRectF(0, 0, 1, 1)
    base = QtGui.QLinearGradient(0, 0, 1, 1)
    base.setColorAt(0, QtGui.QColor("#000000"))
    base.setColorAt(1, QtGui.QColor("#0a0520"))
    light.fillRect(bounds, base)

    drift = _phase(seconds, 25)
    brightness = 1 + .2 * (1 - abs(2 * drift - 1))
    modes = QtGui.QPainter
    lights = (
        # Starting center, middle/end offsets, falloff, color, opacity and blend.
        (.50, .80, 0, .15, .15, 0, .65, "#32cd32", .60, modes.CompositionMode_HardLight),
        (.80, .50, .05, .10, -.10, -.05, .70, "#00bfff", .70, modes.CompositionMode_Screen),
        (.20, .30, -.10, -.05, .05, .10, .60, "#8a2be2", .45, modes.CompositionMode_SourceOver),
        (.20, .30, -.10, -.05, .05, .10, .60, "#8a2be2", .80, modes.CompositionMode_Overlay),
    )
    for x, y, mx, my, ex, ey, radius, source, strength, blend in lights:
        first, second = min(2 * drift, 1), max(2 * drift - 1, 0)
        x += mx * first + (ex - mx) * second
        y += my * first + (ey - my) * second
        hue, saturation, value, _ = QtGui.QColor(source).getHsvF()
        color = QtGui.QColor.fromHsvF((hue + drift / 6) % 1, saturation, min(1, value * brightness), strength)
        glow = QtGui.QRadialGradient(x, y, radius)
        glow.setColorAt(0, color)
        color.setAlpha(0)
        glow.setColorAt(1, color)
        light.setCompositionMode(blend)
        light.fillRect(bounds, glow)
    light.setCompositionMode(QtGui.QPainter.CompositionMode_SourceOver)
    pulse = math.sin(seconds * math.pi / 8) ** 2
    edge = QtGui.QRadialGradient(.5, .5, math.sqrt(.5) * (1 + .05 * pulse))
    edge.setColorAt(.7, QtGui.QColor(10, 5, 32, 0))
    edge.setColorAt(1., QtGui.QColor(10, 5, 32, round(230 * (.8 - .3 * pulse))))
    light.fillRect(bounds, edge)
    light.end()

    painter.save()
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
    painter.drawImage(rect, field)
    # Integer periods make the 20-second diagonal scroll loop without a seam.
    for direction, spacing, alpha in ((1, 40, 5), (-1, 60, 8)):
        period = spacing * math.sqrt(2)
        travel = round((rect.width() - direction * rect.height()) / period)
        shift = (-seconds / 20 * travel % 1) * period
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, alpha), 1))
        top_x = shift - math.ceil(rect.height() / period) * period
        lines = []
        while top_x < rect.width() + rect.height():
            lines.append(QtCore.QLineF(top_x, 0, top_x + direction * rect.height(), rect.height()))
            top_x += period
        painter.drawLines(lines)
    painter.restore()


def paint_gradient(p, rect, key, seconds):
    p.save()
    p.scale(rect.width() / 600, rect.height() / 600)
    if key == "violet":
        phase = seconds * math.tau / 24
        field = QtGui.QRadialGradient(600*(.76+.19*math.cos(phase)), 600*(.57+.29*math.sin(phase)), 630)
        stops = enumerate(("#7de052", "#1f9452", "#264f42", "#401766", "#1f0a3b"))
        stops = [(i/4, color) for i, color in stops]
    else:
        field = QtGui.QRadialGradient(600, 642, 900)
        stops = [(0., "#ff89cc"), (.30, "#9cb8ec"), (.60, "#00ffee"), (1., "#62c2fe")]
    for stop, color in stops:
        field.setColorAt(stop, QtGui.QColor(color))
    p.fillRect(QtCore.QRectF(0, 0, 600, 600), field)
    p.restore()
