"""Home's layered page launcher and its keyboard-accessible Qt renderer."""

from functools import lru_cache
import json
import math
import time

from PyQt5 import QtCore, QtGui, QtSvg, QtWidgets, sip

from .._locations import RESOURCE_ROOT
from . import native_home_glass
from .navigation import PAGE_APPEARANCE, paint_page_icon
from .native_glass import _has_cocoa_window, glass_effects_enabled
from .visual_style import fancy_effects_enabled, visual_style_controller

PAGES = (
    ("initializer", "Cell Initializer"),
    ("gallery", "Gallery"),
    ("lineage_creator", "Lineage Creator"),
    ("monitor", "Algorithm Monitor"),
    ("diagnostics", "Diagnostics"),
    ("video", "Video Export"),
)
_FRACTIONS = (.83, .72, .61, .50, .39, .28)
_BOARD = 600
_STAGGER_MS = 200
_DURATION_MS = 1000 + _STAGGER_MS * (len(PAGES) - 1)
Rect = QtCore.QRectF
Point = QtCore.QPointF


def _ease(t):
    return QtCore.QEasingCurve(QtCore.QEasingCurve.InOutSine).valueForProgress(max(0., min(1., t)))


def _plate(side):
    """Reference corner radii, including the deep sweep at lower right."""
    path = QtGui.QPainterPath(Point(.10 * side, 0))
    path.lineTo(.87 * side, 0)
    path.quadTo(side, 0, side, .12 * side)
    path.lineTo(side, .25 * side)
    path.cubicTo(side, .665 * side, .812 * side, side, .58 * side, side)
    path.lineTo(0, side)
    path.lineTo(0, .10 * side)
    path.quadTo(0, 0, .10 * side, 0)
    path.closeSubpath()
    return path


@lru_cache(maxsize=1)
def _wordmark():
    """Load the very same two rows and six separate Studio glyphs as the splash."""
    script = (RESOURCE_ROOT / "startup_floating" / "glyphs.js").read_text(encoding="utf-8")
    glyphs = json.loads(script.split("window.floatingGlyphs = ", 1)[1].strip().rstrip(";"))["letters"]
    result = []
    for group in [glyphs[:12], *([glyph] for glyph in glyphs[12:])]:
        bounds = Rect()
        paths = []
        for index, glyph in enumerate(group):
            gap = 65 if index >= 4 else 0
            bounds = bounds.united(Rect(*glyph["bounds"]).translated(gap, 0))
            paths.append(f'<path transform="translate({gap})" d="{glyph["d"]}" fill-rule="evenodd"/>')
        view_box = f"{bounds.x()} {bounds.y()} {bounds.width()} {bounds.height()}"
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}">'
               '<g fill="#f7ffff" stroke="#32677a" stroke-opacity=".65" stroke-width="2">'
               + "".join(paths) + "</g></svg>")
        result.append((bounds, QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode("ascii")))))
    return result


def _row_transform(bounds, target):
    scale = min(target.width() / bounds.width(), target.height() / bounds.height())
    transform = QtGui.QTransform()
    transform.translate(target.center().x(), target.center().y())
    transform.scale(scale, scale)
    transform.translate(-bounds.center().x(), -bounds.center().y())
    return transform


class _PageButton(QtWidgets.QAbstractButton):
    """A real accessible action. Its parent paints and routes the curved hit area."""

    def __init__(self, card, index):
        super().__init__(card)
        self.card, self.index = card, index
        key, name = PAGES[index]
        self.setText(name)
        self.setAccessibleName(name)
        self.setObjectName("HomeLayer_" + key)
        self.setFocusPolicy(QtCore.Qt.TabFocus)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground)
        self.clicked.connect(lambda: card.open_page(key))

    def paintEvent(self, event):
        pass  # Focus, label and symbol are painted within the plate's own path.

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if event.reason() != QtCore.Qt.ActiveWindowFocusReason:
            self.card._pointer = None
            self.card._keyboard = self.index
            self.card._target()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if not sip.isdeleted(self.card):
            self.card._keyboard = None
            self.card._target()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (QtCore.Qt.Key_Up, QtCore.Qt.Key_Left, QtCore.Qt.Key_Down, QtCore.Qt.Key_Right):
            step = -1 if key in (QtCore.Qt.Key_Up, QtCore.Qt.Key_Left) else 1
            self.card.buttons[(self.index + step) % len(PAGES)].setFocus(QtCore.Qt.TabFocusReason)
        elif key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.click()
        else:
            super().keyPressEvent(event)


class LayeredHomeCard(QtWidgets.QWidget):
    def __init__(self, open_page, parent=None):
        super().__init__(parent)
        self.violet = True
        self._flow = QtCore.QTimer(self)
        self._flow.setInterval(33)
        self._flow.timeout.connect(self.update)
        self.open_page = open_page
        self.setObjectName("LayeredHomeCard")
        self.setAccessibleName("Cell Universe Studio")
        self.setMouseTracking(True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self._native = False
        self._retry_native = QtCore.QTimer(self)
        self._retry_native.setSingleShot(True)
        self._retry_native.timeout.connect(self._sync_renderer)
        self._pointer = self._keyboard = self._pressed = None
        self._inside = self._expanded = False
        self._hot = None
        self._amount = 0.
        self._reveal = QtCore.QVariantAnimation(self)
        self._reveal.valueChanged.connect(self._advance)
        self._tints = [0.] * len(PAGES)
        self._fades = []
        for index in range(len(PAGES)):
            fade = QtCore.QVariantAnimation(self)
            fade.valueChanged.connect(lambda value, idx=index: self._tint(idx, value))
            self._fades.append(fade)
        self.buttons = tuple(_PageButton(self, i) for i in range(len(PAGES)))
        self._paths = [_plate(fraction * _BOARD) for fraction in _FRACTIONS]
        self._border = QtGui.QPainterPath()
        self._border.addRect(Rect(0, 0, _BOARD, _BOARD))
        visual_style_controller().styleChanged.connect(self._sync_renderer)

    def sizeHint(self):
        return QtCore.QSize(720, 595)

    def minimumSizeHint(self):
        return QtCore.QSize(260, 260)

    def card_rect(self):
        return Rect(self.rect())

    def _board_point(self, position):
        rect = self.card_rect()
        return Point((position.x()-rect.x()) * _BOARD / max(1.,rect.width()),
                     (position.y()-rect.y()) * _BOARD / max(1.,rect.height()))

    def _offset(self, index):
        side = _FRACTIONS[index] * _BOARD
        progress = _ease((self._amount - index * _STAGGER_MS) / 1000)
        return Point(-side * (1. - progress), _BOARD - side * progress)

    def page_at(self, position):
        point = self._board_point(position)
        if self._border.contains(point):
            for i in reversed(range(len(PAGES))):
                if self._paths[i].contains(point - self._offset(i)):
                    return PAGES[i][0]
        return None

    def _sync_renderer(self, *_):
        if not self.isVisible():
            return
        if _has_cocoa_window():
            if self._native and not glass_effects_enabled():
                native_home_glass.remove(self)
                self._native = False
            elif not self._native and glass_effects_enabled():
                self._native = native_home_glass.install(self, PAGES, self.open_page)
        self.set_home_palette(self.violet)
        self.setFocusPolicy(QtCore.Qt.TabFocus if self._native else QtCore.Qt.NoFocus)
        for button in self.buttons:
            button.setVisible(not self._native)
        self.update()

    def set_home_palette(self, violet):
        self.violet = violet
        if self._native:
            native_home_glass.set_palette(self, violet)
        if violet and not self._native and self.isVisible() and fancy_effects_enabled():
            self._flow.start()
        else:
            self._flow.stop()
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_renderer()
        # Cocoa may attach the parent window at the end of the first show cycle.
        if not self._native and _has_cocoa_window() and glass_effects_enabled():
            self._retry_native.start(0)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if self._native and event.reason() != QtCore.Qt.ActiveWindowFocusReason:
            index = len(PAGES) - 1 if event.reason() == QtCore.Qt.BacktabFocusReason else 0
            native_home_glass.set_focus_index(self, index)

    def focusOutEvent(self, event):
        if self._native:
            native_home_glass.set_focus_index(self, -1)
        super().focusOutEvent(event)

    def focusNextPrevChild(self, forward):
        if self._native and self.hasFocus():
            current = native_home_glass.focus_index(self)
            if current is not None:
                index = current + (1 if forward else -1)
                if 0 <= index < len(PAGES):
                    native_home_glass.set_focus_index(self, index)
                    return True
        return super().focusNextPrevChild(forward)

    def keyPressEvent(self, event):
        current = native_home_glass.focus_index(self) if self._native else None
        if current is not None:
            key = event.key()
            if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter, QtCore.Qt.Key_Space):
                self.open_page(PAGES[current][0])
                return
            if key in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Up, QtCore.Qt.Key_Right, QtCore.Qt.Key_Down):
                step = -1 if key in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Up) else 1
                native_home_glass.set_focus_index(self, (current + step) % len(PAGES))
                return
        super().keyPressEvent(event)

    def hideEvent(self, event):
        self._flow.stop()
        self._retry_native.stop()
        if self._native:
            native_home_glass.remove(self)
            self._native = False
        self._reveal.stop()
        for fade in self._fades:
            fade.stop()
        self._pointer = self._keyboard = self._pressed = self._hot = None
        self._inside = self._expanded = False
        self._amount = 0.
        self._tints = [0.] * len(PAGES)
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Reserve distinct accessibility frames along the six exposed top edges.
        rect = self.card_rect()
        for button, fraction in zip(self.buttons, _FRACTIONS):
            width = fraction * rect.width()
            band = Rect(rect.left() + width * .07, rect.bottom() - width,
                        width * .9, rect.height() * .104)
            button.setGeometry(band.toAlignedRect())

    def _target(self):
        if self._native or not self.isVisible():
            return
        expanded = self._inside or self._keyboard is not None
        if expanded != self._expanded:
            self._expanded = expanded
            self._reveal.stop()
            end = float(_DURATION_MS if expanded else 0.)
            if fancy_effects_enabled():
                self._reveal.setStartValue(self._amount)
                self._reveal.setEndValue(end)
                self._reveal.setDuration(max(1, round(abs(end - self._amount))))
                self._reveal.start()
            else:
                self._advance(end)
        self._hover()

    def _advance(self, value):
        self._amount = float(value)
        self._hover()
        self.update()

    def _tint(self, index, value):
        self._tints[index] = float(value)
        self.update()

    def _hover(self):
        key = self.page_at(self._pointer) if self._pointer is not None else None
        hot = next((i for i, page in enumerate(PAGES) if key == page[0]), self._keyboard)
        self.setCursor(QtCore.Qt.PointingHandCursor if key else QtCore.Qt.ArrowCursor)
        if self._hot == hot:
            return
        previous, self._hot = self._hot, hot
        for index in (previous, hot):
            if index is None:
                continue
            fade = self._fades[index]
            fade.stop()
            end = 1. if index == hot else 0.
            if fancy_effects_enabled():
                fade.setStartValue(self._tints[index])
                fade.setEndValue(end)
                fade.setDuration(max(1, round(480 * abs(end - self._tints[index]))))
                fade.start()
            else:
                self._tint(index, end)
        self.update()

    def _track(self, position):
        self._pointer = Point(position)
        self._inside = self._border.contains(self._board_point(position))
        self._target()

    def enterEvent(self, event):
        super().enterEvent(event)
        if not self._native:
            self._track(self.mapFromGlobal(QtGui.QCursor.pos()))

    def mouseMoveEvent(self, event):
        if not self._native:
            self._track(event.localPos())
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self._pointer = None
        self._inside = False
        self._target()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if not self._native and event.button() == QtCore.Qt.LeftButton:
            self._track(event.localPos())
            self._pressed = self.page_at(event.localPos())
            self.update()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if not self._native and event.button() == QtCore.Qt.LeftButton:
            key, self._pressed = self._pressed, None
            self.update()
            event.accept()
            if key and key == self.page_at(event.localPos()):
                self.open_page(key)
        else:
            super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        if self._native:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = self.card_rect()
        p.translate(rect.topLeft())
        p.scale(rect.width() / _BOARD, rect.height() / _BOARD)
        p.setClipPath(self._border)
        if self.violet:
            phase = time.monotonic() * math.tau / 24 if self._flow.isActive() else 0
            field = QtGui.QRadialGradient(600*(.76+.19*math.cos(phase)), 600*(.57+.29*math.sin(phase)), 630)
            stops = enumerate(("#7de052", "#1f9452", "#264f42", "#401766", "#1f0a3b"))
            stops = [(i/4, color) for i, color in stops]
        else:
            field = QtGui.QRadialGradient(600, 642, 900)
            stops = [(0., "#ff89cc"), (.30, "#9cb8ec"), (.60, "#00ffee"), (1., "#62c2fe")]
        for stop, color in stops:
            field.setColorAt(stop, QtGui.QColor(color))
        p.fillPath(self._border, field)
        for i, fraction in enumerate(_FRACTIONS):
            offset = self._offset(i)
            if offset.y() >= _BOARD:
                continue
            p.save()
            p.translate(offset)
            self._paint_plate(p, i, fraction * _BOARD)
            p.restore()
        self._paint_title(p)
        p.end()

    def _paint_plate(self, p, index, side):
        key, name = PAGES[index]
        path = self._paths[index]
        pressed = self._pressed == key and self._hot == index
        p.fillPath(path.translated(-2, 4), QtGui.QColor(23, 60, 85, 30))
        p.fillPath(path, QtGui.QColor(241, 255, 255, 112))
        tint = self._tints[index]
        if tint:
            color = QtGui.QColor(PAGE_APPEARANCE[key][1])
            sheen = QtGui.QRadialGradient(.30 * side, 1.07 * side, 1.25 * side)
            sheen.setColorAt(0., color.lighter(157))
            sheen.setColorAt(.60, color)
            sheen.setColorAt(1., color.darker(135))
            p.setOpacity(tint)
            p.fillPath(path, sheen)
            p.setOpacity(1.)
        p.strokePath(path, QtGui.QPen(QtGui.QColor(255, 255, 255, 235), 3. if pressed else 1.8))
        if pressed:
            p.fillPath(path, QtGui.QColor(10, 39, 53, 40))
        if self._keyboard == index:
            p.strokePath(path, QtGui.QPen(QtGui.QColor("#204860"), 2., QtCore.Qt.DashLine))
        sx, sy = p.transform().m11(), p.transform().m22()
        unit = min(sx, sy)
        p.scale(unit/sx, unit/sy)
        side *= sx/unit
        font = QtGui.QFont(self.font())
        font.setPixelSize(17)
        font.setWeight(QtGui.QFont.DemiBold)
        p.setFont(font)
        ink = QtGui.QColor("#17354d")
        p.setPen(ink)
        icon = 21
        edge = min(30, side * .08)
        label = Rect(edge, 5, side - edge * 2 - icon - 8, 42)
        p.drawText(label, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, name)
        p.save()
        p.translate(side - edge - icon, 26 - icon / 2)
        p.scale(icon / 18, icon / 18)
        p.setPen(QtGui.QPen(ink, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
        p.setBrush(QtCore.Qt.NoBrush)
        paint_page_icon(p, key)
        p.restore()

    def _paint_title(self, p):
        sx, sy = p.transform().m11(), p.transform().m22()
        unit = min(sx, sy)
        p.scale(unit/sx, unit/sy)
        w, h = _BOARD*sx/unit, _BOARD*sy/unit
        top, *studio = _wordmark()
        t = _ease(self._amount / 600.)
        bounds, vector = top
        top_target = Rect(0, 0, _BOARD * (.72 - .25 * t), _BOARD)
        top_target.moveCenter(Point(w/2, h*(259 - 204*t)/_BOARD))
        vector.render(p, _row_transform(bounds, top_target).mapRect(bounds))
        row = Rect()
        for glyph, _ in studio:
            row = row.united(glyph)
        rest = _row_transform(row, Rect(w/2-126, h*.61-55, 252, 110))
        for i, (glyph, vector) in enumerate(studio):
            initial = rest.mapRect(glyph)
            final = _row_transform(glyph, Rect(w*.93-26.5, h*(284+i*50)/_BOARD-21, 53, 42)).mapRect(glyph)
            origin = initial.topLeft() * (1. - t) + final.topLeft() * t
            size = initial.size() * (1. - t) + final.size() * t
            vector.render(p, Rect(origin, size))
