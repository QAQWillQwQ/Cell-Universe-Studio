"""A small native glass memory orb, independent of scientific canvases."""
from __future__ import annotations

import json
import math
import weakref

from PyQt5 import QtCore, QtGui, QtWidgets

from ..runtime.memory_usage import ProcessMemory, format_memory, page_memory, process_memory
from .native_glass import NativeGlassRegion


ENABLED_KEY = "ui/memory_monitor_enabled"
POSITION_KEY = "ui/memory_monitor_position"


def snap_to_edge(position, size, screens, *, margin=8):
    """Return a contained orb position and stable screen/edge/fraction state."""
    screens = list(screens)
    if not screens:
        return QtCore.QPoint(position), {}
    center = QtCore.QPointF(position.x() + size.width() / 2, position.y() + size.height() / 2)
    def distance(item):
        rect = item[1]
        dx = max(rect.left() - center.x(), 0, center.x() - rect.right())
        dy = max(rect.top() - center.y(), 0, center.y() - rect.bottom())
        return dx * dx + dy * dy
    name, rect = min(screens, key=distance)
    left, top = rect.left() + margin, rect.top() + margin
    right = max(left, rect.right() - size.width() - margin + 1)
    bottom = max(top, rect.bottom() - size.height() - margin + 1)
    x = min(right, max(left, position.x()))
    y = min(bottom, max(top, position.y()))
    edge = min(("left", "right", "top", "bottom"), key=lambda value: {
        "left": abs(x-left), "right": abs(x-right),
        "top": abs(y-top), "bottom": abs(y-bottom)}[value])
    if edge in ("left", "right"):
        x = left if edge == "left" else right
        fraction = (y-top) / max(1, bottom-top)
    else:
        y = top if edge == "top" else bottom
        fraction = (x-left) / max(1, right-left)
    return QtCore.QPoint(x, y), {"screen": name, "edge": edge, "fraction": fraction}


def restore_position(state, size, screens, *, margin=8):
    screens = list(screens)
    if not screens:
        return QtCore.QPoint()
    name, rect = next((item for item in screens if item[0] == state.get("screen")), screens[0])
    try:
        fraction = float(state.get("fraction", .4))
        fraction = min(1., max(0., fraction)) if math.isfinite(fraction) else .4
    except (ValueError, TypeError, OverflowError):
        fraction = .4
    edge = state.get("edge", "right")
    left, top = rect.left()+margin, rect.top()+margin
    right = max(left, rect.right()-size.width()-margin+1)
    bottom = max(top, rect.bottom()-size.height()-margin+1)
    if edge in ("left", "right"):
        return QtCore.QPoint(left if edge == "left" else right, round(top+(bottom-top)*fraction))
    return QtCore.QPoint(round(left+(right-left)*fraction), top if edge == "top" else bottom)


class _SampleSignals(QtCore.QObject):
    ready = QtCore.pyqtSignal(object)


class _SampleTask(QtCore.QRunnable):
    def __init__(self, signals):
        super().__init__()
        self.signals = signals

    def run(self):
        try:
            result = process_memory()
        except Exception:
            result = ProcessMemory(None, "Unavailable")
        try:
            self.signals.ready.emit(result)
        except RuntimeError:
            pass  # The owner closed while the short OS read was in flight.


class _Details(QtWidgets.QWidget):
    def __init__(self, owner):
        super().__init__(None, QtCore.Qt.Popup | QtCore.Qt.FramelessWindowHint)
        self.owner = weakref.ref(owner)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setWindowTitle("Studio memory")
        self.setAccessibleName("Studio memory details")
        self._text = ""
        self._wrapped_lines = [""]
        self._scroll_offset = 0
        self._text_font = QtGui.QFont(self.font())
        self._text_font.setPointSize(12)
        self._line_height = math.ceil(QtGui.QFontMetrics(self._text_font).lineSpacing() * 1.15)
        self._material = NativeGlassRegion(self, role="memory_details")
        self.resize(420, 360)

    def set_text(self, text):
        if text == self._text:
            return
        self._text = text
        self.setAccessibleDescription(text)
        self._wrap_text()
        self.update()

    def _wrap_text(self):
        lines = []
        option = QtGui.QTextOption()
        option.setWrapMode(QtGui.QTextOption.WrapAtWordBoundaryOrAnywhere)
        # Leave a little room for native font metric differences. The native
        # material draws only this bounded viewport, never a clipped full list.
        width = max(1, (self.width() - 40) * .9)
        for paragraph in self._text.split("\n"):
            if not paragraph:
                lines.append("")
                continue
            layout = QtGui.QTextLayout(paragraph, self._text_font)
            layout.setTextOption(option)
            layout.beginLayout()
            while True:
                line = layout.createLine()
                if not line.isValid():
                    break
                line.setLineWidth(width)
                lines.append(paragraph[line.textStart():line.textStart()+line.textLength()].rstrip())
            layout.endLayout()
        self._wrapped_lines = lines or [""]
        self._scroll_offset = min(self._scroll_offset, self._maximum_offset())

    def _visible_rows(self):
        count = max(1, (self.height() - 40) // self._line_height)
        return max(1, count-1) if len(self._wrapped_lines) > count else count

    def _maximum_offset(self):
        return max(0, len(self._wrapped_lines)-self._visible_rows())

    def _visible_text(self):
        count = self._visible_rows()
        lines = self._wrapped_lines[self._scroll_offset:self._scroll_offset+count]
        if self._maximum_offset():
            lines = [*lines, f"Scroll  {self._scroll_offset+1}-{self._scroll_offset+len(lines)} of {len(self._wrapped_lines)}"]
        return "\n".join(lines)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._wrap_text()

    def wheelEvent(self, event):
        delta = event.pixelDelta().y()
        if delta:
            rows = max(1, round(abs(delta)/self._line_height))
        else:
            delta = event.angleDelta().y()
            rows = max(1, round(abs(delta)/120)*3)
        if delta:
            rows = min(rows, max(1, self._visible_rows()-1))
            direction = -1 if delta > 0 else 1
            self._scroll_offset = min(self._maximum_offset(), max(0, self._scroll_offset+direction*rows))
            self.update()
        # Scrolling this popup must never rotate the underlying scientific view.
        event.accept()

    def paintEvent(self, event):
        bounds = QtCore.QRectF(self.rect()).adjusted(4, 4, -4, -4)
        visible_text = self._visible_text()
        if self._material.update(bounds, text=visible_text, color="#45c9db"):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(self.palette().color(QtGui.QPalette.Window))
        painter.drawRoundedRect(bounds, 18, 18)
        painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
        painter.setFont(self._text_font)
        painter.drawText(bounds.adjusted(14, 12, -14, -12), QtCore.Qt.AlignTop | QtCore.Qt.TextWordWrap, visible_text)


class MemoryMonitor(QtWidgets.QWidget):
    """App-owned floating memory display; set_enabled also persists the choice."""
    enabledChanged = QtCore.pyqtSignal(bool)

    def __init__(self, parent, settings, pages_provider):
        flags = (QtCore.Qt.Tool | QtCore.Qt.FramelessWindowHint
                 | QtCore.Qt.WindowStaysOnTopHint | QtCore.Qt.WindowDoesNotAcceptFocus)
        super().__init__(None, flags)
        self._settings = settings
        self._pages_provider = pages_provider
        self._enabled = False
        self._shutting_down = False
        self._sampling = False
        self._usage = ProcessMemory(None, "Unavailable")
        self._press_position = None
        self._dragging = False
        self._label = "RAM"
        self.setFixedSize(88, 88)
        self.setWindowTitle("Studio memory")
        self.setAccessibleName("Studio memory. Click for details; drag to a screen edge.")
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self._material = NativeGlassRegion(self, role="memory_orb")
        self.setMask(QtGui.QRegion(self.rect().adjusted(4, 4, -4, -4), QtGui.QRegion.Ellipse))
        self.details = _Details(self)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._request_sample)
        self._signals = _SampleSignals(self)
        self._signals.ready.connect(self._sample_ready)
        app = QtWidgets.QApplication.instance()
        app.aboutToQuit.connect(self.shutdown)
        app.screenAdded.connect(self._screens_changed)
        app.screenRemoved.connect(self._screens_changed)
        if parent is not None:
            parent.destroyed.connect(self.shutdown)
        try:
            state = json.loads(str(settings.value(POSITION_KEY, "{}")))
        except (ValueError, TypeError):
            state = {}
        if not isinstance(state, dict):
            state = {}
        self.move(restore_position(state, self.size(), self._screens()))
        enabled = settings.value(ENABLED_KEY, True)
        self.set_enabled(enabled if isinstance(enabled, bool) else str(enabled).lower() not in ("0", "false", "no"))

    def _screens(self):
        return [(screen.name(), screen.availableGeometry()) for screen in QtWidgets.QApplication.screens()]

    def is_enabled(self):
        return self._enabled

    def set_enabled(self, enabled):
        enabled = bool(enabled)
        changed = enabled != self._enabled
        self._enabled = enabled
        self._settings.setValue(ENABLED_KEY, enabled)
        if enabled and not self._shutting_down:
            self.show()
            self._timer.start()
            self._request_sample()
        else:
            self._timer.stop()
            self.details.hide()
            self.hide()
        if changed:
            self.enabledChanged.emit(enabled)

    def _request_sample(self):
        if not self._enabled or self._sampling or self._shutting_down:
            return
        self._sampling = True
        QtCore.QThreadPool.globalInstance().start(_SampleTask(self._signals))

    def _sample_ready(self, usage):
        self._sampling = False
        if self._shutting_down:
            return
        self._usage = usage
        self._label = format_memory(usage.bytes)
        self.setAccessibleDescription(f"Studio RAM: {self._label}. Click for page buffer details.")
        self.update()
        if self.details.isVisible():
            self._refresh_details()

    def _refresh_details(self):
        try:
            allocation = page_memory(self._pages_provider())
        except (RuntimeError, TypeError, AttributeError):
            allocation = page_memory({})
        lines = [f"Studio RAM   {format_memory(self._usage.bytes)}", self._usage.metric,
                 "Current Studio process and its child jobs", "", "Known page buffers"]
        lines.extend(f"{name}   {format_memory(size)}" for name, size in allocation.pages.items())
        lines.append(f"Shared TIFF and buffers   {format_memory(allocation.shared_bytes)}")
        if self._usage.bytes is not None:
            if self._usage.bytes >= allocation.known_bytes:
                residual = self._usage.bytes - allocation.known_bytes
                lines.append(f"Runtime and graphics*   {format_memory(residual)}")
            else:
                lines.append("Runtime and graphics*   included in total")
        lines.extend(("", "Page values estimate known data allocations, not OS measurements per page. Shared data counted once.",
                      "*Includes Python, Qt and native graphics; some GPU allocations cannot be attributed."))
        if allocation.limited:
            lines.append("Large object list: partial buffer estimate.")
        text = "\n".join(lines)
        rect = self._details_available_geometry()
        width = max(1, min(440, rect.width()-24))
        self.details.resize(width, self.details.height())
        self.details.set_text(text)
        # Every row remains reachable on a short or scaled display. Only the
        # visible measured lines are sent to the decorative native material.
        desired_height = max(340, len(self.details._wrapped_lines)*self.details._line_height+40)
        self.details.resize(width, max(1, min(desired_height, rect.height()-24)))
        if self.details.isVisible():
            self.details.move(
                max(rect.left(), min(self.details.x(), rect.right()-self.details.width()+1)),
                max(rect.top(), min(self.details.y(), rect.bottom()-self.details.height()+1)))

    def _details_available_geometry(self):
        screen = QtWidgets.QApplication.screenAt(self.geometry().center()) or QtWidgets.QApplication.primaryScreen()
        return screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 480, 600)

    def toggle_details(self):
        if self.details.isVisible():
            self.details.hide()
            return
        self._refresh_details()
        rect = self._details_available_geometry()
        x = self.x() - self.details.width() if self.x() > rect.center().x() else self.x()+self.width()
        x = max(rect.left(), min(x, rect.right()-self.details.width()+1))
        y = max(rect.top(), min(self.y(), rect.bottom()-self.details.height()+1))
        self.details.move(x, y)
        self.details.show()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._press_position = event.globalPos()
            self._drag_origin = self.pos()
            self._dragging = False
            event.accept()

    def mouseMoveEvent(self, event):
        if self._press_position is not None:
            delta = event.globalPos()-self._press_position
            self._dragging |= delta.manhattanLength() >= QtWidgets.QApplication.startDragDistance()
            if self._dragging:
                self.details.hide()
                self.move(self._drag_origin+delta)
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._press_position is not None:
            self._press_position = None
            if self._dragging:
                position, state = snap_to_edge(self.pos(), self.size(), self._screens())
                self.move(position)
                self._settings.setValue(POSITION_KEY, json.dumps(state))
            else:
                self.toggle_details()
            event.accept()

    def _screens_changed(self, *_args):
        self.details.hide()
        position, state = snap_to_edge(self.pos(), self.size(), self._screens())
        self.move(position)
        self._settings.setValue(POSITION_KEY, json.dumps(state))

    def paintEvent(self, event):
        bounds = QtCore.QRectF(self.rect()).adjusted(5, 5, -5, -5)
        if self._material.update(bounds, text=self._label, color="#45c9db", hovered=self.underMouse(), active=True):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(self.palette().color(QtGui.QPalette.Mid))
        painter.setBrush(self.palette().color(QtGui.QPalette.Window))
        painter.drawEllipse(bounds)
        painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
        painter.drawText(bounds, QtCore.Qt.AlignCenter, self._label)

    def shutdown(self, *_args):
        if self._shutting_down:
            return
        self._shutting_down = True
        self._timer.stop()
        self._enabled = False
        self.details.hide()
        self.details._material.close()
        self.details.close()
        self._material.close()
        self.hide()
        app = QtWidgets.QApplication.instance()
        if app is not None:
            for signal, callback in ((app.aboutToQuit, self.shutdown),
                                     (app.screenAdded, self._screens_changed),
                                     (app.screenRemoved, self._screens_changed)):
                try:
                    signal.disconnect(callback)
                except (TypeError, RuntimeError):
                    pass
        self.details.deleteLater()
        self.deleteLater()

    def closeEvent(self, event):
        if not self._shutting_down:
            self.set_enabled(False)
        event.accept()
