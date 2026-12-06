"""Native playback of a CPU reconstruction of the supplied CSS orb.

The transparent frames preserve the source mask, blur, motion and hue rules;
browser filter compositing may differ. No browser, OpenGL context or scientific
import is needed at runtime. Visible widgets share one clock and a bounded cache.
"""
from __future__ import annotations

from .._locations import RESOURCE_ROOT as PACKAGE_RESOURCE_ROOT

from contextlib import contextmanager
from collections import OrderedDict
import json
import math
from pathlib import Path
import time
import weakref
import zipfile

from PyQt5 import QtCore, QtGui, QtWidgets
from .visual_style import fancy_effects_enabled, visual_style_controller

RESOURCE_ROOT = PACKAGE_RESOURCE_ROOT / "loader"
_STORE = None
_CLOCK = None


class _FrameStore:
    cache_limit = 12

    def __init__(self):
        metadata = json.loads((RESOURCE_ROOT / "orb_metadata.json").read_text(encoding="utf-8"))
        self.frame_count = int(metadata["frame_count"])
        self.fps = float(metadata["fps"])
        if self.frame_count <= 0 or self.fps <= 0:
            raise ValueError("Invalid loader animation metadata")
        self.archive = zipfile.ZipFile(RESOURCE_ROOT / "orb_frames.zip")
        self.cache = OrderedDict()

    def image(self, seconds):
        index = int(seconds * self.fps) % self.frame_count
        if index not in self.cache:
            frame = QtGui.QImage.fromData(self.archive.read(f"frame_{index:03d}.png"), "PNG")
            if frame.isNull():
                raise ValueError(f"Loader frame {index} could not be decoded")
            self.cache[index] = frame
            while len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]


def frame_store():
    global _STORE
    if _STORE is None:
        _STORE = _FrameStore()
    return _STORE


class _AnimationClock(QtCore.QObject):
    def __init__(self, app):
        super().__init__(app)
        self.epoch = time.monotonic()
        self.widgets = {}
        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)
        app.aboutToQuit.connect(self.timer.stop)

    def seconds(self):
        return time.monotonic() - self.epoch

    def watch(self, widget):
        if not fancy_effects_enabled():
            self.unwatch(widget)
            return
        key = id(widget)
        if key not in self.widgets:
            self.widgets[key] = weakref.ref(widget)
        if not self.timer.isActive():
            self.timer.start()

    def unwatch(self, widget):
        self.widgets.pop(id(widget), None)
        if not self.widgets:
            self.timer.stop()

    def tick(self):
        if not fancy_effects_enabled():
            self.widgets.clear()
            self.timer.stop()
            return
        for key, reference in tuple(self.widgets.items()):
            widget = reference()
            try:
                if widget is None or not widget.isVisible():
                    self.widgets.pop(key, None)
                else:
                    widget.update()
            except RuntimeError:  # A dialog may have been deleted by its owner.
                self.widgets.pop(key, None)
        if not self.widgets:
            self.timer.stop()


def animation_clock():
    global _CLOCK
    app = QtWidgets.QApplication.instance()
    if app is None:
        raise RuntimeError("Create QApplication before a loader")
    try:
        valid = _CLOCK is not None and _CLOCK.parent() is app
    except RuntimeError:
        valid = False
    if not valid:
        _CLOCK = _AnimationClock(app)
    return _CLOCK


def _watch(widget, active):
    clock = animation_clock()
    if active and fancy_effects_enabled():
        clock.watch(widget)
    else:
        clock.unwatch(widget)


def _hue_color(color, degrees):
    """CSS hue-rotate matrix (not HSV hue), shared with the orb's 6 s cycle."""
    source = QtGui.QColor(color)
    r, g, b = source.redF(), source.greenF(), source.blueF()
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    channels = (
        (.213 + c * .787 - s * .213) * r + (.715 - c * .715 - s * .715) * g + (.072 - c * .072 + s * .928) * b,
        (.213 - c * .213 + s * .143) * r + (.715 + c * .285 + s * .140) * g + (.072 - c * .072 - s * .283) * b,
        (.213 - c * .213 - s * .787) * r + (.715 - c * .715 + s * .715) * g + (.072 + c * .928 + s * .072) * b,
    )
    return QtGui.QColor.fromRgbF(*(max(0., min(1., value)) for value in channels), source.alphaF())


def _hue(seconds):
    position = seconds % 6 / 1.2
    segment = min(4, int(position))
    easing = QtCore.QEasingCurve(QtCore.QEasingCurve.BezierSpline)
    easing.addCubicBezierSegment(QtCore.QPointF(.42, 0), QtCore.QPointF(.58, 1), QtCore.QPointF(1, 1))
    fraction = easing.valueForProgress(position - segment)
    angles = (0, -30, -60, -90, -45, 0)
    return angles[segment] + (angles[segment + 1] - angles[segment]) * fraction


class OrbWidget(QtWidgets.QWidget):
    def __init__(self, parent=None, size=160):
        super().__init__(parent)
        self._orb_size = size
        self.setFixedSize(size if fancy_effects_enabled() else 0, size if fancy_effects_enabled() else 0)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setAccessibleName("Animated loading orb")
        self.asset_error = ""
        visual_style_controller().styleChanged.connect(self._visual_style_changed)

    def _visual_style_changed(self, *_args):
        fancy = fancy_effects_enabled()
        size = self._orb_size if fancy else 0
        self.setFixedSize(size, size)
        _watch(self, fancy and self.isVisible())
        self.updateGeometry()
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        _watch(self, True)

    def hideEvent(self, event):
        _watch(self, False)
        super().hideEvent(event)

    def paintEvent(self, event):
        if not fancy_effects_enabled():
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        try:
            frame = frame_store().image(animation_clock().seconds())
            painter.drawImage(QtCore.QRectF(self.rect()), frame)
            self.asset_error = ""
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            # A missing asset is a visible development error, not permission
            # to hide broken packaging behind a different animation.
            self.asset_error = str(exc)
            painter.setPen(QtGui.QColor("#ff7794"))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, "Loading animation unavailable")


class GlowProgressBar(QtWidgets.QProgressBar):
    def __init__(self, parent=None, with_orb=False, orb_size=160):
        super().__init__(parent)
        self.setTextVisible(True)
        self._orb_size = orb_size
        self._native_loader = None
        self.orb_widget = OrbWidget(self, size=orb_size) if with_orb else None
        self.setFixedHeight(orb_size + 36 if with_orb else 36)
        self.setMinimumWidth(100)
        self.setAccessibleName("Loading progress")
        visual_style_controller().styleChanged.connect(self._visual_style_changed)
        self._visual_style_changed()
        if self.orb_widget is not None:
            from .native_loader import NativeLoader
            self._native_loader = NativeLoader(self)
            # QProgressDialog changes its bar from C++, bypassing Python's
            # setValue override. The Qt signal still carries real progress.
            self.valueChanged.connect(self._sync_native_loader)

    def _sync_native_loader(self):
        if self._native_loader is not None:
            self._native_loader.synchronize()

    def setRange(self, minimum, maximum):
        super().setRange(minimum, maximum)
        self._sync_native_loader()

    def setValue(self, value):
        super().setValue(value)
        self._sync_native_loader()

    def _visual_style_changed(self, *_args):
        fancy = fancy_effects_enabled()
        if self.orb_widget is not None:
            self.orb_widget.setVisible(fancy)
        self.setFixedHeight(self._orb_size + 36 if fancy and self.orb_widget is not None else 36)
        # The native busy animation remains functional without the shared
        # decorative orb/hue clock. Explicit solid colors avoid platform gloss.
        self.setStyleSheet("" if fancy else """
            QProgressBar { background: palette(base); color: palette(text);
                border: 1px solid palette(mid); border-radius: 3px;
                padding: 0; text-align: center; }
            QProgressBar::chunk { background: palette(highlight); border-radius: 2px; }
        """)
        _watch(self, fancy and self.isVisible())
        self.updateGeometry()
        self._sync_native_loader()
        self.update()

    def sizeHint(self):
        return QtCore.QSize(320, self.height())

    def showEvent(self, event):
        super().showEvent(event)
        _watch(self, True)
        self._sync_native_loader()

    def hideEvent(self, event):
        _watch(self, False)
        super().hideEvent(event)
        self._sync_native_loader()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.orb_widget:
            self.orb_widget.move((self.width() - self.orb_widget.width()) // 2, 0)
        self._sync_native_loader()

    def progress_fraction(self):
        if self.minimum() == self.maximum():
            return None
        return max(0., min(1., (self.value() - self.minimum()) / (self.maximum() - self.minimum())))

    def paintEvent(self, event):
        if self._native_loader is not None and self._native_loader.active:
            return  # AppKit glass and Core Animation own every loader pixel.
        if not fancy_effects_enabled():
            super().paintEvent(event)
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        seconds = animation_clock().seconds()
        first, second = (_hue_color(color, _hue(seconds)) for color in ("#ffbf48", "#be4a1d"))
        track = QtCore.QRectF(9, self.height() - 15, max(1, self.width() - 18), 5)
        painter.setPen(QtCore.Qt.NoPen)
        dark = self.palette().color(QtGui.QPalette.Window).lightness() < 128
        painter.setBrush(QtGui.QColor(255, 255, 255, 30) if dark else QtGui.QColor(35, 25, 45, 28))
        painter.drawRoundedRect(track, 2.5, 2.5)
        fraction = self.progress_fraction()
        if fraction is None:
            width = track.width() * .24
            offset = (math.sin(seconds * math.pi) + 1) / 2 * (track.width() - width)
            fill = QtCore.QRectF(track.left() + offset, track.top(), width, track.height())
        else:
            fill = QtCore.QRectF(track.left(), track.top(), track.width() * fraction, track.height())
        if fill.width() > 0:
            for spread in range(7, 0, -1):
                glow = QtGui.QColor(first)
                glow.setAlpha(3 + (7 - spread) * 2)
                painter.setBrush(glow)
                painter.drawRoundedRect(fill.adjusted(-spread, -spread, spread, spread), 2.5 + spread, 2.5 + spread)
            gradient = QtGui.QLinearGradient(fill.topLeft(), fill.bottomRight())
            gradient.setColorAt(0, first)
            gradient.setColorAt(1, second)
            painter.setBrush(gradient)
            painter.drawRoundedRect(fill, 2.5, 2.5)
        if fraction is not None and self.isTextVisible():
            painter.setPen(self.palette().color(QtGui.QPalette.Text))
            painter.drawText(QtCore.QRectF(0, self.height() - 35, self.width(), 18), QtCore.Qt.AlignCenter,
                             f"{round(fraction * 100)}%")


class _WindowLoadingTasks(QtCore.QObject):
    """Several visible previews or panes share a single nonblocking window."""
    def __init__(self, window):
        super().__init__(window)
        self.tasks = weakref.WeakSet()
        self.dialog = None
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self.refresh)

    def refresh(self):
        from PyQt5 import sip
        visible = [task for task in self.tasks if not sip.isdeleted(task) and task.isVisible()]
        window = self.parent()
        # A dedicated operation dialog already provides foreground feedback.
        covered = any(other is not self.dialog and other.isVisible()
                      for other in window.findChildren(OrbProgressDialog))
        # A background page can finish a TIFF read while the user is in a
        # different fullscreen Space. Only present a wait in its active window.
        active = QtWidgets.QApplication.activeWindow()
        other_window_active = active is not None and active not in (window, self.dialog)
        if not visible or covered or other_window_active:
            if self.dialog is not None:
                self.dialog.hide()
            if not visible:
                self.timer.stop()
            return
        if self.dialog is None:
            self.dialog = OrbProgressDialog("", "", 0, 0, window)
            self.dialog.setWindowTitle("Loading")
            self.dialog.setCancelButton(None)
            self.dialog.setAutoClose(False)
            self.dialog.setAutoReset(False)
            self.dialog.setAttribute(QtCore.Qt.WA_ShowWithoutActivating)
            self.dialog.setWindowFlag(QtCore.Qt.WindowDoesNotAcceptFocus)
        task = visible[0]
        message = task.label.text() or "Loading data…"
        if len(visible) > 1:
            message = f"Loading {len(visible)} views…"
        if self.dialog.labelText() != message:
            self.dialog.setLabelText(message)
        bar = task.progress_bar
        limits = (bar.minimum(), bar.maximum()) if len(visible) == 1 else (0, 0)
        if limits != (self.dialog.minimum(), self.dialog.maximum()):
            self.dialog.setRange(*limits)
        if limits[1] > limits[0] and self.dialog.value() != bar.value():
            self.dialog.setValue(bar.value())
        if not self.dialog.isVisible():
            self.dialog.show()
            self.dialog.raise_()


class LoadingIndicator(QtWidgets.QWidget):
    def __init__(self, parent=None, compact=False, *, orb_size=None, show_wait_dialog=True):
        super().__init__(parent)
        self._popup_for_wait = compact and show_wait_dialog
        self.setObjectName("StudioLoadingIndicator")
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        size = (72 if compact else 160) if orb_size is None else int(orb_size)
        self.progress_bar = GlowProgressBar(self, with_orb=True, orb_size=size)
        self.orb_widget = self.progress_bar.orb_widget
        layout.addWidget(self.progress_bar)
        self.label = QtWidgets.QLabel()
        self.label.setTextFormat(QtCore.Qt.PlainText)
        self.label.setWordWrap(True)
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        self.label.hide()
        layout.addWidget(self.label)
        self.setRange(0, 0)
        self.hide()

    def showEvent(self, event):
        super().showEvent(event)
        if self._popup_for_wait:
            window = self.window()
            manager = getattr(window, "_studio_loading_tasks", None)
            if manager is None:
                manager = window._studio_loading_tasks = _WindowLoadingTasks(window)
            manager.tasks.add(self)
            manager.timer.start()
            manager.refresh()

    def setRange(self, minimum, maximum):
        self.progress_bar.setRange(minimum, maximum)

    def setValue(self, value):
        self.progress_bar.setValue(value)

    def setLabelText(self, text):
        self.label.setText(str(text))
        self.label.setVisible(bool(text))

    def setBusy(self, active):
        self.setVisible(bool(active))


class OrbProgressDialog(QtWidgets.QProgressDialog):
    """Keep Qt's existing cancellation, range and auto-close contract."""
    def __init__(self, *args, **kwargs):
        # Standalone workspaces can construct an Orb before the main app has
        # installed its popup manager. Give the native surface a single owner.
        from .dialog_glass import install_dialog_glass
        install_dialog_glass(QtWidgets.QApplication.instance())
        super().__init__(*args, **kwargs)
        minimum, maximum, value = self.minimum(), self.maximum(), self.value()
        self._orb_bar = GlowProgressBar(self, with_orb=True, orb_size=176)
        self._orb_bar.setRange(minimum, maximum)
        self._orb_bar.setValue(value)
        self.setBar(self._orb_bar)
        self.setMinimumWidth(380)
        # QLabel/QProgressDialog still own their original text and cancel
        # button. Only the bar's presentation changes.
        label = self.findChild(QtWidgets.QLabel)
        if label is not None:
            label.setTextFormat(QtCore.Qt.PlainText)
            label.setWordWrap(True)
        visual_style_controller().styleChanged.connect(self._visual_style_changed)

    def setRange(self, minimum, maximum):
        super().setRange(minimum, maximum)
        if hasattr(self, "_orb_bar"):
            self._orb_bar._sync_native_loader()

    def _visual_style_changed(self, *_args):
        self._fit_contents()
        if not fancy_effects_enabled():
            self.resize(self.width(), self.minimumHeight())

    def _fit_contents(self):
        """Qt's native dialog assumes a short bar and a native-height button.

        Our theme has a taller Cancel button. Give every control explicit room
        instead of letting QProgressDialog's native layout clip its bottom.
        """
        if not hasattr(self, "_orb_bar"):
            return
        label = self.findChild(QtWidgets.QLabel)
        button = self.findChild(QtWidgets.QPushButton)
        width = max(1, self.width() - 32)
        label_height = max(24, label.heightForWidth(width)) if label is not None else 0
        button_height = max(32, button.sizeHint().height()) if button is not None else 0
        bar_height = self._orb_bar.sizeHint().height()
        needed = 16 + label_height + 6 + bar_height + 12 + button_height + 16
        if self.minimumHeight() != needed:
            self.setMinimumHeight(needed)
        if label is not None:
            label.setGeometry(16, 16, width, label_height)
        self._orb_bar.setGeometry(16, 16 + label_height + 6, width, bar_height)
        if button is not None:
            button_width = max(80, button.sizeHint().width())
            button.setGeometry(self.width() - 16 - button_width, self.height() - 16 - button_height,
                               button_width, button_height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_contents()

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_contents()

    def setLabelText(self, text):
        super().setLabelText(text)
        self._fit_contents()

def show_page_loader(owner, message):
    dialog = OrbProgressDialog(message, "", 0, 0, owner.window())
    dialog.setWindowTitle("Loading")
    dialog.setCancelButton(None)
    dialog.setAutoClose(False)
    dialog.setMinimumDuration(0)
    dialog.setWindowModality(QtCore.Qt.WindowModal)
    dialog.show()
    dialog.raise_()
    dialog.repaint()
    QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
    return dialog


@contextmanager
def page_loading(owner, message):
    dialog = show_page_loader(owner, message)
    try:
        yield dialog
    finally:
        dialog.close()
        dialog.deleteLater()
