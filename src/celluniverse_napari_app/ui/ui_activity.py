"""One idle deadline for optional UI animation, never scientific jobs/playback."""

from __future__ import annotations

import math
import time

from PyQt5 import QtCore, QtWidgets


class UiActivityMonitor(QtCore.QObject):
    """Report foreground user activity without a repeating polling timer."""

    activityChanged = QtCore.pyqtSignal(bool)
    _INPUT_EVENTS = frozenset(
        {
            QtCore.QEvent.MouseButtonPress,
            QtCore.QEvent.MouseButtonRelease,
            QtCore.QEvent.MouseButtonDblClick,
            QtCore.QEvent.MouseMove,
            QtCore.QEvent.KeyPress,
            QtCore.QEvent.KeyRelease,
            QtCore.QEvent.Wheel,
            QtCore.QEvent.TouchBegin,
            QtCore.QEvent.TouchUpdate,
            QtCore.QEvent.TouchEnd,
            QtCore.QEvent.TabletPress,
            QtCore.QEvent.TabletMove,
            QtCore.QEvent.TabletRelease,
            QtCore.QEvent.NativeGesture,
        }
    )

    def __init__(self, app: QtWidgets.QApplication, *, idle_timeout_ms: int = 30_000):
        super().__init__(app)
        self._idle_timeout_ms = max(1, int(idle_timeout_ms))
        self._foreground = app.applicationState() == QtCore.Qt.ApplicationActive
        self._active = self._foreground
        self._last_activity = time.monotonic()
        self._last_timer_reset = self._last_activity
        self._idle_timer = QtCore.QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._idle_timer.timeout.connect(self._idle_deadline_reached)
        app.applicationStateChanged.connect(self._application_state_changed)
        app.installEventFilter(self)
        if self._foreground:
            self._idle_timer.start(self._idle_timeout_ms)

    @property
    def active(self) -> bool:
        return self._active

    def _set_active(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            self.activityChanged.emit(active)

    def _application_state_changed(self, state) -> None:
        self._foreground = state == QtCore.Qt.ApplicationActive
        if not self._foreground:
            self._idle_timer.stop()
            self._set_active(False)
            return
        # Returning to Studio is itself activity, even without a mouse move.
        self._note_activity(force=True)

    def _note_activity(self, *, force: bool = False) -> None:
        if not self._foreground:
            return
        now = time.monotonic()
        self._last_activity = now
        # Mouse motion can arrive hundreds of times a second. Record every
        # event but avoid rescheduling the timer more than once per second.
        if force or not self._active or now - self._last_timer_reset >= 1.0:
            self._last_timer_reset = now
            self._idle_timer.start(self._idle_timeout_ms)
        self._set_active(True)

    def _idle_deadline_reached(self) -> None:
        if not self._foreground:
            return
        remaining_ms = self._idle_timeout_ms - (
            time.monotonic() - self._last_activity
        ) * 1000.0
        if remaining_ms > 0:
            # The throttled reset above must never shorten the actual user's
            # idle allowance, nor should an early timer delivery pause media.
            self._idle_timer.start(max(1, math.ceil(remaining_ms)))
            return
        self._set_active(False)

    def eventFilter(self, watched, event):
        # Paint, hover, layout and synthetic events must not keep Studio awake.
        # Do not change the watched widget or consume any input here.
        if event.type() in self._INPUT_EVENTS and event.spontaneous():
            self._note_activity()
        return False


def ui_activity_monitor() -> UiActivityMonitor:
    """Return the application-owned monitor shared by all decorative UI."""

    app = QtWidgets.QApplication.instance()
    if app is None:
        raise RuntimeError("UI activity requires a QApplication")
    monitor = getattr(app, "_cell_genesis_ui_activity_monitor", None)
    if monitor is None:
        monitor = UiActivityMonitor(app)
        app._cell_genesis_ui_activity_monitor = monitor
    return monitor
