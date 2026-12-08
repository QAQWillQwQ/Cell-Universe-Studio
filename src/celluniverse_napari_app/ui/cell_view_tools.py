"""Shared, view-local cell numbers and three-state history controls."""
from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets

from .viewer_controls import ViewerGlassToolButton


class CellViewButton(ViewerGlassToolButton):
    def __init__(self, kind, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.history_mode = 0
        self.setFixedSize(30, 30)
        self.setCheckable(True)
        self.setObjectName("CellHistoryButton" if kind == "history" else "CellNumbersButton")
        self.setProperty("toolAccent", "#67E8F9" if kind == "history" else "#FDE68A")

    def paintEvent(self, event):
        symbol = ("number" if self.kind == "numbers" else "square.3.layers.3d" if self.history_mode == 2
                  else "point.topleft.down.to.point.bottomright.curvepath")
        if self._native(symbol):
            return
        painter = QtGui.QPainter(self)
        self._paint_plain_plate(painter)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        color = QtGui.QColor(self.property("toolAccent"))
        if not self.isEnabled():
            color.setAlpha(90)
        painter.setPen(QtGui.QPen(color, 1.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.setBrush(QtCore.Qt.NoBrush)
        if self.kind == "numbers":
            font = painter.font()
            font.setPixelSize(18)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "#")
        elif self.history_mode == 2:
            painter.setPen(QtGui.QPen(color, 1.5, QtCore.Qt.DashLine))
            painter.drawEllipse(QtCore.QRectF(5, 9, 15, 11))
            painter.drawEllipse(QtCore.QRectF(11, 5, 14, 11))
        else:
            path = QtGui.QPainterPath(QtCore.QPointF(6, 23))
            path.cubicTo(26, 22, 3, 6, 22, 7)
            painter.drawPath(path)
            painter.setBrush(color)
            for x, y in ((6, 23), (14, 15), (22, 7)):
                painter.drawEllipse(QtCore.QPointF(x, y), 2, 2)


class CellViewTools(QtCore.QObject):
    """A provider supplies data; visual aids never mutate scientific cells.

    Keys: frames, current_frame, scale, center_size, centers_visible,
    color_for_cell, selected_node_ids. Shortcuts belong only to this host,
    which avoids a single key press advancing every synchronized pane.
    """
    def __init__(self, host, provider):
        super().__init__(host)
        self.host, self.provider = host, provider
        self.viewer = None
        self.history = self.numbers = None
        self.mode = 0
        self.identity = None
        self.history_button = CellViewButton("history", host)
        self.numbers_button = CellViewButton("numbers", host)
        self.numbers_button.setChecked(False)
        self.numbers_button.setToolTip("Cell numbers: compact IDs in cell colors. Click to show or hide.")
        self.numbers_button.setAccessibleName("Show compact cell numbers")
        self.history_button.clicked.connect(self.cycle_history)
        self.numbers_button.clicked.connect(self.refresh)
        self._update_history_tip()
        app = QtWidgets.QApplication.instance()
        self._shortcut_filter_installed = app is not None
        if app is not None:
            app.installEventFilter(self)

    def _update_history_tip(self, note=""):
        states = ("Off → show trajectories", "Trajectories → show past dashed ellipsoids", "Past ellipsoids → turn off")
        self.history_button.history_mode = self.mode
        self.history_button.setChecked(self.mode != 0)
        self.history_button.setToolTip(states[self.mode] + "\nCtrl/Command + Option + P" + ("\n" + note if note else ""))
        self.history_button.setAccessibleName(states[self.mode])
        self.history_button.update()

    def cycle_history(self, *_args):
        self.mode = (self.mode + 1) % 3
        self._update_history_tip()
        self.refresh()

    def eventFilter(self, watched, event):
        if not getattr(self, "_shortcut_filter_installed", False):
            return False
        if event.type() not in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress):
            return False
        if event.key() != QtCore.Qt.Key_P:
            return False
        modifiers = event.modifiers()
        if not (modifiers & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier) and modifiers & QtCore.Qt.AltModifier):
            return False
        host = getattr(self, "host", None)
        if host is None:
            return False
        try:
            visible = host.isVisible()
        except RuntimeError:
            return False
        if not visible or QtWidgets.QApplication.activeModalWidget() is not None:
            return False
        if not isinstance(watched, QtWidgets.QWidget) or not (watched is self.host or self.host.isAncestorOf(watched)):
            return False
        event.accept()
        if event.type() == QtCore.QEvent.KeyPress and not event.isAutoRepeat():
            self.cycle_history()
        return True

    def refresh(self, viewer=None):
        # clicked(bool) must not accidentally replace the viewer reference.
        if viewer is not None and not isinstance(viewer, bool) and viewer is not self.viewer:
            self.close()
            self.viewer = viewer
            app = QtWidgets.QApplication.instance()
            if app is not None:
                app.installEventFilter(self)
                self._shortcut_filter_installed = True
        if self.viewer is None:
            return
        from .cell_numbers import CellNumberOverlay
        from .cell_history import CellHistoryOverlay
        if self.numbers is None:
            self.numbers = CellNumberOverlay(self.viewer)
        show_numbers = self.numbers_button.isChecked()
        if not show_numbers:
            self.numbers.hide()
        if not (show_numbers or self.mode):
            if self.history is not None and self.history.mode:
                self.history.set_mode(0)
            return
        state = self.provider()
        frames = state.get("frames", {})
        frame = state.get("current_frame", 0)
        scale = state.get("scale", (1.0, 1.0, 1.0))
        color_for_cell = state.get("color_for_cell")
        if show_numbers:
            from ..tracking.cell_identity import CellIdentityIndex
            from ..annotations.prediction_audit import audit_reasons
            source_key = state.get("source_key")
            identity_owner = state.get("identity_owner", self)
            registry = getattr(identity_owner, "_cell_identity_registry", None)
            if registry is None:
                registry = identity_owner._cell_identity_registry = {}
            # Keep identity numbering stable, but never cover an audit X with text.
            number_cells = [cell for cell in frames.get(frame, ()) if not audit_reasons(cell)]
            colors = [color_for_cell(cell) for cell in number_cells] if color_for_cell else None
            self.identity = CellIdentityIndex.from_frames(frames, previous=registry.get(source_key))
            registry[source_key] = self.identity
            identity_owner._cell_identity_index = self.identity
            self.numbers.refresh(number_cells, identity=self.identity, frame_index=frame, scale=scale,
                center_size=state.get("center_size", 10), visible=state.get("centers_visible", True), colors=colors)
        if self.history is None and self.mode:
            canvas = self.viewer.window.qt_viewer.canvas
            self.history = CellHistoryOverlay(self.viewer, canvas)
        if self.history is not None:
            if self.history.mode != self.mode:
                self.history.set_mode(self.mode)
            if self.mode:
                self.history.update(frames, frame, scale_zyx=scale,
                    selected_node_ids=state.get("selected_node_ids"), color_for_cell=color_for_cell)
        if self.mode and not any(int(index) < int(frame) and values for index, values in frames.items()):
            self._update_history_tip("No earlier cell observations loaded.")
        else:
            self._update_history_tip(self.history.status if self.history is not None and self.mode else "")

    def close(self):
        app = QtWidgets.QApplication.instance()
        if app is not None and self._shortcut_filter_installed:
            app.removeEventFilter(self)
        self._shortcut_filter_installed = False
        if self.history is not None:
            self.history.close()
        if self.numbers is not None:
            close = getattr(self.numbers, "close", None)
            if close:
                close()
        self.history = self.numbers = self.viewer = None
