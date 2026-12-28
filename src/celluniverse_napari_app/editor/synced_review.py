"""Event-driven, shared-data 3D panes for reviewing consecutive GT frames.

Only the owning editor mutates annotations or saves CSVs. These viewers share
its decoded TIFF arrays but keep independent layers, selections and cameras.
"""

from __future__ import annotations

import re
import threading
import time
import traceback
import weakref
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from ..runtime.performance_diagnostics import trace_operation, timed_stage, count_event, measure_stage

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from ..tracking.manual_lineage import explicitly_abnormal
from ..core.geometry import make_cell_rings
from ..core.contour_tubes import tube_mesh
from ..annotations.prediction_audit import audit_reasons, audit_details, style_audit_centers
from ..annotations.annotation_metadata import (annotation_color, OBJECT_CATEGORY_CHOICES,
    populate_cell_label_menu, cell_labels_json, sync_abnormal_markers, is_abnormal_spheroid)
from ..ui.native_timeline import NativeTimelineMaterial
from ..ui.sequence_controls import SequencePlayButton, SequenceStepButton
from .frame_information import frame_dataset_name, frame_information
from ..ui.sync_review_chrome import (FrameInfoLabel, ReviewStatusLabel, ReviewToolbar, ReviewGlassPanel, ReviewGlassButton, ReviewGlassLabel,
    ReviewGlassContourSlider, ReviewGlassFrameInput, ReviewPaneHeader)
from ..ui.loading_indicators import LoadingIndicator
from ..ui.native_glass import NativeGlassRegion, prepare_canvas_overlay
from ..ui.napari_updates import update_points as _update_review_points
from ..runtime.runtime_diagnostics import record_event
from ..runtime.canvas_refresh import request_canvas_redraw, resolve_scene_canvas, restore_tab_presentation


CAMERA_FIELDS = ("center", "angles", "zoom", "perspective", "orientation")


def _observation_reference(cell):
    # Keep the object too: a lineage edit or Save As may rename/rebase it.
    return (cell, getattr(cell, "source_csv_row", -1),
            getattr(cell, "source_node_id", ""), getattr(cell, "name", ""))


def _observation_index(reference, cells):
    if reference is None:
        return None
    previous, row, node, name = reference
    identical = [i for i, cell in enumerate(cells) if cell is previous]
    if len(identical) == 1:
        return identical[0]
    for attribute, value, valid in (("source_csv_row", row, row >= 0),
                                     ("source_node_id", node, bool(node)),
                                     ("name", name, bool(name))):
        if valid:
            matches = [i for i, cell in enumerate(cells) if getattr(cell, attribute, None) == value]
            if len(matches) == 1:
                return matches[0]
            if matches:
                return None  # Ambiguous observations must never select a neighbour.
    return None


def _link_summary(link):
    if isinstance(link[1], tuple):
        return f"Abnormal spheroids · {len(link[1])} → {len(link[3])}"
    return "1 mother · 1 daughter · Continuation" if len(link[3]) == 1 else "1 mother · 2 daughters · Division"


def _lineage_pick_state(mother, children, item, sequence_indices, *, remove=False, abnormal=False):
    """Accumulate observations first; assign biological roles by TIFF order.

    The existing pair of fields also holds up to two provisional observations
    from one frame. They have no mother/child role until both frames are picked.
    A rejected transition returns the unchanged state and its diagnostic reason.
    """
    previous = (mother, list(children))
    selected = ([mother] if mother is not None else []) + list(children)
    if remove:
        if item not in selected:
            return previous, "not_selected"
        selected.remove(item)
    else:
        if item in selected:
            return previous, "already_selected"
        frames = {frame for frame, _ in selected}
        # With an established link, changing its mother retains both daughters.
        if not abnormal and len(frames) == 2 and item[0] == mother[0]:
            selected[0] = item
        else:
            selected.append(item)

    ranks = {frame: rank for rank, frame in enumerate(sequence_indices)}
    if any(frame not in ranks for frame, _ in selected):
        return previous, "frame_unavailable"
    by_frame = {}
    for pick in selected:
        by_frame.setdefault(pick[0], []).append(pick)
    frames = sorted(by_frame, key=ranks.get)
    if len(frames) > 2 or (len(frames) == 2 and ranks[frames[1]] != ranks[frames[0]] + 1):
        return previous, "nonadjacent_frames"
    if not abnormal and len(frames) == 1 and len(selected) > 2:
        return previous, "too_many_provisional_picks"
    if not abnormal and len(frames) == 2:
        if len(by_frame[frames[0]]) != 1:
            return previous, "multiple_mothers"
        if len(by_frame[frames[1]]) > 2:
            return previous, "too_many_children"
    ordered = [pick for frame in frames for pick in by_frame[frame]]
    state = (ordered[0] if ordered else None, ordered[1:])
    if remove:
        reason = "removed"
    elif mother is not None and len(frames) == 2 and state[0] != mother and item[0] == mother[0]:
        reason = "mother_replaced"
    else:
        reason = "picked"
    return state, reason


class _EditorReturnRefresh(QtCore.QObject):
    """Request one live canvas refresh after the review releases the screen."""

    _EXPOSURE_EVENTS = {
        QtCore.QEvent.Hide, QtCore.QEvent.Show, QtCore.QEvent.Expose,
        QtCore.QEvent.WindowActivate, QtCore.QEvent.WindowStateChange,
    }

    def __init__(self, owner, review):
        super().__init__(owner)
        self._owner = weakref.ref(owner)
        self._review = weakref.ref(review)
        self._done = False
        self._watched = []
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._refresh_when_exposed)
        window = owner.window()
        for watched in (owner, window, window.windowHandle(), review):
            if watched is not None and not any(watched is old for old in self._watched):
                watched.installEventFilter(self)
                self._watched.append(watched)
        # closeEvent runs while the full-screen review is still visible. The
        # first attempt must run after Qt has finished accepting that close.
        self._timer.start(0)

    def _finish(self):
        if self._done:
            return
        self._done = True
        self._timer.stop()
        for watched in self._watched:
            try:
                watched.removeEventFilter(self)
            except RuntimeError:
                pass  # Qt already destroyed this window during its close.
        self._watched.clear()
        self.deleteLater()

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Close and watched is not self._review():
            self._finish()
        elif not self._done and event.type() in self._EXPOSURE_EVENTS:
            self._timer.start(0)
        return False

    def _refresh_when_exposed(self):
        owner = self._owner()
        if self._done or owner is None:
            return
        try:
            if getattr(owner, "_canvas_refresh_closed", False):
                self._finish()
                return
            review = self._review()
            active_review = getattr(owner, "_synced_review_window", None)
            if active_review is not None and active_review is not review and not active_review._closed:
                self._finish()
                return
            try:
                review_visible = review is not None and review.isVisible()
            except RuntimeError:
                review_visible = False
            window = owner.window()
            handle = window.windowHandle()
            if review_visible or not owner.isVisible() or (handle is not None and not handle.isExposed()):
                # Native full-screen exit can finish later than QWidget.close.
                # Wait for its actual exposure event, without an idle timer.
                return
            refresh = getattr(owner, "_schedule_display_refresh", None)
            self._finish()
            if callable(refresh):
                refresh()
        except RuntimeError:
            self._finish()  # Owner was deleted before the queued request ran.


class _ReviewCanvasRefresh(QtCore.QObject):
    """Resume all visible Vispy canvases on one exposed Qt window."""

    def __init__(self, review):
        super().__init__(review)
        self.review = review
        self.pending = False
        self._baseline = {}
        self._start = QtCore.QTimer(self)
        self._start.setSingleShot(True)
        self._start.timeout.connect(self._resume)
        self._check = QtCore.QTimer(self)
        self._check.setSingleShot(True)
        self._check.timeout.connect(self._verify)

    def cancel(self):
        self.pending = False
        self._start.stop()
        self._check.stop()
        self._baseline.clear()

    def request(self):
        self.cancel()
        if not self.review._closed:
            self.pending = True
            self._start.start(0)

    def force_redraw(self):
        # A completed swap can still show a stale surface. Give the reviewer
        # the same single window repair without relying on the counters.
        self.cancel()
        if self._exposed():
            self._redraw(self.review.panes, retry=True)
        else:
            self.request()

    def _exposed(self):
        if self.review._closed or not self.review.isVisible():
            return False
        window = self.review.window()
        handle = window.windowHandle()
        return not window.isMinimized() and handle is not None and handle.isExposed()

    def _resume(self):
        if not self.pending or not self._exposed():
            return  # A real Expose event will resume this request.
        self.pending = False
        self._redraw(self.review.panes, retry=False)

    def _redraw(self, panes, *, retry):
        self._retry = retry
        self._generation = self.review._generation
        self._baseline.clear()
        method = None
        for pane in panes:
            if not pane.isVisible() or pane.frame_index is None or pane.frame_index != pane._image_frame_index:
                continue
            canvas = getattr(pane.viewer_widget, "canvas", None)
            native = getattr(canvas, "native", None)
            if native is None:
                continue
            # All panes share one Cocoa surface. Never resize its backing store
            # independently per editor, or while the window is still hidden.
            if (retry and method is None and self.review.isWindow()
                    and QtGui.QGuiApplication.platformName() == "cocoa"
                    and isinstance(native, QtWidgets.QOpenGLWidget) and native.isVisible()):
                method = restore_tab_presentation(native)
            editor = getattr(pane, "editor", None)
            if editor is not None:
                editor._queue_render_diagnostics("sync-retry" if retry else "sync-exposed")
            probe = getattr(editor, "_render_diagnostics", None)
            before = dict(getattr(probe, "_counts", {}))
            accepted = request_canvas_redraw(canvas, native=native, resume=True)
            if probe is not None and getattr(probe, "_draw_event", None) is not None:
                self._baseline[pane] = (probe, before, accepted)
        self.review.window().update()
        if self._baseline:
            self._method = method
            self._check.start(750)

    def _verify(self):
        if not self._exposed() or self._generation != self.review._generation:
            self.cancel()
            return
        stalled, states = [], []
        for pane, (probe, before, accepted) in self._baseline.items():
            if not pane.isVisible():
                continue
            native = pane.viewer_widget.canvas.native
            delta = {k: probe._counts[k] - before[k] for k in ("paint", "draw", "swap")}
            # These counters show progress, not pixel content. A missing draw
            # or swap merits one retry, never a repeating redraw timer.
            if delta["draw"] == 0 or (hasattr(native, "frameSwapped") and delta["swap"] == 0):
                stalled.append(pane)
            states.append(dict(frame=self.review._frame_numbers_by_index[pane.frame_index],
                               accepted=accepted, visible=native.isVisible(),
                               size=[native.width(), native.height()], updates=native.updatesEnabled(),
                               gl_valid=native.isValid() if hasattr(native, "isValid") else None, **delta))
        self._baseline.clear()
        record_event("sync_canvas_presentation", retry=self._retry, method=self._method, panes=states)
        if stalled:
            if not self._retry:
                self._redraw(stalled, retry=True)
            else:
                self.review.show_frame_notice("3D view did not finish drawing. Press F5 to redraw.")


class ReviewGeometryCache:
    """Shared CPU geometry only; never retain volumes or GPU layers per frame."""
    def __init__(self, budget=32 * 1024 * 1024):
        self.budget = budget
        self.entries = OrderedDict()
        self.bytes = 0

    def get(self, key):
        value = self.entries.pop(key, None)
        if value is not None:
            self.entries[key] = value
        return value

    def put(self, key, value):
        size = sum(array.nbytes for array in value)
        if size > self.budget:
            return
        old = self.entries.pop(key, None)
        if old is not None:
            self.bytes -= sum(array.nbytes for array in old)
        while self.entries and (self.bytes + size > self.budget or len(self.entries) >= 16):
            _, old = self.entries.popitem(last=False)
            self.bytes -= sum(array.nbytes for array in old)
        self.entries[key] = value
        self.bytes += size


def _ring_mesh(paths, path_colors, scale_zyx=(1.0, 1.0, 1.0)):
    """Round physical-space tubes shared with the main editor."""
    return tube_mesh(paths, path_colors, scale_zyx=scale_zyx)


def _tube_vertices(geometry, width, scale):
    points, normals, _faces, _colors = geometry
    # Width is expressed in XY voxel units in every editing window.
    return points + normals * (width * min(tuple(scale)[-2:]) / 2.0)


def canonical_review_indices(paths) -> list[int]:
    """Skip an auxiliary crop only when its exact full TIFF stem exists.

    Do not collapse unrelated A/B files just because both mention frame 1.
    The original sequence indices are retained for image and CSV ownership.
    """
    from .initial_state_tool import infer_tiff_frame_number

    stems = {Path(path).stem.casefold(): index for index, path in enumerate(paths)}
    result = []
    crop_suffix = re.compile(r"(?:[_. -](?:left|right|top|bottom)[_. -]half|[_. -]crop(?:[_. -].*)?)$")
    for index, path in enumerate(paths):
        stem = Path(path).stem.casefold()
        base = crop_suffix.sub("", stem)
        full_index = stems.get(base) if base != stem else None
        if (full_index is not None
                and infer_tiff_frame_number(Path(paths[full_index])) == infer_tiff_frame_number(Path(path))):
            continue
        result.append(index)
    return result


class CameraSynchronizer:
    """Bidirectional camera mirroring without feedback or an idle timer."""

    def __init__(self, viewers) -> None:
        self.viewers = list(viewers)
        self._blocked = 0
        self._connections = []
        for viewer in self.viewers:
            for field in CAMERA_FIELDS:
                emitter = getattr(viewer.camera.events, field, None)
                if emitter is None:
                    continue
                callback = lambda event, source=viewer, field=field: self.copy_from(source, fields=(field,))
                emitter.connect(callback)
                self._connections.append((emitter, callback))

    @contextmanager
    def paused(self):
        self._blocked += 1
        try:
            yield
        finally:
            self._blocked -= 1

    @staticmethod
    def state(viewer) -> dict:
        return {key: getattr(viewer.camera, key) for key in CAMERA_FIELDS if hasattr(viewer.camera, key)}

    @staticmethod
    def restore(viewer, state: dict) -> None:
        for field, value in state.items():
            if getattr(viewer.camera, field) != value:
                setattr(viewer.camera, field, value)

    @timed_stage
    def copy_from(self, source, *, fields=CAMERA_FIELDS) -> None:
        if self._blocked:
            return
        # A rotation event changes angles, not every camera property. Sending
        # the whole model for every event repeats validation and canvas work.
        state = {field: getattr(source.camera, field) for field in fields}
        with self.paused():
            for viewer in self.viewers:
                if viewer is not source:
                    self.restore(viewer, state)

    def close(self) -> None:
        for emitter, callback in self._connections:
            emitter.disconnect(callback)
        self._connections.clear()
        self.viewers.clear()


class FrameRangeSlider(QtWidgets.QSlider):
    """One wide glass handle represents the entire consecutive-frame range."""

    def __init__(self, frame_numbers: list[int], pane_count: int, parent=None) -> None:
        super().__init__(QtCore.Qt.Horizontal, parent)
        self.pane_count = pane_count
        self.set_frames(frame_numbers)
        self.setMinimumHeight(48)
        self.setMinimumWidth(220)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.valueChanged.connect(self.update)
        self.setAccessibleName("Shared frame range")
        self._material = NativeTimelineMaterial(self)
        self.setMouseTracking(True)

    def set_frames(self, numbers):
        self.frame_numbers = numbers
        self._maximum_frame_digits = max((len(str(n)) for n in numbers), default=1)
        self.setRange(0, max(0, len(numbers) - self.pane_count))

    def range_text(self) -> str:
        if not self.frame_numbers:
            return "No frames"
        first = min(self.value(), len(self.frame_numbers) - 1)
        last = min(first + self.pane_count - 1, len(self.frame_numbers) - 1)
        return f"{self.frame_numbers[first]}–{self.frame_numbers[last]}"

    def _handle_width(self) -> float:
        font = QtGui.QFont(self.font())
        font.setBold(True)
        widest = "8" * self._maximum_frame_digits
        label_width = QtGui.QFontMetrics(font).horizontalAdvance(f"Frames {widest}–{widest}") + 24
        return min(max(104.0, label_width,
                       self.width() * self.pane_count / max(self.pane_count, len(self.frame_numbers))),
                   max(104.0, self.width() - 24.0))

    def _center_for_value(self) -> float:
        half = self._handle_width() / 2
        return 12 + half + (self.width() - 24 - 2 * half) * self.value() / max(1, self.maximum())

    def _seek(self, x: float) -> None:
        half = self._handle_width() / 2
        span = self.width() - 24 - 2 * half
        fraction = np.clip((x - 12 - half) / max(1, span), 0, 1)
        self.setValue(int(round(float(fraction) * self.maximum())))

    def mousePressEvent(self, event) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.setFocus()
            self.setSliderDown(True)
            self._seek(event.pos().x())
            self.update()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.isSliderDown():
            self._seek(event.pos().x())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == QtCore.Qt.LeftButton and self.isSliderDown():
            self._seek(event.pos().x())
            self.setSliderDown(False)
            self.update()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            self.setValue(self.value() + (-1 if event.angleDelta().y() > 0 else 1))
            event.accept()
        else:
            event.ignore()

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QtGui.QPainter(self)
        # Preserve Qt's already composed backdrop. Clearing this non-native
        # child would cut a rectangle out of the shared timeline background.
        y = self.height() / 2
        track = QtCore.QRectF(12, y - 2, max(1, self.width() - 24), 4)
        body = QtCore.QRectF(self._center_for_value() - self._handle_width() / 2, y - 17,
                            self._handle_width(), 34)
        text = f"Frames {self.range_text()}"
        fraction = self.value() / max(1, self.maximum())
        if not self._material.update(track, body, text, fraction):
            self._material.paint_plain(painter, track, body, text, fraction)
        painter.end()


def _create_viewer():
    # Import lazily: ordinary editing does not pay for another Qt renderer.
    from napari._qt.qt_viewer import QtViewer
    from napari.components import ViewerModel

    model = ViewerModel(ndisplay=3)
    widget = QtViewer(model)
    from ..ui.camera_gesture import install_camera_gesture_guard
    install_camera_gesture_guard(widget.canvas)
    widget.dims.hide()  # All panes use the one range slider below the grid.
    # Review is deliberately read-only apart from the explicit Link action.
    # Instance bindings take priority over napari's global default keymap.
    for shortcut in ("Control-N", "Meta-N", "Delete", "Backspace"):
        model.bind_key(shortcut, lambda viewer: None, overwrite=True)
    return model, widget


def _cell_color(cell, index: int) -> tuple[float, float, float, float]:
    return (*annotation_color(cell), 1.0)


class ReviewPane(QtWidgets.QWidget):
    cellPicked = QtCore.Signal(int, int)
    annotationRequested = QtCore.Signal(int, int)
    expandRequested = QtCore.Signal(object)
    editRequested = QtCore.Signal(int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.frame_index: int | None = None
        self.cells = []
        self.move_center = None  # Opt in only for a recoverable lineage editor.
        self.color_for_cell = None
        self.image = None
        self._image_frame_index = None
        self.centers = None
        self._annotation_layers = []
        self._geometry_key = None
        self._selection_layer = None
        self.geometry_cache = ReviewGeometryCache()
        self._shell_geometry = None
        self._shell_width = None
        self._edge_geometry = None
        self._edge_width = None
        self.viewer, self.viewer_widget = _create_viewer()
        self.viewer.mouse_drag_callbacks.append(self._shift_click)
        self.setMinimumSize(180, 140)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header_widget = ReviewPaneHeader(self)
        self.header_widget.setObjectName("syncPaneHeader")
        header = QtWidgets.QHBoxLayout(self.header_widget)
        header.setContentsMargins(10, 4, 8, 4)
        self.label = FrameInfoLabel("Loading…")
        self.label.setTextFormat(QtCore.Qt.PlainText)
        self.label.setMinimumWidth(0)
        header.addWidget(self.label, 1)
        display = ReviewGlassButton("Display", "slider.horizontal.3")
        display.setCheckable(True)
        header.addWidget(display)
        edit = ReviewGlassButton("Edit", "pencil")
        edit.setToolTip("Use the editor's 3D handles to move, resize or create cells in this frame")
        edit.clicked.connect(lambda: self.editRequested.emit(self.frame_index, 0) if self.frame_index is not None else None)
        header.addWidget(edit)
        self.expand = ReviewGlassButton("", "arrow.up.left.and.arrow.down.right")
        self.expand.setFixedSize(36, 36)
        self.expand.setToolTip("Expand or restore pane (Esc)")
        self.expand.setAccessibleName("Expand this pane")
        self.expand.setCheckable(True)
        self.expand.clicked.connect(lambda: self.expandRequested.emit(self))
        header.addWidget(self.expand)
        self.display_panel = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.display_panel)
        self.display_controls = {}
        for name, value, maximum in (("Shell", .15, 1), ("Shell width", .16, 2),
                                      ("Faces", .5, 1), ("Edges", .25, 1),
                                      ("Center size", 10, 20)):
            row = QtWidgets.QHBoxLayout()
            enabled = QtWidgets.QCheckBox(name)
            enabled.setChecked(name not in ("Faces", "Edges"))
            if name == "Shell width":
                enabled.setEnabled(False)
            row.addWidget(enabled)
            color = QtWidgets.QToolButton()
            color.setText("●")
            color.setEnabled(False)
            color.setToolTip("Colors are locked to lineage families or object categories")
            row.addWidget(color)
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(.05 if name == "Shell width" else (.01 if maximum > 1 else 0), maximum)
            spin.setDecimals(2)
            spin.setSingleStep(.05 if maximum <= 2 else 1)
            spin.setValue(value)
            spin.setAccessibleName(name + (" opacity" if maximum == 1 else ""))
            row.addWidget(spin)
            form.addRow(row)
            self.display_controls[name] = (enabled, spin)
            enabled.toggled.connect(self._apply_display)
            spin.valueChanged.connect(self._apply_display)
        self.voxel_label = QtWidgets.QLabel()
        self.voxel_label.setToolTip("Dataset calibration is shared. Change voxel sizes in the main editor.")
        form.addRow("Voxel XYZ", self.voxel_label)
        self.image_controls = {}
        for name in ("Contrast min", "Contrast max", "Gamma"):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(.01 if name == "Gamma" else -1e12, 10 if name == "Gamma" else 1e12)
            spin.setDecimals(3)
            spin.setSingleStep(.05 if name == "Gamma" else 1)
            spin.valueChanged.connect(self._apply_image_display)
            self.image_controls[name] = spin
            form.addRow(name, spin)
        self._image_display = None
        display_scroll = QtWidgets.QScrollArea()
        display_scroll.setWidgetResizable(True)
        display_scroll.setMaximumHeight(240)
        display_scroll.setWidget(self.display_panel)
        layout.addWidget(display_scroll)
        display_scroll.hide()
        display.toggled.connect(display_scroll.setVisible)
        layout.addWidget(self.viewer_widget, 1)
        self.loading_indicator = LoadingIndicator(self.viewer_widget, compact=True, show_wait_dialog=False)
        prepare_canvas_overlay(self.loading_indicator)
        self.loading_indicator.setFixedSize(150, 116)
        self.loading_indicator.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self._loading_timer = QtCore.QTimer(self)
        self._loading_timer.setSingleShot(True)
        self._loading_timer.setInterval(120)
        self._loading_timer.timeout.connect(self._show_pending_loading)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_loading()
        self._position_header()

    def _position_header(self):
        if not hasattr(self, "header_widget"):
            return
        review = self.window()
        self.header_widget.place(self, review, 48, self.viewer_widget)

    def _position_loading(self):
        if not hasattr(self, "loading_indicator"):
            return
        self.loading_indicator.move(
            max(0, (self.viewer_widget.width() - self.loading_indicator.width()) // 2),
            max(0, (self.viewer_widget.height() - self.loading_indicator.height()) // 2),
        )
        self.loading_indicator.raise_()

    def set_loading(self, active):
        self._loading_timer.stop()
        self.loading_indicator.setBusy(False)
        if active and self.frame_index is not None:
            self._loading_timer.start()

    def _show_pending_loading(self):
        if self.frame_index is not None:
            self._position_loading()
            self.loading_indicator.setRange(0, 0)
            # The pane header already keeps the exact frame/status readable.
            self.loading_indicator.setLabelText("")
            self.loading_indicator.setBusy(True)

    def _apply_image_display(self, *_args):
        low, high, gamma = (self.image_controls[key].value()
                            for key in ("Contrast min", "Contrast max", "Gamma"))
        if low >= high:
            return
        self._image_display = (low, high, gamma)
        if self.image is not None:
            self.image.contrast_limits = (low, high)
            self.image.gamma = gamma

    def _apply_display(self, *_args):
        if not self.cells:
            return
        for name, layer_name in (("Shell", "GT ellipsoids"), ("Faces", "GT faces"), ("Edges", "GT edges")):
            enabled, spin = self.display_controls[name]
            if name != "Shell" and enabled.isChecked() and layer_name not in self.viewer.layers and self.cells:
                self._create_mesh_layer(name)
            if layer_name in self.viewer.layers:
                layer = self.viewer.layers[layer_name]
                layer.visible = enabled.isChecked()
                layer.opacity = spin.value()
                if name == "Shell":
                    width = self.display_controls["Shell width"][1].value()
                    if width != self._shell_width and self._shell_geometry is not None:
                        points, normals, faces, colors = self._shell_geometry
                        layer.data = (_tube_vertices(self._shell_geometry, width, layer.scale), faces)
                        self._shell_width = width
                elif name == "Edges" and self._edge_geometry is not None:
                    width = self.display_controls["Shell width"][1].value()
                    if width != self._edge_width:
                        _points, _normals, faces, _colors = self._edge_geometry
                        layer.data = (_tube_vertices(self._edge_geometry, width, layer.scale), faces)
                        self._edge_width = width
        if self.centers is not None:
            enabled, spin = self.display_controls["Center size"]
            self.centers.visible = enabled.isChecked()
            if "Abnormal spheroid markers" in self.viewer.layers:
                self.viewer.layers["Abnormal spheroid markers"].visible = enabled.isChecked() and any(is_abnormal_spheroid(c) for c in self.cells)
            self.centers.size = spin.value()
            style_audit_centers(self.centers, self.cells)
            if self._selection_layer is not None:
                self._selection_layer.size = max(spin.value() * 1.8, spin.value() + 6)

    def _create_mesh_layer(self, kind):
        # Generate optional ellipsoid triangles only when requested, never on
        # every camera event. These are geometry previews, not voxel masks.
        from .initial_state_tool import unit_sphere_mesh
        from ..core.geometry import rotate_local_raw_vectors_in_physical_space

        unit, triangles = unit_sphere_mesh(subdivisions=1)
        scale = self.centers.scale
        vertices, faces, colors = [], [], []
        for index, cell in enumerate(self.cells):
            local = unit * np.asarray([cell.a, cell.b, cell.c])
            xyz = rotate_local_raw_vectors_in_physical_space(cell, local, scale)
            xyz += np.asarray([cell.x, cell.y, cell.z])
            vertices.append(xyz[:, ::-1])
            faces.append(triangles + index * len(unit))
            color = self.color_for_cell(cell, alpha=1.) if self.color_for_cell else _cell_color(cell, index)
            colors.extend([color] * len(unit))
        vertices, faces = np.concatenate(vertices), np.concatenate(faces)
        if kind == "Faces":
            layer = self.viewer.add_surface((vertices, faces), vertex_colors=np.asarray(colors),
                                            scale=scale, name="GT faces", blending="translucent")
        else:
            edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
            self._edge_geometry = tube_mesh(list(vertices[edges]), np.asarray(colors)[edges[:, 0]],
                                            scale_zyx=scale)
            self._edge_width = self.display_controls["Shell width"][1].value()
            _points, _normals, tube_faces, rgba = self._edge_geometry
            layer = self.viewer.add_surface(
                (_tube_vertices(self._edge_geometry, self._edge_width, scale), tube_faces),
                scale=scale, vertex_colors=rgba, shading="none",
                name="GT edges", blending="translucent_no_depth")
        self._annotation_layers.append(layer)
        self.viewer.layers.selection.active = self.image

    def clear(self, frame_index: int | None, text: str) -> None:
        self.set_loading(False)
        self.frame_index = frame_index
        self.cells = []
        self.centers = None
        self.image = None
        self._annotation_layers.clear()
        self._geometry_key = None
        self._selection_layer = None
        self._shell_geometry = None
        self._shell_width = None
        self._edge_geometry = None
        self._edge_width = None
        self.viewer.layers.clear()
        self.label.setText(text)

    def prepare_frame(self, frame_index, text, *, ready=False):
        # Keep GPU/model objects, but never display/select the previous frame's
        # cells while a new TIFF is loading (or after a read fails).
        self.set_loading(False)
        self.frame_index = frame_index
        self.cells = []
        self.label.setText(text)
        for layer in self.viewer.layers:
            layer.visible = False

    @timed_stage
    def set_volume(self, data: np.ndarray, scale, contrast, gamma) -> None:
        self.set_loading(False)
        kwargs = dict(name="TIFF", scale=scale, colormap="viridis", rendering="mip",
                      gamma=float(gamma or 1), blending="translucent")
        if contrast is not None:
            kwargs["contrast_limits"] = contrast
        if self.image is None:
            self.image = self.viewer.add_image(data, **kwargs)
        else:
            self.image.data = data
            self.image.scale = scale
        self.image.visible = True
        self._image_frame_index = self.frame_index
        self.voxel_label.setText(" · ".join(f"{value:g}" for value in tuple(scale)[::-1]))
        values = self._image_display or (*self.image.contrast_limits, self.image.gamma)
        for key, value in zip(("Contrast min", "Contrast max", "Gamma"), values):
            spin = self.image_controls[key]
            with QtCore.QSignalBlocker(spin):
                spin.setValue(value)
        self._apply_image_display()
        self.viewer.dims.ndisplay = 3

    @timed_stage
    def set_cells(self, cells, scale, selected=()) -> None:
        record_event("sync_pane_cells", frame_index=self.frame_index, cells=len(cells),
                     abnormal_markers=sum(is_abnormal_spheroid(cell) for cell in cells))
        sync_abnormal_markers(self.viewer, cells, scale, color_for_cell=self.color_for_cell)
        colors = [(self.color_for_cell(cell, alpha=1.0) if self.color_for_cell else _cell_color(cell, index))
                  for index, cell in enumerate(cells)]
        linked = [bool(getattr(cell, "manual_lineage_linked", False) or getattr(cell, "object_category", "")) for cell in cells]
        geometry_key = (tuple(scale), tuple(
            (cell.name, cell.x, cell.y, cell.z, cell.a, cell.b, cell.c,
             cell.theta_x, cell.theta_y, cell.theta_z, color, marked,
             getattr(cell, "object_category", ""), getattr(cell, "description", ""), cell_labels_json(cell))
            for cell, color, marked in zip(cells, colors, linked)
        ))
        # Shift-click feedback must not rebuild every ellipsoid in four
        # panes. Rebuild geometry only after data, calibration or lineage edits.
        if geometry_key == self._geometry_key:
            self.cells = list(cells)
            self._apply_display()
            self._set_selection(selected)
            return
        for layer in list(self._annotation_layers):
            if layer.name in ("GT faces", "GT edges") and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
                self._annotation_layers.remove(layer)
        self._geometry_key = None
        self._edge_geometry = None
        self._edge_width = None
        self.cells = list(cells)
        if not cells:
            for layer in self._annotation_layers:
                layer.visible = False
            self._geometry_key = geometry_key
            return
        geometry = self.geometry_cache.get(geometry_key)
        if geometry is None:
            count_event(self, "selection_mesh_rebuild")
            paths, path_colors = [], []
            for cell, color in zip(cells, colors):
                paths.extend(make_cell_rings(cell, segments=40, rings_per_axis=1, layer_scale_zyx=scale))
                path_colors.extend([color] * 3)
            geometry = _ring_mesh(paths, path_colors, scale)
            self.geometry_cache.put(geometry_key, geometry)
        self._shell_geometry = geometry
        points, normals, faces, rgba = geometry
        self._shell_width = self.display_controls["Shell width"][1].value()
        vertices = _tube_vertices(geometry, self._shell_width, scale)
        if "GT ellipsoids" in self.viewer.layers:
            rings = self.viewer.layers["GT ellipsoids"]
            with rings.events.blocker_all():
                rings.data = (vertices, faces)
                rings.vertex_colors = rgba
                rings.scale = scale
            rings._refresh_sync(data_displayed=True, extent=True, force=True)
        else:
            rings = self.viewer.add_surface((vertices, faces), name="GT ellipsoids", scale=scale,
                vertex_colors=rgba, opacity=.15, shading="none", blending="translucent_no_depth")
            self._annotation_layers.append(rings)
        positions = np.asarray([(cell.z, cell.y, cell.x) for cell in cells], dtype=np.float32)
        properties = {"name": [c.name for c in cells], "linked": linked,
                "objectCategory": [getattr(c, "object_category", "") for c in cells],
                "description": [getattr(c, "description", "") for c in cells]}
        properties["cellLabels"] = [cell_labels_json(c) for c in cells]
        borders = ["white" if flag else "black" for flag in linked]
        if self.centers is None:
            self.centers = self.viewer.add_points(positions, name="GT centers", scale=scale, size=10,
                face_color=colors, border_color=borders, border_width=.18, properties=properties,
                blending="translucent_no_depth")
            self.centers.editable = False
            self.centers.mode = "pan_zoom"
            self._annotation_layers.append(self.centers)
        else:
            _update_review_points(self.centers, positions, properties=properties,
                                  face_color=colors, border_color=borders, scale=scale)
        self._geometry_key = geometry_key
        from ..annotations.annotation_metadata import hide_abnormal_center_disks
        hide_abnormal_center_disks(self.centers, cells)
        self._apply_display()
        self._set_selection(selected)

    @timed_stage
    def _set_selection(self, selected) -> None:
        if self.centers is None:
            return
        selected = [i for i in selected if not is_abnormal_spheroid(self.cells[i])]
        if selected:
            positions = self.centers.data[list(selected)]
            center_size = self.display_controls["Center size"][1].value()
            halo_size = max(center_size * 1.8, center_size + 6)
            if self._selection_layer is None:
                halo = self.viewer.add_points(positions, name="Selection",
                                              scale=self.centers.scale, size=halo_size, face_color="transparent",
                                              border_color="#b84dff", border_width=0.35,
                                              blending="translucent_no_depth")
                halo.editable = False
                halo.mode = "pan_zoom"
                self._annotation_layers.append(halo)
                self._selection_layer = halo
            else:
                _update_review_points(self._selection_layer, positions, size=halo_size,
                                      scale=self.centers.scale)
                self._selection_layer.visible = True
        elif self._selection_layer is not None:
            self._selection_layer.visible = False
        sync_abnormal_markers(self.viewer, self.cells, self.centers.scale, color_for_cell=self.color_for_cell,
                              visible=self.centers.visible)
        # A points layer in edit mode would consume Shift drag. Camera owns
        # all gestures; selection is a click-only observer on the viewer.
        self.viewer.layers.selection.active = self.image

    def _shift_click(self, viewer, event):
        button = getattr(event, "button", 1)
        if button not in (1, 2) or self.centers is None or not self.cells or not self.centers.visible:
            return
        try:
            picked = self.centers._get_value_(position=event.position, world=True,
                                              view_direction=event.view_direction,
                                              dims_displayed=event.dims_displayed)
            picked = int(picked) if picked is not None else None
        except (AttributeError, TypeError, ValueError):
            return
        if picked is None or not 0 <= picked < len(self.cells):
            return
        frame_index = self.frame_index
        start = np.asarray(event.pos, dtype=float)
        dragged = False
        moving = callable(self.move_center) and button == 1 and not any(
            "shift" in str(modifier).lower() for modifier in getattr(event, "modifiers", ()))
        camera_interactive = (viewer.camera.mouse_pan, viewer.camera.mouse_zoom)
        origin = np.asarray(self.centers.data_to_world(self.centers.data[picked]), dtype=float)
        normal = np.asarray(event.view_direction, dtype=float) if moving else None
        def on_plane():
            position = np.asarray(event.position, dtype=float)
            direction = np.asarray(event.view_direction, dtype=float)
            denominator = float(np.dot(direction, normal))
            if abs(denominator) < 1e-8:
                return origin
            return position + direction * float(np.dot(origin-position, normal)) / denominator
        first = on_plane() if moving else None
        started = False
        if moving:
            viewer.camera.mouse_pan = viewer.camera.mouse_zoom = False
        try:
            yield
            while event.type == "mouse_move":
                dragged |= float(np.linalg.norm(np.asarray(event.pos, dtype=float) - start)) >= 5.0
                if moving and dragged and frame_index == self.frame_index:
                    center = self.centers.world_to_data(origin + on_plane() - first)
                    self.move_center(frame_index, picked, center, not started)
                    started = True
                yield
            dragged |= float(np.linalg.norm(np.asarray(event.pos, dtype=float) - start)) >= 5.0
            if moving and started and frame_index == self.frame_index:
                self.move_center(frame_index, picked, self.centers.world_to_data(origin + on_plane() - first), False)
        finally:
            viewer.camera.mouse_pan, viewer.camera.mouse_zoom = camera_interactive
        if not dragged and frame_index == self.frame_index and frame_index is not None:
            if button == 2:
                self.annotationRequested.emit(frame_index, picked)
            else:
                self.cellPicked.emit(frame_index, picked)

    def close_renderer(self) -> None:
        from napari.utils.events import disconnect_events

        self.set_loading(False)
        self.viewer.mouse_drag_callbacks.remove(self._shift_click)
        # Mirror napari.Viewer.close: QtViewer.close alone does not stop the
        # model's slice executor. Only small in-memory 3D arrays are sliced.
        self.viewer._layer_slicer.shutdown()
        disconnect_events(self.viewer.dims.events, self.viewer)
        self.viewer.layers.clear()
        self._annotation_layers.clear()
        self._geometry_key = None
        self._selection_layer = None
        self.image = self.centers = None
        self.viewer_widget.close()


class _LoadSignals(QtCore.QObject):
    finished = QtCore.Signal(int, int, object, str)


class _ReviewLayerControls(QtCore.QObject):
    """Build Napari's native settings for a layer when its controls are visible."""

    def __init__(self, controls):
        super().__init__(controls)
        self.controls = controls
        layers = controls.viewer.layers
        # The embedded window constructs the native dock before any layers.
        # Studio has its own visible controls; most users never open this dock.
        layers.events.inserted.disconnect(controls._add)
        layers.events.removed.disconnect(controls._remove)
        layers.selection.events.active.disconnect(controls._display)
        layers.events.removed.connect(self._remove)
        layers.selection.events.active.connect(self._display)
        controls.installEventFilter(self)

    def _display(self, event):
        controls = self.controls
        if controls.isVisible():
            if event.value is not None and event.value not in controls.widgets:
                controls._add(event)
            controls._display(event)

    def _remove(self, event):
        if event.value in self.controls.widgets:
            self.controls._remove(event)

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Show:
            self._display(SimpleNamespace(value=self.controls.viewer.layers.selection.active))
        return False


@contextmanager
def _defer_edit_layers(editor):
    """Rebind rows without drawing a half-updated or closing workspace."""
    previous = getattr(editor, "_syncing_napari", False)
    editor._syncing_napari = True
    try:
        yield
    finally:
        editor._syncing_napari = previous


class EditorReviewPane(QtWidgets.QWidget):
    """A synchronized pane containing the real, complete initializer editor."""
    cellPicked = QtCore.Signal(int, int)
    annotationRequested = QtCore.Signal(int, int)
    expandRequested = QtCore.Signal(object)
    editRequested = QtCore.Signal(int, int)

    def __init__(self, owner, review, parent=None, progress=None, *, outer_right=False):
        super().__init__(parent)
        self.outer_right = outer_right
        from .synced_workspace import SynchronizedWorkspaceEditor
        import napari
        self.frame_index = None
        self._image_frame_index = None
        self.move_center = None
        self.color_for_cell = None
        self._selection_layer = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header_widget = ReviewPaneHeader(self)
        self.header_widget.setObjectName("syncPaneHeader")
        header = QtWidgets.QHBoxLayout(self.header_widget)
        header.setContentsMargins(10, 4, 8, 4)
        self.label = FrameInfoLabel("Loading…", self.header_widget)
        self.label.setMinimumWidth(0)
        self.label.setTextFormat(QtCore.Qt.PlainText)
        header.addWidget(self.label, 1)
        self.selection_badge = ReviewGlassLabel(parent=self.header_widget)
        self.selection_badge.setFixedWidth(132)
        self.selection_badge.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        self.selection_badge.setTextFormat(QtCore.Qt.PlainText)
        self.selection_badge.setToolTip("Selected cells")
        self.selection_badge.hide()
        header.addWidget(self.selection_badge)
        self.expand = ReviewGlassButton("", "arrow.up.left.and.arrow.down.right", self.header_widget)
        self.expand.setFixedSize(36, 36)
        self.expand.setAccessibleName("Expand this pane")
        self.expand.setCheckable(True)
        self.expand.setToolTip("Expand or restore pane (Esc)")
        self.expand.clicked.connect(lambda: self.expandRequested.emit(self))
        header.addWidget(self.expand)
        with trace_operation(self, "pane.create_editor"):
            self.editor = SynchronizedWorkspaceEditor(owner, review, self, self)
        layout.addWidget(self.editor, 1)
        if progress is not None:
            progress("Initializing 3D renderer…")
        with trace_operation(self, "pane.create_napari_viewer"):
            self.viewer = napari.Viewer(ndisplay=3, show=False)
        self.editor.napari_viewer = self.viewer
        self.editor._install_napari_key_bindings()
        self.editor._install_napari_auto_mouse_gate()
        with trace_operation(self, "pane.embed_napari_window"):
            self.editor._embed_napari_window()
        self.editor._install_napari_rotation_canvas_filter()
        self.viewer_widget = self.editor._napari_qt_viewer_widget()
        controls = getattr(self.viewer_widget, "_controls", None)
        if controls is not None:
            self._native_layer_controls = _ReviewLayerControls(controls)
        self.viewer_widget.dims.hide()
        # Existing line-width notifications use this adapter; the visible
        # control remains the initializer's original measured slider.
        width = QtWidgets.QDoubleSpinBox(self)
        width.setRange(.05, 2)
        width.setDecimals(2)
        width.setValue(owner._ellipsoid_line_width_value())
        width.hide()
        width.valueChanged.connect(self.editor.set_ellipsoid_line_width)
        self.display_controls = {
            "Shell": (self.editor.ellipsoid_visibility_button, self.editor.ellipsoid_opacity),
            "Shell width": (self.editor.ellipsoid_visibility_button, width),
            "Center size": (self.editor.center_visibility_button, self.editor.center_point_size),
        }
        self.display_panel = self.editor.voxel_display_panel
        self.loading_indicator = self.editor.sequence_loading_indicator
        self.setMinimumSize(180, 140)
        self.editor.viewer_host.resized.connect(self._position_header)
        self._position_header()

    def _position_header(self):
        if not hasattr(self, "editor"):
            return
        review = self.editor._review_window
        row = self.parentWidget()
        siblings = [pane for pane in getattr(review, "panes", ())
                    if pane.parentWidget() is row and not pane.isHidden() and pane is not self]
        panes = [self, *siblings]
        rects = [pane.header_widget.preferred_rect(pane, review, 44, pane.editor.viewer_host)
                 for pane in panes]
        top = max(rect.top() for rect in rects)
        controls_top = top + max(rect.height() for rect in rects) + 4
        toolbar = getattr(review, "toolbar_widget", None)
        if toolbar is not None:
            row_top = self.mapTo(review, QtCore.QPoint()).y()
            controls_top = max(controls_top, toolbar.geometry().bottom() - row_top + 1)
        for pane, rect in zip(panes, rects):
            rect.moveTop(top)
            pane.header_widget.setGeometry(rect)
            pane.header_widget.layout().activate()
            pane.header_widget.raise_()
            host = pane.editor.viewer_host
            host.set_top_overlay_inset(max(0, controls_top - host.mapTo(pane, QtCore.QPoint()).y()))
            pane.editor._position_control_panel_toggle()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "editor"):
            self._position_header()

    @property
    def cells(self):
        return self.editor.cells

    @property
    def image(self):
        return self.editor._napari_volume_layer()

    @property
    def centers(self):
        from .initial_state_tool import MANUAL_CENTER_LAYER_NAME
        return self.viewer.layers[MANUAL_CENTER_LAYER_NAME] if MANUAL_CENTER_LAYER_NAME in self.viewer.layers else None

    def set_loading(self, active):
        self.editor._position_sequence_loading()
        self.loading_indicator.setBusy(bool(active))
        self.loading_indicator.raise_()

    def prepare_frame(self, frame_index, text, *, ready=False):
        self.set_loading(False)
        self.editor._stop_control_drag()
        self._restore_selection_center_style()
        self._selection_feedback_key = None
        # A cached seek is synchronous. Disabling the focused canvas first
        # moved focus into the first text field and silently stole arrow keys.
        if not ready:
            self.editor.setEnabled(False)
        self.frame_index = frame_index
        self.label.setText(text)
        self.selection_badge.clear()
        self.selection_badge.hide()
        for layer in self.viewer.layers:
            layer.visible = False

    @timed_stage
    def set_volume(self, data, scale, contrast, gamma):
        self.set_loading(False)
        self.editor.setEnabled(True)
        # Both list reload and selection reset request a redraw before the
        # new image is bound. _loaded calls set_cells after this step, so
        # publish the edit layers only there, with the final frame and focus.
        with _defer_edit_layers(self.editor):
            self.editor.set_review_frame(self.frame_index, data)
        self._image_frame_index = self.frame_index

    @timed_stage
    def set_cells(self, cells, scale, selected=()):
        editor = self.editor
        self._restore_selection_center_style()
        self._selection_feedback_key = None
        editor._review_refreshing = True
        try:
            previous = getattr(editor, "_review_focus_cell", None)
            if previous is None:
                previous = editor.selected_cell
            if previous is None:
                bound = getattr(editor, "_review_bound_cells", ())
                index = getattr(editor, "_review_focus_index", -1)
                if bound is not None and 0 <= index < len(bound):
                    previous = bound[index]
            focus = _observation_index(_observation_reference(previous), cells) if previous is not None else None
            focus = focus if focus is not None else -1
            editor.cells = cells
            editor._review_focus_index = focus
            editor._review_focus_cell = cells[focus] if focus >= 0 else None
            # Metadata and in-place removal also change list text/order even
            # when the shared list object itself has not been replaced.
            syncing = editor._syncing_napari
            editor._syncing_napari = True
            try:
                editor._reload_list(select=focus, refresh=False)
            finally:
                editor._syncing_napari = syncing
            editor._review_bound_cells = cells
            editor._mark_background_rings_dirty()
            editor._sync_napari_cells()
            editor._refresh_multi_frame_save_visibility()
            self._set_selection(selected)
        finally:
            editor._review_refreshing = False

    def _restore_selection_center_style(self):
        for attribute in ("_center_selection_base", "_control_center_selection_base"):
            saved = getattr(self, attribute, None)
            setattr(self, attribute, None)
            if saved is None:
                continue
            layer, sizes, borders, widths = saved
            if layer in self.viewer.layers and len(layer.data) == len(sizes):
                self._publish_center_style(layer, sizes, borders, widths)

    @staticmethod
    def _publish_center_style(layer, sizes, borders, widths):
        if (np.array_equal(layer.size, sizes) and np.array_equal(layer.border_color, borders)
                and np.array_equal(layer.border_width, widths)):
            return
        # One complete style publication: positions, family colors, camera and
        # active layer are unchanged, with no transient text or point indices.
        count_event(layer, "center_style_upload")
        with (layer.events.blocker_all(), layer._face.events.blocker_all(),
              layer._border.events.blocker_all(), layer.text.events.blocker_all()):
            layer.size = sizes
            layer.border_color = borders
            layer.border_width = widths
        layer.events.set_data()

    @timed_stage
    def _set_selection(self, selected):
        selected = tuple(i for i in selected if 0 <= i < len(self.cells))
        editor, centers = self.editor, self.centers
        control_name = "selected 3D center and XYZ handles"
        controls = self.viewer.layers[control_name] if control_name in self.viewer.layers else None
        size = editor._diagnostic_center_marker_size()
        scale = tuple(editor._layer_scale())
        width = max(.3, editor._ellipsoid_line_width_value() * 2.4)
        cells = [self.cells[i] for i in selected]
        colors = [editor._rgba_for_ellipsoid_shell(cell, alpha=1.) for cell in cells]
        roles = editor._review_window.selection_roles(self.frame_index, selected)
        key = (self.frame_index, selected, tuple(editor._gallery_ring_fingerprint(cell) for cell in cells),
               tuple(colors), tuple(roles), scale, width, size, id(centers),
               tuple(getattr(editor, "_center_layer_cell_indices", ())),
               bool(editor._ellipsoid_shells_visible()), self.viewer.dims.ndisplay,
               editor.selected_index, id(controls),
               len(controls.data) if controls is not None else 0,
               bool(controls.visible) if controls is not None else False)
        if key == getattr(self, "_selection_feedback_key", None):
            count_event(self, "selection_cache_hit")
            return
        count_event(self, "selection_cache_miss")
        record_event("review_highlight_changed", pane=hex(id(self)), frame_index=self.frame_index,
                     selected=list(selected), cell_ids=[cell.source_node_id or cell.name for cell in cells],
                     shell_visible=bool(editor._ellipsoid_shells_visible()))
        self._selection_feedback_key = key
        if all(role.startswith("Child") for role in roles) and roles:
            badge = f"{len(roles)} daughter{'s' if len(roles) != 1 else ''} selected"
        elif roles == ["Mother"]:
            badge = "Mother selected"
        else:
            badge = f"{len(roles)} selected" if roles else ""
        self.selection_badge.setText(badge)
        self.selection_badge.setVisible(bool(selected))

        saved = getattr(self, "_center_selection_base", None)
        if centers is not None:
            if saved is None or saved[0] is not centers or len(saved[1]) != len(centers.data):
                saved = (centers, np.array(centers.size, copy=True),
                         np.array(centers.border_color, copy=True), np.array(centers.border_width, copy=True))
                self._center_selection_base = saved
            sizes, borders, widths = (np.array(value, copy=True) for value in saved[1:])
            for point_index, cell_index in enumerate(editor._center_layer_cell_indices):
                if cell_index in selected:
                    sizes[point_index] = max(sizes[point_index] * 1.35, sizes[point_index] + 3)
                    borders[point_index] = (1., .886, .42, 1.)
                    widths[point_index] = .24
            with measure_stage(self, "selection_center_style_publish"):
                self._publish_center_style(centers, sizes, borders, widths)
                from ..annotations.annotation_metadata import hide_abnormal_center_disks
                hide_abnormal_center_disks(centers, [editor.cells[i] for i in editor._center_layer_cell_indices])
        saved = getattr(self, "_control_center_selection_base", None)
        if saved is not None and (saved[0] is not controls or len(saved[1]) != len(controls.data)):
            old_layer, old_sizes, old_borders, old_widths = saved
            if old_layer in self.viewer.layers and len(old_layer.data) == len(old_sizes):
                self._publish_center_style(old_layer, old_sizes, old_borders, old_widths)
            saved = self._control_center_selection_base = None
        if controls is not None and len(controls.data):
            if saved is None:
                saved = (controls, np.array(controls.size, copy=True),
                         np.array(controls.border_color, copy=True), np.array(controls.border_width, copy=True))
                self._control_center_selection_base = saved
            sizes, borders, widths = (np.array(value, copy=True) for value in saved[1:])
            if editor.selected_index in selected:
                # The focused center lives in the control layer. Only its
                # border changes; tip appearance and click radii stay intact.
                borders[0] = (1., .886, .42, 1.)
                widths[0] = .24
            self._publish_center_style(controls, sizes, borders, widths)
            from ..annotations.annotation_metadata import hide_abnormal_center_disks
            hide_abnormal_center_disks(controls, [editor.selected_cell] + [None] * (len(controls.data) - 1))
        if not selected:
            self._center_selection_base = None
            self._control_center_selection_base = None
            if self._selection_layer is not None:
                self._selection_layer.visible = False
            return

        # Accumulated picks retain a separate small feedback mesh while the
        # focused cell also exposes its ordinary geometry controls. Background
        # shells and volume textures are reused.
        outline_key = (self.frame_index, selected, key[2], tuple(colors), scale, width)
        if (outline_key != getattr(self, "_selection_outline_key", None)
                or self._selection_layer is None or self._selection_layer not in self.viewer.layers):
            count_event(self, "selection_mesh_rebuild")
            with measure_stage(self, "selection_mesh_geometry"):
                paths, path_colors = [], []
                for cell, color in zip(cells, colors):
                    rings = make_cell_rings(cell, segments=40, rings_per_axis=1, layer_scale_zyx=scale)
                    paths.extend(rings)
                    # Preserve family identity, with a brighter, thicker contour.
                    bright = tuple(.7 * channel + .3 for channel in color[:3]) + (1.,)
                    path_colors.extend([bright] * len(rings))
                geometry = _ring_mesh(paths, path_colors, scale)
                vertices = _tube_vertices(geometry, width, scale)
                _points, _normals, faces, rgba = geometry
            with measure_stage(self, "selection_mesh_publish"):
                if self._selection_layer is None or self._selection_layer not in self.viewer.layers:
                    active = self.viewer.layers.selection.active
                    with self.viewer.layers.selection.events.blocker_all():
                        self._selection_layer = editor._create_edit_surface((vertices, faces),
                            name="Review selection outlines", scale=scale, vertex_colors=rgba,
                            opacity=1., shading="none", blending="translucent_no_depth")
                        self.viewer.layers.selection.active = active
                    self._selection_layer._studio_review_feedback = True
                else:
                    layer = self._selection_layer
                    with layer.events.blocker_all():
                        layer.data = (vertices, faces)
                        layer.vertex_colors = rgba
                        layer.scale = scale
                    layer._refresh_sync(data_displayed=True, extent=True, force=True)
            self._selection_outline_key = outline_key
        self._selection_layer.visible = bool(editor._ellipsoid_shells_visible() and self.viewer.dims.ndisplay == 3)
        self._raise_review_selection()

    @timed_stage
    def _raise_review_selection(self):
        layer = self._selection_layer
        viewer = getattr(self, "viewer", None)
        if viewer is not None and layer is not None and layer.visible:
            layers, centers = viewer.layers, self.centers
            if layer in layers and centers is not None and centers in layers:
                current, target = list(layers).index(layer), list(layers).index(centers)
                # Center disks and explicit editing handles remain above lines.
                if current != target - 1:
                    count_event(self, "selection_layer_reorder")
                    layers.move(current, target)

    def _apply_display(self, *_args):
        if self.image is not None:
            self.editor._apply_ellipsoid_opacity_to_layers()
            self.editor._apply_center_point_style_to_layers()

    def close_renderer(self):
        self.editor.close()
        self.viewer.close()


class _SplitHandle(QtWidgets.QSplitterHandle):
    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self._material = NativeGlassRegion(self, role="sync_splitter")
        self._pressed = False
        self.setAttribute(QtCore.Qt.WA_Hover)
        self.setAutoFillBackground(False)
        self.setToolTip("Resize views")
        self.setAccessibleName("Resize views")

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def mousePressEvent(self, event):
        self._pressed = event.button() == QtCore.Qt.LeftButton
        super().mousePressEvent(event)
        self.update()

    def mouseReleaseEvent(self, event):
        self._pressed = False
        super().mouseReleaseEvent(event)
        self.update()

    def paintEvent(self, event) -> None:
        bounds = QtCore.QRectF(self.rect()).adjusted(2, 2, -2, -2)
        if self._material.update(bounds, hovered=self.underMouse(), pressed=self._pressed):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(self.palette().color(QtGui.QPalette.Mid))
        painter.drawRoundedRect(bounds, 4, 4)
        painter.setBrush(self.palette().color(QtGui.QPalette.WindowText))
        for offset in (-12, -6, 0, 6, 12):
            center = QtCore.QPointF(self.width() / 2, self.height() / 2)
            if self.orientation() == QtCore.Qt.Horizontal:
                center.setY(center.y() + offset)
            else:
                center.setX(center.x() + offset)
            painter.drawEllipse(center, 1.0, 1.0)
        painter.end()


class _ReviewSplitter(QtWidgets.QSplitter):
    def createHandle(self):
        return _SplitHandle(self.orientation(), self)


class _PendingLineageInput(QtCore.QObject):
    """Block input to a pending pane without restyling its whole editor."""

    def __init__(self, parent):
        super().__init__(parent)
        self.waiting = {}

    def hold(self, editor, started):
        if not self.waiting:
            QtWidgets.QApplication.instance().installEventFilter(self)
        self.waiting[editor] = started

    def release(self, editor):
        started = self.waiting.pop(editor, None)
        if started is not None and not self.waiting:
            QtWidgets.QApplication.instance().removeEventFilter(self)
        return started

    def clear(self):
        for editor in tuple(self.waiting):
            self.release(editor)

    def eventFilter(self, watched, event):
        # QAction and QShortcut receivers need not themselves be widgets.
        if not isinstance(event, QtGui.QInputEvent) and event.type() not in (
                QtCore.QEvent.Shortcut, QtCore.QEvent.InputMethod, QtCore.QEvent.ContextMenu,
                QtCore.QEvent.DragEnter, QtCore.QEvent.DragMove, QtCore.QEvent.Drop):
            return False
        while watched is not None:
            if watched in self.waiting:
                event.accept()
                return True
            watched = watched.parent()
        return False


class SynchronizedReviewWindow(QtWidgets.QWidget):
    """Two or four adjacent frames with shared camera and explicit lineage links."""

    def __init__(self, editor, pane_count: int, parent=None, *, progress=None, embedded=False) -> None:
        if pane_count not in (2, 4):
            raise ValueError("Choose two or four synchronized panes.")
        super().__init__(parent, QtCore.Qt.Widget if embedded else QtCore.Qt.Window)
        self.setProperty("lineageReviewWindow", True)
        from .initial_state_tool import InitialStateBuilder

        self.editor = editor
        self._annotation_source = self._uses_annotations()
        self._labelled_selection = ()
        self.pane_count = pane_count
        self.store = editor._sequence_store
        if not editor.volume_paths or self.store is None:
            raise ValueError("Open a TIFF sequence before starting synchronized review.")
        self._index_paths(editor.volume_paths)
        self._generation = 0
        self._lineage_focus_generation = None
        self._lineage_input = _PendingLineageInput(self)
        self._closed = False
        self._canvas_refresh = _ReviewCanvasRefresh(self)
        self._redraw_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("F5"), self)
        self._redraw_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        self._redraw_shortcut.activated.connect(self._canvas_refresh.force_redraw)
        self._review_color_palette = None
        self._shared_refresh_timer = QtCore.QTimer(self)
        self._shared_refresh_timer.setSingleShot(True)
        self._shared_refresh_timer.timeout.connect(self.refresh_cells)
        self._playback_timer = QtCore.QTimer(self)
        self._playback_timer.setInterval(160)
        self._playback_timer.timeout.connect(self._playback_step)
        self._jobs: list[Future] = []
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="synced-tiff")
        self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="synced-prefetch")
        self._prefetch_stop = threading.Event()
        self._prefetch_job = None
        retain = getattr(self.store, "retain_cache", None)
        if callable(retain):
            retain(self)
        prepare = getattr(self.store, "prepare_gallery_playback_cache", None)
        self._prefetch_all = bool(prepare(self.sequence_indices)[0]) if callable(prepare) and not embedded else False
        self._signals = _LoadSignals(self)
        self._signals.finished.connect(self._loaded)
        self._expanded: ReviewPane | None = None
        self._split_sizes = []
        self._resizing_columns = False
        self._camera_ready = False
        self.mother: tuple[int, int] | None = None
        self.children: list[tuple[int, int]] = []
        self._selection_history = []
        self.annotation_selection = []
        self._annotation_selection_history = []
        self.setWindowTitle("Cell Universe Studio · Synchronized lineage review")
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.resize(1300, 800)
        self.setMinimumSize(760, 520)
        self.setProperty("nativeGlassTooltips", True)
        self.setStyleSheet("SynchronizedReviewWindow {background: palette(window); color: palette(window-text);}"
                           "_ReviewSplitter::handle {background: transparent; border: none;}")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        # The scientific canvases extend underneath the floating chrome.
        # AppKit samples that live content without copies or repaint timers.
        self.toolbar_widget = ReviewToolbar(self)
        self.toolbar_widget.setObjectName("syncReviewToolbar")
        self.toolbar_widget.layoutChanged.connect(self._position_review_chrome)
        self.actions_group = ReviewGlassPanel(self.toolbar_widget)
        self.outline_group = ReviewGlassPanel(self.toolbar_widget)
        self.file_group = ReviewGlassPanel(self.toolbar_widget)
        self.toolbar_groups = [self.actions_group, self.outline_group, self.file_group]
        for name, group in zip(("syncActions", "syncOutline", "syncFiles"), self.toolbar_groups):
            group.setObjectName(name)
            self.toolbar_widget.add_group(group)
        toolbar = QtWidgets.QHBoxLayout(self.actions_group)
        toolbar.setContentsMargins(8, 6, 8, 6)
        toolbar.setSpacing(5)
        self.annotation_mode = ReviewGlassButton("Labels", "tag.fill", accent="#e5b3ff")
        self.annotation_mode.setCheckable(True)
        self.annotation_mode.setToolTip("Select cells for labels; Abnormal Spheroid (?)")
        self.annotation_mode.toggled.connect(lambda _checked: self.clear_selection())
        self.move_mode = ReviewGlassButton("Move", "move.3d", accent="#77e6cb")
        self.move_mode.setCheckable(True)
        movable = bool(getattr(editor, "supports_review_center_drag", False))
        self.move_mode.setVisible(movable)
        self.move_mode.setChecked(movable)
        self.move_mode.setToolTip("Drag centers to move cells")
        self.move_mode.toggled.connect(self._set_center_drag)
        self.link_button = ReviewGlassButton("Link", "link", accent="#80eadb")
        self.link_button.setProperty("starLink", True)
        self.link_button.setToolTip("Link selected cells (L). If all earlier sources are labelled Abnormal Spheroid, each selected result in the next frame inherits that label and links to every selected source.")
        self.link_button.clicked.connect(self.link_selected)
        self.link_button.setEnabled(False)
        toolbar.addWidget(self.link_button)
        cancel = ReviewGlassButton("Clear", "xmark.circle", accent="#e5edff")
        cancel.setToolTip("Clear selection")
        cancel.clicked.connect(self.clear_selection)
        toolbar.addWidget(cancel)
        undo = ReviewGlassButton("Undo", "arrow.uturn.backward", accent="#a6ccff")
        undo.setToolTip("Undo (Command/Ctrl+Z)")
        undo.clicked.connect(self.undo_link)
        toolbar.addWidget(undo)
        earlier = ReviewGlassButton("Earlier", "arrow.backward.to.line", accent="#ffd18b")
        earlier.setToolTip("Move division earlier")
        earlier.clicked.connect(self.repair_earlier_division)
        toolbar.addWidget(earlier)
        detach = ReviewGlassButton("Detach", "scissors", accent="#ffaeae")
        detach.setToolTip("Detach branch")
        detach.clicked.connect(self.detach_selected)
        toolbar.addWidget(detach)
        toolbar.addWidget(self.annotation_mode)
        toolbar.addWidget(self.move_mode)
        file_actions = QtWidgets.QHBoxLayout(self.file_group)
        file_actions.setContentsMargins(8, 6, 8, 6)
        file_actions.setSpacing(5)
        save = ReviewGlassButton("Save", "square.and.arrow.down", accent="#8fe3be")
        save.clicked.connect(lambda: self.save(confirm=True))
        file_actions.addWidget(save)
        self.return_button = ReviewGlassButton("Monitor" if embedded else "Editor",
                                             "arrow.uturn.backward.circle", accent="#b7caff")
        self.return_button.setToolTip("Return to Algorithm Monitor" if embedded else "Return to editor")
        self.return_button.clicked.connect(lambda: self.window().close())
        file_actions.addWidget(self.return_button)
        outline_layout = QtWidgets.QHBoxLayout(self.outline_group)
        outline_layout.setContentsMargins(12, 6, 12, 6)
        outline_layout.setSpacing(10)
        self.outline_title = ReviewGlassLabel("Outline")
        self.outline_title.setFixedWidth(54)
        self.outline_title.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        self.outline_title.setToolTip("Ellipsoid outline thickness")
        outline_layout.addWidget(self.outline_title)
        self.shell_width_slider = ReviewGlassContourSlider(
            display_scale=100.0, decimals=2, accessible_name="Ellipsoid outline thickness")
        self.shell_width_slider.setRange(5, 200)
        self.shell_width_slider.setFixedSize(126, 40)
        getter = getattr(editor, "_ellipsoid_line_width_value", None)
        self.shell_width_slider.setValue(round(100 * (getter() if callable(getter) else .2)))
        self.shell_width_slider.setToolTip("Outline thickness; cell size is unchanged")
        self.shell_width_slider.valueChanged.connect(lambda value: self._sync_ellipsoid_line_width(value / 100.0))
        outline_layout.addWidget(self.shell_width_slider)
        self.outline_value = ReviewGlassLabel(f"{self.shell_width_slider.value() / 100:.2f}")
        self.outline_value.setFixedWidth(36)
        self.outline_value.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        self.shell_width_slider.valueChanged.connect(lambda value: self.outline_value.setText(f"{value / 100:.2f}"))
        outline_layout.addWidget(self.outline_value)
        from ..ui.link_guide import LinkGuide
        self.guide_button = ReviewGlassButton("Guide", accent="#ffda43")
        self.guide_button.setProperty("userGuide", True)
        self.guide_button.setToolTip("Start or close the linking guide (Esc to close)")
        file_actions.addWidget(self.guide_button)
        self.link_guide = LinkGuide(self)
        self.guide_button.clicked.connect(self.link_guide.toggle)
        self.status = ReviewStatusLabel("No selection")
        self.grid = _ReviewSplitter(QtCore.Qt.Vertical, self)
        self.grid.setChildrenCollapsible(False)
        self.grid.setHandleWidth(12)
        self.rows = []
        self.panes = []
        geometry_cache = ReviewGeometryCache()
        for row_number in range(pane_count // 2):
            row = _ReviewSplitter(QtCore.Qt.Horizontal, self.grid)
            row.setChildrenCollapsible(False)
            row.setHandleWidth(12)
            self.rows.append(row)
            row.splitterMoved.connect(lambda position, index, source=row: self._align_columns(source))
            for column in range(2):
                number = len(self.panes) + 1
                def pane_progress(message, number=number):
                    if progress is not None:
                        progress(f"View {number} of {pane_count} · {message}")
                pane_progress("Building editing controls…")
                pane = (EditorReviewPane(editor, self, row, progress=pane_progress, outer_right=bool(column))
                        if isinstance(editor, InitialStateBuilder) else ReviewPane(row))
                pane.outer_right = bool(column)
                pane.geometry_cache = geometry_cache
                width_getter = getattr(editor, "_ellipsoid_line_width_value", None)
                width_setter = getattr(editor, "set_ellipsoid_line_width", None)
                width_spin = pane.display_controls["Shell width"][1]
                if callable(width_getter):
                    width_spin.setValue(width_getter())
                if callable(width_setter):
                    width_spin.valueChanged.connect(width_setter)
                pane.cellPicked.connect(self.select_cell)
                pane.annotationRequested.connect(self.show_annotation_menu)
                pane.editRequested.connect(self.edit_frame)
                pane.expandRequested.connect(self.toggle_pane)
                row.addWidget(pane)
                self.panes.append(pane)
                if movable:
                    pane.move_center = self._move_center
                if isinstance(pane, ReviewPane):
                    pane.color_for_cell = lambda cell, *, alpha, pane=pane: (*self.color_for_cell(cell, pane.frame_index), alpha)
            row.setSizes([640, 640])
            self.grid.addWidget(row)
        self.grid.setSizes([400] * len(self.rows))
        if any(isinstance(pane, EditorReviewPane) for pane in self.panes):
            # Full editors already provide their original center and XYZ
            # handles; the old reduced renderer's drag mode does not apply.
            self.move_mode.hide()
        layout.addWidget(self.grid, 1)
        self.navigation_widget = ReviewGlassPanel(self)
        self.navigation_widget.setObjectName("syncReviewNavigation")
        self.timeline = FrameRangeSlider(self.frame_numbers, pane_count, self)
        navigation = QtWidgets.QHBoxLayout(self.navigation_widget)
        navigation.setContentsMargins(12, 6, 12, 6)
        navigation.setSpacing(6)
        self.previous_button = SequenceStepButton(-1, self)
        self.play_button = SequencePlayButton(self)
        self.next_button = SequenceStepButton(1, self)
        self.frame_input = ReviewGlassFrameInput(self)
        self.frame_input.set_frames(self.frame_numbers)
        self.frame_input.setToolTip("Enter the first frame of the synchronized range and press Return. Near the end, the last complete range is shown.")
        self.previous_button.clicked.connect(lambda: self.timeline.setValue(self.timeline.value() - 1))
        self.play_button.clicked.connect(self.toggle_playback)
        self.next_button.clicked.connect(lambda: self.timeline.setValue(self.timeline.value() + 1))
        self.frame_input.frameIndexRequested.connect(self._seek_to_frame)
        for control in (self.previous_button, self.play_button, self.next_button, self.frame_input):
            navigation.addWidget(control)
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        navigation.addWidget(self.status)
        navigation.addWidget(self.timeline, 1)
        self._position_review_chrome()
        self.camera_sync = CameraSynchronizer([pane.viewer for pane in self.panes])
        if isinstance(editor, InitialStateBuilder):
            self._scale_editors = [editor, *(pane.editor for pane in self.panes)]
            for workspace in self._scale_editors:
                workspace.voxelDisplayChanged.connect(self._sync_display_scale)
        source_viewer = getattr(editor, "napari_viewer", None)
        if source_viewer is not None:
            self.camera_sync.copy_from(source_viewer)
            self._camera_ready = True
        current_position = max((position for position, index in enumerate(self.sequence_indices)
                                if index <= editor.current_volume_index), default=0)
        self.timeline.setValue(min(current_position, self.timeline.maximum()))
        self.frame_input.set_current_index(self.timeline.value())
        self._seek_timer = QtCore.QTimer(self)
        self._seek_timer.setSingleShot(True)
        self._seek_timer.setInterval(80)
        self._seek_timer.timeout.connect(lambda: self.show_range(self.timeline.value()))
        self.timeline.valueChanged.connect(self.request_range)
        self.timeline.sliderReleased.connect(self.finish_timeline_seek)
        self._escape = QtWidgets.QShortcut(QtGui.QKeySequence("Escape"), self)
        self._escape.activated.connect(self.escape)
        # Qt resolves QAction shortcuts before napari sees its model keymap.
        # Claim this shortcut at ShortcutOverride, scoped to this top-level
        # review only; other editor windows and native dialogs stay untouched.
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.dataset_drop = None
        open_dataset = getattr(editor, "monitor_dataset_router", None)
        if not embedded and open_dataset is not None:
            from ..diagnostics.continuation_drop import ContinuationDrop
            self.dataset_drop = ContinuationDrop(self, self)
            self.dataset_drop.dropped.connect(open_dataset, QtCore.Qt.QueuedConnection)
            self.dataset_drop.rejected.connect(lambda message: QtWidgets.QMessageBox.warning(self, "Open dataset", message))
        if not self._uses_annotations():
            self.annotation_mode.setChecked(True)
            earlier.setEnabled(False)
            detach.setEnabled(False)
            self.link_button.setToolTip("Import GT to build lineage links")
        if progress is not None:
            progress("Loading first frames and annotation layers…")
        self._diagnostic_timer = QtCore.QTimer(self)
        self._diagnostic_timer.setInterval(2000)
        self._diagnostic_timer.timeout.connect(self._log_performance_state)
        self._diagnostic_timer.start()
        self.show_range(self.timeline.value(), defer_cached=progress is not None)
        from ..ui.window_dock import WindowDock
        self._window_dock = None if embedded else WindowDock(self, "Synchronized Views", "rectangle.split.2x1")
        self.apply_algorithm_access()

    def apply_algorithm_access(self):
        managed = getattr(self.editor, "_algorithm_managed", False)
        if not managed:
            return
        editable = (not getattr(self.editor, "_algorithm_running_locked", True)
                    and getattr(self.editor, "_algorithm_review_frame", None) is not None)
        for group in (self.actions_group, self.file_group):
            for button in group.findChildren(QtWidgets.QAbstractButton):
                button.setEnabled(editable or button in (self.return_button, self.guide_button))
        for pane in self.panes:
            editor = getattr(pane, "editor", None)
            if editor is not None:
                editor.apply_algorithm_access()

    def _algorithm_action_allowed(self):
        return (not getattr(self.editor, "_algorithm_managed", False) or
                (not getattr(self.editor, "_algorithm_running_locked", True)
                 and getattr(self.editor, "_algorithm_review_frame", None) is not None))

    def _position_review_chrome(self):
        if not hasattr(self, "navigation_widget"):
            return
        margin = 10
        width = max(1, self.width() - 2 * margin)
        size = self.toolbar_widget.arrange(width)
        self.toolbar_widget.setGeometry(max(margin, (self.width() - size.width()) // 2), margin, size.width(), size.height())
        self.status.setMaximumWidth(150 if self.width() < 1100 else 260)
        height = max(50, self.navigation_widget.sizeHint().height())
        self.navigation_widget.setGeometry(margin, self.height() - height - margin, width, height)
        drawers_open = any(not pane.isHidden() and hasattr(pane, "editor")
                           and pane.editor.control_panel.parent() is pane.editor
                           and not pane.editor.control_panel.isHidden() for pane in self.panes)
        # Open sidebars contain real input controls. Give the shared chrome
        # its own rows while editing those controls, instead of covering them.
        top = size.height() + 2 * margin if drawers_open else 0
        bottom = height + 2 * margin if drawers_open else 0
        self.layout().setContentsMargins(0, top, 0, bottom)
        self.layout().activate()
        self.toolbar_widget.raise_()
        self.navigation_widget.raise_()
        for pane in self.panes:
            pane._position_header()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_review_chrome()

    def showEvent(self, event):
        super().showEvent(event)
        self._position_review_chrome()
        QtCore.QTimer.singleShot(0, self._position_review_chrome)
        self._canvas_refresh.request()

    def hideEvent(self, event):
        self._canvas_refresh.cancel()
        super().hideEvent(event)

    def _sync_display_scale(self):
        # Applying a relative ratio doesn't change the physical spin boxes.
        # Refresh peers immediately, even when they keep the same frame.
        source = self.sender()
        for workspace in self._scale_editors:
            if workspace is not source:
                workspace._update_voxel_ratio_display()
                workspace.refresh_views()

    def _log_performance_state(self):
        if self._closed or not self.isVisible():
            return
        panes = []
        for pane in self.panes:
            layers = []
            for layer in pane.viewer.layers:
                data = layer.data
                shape = getattr(data, 'shape', None)
                mesh = isinstance(data, tuple) and len(data) >= 2
                layers.append(dict(name=layer.name, instance=hex(id(layer)), visible=layer.visible,
                                   shape=shape, vertices=len(data[0]) if mesh else None,
                                   faces=len(data[1]) if mesh else None))
            image = pane.image
            panes.append(dict(frame=pane.frame_index, path=str(self.paths[pane.frame_index]) if pane.frame_index is not None else None, instance=hex(id(pane)),
                              image_scale_zyx=tuple(image.scale[-3:]) if image is not None else None,
                              camera=self.camera_sync.state(pane.viewer), layers=layers,
                              canvas=hex(id(resolve_scene_canvas(getattr(pane.viewer_widget, "canvas", None))))))
        state = dict(selection=self.selected_objects(),
                     pending_loads=sum(not job.done() for job in self._jobs), panes=panes)
        # Repeated full layer lists rotated the launch and error events out of
        # the log within minutes. Preserve changes and one idle sample a minute.
        now = time.monotonic()
        if state == getattr(self, "_previous_performance_state", None) and now - self._last_state_at < 60:
            return
        self._previous_performance_state, self._last_state_at = state, now
        record_event("sync_review_performance_state", **state)

    def queue_shared_refresh(self, *, source=None):
        if not self._closed:
            publish = getattr(self.editor, "_queue_annotation_views_refresh", None)
            if callable(publish):
                publish(source=source)
            else:
                self._shared_refresh_timer.start(0)

    def _remember_selected_observations(self):
        references = getattr(self, "_pick_observations", {})
        picks = ([self.mother] if self.mother is not None else []) + self.children + self.annotation_selection
        self._pick_observations = {
            pick: references.get(pick) or _observation_reference(self.review_cells[pick[0]][pick[1]])
            for pick in picks
            if pick in references or 0 <= pick[1] < len(self.review_cells.get(pick[0], ()))
        }

    def refresh_from_model(self, *, frames=None, shape_only=False):
        """Refresh accepted edits without loading TIFFs or moving any camera."""
        if self._closed or not self._editor_matches():
            return
        if shape_only and frames is not None:
            # Axes and rotation do not change observation indices or the
            # lineage palette. Keep both throughout the drag and on release.
            self._refresh_model_panes(frames)
            return
        references = getattr(self, "_pick_observations", {})
        def remap(pick):
            if pick is None:
                return None
            cells = self.review_cells.get(pick[0], ())
            reference = references.get(pick)
            if reference is None:
                return pick if 0 <= pick[1] < len(cells) else None
            index = _observation_index(reference, cells)
            return (pick[0], index) if index is not None else None
        before = (self.mother, list(self.children), list(self.annotation_selection))
        self.mother = remap(self.mother)
        self.children = [mapped for pick in self.children if (mapped := remap(pick)) is not None]
        self.annotation_selection = [mapped for pick in self.annotation_selection if (mapped := remap(pick)) is not None]
        if self.mother is None and self.children:
            self.mother = self.children.pop(0)
        if before != (self.mother, self.children, self.annotation_selection):
            # Old row indices in selection undo must not revive another cell.
            self._selection_history = []
            self._annotation_selection_history = []
        self._pick_observations = {}
        self._remember_selected_observations()
        self._review_color_palette = None
        self.link_button.setEnabled(self._algorithm_action_allowed() and self._selected_link() is not None)
        self._refresh_model_panes(frames)

    def _refresh_model_panes(self, frames):
        with self.camera_sync.paused():
            for pane in self.panes:
                if frames is not None and pane.frame_index not in frames:
                    continue
                if isinstance(pane, EditorReviewPane) and pane.editor._review_geometry_drag_active():
                    pane.editor._review_shared_refresh_pending = True
                    continue
                self._refresh_pane(pane)

    def seek_from_pane(self, pane, index):
        if index not in self.sequence_indices or pane not in self.panes:
            return
        start = self.sequence_indices.index(index) - self.panes.index(pane)
        self.timeline.setValue(min(max(0, start), self.timeline.maximum()))

    def toggle_playback(self):
        active = not self._playback_timer.isActive()
        if active:
            self._playback_timer.start()
        else:
            self._playback_timer.stop()
        self.play_button.set_playback_state("pause" if active else "play")
        for pane in self.panes:
            if isinstance(pane, EditorReviewPane):
                pane.editor.sequence_play_button.set_playback_state("pause" if active else "play")

    def _seek_to_frame(self, index):
        if self._playback_timer.isActive():
            self.toggle_playback()
        target = min(max(0, index), self.timeline.maximum())
        self.timeline.setValue(target)
        # At the tail setValue may be unchanged, so no valueChanged signal
        # will correct an entered last-frame number to the actual range start.
        self.frame_input.set_current_index(target)

    def _playback_step(self):
        if self.timeline.value() >= self.timeline.maximum():
            self.toggle_playback()
        else:
            self.timeline.setValue(self.timeline.value() + 1)

    def _set_center_drag(self, enabled):
        for pane in self.panes:
            pane.move_center = self._move_center if enabled else None

    def _move_center(self, frame, index, center, begin):
        if not getattr(self.editor, "_algorithm_edit_allowed", lambda *_: True)(frame):
            return
        if not self._algorithm_action_allowed():
            return
        if not self._editor_matches():
            return
        try:
            self.editor.move_review_center(frame, index, center, begin)
            self.refresh_cells()
        except (ValueError, OSError, RuntimeError) as exc:
            self.status.setText("Cannot move ellipsoid")
            self.status.setToolTip(str(exc))

    def _sync_ellipsoid_line_width(self, value):
        if getattr(self, "_syncing_shell_width", False):
            return
        self._syncing_shell_width = True
        try:
            value = round(min(2., max(.05, float(value))), 2)
            with QtCore.QSignalBlocker(self.shell_width_slider):
                self.shell_width_slider.setValue(round(value * 100))
            self.outline_value.setText(f"{value:.2f}")
            getter = getattr(self.editor, "_ellipsoid_line_width_value", None)
            if callable(getter) and getter() != value:
                self.editor.set_ellipsoid_line_width(value)
            for pane in self.panes:
                spin = pane.display_controls["Shell width"][1]
                with QtCore.QSignalBlocker(spin):
                    spin.setValue(value)
                if isinstance(pane, EditorReviewPane):
                    if pane.editor._ellipsoid_line_width_value() != value:
                        pane.editor.set_ellipsoid_line_width(value)
                else:
                    pane._apply_display()
        finally:
            self._syncing_shell_width = False

    def _owns_frame_key_target(self, watched):
        from ..ui.frame_navigation_keys import owns_frame_key_target
        return owns_frame_key_target(self, watched)

    def _step_frame_key(self, delta, *, source="qt"):
        if self._closed:
            return
        self._playback_timer.stop()
        self.play_button.set_playback_state('play')
        before = self.timeline.value()
        self.timeline.setValue(before + delta)
        record_event('frame_key_navigation', workspace='sync', source=source,
                     before=before, target=self.timeline.value(), delta=delta)

    def _review_shortcut_action(self, event):
        if event.type() not in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress):
            return None
        modifiers = int(event.modifiers()) & ~int(QtCore.Qt.KeypadModifier)
        command = int(QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
        shift = int(QtCore.Qt.ShiftModifier)
        if modifiers & command and not modifiers & ~command:
            if event.key() == QtCore.Qt.Key_Z:
                return "undo"
            if event.key() == QtCore.Qt.Key_S and getattr(self.editor, "_algorithm_managed", False):
                return "save"
        if modifiers & ~shift:
            return None
        if event.key() == QtCore.Qt.Key_L:
            return "link"
        # Qt may report the produced '?' or the physical '/' with Shift,
        # depending on the keyboard layout and native canvas event path.
        from ..ui.frame_navigation_keys import abnormal_label_key
        if abnormal_label_key(event):
            return "abnormal"
        return None

    def _handle_review_shortcut(self, watched, event):
        action = self._review_shortcut_action(event)
        if (self._closed or action is None or not self._owns_frame_key_target(watched)
                or QtWidgets.QApplication.activeModalWidget() is not None
                or QtWidgets.QApplication.activePopupWidget() is not None):
            return False
        # Typing a name, description or frame number must retain normal text
        # entry and text undo. A read-only text display does not own these keys.
        for target in (watched, QtWidgets.QApplication.focusWidget()):
            if (action != "save" and isinstance(target, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit))
                    and not target.isReadOnly()):
                return False
        event.accept()
        if event.type() == QtCore.QEvent.KeyPress and not event.isAutoRepeat():
            if action == "save":
                self.save(confirm=True)
            elif action == "undo":
                self.undo_link()
            elif action == "link":
                self.link_selected()
            elif self.selected_objects():
                self.label_selected("Abnormal Spheroid")
        return True

    def eventFilter(self, watched, event) -> bool:
        if (event.type() == QtCore.QEvent.Expose and self._canvas_refresh.pending
                and watched is self.window().windowHandle()):
            self._canvas_refresh.request()
        if (event.type() == QtCore.QEvent.WindowActivate and isinstance(watched, QtWidgets.QWidget)
                and watched.isWindow() and self.isVisible()):
            record_event("sync_foreground_window", window=type(watched).__name__,
                         review_active=watched is self.window(), fullscreen=self.window().isFullScreen(),
                         start=self.timeline.value())
        if event.type() not in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress):
            return False
        if (watched is getattr(self, "frame_input", None)
                and event.type() == QtCore.QEvent.ShortcutOverride
                and event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter, QtCore.Qt.Key_Escape)):
            event.accept()
            return True
        from ..ui.frame_navigation_keys import frame_key_delta
        delta = frame_key_delta(event)
        if (not self._closed and delta is not None
                and self._owns_frame_key_target(watched)
                and QtWidgets.QApplication.activeModalWidget() is None
                and QtWidgets.QApplication.activePopupWidget() is None):
            event.accept()
            if event.type() == QtCore.QEvent.KeyPress:
                self._step_frame_key(delta)
            return True
        if self._handle_review_shortcut(watched, event):
            return True
        if (not self._closed
                and event.type() in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress)
                and isinstance(watched, QtWidgets.QWidget)
                and watched.window() is self
                and QtWidgets.QApplication.activeModalWidget() is None
                and QtWidgets.QApplication.activePopupWidget() is None
                and event.key() in (QtCore.Qt.Key_N, QtCore.Qt.Key_S)
                and event.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)):
            active_pane = next((pane for pane in self.panes if isinstance(pane, EditorReviewPane)
                               and pane.editor._belongs_to_initializer(watched)), None)
            if active_pane is not None and event.key() == QtCore.Qt.Key_N:
                return False
            event.accept()
            if event.type() == QtCore.QEvent.KeyPress and not event.isAutoRepeat():
                if event.key() == QtCore.Qt.Key_S:
                    if active_pane is not None:
                        active_pane.editor.show_save_confirmation()
                    else:
                        self.save(confirm=True)
            return True
        return super().eventFilter(watched, event)

    def open_maximized(self) -> None:
        # Position before maximizing so it uses the editor's
        # display, not whichever monitor last owned a new top-level window.
        screen = self.editor.screen() if hasattr(self.editor, "screen") else self.screen()
        if screen is not None:
            self.setGeometry(screen.availableGeometry())
        with trace_operation(self, "review_window.showMaximized"):
            self.showMaximized()
        with trace_operation(self, "review_window.raise"):
            self.raise_()
        with trace_operation(self, "review_window.activate"):
            self.activateWindow()
        # Returning to a covered, still-visible review does not fire showEvent.
        self._canvas_refresh.request()

    def _index_paths(self, paths):
        from .initial_state_tool import infer_tiff_frame_number
        self.paths = tuple(paths)
        numbers = (infer_tiff_frame_number(path) for path in self.paths)
        self._frame_numbers_by_index = [number if number is not None else index + 1
                                        for index, number in enumerate(numbers)]
        self.sequence_indices = canonical_review_indices(self.paths)
        self._previous_frame_index = dict(zip(self.sequence_indices[1:], self.sequence_indices))
        self.frame_numbers = [self._frame_numbers_by_index[index] for index in self.sequence_indices]

    def show_accepted_frames(self, index, images, finished):
        """Extend the timeline, following its end only if the user is still there."""
        at_end = (self.timeline.value() == self.timeline.maximum()
                  and not self.timeline.isSliderDown() and not self._seek_timer.isActive()
                  and any(p.frame_index == self.sequence_indices[-1] for p in self.panes))
        previous_end = self.sequence_indices[-1]
        self._index_paths(self.editor.volume_paths)
        with QtCore.QSignalBlocker(self.timeline):
            self.timeline.set_frames(self.frame_numbers)
        self.frame_input.set_frames(self.frame_numbers, self.timeline.value())
        self._review_color_palette = None
        if not at_end or index == previous_end:
            for pane in self.panes:
                if pane.frame_index is not None:
                    editor = pane.editor
                    editor._editing_source = ("annotations" if editor._frame_has_gt_annotations(pane.frame_index)
                                              else "working")
                    editor._refresh_editing_source_controls()
            self.refresh_from_model()
            self.apply_algorithm_access()
            if index != previous_end:
                self._announce_ready_frame(index)
            finished("")
            return
        position = self.sequence_indices.index(index)
        start = max(0, position + 1 - self.pane_count)
        visible = self.sequence_indices[start:position + 1]
        self.show_range(start, frame_indices=visible, prepared=images, finished=finished)

    def _announce_ready_frame(self, index):
        frame = self._frame_numbers_by_index[index]
        self.show_frame_notice(f"Frame {frame} is ready. Use the timeline to view it.")

    def show_frame_notice(self, message):
        notice = getattr(self, "_frame_notice", None)
        if notice is None:
            notice = self._frame_notice = QtWidgets.QLabel(self)
            notice.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            notice.setTextFormat(QtCore.Qt.PlainText)
            notice.setWordWrap(True)
            self._frame_notice_timer = QtCore.QTimer(notice)
            self._frame_notice_timer.setSingleShot(True)
            self._frame_notice_timer.timeout.connect(notice.hide)
        palette = self.palette()
        background = palette.color(QtGui.QPalette.ToolTipBase).name()
        foreground = palette.color(QtGui.QPalette.ToolTipText).name()
        notice.setStyleSheet(f"background-color: {background}; color: {foreground};"
                             "padding: 8px 12px; border-radius: 8px;")
        notice.setText(message)
        notice.setMaximumWidth(max(120, min(460, self.width() - 24)))
        notice.adjustSize()
        nav_y = self.navigation_widget.mapTo(self, QtCore.QPoint()).y()
        notice.move(max(0, (self.width() - notice.width()) // 2), max(0, nav_y - notice.height() - 8))
        notice.show()
        notice.raise_()
        self._frame_notice_timer.start(6500)

    def _editor_matches(self) -> bool:
        valid = self.store is self.editor._sequence_store and tuple(self.editor.volume_paths) == self.paths
        if not valid:
            self._prefetch_stop.set()
            self.status.setText("Dataset changed · Reopen Sync View")
            self.link_button.setEnabled(False)
        return valid

    def _uses_annotations(self):
        check = getattr(self.editor, "_editing_annotations", None)
        return check() if callable(check) else True

    @property
    def review_cells(self):
        mixed_sources = getattr(self.editor, "_review_cells_by_index", None)
        if callable(mixed_sources):
            return mixed_sources()
        if self._uses_annotations():
            return self.editor._sequence_editable_cells_by_index
        return self.editor._working_cells_by_index

    def _align_columns(self, source) -> None:
        if self._resizing_columns or self._expanded is not None:
            return
        self._resizing_columns = True
        try:
            for row in self.rows:
                if row is not source:
                    row.setSizes(source.sizes())
        finally:
            self._resizing_columns = False

    def toggle_pane(self, pane: ReviewPane) -> None:
        if self._expanded is pane:
            self.restore_grid()
            return
        if self._expanded is not None:
            self.restore_grid()
        self._split_sizes = [self.grid.sizes(), *(row.sizes() for row in self.rows)]
        self._expanded = pane
        for row in self.rows:
            row.setVisible(pane in [row.widget(index) for index in range(row.count())])
        for other in self.panes:
            other.setVisible(other is pane)
            other.expand.setChecked(other is pane)
        self._position_review_chrome()
        self._canvas_refresh.request()

    def restore_grid(self) -> None:
        self._expanded = None
        for row in self.rows:
            row.show()
        for pane in self.panes:
            pane.show()
            pane.expand.setChecked(False)
        if self._split_sizes:
            self.grid.setSizes(self._split_sizes[0])
            for row, sizes in zip(self.rows, self._split_sizes[1:]):
                row.setSizes(sizes)
        self._position_review_chrome()
        self._canvas_refresh.request()

    def escape(self) -> None:
        if not self.link_guide.isHidden():
            self.link_guide.hide()
            return
        if self._expanded is not None:
            self.restore_grid()
        elif self.isFullScreen():
            self.showNormal()

    def request_range(self, start: int) -> None:
        # Invalidate in-flight reads immediately; render only the latest drag
        # target after a short quiet interval, not every intermediate frame.
        self._generation += 1
        self.frame_input.set_current_index(start)
        self._seek_timer.start()

    def finish_timeline_seek(self):
        # A slow drag can outlast the seek timer. Release only flushes work
        # that has not started, including when the TIFF read is still in flight.
        if self._seek_timer.isActive():
            self.show_range(self.timeline.value())

    @timed_stage
    def show_lineage_record(self, frame, index):
        cells = self.review_cells.get(frame, ())
        if frame not in self.sequence_indices or not 0 <= index < len(cells):
            raise ValueError('The selected record is not available in synchronized views.')
        self._playback_timer.stop()
        self.play_button.set_playback_state('play')
        start = min(self.sequence_indices.index(frame), max(0, len(self.sequence_indices) - self.pane_count))
        self._show_lineage_range(start, self.sequence_indices[start:start + self.pane_count])
        if not any(p.frame_index == frame for p in self.panes):
            raise ValueError('Finish pending edits before navigating to this record.')
        self.annotation_selection = [(frame, index)]
        self.refresh_selection()
        cell = cells[index]
        center = tuple(np.asarray((cell.z, cell.y, cell.x)) * np.asarray(self.editor._layer_scale()))
        self._lineage_focus_generation = self._generation
        for pane in self.panes:
            pane.viewer.camera.center = center
        record_event('review_record_navigation', frame=frame, index=index, identity=cell.source_node_id)

    def show_lineage_event(self, mother, daughters):
        if len(daughters) not in (1, 2):
            raise ValueError("Select one recorded link or a binary division.")
        record_event("review_division_navigation", mother=mother, daughters=daughters)
        frames = [mother[0], daughters[0][0]]
        if self.pane_count != 2 or any(frame not in self.sequence_indices for frame in frames):
            raise ValueError("The event frames are not available in this TIFF sequence.")
        if any(frame != frames[1] for frame, _ in daughters):
            raise ValueError("Daughters must share one frame for two-view navigation.")
        self._playback_timer.stop()
        self.play_button.set_playback_state("play")
        self._show_lineage_range(self.sequence_indices.index(frames[0]), frames)
        if [pane.frame_index for pane in self.panes] != frames:
            raise ValueError("Finish pending edits before navigating to this division.")
        self.annotation_selection = [mother, *daughters]
        self.refresh_selection()
        cells = [self.review_cells[frame][index] for frame, index in self.annotation_selection]
        scale = np.asarray(self.editor._layer_scale())
        center = np.mean([[cell.z, cell.y, cell.x] for cell in cells], axis=0) * scale
        self._lineage_focus_generation = self._generation
        for pane in self.panes:
            pane.viewer.camera.center = tuple(center)
        self.status.setText("Recorded continuation" if len(daughters) == 1 else "Recorded division")

    def _show_lineage_range(self, start, frames):
        # Selecting another record in a displayed pair only changes selection.
        # An outstanding seek or partially displayed range must still be resolved.
        if (not self._seek_timer.isActive() and self.timeline.value() == start
                and len(frames) == len(self.panes)
                and all(pane.frame_index == frame and pane._image_frame_index == frame
                        and pane.image is not None and pane.image.visible
                        for pane, frame in zip(self.panes, frames))):
            self.clear_selection(refresh=False)
        else:
            generation = self._generation
            self.show_range(start, frame_indices=frames, defer_cached=self.isVisible(), lineage_jump=True)
            if generation == self._generation:
                raise ValueError("Finish pending edits before navigating to this record.")
        # The picks were cleared once by the range change. Avoid repainting
        # the old selection on both panes as a side effect of the mode toggle.
        with QtCore.QSignalBlocker(self.annotation_mode):
            self.annotation_mode.setChecked(True)

    def show_range(self, start: int, *, frame_indices=None, prepared=None, finished=None,
                   defer_cached=False, lineage_jump=False) -> None:
        if self._closed or not self._editor_matches():
            if finished:
                finished("The dataset changed before the new TIFFs could be displayed.")
            return
        self._seek_timer.stop()
        for pane in self.panes:
            process = getattr(getattr(pane, "editor", None), "auto_process", None)
            if process is not None and process.state() != QtCore.QProcess.NotRunning:
                self.status.setText("Detection running · Frame navigation paused")
                with QtCore.QSignalBlocker(self.timeline):
                    first = self.panes[0].frame_index
                    if first in self.sequence_indices:
                        self.timeline.setValue(self.sequence_indices.index(first))
                        self.frame_input.set_current_index(self.timeline.value())
                if finished:
                    finished(self.status.text())
                return
            if isinstance(pane, EditorReviewPane) and not pane.editor._resolve_pending_auto_result("opening another synchronized frame"):
                with QtCore.QSignalBlocker(self.timeline):
                    first = self.panes[0].frame_index
                    if first in self.sequence_indices:
                        self.timeline.setValue(self.sequence_indices.index(first))
                        self.frame_input.set_current_index(self.timeline.value())
                if finished:
                    finished("Frame navigation is paused for the current edit.")
                return
        start = min(max(0, start), self.timeline.maximum())
        record_event("sync_review_range", start=start,
                     frames=[self._frame_numbers_by_index[index]
                             for index in self.sequence_indices[start:start+len(self.panes)]])
        if self.timeline.value() != start:
            with QtCore.QSignalBlocker(self.timeline):
                self.timeline.setValue(start)
        self.frame_input.set_current_index(start)
        self._generation += 1
        generation = self._generation
        self._lineage_input.clear()
        jump_started = time.monotonic() if lineage_jump else None
        for job in self._jobs:
            job.cancel()
        self._jobs.clear()
        visible_indices = list(frame_indices) if frame_indices is not None else self.sequence_indices[start:start + len(self.panes)]
        existing = {pane._image_frame_index: pane.image.data for pane in self.panes if pane.image is not None}
        if prepared:
            existing.update(prepared)
        self.clear_selection(refresh=False)
        pending = []
        with self.camera_sync.paused():
            for offset, pane in enumerate(self.panes):
                position = start + offset
                camera = self.camera_sync.state(pane.viewer)
                if offset >= len(visible_indices):
                    pane.prepare_frame(None, "No frame available")
                    self.camera_sync.restore(pane.viewer, camera)
                    continue
                index = visible_indices[offset]
                cached = existing.get(index)
                if cached is None:
                    cached = self.store.peek(index)
                ready = cached is not None and finished is None and not defer_cached
                if lineage_jump and not ready and isinstance(pane, EditorReviewPane):
                    # Only block the editor still waiting for its image. The
                    # timeline and other panes can take another request now.
                    self._lineage_input.hold(pane.editor, jump_started)
                    ready = True
                pane.prepare_frame(index, f"Frame {self._frame_numbers_by_index[index]} · Loading…",
                                   ready=ready)
                self.camera_sync.restore(pane.viewer, camera)
                if cached is not None:
                    if finished or defer_cached:
                        pending.append((index, cached))
                    else:
                        self._loaded(generation, index, cached, "")
                    continue
                pane.set_loading(True)
                job = self._executor.submit(self.store.load, index)
                signals = self._signals

                def completed(future, frame=index, token=generation, bridge=signals):
                    if future.cancelled():
                        return
                    try:
                        data, error = future.result(), ""
                    except Exception as exc:
                        data, error = None, str(exc)
                    try:
                        bridge.finished.emit(token, frame, data, error)
                    except RuntimeError:
                        pass  # The window closed while the disk read finished.

                job.add_done_callback(completed)
                self._jobs.append(job)
        if not getattr(self.editor, "_algorithm_managed", False):
            self._prefetch_range(start)
        if finished or (defer_cached and pending):
            # Each canvas publishes its layers in its own turn of the UI loop.
            # The other pane remains labelled Loading until its TIFF is visible.
            def display_next():
                if self._closed:
                    return
                if generation != self._generation:
                    # The user scrubbed during publication. The new TIFF and
                    # outlines remain ready in the timeline's shared cache.
                    if finished:
                        self._announce_ready_frame(visible_indices[-1])
                        finished("")
                    return
                index, volume = pending.pop(0)
                if not self._loaded(generation, index, volume, "") and finished:
                    finished(f"Could not display the accepted TIFF {self.paths[index].name}.")
                elif pending:
                    QtCore.QTimer.singleShot(8, display_next)
                elif finished:
                    finished("")
            if finished and len(pending) != len(visible_indices):
                finished("Missing decoded TIFF for the accepted range.")
            else:
                QtCore.QTimer.singleShot(8, display_next)

    def _prefetch_range(self, start):
        """Decode once for every pane; keep full sequences only when RAM fits."""
        self._prefetch_stop.set()
        if self._prefetch_job is not None:
            self._prefetch_job.cancel()
        stop = self._prefetch_stop = threading.Event()
        count = len(self.sequence_indices)
        if self._prefetch_all:
            positions = [(start + offset) % count for offset in range(count)]
        else:
            # The existing window already owns its visible arrays. Prefetch
            # at most half the bounded raw cache, leaving space for them.
            capacity = max(1, int(getattr(self.store, "_cache_size_limit", 4)) // 2)
            positions = list(range(start + self.pane_count, min(count, start + self.pane_count + capacity)))
            positions += list(range(max(0, start - min(2, capacity)), start))
            positions = positions[:capacity]
        indices, store = tuple(self.sequence_indices[p] for p in positions), self.store

        def warm():
            for index in indices:
                if stop.is_set():
                    return
                if store.peek(index) is None:
                    try:
                        store.load(index)
                    except Exception:
                        # An actual seek reports the error on its pane. A
                        # speculative read must not replace current content.
                        continue
        self._prefetch_job = self._prefetch_executor.submit(warm)

    @QtCore.Slot(int, int, object, str)
    @timed_stage
    def _loaded(self, generation: int, index: int, data, error: str) -> bool:
        if self._closed or generation != self._generation or not self._editor_matches():
            return False
        pane = next((pane for pane in self.panes if pane.frame_index == index), None)
        if pane is None:
            return False
        if error:
            if self._lineage_input.release(getattr(pane, "editor", None)) is not None:
                pane.editor.setEnabled(False)
            pane.set_loading(False)
            pane.label.setText(f"Frame {self._frame_numbers_by_index[index]} · Could not load TIFF")
            self.status.setText(f"Frame {self._frame_numbers_by_index[index]} · TIFF load failed")
            self.status.setToolTip(f"{self.paths[index].name}: {error}")
            return False
        first_image = pane._image_frame_index is None
        camera = self.camera_sync.state(pane.viewer)
        try:
            with self.camera_sync.paused():
                pane.set_volume(data, self.editor._layer_scale(),
                                getattr(self.editor, "_volume_contrast_limits", None),
                                getattr(self.editor, "_volume_gamma", 1.0))
                native = getattr(getattr(pane.viewer_widget, "canvas", None), "native", None)
                guard = getattr(native, "_studio_camera_gesture_guard", None)
                if guard is not None:
                    guard.set_orbit_layer(pane.image)
                self._refresh_pane(pane)
                if self._camera_ready:
                    self.camera_sync.restore(pane.viewer, camera)
                else:
                    pane.viewer.reset_view()
                    if self._lineage_focus_generation == generation:
                        pane.viewer.camera.center = camera['center']
                    self._camera_ready = True
            # Even when called from show_range's paused block, the first
            # successful frame must seed every camera exactly once.
            state = self.camera_sync.state(pane.viewer)
            with self.camera_sync.paused():
                for other in self.panes:
                    self.camera_sync.restore(other.viewer, state)
        except Exception as exc:
            if self._lineage_input.release(getattr(pane, "editor", None)) is not None:
                pane.editor.setEnabled(False)
            pane.label.setText(f"Frame {self._frame_numbers_by_index[index]} · Display error")
            self.status.setText(f"Frame {self._frame_numbers_by_index[index]} · Display failed")
            self.status.setToolTip(f"{self.paths[index].name}: {exc}")
            log_error = getattr(self.editor, "_log_napari_error", None)
            if callable(log_error):
                log_error("synced_review_display", traceback.format_exc())
            return False
        started = self._lineage_input.release(getattr(pane, "editor", None))
        if started is not None:
            frame_number = self._frame_numbers_by_index[index]
            record_event("lineage_pane_ready", generation=generation,
                         frame=frame_number,
                         elapsed_ms=(time.monotonic() - started) * 1000,
                         scope="range request to TIFF and annotation layer publication, before GPU draw")
            # Correlate the next canvas draw and frame swap with publication.
            # The diagnostic timer merges bursts without forcing a new draw.
            pane.editor._queue_render_diagnostics(f"lineage-jump-{generation}-frame-{frame_number}")
        if first_image and self.isVisible():
            self._canvas_refresh.request()
        return True

    def _refresh_pane(self, pane) -> None:
        if pane.frame_index is None or pane.image is None or not pane.image.visible:
            return
        if isinstance(pane, EditorReviewPane):
            grouped = (pane.editor._sequence_editable_cells_by_index if pane.editor._editing_annotations()
                       else pane.editor._working_cells_by_index)
            cells = grouped.get(pane.frame_index, [])
        else:
            grouped = self.review_cells
            cells = grouped.get(pane.frame_index, [])
        selected = [cell for frame, cell in self.selected_objects()
                    if frame == pane.frame_index]
        pane.set_cells(cells, self.editor._layer_scale(), selected)
        linked = sum(bool(getattr(cell, "manual_lineage_linked", False)) for cell in cells)
        categorized = sum(bool(getattr(cell, "object_category", "")) for cell in cells)
        index = pane.frame_index
        dataset = frame_dataset_name(self.editor, self.paths[index])
        previous = grouped.get(self._previous_frame_index.get(index), [])
        pane.label.setText(frame_information(dataset, self._frame_numbers_by_index[index], cells, previous))
        pane.label.setToolTip(f"{linked} reviewed · {categorized} categorized\n{self.paths[pane.frame_index]}")

    @timed_stage
    def refresh_cells(self) -> None:
        self.refresh_from_model()

    def color_for_cell(self, cell, frame):
        from ..ui.review_colors import ReviewColorPalette, review_color
        first = self.sequence_indices[0]
        if self._review_color_palette is None:
            from .lineage_tree import BranchReviewColors
            self._branch_review_colors = BranchReviewColors()
            grouped = self.review_cells
            self._branch_review_colors.update(grouped, self._frame_numbers_by_index)
            self._review_color_palette = ReviewColorPalette(grouped.get(first, ()))
        branch_color = self._branch_review_colors.color(cell)
        if branch_color is not None:
            return branch_color
        return review_color(cell, frame_index=frame, first_frame_index=first,
                            palette=self._review_color_palette)

    @timed_stage
    def refresh_selection(self):
        """Pending picks change only feedback, never scientific tube meshes."""
        if self._closed or not self._editor_matches():
            return
        self._remember_selected_observations()
        self.link_button.setEnabled(self._algorithm_action_allowed() and self._selected_link() is not None)
        selected = self.selected_objects()
        for pane in self.panes:
            if pane.frame_index is not None and pane.image is not None and pane.image.visible:
                pane._set_selection([index for frame, index in selected if frame == pane.frame_index])

    def clear_selection(self, checked=False, *, refresh=True) -> None:
        self.mother = None
        self.children = []
        self._selection_history = []
        self.annotation_selection = []
        self._annotation_selection_history = []
        self._pick_observations = {}
        self.link_button.setEnabled(False)
        self.status.setText("No selection")
        self.status.setToolTip("")
        if refresh:
            self.refresh_selection()

    def select_cell(self, frame: int, index: int, *, remove=False) -> None:
        record_event("review_pick", frame_index=frame, cell_index=index, remove=remove)
        before = (self.mother, list(self.children))
        before_annotations = list(self.annotation_selection)

        def record_result(reason, accepted):
            record_event("sync_review_pick", frame=(self._frame_numbers_by_index[frame]
                         if 0 <= frame < len(self._frame_numbers_by_index) else None),
                         frame_index=frame, cell_index=index, remove=bool(remove),
                         reason=reason, accepted=accepted,
                         before={"mother": before[0], "children": before[1],
                                 "annotations": before_annotations},
                         after={"mother": self.mother, "children": list(self.children),
                                "annotations": list(self.annotation_selection)},
                         mother=self.mother, children=list(self.children))

        if not self._editor_matches():
            record_result("editor_changed", False)
            return
        cells = self.review_cells.get(frame, [])
        if not 0 <= index < len(cells):
            record_result("cell_unavailable", False)
            return
        if not hasattr(self, "_pick_observations"):
            self._pick_observations = {}
        self._pick_observations[(frame, index)] = _observation_reference(cells[index])
        self.status.setToolTip(audit_details(cells[index]))
        if self.annotation_mode.isChecked():
            self._annotation_selection_history.append(list(self.annotation_selection))
            self._annotation_selection_history = self._annotation_selection_history[-30:]
            item = (frame, index)
            if item in self.annotation_selection:
                self.annotation_selection.remove(item)
            else:
                self.annotation_selection.append(item)
            count = len(self.annotation_selection)
            link = self._selected_link()
            message = _link_summary(link) if link else f"{count} selected" if count else "No selection"
            audit = audit_reasons(cells[index])
            self.status.setText(message + (" · Needs review" if audit else ""))
            record_result("annotation_toggled", True)
            self.refresh_selection()
            return
        item = (frame, index)
        picks = self.selected_objects() + [item]
        first = next((f for f in self.sequence_indices if any(p[0] == f for p in picks)), None)
        abnormal = first is not None and all(
            0 <= i < len(self.review_cells.get(f, [])) and explicitly_abnormal(self.review_cells[f][i])
            for f, i in picks if f == first)
        after, reason = _lineage_pick_state(self.mother, self.children, item,
                                           self.sequence_indices, remove=remove, abnormal=abnormal)
        rejected = {
            "frame_unavailable": "Frame unavailable",
            "nonadjacent_frames": "Adjacent frames required",
            "too_many_provisional_picks": "Two selected · Mother required",
            "multiple_mothers": "Only one mother allowed",
            "too_many_children": "Two daughters already selected",
        }
        if reason in rejected:
            self.status.setText(rejected[reason])
            record_result(reason, False)
            return
        self.mother, self.children = after
        record_result(reason, reason != "not_selected")
        if after == before:
            # Refocusing geometry never toggles or adds a lineage pick.
            self.refresh_selection()
            return
        self._selection_history.append(before)
        self._selection_history = self._selection_history[-30:]
        link = self._selected_link()
        if link is not None:
            message = _link_summary(link)
        elif self.mother is not None:
            count = 1 + len(self.children)
            message = f"{count} selected · Frame {self._frame_numbers_by_index[self.mother[0]]}"
        else:
            message = "No selection"
        audit = audit_reasons(cells[index])
        self.status.setText(message + (" · Needs review" if audit else ""))
        self.refresh_selection()

    def selection_roles(self, frame, indices):
        """Name every accumulated pick independently from geometry focus."""
        link = self._selected_link()
        if link is None:
            return ["Selected" for _ in indices]
        mother_frame, mother_index, child_frame, children = link
        if isinstance(mother_index, tuple):
            return ["Source" if frame == mother_frame and index in mother_index else
                    "Result" if frame == child_frame and index in children else "Selected" for index in indices]
        mother = (mother_frame, mother_index)
        children = [(child_frame, index) for index in children]
        return ["Mother" if (frame, index) == mother else
                f"Child {children.index((frame, index)) + 1}" if (frame, index) in children else
                "Selected" for index in indices]

    def selected_objects(self):
        return list(self.annotation_selection) if self.annotation_mode.isChecked() else ([self.mother] if self.mother else []) + self.children

    def _selected_link(self):
        """Derive the same valid link for either selection mode, without mutation."""
        selected = self.selected_objects()
        if len(selected) < 2 or len(set(selected)) != len(selected):
            return None
        by_frame = {}
        for frame, index in selected:
            if frame not in self.sequence_indices or not 0 <= index < len(self.review_cells.get(frame, [])):
                return None
            by_frame.setdefault(frame, []).append(index)
        if len(by_frame) != 2:
            return None
        first, second = sorted(by_frame, key=self.sequence_indices.index)
        if self.sequence_indices.index(second) != self.sequence_indices.index(first) + 1:
            return None
        if all(explicitly_abnormal(self.review_cells[first][i]) for i in by_frame[first]):
            return first, tuple(by_frame[first]), second, by_frame[second]
        if (len(by_frame[first]) != 1 or len(by_frame[second]) > 2
                or any(explicitly_abnormal(self.review_cells[second][i]) for i in by_frame[second])):
            return None
        return first, by_frame[first][0], second, by_frame[second]

    def show_annotation_menu(self, frame, index):
        if not self._algorithm_action_allowed():
            return
        if not self._editor_matches():
            return
        cells = self.review_cells.get(frame, [])
        if not 0 <= index < len(cells):
            return
        if (frame, index) not in self.selected_objects():
            if self.annotation_mode.isChecked():
                self.select_cell(frame, index)
            else:
                self.clear_selection(refresh=False)
                self.mother = (frame, index)
                self.refresh_selection()
        menu = QtWidgets.QMenu(self)
        selected = self.selected_objects()
        targets = [self.review_cells[f][i] for f, i in selected]
        menu.addAction("Display on lineage tree", lambda: self.editor.display_cell_on_lineage_tree(frame, index))
        menu.addSeparator()
        populate_cell_label_menu(menu, targets, self.label_selected, self)
        categories = menu.addMenu("Add Category")
        for category in OBJECT_CATEGORY_CHOICES:
            categories.addAction(category, lambda _checked=False, value=category: self.annotate_selected(category=value))
        categories.addAction("Custom category…", self.custom_category)
        categories.addSeparator()
        categories.addAction("Clear category", lambda: self.annotate_selected(category=""))
        menu.addAction("Add Description…", self.edit_description)
        menu.exec_(QtGui.QCursor.pos())

    def label_selected(self, label, remove=False):
        if not self._algorithm_action_allowed():
            return
        if not self._editor_matches():
            return
        try:
            changed = self.editor.label_review_objects(self.selected_objects(), label, remove)
        except (ValueError, RuntimeError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cell label", str(exc))
            return
        self.refresh_cells()
        self._annotation_selection_history = []
        self._selection_history = []
        self._labelled_selection = tuple(self.selected_objects())
        failed = bool(getattr(self.editor, "_recovery_write_error_fingerprint", ""))
        self.status.setText("Labels updated · Recovery failed · Save CSV now" if failed else
                            "Labels updated · CSV not saved" if changed else "Labels unchanged")

    def custom_category(self):
        text, accepted = QtWidgets.QInputDialog.getText(self, "Add Category", "Category for the selected objects:")
        if accepted and text.strip():
            self.annotate_selected(category=text)

    def edit_description(self):
        if not self._algorithm_action_allowed():
            return
        objects = self.selected_objects()
        if not objects:
            return
        values = {self.review_cells[f][i].description for f, i in objects}
        current = next(iter(values)) if len(values) == 1 else ""
        text, accepted = QtWidgets.QInputDialog.getMultiLineText(self, "Add Description", "Description for all selected objects (replaces their descriptions):", current)
        if accepted:
            self.annotate_selected(description=text)

    def annotate_selected(self, *, category=None, description=None):
        if not self._algorithm_action_allowed():
            return
        if not self._editor_matches():
            return
        selected = self.selected_objects()
        try:
            changed = self.editor.annotate_review_objects(selected, category=category, description=description)
        except (ValueError, RuntimeError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "Object annotation", str(exc))
            return
        # Keep both the batch and selection mode. Metadata must not silently
        # switch interaction modes or disable a pending valid lineage link.
        self._annotation_selection_history = []
        self._selection_history = []
        self.refresh_cells()
        failed = bool(getattr(self.editor, "_recovery_write_error_fingerprint", ""))
        self.status.setText("Annotations updated · Recovery failed · Save CSV now" if failed else
                            "Annotations updated · CSV not saved" if changed else "Annotations unchanged")

    def link_selected(self) -> None:
        if not self._algorithm_action_allowed():
            return
        from ..tracking.manual_lineage import LineageConflictError
        if not self._editor_matches():
            return
        candidate = self._selected_link()
        if candidate is None:
            self.link_button.setEnabled(False)
            return
        try:
            result = self.editor.synced_review_link(*candidate)
            if result is False:
                return
        except LineageConflictError as exc:
            dialog = QtWidgets.QMessageBox(self)
            dialog.setWindowTitle("Replace existing lineage connection?")
            dialog.setIcon(QtWidgets.QMessageBox.Warning)
            dialog.setText(str(exc))
            dialog.setInformativeText(
                "Replace the existing connection with the mother and children you selected?\n\n"
                "Earlier frames and cell shapes stay unchanged. Later branches keep their internal "
                "relationships and inherit this mother's family color. Former children you did not "
                "select become independent branches.\n\n"
                "Undo restores the whole replacement. A recovery draft is saved; the CSV changes only when you Save.")
            replace_button = dialog.addButton("Replace connection", QtWidgets.QMessageBox.AcceptRole)
            cancel = dialog.addButton(QtWidgets.QMessageBox.Cancel)
            dialog.setDefaultButton(cancel)
            dialog.setEscapeButton(cancel)
            dialog.exec_()
            if dialog.clickedButton() is not replace_button:
                return
            try:
                result = self.editor.synced_review_link(*candidate, replace_existing=True)
                if result is False:
                    return
            except (ValueError, RuntimeError) as replacement_error:
                QtWidgets.QMessageBox.warning(self, "Cannot replace lineage connection", str(replacement_error))
                return
        except (ValueError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Lineage link", str(exc))
            return
        if self.link_guide.isVisible():
            self.link_guide.completed = True
        self.clear_selection(refresh=False)
        self.refresh_cells()
        self.status.setText("Linked · Recovery failed · Save CSV now" if getattr(self.editor, "_recovery_write_error_fingerprint", "") else
                            "Linked · CSV not saved")

    def undo_link(self) -> None:
        if not self._algorithm_action_allowed():
            return
        if self._editor_matches():
            for pane in self.panes:
                if not isinstance(pane, EditorReviewPane):
                    continue
                drag = pane.editor._axis_handle_drag
                if drag.state is not None:
                    # The active gesture already owns an undo snapshot. Cancel
                    # it without also consuming the preceding completed edit.
                    drag.finish(cancel=True, reason="review_undo")
                    self.refresh_cells()
                    self.status.setText("Shape edit undone")
                    return
                center_layer = drag._native_center_drag_layer()
                if center_layer is not None:
                    drag._finish_native_center_drag(center_layer, "review_undo")
                if pane.editor._cell_rotation_drag_active:
                    pane.editor._finish_selected_cell_rotation_drag()
            if self._annotation_selection_history:
                self.annotation_selection = self._annotation_selection_history.pop()
                self.refresh_selection()
                return
            if self._selection_history:
                self.mother, self.children = self._selection_history.pop()
                self.link_button.setEnabled(self._algorithm_action_allowed() and self._selected_link() is not None)
                self.status.setText("Selection undone")
                self.refresh_selection()
                return
            review_stack = getattr(self.editor, "_lineage_repair_undo_stack", ())
            working_stack = getattr(self.editor, "_working_undo_stack", ())
            review = review_stack[-1] if review_stack else None
            working = working_stack[-1] if working_stack else None
            latest, annotations = max(
                ((review, True), (working, False)),
                key=lambda item: item[0].get("time", 0) if item[0] else -1)
            geometry_frame = (latest.get("frame_only") if annotations else latest.get("frame")) if latest else None
            if latest and not annotations and geometry_frame is None:
                geometry_frame = next(iter(latest.get("batch", {})), None)
            if geometry_frame is not None:
                # The original editor may display GT while the last edit was
                # in a working pane (or vice versa). Undo in the correct source
                # rather than allowing the owner's mode to choose the stack.
                candidates = [pane.editor for pane in self.panes if isinstance(pane, EditorReviewPane)
                              and pane.editor._editing_annotations() == annotations]
                target = next((editor for editor in candidates
                               if editor.current_volume_index == geometry_frame),
                              candidates[0] if candidates else self.editor)
                original_source = target._editing_source
                switched = target._editing_annotations() != annotations
                try:
                    if switched:
                        target._editing_source = "annotations" if annotations else "working"
                    target.undo_last_lineage_repair()
                finally:
                    if switched:
                        target._editing_source = original_source
                        target._load_sequence_editable_cells(target.current_volume_index)
                        target._refresh_editing_source_controls()
                self.refresh_cells()
                self.status.setText("Shape edit undone")
                return
            self.editor.undo_synced_review_link()
            self.clear_selection(refresh=False)
            self.refresh_cells()

    def edit_frame(self, frame, index=0) -> None:
        if not self._algorithm_action_allowed():
            return
        if self._editor_matches():
            picked = [i for f, i in ([self.mother] if self.mother else []) + self.children if f == frame]
            pane = next((pane for pane in self.panes if pane.frame_index == frame), None)
            if isinstance(pane, EditorReviewPane):
                pane.editor.focus_review_cell_for_edit(picked[-1] if picked else index)
                pane.editor.set_control_panel_visible(True)
            else:
                self.editor.edit_synced_review_frame(frame, picked[-1] if picked else index)

    def repair_earlier_division(self) -> None:
        if not self._algorithm_action_allowed():
            return
        candidate = self._selected_link() if self._editor_matches() else None
        if candidate is None or isinstance(candidate[1], tuple) or len(candidate[3]) != 2:
            self.status.setText("One mother and two daughters required")
            return
        answer = QtWidgets.QMessageBox.question(self, "Move division one frame earlier?",
            "Replace only the selected merged observation with two daughters?\n\nTheir next-frame IDs and later branches stay unchanged. The two new ellipsoids are geometry estimates: use Edit frame to adjust them against this TIFF. No cells will be generated in later frames.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
        if answer != QtWidgets.QMessageBox.Yes:
            return
        try:
            result = self.editor.synced_review_earlier_division(*candidate)
        except (ValueError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot repair division", str(exc))
            return
        self.clear_selection(refresh=False)
        self.refresh_cells()
        failed = bool(getattr(self.editor, "_recovery_write_error_fingerprint", ""))
        self.status.setText("Division updated · Recovery failed · Save CSV now" if failed else
                            "Division moved earlier · CSV not saved" if getattr(result, "changed", True) else
                            "Division unchanged")
        self.status.setToolTip(result.message)

    def detach_selected(self) -> None:
        if not self._algorithm_action_allowed():
            return
        if not self._editor_matches():
            return
        selected = self.selected_objects()
        candidate = self._selected_link()
        if candidate is not None and isinstance(candidate[1], tuple):
            self.status.setText("Select one result to detach its incoming links")
            return
        target = candidate[:2] if candidate is not None else selected[0] if len(selected) == 1 else None
        if target is None:
            self.status.setText("Select one branch")
            return
        if QtWidgets.QMessageBox.question(self, "Detach selected branch?",
            "Detach this cell from this frame onward? Earlier frames stay unchanged. Later descendants keep their internal relationships. Reconnect the branch with Link selected cells, or undo with Ctrl/⌘+Z.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel) != QtWidgets.QMessageBox.Yes:
            return
        try:
            result = self.editor.synced_review_detach(*target)
        except (ValueError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot detach branch", str(exc))
            return
        self.clear_selection(refresh=False)
        self.refresh_cells()
        failed = bool(getattr(self.editor, "_recovery_write_error_fingerprint", ""))
        self.status.setText("Branch updated · Recovery failed · Save CSV now" if failed else
                            "Branch detached · CSV not saved" if getattr(result, "changed", True) else
                            "Branch unchanged")
        self.status.setToolTip(result.message)

    def save(self, *, confirm=False) -> None:
        if not self._algorithm_action_allowed():
            return
        if self._editor_matches():
            if ((not getattr(self.editor, "_algorithm_review_history", False) or len(self.selected_objects()) > 1)
                    and not self.annotation_mode.isChecked() and (self.mother or self.children)
                    and tuple(self.selected_objects()) != self._labelled_selection):
                QtWidgets.QMessageBox.information(self, "Selection not linked",
                    "The selected cells have not been linked yet. Click Link selected cells first, "
                    "or Clear selection to save existing annotations.")
                return
            if confirm:
                self.editor.show_save_confirmation(parent=self)
            else:
                self.editor.save_synced_review_csv()

    def closeEvent(self, event) -> None:
        if not self._closed:
            if not self.prepare_for_close():
                event.ignore()
                return
            # Once the review is gone, the editor can no longer check if the
            # user has moved away from the tree's original target.
            target = getattr(self.editor, "_lineage_return_target", None)
            if (target is not None and getattr(self.editor, "_synced_review_window", None) is self
                    and self.selected_objects() != [target[1:3]]):
                self.editor._lineage_return_target = None
            self._closed = True
            self._lineage_input.clear()
            self._canvas_refresh.cancel()
            self.link_guide.hide()
            if hasattr(self, "_diagnostic_timer"):
                self._diagnostic_timer.stop()
            self._shared_refresh_timer.stop()
            self._playback_timer.stop()
            self._seek_timer.stop()
            application = QtWidgets.QApplication.instance()
            if application is not None:
                application.removeEventFilter(self)
            self._generation += 1
            for job in self._jobs:
                job.cancel()
            self._jobs.clear()
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._prefetch_stop.set()
            self._prefetch_executor.shutdown(wait=False, cancel_futures=True)
            release = getattr(self.store, "release_cache", None)
            if callable(release):
                release(self)
            self.camera_sync.close()
            for workspace in getattr(self, "_scale_editors", ()):
                workspace.voxelDisplayChanged.disconnect(self._sync_display_scale)
            for pane in self.panes:
                pane.close_renderer()
            closing_owner = getattr(self.editor, "_close_approved", False)
            if any(isinstance(pane, EditorReviewPane) for pane in self.panes):
                # Keep shared edits bound for recovery, even during app exit.
                with _defer_edit_layers(self.editor):
                    self.editor._load_sequence_editable_cells(self.editor.current_volume_index)
                if not closing_owner:
                    self.editor._refresh_editing_source_controls()
                    self.editor._configure_sequence_controls()
                    self.editor.refresh_views()
            if not closing_owner and callable(getattr(self.editor, "_schedule_display_refresh", None)):
                _EditorReturnRefresh(self.editor, self)
        event.accept()

    def prepare_for_close(self):
        if self._closed:
            return True
        for pane in self.panes:
            editor = getattr(pane, "editor", None)
            if editor is None:
                continue
            process = editor.auto_process
            if process is not None and process.state() != QtCore.QProcess.NotRunning:
                self.status.setText("Detection running · Finish before closing")
                return False
            if not editor._resolve_pending_auto_result("closing the synchronized workspace"):
                return False
        return True
