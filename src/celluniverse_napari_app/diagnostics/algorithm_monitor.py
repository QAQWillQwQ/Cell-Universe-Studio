from __future__ import annotations

from ..runtime.run_layout import run_path
from ..runtime.tiff_sequence_inputs import derived_from, frame_number
import csv
import json
import math
import re
import traceback
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from ..core.colors import ERROR_COLOR, GT_COLOR, frame_color_plan
from ..runtime.file_dialog_history import choose_directory, choose_open_file
from ..core.geometry import cell_center_zyx, make_all_rings
from ..editor.initial_state_tool import COLORMAP_OPTIONS, native_contrast_limits
from ..ui.viewer_controls import ViewerHostFrame, OverlaySidebarHost, CollapsibleSection, ViewerGlassToolButton
from ..core.io import CellSequenceReader, load_tif, read_cells, read_gt, resolve_frame_tif
from ..ui.loading_indicators import LoadingIndicator
from ..ui.native_glass import prepare_canvas_overlay
from ..ui.frame_number_input import FrameNumberInput
from ..ui.sequence_controls import SequenceStepButton, SequenceTimelineSlider


CACHE_VERSION = 4
MONITOR_LAYER_PREFIX = "Algorithm Monitor"
REAL_LAYER_NAME = f"{MONITOR_LAYER_PREFIX} real frame"
SYNTH_LAYER_NAME = f"{MONITOR_LAYER_PREFIX} synth frame"
PRED_RING_LAYER_NAME = f"{MONITOR_LAYER_PREFIX} prediction outlines"
PRED_CENTER_LAYER_NAME = f"{MONITOR_LAYER_PREFIX} prediction centers"
GT_CENTER_LAYER_NAME = f"{MONITOR_LAYER_PREFIX} GT centers"
WATCH_HELP = 'Follow completed frames from a Studio run folder or an external results folder containing cells.csv.'

# Discovery runs twice per poll (all output vs. non-trash predictions). Keep only
# frame numbers, not CSV rows, and share a bounded cache across both callers.
_FRAME_DISCOVERY_CACHE_LIMIT = 16
_frame_discovery_cache: OrderedDict[
    Path, tuple[tuple[int, int, int, int], tuple[int, ...], tuple[int, ...]]
] = OrderedDict()


@dataclass(frozen=True)
class FrameVisualData:
    pred_centers: np.ndarray
    pred_center_colors: np.ndarray
    pred_rings: list[np.ndarray]
    pred_ring_colors: np.ndarray
    gt_centers: np.ndarray
    gt_center_colors: np.ndarray
    cells_count: int
    gt_count: int
    cache_hit: bool


def _saved_run_config(session):
    setup = run_path(session, 'studio_session_input.json')
    if setup.is_file():
        config = json.loads(setup.read_text(encoding='utf-8'))
    else:
        prepared = run_path(session, 'session.json')
        if not (prepared.is_file() and run_path(session, 'studio_engine_binding.json').is_file()):
            return None
        config = json.loads(prepared.read_text(encoding='utf-8'))['config']
    if not isinstance(config, dict) or config.get('schema') != 'cell_universe_assisted_v1':
        raise ValueError('The saved run configuration is invalid.')
    return config


def _mtime(path: Path | None) -> float:
    if path is None or not path.is_file():
        return 0.0
    return float(path.stat().st_mtime)


def _frame_from_name(path: Path) -> int | None:
    match = re.search(r"(?:frame_|t)?0*(\d+)(?:_candidates)?\.(?:csv|txt|tif|tiff)$", path.name, re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _cells_file_signature(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _discover_cells_frames(cells_csv: Path) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Read a stable CSV once; never retain a failed or changing snapshot."""
    path = cells_csv.resolve()
    try:
        signature = _cells_file_signature(path)
        cached = _frame_discovery_cache.get(path)
        if cached is not None and cached[0] == signature:
            _frame_discovery_cache.move_to_end(path)
            return cached[1], cached[2]
        _frame_discovery_cache.pop(path, None)
        output_frames: set[int] = set()
        prediction_frames: set[int] = set()
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, strict=True)
            if not reader.fieldnames or "file" not in reader.fieldnames:
                return (), ()
            for row in reader:
                frame = frame_number(row.get("file") or "")
                if frame is None:
                    continue
                output_frames.add(frame)
                if (row.get("isTrash") or "0").strip().lower() not in {"1", "true", "yes"}:
                    prediction_frames.add(frame)
        result = (tuple(sorted(output_frames)), tuple(sorted(prediction_frames)))
        if _cells_file_signature(path) == signature:
            _frame_discovery_cache[path] = (signature, *result)
            while len(_frame_discovery_cache) > _FRAME_DISCOVERY_CACHE_LIMIT:
                _frame_discovery_cache.popitem(last=False)
        return result
    except (OSError, ValueError, csv.Error):
        _frame_discovery_cache.pop(path, None)
        return (), ()


def discover_output_frames(run_dir: Path) -> list[int]:
    frames: set[int] = set()
    candidate_dir = run_dir / "candidate_graph"
    if candidate_dir.is_dir():
        for path in candidate_dir.glob("frame_*_candidates.csv"):
            frame = _frame_from_name(path)
            if frame is not None:
                frames.add(frame)

    checkpoint_dir = run_dir / "checkpoints"
    if checkpoint_dir.is_dir():
        for path in checkpoint_dir.glob("frame_*.txt"):
            frame = _frame_from_name(path)
            if frame is not None:
                frames.add(frame)

    frames.update(_discover_cells_frames(run_dir / "cells.csv")[0])
    return sorted(frames)


def discover_prediction_frames(run_dir: Path) -> list[int]:
    return list(_discover_cells_frames(run_dir / "cells.csv")[1])


def resolve_real_frame_tif(real_dir: Path, frame: int) -> Path | None:
    candidates = [
        real_dir / f"t{frame:03d}.tif",
        real_dir / f"t{frame:04d}.tif",
        real_dir / f"{frame}.tif",
        real_dir / f"{frame:03d}.tif",
        real_dir / f"frame_{frame:03d}.tif",
    ]
    for path in candidates:
        if path.is_file():
            return path
    # Keep exact time indices when channel, Z or dataset numbers also appear.
    for pattern in ("*", "**/*"):
        matches = [p for p in real_dir.glob(pattern) if frame_number(p) == frame and p.is_file()]
        if matches:
            originals = [p for p in matches if all(q == p or (q.parent == p.parent and derived_from(q, p))
                                                   for q in matches)]
            return originals[0] if len(originals) == 1 else None
    return None


def _empty_points() -> np.ndarray:
    return np.empty((0, 3), dtype=float)


def _empty_colors() -> np.ndarray:
    return np.empty((0, 4), dtype=float)


def _rings_to_array(rings: list[np.ndarray]) -> np.ndarray:
    if not rings:
        return np.empty((0, 0, 3), dtype=float)
    return np.asarray(rings, dtype=float)


def _array_to_rings(array: np.ndarray) -> list[np.ndarray]:
    data = np.asarray(array, dtype=float)
    if data.size == 0:
        return []
    return [np.asarray(item, dtype=float) for item in data]


def _rgba_to_hex(color: tuple[float, float, float, float]) -> str:
    values = [int(round(max(0.0, min(1.0, float(channel))) * 255.0)) for channel in color[:3]]
    return "#{:02x}{:02x}{:02x}".format(*values)


class AlgorithmMonitor(QtWidgets.QWidget):
    """Realtime run, review and display workspace; the engine owns decisions."""

    review_edit_requested = QtCore.pyqtSignal(dict)
    initializer_csv_requested = QtCore.pyqtSignal(str)
    initializer_frame_requested = QtCore.pyqtSignal(str, int)
    busy_changed = QtCore.pyqtSignal(bool)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("backdropFrameInterval", 50)
        self.settings = QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        self.napari_viewer = None
        self._embedded_napari_widget: QtWidgets.QWidget | None = None
        self._frames: list[int] = []
        self._rendered_frames: set[int] = set()
        self._current_frame: int | None = None
        self._rendering = False
        self._monitoring_requested = False
        self._watch_root = None
        self._watched_tiffs = None
        self._previous_run_preview = None
        self._run_tiffs = None
        self._updating_slider = False
        self._cell_sequence = CellSequenceReader()
        self._cell_view_colors = {}
        self._displayed_cells_csv = None
        self._assisted_csv = None
        self._assisted_frames = {}
        self._assisted_image_paths = {}
        self._assisted_signature = None
        self._staged_csv = self._staged_origin = None
        self._review_request = None
        self._suspect_ids = set()
        self._pending_preview = None
        self._preview_key = None
        self._build_ui()
        self._connect_assisted_controller()

        self.scan_timer = QtCore.QTimer(self)
        self.scan_timer.setInterval(2000)
        self.scan_timer.timeout.connect(self.scan_once)

        self.slider_debounce_timer = QtCore.QTimer(self)
        self.slider_debounce_timer.setSingleShot(True)
        self.slider_debounce_timer.setInterval(260)
        self.slider_debounce_timer.timeout.connect(self.render_slider_frame)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.applicationStateChanged.connect(self._sync_monitor_activity)

    def _monitor_can_refresh(self) -> bool:
        if self.live_views.sync_is_open():
            return True
        app = QtWidgets.QApplication.instance()
        return bool(
            self.isVisible()
            and not self.window().isMinimized()
            and app is not None
            and app.applicationState() == QtCore.Qt.ApplicationActive
        )

    def _sync_monitor_activity(self, *_args: object) -> None:
        if not hasattr(self, "scan_timer"):
            return
        if self._monitoring_requested and self._monitor_can_refresh():
            if not self.scan_timer.isActive():
                self.scan_timer.start()
                # Catch up directly to the newest output after returning to this
                # page. Pausing visualization never stops the algorithm itself.
                self.scan_once()
        else:
            self.scan_timer.stop()
            self.slider_debounce_timer.stop()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_monitor_activity()
        if getattr(self, '_csv_import_progress', None) is not None:
            self._csv_import_progress.present(self._csv_dialog_owner())
        if self._pending_preview is not None:
            QtCore.QTimer.singleShot(0, self._render_pending_preview)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        if getattr(self, '_csv_import_progress', None) is not None:
            self._csv_import_progress.hide()
        self._sync_monitor_activity()

    def _build_ui(self) -> None:
        main = QtWidgets.QVBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        self.setMinimumSize(900, 560)
        controls_container = QtWidgets.QWidget()
        controls_container.setObjectName('ControlPanelContents')
        controls_container.setMinimumWidth(0)
        controls = QtWidgets.QVBoxLayout(controls_container)
        controls.setContentsMargins(8, 38, 8, 8); controls.setSpacing(7)
        controls_scroll = QtWidgets.QScrollArea()
        controls_scroll.setObjectName('ControlPanel')
        controls_scroll.setProperty('glassControlsScroll', True)
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        controls_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        controls_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        controls_scroll.setMinimumWidth(0)
        controls_scroll.setWidget(controls_container)
        self.controls_scroll = controls_scroll
        self.algorithm_section = CollapsibleSection('Run algorithm')
        algorithm_layout = QtWidgets.QVBoxLayout(self.algorithm_section.body)
        algorithm_layout.setContentsMargins(0, 0, 0, 0)
        self.watch_section = CollapsibleSection('Watch output')
        source_group = self.watch_section.body
        source_form = QtWidgets.QFormLayout(source_group)
        source_form.setContentsMargins(8, 8, 8, 8)
        source_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        source_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.watch_help = QtWidgets.QLabel(WATCH_HELP)
        self.watch_help.setWordWrap(True)
        source_form.addRow(self.watch_help)
        self.output_dir = self._path_line(self.settings.value('algorithm_monitor/watch/results', ''))
        self.real_tif_dir = self._path_line(self.settings.value('algorithm_monitor/watch/tiffs', ''))
        self.gt_csv = self._path_line(self.settings.value('algorithm_monitor/watch/reference', ''))
        self.output_dir.setPlaceholderText('Choose an existing results folder')
        self.real_tif_dir.setPlaceholderText('Read from Studio runs automatically')
        self.gt_csv.setPlaceholderText('Optional for external results')
        self._watch_pickers = []
        for title, line, caption, key, folder in (
            ('Results', self.output_dir, 'Choose results to watch', 'watch_results', True),
            ('TIFF folder', self.real_tif_dir, 'Choose matching TIFF folder', 'watch_tiffs', True),
            ('Reference CSV', self.gt_csv, 'Choose reference CSV', 'watch_reference', False),
        ):
            picker = self._path_picker(line, caption, key, folder=folder)
            source_form.addRow(title, picker)
            self._watch_pickers.append(picker)
        button_row = QtWidgets.QHBoxLayout()
        self.start_button = self._tool_button('Watch', QtWidgets.QStyle.SP_MediaPlay, 'Watch existing algorithm output')
        self.stop_button = self._tool_button('Stop', QtWidgets.QStyle.SP_MediaStop, 'Close this preview and return to the current run')
        self.render_latest_button = self._tool_button('Latest', QtWidgets.QStyle.SP_MediaSkipForward, 'Show latest completed frame')
        self.stop_button.setEnabled(False)
        self.start_button.clicked.connect(self.start_monitoring)
        self.stop_button.clicked.connect(self.stop_monitoring)
        self.render_latest_button.clicked.connect(self.render_latest_frame)
        button_row.addWidget(self.start_button); button_row.addWidget(self.stop_button); button_row.addWidget(self.render_latest_button)
        source_form.addRow(button_row)
        from .assisted_monitor_panel import AssistedRunPanel
        self.assisted_panel = AssistedRunPanel(self)
        algorithm_layout.addWidget(self.assisted_panel)
        controls.addWidget(self.algorithm_section)
        controls.addWidget(self.watch_section)
        self.watch_section.set_expanded(False)
        self.passive_source_group = source_group
        self.view_section = CollapsibleSection('View')
        view_form = QtWidgets.QFormLayout(self.view_section.body)
        view_form.setContentsMargins(8, 8, 8, 8)
        view_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        compact = QtWidgets.QWidget(); compact_layout = QtWidgets.QGridLayout(compact)
        compact_layout.setContentsMargins(0, 0, 0, 0)
        self.z_scale_spin = self._double_spin(1.0, 100.0, 7.0, 0.1)
        self.colormap_combo = QtWidgets.QComboBox(); self.colormap_combo.addItems(COLORMAP_OPTIONS)
        self.colormap_combo.setCurrentText('gray')
        self.colormap_combo.currentTextChanged.connect(self.apply_image_display_settings)
        self.z_scale_spin.valueChanged.connect(self.apply_image_display_settings)
        compact_layout.addWidget(QtWidgets.QLabel('Z scale'), 0, 0); compact_layout.addWidget(self.z_scale_spin, 1, 0)
        compact_layout.addWidget(QtWidgets.QLabel('Color'), 0, 1); compact_layout.addWidget(self.colormap_combo, 1, 1)
        compact_layout.setColumnStretch(0, 1); compact_layout.setColumnStretch(1, 1)
        view_form.addRow(compact)
        self.outline_button = self._tool_button('Outlines', QtWidgets.QStyle.SP_FileDialogListView, 'Show or hide ellipsoid outlines')
        self.outline_button.setCheckable(True); self.outline_button.setChecked(True)
        self.outline_button.clicked.connect(self.apply_layer_visibility)
        self.center_button = self._tool_button('Centers', QtWidgets.QStyle.SP_DialogYesButton, 'Show or hide cell centers')
        self.center_button.setCheckable(True); self.center_button.setChecked(True)
        self.center_button.clicked.connect(self.apply_layer_visibility)
        display_row = QtWidgets.QHBoxLayout(); display_row.addWidget(self.outline_button); display_row.addWidget(self.center_button)
        view_form.addRow(display_row)
        controls.addWidget(self.view_section)
        self.view_section.setVisible(False)
        from .live_monitor_views import LiveMonitorViews
        self.live_views = LiveMonitorViews(self)
        self.live_views.failed.connect(self._live_view_failed)
        self.live_views.loading.connect(self._preview_loading)
        self.live_views.loaded.connect(self._live_views_loaded)
        self.live_views.correction_saved_for_request.connect(self._live_correction_saved)
        self.live_views.reviewed_prefix_saved.connect(self._stage_reviewed_prefix)
        controls.addStretch(1)
        workspace = QtWidgets.QWidget()
        workspace.setObjectName('MonitorWorkspaceContents')
        workspace.setMinimumSize(0, 0)
        workspace.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding)
        self.workspace_layout = QtWidgets.QVBoxLayout(workspace)
        self.workspace_layout.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)
        self.workspace_layout.setContentsMargins(8, 8, 8, 8); self.workspace_layout.setSpacing(6)
        self.workspace_status = QtWidgets.QLabel('Choose a run to view.')
        self.workspace_status.setAlignment(QtCore.Qt.AlignCenter); self.workspace_status.setWordWrap(True)
        self.workspace_status.setObjectName('StandbyPanel')
        self.viewer_host = ViewerHostFrame(); self.viewer_host.setObjectName('ViewerHost'); self.viewer_host.setMinimumWidth(0)
        self.viewer_host_layout = QtWidgets.QVBoxLayout(self.viewer_host); self.viewer_host_layout.setContentsMargins(0, 0, 0, 0)
        self.viewer_host_layout.addWidget(self.workspace_status, 1)
        from ..ui.cell_view_tools import CellViewTools
        self.cell_view_tools = CellViewTools(self.viewer_host, self._cell_view_state)
        self.viewer_host.set_corner_widgets(self.cell_view_tools.numbers_button, self.cell_view_tools.history_button)
        self.loading_indicator = LoadingIndicator(self.viewer_host, compact=True)
        prepare_canvas_overlay(self.loading_indicator); self.loading_indicator.setFixedSize(240, 154)
        self.viewer_host.resized.connect(self._position_loading)
        self.lineage_view = self.live_views.lineage_widget
        self.sync_stack = QtWidgets.QStackedWidget()
        self._watch_expanded = False
        self.sync_stack.setMinimumWidth(0)
        self.sync_stack.addWidget(self.live_views.sync_widget); self.sync_stack.addWidget(self.viewer_host)
        self.sync_region = sync_region = QtWidgets.QWidget()
        sync_layout = QtWidgets.QVBoxLayout(sync_region)
        from .continuation_drop import ContinuationDrop
        self.continuation_drop = ContinuationDrop(self, self)
        self.continuation_drop.dropped.connect(self._drop_continuation)
        self.continuation_drop.rejected.connect(lambda message: self._show_alert({'message': message}))
        self._continuation_task = None
        self._csv_import_progress = None
        sync_region.setMinimumWidth(0)
        sync_region.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding)
        sync_layout.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)
        sync_layout.setContentsMargins(0, 0, 0, 0); sync_layout.setSpacing(4)
        sync_header = QtWidgets.QHBoxLayout(); sync_header.addWidget(QtWidgets.QLabel('3D sync'), 1)
        self.lineage_button = self._icon_button('Tree', QtWidgets.QStyle.SP_FileDialogDetailedView, 'Open full lineage tree')
        self.lineage_button.clicked.connect(self.live_views.open_lineage)
        self.sync_button = self._icon_button('Sync', QtWidgets.QStyle.SP_DesktopIcon, 'Open synchronized views')
        self.sync_button.clicked.connect(lambda: self._toggle_sync_window(True))
        self.fullscreen_button = self._icon_button('Expand', QtWidgets.QStyle.SP_TitleBarMaxButton, 'Expand synchronized views')
        self.fullscreen_button.setCheckable(True)
        self.fullscreen_button.clicked.connect(self._toggle_sync_window)
        self.live_views.fullscreen_changed.connect(self._set_sync_expanded)
        self.live_views.fullscreen_changed.connect(self._sync_monitor_activity)
        for button in (self.lineage_button, self.sync_button, self.fullscreen_button):
            button.setAccessibleName(button.toolTip())
            button.setText(''); button.setFixedSize(30, 28)
        sync_header.addWidget(self.lineage_button); sync_header.addWidget(self.sync_button); sync_header.addWidget(self.fullscreen_button)
        sync_layout.addLayout(sync_header); sync_layout.addWidget(self.sync_stack, 1)
        self.top_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.top_split.setChildrenCollapsible(False)
        self.top_split.addWidget(self.lineage_view); self.top_split.addWidget(sync_region)
        self.top_split.setStretchFactor(0, 1); self.top_split.setStretchFactor(1, 1)
        self.top_split.setSizes([500, 560])
        self.top_split.setMinimumHeight(620)
        self.runtime_region = QtWidgets.QFrame()
        self.runtime_region.setObjectName('MonitorRuntimePanel')
        self.runtime_region.setAccessibleName('Live algorithm')
        self.runtime_region.setMinimumWidth(0)
        self.runtime_region.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        runtime_layout = QtWidgets.QVBoxLayout(self.runtime_region)
        runtime_layout.setContentsMargins(14, 12, 14, 10)
        runtime_layout.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)
        self.runtime_heading = QtWidgets.QLabel('Live algorithm')
        self.runtime_heading.setObjectName('SectionTitle')
        self.runtime_heading.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        runtime_layout.addWidget(self.runtime_heading)
        from .live_run_log import LiveRunLog
        self.runtime_details = LiveRunLog()
        self.log = self.runtime_details.editor
        self.runtime_details.height_changed.connect(self._update_workspace_height)
        self.runtime_details.expandedChanged.connect(lambda _expanded: self._update_workspace_height())
        runtime_layout.addWidget(self.runtime_details)
        self.assisted_panel.layout().removeWidget(self.assisted_panel.runtime_widget)
        runtime_layout.addWidget(self.assisted_panel.runtime_widget)
        self.assisted_panel.runtime_widget.height_changed.connect(self._update_workspace_height)
        self.monitor_status = QtWidgets.QLabel('Ready'); self.monitor_status.setWordWrap(True); self.monitor_status.setObjectName('MutedLabel')
        runtime_layout.addWidget(self.monitor_status)
        from .run_border import RunBorder
        self.run_border = RunBorder(self.runtime_region)
        self.vertical_split = QtWidgets.QSplitter(QtCore.Qt.Vertical); self.vertical_split.setChildrenCollapsible(False)
        self.vertical_split.addWidget(self.top_split); self.vertical_split.addWidget(self.runtime_region)
        self.vertical_split.setStretchFactor(0, 1); self.vertical_split.setStretchFactor(1, 1); self.vertical_split.setSizes([720, 640])
        self.workspace_layout.addWidget(self.vertical_split, 1)
        self.workspace_scroll = QtWidgets.QScrollArea()
        self.workspace_scroll.setObjectName('AlgorithmWorkspaceScroll')
        self.workspace_scroll.setWidgetResizable(True)
        self.workspace_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.workspace_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.workspace_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.workspace_scroll.setMinimumSize(0, 0)
        self.workspace_scroll.setWidget(workspace)
        # Keep every restore control reachable even if its entire splitter row
        # is hidden or the user scrolls deep into the runtime panel.
        workspace_host = QtWidgets.QWidget()
        host_layout = QtWidgets.QVBoxLayout(workspace_host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        host_layout.setSpacing(0)
        self.panel_bar = QtWidgets.QWidget()
        panel_layout = QtWidgets.QHBoxLayout(self.panel_bar)
        panel_layout.setSpacing(4)
        self.panel_toggles = {}
        for key, title in (('lineage', 'Lineage'), ('sync', '3D sync'), ('runtime', 'Live algorithm')):
            button = QtWidgets.QToolButton()
            button.setText(title)
            button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            button.setCheckable(True)
            button.setChecked(True)
            button.toggled.connect(self._apply_panel_visibility)
            self.panel_toggles[key] = button
            panel_layout.addWidget(button)
        panel_layout.addStretch(1)
        self.history_button = QtWidgets.QToolButton()
        self.history_button.setText('Run history')
        self.history_button.setToolTip('Browse main algorithm runs and their CSV files')
        self.history_button.clicked.connect(self._open_run_history)
        panel_layout.addWidget(self.history_button)
        host_layout.addWidget(self.panel_bar)
        host_layout.addWidget(self.workspace_scroll, 1)
        self.sidebar_host = OverlaySidebarHost(workspace_host, controls_scroll, self, sidebar_width=340)
        self.sidebar_host.sidebarWidthChanged.connect(self._sidebar_width_changed)
        self._sidebar_width_changed(self.sidebar_host.visible_sidebar_width)
        main.addWidget(self.sidebar_host, 1)
        # Keep frame navigation reachable while the user scrolls the run log.
        navigation = QtWidgets.QWidget()
        navigation.setObjectName('SequenceControls')
        row = QtWidgets.QHBoxLayout(navigation)
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(5)
        self.previous_frame_button = SequenceStepButton(-1)
        self.next_frame_button = SequenceStepButton(1)
        self.frame_input = FrameNumberInput()
        self.frame_slider = SequenceTimelineSlider(playback_shortcuts=False)
        self.frame_slider.setAccessibleName('Completed frames')
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setEnabled(False)
        self.frame_input.set_frames([])
        self.previous_frame_button.setEnabled(False)
        self.next_frame_button.setEnabled(False)
        self.previous_frame_button.clicked.connect(lambda: self._step_available_frame(-1))
        self.next_frame_button.clicked.connect(lambda: self._step_available_frame(1))
        self.frame_input.frameIndexRequested.connect(self._show_frame_at_index)
        self.frame_slider.valueChanged.connect(self._frame_slider_changed)
        self.frame_slider.sliderReleased.connect(self.render_slider_frame)
        for widget in (self.previous_frame_button, self.next_frame_button, self.frame_input):
            row.addWidget(widget)
        row.addWidget(self.frame_slider, 1)
        main.addWidget(navigation)
        self._apply_panel_visibility()

    def _action_icon(self, kind):
        pix = QtGui.QPixmap(22, 22); pix.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(pix); painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor('#8ee8de'), 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.setBrush(QtCore.Qt.NoBrush)
        if kind == 'tree':
            painter.drawLine(11, 17, 11, 11); painter.drawLine(11, 11, 5, 6); painter.drawLine(11, 11, 17, 6)
            for x, y in ((11, 18), (5, 5), (17, 5)):
                painter.drawEllipse(QtCore.QPointF(x, y), 2, 2)
        elif kind == 'sync':
            painter.drawRoundedRect(QtCore.QRectF(2, 5, 7, 13), 1.5, 1.5)
            painter.drawRoundedRect(QtCore.QRectF(13, 5, 7, 13), 1.5, 1.5)
            painter.drawLine(7, 2, 16, 2); painter.drawLine(16, 2, 14, 0)
        else:
            for x, y, sx, sy in ((3, 3, 1, 1), (19, 3, -1, 1), (3, 19, 1, -1), (19, 19, -1, -1)):
                painter.drawLine(x, y, x + 5 * sx, y); painter.drawLine(x, y, x, y + 5 * sy)
        painter.end(); return QtGui.QIcon(pix)

    def _icon_button(self, text, icon, tooltip):
        kind = text.lower()
        symbol = {'tree': 'point.3.connected.trianglepath.dotted', 'sync': 'rectangle.split.2x1', 'expand': 'arrow.up.left.and.arrow.down.right'}[kind]
        button = ViewerGlassToolButton(symbol=symbol, accent='#8ee8de')
        button.setIcon(self._action_icon(kind)); button.setToolTip(tooltip)
        button.setAccessibleName(text); button.setFixedSize(30, 28)
        return button

    def _tool_button(self, text, icon, tooltip):
        button = QtWidgets.QPushButton(text)
        button.setIcon(self.style().standardIcon(icon)); button.setToolTip(tooltip)
        button.setMinimumWidth(0); button.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        return button

    def _open_run_history(self):
        from .run_history_dialog import RunHistoryDialog
        from ..runtime.run_history import RunHistory
        dialog = getattr(self, '_history_dialog', None)
        if dialog is None:
            dialog = RunHistoryDialog(RunHistory(self.settings), self._protected_history_runs, self)
            dialog.removed.connect(self._run_removed)
            dialog.edit_csv_requested.connect(self.initializer_csv_requested)
            self.busy_changed.connect(dialog.update_actions)
            self.live_views.loaded.connect(dialog.update_actions)
            self.live_views.failed.connect(dialog.update_actions)
            self._history_dialog = dialog
        dialog.refresh()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    @staticmethod
    def _protected_history_runs():
        protected = set()
        for widget in QtWidgets.QApplication.allWidgets():
            if not isinstance(widget, AlgorithmMonitor) or not hasattr(widget, 'assisted_controller'):
                continue
            directory = widget.assisted_controller.session_dir
            if directory and (widget.is_algorithm_busy() or widget.live_views.has_unsaved_correction()):
                protected.add(directory)
            protected.update(widget.live_views.preparing_draft_folders())
        return tuple(protected)

    def _run_removed(self, directory):
        for monitor in QtWidgets.QApplication.allWidgets():
            if isinstance(monitor, AlgorithmMonitor):
                monitor._release_removed_run(directory)

    def _release_removed_run(self, directory):
        panel = self.assisted_panel
        if self._watch_root and Path(self._watch_root).resolve() == directory.resolve():
            self.stop_monitoring()
            self.output_dir.clear()
        # A saved correction can also be staged for a new run in another window.
        for field in (panel.reviewed_csv, panel.correction_csv, panel.delivery_csv):
            path = field.text().strip()
            if path and Path(path).is_relative_to(directory):
                field.clear()
        if self.assisted_controller.session_dir != directory:
            return
        self._seed_preview_timer.stop()
        self._end_csv_import()
        self._pending_preview = self._preview_key = self._staged_csv = None
        self._review_request = self._assisted_csv = self._assisted_signature = None
        self._current_frame = self._displayed_cells_csv = None
        self._assisted_frames.clear()
        self._assisted_image_paths.clear()
        self._suspect_ids.clear()
        self.live_views.clear_session()
        self._update_frame_slider([])
        self.log.clear()
        self._run_tiffs = None
        panel._last_status.clear()
        panel.session_label.clear()
        panel.session_label.setToolTip('')
        self.assisted_controller.detach_session(directory)
        self.monitor_status.setText('Run deleted.')

    def _sidebar_width_changed(self, width):
        expanded = getattr(self, '_watch_expanded', False)
        self.workspace_layout.setContentsMargins(8 if expanded else width + 8, 8, 8, 8)
        self.panel_bar.layout().setContentsMargins(width + 8 if width else 40, 4, 8, 0)
        self._reserve_tree_toggle_space(width)

    def _reserve_tree_toggle_space(self, sidebar_width):
        tree = getattr(getattr(self, 'live_views', None), 'tree', None)
        if tree is None or tree.parentWidget() is not self.live_views.lineage_widget:
            return
        item = tree.layout().itemAt(0)
        toolbar = item.layout() if item is not None else None
        if toolbar is not None:
            toolbar.setContentsMargins(34 if sidebar_width == 0 else 0, 0, 0, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, 'sidebar_host'):
            return
        self._sidebar_width_changed(self.sidebar_host.visible_sidebar_width)
        self._update_workspace_height()

    def _update_workspace_height(self):
        if not hasattr(self, 'workspace_scroll'):
            return
        expanded = self._watch_expanded
        top_height = 620 if not expanded and not self.top_split.isHidden() else 0
        self.top_split.setMinimumHeight(top_height)
        self.runtime_region.setMinimumHeight(0)
        runtime_height = 0 if self.runtime_region.isHidden() else max(600, self.runtime_region.minimumSizeHint().height())
        self.runtime_region.setMinimumHeight(runtime_height)
        gap = self.vertical_split.handleWidth() if top_height and runtime_height else 0
        self.vertical_split.setMinimumHeight(top_height + runtime_height + gap)
        margins = self.workspace_layout.contentsMargins()
        self.workspace_scroll.widget().setMinimumHeight(self.vertical_split.minimumHeight() + margins.top() + margins.bottom())

    def _apply_panel_visibility(self):
        focused = self._watch_expanded
        self.panel_bar.setVisible(not focused)
        lineage_visible = not focused and self.panel_toggles['lineage'].isChecked()
        self.lineage_view.setVisible(lineage_visible)
        self.live_views.set_tree_visible(lineage_visible)
        self.sync_region.setVisible(focused or self.panel_toggles['sync'].isChecked())
        self.runtime_region.setVisible(not focused and self.panel_toggles['runtime'].isChecked())
        self.top_split.setVisible(not (self.lineage_view.isHidden() and self.sync_region.isHidden()))
        for button in self.panel_toggles.values():
            expanded = button.isChecked()
            button.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
            action = 'Collapse' if expanded else 'Expand'
            button.setAccessibleName(f'{action} {button.text()}')
            button.setToolTip(button.accessibleName())
        self._update_workspace_height()

    def _toggle_sync_window(self, expanded):
        if self.sync_stack.currentWidget() is self.viewer_host:
            self._watch_expanded = expanded
            self._set_sync_expanded(expanded)
            return
        if expanded:
            self.live_views.open_sync()
        else:
            self.live_views.close_sync()
        self._set_sync_expanded(self.live_views.sync_is_open())

    def _set_sync_expanded(self, expanded):
        self.fullscreen_button.setChecked(expanded)
        if self._csv_import_progress is not None and self._csv_import_progress.isVisible():
            self._csv_import_progress.present(self._csv_dialog_owner())
        self.fullscreen_button.setToolTip('Restore layout' if expanded else 'Expand synchronized views')
        self.fullscreen_button._glass_symbol = 'arrow.down.right.and.arrow.up.left' if expanded else 'arrow.up.left.and.arrow.down.right'
        self.fullscreen_button.update()
        self._sidebar_width_changed(self.sidebar_host.visible_sidebar_width)
        self._apply_panel_visibility()

    def _preview_loading(self, message):
        if self._csv_import_progress is not None:
            if self._csv_import_progress.preview_requested:
                self._csv_import_progress.set_stage(message)
            return
        self.monitor_status.setText(message)

    def _end_csv_import(self):
        dialog = self._csv_import_progress
        self._csv_import_progress = None
        if dialog is not None:
            dialog.hide()
            dialog.deleteLater()

    def _csv_dialog_owner(self):
        detail = self.live_views._window
        return detail if detail is not None and detail.isVisible() else self.window()

    def _live_views_loaded(self, frame):
        if self._csv_import_progress is not None and self._csv_import_progress.preview_requested:
            self._end_csv_import()
        builder = self.live_views.builder or self.live_views.lineage_source
        if self._assisted_csv is not None and self.live_views._signature:
            # The original editor has already parsed the calibrated CSV. Use
            # its own frame map instead of parsing it a second time on the UI.
            from ..editor.initial_state_tool import infer_tiff_frame_number
            numbers = [infer_tiff_frame_number(p) for p in builder.volume_paths]
            self._assisted_frames = {numbers[i]: cells for i, cells in
                builder._sequence_editable_cells_by_index.items()
                if i < len(numbers) and numbers[i] is not None and cells}
            self._update_frame_slider(sorted(self._assisted_frames))
            with QtCore.QSignalBlocker(self.frame_slider):
                self.frame_slider.setValue(frame)
            self.frame_input.set_current_index(bisect_left(self._frames, frame))
        self.monitor_status.setText(f'Viewing frame {frame}')
        self._reserve_tree_toggle_space(self.sidebar_host.visible_sidebar_width)

    def _live_view_failed(self, message):
        if self._csv_import_progress is not None and self._csv_import_progress.preview_requested:
            self._end_csv_import()
        self._preview_key = None
        self.monitor_status.setText(str(message)); self._append_log(str(message))

    def _live_correction_saved(self, path, request_id, session_dir):
        self.set_review_csv(path, request_id=request_id, session_dir=session_dir)

    def _stage_reviewed_prefix(self, path, frame, digest, session_dir):
        request = self._review_request or {}
        if (not request.get("manual_pause") or self.is_algorithm_busy()
                or Path(request["session_dir"]).resolve() != Path(session_dir).resolve()):
            self._live_view_failed("The reviewed CSV was saved, but the active run changed: " + path)
            return
        panel = self.assisted_panel
        # Open Run can attach to an existing session whose original fields
        # have never been populated in this Monitor instance.
        try:
            config = json.loads((run_path(session_dir, 'session.json')).read_text())["config"]
            panel.engine_yaml.setText(config["engine_yaml"])
            panel.end_frame.setValue(int(config["end"]))
        except (OSError, ValueError, KeyError) as exc:
            self._live_view_failed(f"Saved {path}. Cannot read the original run configuration: {exc}")
            return
        panel.dataset.setText(request["dataset"])
        panel.input_dir.setText(request["input_dir"])
        panel.delivery_csv.clear()
        panel.reviewed_csv.setText(path)
        panel.start_frame.setValue(frame)
        self._seed_preview_timer.stop()
        self._staged_csv = (path, digest)
        self._staged_origin = (path, digest, str(session_dir))
        panel.stage_restart()
        self.monitor_status.setText(f"Saved through frame {frame}. Run will continue from this CSV.")
        self._append_log(f"Reviewed starting frame {frame}: {path}")

    def is_algorithm_busy(self):
        controller = getattr(self, 'assisted_controller', None)
        return bool(controller and controller.is_busy())

    def prepare_for_application_close(self):
        if self.is_algorithm_busy() or getattr(self, '_continuation_task', None) is not None:
            return False
        return self.live_views.prepare_for_application_close()

    def _show_alert(self, alert):
        box = getattr(self, '_alert_box', None)
        if box is None:
            box = QtWidgets.QDialog(self)
            box.setWindowModality(QtCore.Qt.NonModal)
            layout = QtWidgets.QVBoxLayout(box)
            self._alert_message = QtWidgets.QLabel(box)
            self._alert_message.setWordWrap(True)
            self._alert_message.setTextFormat(QtCore.Qt.PlainText)
            self._alert_message.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            layout.addWidget(self._alert_message)
            buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok, parent=box)
            buttons.accepted.connect(box.accept)
            layout.addWidget(buttons)
            self._alert_box = box
        box.setWindowTitle(str(alert.get('title') or 'Algorithm needs attention'))
        frame = alert.get('frame')
        self._alert_message.setText(str(alert.get('message') or (f'Inspect frame {frame} before continuing.' if frame is not None else 'Check the run status.')))
        # QDialog.open() sets WindowModal even when no nested exec() is used.
        box.show()
        box.raise_()

    def _connect_assisted_controller(self):
        from ..runtime.assisted_run_controller import AssistedRunController, default_engine_yaml
        self.assisted_controller = AssistedRunController(self)
        panel = self.assisted_panel
        self.assisted_controller.session_configured.connect(self._show_run_config)
        panel.dataset.textChanged.connect(self.setWindowTitle)
        panel.engine_yaml.setText(default_engine_yaml())
        panel.start_requested.connect(self._start_assisted)
        panel.tiff_folder_requested.connect(lambda source: self._drop_continuation(source, from_picker=True))
        panel.annotate_start_button.clicked.connect(lambda: self.initializer_frame_requested.emit(
            panel.input_dir.text().strip(), panel.start_frame.value()))
        self._seed_preview_timer = QtCore.QTimer(self)
        self._seed_preview_timer.setSingleShot(True)
        self._seed_preview_timer.setInterval(400)
        self._seed_preview_timer.timeout.connect(self._preview_start_csv)
        panel.reviewed_csv.textChanged.connect(lambda: self._seed_preview_timer.start())
        panel.input_dir.textChanged.connect(lambda: self._seed_preview_timer.start())
        panel.pause_requested.connect(lambda: self._controller_action(self.assisted_controller.pause))
        panel.resume_requested.connect(self._resume_checked)
        panel.attach_requested.connect(lambda directory: self._controller_action_with_review_guard(self._open_saved_run, directory))
        panel.edit_requested.connect(self._edit_review)
        panel.issue_selected.connect(self._focus_issue)
        self.assisted_controller.status_changed.connect(self._assisted_status_changed)
        self.assisted_controller.review_required.connect(self._assisted_review_required)
        self.assisted_controller.log_line.connect(self._append_log)
        self.live_views.set_running_locked(self.assisted_controller.is_busy())
        self.assisted_controller.busy_changed.connect(self._algorithm_busy_changed)
        self.assisted_controller.alert_requested.connect(self._show_alert)

    def _open_saved_run(self, directory):
        self.assisted_controller.load_run(directory)
        session = Path(directory).expanduser().resolve()
        if self.assisted_controller.session_dir == session:
            try:
                config = _saved_run_config(session) or {}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._append_log(f"Cannot read the run settings for {session.name}: {exc}")
                config = {}
            self._show_run_config(session, config)

    def _show_run_config(self, session, config):
        self.assisted_panel.show_run_config(session, config)
        # Input changes from the saved manifest must not start a preview
        # of the seed on top of the current accepted frame.
        self._seed_preview_timer.stop()

    def _preview_start_csv(self):
        if self.is_algorithm_busy() or self._continuation_task is not None:
            return
        panel = self.assisted_panel
        source, folder = panel.reviewed_csv.text().strip(), panel.input_dir.text().strip()
        if not source or not folder or not Path(source).is_file() or not Path(folder).is_dir():
            return
        if not self.live_views.prepare_for_snapshot_change():
            return
        try:
            from ..tracking.lineage_selection import inspect_csv_selection
            from ..editor.csv_open import _manual_tiff_match
            from ..runtime.assisted_csv_start import continuation_start
            selection = inspect_csv_selection([source], for_generation=False)
            start = continuation_start(selection)
            _manual_tiff_match(selection, Path(folder))
            self._stage_csv_selection(selection)
            self._close_watch(restore=False)
            self._run_tiffs = Path(folder)
            self._review_request = None
            # Drop configures the initial range. A delayed preview must never
            # replace the start frame someone just chose in the Run form.
            requested = panel.start_frame.value()
            if requested in selection.frames and start == selection.frames[-1]:
                self._queue_assisted_preview(source, requested)
        except Exception as exc:
            self._live_view_failed('Start CSV preview: ' + str(exc))

    def _start_assisted(self, config):
        if self._continuation_task is not None:
            return
        if (self.is_algorithm_busy() or not self._prepare_paused_continuation()
                or not self.live_views.prepare_for_snapshot_change()):
            self._end_csv_import()
            return
        from ..runtime.assisted_csv_start import marked_review_end
        try:
            marked = marked_review_end(config['reviewed_csv']) if config.get('reviewed_csv') else None
            if marked is not None and config['start'] > marked:
                raise ValueError(f'This CSV is reviewed through frame {marked}. Choose frame {marked} or earlier.')
        except ValueError as exc:
            self._end_csv_import()
            self._show_alert({'title': 'Check starting frame', 'message': str(exc)})
            return
        staged = getattr(self, '_staged_csv', None)
        if staged and staged[0] == config.get('reviewed_csv') and staged[1]:
            config = dict(config, reviewed_csv_sha256=staged[1])
            origin = getattr(self, '_staged_origin', None)
            if origin and origin[:2] == staged:
                config['studio_start_origin'] = dict(kind='manual_correction', parent_run=origin[2])
        self._close_watch(restore=False)
        self.setWindowTitle(config.get("dataset") or self.assisted_panel.dataset.text())
        self._seed_preview_timer.stop()
        if config.get('reviewed_csv'):
            if self._csv_import_progress is not None:
                self._csv_import_progress.preview_requested = True
            self._preview_loading("Opening the saved CSV and launching the algorithm…")
            self._run_tiffs = Path(config['input_dir'])
            self._review_request = None
            # A marked source can include unreviewed rows. The worker publishes
            # the exact accepted prefix after preparation for both Sync and Tree.
            if marked is None:
                self._queue_assisted_preview(config['reviewed_csv'], config['start'])
        self._controller_action(self.assisted_controller.start, config)

    def _stage_csv_selection(self, selection):
        path = selection.paths[0]
        self._staged_csv = (str(path), selection.source_hashes[path])
        reviewed_source = getattr(selection, 'review_source_csv', None)
        if reviewed_source:
            from ..runtime.csv_dataset import managed_csv, run_manifest
            previous = run_manifest(reviewed_source)
            if previous and not managed_csv(path):
                self._staged_origin = (*self._staged_csv, str(previous[0]))

    def _drop_continuation(self, source, folder=None, selection=None, *, from_picker=False, initializer_ratio=None):
        if self.is_algorithm_busy() or self._continuation_task is not None:
            if selection is not None:
                self._end_csv_import()
            self._show_alert({'message': 'Wait for the current import or pause the run before dropping another input.'})
            return
        if not self.live_views.prepare_for_snapshot_change():
            if selection is not None:
                self._end_csv_import()
            return
        from .continuation_drop import ContinuationTask, CsvImportProgress
        if selection is None or self._csv_import_progress is None:
            self._end_csv_import()
            self._csv_import_progress = CsvImportProgress(source, self)
        dialog = self._csv_import_progress
        is_csv = Path(source).suffix.lower() == ".csv" and not Path(source).is_dir()
        if not is_csv:
            dialog.setWindowTitle("Opening dataset")
        dialog.set_stage("Reading the saved CSV…" if is_csv and selection is None else "Checking the TIFF sequence…")
        if self.isVisible() or self.live_views.sync_is_open():
            dialog.present(self._csv_dialog_owner())
        from ..runtime.dataset_settings import csv_source_settings
        from ..runtime.assisted_run_controller import default_engine_yaml
        settings = csv_source_settings(self.settings)
        panel = self.assisted_panel
        # Drops configure a new run. Resuming an existing session uses its
        # frozen workflow through the controller instead.
        task = ContinuationTask(source, settings, default_engine_yaml(),
                                panel.mode.currentData(), folder, selection, output_parent=panel.next_output_folder(),
                                from_picker=from_picker)
        task.initializer_ratio = initializer_ratio
        task.initializer_folder = source if initializer_ratio is not None else None
        self._continuation_task = task
        self._lock_import_controls()
        self.monitor_status.setText('Matching CSV and TIFF frames...' if is_csv else 'Reading TIFF frame names...')
        task.signals.progress.connect(dialog.set_stage)
        task.signals.ready.connect(self._continuation_ready)
        task.signals.failed.connect(self._continuation_failed)
        QtCore.QThreadPool.globalInstance().start(task)

    def _lock_import_controls(self):
        panel = self.assisted_panel
        for control in (panel.setup, panel.start_button, panel.resume_button, panel.attach_button):
            control.setEnabled(False)

    def _finish_continuation_lookup(self):
        self._continuation_task = None
        self.assisted_panel.set_status(self.assisted_panel._last_status)

    def _continuation_failed(self, message):
        self._finish_continuation_lookup()
        self._end_csv_import()
        self._live_view_failed(message)
        self._show_alert({'title': 'Cannot open run input', 'message': message})

    def _continuation_ready(self, result):
        initializer_ratio = getattr(self._continuation_task, "initializer_ratio", None)
        from_picker = getattr(self._continuation_task, 'from_picker', False)
        self._finish_continuation_lookup()
        if self.is_algorithm_busy():
            self._end_csv_import()
            return
        selection, matches, config = result
        if config is None:
            if self._csv_import_progress is not None:
                self._csv_import_progress.hide()
            if matches:
                labels = [str(match.source_path) for match in matches]
                folder, ok = QtWidgets.QInputDialog.getItem(self._csv_dialog_owner(), 'Choose TIFF source once',
                    'More than one acquisition matches this CSV. Which should be continued?', labels, 0, False)
                if not ok:
                    self._end_csv_import()
                    return
            else:
                source_hint = selection.tiff_folder
                folder = choose_directory(self._csv_dialog_owner(), 'Locate TIFF source once', 'assisted_csv_tiffs',
                                          source_hint or selection.paths[0].parent, prefer_current=bool(source_hint))
                if not folder:
                    self._end_csv_import()
                    return
            self._drop_continuation(str(selection.paths[0]), str(folder), selection)
            return
        if not self.live_views.prepare_for_detail_change():
            # The modeless lookup can finish after another annotation edit
            # or while one of the review panes is running a detection.
            self._end_csv_import()
            return
        # The lookup worker checked the selected bytes. The algorithm checks
        # that same digest again around its own read of the starting CSV.
        panel = self.assisted_panel
        return_from_sync = self.live_views.sync_is_open()
        self._close_watch(restore=False)
        self.live_views.clear_session(return_to_monitor=return_from_sync)
        self._reset_preview()
        previous = self.assisted_controller.session_dir
        if previous is not None:
            # Ignore late previews and polls from the old session when a
            # newly dropped CSV or acquisition is waiting for Run.
            panel._last_status.clear()
            panel.session_label.clear()
            panel.session_label.setToolTip('')
            self.assisted_controller.detach_session(previous)
            self.log.clear()
        self._staged_csv = self._staged_origin = None
        self._run_tiffs = Path(config['input_dir'])
        panel.output_root.setText(panel.next_output_folder())
        # Choosing a folder configures the acquisition fields only. YAML,
        # starting annotations and the export file may already be chosen.
        fields = ('input_dir', 'dataset') if from_picker else ('engine_yaml', 'input_dir', 'dataset', 'reviewed_csv')
        for key in fields:
            getattr(panel, key).setText(config[key])
        if not from_picker:
            panel.delivery_csv.clear()
        panel.start_frame.setValue(config['start']); panel.end_frame.setValue(config['end'])
        self.setWindowTitle(config['dataset'])
        self.algorithm_section.set_expanded(True)
        self.sidebar_host.set_expanded(True)
        panel.stage_restart()
        self._seed_preview_timer.stop()
        self._end_csv_import()
        self.controls_scroll.ensureWidgetVisible(panel.start_button)
        if selection is None:
            status = f"{config['dataset']} · Frames {config['start']}–{config['end']}."
            if from_picker and panel.reviewed_csv.text().strip():
                self._seed_preview_timer.start()
        else:
            self._stage_csv_selection(selection)
            self._append_log(f"{config['dataset']}: keep CSV through frame {config['start']}; compute frames {config['start'] + 1}-{config['end']}. TIFF: {config['input_dir']}")
            status = (f"{config['dataset']} · CSV through frame {config['start']} · "
                      f"Run will compute frames {config['start'] + 1}–{config['end']}.")
        if notice := config.get('input_notice'):
            self._append_log(notice)
            status += f"\n{notice}"
        self.monitor_status.setText(f"{status} Review the settings, then click Run.")
        if initializer_ratio is not None:
            panel.manual_voxel_ratio.setText(":".join(map(str, initializer_ratio)))
            panel._start()

    def _algorithm_busy_changed(self, busy):
        if busy:
            self._close_watch(restore=False)
        self.passive_source_group.setEnabled(not busy)
        self.live_views.set_running_locked(bool(busy))
        self.busy_changed.emit(bool(busy))

    def _prepare_paused_continuation(self):
        """Resolve edits before resuming or launching a staged restart."""
        panel, views = self.assisted_panel, self.live_views
        if panel._state != "paused" or not views.has_unsaved_review():
            return True
        request = self._review_request or {}
        token = (request.get("session_dir"), request.get("request_id"))

        def current_review():
            for active in (self._review_request, views._request):
                if (not active or not active.get("manual_pause")
                        or (active.get("session_dir"), active.get("request_id")) != token):
                    return False
            return panel._state == "paused" and not self.is_algorithm_busy()

        if not current_review():
            self._show_alert({'message': 'The edited review does not match the paused run. Check the open review before continuing.'})
            return False
        frame = request["frame"]
        action = views._choose_snapshot_action(resume_frame=frame)
        if action == "cancel" or not current_review():
            return False
        if action == "discard":
            try:
                return views.discard_correction()
            except (OSError, ValueError, RuntimeError) as exc:
                self._show_alert({'message': f'Could not restore the saved correction. The run is still paused.\n{exc}'})
                return False

        previous = self._staged_csv
        if not views.save_correction(cutoff=frame):
            return False
        staged = self._staged_csv
        if (not staged or staged == previous or self._staged_origin != (*staged, str(token[0]))
                or panel.reviewed_csv.text() != staged[0] or panel.start_frame.value() != frame
                or not current_review() or views.has_unsaved_review()):
            self._show_alert({'message': 'The correction was saved, but it could not be selected as the new starting CSV. Check the run settings before continuing.'})
            return False
        # Rebuild the request from the newly staged CSV and its digest.
        panel._start()
        return False

    def _resume_checked(self, csv):
        if self._continuation_task is not None or self.is_algorithm_busy() or not self._prepare_paused_continuation():
            return
        if self.live_views.has_unsaved_review():
            QtWidgets.QMessageBox.warning(self, 'Save latest changes',
                'The review has unsaved edits. Save the correction before continuing.')
            return
        self._close_watch(restore=False)
        self._controller_action(self.assisted_controller.resume, csv)

    def _controller_action_with_review_guard(self, callback, *args):
        if self.live_views.prepare_for_snapshot_change():
            self._close_watch(restore=False)
            self._controller_action(callback, *args)

    def _controller_action(self, callback, *args):
        try:
            callback(*args)
        except Exception as exc:
            self._append_log(str(exc))
            if self._csv_import_progress is not None:
                self._end_csv_import()
                self._show_alert({'title': 'Algorithm session', 'message': str(exc)})
            else:
                QtWidgets.QMessageBox.warning(self, 'Algorithm session', str(exc))

    def _assisted_status_changed(self, state):
        state = dict(state)
        state['status'] = {'completed': 'complete', 'error': 'failed'}.get(state.get('status', state.get('state')), state.get('status', state.get('state', 'idle')))
        if self._continuation_task is None and state['status'] in {'failed', 'paused', 'pause_requested', 'needs_review', 'stopped'}:
            self._end_csv_import()
        previous_phase = self.assisted_panel._state
        self.assisted_panel.set_status(state)
        if self._continuation_task is not None:
            self._lock_import_controls()
            return
        self.run_border.set_running(self.assisted_panel._state in {'running', 'pause_requested'})
        if self.assisted_panel._state != previous_phase:
            self._update_workspace_height()
        if state.get('input_dir'):
            self._run_tiffs = Path(state['input_dir'])
        if self._watch_root is not None:
            return
        # While a new frame computes, display the last accepted result, never
        # a retained draft path from the previous review request.
        preview = state.get('delivered_csv') or state.get('delivery_csv') or state.get('accepted_csv')
        frame = state.get('accepted_frame', state.get('completed_frame'))
        if state.get('status') == 'complete':
            frame = state.get('end', state.get('frame', frame))
        checked = state.get('checked_preview')
        if state['status'] == 'paused' and preview and frame is not None and state.get('session_dir'):
            self._review_request = dict(manual_pause=True, request_id=f"paused_f{int(frame)}",
                frame=int(frame), session_dir=state['session_dir'], draft_csv=str(preview),
                input_dir=state.get('input_dir') or str(self._real_dir()),
                dataset=state.get('dataset') or self.assisted_panel.dataset.text())
        if state.get('status') == 'needs_review':
            request = self._review_request or {}
            if (checked and checked != request.get('checked_preview')
                    and request.get('request_id') == state.get('preview_request_id') and request.get('frame') is not None):
                request['checked_preview'] = checked
                self._queue_assisted_preview(checked[0], int(request['frame']), stamp=checked[1])
        elif preview and frame is not None:
            if checked and checked[0] == str(preview):
                self._queue_assisted_preview(str(preview), int(frame), stamp=checked[1])
            elif self.assisted_controller.session_dir is not None:
                # Pause can publish before the first disk check has returned.
                self.assisted_controller.poll()
        if state.get('status') not in {'needs_review', 'paused'}:
            self._review_request = None
            self._suspect_ids.clear()

    def _assisted_review_required(self, request):
        self.assisted_panel.set_request(request)
        if request.get('input_dir'):
            self._run_tiffs = Path(request['input_dir'])
        if self._watch_root is not None:
            return
        self._review_request = dict(request)
        self._suspect_ids = {str(identity) for issue in request.get('issues', []) for key in ('cell_ids', 'previous_cell_ids') for identity in issue.get(key, [])}
        preview = str(request.get('preview_csv') or request.get('draft_csv') or '')
        checked = request.get('checked_preview')
        if checked and checked[0] == preview:
            self._queue_assisted_preview(preview, int(request['frame']), stamp=checked[1])
        elif preview and self.assisted_controller.session_dir is not None:
            self.assisted_controller.poll()

    def _queue_assisted_preview(self, csv_path, frame, *, stamp=...):
        if not csv_path or stamp is None:
            return
        source = Path(csv_path)
        if stamp is ...:
            # Explicit file choices may arrive outside the controller's poll.
            try:
                stamp = CellSequenceReader.signature(source)
            except OSError:
                return
        key = (source, stamp, self._real_dir(), int(frame),
               (self._review_request or {}).get('request_id'))
        if key == self._preview_key and self._assisted_csv == source and (
                self._current_frame == frame or self._pending_preview == (csv_path, frame)):
            return
        self._preview_key = key
        self._assisted_csv = source
        self._pending_preview = (csv_path, frame)
        # Notification and engine polling continue in the controller when this
        # page is hidden. Do not allocate a 3D renderer until the user opens it.
        if self.isVisible() or self.live_views.sync_is_open():
            QtCore.QTimer.singleShot(0, self._render_pending_preview)

    def _render_pending_preview(self):
        if (self._pending_preview is None or self._rendering
                or not (self.isVisible() or self.live_views.sync_is_open())):
            return
        csv_path, frame = self._pending_preview
        self._pending_preview = None
        self._assisted_csv = Path(csv_path)
        try:
            self.render_frame(frame, reason='assisted review')
        except Exception as exc:
            self._live_view_failed('Preview unavailable: ' + str(exc))

    def _edit_review(self):
        self._close_watch(restore=True)
        if self._review_request:
            self.live_views.begin_review(dict(self._review_request))

    def set_review_csv(self, path, *, request_id=None, session_dir=None):
        """Called by the isolated review editor after saving, never auto accept."""
        request = self._review_request
        if not request or (request_id is not None and request_id != request.get('request_id')) or (session_dir is not None and Path(session_dir).resolve() != Path(request.get('session_dir', '')).resolve()):
            QtWidgets.QMessageBox.warning(self, 'Review changed', 'This saved correction belongs to a different review request. Reopen that session before applying it.')
            return
        self.assisted_panel.set_correction(path)
        if self._review_request:
            self._queue_assisted_preview(str(path), int(self._review_request['frame']))

    set_review_correction = set_review_csv

    def _focus_issue(self, issue):
        self._close_watch(restore=True)
        if self._assisted_csv is not None and hasattr(self.live_views, 'focus_issue'):
            self.live_views.focus_issue(issue)
            return
        if self.napari_viewer is None or self._current_frame is None:
            return
        from ..tracking.cell_identity import node_id
        ids = set(map(str, issue.get('cell_ids', []) + issue.get('previous_cell_ids', [])))
        cells = [c for c in self._assisted_frames.get(self._current_frame, ()) if node_id(c) in ids or c.name in ids]
        if not cells:
            for old_frame in sorted(self._assisted_frames, reverse=True):
                if old_frame >= self._current_frame:
                    continue
                cells = [c for c in self._assisted_frames[old_frame] if node_id(c) in ids or c.name in ids]
                if cells:
                    break
        if cells:
            center = np.mean([cell_center_zyx(c) for c in cells], axis=0) * np.asarray(self._overlay_layer_scale())
            self.napari_viewer.camera.center = tuple(center)

    def _lineage_record_selected(self, frame, identity):
        if frame in self._frames:
            self.render_frame(frame, reason='lineage selection')
            self._focus_issue({'cell_ids': [identity]})

    def _load_assisted_frames(self):
        if self._assisted_csv is None:
            return
        from ..editor.initial_state_tool import result_cells_from_csv_for_sequence, infer_tiff_frame_number
        paths = sorted(p for p in self._real_dir().iterdir() if p.suffix.lower() in {'.tif', '.tiff'} and not p.name.startswith('._'))
        signature = (str(self._assisted_csv), CellSequenceReader.signature(self._assisted_csv), float(self.z_scale_spin.value()), tuple(str(p) for p in paths))
        if signature == self._assisted_signature:
            return
        image_paths = {}
        for image_path in paths:
            image_frame = infer_tiff_frame_number(image_path)
            if image_frame is not None:
                if image_frame in image_paths:
                    raise ValueError(f'Multiple TIFF files name frame {image_frame}; choose a folder containing one raw volume per frame.')
                image_paths[int(image_frame)] = image_path
        imported = result_cells_from_csv_for_sequence(self._assisted_csv, paths, self.z_scale_spin.value(), allow_empty=True)
        frames = {}
        for index, cell in imported:
            frame = infer_tiff_frame_number(paths[index])
            if frame is not None:
                frames.setdefault(int(frame), []).append(cell)
        self._assisted_frames, self._assisted_signature = frames, signature
        self._assisted_image_paths = image_paths

    def _assisted_visual_data(self, frame):
        from ..tracking.cell_identity import node_id, root_id
        from ..tracking.lineage import color_for_key
        self._load_assisted_frames()
        cells = self._assisted_frames.get(frame, [])
        colors = {c.name: ((1., .12, .25, 1.) if node_id(c) in self._suspect_ids or c.name in self._suspect_ids else color_for_key(root_id(c) or node_id(c) or c.name)) for c in cells}
        rings, owners = make_all_rings(cells, segments=72, rings_per_axis=2, radius_scale=1., layer_scale_zyx=self._image_layer_scale())
        self._cell_view_colors = colors
        return FrameVisualData(
            np.asarray([cell_center_zyx(c) for c in cells]) if cells else _empty_points(),
            np.asarray([colors[c.name] for c in cells]) if cells else _empty_colors(),
            rings, np.asarray([colors[o] for o in owners]) if owners else _empty_colors(),
            _empty_points(), _empty_colors(), len(cells), 0, False)

    def _position_loading(self):
        self.loading_indicator.move(
            max(0, (self.viewer_host.width() - self.loading_indicator.width()) // 2),
            max(0, (self.viewer_host.height() - self.loading_indicator.height()) // 2),
        )
        self.loading_indicator.raise_()

    def _path_line(self, path: str | None) -> QtWidgets.QLineEdit:
        line = QtWidgets.QLineEdit(str(path) if path is not None else "")
        line.setMinimumWidth(0)
        line.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        return line

    def _path_picker(self, line: QtWidgets.QLineEdit, title: str, category: str, *, folder: bool = False) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QtWidgets.QToolButton()
        button.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_DirOpenIcon))
        button.setToolTip(title); button.setFixedSize(30, 28)

        def choose() -> None:
            current = line.text().strip()
            if folder:
                fallback = current
                if not fallback and line is self.output_dir:
                    fallback = self.assisted_controller.session_dir or self.assisted_panel.next_output_folder()
                selected = choose_directory(self, title, category, fallback, prefer_current=True)
            else:
                selected = choose_open_file(
                    self,
                    title,
                    category,
                    current,
                    "CSV files (*.csv);;All files (*)",
                    prefer_current=True,
                )
            if not selected:
                return
            line.setText(selected)
            self._store_settings()

        button.clicked.connect(choose)
        layout.addWidget(line, 1)
        layout.addWidget(button)
        return box

    def _double_spin(self, low: float, high: float, value: float, step: float) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(3)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    def _store_settings(self) -> None:
        self.settings.setValue("algorithm_monitor/watch/results", self.output_dir.text().strip())
        self.settings.setValue("algorithm_monitor/watch/tiffs", self.real_tif_dir.text().strip())
        self.settings.setValue("algorithm_monitor/watch/reference", self.gt_csv.text().strip())

    def _append_log(self, message: str) -> None:
        self.runtime_details.append(message)

    def _run_dir(self) -> Path:
        return self._watch_root or Path(self.output_dir.text().strip()).expanduser()

    def _real_dir(self) -> Path:
        if self._watch_root is None:
            return self._run_tiffs or Path(self.assisted_panel.input_dir.text().strip()).expanduser()
        return self._watched_tiffs or Path(self.real_tif_dir.text().strip()).expanduser()

    def _gt_path(self) -> Path | None:
        text = self.gt_csv.text().strip()
        if not text:
            return None
        path = Path(text).expanduser()
        return path if path.is_file() else None

    def _open_watch(self):
        if self._watch_root is not None:
            return True
        root = self._run_dir()
        if self.is_algorithm_busy() or self._continuation_task is not None:
            return False
        if not self.output_dir.text().strip() or not root.is_dir():
            QtWidgets.QMessageBox.warning(self, "Missing output folder", "Choose a valid algorithm output folder first.")
            return False

        tiffs = None
        try:
            config = _saved_run_config(root)
            if config is not None:
                if not config.get('input_dir'):
                    raise ValueError('The Studio run is missing its TIFF source.')
                tiffs = Path(config['input_dir']).expanduser()
                if not tiffs.is_dir():
                    raise ValueError(f'The recorded TIFF source is unavailable. Reconnect it to view this run.\n{tiffs}')
        except (OSError, KeyError, ValueError, TypeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot watch this run", str(exc))
            return False
        if not self.live_views.prepare_for_snapshot_change():
            return False
        self._title_before_watch = self.windowTitle()
        self.setWindowTitle(str((config or {}).get('dataset') or root.name))
        self._seed_preview_timer.stop()
        self._previous_run_preview = self._pending_preview or (self._assisted_csv, self._current_frame)
        self.live_views.clear_session()
        self._reset_preview()
        self._watch_root = root
        self._watched_tiffs = tiffs
        self.sync_stack.setCurrentWidget(self.live_views.sync_widget if tiffs else self.viewer_host)
        self.view_section.setVisible(tiffs is None)
        if tiffs is not None:
            self.watch_help.setText(f'Following saved cell CSVs. TIFF folder\n{tiffs}')
            form = self.passive_source_group.layout()
            for picker in self._watch_pickers[1:]:
                form.labelForField(picker).hide()
                picker.hide()
        for picker in self._watch_pickers:
            picker.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._store_settings()
        return True

    def _reset_preview(self):
        self._pending_preview = self._preview_key = self._assisted_csv = None
        self._current_frame = self._displayed_cells_csv = self._review_request = None
        self._rendered_frames.clear()
        self._suspect_ids.clear()
        self._update_frame_slider([])
        self._watch_expanded = False
        self._set_sync_expanded(False)

    def _close_watch(self, *, restore):
        if self._watch_root is None:
            return
        self._monitoring_requested = False
        self.scan_timer.stop()
        self.slider_debounce_timer.stop()
        self.live_views.clear_session()
        self._reset_preview()
        self._watch_root = self._watched_tiffs = None
        self.setWindowTitle(getattr(self, '_title_before_watch', self.assisted_panel.dataset.text()))
        self.sync_stack.setCurrentWidget(self.live_views.sync_widget)
        self.view_section.hide()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.watch_help.setText(WATCH_HELP)
        for picker in self._watch_pickers:
            picker.setEnabled(True)
            picker.show()
            self.passive_source_group.layout().labelForField(picker).show()
        previous, self._previous_run_preview = self._previous_run_preview, None
        if restore:
            state = dict(self.assisted_panel._last_status)
            self._assisted_status_changed(state)
            if state.get('status') == 'needs_review' and self.assisted_controller.request:
                self._assisted_review_required(self.assisted_controller.request)
            elif not self._assisted_csv and previous and previous[0] and previous[1] is not None:
                self._queue_assisted_preview(str(previous[0]), previous[1])

    def start_monitoring(self) -> None:
        if not self._open_watch():
            return
        self.start_button.setEnabled(False)
        self._monitoring_requested = True
        self.monitor_status.setText(f'Watching {self._watch_root.name}')
        self._append_log(f"[Monitor] Watching output folder: {self._watch_root}")
        self._sync_monitor_activity()

    def stop_monitoring(self) -> None:
        if self._watch_root is not None:
            self._close_watch(restore=True)
            self.monitor_status.setText("Output watch stopped.")
            self._append_log("[Monitor] Stopped watching output.")

    def _show_watched_checkpoint(self):
        """Follow the committed ledger, including a corrected CSV at the same frame."""
        try:
            ledger = json.loads(run_path(self._watch_root, 'ledger.json').read_text(encoding='utf-8'))
            accepted_csv = ledger['accepted_csv']
            if not accepted_csv:
                self.monitor_status.setText('Waiting for the first completed frame.')
                return
            frame = int(ledger['accepted_frame'])
            # A copied run keeps the original absolute paths in its ledger.
            source = run_path(self._watch_root, 'accepted') / Path(accepted_csv).name
            if not source.is_file():
                self.monitor_status.setText(f'Waiting for the saved CSV for frame {frame}.')
                return
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.monitor_status.setText(f'Waiting for the run ledger. {exc}')
            return
        self._queue_assisted_preview(str(source), frame)

    def scan_once(self) -> None:
        if self._watch_root is None or self._rendering or not self._monitor_can_refresh():
            return
        if self._watched_tiffs is not None:
            self._show_watched_checkpoint()
            return
        if self._assisted_csv is not None:
            return
        run_dir = self._run_dir()
        if not run_dir.is_dir():
            self.monitor_status.setText("Waiting for a valid algorithm output folder.")
            return
        frames = discover_output_frames(run_dir)
        if not frames:
            self.monitor_status.setText("No frame outputs found yet. Waiting for candidate_graph, checkpoints, or cells.csv.")
            self._append_log("[Monitor] No frame outputs found yet.")
            return

        prediction_frames = discover_prediction_frames(run_dir)
        visual_frames = prediction_frames or frames
        self._update_frame_slider(visual_frames)
        latest_output = frames[-1]
        latest = visual_frames[-1]
        if prediction_frames and latest_output > latest:
            self.monitor_status.setText(
                f"Latest output is frame {latest_output}, but cells.csv is ready only through frame {latest}. Waiting for prediction cells."
            )
        if self.live_views.sync_is_open() and not self.isVisible():
            # Only the detached canvases need updating while another page is
            # active. The legacy Monitor renderer can catch up on return.
            source = run_dir / "cells.csv"
            if self.real_tif_dir.text().strip() and source.is_file() and latest != self.live_views._frame:
                self.live_views.set_snapshot(str(source), str(self._real_dir()), latest)
            return
        if self._current_frame != latest:
            self.render_frame(latest, reason="latest output")
            return

        missing = [frame for frame in reversed(visual_frames) if frame not in self._rendered_frames]
        if missing:
            self.render_frame(missing[0], reason="cached backlog")

    def render_latest_frame(self) -> None:
        if not self._open_watch():
            return
        if self._watched_tiffs is not None:
            self._show_watched_checkpoint()
            return
        frames = discover_prediction_frames(self._run_dir()) or discover_output_frames(self._run_dir())
        if not frames:
            QtWidgets.QMessageBox.information(self, "No frames", "No output frames were found yet.")
            return
        self._update_frame_slider(frames)
        self.render_frame(frames[-1], reason="manual latest")

    def _update_frame_slider(self, frames: list[int]) -> None:
        if frames == self._frames:
            return
        self._frames = frames
        self._updating_slider = True
        try:
            self.frame_slider.setEnabled(bool(frames))
            self.frame_input.set_frames(frames)
            self.frame_slider.setRange(frames[0] if frames else 0, frames[-1] if frames else 0)
            if frames:
                frame = self._current_frame if self._current_frame in frames else frames[-1]
                self.frame_slider.setValue(frame)
            self._frame_slider_changed(self.frame_slider.value())
        finally:
            self._updating_slider = False

    def _nearest_available_frame(self, value: int) -> int | None:
        if not self._frames:
            return None
        position = bisect_left(self._frames, value)
        neighbors = self._frames[max(0, position - 1):position + 1]
        return min(neighbors, key=lambda frame: (abs(frame - value), -frame))

    def _show_frame_at_index(self, index: int) -> None:
        if 0 <= index < len(self._frames):
            self.slider_debounce_timer.stop()
            self.render_frame(self._frames[index], reason='timeline')

    def _step_available_frame(self, direction: int) -> None:
        nearest = self._nearest_available_frame(self.frame_slider.value())
        if nearest is not None:
            self._show_frame_at_index(bisect_left(self._frames, nearest) + direction)

    def _frame_slider_changed(self, value: int) -> None:
        frame = self._nearest_available_frame(int(value))
        index = bisect_left(self._frames, frame) if frame is not None else 0
        self.frame_input.set_current_index(index)
        self.previous_frame_button.setEnabled(index > 0)
        self.next_frame_button.setEnabled(index + 1 < len(self._frames))
        if not self._updating_slider and frame is not None:
            self.slider_debounce_timer.start()

    def render_slider_frame(self) -> None:
        self.slider_debounce_timer.stop()
        if not self._monitor_can_refresh():
            return
        frame = self._nearest_available_frame(int(self.frame_slider.value()))
        if frame is not None:
            self.render_frame(frame, reason="timeline")

    def render_frame(self, frame: int, *, reason: str) -> None:
        scan_driven = reason in {"latest output", "cached backlog"}
        if self._rendering or (scan_driven and not self._monitor_can_refresh()):
            return
        if self._assisted_csv is not None:
            self._render_assisted_frame(frame)
            return
        self._rendering = True
        try:
            self.loading_indicator.setRange(0, 0)
            self.loading_indicator.setLabelText(f"Preparing frame {frame}…")
            self._position_loading()
            self.loading_indicator.setBusy(True)
            self._append_log(f"Frame {frame}: render requested from {reason}.")
            if scan_driven and not self._monitor_can_refresh():
                return
            self._ensure_viewer()
            if self._assisted_csv is not None:
                self._load_assisted_frames()
            real_tif = None
            if self._assisted_csv is not None:
                real_tif = self._assisted_image_paths.get(frame)
            elif self.real_tif_dir.text().strip():
                real_tif = resolve_real_frame_tif(self._real_dir(), frame)
            synth_tif = resolve_frame_tif(self._run_dir(), frame, "synth")
            if real_tif is None and self.real_tif_dir.text().strip():
                self._append_log(f"Frame {frame}: real TIFF not found in {self._real_dir()}.")
            self.loading_indicator.setLabelText(f"Reading geometry for frame {frame}…")
            data = self._load_or_build_visual_data(frame)
            # Log updates process Qt events. The user may have switched pages
            # while geometry was loading; do not upload hidden TIFFs/layers.
            if scan_driven and not self._monitor_can_refresh():
                return
            if data.cells_count == 0:
                self._append_log(
                    f"Frame {frame}: cells.csv has no prediction cells for this frame, so prediction outlines cannot be drawn yet."
                )
            self.loading_indicator.setLabelText(f"Drawing frame {frame}…")
            self._position_loading()  # A newly embedded viewer is now a sibling.
            self._replace_layers(frame, real_tif, synth_tif, data)
            self._current_frame = frame
            self._displayed_cells_csv = self._assisted_csv or self._run_dir() / "cells.csv"
            cells = (self._assisted_frames if self._assisted_csv else self._cell_sequence.read(self._displayed_cells_csv)).get(frame, ())
            self._cell_view_colors = {cell.name: tuple(color) for cell, color in
                                      zip(cells, data.pred_center_colors)}
            if self._assisted_csv is None and reason != "cached backlog":
                self.sidebar_host.set_sidebar_width(520)
                if real_tif is not None:
                    self.live_views.set_snapshot(str(self._displayed_cells_csv), str(self._real_dir()), frame)
            self.cell_view_tools.refresh(self.napari_viewer)
            self._rendered_frames.add(frame)
            self._updating_slider = True
            try:
                if self._frames:
                    self.frame_slider.setValue(frame)
            finally:
                self._updating_slider = False
            cache_text = "cache" if data.cache_hit else "fresh draw"
            self.monitor_status.setText(
                f"Frame {frame}: {data.cells_count} prediction cells, {data.gt_count} GT centers, {cache_text}."
            )
            self._append_log(f"Frame {frame}: viewer updated with {data.cells_count} prediction cells and {data.gt_count} GT centers.")
        except Exception:
            details = traceback.format_exc()
            self._append_log(details)
            QtWidgets.QMessageBox.critical(self, "Render failed", details[-1800:])
        finally:
            self.loading_indicator.setBusy(False)
            self._rendering = False

    def _render_assisted_frame(self, frame):
        self._rendering = True
        try:
            self.sidebar_host.set_sidebar_width(520)
            self.sync_stack.setCurrentIndex(0)
            self._current_frame = frame
            self._displayed_cells_csv = self._assisted_csv
            self._rendered_frames.add(frame)
            self._updating_slider = True
            self.frame_slider.setValue(frame)
            self.monitor_status.setText(f'Loading completed frame {frame}…')
            self.live_views.set_snapshot(str(self._assisted_csv), str(self._real_dir()), frame, self._review_request)
        except Exception as exc:
            self._live_view_failed('Preview unavailable: ' + str(exc))
        finally:
            self._updating_slider = False
            self._rendering = False

    def _ensure_viewer(self) -> None:
        if self.napari_viewer is not None:
            return
        try:
            import napari
        except Exception as exc:
            raise RuntimeError(f"Cannot import napari: {exc}") from exc
        try:
            self.napari_viewer = napari.Viewer(title="Cell Universe Studio Algorithm Monitor", ndisplay=3, show=False)
        except TypeError:
            self.napari_viewer = napari.Viewer(title="Cell Universe Studio Algorithm Monitor", ndisplay=3)
        from ..ui.camera_gesture import install_camera_gesture_guard
        install_camera_gesture_guard(self.napari_viewer.window.qt_viewer.canvas)
        self._embed_napari_window()

    def _embed_napari_window(self) -> None:
        if self.napari_viewer is None:
            return
        qt_window = getattr(self.napari_viewer.window, "qt_viewer", None)
        if qt_window is None:
            qt_window = getattr(self.napari_viewer.window, "_qt_window", None)
        if qt_window is None:
            return
        if self._embedded_napari_widget is not None and self._embedded_napari_widget is not qt_window:
            self.viewer_host_layout.removeWidget(self._embedded_napari_widget)
            self._embedded_napari_widget.setParent(None)
            self._embedded_napari_widget.deleteLater()
            self._embedded_napari_widget = None
        if self._embedded_napari_widget is not qt_window:
            self.workspace_status.hide()
            qt_window.setParent(self.viewer_host)
            qt_window.setWindowFlags(QtCore.Qt.Widget)
            if hasattr(qt_window, "menuBar"):
                qt_window.menuBar().hide()
            self.viewer_host_layout.addWidget(qt_window, 1)
            self._embedded_napari_widget = qt_window
        qt_window.show()

    def focus_napari(self) -> None:
        if self.napari_viewer is None:
            self._ensure_viewer()
        self._embed_napari_window()
        if self.napari_viewer is not None:
            self.napari_viewer.window.qt_viewer.canvas.native.setFocus()

    def _cache_file(self, frame: int) -> Path:
        cache_dir = self._run_dir() / ".cell_genesis_monitor_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"frame_{frame:04d}_visual_v{CACHE_VERSION}.npz"

    def _load_or_build_visual_data(self, frame: int) -> FrameVisualData:
        run_dir = self._run_dir()
        if self._assisted_csv is not None:
            return self._assisted_visual_data(frame)
        cells_csv = run_dir / "cells.csv"
        gt_csv = self._gt_path()
        cache_file = self._cache_file(frame)
        cells_mtime = _mtime(cells_csv)
        gt_mtime = _mtime(gt_csv)
        if cache_file.is_file():
            try:
                with np.load(cache_file, allow_pickle=False) as cached:
                    valid = (
                        int(cached["version"]) == CACHE_VERSION
                        and int(cached["frame"]) == frame
                        and math.isclose(float(cached["cells_mtime"]), cells_mtime)
                        and math.isclose(float(cached["gt_mtime"]), gt_mtime)
                    )
                    if valid:
                        self._append_log(f"Frame {frame}: loaded cached centers and outline paths.")
                        return FrameVisualData(
                            pred_centers=np.asarray(cached["pred_centers"], dtype=float),
                            pred_center_colors=np.asarray(cached["pred_center_colors"], dtype=float),
                            pred_rings=_array_to_rings(cached["pred_rings"]),
                            pred_ring_colors=np.asarray(cached["pred_ring_colors"], dtype=float),
                            gt_centers=np.asarray(cached["gt_centers"], dtype=float),
                            gt_center_colors=np.asarray(cached["gt_center_colors"], dtype=float),
                            cells_count=int(cached["cells_count"]),
                            gt_count=int(cached["gt_count"]),
                            cache_hit=True,
                        )
            except Exception as exc:
                self._append_log(f"Frame {frame}: cache read failed, rebuilding. {exc}")

        if not cells_csv.is_file():
            self._append_log(f"Frame {frame}: cells.csv not found, drawing only real TIFF and optional GT.")
            cells = []
        else:
            self._append_log(f"Frame {frame}: reading prediction cells from cells.csv.")
            # Preserve the established primary-frame parser. The strict cached
            # sequence is only for optional history/number aids, so an unfinished
            # later CSV row cannot blank a valid scientific frame here.
            cells = read_cells(cells_csv, frame)

        gt = []
        if gt_csv is not None:
            self._append_log(f"Frame {frame}: reading ground truth centers.")
            gt = read_gt(gt_csv, frame)

        colors, missing_labels, _, extra_names = frame_color_plan(cells, gt, frame) if cells or gt else ({}, set(), {}, set())
        self._append_log(f"Frame {frame}: drawing prediction outline paths for {len(cells)} cells.")
        rings, owners = make_all_rings(cells, segments=72, rings_per_axis=2, radius_scale=1.0)

        pred_centers = np.asarray([cell_center_zyx(cell) for cell in cells], dtype=float) if cells else _empty_points()
        pred_center_colors = np.asarray([colors.get(cell.name, (0.0, 0.9, 0.2, 0.70)) for cell in cells], dtype=float) if cells else _empty_colors()
        pred_ring_colors = np.asarray([colors.get(owner, (0.0, 0.9, 0.2, 0.70)) for owner in owners], dtype=float) if owners else _empty_colors()
        gt_centers = np.asarray([[row.z, row.y, row.x] for row in gt], dtype=float) if gt else _empty_points()
        gt_center_colors = np.asarray(
            [ERROR_COLOR if row.label_id in missing_labels else GT_COLOR for row in gt],
            dtype=float,
        ) if gt else _empty_colors()
        if extra_names:
            self._append_log(f"Frame {frame}: {len(extra_names)} extra prediction centers marked by audit color.")
        if missing_labels:
            self._append_log(f"Frame {frame}: {len(missing_labels)} missing GT centers marked by audit color.")

        data = FrameVisualData(
            pred_centers=pred_centers,
            pred_center_colors=pred_center_colors,
            pred_rings=rings,
            pred_ring_colors=pred_ring_colors,
            gt_centers=gt_centers,
            gt_center_colors=gt_center_colors,
            cells_count=len(cells),
            gt_count=len(gt),
            cache_hit=False,
        )
        try:
            np.savez_compressed(
                cache_file,
                version=np.asarray(CACHE_VERSION),
                frame=np.asarray(frame),
                cells_mtime=np.asarray(cells_mtime),
                gt_mtime=np.asarray(gt_mtime),
                pred_centers=pred_centers,
                pred_center_colors=pred_center_colors,
                pred_rings=_rings_to_array(rings),
                pred_ring_colors=pred_ring_colors,
                gt_centers=gt_centers,
                gt_center_colors=gt_center_colors,
                cells_count=np.asarray(len(cells)),
                gt_count=np.asarray(len(gt)),
            )
            self._append_log(f"Frame {frame}: cached visualization geometry at {cache_file}.")
        except Exception as exc:
            self._append_log(f"Frame {frame}: cache write failed. {exc}")
        return data

    def _replace_layers(
        self,
        frame: int,
        real_tif: Path | None,
        synth_tif: Path | None,
        data: FrameVisualData,
    ) -> None:
        assert self.napari_viewer is not None
        self._remove_monitor_layers()
        image_scale = self._image_layer_scale()
        overlay_scale = self._overlay_layer_scale()

        if real_tif is not None and real_tif.is_file():
            self._append_log(f"Frame {frame}: loading real TIFF {real_tif.name}.")
            try:
                loaded_layers = self.napari_viewer.open(str(real_tif))
            except Exception:
                loaded_layers = []
            if loaded_layers:
                real_layer = loaded_layers[0]
                real_layer.name = REAL_LAYER_NAME
            else:
                real_layer = self.napari_viewer.add_image(load_tif(real_tif), name=REAL_LAYER_NAME)
            self._style_image_layer(real_layer, image_scale)

        if synth_tif is not None and synth_tif.is_file():
            self._append_log(f"Frame {frame}: loading synth TIFF overlay.")
            synth_layer = self.napari_viewer.add_image(
                load_tif(synth_tif),
                name=SYNTH_LAYER_NAME,
                colormap="cyan",
                opacity=0.22,
                scale=image_scale,
            )
            try:
                synth_layer.blending = "translucent_no_depth"
            except Exception:
                pass

        if data.pred_rings:
            self._append_log(f"Frame {frame}: adding {len(data.pred_rings)} prediction outline paths.")
            self._add_shapes_layer_safely(
                data.pred_rings,
                PRED_RING_LAYER_NAME,
                data.pred_ring_colors,
                (0.0, 0.90, 0.20, 0.82),
                edge_width=0.16,
                opacity=0.92,
                scale=overlay_scale,
            )

        if len(data.pred_centers):
            self._add_points_layer_safely(
                data.pred_centers,
                PRED_CENTER_LAYER_NAME,
                data.pred_center_colors,
                (0.0, 0.90, 0.20, 0.78),
                size=3.0,
                scale=overlay_scale,
            )

        if self._assisted_csv is not None and self._review_request and frame == int(self._review_request['frame']):
            from ..tracking.cell_identity import node_id
            current_ids = {node_id(c) for c in self._assisted_frames.get(frame, ())}
            missing = self._suspect_ids - current_ids
            previous = {}
            for old_frame, old_cells in sorted(self._assisted_frames.items()):
                if old_frame >= frame: continue
                for old_cell in old_cells:
                    if node_id(old_cell) in missing:
                        previous[node_id(old_cell)] = (old_frame, old_cell)
            if previous:
                self._add_points_layer_safely(
                    np.asarray([cell_center_zyx(c) for _, c in previous.values()]),
                    f'{MONITOR_LAYER_PREFIX} last known locations - not current detections',
                    np.asarray([(1., .16, .25, 1.)] * len(previous)), (1., .16, .25, 1.),
                    size=7., symbol='cross', scale=overlay_scale)

        if len(data.gt_centers):
            self._add_points_layer_safely(
                data.gt_centers,
                GT_CENTER_LAYER_NAME,
                data.gt_center_colors,
                (0.0, 0.0, 0.0, 0.70),
                size=3.2,
                symbol="square",
                scale=overlay_scale,
                border_color=(1.0, 1.0, 1.0, 0.38),
            )

        self.napari_viewer.dims.ndisplay = 3
        self.apply_layer_visibility()

    def _image_layer_scale(self) -> tuple[float, float, float]:
        return (float(self.z_scale_spin.value()), 1.0, 1.0)

    def _overlay_layer_scale(self) -> tuple[float, float, float]:
        return self._image_layer_scale() if self._assisted_csv is not None else (1.0, 1.0, 1.0)

    def _style_image_layer(self, layer, scale: tuple[float, float, float]) -> None:
        try:
            layer.scale = scale
        except Exception:
            pass
        try:
            layer.colormap = self.colormap_combo.currentText()
        except Exception:
            pass
        try:
            data = np.asarray(layer.data)
            layer.contrast_limits = native_contrast_limits(data)
        except Exception:
            pass
        for attr in ("interpolation3d", "interpolation2d"):
            try:
                setattr(layer, attr, "linear")
            except Exception:
                pass

    def _point_color_argument(
        self,
        colors: np.ndarray,
        point_count: int,
        fallback: tuple[float, float, float, float],
    ):
        array = np.asarray(colors, dtype=float)
        if array.ndim == 1 and array.shape[0] in (3, 4):
            clean = np.clip(np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            return tuple(float(value) for value in clean)
        if array.ndim == 2 and array.shape[0] == point_count and array.shape[1] in (3, 4):
            clean = np.clip(np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            if point_count == 1:
                return tuple(float(value) for value in clean[0])
            return clean
        return fallback

    def _add_shapes_layer_safely(
        self,
        paths: list[np.ndarray],
        name: str,
        edge_colors: np.ndarray,
        fallback_color: tuple[float, float, float, float],
        *,
        edge_width: float,
        opacity: float,
        scale: tuple[float, float, float],
    ) -> None:
        assert self.napari_viewer is not None
        if not paths:
            return
        edge_color = self._point_color_argument(edge_colors, len(paths), fallback_color)
        kwargs = {
            "shape_type": "path",
            "name": name,
            "edge_color": edge_color,
            "edge_width": float(edge_width),
            "opacity": float(opacity),
            "scale": scale,
        }
        try:
            self.napari_viewer.add_shapes(paths, **kwargs)
            return
        except (TypeError, ValueError) as exc:
            self._append_log(f"{name}: per-path colors were rejected by napari, using one safe outline color. {exc}")

        fallback_kwargs = dict(kwargs)
        fallback_kwargs["edge_color"] = fallback_color
        try:
            self.napari_viewer.add_shapes(paths, **fallback_kwargs)
            return
        except TypeError as exc:
            self._append_log(f"{name}: scale argument was rejected by napari, retrying after layer creation. {exc}")
            fallback_kwargs.pop("scale", None)
            layer = self.napari_viewer.add_shapes(paths, **fallback_kwargs)
            try:
                layer.scale = scale
            except Exception:
                pass
        except ValueError as exc:
            self._append_log(f"{name}: RGBA outline fallback was rejected, using hex color. {exc}")
            minimal_kwargs = dict(fallback_kwargs)
            minimal_kwargs["edge_color"] = _rgba_to_hex(fallback_color)
            try:
                self.napari_viewer.add_shapes(paths, **minimal_kwargs)
            except Exception as final_exc:
                self._append_log(f"{name}: failed to add outline layer after all color fallbacks. {final_exc}")

    def _add_points_layer_safely(
        self,
        points: np.ndarray,
        name: str,
        face_colors: np.ndarray,
        fallback_color: tuple[float, float, float, float],
        *,
        size: float,
        scale: tuple[float, float, float],
        symbol: str = "disc",
        border_color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.65),
    ) -> None:
        assert self.napari_viewer is not None
        point_count = int(len(points))
        if point_count <= 0:
            return
        face_color = self._point_color_argument(face_colors, point_count, fallback_color)
        kwargs = {
            "name": name,
            "size": float(size),
            "symbol": symbol,
            "face_color": face_color,
            "border_color": border_color,
            "border_width": 0.15,
            "out_of_slice_display": True,
            "scale": scale,
        }
        try:
            self.napari_viewer.add_points(points, **kwargs)
            return
        except (TypeError, ValueError) as exc:
            self._append_log(f"{name}: per-point colors were rejected by napari, using one safe color. {exc}")

        fallback_kwargs = dict(kwargs)
        fallback_kwargs["face_color"] = fallback_color
        fallback_kwargs["border_color"] = border_color
        try:
            self.napari_viewer.add_points(points, **fallback_kwargs)
            return
        except TypeError as exc:
            self._append_log(f"{name}: out_of_slice_display was rejected by napari, retrying without it. {exc}")
            fallback_kwargs.pop("out_of_slice_display", None)
            try:
                layer = self.napari_viewer.add_points(points, **fallback_kwargs)
                layer.scale = scale
            except Exception:
                minimal_kwargs = {
                    "name": name,
                    "size": float(size),
                    "symbol": symbol,
                    "face_color": _rgba_to_hex(fallback_color),
                    "border_color": _rgba_to_hex(border_color),
                    "border_width": 0.15,
                }
                try:
                    layer = self.napari_viewer.add_points(points, **minimal_kwargs)
                    layer.scale = scale
                except Exception as final_exc:
                    self._append_log(f"{name}: failed to add point layer after all color fallbacks. {final_exc}")
        except ValueError as exc:
            self._append_log(f"{name}: RGBA fallback was rejected, using hex color strings. {exc}")
            minimal_kwargs = {
                "name": name,
                "size": float(size),
                "symbol": symbol,
                "face_color": _rgba_to_hex(fallback_color),
                "border_color": _rgba_to_hex(border_color),
                "border_width": 0.15,
            }
            try:
                layer = self.napari_viewer.add_points(points, **minimal_kwargs)
                layer.scale = scale
            except Exception as final_exc:
                self._append_log(f"{name}: failed to add point layer after all color fallbacks. {final_exc}")

    def apply_image_display_settings(self) -> None:
        if self._assisted_csv is not None and self._current_frame is not None and not self._rendering:
            self.render_frame(self._current_frame, reason="display calibration")
            return
        if self.napari_viewer is None:
            return
        image_scale = self._image_layer_scale()
        overlay_scale = self._overlay_layer_scale()
        for name in (REAL_LAYER_NAME, SYNTH_LAYER_NAME):
            if name not in self.napari_viewer.layers:
                continue
            layer = self.napari_viewer.layers[name]
            try:
                layer.scale = image_scale
            except Exception:
                pass
            if name == REAL_LAYER_NAME:
                try:
                    layer.colormap = self.colormap_combo.currentText()
                except Exception:
                    pass
        for name in (PRED_RING_LAYER_NAME, PRED_CENTER_LAYER_NAME, GT_CENTER_LAYER_NAME):
            if name in self.napari_viewer.layers:
                try:
                    self.napari_viewer.layers[name].scale = overlay_scale
                except Exception:
                    pass
        self._refresh_cell_view_tools()

    def apply_layer_visibility(self) -> None:
        if hasattr(self, "outline_button"):
            self.outline_button.setText("Hide Outlines" if self.outline_button.isChecked() else "Show Outlines")
        if hasattr(self, "center_button"):
            self.center_button.setText("Hide All Centers" if self.center_button.isChecked() else "Show All Centers")
        if self.napari_viewer is None:
            return
        outline_visible = self.outline_button.isChecked()
        center_visible = self.center_button.isChecked()
        if PRED_RING_LAYER_NAME in self.napari_viewer.layers:
            self.napari_viewer.layers[PRED_RING_LAYER_NAME].visible = outline_visible
        for name in (PRED_CENTER_LAYER_NAME, GT_CENTER_LAYER_NAME):
            if name in self.napari_viewer.layers:
                self.napari_viewer.layers[name].visible = center_visible
        self._refresh_cell_view_tools()

    def _cell_view_state(self):
        from ..tracking.cell_identity import node_id, root_id
        from ..tracking.lineage import color_for_key
        source = self._displayed_cells_csv or self._run_dir() / "cells.csv"
        return {"frames": self._assisted_frames if self._assisted_csv is not None else self._cell_sequence.read(source),
                "current_frame": self._current_frame if self._current_frame is not None else -1,
                "scale": self._overlay_layer_scale(), "center_size": 3.0,
                "centers_visible": self.center_button.isChecked(),
                "color_for_cell": lambda cell: self._cell_view_colors.get(cell.name,
                    color_for_key(root_id(cell) or node_id(cell) or cell.name)),
                "source_key": str(source.resolve())}

    def _refresh_cell_view_tools(self):
        # Layer replacement sets the new frame after the upload completes.
        if self.napari_viewer is not None and self._current_frame is not None and not self._rendering:
            self.cell_view_tools.refresh(self.napari_viewer)

    def closeEvent(self, event):
        if self.is_algorithm_busy():
            event.ignore()
            self._show_alert({'title': 'Algorithm is running', 'message': 'Pause the run and wait for the saved frame before closing.'})
            return
        if not self.prepare_for_application_close():
            event.ignore()
            return
        self._end_csv_import()
        self._close_watch(restore=False)
        self.live_views.shutdown()
        self.cell_view_tools.close()
        super().closeEvent(event)

    def _remove_monitor_layers(self) -> None:
        if self.napari_viewer is None:
            return
        for layer in list(self.napari_viewer.layers):
            if str(layer.name).startswith(MONITOR_LAYER_PREFIX):
                self.napari_viewer.layers.remove(layer)
