"""Initializer display controls for replay; never modifies inference data."""
import json
import math
from pathlib import Path
import numpy as np

from qtpy import QtCore, QtWidgets


def set_if_changed(layer, name, value):
    """Avoid expensive napari refreshes when an appearance value is unchanged."""
    current = getattr(layer, name)
    if name == 'colormap':
        current = current.name
    if name in ('edge_color', 'face_color'):
        value = np.asarray(value, dtype=np.float32)
    try:
        left, right = np.asarray(current), np.asarray(value)
        numeric = left.dtype.kind in 'biuf' and right.dtype.kind in 'biuf'
        equal = bool(np.allclose(left, right, rtol=0, atol=1e-7) if numeric else np.all(left == right))
    except (TypeError, ValueError):
        equal = False
    if not equal:
        setattr(layer, name, value)


def saved_profile(settings, source, *, pos0=False):
    """Read the same versioned manual profiles as Initializer, even without T9."""
    matches = []
    for key in settings.allKeys():
        if not key.startswith("dataset_display/"):
            continue
        try:
            value = json.loads(str(settings.value(key, "")))
            path = Path(value.get("source", ""))
            if value.get("raw_display_version") != 2:
                continue
            if pos0:
                selected = "pos0" in [p.lower() for p in path.parts] and any(word in str(path).lower() for word in ("pavak", "pavac"))
            else:
                selected = path == Path(source) or path == Path(source).parent
            if selected and math.isfinite(float(value.get("gamma", 1))):
                matches.append((key, value))
        except (ValueError, TypeError):
            continue
    return sorted(matches)[0][1] if matches else {}


class ReplayDisplay:
    def __init__(self, replay, settings=None):
        # Controls have no dependency on the editable workspace. Import the
        # remaining editor defaults lazily to preserve the existing startup path.
        from ..ui.value_controls import (
            DatasetGammaSlider, DatasetContrastRangeSlider,
            MeasuredIntegerSlider, LiquidDisplayToggle, DisplayColorSwatchButton,
        )
        from ..ui.viewer_controls import (
            ViewerHostFrame,
            CameraViewToolButton, OverlayVisibilityButton, DiagnosticModeToolButton,
            NapariToolsButton, FullscreenToolButton, NewViewerToolButton,
        )
        from ..ui.native_glass import prepare_canvas_overlay
        from ..editor.initial_state_tool import (
            DEFAULT_ELLIPSOID_OPACITY, DEFAULT_ELLIPSOID_SHELL_WIDTH,
            DEFAULT_CENTER_POINT_SIZE, COLORMAP_OPTIONS,
        )
        self.replay = replay
        self.settings = settings if settings is not None else QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        self.source = None
        self.children = []
        self.gamma = 1.0
        self.contrast = None
        self.shell_color = self.center_color = None
        self.host = ViewerHostFrame()
        layout = QtWidgets.QVBoxLayout(self.host)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scene_stack = QtWidgets.QStackedWidget()
        self.standby = QtWidgets.QLabel("Open a saved replay to view its frames.")
        self.standby.setObjectName("StandbyPanel")
        self.standby.setAlignment(QtCore.Qt.AlignCenter)
        self.standby.setWordWrap(True)
        self.scene_stack.addWidget(self.standby)
        self.scene_stack.addWidget(replay.viewer_widget)
        layout.addWidget(self.scene_stack)
        self.panel = QtWidgets.QFrame(self.host)
        self.panel.setObjectName("VoxelDisplayPanel")
        prepare_canvas_overlay(self.panel)
        grid = QtWidgets.QGridLayout(self.panel)
        grid.addWidget(QtWidgets.QLabel("Voxel & Display"), 0, 0, 1, 4)
        self.shell = MeasuredIntegerSlider(display_scale=100., decimals=3, accessible_name="Shell opacity")
        self.shell.setRange(0, 100)
        self.shell.setValue(round(DEFAULT_ELLIPSOID_OPACITY * 100))
        self.centers = MeasuredIntegerSlider(display_scale=1., decimals=0, accessible_name="Center size")
        self.centers.setRange(1, 10)
        self.centers.setValue(DEFAULT_CENTER_POINT_SIZE)
        self.shell_on, self.centers_on = LiquidDisplayToggle(True), LiquidDisplayToggle(True)
        for row, (title, slider, toggle, color, kind) in enumerate([
            ("Shell opacity", self.shell, self.shell_on, "#22d3bb", "shell"),
            ("Center Size", self.centers, self.centers_on, "#facc15", "center"),
        ], 1):
            row = 5 if kind == "center" else 1
            swatch = DisplayColorSwatchButton(color)
            swatch.clicked.connect(lambda checked=False, k=kind, s=swatch: self.choose_color(k, s))
            slider.setAccentColor(color)
            slider.setMaximumWidth(260)
            grid.addWidget(QtWidgets.QLabel(title), row, 0)
            grid.addWidget(swatch, row, 1)
            grid.addWidget(slider, row, 2)
            grid.addWidget(toggle, row, 3)
            slider.valueChanged.connect(self.apply)
            toggle.toggled.connect(self.apply)
        self.shell_width = MeasuredIntegerSlider(display_scale=100., decimals=2,
                                                  accessible_name="Shell width")
        self.shell_width.setRange(1, 200)
        self.shell_width.setValue(round(DEFAULT_ELLIPSOID_SHELL_WIDTH * 100))
        self.shell_width.setAccentColor('#22d3bb')
        self.shell_width.setMaximumWidth(260)
        self.shell_width.setToolTip("Line thickness in scene units. Default 0.16 matches Auto Detect.")
        grid.addWidget(QtWidgets.QLabel("Shell width"), 2, 0, 1, 2)
        grid.addWidget(self.shell_width, 2, 2)
        self.shell_width.valueChanged.connect(self.apply_overlays)
        for row, title, default in ((3, "Faces", 50), (4, "Edges", 42)):
            slider = MeasuredIntegerSlider(display_scale=100., decimals=3, accessible_name=title + " opacity")
            slider.setRange(0, 100)
            slider.setValue(default)
            toggle = LiquidDisplayToggle(False)
            slider.setEnabled(False)
            toggle.setEnabled(False)
            slider.setToolTip("This recording contains ellipsoid paths, no triangle mesh")
            grid.addWidget(QtWidgets.QLabel(title), row, 0)
            grid.addWidget(slider, row, 2)
            grid.addWidget(toggle, row, 3)
        self.voxels = QtWidgets.QLabel("Calibration from recorded run")
        self.voxels.setToolTip("Replay uses verified run calibration. Changing it would misrepresent recorded perturbations.")
        grid.addWidget(self.voxels, 6, 0, 1, 4)
        self.colormap = QtWidgets.QComboBox()
        self.colormap.addItems(COLORMAP_OPTIONS)
        self.colormap.setCurrentText("viridis")
        self.colormap.currentTextChanged.connect(self.apply)
        grid.addWidget(QtWidgets.QLabel("Colormap"), 7, 0)
        grid.addWidget(self.colormap, 7, 1, 1, 3)
        reset = QtWidgets.QPushButton("Use default colors")
        reset.clicked.connect(self.reset_colors)
        grid.addWidget(reset, 8, 0, 1, 4)
        self.panel.hide()
        self.expand = QtWidgets.QToolButton(self.host)
        self.expand.setFixedSize(30, 30)
        self.expand.setArrowType(QtCore.Qt.DownArrow)
        self.expand.setToolTip("Voxel & Display")
        self.expand.clicked.connect(self.toggle_panel)
        self.host.set_top_left_widgets(self.expand, self.panel)

        self.image_panel = QtWidgets.QFrame(self.host)
        self.image_panel.setObjectName("DatasetDisplayPanel")
        prepare_canvas_overlay(self.image_panel)
        self.image_panel.setFixedWidth(370)
        image_grid = QtWidgets.QGridLayout(self.image_panel)
        self.profile_label = QtWidgets.QLabel("Dataset display")
        image_grid.addWidget(self.profile_label, 0, 0, 1, 2)
        self.contrast_slider = DatasetContrastRangeSlider(self.image_panel)
        self.contrast_slider.valuesChanged.connect(self.set_contrast)
        self.gamma_slider = DatasetGammaSlider(self.image_panel)
        self.gamma_slider.valueChanged.connect(self.set_gamma)
        image_grid.addWidget(QtWidgets.QLabel("Contrast"), 1, 0)
        image_grid.addWidget(self.contrast_slider, 1, 1)
        image_grid.addWidget(QtWidgets.QLabel("Gamma"), 2, 0)
        image_grid.addWidget(self.gamma_slider, 2, 1)
        self.host.set_top_right_panel_widget(self.image_panel)
        self.buttons = []
        actions = [
            (CameraViewToolButton, "Force 3D rotate mode", self.rotate),
            (OverlayVisibilityButton, "Show or hide cell overlays", self.toggle_overlays),
            (DiagnosticModeToolButton, "Inspect recorded pixel residual", replay.inspect_residual),
            (NapariToolsButton, "Show napari tools", self.toggle_tools),
            (FullscreenToolButton, "Full screen replay", self.fullscreen),
            (NewViewerToolButton, "Open independent replay window", self.new_window),
        ]
        for cls, tip, action in actions:
            button = cls(self.host)
            button.setFixedSize(30, 30)
            button.setToolTip(tip)
            button.setAccessibleName(tip)
            button.clicked.connect(lambda checked=False, fn=action: fn())
            self.buttons.append(button)
        self.display_toggle = QtWidgets.QToolButton(self.host)
        self.display_toggle.setFixedSize(30, 30)
        self.display_toggle.setArrowType(QtCore.Qt.DownArrow)
        self.display_toggle.setToolTip("Show or hide dataset display controls")
        self.display_toggle.clicked.connect(self.toggle_image_panel)
        self.buttons[2].setEnabled(False)
        self.host.set_corner_widgets(*self.buttons, self.display_toggle)
        self.host.resized.connect(self.resize)
        self.resize()

    def new_window(self):
        from .hayes_replay import HayesReplayWindow
        window = HayesReplayWindow(parent=self.replay)
        self.children.append(window)
        window.show()
        if self.replay.trace:
            window.load_trace(self.replay.trace.path)

    def resize(self):
        self.panel.setMaximumWidth(max(200, min(550, self.host.width() - 20)))
        self.panel.adjustSize()
        self.host.position_top_left_widgets()

    def toggle_panel(self):
        self.panel.setVisible(self.panel.isHidden())
        self.expand.setArrowType(QtCore.Qt.UpArrow if not self.panel.isHidden() else QtCore.Qt.DownArrow)
        self.resize()

    def toggle_image_panel(self):
        self.image_panel.setVisible(self.image_panel.isHidden())
        self.display_toggle.setArrowType(QtCore.Qt.LeftArrow if self.image_panel.isHidden() else QtCore.Qt.DownArrow)

    def choose_color(self, kind, swatch):
        color = QtWidgets.QColorDialog.getColor(parent=self.host)
        if color.isValid():
            setattr(self, kind + "_color", color.name())
            swatch.setSwatchColor(color)
            self.apply()

    def reset_colors(self):
        self.shell_color = self.center_color = None
        for key, attribute, color in (("context", "edge_color", "#5b9dff"), ("tracked", "face_color", "#b79bff")):
            if key in self.replay.layers:
                setattr(self.replay.layers[key], attribute, color)
        # The next render restores semantic colors before applying appearance.
        self.replay.render_event()

    def rotate(self):
        self.replay.viewer.dims.ndisplay = 3
        for layer in self.replay.layers.values():
            if hasattr(layer, "mode"):
                layer.mode = "pan_zoom"

    def toggle_overlays(self):
        visible = not self.shell_on.isChecked()
        self.shell_on.setChecked(visible)
        self.centers_on.setChecked(visible)

    def toggle_tools(self):
        if not hasattr(self, "tools_window"):
            self.tools_window = QtWidgets.QDialog(self.replay)
            self.tools_window.setWindowTitle("Replay napari tools")
            layout = QtWidgets.QVBoxLayout(self.tools_window)
            for name in ("controls", "layers", "viewerButtons"):
                widget = getattr(self.replay.viewer_widget, name, None)
                if widget is not None:
                    layout.addWidget(widget)
            self.tools_window.resize(330, 600)
        self.tools_window.setVisible(self.tools_window.isHidden())

    def fullscreen(self):
        window = self.replay.window()
        window.showNormal() if window.isFullScreen() else window.showFullScreen()

    def set_gamma(self, value):
        self.gamma = value
        self.apply()

    def set_contrast(self, low, high):
        if high > low:
            self.contrast = (low, high)
            self.apply()

    def load_image(self, source, volume, scale):
        from ..editor.initial_state_tool import native_contrast_limits
        identity = str(Path(source).parent)
        if identity != self.source:
            self.source = identity
            profile = saved_profile(self.settings, source)
            pavac = any(word in str(source).lower() for word in ("pavak", "pavac"))
            gamma_profile = saved_profile(self.settings, source, pos0=True) if pavac else profile
            self.gamma = min(5., max(.05, float(gamma_profile.get("gamma", 1))))
            self.contrast = native_contrast_limits(volume)
            try:
                low, high = float(profile["contrast_low"]), float(profile["contrast_high"])
                if math.isfinite(low) and math.isfinite(high) and high > low:
                    self.contrast = (low, high)
            except (KeyError, TypeError, ValueError):
                pass
            self.colormap.setCurrentText(profile.get("colormap", "viridis"))
            self.profile_label.setText("Dataset display | Pos0 Gamma" if pavac and gamma_profile else "Dataset display")
        low, high = native_contrast_limits(volume)
        self.contrast_slider.setRange(min(low, self.contrast[0]), max(high, self.contrast[1]))
        self.contrast_slider.setValues(*self.contrast)
        self.gamma_slider.setValue(self.gamma)
        self.voxels.setText("x voxel %g   y voxel %g   z voxel %g" % tuple(scale[::-1]))
        self.apply()

    def apply(self, *args):
        raw = self.replay.layers.get('raw')
        if raw is not None:
            set_if_changed(raw, 'gamma', self.gamma)
            set_if_changed(raw, 'colormap', self.colormap.currentText())
            if self.contrast is not None:
                set_if_changed(raw, 'contrast_limits', self.contrast)
        self.apply_overlays()

    def apply_overlays(self, *args):
        """Appearance only: never rebuild geometry or reslice the TIFF per trial."""
        width = self.shell_width.value() / 100.
        ready = self.replay._requested_image_frame in (None, self.replay._image_frame)
        for key, layer in self.replay.layers.items():
            if key in ("previous", "proposed", "accepted", "context", "final_output", "gt_final", "gt_missing"):
                set_if_changed(layer, 'opacity', self.shell.value() / 100.)
                set_if_changed(layer, 'edge_width', width)
                visible = self.shell_on.isChecked() and len(layer.data) > 0
                final_only = self.replay.review is not None and self.replay.show_final_review.isChecked() and not self.replay.show_trial_overlay.isChecked()
                if key in ('proposed', 'accepted') and final_only:
                    visible = False
                if key in ('context', 'final_output', 'gt_final', 'gt_missing'):
                    visible = visible and ready
                    final = self.replay.review is not None and self.replay.show_final_review.isChecked()
                    if key != 'context':
                        visible = visible and (not final if key == 'final_output' else final)
                if key == 'context':
                    visible = visible and self.replay.show_input.isChecked()
                elif key in ('final_output', 'gt_final') or (key == 'accepted' and getattr(self.replay, '_event_is_final', False)):
                    visible = visible and self.replay.show_output.isChecked()
                elif key == 'previous':
                    visible = visible and self.replay.show_previous.isChecked()
                set_if_changed(layer, 'visible', visible)
                if self.shell_color and not self.replay.review:
                    from vispy.color import Color
                    set_if_changed(layer, 'edge_color', Color(self.shell_color).rgba)
            elif key in ("centers", "tracked"):
                set_if_changed(layer, 'size', self.centers.value())
                set_if_changed(layer, 'visible', self.centers_on.isChecked() and len(layer.data) > 0
                               and (ready or key != 'tracked')
                               and (key != 'tracked' or self.replay.show_output.isChecked())
                               and not (key == 'centers' and self.replay.review is not None and self.replay.show_final_review.isChecked() and not self.replay.show_trial_overlay.isChecked()))
                if self.center_color and not self.replay.review:
                    from vispy.color import Color
                    set_if_changed(layer, 'face_color', Color(self.center_color).rgba)
