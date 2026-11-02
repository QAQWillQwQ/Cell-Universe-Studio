"""Read-only CSV versions: never merge node IDs or write source files."""
from pathlib import Path
from copy import deepcopy
import colorsys

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from ..core.geometry import make_cell_rings
from ..core.contour_tubes import tube_mesh


class ComparisonSources:
    def __init__(self):
        self.sources = {}
        self.hidden_frames = set()
        self.colors = {}

    def add_batch(self, paths, parser):
        pending = {}
        for path in paths:
            path = Path(path).expanduser().resolve(strict=False)
            if path not in self.sources and path not in pending:
                pending[path] = deepcopy(parser(path))
        self.sources.update(pending)  # Parse the entire batch before mutation.
        for path in pending:
            if path not in self.colors:
                self.colors[path] = colorsys.hsv_to_rgb((0.53 + len(self.colors) * 0.381966) % 1, 0.85, 1)

    def color(self, path):
        return self.colors[path]

    def remove(self, path):
        self.sources.pop(path, None)
        self.hidden_frames = {key for key in self.hidden_frames if key[0] != path}

    def cells(self, path, index):
        if (path, index) in self.hidden_frames:
            return []
        return [cell for frame, cell in self.sources[path] if frame == index]


class GTComparisonWindow(QtWidgets.QDialog):
    def __init__(self, editor):
        super().__init__(editor)
        from ..editor.synced_review import _create_viewer
        self.editor = editor
        self.paths = tuple(editor.volume_paths)
        self.model = ComparisonSources()
        self.setWindowTitle('GT CSV comparison - read only')
        self.resize(1200, 800)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(
            'Compare CSV versions on the same TIFF. Colors identify files, not families. '
            'Editor and unsaved edits stay unchanged.'))
        controls = QtWidgets.QHBoxLayout()
        for text, callback in (('Import CSV versions...', self.choose_files),
                               ('Show selected', lambda: self.set_selected_visible(True)),
                               ('Hide selected', lambda: self.set_selected_visible(False)),
                               ('Remove selected from view', self.remove_selected)):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(callback)
            controls.addWidget(button)
        controls.addWidget(QtWidgets.QLabel('TIFF frame:'))
        self.frame = QtWidgets.QComboBox()
        from ..editor.initial_state_tool import _frame_number_from_path
        for index, path in enumerate(self.paths):
            self.frame.addItem(str(_frame_number_from_path(path, index)), index)
        self.frame.setCurrentIndex(editor.current_volume_index)
        self.frame.currentIndexChanged.connect(self.render)
        controls.addWidget(self.frame)
        close = QtWidgets.QPushButton('Return to editor')
        close.clicked.connect(self.close)
        controls.addWidget(close)
        layout.addLayout(controls)
        split = QtWidgets.QSplitter()
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(['CSV file / TIFF frame', 'Objects'])
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.tree.setMinimumWidth(340)
        self.tree.itemChanged.connect(self.visibility_changed)
        split.addWidget(self.tree)
        self.viewer, self.widget = _create_viewer()
        split.addWidget(self.widget)
        split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)
        self.status = QtWidgets.QLabel('Remove only unloads this view. Local CSV files are never deleted or changed.')
        layout.addWidget(self.status)
        self._image_index = None
        width_slider = getattr(editor, 'ellipsoid_line_width_slider', None)
        if width_slider is not None:
            width_slider.valueChanged.connect(self._apply_line_width)

    def import_files(self, paths):
        from ..editor.initial_state_tool import result_cells_from_csv_for_sequence
        self.editor._store_sequence_editable_cells()
        def parse(path):
            if path in self.editor._gallery_csv_sources:
                return [(index, cell) for index, cells in self.editor._sequence_editable_cells_by_index.items()
                        for cell in cells if self.editor._gallery_row_sources.get(cell.source_csv_row, (None,))[0] == path]
            return result_cells_from_csv_for_sequence(path, self.paths, self.editor.z_display_scale())
        self.model.add_batch(paths, parse)
        self.rebuild_tree()
        self.render()

    def choose_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, 'Compare GT CSV versions',
            self.editor.output_dir.text(), 'CSV files (*.csv)')
        if paths:
            try:
                self.import_files(paths)
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, 'Cannot compare CSV', str(exc))

    def rebuild_tree(self):
        from ..editor.initial_state_tool import _frame_number_from_path
        self.tree.blockSignals(True)
        self.tree.clear()
        for path, observations in self.model.sources.items():
            parent = QtWidgets.QTreeWidgetItem(self.tree, [path.name, str(len(observations))])
            parent.setToolTip(0, str(path))
            parent.setData(0, QtCore.Qt.UserRole, (path, None))
            parent.setForeground(0, QtGui.QColor.fromRgbF(*self.model.color(path)))
            parent.setFlags(parent.flags() | QtCore.Qt.ItemIsAutoTristate | QtCore.Qt.ItemIsUserCheckable)
            for index in sorted({i for i, _ in observations}):
                count = sum(i == index for i, _ in observations)
                item = QtWidgets.QTreeWidgetItem(parent, [f'Frame {_frame_number_from_path(self.paths[index], index)}', str(count)])
                item.setData(0, QtCore.Qt.UserRole, (path, index))
                item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                item.setCheckState(0, QtCore.Qt.Unchecked if (path, index) in self.model.hidden_frames else QtCore.Qt.Checked)
            parent.setExpanded(True)
        self.tree.blockSignals(False)

    def visibility_changed(self, item, column):
        path, index = item.data(0, QtCore.Qt.UserRole)
        if index is not None:
            if item.checkState(0) == QtCore.Qt.Checked:
                self.model.hidden_frames.discard((path, index))
            else:
                self.model.hidden_frames.add((path, index))
        self.render()

    def set_selected_visible(self, visible):
        for item in self.tree.selectedItems():
            item.setCheckState(0, QtCore.Qt.Checked if visible else QtCore.Qt.Unchecked)

    def remove_selected(self):
        for item in self.tree.selectedItems():
            path, index = item.data(0, QtCore.Qt.UserRole)
            if index is None:
                self.model.remove(path)
            elif path in self.model.sources:
                self.model.sources[path] = [(i, c) for i, c in self.model.sources[path] if i != index]
        self.rebuild_tree()
        self.render()

    def render(self, *_):
        from ..editor.initial_state_tool import read_volume
        index = self.frame.currentIndex()
        if index < 0:
            return
        scale = self.editor._layer_scale()
        try:
            if self._image_index != index:
                volume = self.editor.volume if index == self.editor.current_volume_index else read_volume(self.paths[index])
                if 'TIFF' in self.viewer.layers:
                    self.viewer.layers['TIFF'].data = volume
                else:
                    image = self.viewer.add_image(volume, name='TIFF', scale=scale, rendering='mip', colormap='viridis')
                    main_viewer = self.editor.napari_viewer
                    if main_viewer is not None:
                        reference = next((layer for layer in main_viewer.layers
                                          if hasattr(layer, 'contrast_limits') and hasattr(layer, 'colormap')), None)
                        if reference is not None:
                            image.contrast_limits = reference.contrast_limits
                            image.gamma = reference.gamma
                            image.colormap = reference.colormap
                        self.viewer.camera.angles = main_viewer.camera.angles
                self._image_index = index
            for layer in list(self.viewer.layers):
                if layer.name != 'TIFF':
                    self.viewer.layers.remove(layer)
            self.viewer.layers['TIFF'].visible = True
            for path in self.model.sources:
                cells = self.model.cells(path, index)
                if not cells:
                    continue
                color = np.asarray(self.model.color(path), dtype=np.float32)
                centers = self.viewer.add_points(np.asarray([(c.z, c.y, c.x) for c in cells]),
                    name=path.name + ' centers', scale=scale, size=8, face_color=color)
                centers.editable = False
                rings = [ring for cell in cells for ring in make_cell_rings(cell, segments=32,
                    rings_per_axis=1, radius_scale=1.0, layer_scale_zyx=scale)]
                if rings:
                    rgba = np.r_[color, 1.0]
                    points, offsets, faces, colors = tube_mesh(
                        rings, [rgba] * len(rings), scale_zyx=scale)
                    # Use the editor's global width; compensate voxel anisotropy
                    # before napari applies the layer scale to the round tubes.
                    width_getter = getattr(self.editor, '_ellipsoid_line_width_value', None)
                    width = float(width_getter()) if callable(width_getter) else 0.16
                    diameter = width * min(float(value) for value in scale[1:])
                    if len(faces):
                        layer = self.viewer.add_surface(
                            (points + offsets * (diameter / 2), faces),
                            name=path.name + ' shells', scale=scale,
                            vertex_colors=colors, opacity=0.65, shading='none',
                            blending='translucent_no_depth')
                        layer._studio_contour_geometry = (points, offsets, faces, colors)
            self.status.setText('Read only comparison. Remove never deletes or changes local CSV files.')
        except Exception as exc:
            for layer in self.viewer.layers:
                layer.visible = False  # Never show the previous frame as the requested frame.
            self.status.setText(f'Cannot display frame: {exc}')
            self.editor._log_napari_error('gt_comparison', str(exc))

    def _apply_line_width(self, *_args):
        width = self.editor._ellipsoid_line_width_value()
        for layer in self.viewer.layers:
            geometry = getattr(layer, '_studio_contour_geometry', None)
            if geometry is not None:
                points, offsets, faces, _colors = geometry
                radius = width * min(tuple(layer.scale)[-2:]) / 2
                layer.data = (points + offsets * radius, faces)

    def closeEvent(self, event):
        self.viewer._layer_slicer.shutdown()
        self.viewer.layers.clear()
        self.widget.close()
        self.editor._gt_comparison_window = None
        super().closeEvent(event)
