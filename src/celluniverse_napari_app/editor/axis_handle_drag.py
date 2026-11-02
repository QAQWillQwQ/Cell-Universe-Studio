"""Axis tip gestures shared by the real Qt canvas and napari event callbacks.

This controller changes only the selected cell. Geometry is always calculated
from the mouse-press snapshot, so pointer frequency cannot accumulate distortion.
"""
from __future__ import annotations

import numpy as np
from qtpy import QtCore

from ..core.geometry import rotation_matrix
from .handle_gesture import HandleGesture, screen_drag_rotation

_FIELDS = ('x', 'y', 'z', 'a', 'b', 'c', 'theta_x', 'theta_y', 'theta_z')


class AxisHandleDrag:
    def __init__(self, editor):
        self.editor = editor
        self.state = None

    def project_controls(self):
        """Project raw ZYX anchors with the actual rendered layer transform."""
        e = self.editor
        layer = e.napari_viewer.layers['selected 3D center and XYZ handles']
        qt_viewer = e._napari_qt_viewer_widget()
        visual = qt_viewer.layer_to_visual[layer]
        transform = visual.node.get_transform(map_from='visual', map_to='canvas')
        mapped = np.asarray(transform.map(np.asarray(layer.data)[:, ::-1]), dtype=float)
        if mapped.shape[1] > 3:
            mapped = mapped[:, :3] / mapped[:, 3:4]
        if not np.isfinite(mapped[:, :2]).all():
            raise ValueError('Axis controls are outside the camera projection')
        return mapped[:, :2]

    def hit(self, position):
        try:
            points = self.project_controls()
        except (AttributeError, KeyError, RuntimeError, ValueError):
            return None
        distances = np.linalg.norm(points[1:7] - position, axis=1)
        index = int(np.argmin(distances)) + 1
        if np.linalg.norm(points[0] - position) <= distances[index - 1]:
            return None  # A projected axis tip must not steal a center drag.
        # Logical pixels, matching Qt/Vispy canvas coordinates on Retina too.
        return index if distances[index - 1] <= 12 else None

    def begin(self, index, position):
        e = self.editor
        cell = e.selected_cell
        if (cell is None or not 1 <= index <= 6 or e.napari_viewer is None
                or e.napari_viewer.dims.ndisplay != 3 or e._cell_rotation_mode):
            return False
        axes = e._camera_rotation_axes()
        if axes is None:
            return False
        e.set_interaction_mode('edit')
        e._select_control_point(index)
        e._start_control_drag(index, push_undo=False)
        raw = np.asarray(e._selected_control_points()[0], dtype=float)
        scale = np.asarray(e._layer_scale(), dtype=float)
        right, up = axes
        world_xyz = raw[:, ::-1] * scale[::-1]
        try:
            projected = self.project_controls()
            axis_xy = projected[index] - projected[0]
        except (AttributeError, KeyError, RuntimeError, ValueError):
            # ViewerModel has no canvas. Its camera still defines the projected
            # axis for headless integrations; desktop uses the transform above.
            delta = world_xyz[index] - world_xyz[0]
            axis_xy = np.asarray([delta @ right, -delta @ up]) * e.napari_viewer.camera.zoom
        vector = world_xyz[index] - world_xyz[0]
        projected_length = np.hypot(vector @ right, vector @ up)
        pixels_per_physical = (np.linalg.norm(axis_xy) / projected_length
                               if projected_length > 1e-8 else e.napari_viewer.camera.zoom)
        self.state = dict(cell=cell, index=index, start=np.asarray(position, dtype=float).copy(),
            axis_xy=axis_xy, vector=vector, right=right, up=up,
            pixels_per_physical=max(float(pixels_per_physical), 1e-6),
            base=tuple(getattr(cell, field) for field in _FIELDS), matrix=rotation_matrix(cell).astype(float),
            gesture=HandleGesture(), undo=False, changed=False, ever_changed=False, hint=False)
        return True

    def update(self, position, *, forced=None):
        s, e = self.state, self.editor
        if s is None:
            return False
        if e.selected_cell is not s['cell']:
            self.finish()
            return False
        delta = np.asarray(position, dtype=float)[:2] - s['start']
        previous = s['gesture'].mode
        mode = s['gesture'].update(delta, s['axis_xy'], forced=forced)
        if mode == 'pending':
            if np.linalg.norm(delta) >= s['gesture'].deadzone and not s['hint']:
                e._show_rotation_mode_feedback('Drag along axis to resize, sideways to rotate. Shift: resize · Alt: rotate', 3000)
                s['hint'] = True
            e._refresh_control_layer_data(np.asarray(e._selected_control_points()[0], dtype=np.float32))
            return True
        if not s['undo']:
            e._push_geometry_undo()
            s['undo'] = True
        cell = s['cell']
        for field, value in zip(_FIELDS, s['base']):
            setattr(cell, field, value)
        if mode == 'rotate':
            change = screen_drag_rotation(s['vector'], delta, s['right'], s['up'], s['pixels_per_physical'])
            cell.theta_x, cell.theta_y, cell.theta_z = e._rotation_matrix_to_euler(change @ s['matrix'])
        else:
            # Axial screen displacement only. Orthogonal pointer noise never
            # moves the center, changes another radius or turns the ellipsoid.
            axis_length = float(np.linalg.norm(s['axis_xy']))
            if axis_length >= 3:
                factor = 1 + float(delta @ s['axis_xy']) / (axis_length * axis_length)
            else:
                # Explicit Shift resize when viewed end-on: upward grows.
                factor = 1 - float(delta[1]) / 100
            field = ('a', 'b', 'c')[(s['index'] - 1) // 2]
            setattr(cell, field, max(1., s['base'][_FIELDS.index(field)] * factor))
        s['changed'] = tuple(getattr(cell, field) for field in _FIELDS) != s['base']
        if previous != mode:
            e._show_rotation_mode_feedback('Rotate ellipsoid · shape locked' if mode == 'rotate' else 'Resize selected axis', 1500)
        e._refresh_cell_rotation_drag(finalize=False)
        if s['changed']:
            s['ever_changed'] = True
            e._mark_initializer_dirty()
        return True

    def finish(self, *, cancel=False):
        s, e = self.state, self.editor
        if s is None:
            return
        self.state = None  # Clear before calling editor cleanup (which calls us).
        if cancel:
            for field, value in zip(_FIELDS, s['base']):
                setattr(s['cell'], field, value)
        if e.selected_cell is s['cell']:
            e._refresh_cell_rotation_drag(finalize=True)
        if s['ever_changed']:
            e._mark_initializer_dirty(immediate=True)
        if cancel or not s['changed']:
            stack = e._lineage_repair_undo_stack if e._editing_annotations() else e._working_undo_stack
            if s['undo'] and stack:
                stack.pop()
        e._stop_control_drag()
        e._hide_rotation_mode_feedback()

    @staticmethod
    def forced_mode(modifiers):
        # Qt flags and Vispy string modifiers use different representations.
        if isinstance(modifiers, (list, tuple, set)):
            return 'rotate' if 'Alt' in modifiers else 'resize' if 'Shift' in modifiers else None
        return ('rotate' if modifiers & QtCore.Qt.AltModifier else
                'resize' if modifiers & QtCore.Qt.ShiftModifier else None)

    def canvas_event(self, watched, event):
        e = self.editor
        if watched is not getattr(e, '_napari_rotation_canvas', None):
            return False
        kind = event.type()
        if self.state is not None:
            if kind == QtCore.QEvent.MouseMove:
                self.update(e._qt_mouse_event_position(event), forced=self.forced_mode(event.modifiers()))
            elif kind == QtCore.QEvent.MouseButtonRelease and event.button() == QtCore.Qt.LeftButton:
                self.update(e._qt_mouse_event_position(event), forced=self.forced_mode(event.modifiers()))
                self.finish()
            elif kind in (QtCore.QEvent.FocusOut, QtCore.QEvent.Hide):
                self.finish()
            else:
                return False
            event.accept()
            return True
        if (kind != QtCore.QEvent.MouseButtonPress or event.button() != QtCore.Qt.LeftButton
                or not e._selected_shell_visible() or e._cell_rotation_mode
                or e.napari_viewer is None or e.napari_viewer.dims.ndisplay != 3):
            return False
        position = e._qt_mouse_event_position(event)
        index = self.hit(position)
        if index is not None and self.begin(index, position):
            event.accept()
            return True
        return False
