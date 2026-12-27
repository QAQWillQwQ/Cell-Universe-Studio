"""Axis tip gestures shared by the real Qt canvas and napari event callbacks.

This controller changes only the selected cell. Geometry is always calculated
from the mouse-press snapshot, so pointer frequency cannot accumulate distortion.
"""
from __future__ import annotations

import numpy as np
from qtpy import QtCore, QtWidgets

from ..annotations.annotation_metadata import is_abnormal_spheroid
from ..core.geometry import rotation_matrix
from ..runtime.performance_diagnostics import measure_stage
from ..runtime.runtime_diagnostics import record_event
from .handle_gesture import HandleGesture, screen_drag_rotation
from . import slice_edit

_FIELDS = ('x', 'y', 'z', 'a', 'b', 'c', 'theta_x', 'theta_y', 'theta_z')


class AxisHandleDrag:
    def __init__(self, editor):
        self.editor = editor
        self.state = None

    def project_controls(self):
        """Project raw ZYX anchors with the actual rendered layer transform."""
        e = self.editor
        layer = e.napari_viewer.layers['selected 3D center and XYZ handles']
        return self.project_points(layer, layer.data)

    def project_points(self, layer, data):
        e = self.editor
        qt_viewer = e._napari_qt_viewer_widget()
        visual = qt_viewer.layer_to_visual[layer]
        transform = visual.node.get_transform(map_from='visual', map_to='canvas')
        data = np.asarray(data)
        if e.napari_viewer.dims.ndisplay == 2:
            displayed = np.asarray(e.napari_viewer.dims.displayed) - (e.napari_viewer.dims.ndim - 3)
            data = data[:, displayed]
        mapped = np.asarray(transform.map(data[:, ::-1]), dtype=float)
        if mapped.shape[1] > 3:
            mapped = mapped[:, :3] / mapped[:, 3:4]
        if not np.isfinite(mapped[:, :2]).all():
            raise ValueError('Axis controls are outside the camera projection')
        return mapped[:, :2]

    def select_slice_cell(self, position):
        """Pick editable section outlines, not projected off-slice 3D centers."""
        e = self.editor
        info = slice_edit.context(e)
        if info is None or not e.ellipsoid_visibility_button.isChecked():
            return False
        from ..core.geometry import make_cell_slice_contour
        # The image and contours share the same spatial scale. The section
        # Shapes visual is the authoritative map into logical canvas pixels.
        layers = e.napari_viewer.layers
        if 'ellipsoid slice outlines' not in layers:
            return False
        layer = layers['ellipsoid slice outlines']
        best = (10., None)
        for i, cell in enumerate(e.cells):
            path = make_cell_slice_contour(cell, info[1], axis=info[0], layer_scale_zyx=e._layer_scale())
            if path is None:
                continue
            try:
                points = self.project_points(layer, path)
            except (AttributeError, KeyError, RuntimeError, ValueError):
                return False
            a, vectors = points[:-1], np.diff(points, axis=0)
            t = np.clip(np.sum((position - a) * vectors, axis=1) /
                        np.maximum(np.sum(vectors*vectors, axis=1), 1e-12), 0, 1)
            distance = np.min(np.linalg.norm(a + t[:, None]*vectors - position, axis=1))
            # Also allow an explicit click near the geometric section center.
            distance = min(distance, np.linalg.norm(points[:-1].mean(axis=0) - position))
            if distance < best[0]:
                best = (distance, i)
        if best[1] is None:
            return False
        e.set_interaction_mode('edit')
        e._select_existing_cell(best[1])
        return True

    def pick(self, position):
        """Return (projection available, hit), including the center at index 0.

        A projected miss must stay a miss, not fall through to depth picking.
        Qt and Vispy positions are logical canvas pixels, including on Retina.
        """
        layers = self.editor.napari_viewer.layers
        name = 'selected 3D center and XYZ handles'
        if name not in layers or not layers[name].visible:
            return True, None
        try:
            position = np.asarray(position, dtype=float).reshape(-1)[:2]
            if position.shape != (2,) or not np.isfinite(position).all():
                return False, None
            points = self.project_controls()
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return False, None
        if not len(points):
            return True, None
        distances = np.linalg.norm(points - position, axis=1)
        if self.editor.napari_viewer.dims.ndisplay == 2:
            index = int(np.argmin(distances))
            return True, index if distances[index] <= 12 else None
        layer = layers[name]
        visible = np.asarray(layer.size) > .01
        colors = np.asarray(layer.face_color)
        if colors.ndim == 2 and len(colors) == len(points):
            painted = colors[:, 3] > 0
            # The question mark is drawn on a separate layer at the center.
            if is_abnormal_spheroid(self.editor.selected_cell):
                painted[0] = True
            visible = visible & painted
        if not self.editor._cell_centers_visible():
            visible[0] = False
        distances = np.where(visible, distances, np.inf)
        minimum = float(np.min(distances))
        if minimum > 12:
            return True, None
        # A subpixel projection tie belongs to the center, then a stable tip.
        index = int(np.flatnonzero(distances <= minimum + 1e-6)[0])
        return True, index

    def hit(self, position):
        _available, index = self.pick(position)
        if index == 0 and self.editor.napari_viewer.dims.ndisplay == 3:
            return None  # The native center mover uses this same pick result.
        return index

    def begin(self, index, position, *, owner='qt'):
        if not getattr(self.editor, "_algorithm_edit_allowed", lambda: True)():
            return False
        e = self.editor
        cell = e.selected_cell
        if (self.state is None and cell is not None and e.napari_viewer is not None
                and e.napari_viewer.dims.ndisplay == 2):
            return slice_edit.begin(self, index, position, owner)
        if (self.state is not None or cell is None or not 1 <= index <= 6 or e.napari_viewer is None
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
        self.state = dict(cell=cell, index=index, owner=owner,
            layer=e.napari_viewer.layers['selected 3D center and XYZ handles'],
            start=np.asarray(position, dtype=float).copy(),
            axis_xy=axis_xy, vector=vector, right=right, up=up,
            pixels_per_physical=max(float(pixels_per_physical), 1e-6),
            base=tuple(getattr(cell, field) for field in _FIELDS), matrix=rotation_matrix(cell).astype(float),
            gesture=HandleGesture(), undo=False, changed=False, ever_changed=False, hint=False)
        record_event('axis_drag_begin', owner=owner, handle=index,
                     frame_index=e.current_volume_index)
        return True

    def update(self, position, *, forced=None):
        with measure_stage(self.editor, 'axis_drag_update'):
            return self._update(position, forced=forced)

    def _update(self, position, *, forced=None):
        if not getattr(self.editor, "_algorithm_edit_allowed", lambda: True)():
            return False
        s, e = self.state, self.editor
        if s is None:
            return False
        if 'slice_context' in s:
            return slice_edit.update(self, position, forced)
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
        if mode == 'rotate' and (np.linalg.norm(s['axis_xy']) < 3
                                or np.linalg.norm(s['axis_xy'] + delta) < 3):
            # Close to the projected center the pointer has no stable angle.
            # Keep the last accepted orientation instead of snapping to the
            # press orientation or inventing an out-of-plane rotation.
            e._refresh_control_layer_data(np.asarray(e._selected_control_points()[0], dtype=np.float32))
            return True
        if not s['undo']:
            e._push_geometry_undo()
            s['undo'] = True
        cell = s['cell']
        for field, value in zip(_FIELDS, s['base']):
            setattr(cell, field, value)
        if mode == 'rotate':
            change = screen_drag_rotation(s['vector'], delta, s['right'], s['up'],
                                          s['pixels_per_physical'], projected_axis_xy=s['axis_xy'])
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
            record_event('axis_drag_intent', owner=s['owner'], handle=s['index'], mode=mode,
                         rotation_plane='camera' if mode == 'rotate' else None,
                         camera_normal=np.cross(s['right'], s['up']).tolist() if mode == 'rotate' else None)
            e._show_rotation_mode_feedback('Rotate in screen plane · shape locked' if mode == 'rotate' else 'Resize selected axis', 1500)
        # Geometry follows every pointer sample; only presentation is coalesced.
        # This also preserves the last position when release beats the timer.
        e._queue_rotation_drag_refresh()
        if s['changed']:
            s['ever_changed'] = True
            e._mark_initializer_dirty()
        return True

    @staticmethod
    def _clear_native_drag(layer):
        """Stop suspended movers on our internal handle layer, outside dispatch.

        Napari advances stored drag generators even on an ordinary hover. A
        missed release therefore must remove both the generator and its saved
        event, not just reset Studio's selected handle. Other layers are untouched.
        """
        generators = getattr(layer, '_mouse_drag_gen', {})
        persisted = getattr(layer, '_persisted_mouse_event', {})
        pending = tuple(generators.values())
        generators.clear()
        for gen in pending:
            persisted.pop(gen, None)
            gen.close()
        for field, value in (('_drag_start', None), ('_drag_box', None),
                             ('_drag_normal', None), ('_drag_up', None),
                             ('_is_selecting', False)):
            if hasattr(layer, field):
                setattr(layer, field, value)
        layer._set_highlight(force=True)
        return len(pending)

    def finish(self, *, cancel=False, native_dispatch=False, reason='release'):
        with measure_stage(self.editor, 'axis_drag_release'):
            return self._finish(cancel=cancel, native_dispatch=native_dispatch, reason=reason)

    def _finish(self, *, cancel=False, native_dispatch=False, reason='release'):
        s, e = self.state, self.editor
        if s is None:
            return
        e._rotation_drag_refresh_timer.stop()
        e._rotation_drag_refresh_pending = False
        self.state = None  # Clear before calling editor cleanup (which calls us).
        # During a normal native release, Napari owns removal of the generator
        # currently executing. Removing it here would make its dispatcher fail
        # with KeyError. Cancellation/lost releases happen outside that dispatch.
        cleared = 0 if native_dispatch else self._clear_native_drag(s['layer'])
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
        record_event('axis_drag_end', owner=s['owner'], handle=s['index'],
                     mode=s['gesture'].mode, reason=reason, cancelled=cancel,
                     changed=s['changed'], native_generators_cleared=cleared)

    def observe_event(self, watched, event):
        """Handle interruption before modal dialogs or another widget take input."""
        center_layer = self._native_center_drag_layer()
        if self.state is None and center_layer is None:
            return
        layer = self.state['layer'] if self.state is not None else center_layer
        owner = self.state['owner'] if self.state is not None else 'napari'
        canvas = getattr(self.editor, '_napari_rotation_canvas', None)
        kind = event.type()
        reason = None
        if (kind == QtCore.QEvent.MouseMove
                and not event.buttons() & QtCore.Qt.LeftButton):
            reason = 'button_not_down'
        elif (kind == QtCore.QEvent.MouseButtonRelease
              and event.button() == QtCore.Qt.LeftButton and watched is not canvas):
            # The position is relative to another widget, so keep the last
            # accepted geometry instead of treating it as a canvas coordinate.
            reason = 'release_outside_canvas'
        elif (kind == QtCore.QEvent.MouseButtonRelease
              and event.button() == QtCore.Qt.LeftButton
              and owner == 'napari'
              and self.editor.napari_viewer.layers.selection.active is not layer):
            reason = 'active_layer_changed'
        elif kind == QtCore.QEvent.ApplicationDeactivate:
            reason = 'application_deactivated'
        elif canvas is not None and (
                (watched is canvas and kind in (QtCore.QEvent.FocusOut, QtCore.QEvent.Hide))
                or (watched is canvas.window() and kind in
                    (QtCore.QEvent.WindowDeactivate, QtCore.QEvent.Hide))):
            reason = 'canvas_interrupted'
        elif QtWidgets.QApplication.activeModalWidget() is not None:
            reason = 'modal_dialog'
        if reason is not None:
            if self.state is not None:
                self.finish(reason=reason)
            else:
                self._finish_native_center_drag(center_layer, reason)

    def _native_center_drag_layer(self):
        """Return only a suspended native center gesture, never an axis edit."""
        e = self.editor
        if self.state is not None or getattr(e, '_dragging_control_point', None) != 0:
            return None
        layer = getattr(e, '_control_drag_layer', None)
        return layer if layer is not None and getattr(layer, '_mouse_drag_gen', None) else None

    def _finish_native_center_drag(self, layer, reason):
        # Close outside Napari's generator iteration. The center generator's
        # finally block accepts its last sample and clears deferred repaint;
        # the old native mover must never consume a subsequent hover sample.
        cleared = self._clear_native_drag(layer)
        record_event('center_drag_interrupted', reason=reason,
                     frame_index=self.editor.current_volume_index,
                     cell_index=self.editor.selected_index,
                     native_generators_cleared=cleared)

    def native_hover(self, layer, event):
        # Napari runs hover callbacks before iterating its drag generators.
        # This also protects the native fallback when there is no Qt filter.
        if (self.state is not None and self.state['owner'] == 'napari'
                and self.state['layer'] is layer and not event.is_dragging):
            self.finish(reason='native_button_not_down')
        elif (not event.is_dragging and self._native_center_drag_layer() is layer
              and self.editor.napari_viewer.layers.selection.active is layer):
            self._finish_native_center_drag(layer, 'native_button_not_down')
        if not event.is_dragging and self.editor.napari_viewer.dims.ndisplay == 3:
            # Run before native highlight so a depth hit cannot draw a hover
            # ring on a different control than the one a press will select.
            layer._value = self.editor._control_point_hit_index(event)

    @staticmethod
    def forced_mode(modifiers):
        # Qt flags and Vispy string modifiers use different representations.
        if isinstance(modifiers, (list, tuple, set)):
            return 'rotate' if 'Alt' in modifiers else 'resize' if 'Shift' in modifiers else None
        return ('rotate' if modifiers & QtCore.Qt.AltModifier else
                'resize' if modifiers & QtCore.Qt.ShiftModifier else None)

    def canvas_event(self, watched, event):
        if not getattr(self.editor, "_algorithm_edit_allowed", lambda: True)():
            return False
        e = self.editor
        if watched is not getattr(e, '_napari_rotation_canvas', None):
            return False
        kind = event.type()
        if self.state is not None:
            if self.state['owner'] == 'napari':
                # This press passed through Qt and started native Points.select.
                # Its moves AND release must follow that same route, otherwise
                # the native mover survives release and drags a tip on hover.
                return False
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
                or e._cell_rotation_mode
                or e.napari_viewer is None):
            return False
        position = e._qt_mouse_event_position(event)
        index = self.hit(position) if e._selected_shell_visible() else None
        if index is not None and self.begin(index, position):
            event.accept()
            return True
        if e.napari_viewer.dims.ndisplay == 2 and self.select_slice_cell(position):
            event.accept()
            return True
        return False
