"""Edit a planar section by applying the same affine map to one whole ellipsoid.

A section alone cannot determine a 3D shape. Our explicit constraint preserves
the hidden coordinate, including its extent and the center's hidden position.
The physical shape tensor stays positive definite, so every section remains
part of one ellipsoid rather than an independent collection of rings.
"""
from __future__ import annotations

import numpy as np
from itertools import permutations

from ..core.geometry import rotation_matrix_from_euler, rotation_matrix_to_euler

FIELDS = ('x', 'y', 'z', 'a', 'b', 'c', 'theta_x', 'theta_y', 'theta_z')


def section(cell, position, axis, scale_zyx):
    """Return physical ZYX section center, principal tips and shape tensor."""
    scale = np.asarray(scale_zyx, dtype=float)
    radii = np.asarray([cell.a, cell.b, cell.c]) * scale[::-1]
    rotation = rotation_matrix_from_euler(cell.theta_x, cell.theta_y, cell.theta_z)
    tensor = (rotation @ np.diag(radii ** 2) @ rotation.T)[::-1, ::-1]
    center = np.asarray([cell.z, cell.y, cell.x]) * scale
    q = np.linalg.inv(tensor)
    plane = [i for i in range(3) if i != axis]
    matrix = q[np.ix_(plane, plane)]
    d = position * scale[axis] - center[axis]
    linear = q[plane, axis] * d
    offset = -np.linalg.solve(matrix, linear)
    extent = 1 - q[axis, axis] * d*d - linear @ offset
    if extent <= 1e-8:
        return None
    values, vectors = np.linalg.eigh(matrix)
    # Long section axis first; signs are deterministic across redraws.
    for i in range(2):
        if vectors[np.argmax(abs(vectors[:, i])), i] < 0:
            vectors[:, i] *= -1
    anchor = center.copy()
    anchor[axis] = position * scale[axis]
    anchor[plane] += offset
    points = [anchor.copy()]
    for i in range(2):
        vector = np.zeros(3)
        vector[plane] = vectors[:, i] * np.sqrt(extent / values[i])
        points.extend((anchor - vector, anchor + vector))
    return np.asarray(points), tensor, center, plane


def context(editor):
    viewer = editor.napari_viewer
    if viewer is None or viewer.dims.ndisplay != 2:
        return None
    dims = viewer.dims
    start = dims.ndim - 3
    hidden = [i for i in dims.not_displayed if i >= start]
    if len(hidden) != 1:
        return None
    axis = hidden[0] - start
    return axis, float(dims.point[hidden[0]]) / editor._layer_scale()[axis]


def controls(editor):
    info = context(editor)
    if info is None or editor.selected_cell is None:
        return None
    result = section(editor.selected_cell, info[1], info[0], editor._layer_scale())
    return None if result is None else result[0] / np.asarray(editor._layer_scale())


def transformed_geometry(cell, tensor, center, anchor, plane, affine, translation, scale_zyx):
    """Map the full physical ellipsoid, then serialize to existing CSV fields."""
    matrix = np.eye(3)
    matrix[np.ix_(plane, plane)] = affine
    shift = np.zeros(3)
    shift[plane] = translation
    new_center = anchor + matrix @ (center - anchor) + shift
    new_tensor = (matrix @ tensor @ matrix.T)[::-1, ::-1]
    values, basis = np.linalg.eigh(new_tensor)
    scale = np.asarray(scale_zyx)
    original = rotation_matrix_from_euler(cell.theta_x, cell.theta_y, cell.theta_z)
    # Eigenvalue order is not an axis identity. In anisotropic stacks, sorting
    # would assign a short physical axis to local Z, where its raw radius may
    # be below the CSV minimum. Keep the closest valid original axis ordering.
    choices = [order for order in permutations(range(3))
               if np.all(np.sqrt(values[list(order)]) / scale[::-1] >= 1. - 1e-10)]
    if not choices:
        return None
    order = max(choices, key=lambda order: sum(abs(original[:, i] @ basis[:, j])
                                              for i, j in enumerate(order)))
    values, basis = values[list(order)], basis[:, list(order)]
    for i in range(3):
        if original[:, i] @ basis[:, i] < 0:
            basis[:, i] *= -1
    if np.linalg.det(basis) < 0:
        basis[:, -1] *= -1
    radii = np.sqrt(values) / scale[::-1]
    if not np.isfinite(radii).all():
        return None  # Existing CSV/editor lower bound; don't silently deform.
    return (*tuple((new_center / scale)[::-1]), *radii,
            *rotation_matrix_to_euler(basis))


def begin(controller, index, position, owner):
    e = controller.editor
    info = context(e)
    if info is None or e.selected_cell is None or not 0 <= index <= 4:
        return False
    result = section(e.selected_cell, info[1], info[0], e._layer_scale())
    if result is None:
        return False
    points, tensor, center, plane = result
    projected = controller.project_controls()
    # Invert the live canvas map, not an assumed XY camera orientation.
    physical_basis = np.column_stack((points[2, plane] - points[0, plane],
                                     points[4, plane] - points[0, plane]))
    screen_basis = np.column_stack((projected[2] - projected[0], projected[4] - projected[0]))
    if abs(np.linalg.det(screen_basis)) < 1e-8:
        return False
    e.set_interaction_mode('edit')
    e._start_control_drag(index, push_undo=False)
    from .handle_gesture import HandleGesture
    controller.state = dict(cell=e.selected_cell, index=index, owner=owner,
        layer=e.napari_viewer.layers['selected 3D center and XYZ handles'],
        start=np.asarray(position, dtype=float).copy(), base=tuple(getattr(e.selected_cell, f) for f in FIELDS),
        gesture=HandleGesture(), undo=False, changed=False, ever_changed=False,
        slice_context=info, tensor=tensor, center=center, anchor=points[0], plane=plane,
        points=points, axis_xy=projected[index] - projected[0],
        screen_to_plane=physical_basis @ np.linalg.inv(screen_basis))
    e._show_rotation_mode_feedback('Slice edit: center moves whole cell; along axis resizes; sideways rotates. All slices follow.', 5000)
    return True


def update(controller, position, forced=None):
    s, e = controller.state, controller.editor
    if context(e) != s['slice_context'] or e.selected_cell is not s['cell']:
        controller.finish(reason='slice_changed')
        return False
    delta = np.asarray(position, dtype=float)[:2] - s['start']
    if not np.isfinite(delta).all():
        return True
    if s['index'] == 0:
        if np.linalg.norm(delta) < 3:
            return True
        mode = 'move'
    else:
        mode = s['gesture'].update(delta, s['axis_xy'], forced=forced)
    if mode == 'pending':
        return True
    plane, points = s['plane'], s['points']
    affine, translation = np.eye(2), np.zeros(2)
    movement = s['screen_to_plane'] @ delta
    vector = points[s['index'], plane] - points[0, plane]
    if mode == 'move':
        translation = movement
    elif mode == 'rotate':
        tip = vector + movement
        if np.linalg.norm(tip) < .05 * np.linalg.norm(vector):
            return True
        angle = np.arctan2(np.linalg.det(np.stack((vector, tip))), vector @ tip)
        co, si = np.cos(angle), np.sin(angle)
        affine = np.asarray([[co, -si], [si, co]])
    else:
        unit = vector / np.linalg.norm(vector)
        factor = max(.1, 1 + movement @ vector / (vector @ vector))
        affine += (factor - 1) * np.outer(unit, unit)
    geometry = transformed_geometry(s['cell'], s['tensor'], s['center'], s['anchor'],
                                    plane, affine, translation, e._layer_scale())
    if geometry is None:
        return True
    if not s['undo']:
        e._push_geometry_undo()
        s['undo'] = True
    for f, value in zip(FIELDS, geometry):
        setattr(s['cell'], f, float(value))
    s['changed'] = not np.allclose(geometry, s['base'], atol=1e-10, rtol=0)
    s['ever_changed'] |= s['changed']
    e._refresh_cell_rotation_drag(finalize=False)
    if s['changed']:
        e._mark_initializer_dirty()
    return True
