"""Axis rotation follows the pointer in the current camera plane."""
from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest

from celluniverse_napari_app.editor.handle_gesture import screen_drag_rotation
from celluniverse_napari_app.core.geometry import rotation_matrix
import test_axis_handle_drag as _fixtures


def camera_basis(normal, right_hint, roll=0.):
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    right = np.asarray(right_hint, dtype=float)
    right -= normal * np.dot(right, normal)
    right /= np.linalg.norm(right)
    up = np.cross(normal, right)
    angle = math.radians(roll)
    return (right * math.cos(angle) + up * math.sin(angle),
            up * math.cos(angle) - right * math.sin(angle), normal)


CAMERAS = [
    camera_basis([0, 0, 1], [1, 0, 0]),
    camera_basis([1, 0, 0], [0, 1, 0]),
    camera_basis([2, -1, 3], [1, 1, 0]),
    camera_basis([2, -1, 3], [1, 1, 0], roll=67),
]
CAMERA_NAMES = ['top_z', 'side_x', 'oblique', 'rolled_oblique']


def turn_xy(vector, degrees):
    a = math.radians(degrees)
    return np.asarray([[math.cos(a), -math.sin(a)],
                       [math.sin(a), math.cos(a)]]) @ vector


def projected(vector, right, up, scale=1.):
    return np.asarray([vector @ right, -vector @ up]) * scale


@pytest.mark.parametrize('basis', CAMERAS, ids=CAMERA_NAMES)
def test_rotation_follows_long_mouse_arcs_without_tilting_out_of_camera_plane(basis):
    right, up, normal = basis
    for sign in (1., -1.):
        start = sign * (7 * right + 3 * up + 5 * normal)
        start_xy = projected(start, right, up, 8)
        for degrees in (30, 90, 150, 225, 315, 360, 405):
            target_xy = turn_xy(start_xy, degrees)
            matrix = screen_drag_rotation(start, target_xy - start_xy, right, up, 8)
            np.testing.assert_allclose(matrix @ normal, normal, atol=1e-10,
                                       err_msg=f'Camera normal moved at {degrees} degrees')
            np.testing.assert_allclose(projected(matrix @ start, right, up, 8), target_xy, atol=1e-9)
            np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-10)
            assert np.linalg.det(matrix) == pytest.approx(1., abs=1e-10)


@pytest.mark.parametrize('basis', CAMERAS, ids=CAMERA_NAMES)
def test_radial_mouse_motion_in_rotation_mode_does_not_change_orientation_or_depth(basis):
    right, up, normal = basis
    start = right * 4 + up * 2 + normal * 6
    start_xy = projected(start, right, up, 10)
    for amount in (.2, 5., 100.):
        matrix = screen_drag_rotation(start, start_xy * amount, right, up, 10)
        np.testing.assert_allclose(matrix, np.eye(3), atol=1e-10)


def test_rotation_near_projected_center_is_finite_and_zero_motion_is_identity():
    for start in ([0., 0., 8.], [1e-10, 0., 8.], [4., 0., 3.]):
        np.testing.assert_allclose(screen_drag_rotation(start, [0., 0.], [1, 0, 0], [0, 1, 0], 5),
                                   np.eye(3), atol=1e-10)
        matrix = screen_drag_rotation(start, [-20., 0.], [1, 0, 0], [0, 1, 0], 5)
        assert np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-10)


@pytest.fixture
def drag():
    _fixtures.AxisHandleDragTests.setUpClass()
    case = _fixtures.AxisHandleDragTests()
    case.setUp()
    try:
        yield case
    finally:
        case.tearDown()


@pytest.mark.parametrize('basis', CAMERAS, ids=CAMERA_NAMES)
def test_editor_all_six_tips_follow_mouse_in_camera_plane_and_keep_shape(drag, basis):
    e = drag.editor
    right, up, normal = basis
    e._camera_rotation_axes = lambda: (right, up)

    def screen_points():
        raw = np.asarray(e._selected_control_points()[0])
        physical = raw[:, ::-1] * np.asarray(e._layer_scale())[::-1]
        return np.column_stack(((physical - physical[0]) @ right,
                                -(physical - physical[0]) @ up)) * 5 + [250., 250.]

    with patch.object(e._axis_handle_drag, 'project_controls', side_effect=screen_points):
        for index in range(1, 7):
            before = drag.state()
            initial_basis = rotation_matrix(e.cells[0]).astype(float)
            points = screen_points()
            start = points[index]
            axis_xy = start - points[0]
            assert np.linalg.norm(axis_xy) > 3
            assert e._axis_handle_drag.begin(index, start)
            # Force rotation at first intent so this checks rotation direction,
            # not whether an extreme arc initially looks like a resize.
            for degrees in (20, 90, 150, 225, 315, 405):
                target = points[0] + turn_xy(axis_xy, degrees)
                assert e._axis_handle_drag.update(target, forced='rotate')
                assert drag.state()[:6] == before[:6]
                change = rotation_matrix(e.cells[0]).astype(float) @ initial_basis.T
                np.testing.assert_allclose(change @ normal, normal, atol=2e-6)
                moved_tip = screen_points()[index] - points[0]
                np.testing.assert_allclose(moved_tip, target - points[0], atol=2e-4)
            e._axis_handle_drag.finish()
            assert e._axis_handle_drag.state is None


def test_near_center_pointer_keeps_last_rotation_then_resumes_a_long_arc(drag):
    e = drag.editor
    points = drag.screen_points()
    start, center = points[3], points[0]
    axis_xy = start - center
    before = drag.state()
    assert e._axis_handle_drag.begin(3, start)
    assert e._axis_handle_drag.update(center + turn_xy(axis_xy, 60), forced='rotate')
    accepted = drag.state()
    for offset in ([0., 0.], [.1, .2], [-1., 1.]):
        assert e._axis_handle_drag.update(center + offset, forced='rotate')
        assert drag.state() == accepted
    target = center + turn_xy(axis_xy, 150)
    assert e._axis_handle_drag.update(target, forced='rotate')
    assert drag.state() != accepted
    assert drag.state()[:6] == before[:6]
    np.testing.assert_allclose(drag.screen_points()[3], target, atol=2e-4)
    e._axis_handle_drag.finish()


def test_default_napari_camera_basis_matches_screen_and_not_a_mirrored_axis(drag):
    e = drag.editor
    # Use the model's genuine default camera rather than the fixture's stub.
    del e._camera_rotation_axes
    e.napari_viewer.camera.angles = (0., 0., 90.)
    right, up = e._camera_rotation_axes()
    np.testing.assert_allclose(right, [1., 0., 0.], atol=1e-10)
    np.testing.assert_allclose(up, [0., -1., 0.], atol=1e-10)
    points = drag.screen_points()
    center, start = points[0], points[3]
    target = center + turn_xy(start - center, 55)
    before = drag.state()
    assert e._axis_handle_drag.begin(3, start)
    e._axis_handle_drag.update(target, forced='rotate')
    assert drag.state()[:6] == before[:6]
    np.testing.assert_allclose(drag.screen_points()[3], target, atol=2e-4)
    e._axis_handle_drag.finish()
