"""Handle intent is locked and rotating a calibrated ellipsoid is rigid."""
import math

import numpy as np
import pytest

from celluniverse_napari_app.editor.handle_gesture import (
    HandleGesture, minimal_rotation, screen_drag_rotation,
)


def direction(degrees, length=20):
    angle = math.radians(degrees)
    return np.asarray([math.cos(angle), math.sin(angle)]) * length


@pytest.mark.parametrize('angle,mode', [(0,'resize'), (30,'resize'), (45,'pending'),
                                       (60,'rotate'), (90,'rotate'), (120,'rotate'),
                                       (150,'resize'), (180,'resize')])
def test_direction_boundaries_allow_both_axial_directions(angle, mode):
    assert HandleGesture().update(direction(angle), [30, 0]) == mode


def test_deadzone_and_neutral_band_never_edit_before_clear_intent():
    gesture = HandleGesture()
    assert gesture.update([0, 5.99], [30, 0]) == 'pending'
    assert gesture.update(direction(45), [30, 0]) == 'pending'
    assert gesture.update(direction(55), [30, 0]) == 'pending'
    assert gesture.update(direction(70), [30, 0]) == 'rotate'


def test_locked_mode_does_not_switch_during_a_curved_drag_or_modifier_change():
    gesture = HandleGesture()
    assert gesture.update([0, 20], [30, 0]) == 'rotate'
    assert gesture.update([20, 0], [30, 0], forced='resize') == 'rotate'
    gesture.reset()
    assert gesture.update([20, 20], [30, 0], forced='resize') == 'resize'
    assert gesture.update([0, 30], [30, 0]) == 'resize'


def test_end_on_axis_requires_explicit_direction_and_honors_deadzone():
    gesture = HandleGesture()
    assert gesture.update([10, 0], [1, 0]) == 'pending'
    assert gesture.update([1, 0], [0, 0], forced='rotate') == 'pending'
    assert gesture.update([10, 0], [0, 0], forced='rotate') == 'rotate'


def test_invalid_mouse_values_stay_pending_and_invalid_configuration_fails():
    assert HandleGesture().update([np.nan, 10], [30, 0]) == 'pending'
    assert HandleGesture().update([10], [30, 0]) == 'pending'
    with pytest.raises(ValueError):
        HandleGesture(resize_degrees=60, rotate_degrees=30)


@pytest.mark.parametrize('target', [(1,0,0), (-1,0,0), (0,1,0), (1,2,3), (-1,1e-9,0)])
def test_minimal_rotation_is_proper_and_maps_to_requested_direction(target):
    start = np.asarray([3., 0., 0.])
    original = start.copy()
    target = np.asarray(target, dtype=float)
    matrix = minimal_rotation(start, target)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
    assert np.linalg.det(matrix) == pytest.approx(1, abs=1e-12)
    np.testing.assert_allclose(matrix @ (start / np.linalg.norm(start)),
                               target / np.linalg.norm(target), atol=1e-12)
    np.testing.assert_array_equal(start, original)


def test_rotation_preserves_anisotropic_physical_shape_and_volume():
    # Raw XYZ radii include Z slices; rigid rotation acts after calibration.
    raw_radii = np.asarray([13., 8., 3.])
    spacing_xyz = np.asarray([.1625, .1625, .65])
    basis = minimal_rotation([1,0,0], [1,2,3])
    step = minimal_rotation([1,2,3], [-2,4,1])
    covariance = basis @ np.diag((raw_radii * spacing_xyz) ** 2) @ basis.T
    rotated = step @ covariance @ step.T
    np.testing.assert_allclose(np.linalg.eigvalsh(rotated), np.linalg.eigvalsh(covariance), atol=1e-12)
    assert np.linalg.det(rotated) == pytest.approx(np.linalg.det(covariance), abs=1e-12)


@pytest.mark.parametrize('delta', [(20,0), (0,20), (-40,5), (1000,1000)])
def test_screen_drag_keeps_every_axis_length_and_does_not_accumulate(delta):
    start = np.asarray([0., 8., 3.])
    matrix = screen_drag_rotation(start, delta, [1,0,0], [0,1,0], 10.)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
    assert np.linalg.norm(matrix @ start) == pytest.approx(np.linalg.norm(start))
    np.testing.assert_array_equal(matrix, screen_drag_rotation(start, delta, [1,0,0], [0,1,0], 10.))


def test_zero_mouse_movement_is_identity_for_either_hemisphere():
    for start in ([1,2,3], [1,2,-3], [0,4,0]):
        np.testing.assert_allclose(screen_drag_rotation(start, [0,0], [1,0,0], [0,1,0], 5),
                                   np.eye(3), atol=1e-12)


def test_screen_y_down_turns_the_tip_down_in_physical_camera_basis():
    start = np.asarray([0., 4., 0.])
    matrix = screen_drag_rotation(start, [25,10], [1,0,0], [0,1,0], 10.)
    moved = matrix @ start
    assert moved[0] > 0 and moved[1] < start[1]


@pytest.mark.parametrize('start,end', [([0,0,0],[1,0,0]), ([1,0,0],[np.nan,0,0])])
def test_invalid_physical_direction_is_explicit_error(start, end):
    with pytest.raises(ValueError):
        minimal_rotation(start, end)
