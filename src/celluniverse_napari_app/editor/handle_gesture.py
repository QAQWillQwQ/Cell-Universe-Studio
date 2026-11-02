"""Decide an axis-handle gesture and rotate rigid geometry in physical space.

Mouse distances are logical canvas pixels. The projected handle axis is measured
from the cell center to the pressed tip in that same coordinate system. Keep one
``HandleGesture`` for each mouse press: the first clear direction locks its mode
until release, so a curved drag cannot unexpectedly resize a rotating cell.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class HandleGesture:
    """Direction classifier with a dead zone and an intentionally neutral band.

    Along either direction of the projected axis (within 30 degrees) resizes;
    60 to 90 degrees rotates. Intermediate directions remain pending. The caller
    can show a short hint and supply ``forced='resize'`` or ``forced='rotate'``
    from a modifier key. Looking directly along the axis provides no reliable
    screen direction, so that case also waits for an explicit modifier.
    """

    deadzone: float = 6.0
    resize_degrees: float = 30.0
    rotate_degrees: float = 60.0
    minimum_axis_pixels: float = 3.0
    mode: str = 'pending'

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in (self.deadzone, self.resize_degrees,
                                              self.rotate_degrees, self.minimum_axis_pixels))
                or self.deadzone < 0 or self.minimum_axis_pixels < 0
                or not 0 <= self.resize_degrees < self.rotate_degrees <= 90):
            raise ValueError('Gesture thresholds must define a finite neutral angle band')
        if self.mode not in ('pending', 'resize', 'rotate'):
            raise ValueError('Unknown handle gesture mode')

    def reset(self):
        self.mode = 'pending'

    def update(self, delta_xy, axis_xy, *, forced=None):
        if self.mode != 'pending':
            return self.mode
        delta = np.asarray(delta_xy, dtype=float)
        axis = np.asarray(axis_xy, dtype=float)
        if (delta.shape != (2,) or axis.shape != (2,)
                or not np.isfinite(delta).all() or not np.isfinite(axis).all()):
            return self.mode
        distance = float(np.linalg.norm(delta))
        if distance < self.deadzone or distance <= 1e-12:
            return self.mode
        if forced in ('resize', 'rotate'):
            self.mode = forced
            return self.mode
        length = float(np.linalg.norm(axis))
        if length < self.minimum_axis_pixels or length <= 1e-12:
            return self.mode
        cosine = float(np.clip(abs(np.dot(delta, axis)) / (distance * length), 0., 1.))
        angle = math.degrees(math.acos(cosine))
        if angle <= self.resize_degrees + 1e-10:
            self.mode = 'resize'
        elif angle >= self.rotate_degrees - 1e-10:
            self.mode = 'rotate'
        return self.mode


def _vector3(value, name):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f'{name} must contain three finite physical coordinates')
    length = float(np.linalg.norm(vector))
    if length <= 1e-12:
        raise ValueError(f'{name} must have nonzero length')
    return vector, length


def minimal_rotation(start_physical, end_physical):
    """Return the proper rotation mapping one physical direction onto another.

    This matrix has determinant +1 and preserves every distance. Apply it to the
    cell's physical rotation basis, retaining the original center and radii.
    Never apply it directly to uncalibrated ZYX voxel vectors: anisotropic voxel
    spacing would turn a rigid rotation into a change of shape.
    """
    before, before_length = _vector3(start_physical, 'Start direction')
    after, after_length = _vector3(end_physical, 'End direction')
    before, after = before / before_length, after / after_length
    cross = np.cross(before, after)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(before, after), -1., 1.))
    if sine <= 1e-12:
        if cosine >= 0:
            return np.eye(3, dtype=np.float64)
        # An exact half-turn has infinitely many valid axes; choose the most
        # stable perpendicular rather than divide by sin(pi) or flip the shape.
        axis = np.cross(before, np.eye(3)[int(np.argmin(abs(before)))])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    axis = cross / sine
    x, y, z = axis
    skew = np.asarray([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + sine * skew + (1 - cosine) * (skew @ skew)


def screen_drag_rotation(start_axis_physical, delta_xy, right_xyz, up_xyz,
                         pixels_per_physical):
    """Map a tip drag onto a sphere around the cell center, without resizing.

    The sphere radius is the initial physical half-axis length. Screen X points
    right and Y down. Inside the projected disk, retain the initial front/back
    hemisphere and reconstruct depth. Outside it, clamp to the disk rim. The
    caller uses the returned matrix against the press-time cell rotation, not
    against the previous mouse event, so event frequency cannot cause drift.
    """
    start, radius = _vector3(start_axis_physical, 'Handle axis')
    right, right_length = _vector3(right_xyz, 'Camera right')
    up, _ = _vector3(up_xyz, 'Camera up')
    right = right / right_length
    up = up - right * np.dot(up, right)
    up_length = float(np.linalg.norm(up))
    if up_length <= 1e-12:
        raise ValueError('Camera right and up must be independent')
    up = up / up_length
    depth = np.cross(right, up)
    delta = np.asarray(delta_xy, dtype=np.float64)
    if delta.shape != (2,) or not np.isfinite(delta).all():
        raise ValueError('Mouse displacement must contain two finite coordinates')
    scale = float(pixels_per_physical)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Screen scale must be positive and finite')
    x = float(np.dot(start, right)) + float(delta[0]) / scale
    y = float(np.dot(start, up)) - float(delta[1]) / scale
    projected_length = math.hypot(x, y)
    if projected_length >= radius:
        x, y = x * radius / projected_length, y * radius / projected_length
        z = 0.
    else:
        sign = -1. if np.dot(start, depth) < 0 else 1.
        z = sign * math.sqrt(max(0., radius * radius - x * x - y * y))
    target = right * x + up * y + depth * z
    return minimal_rotation(start, target)
