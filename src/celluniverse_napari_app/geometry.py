from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .models import CellRecord


def rotation_matrix(cell: CellRecord) -> np.ndarray:
    tx, ty, tz = cell.theta_x, cell.theta_y, cell.theta_z
    cx, sx = math.cos(tx), math.sin(tx)
    cy, sy = math.cos(ty), math.sin(ty)
    cz, sz = math.cos(tz), math.sin(tz)
    return np.asarray(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float32,
    )


def xyz_to_zyx(points_xyz: np.ndarray) -> np.ndarray:
    return points_xyz[:, [2, 1, 0]]


def cell_center_zyx(cell: CellRecord) -> np.ndarray:
    return np.asarray([cell.z, cell.y, cell.x], dtype=np.float32)


@lru_cache(maxsize=16)
def _ring_samples(segments: int, rings_per_axis: int) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    """Cache the unit-circle samples shared by every ellipsoid at one detail level."""
    sample_count = max(12, int(segments))
    angles = np.linspace(0.0, 2.0 * np.pi, sample_count, endpoint=True, dtype=np.float32)
    cos_angles = np.cos(angles).astype(np.float32, copy=False)
    sin_angles = np.sin(angles).astype(np.float32, copy=False)
    if rings_per_axis <= 1:
        offsets = (0.0,)
    elif rings_per_axis == 2:
        offsets = (-0.38, 0.38)
    else:
        offsets = tuple(float(value) for value in np.linspace(-0.62, 0.62, rings_per_axis))
    return cos_angles, sin_angles, offsets


def make_cell_rings(
    cell: CellRecord,
    segments: int = 96,
    rings_per_axis: int = 2,
    radius_scale: float = 1.0,
) -> list[np.ndarray]:
    cos_angles, sin_angles, offsets = _ring_samples(segments, rings_per_axis)

    center_xyz = np.asarray([cell.x, cell.y, cell.z], dtype=np.float32)
    rx = max(1.0, cell.a * radius_scale)
    ry = max(1.0, cell.b * radius_scale)
    rz = max(1.0, cell.c * radius_scale)
    rot = rotation_matrix(cell)
    rings: list[np.ndarray] = []

    for offset in offsets:
        scale = float(np.sqrt(max(0.0, 1.0 - offset * offset)))
        offset_x = np.full_like(cos_angles, rx * offset)
        offset_y = np.full_like(cos_angles, ry * offset)
        offset_z = np.full_like(cos_angles, rz * offset)
        local_xy = np.column_stack([rx * scale * cos_angles, ry * scale * sin_angles, offset_z])
        local_xz = np.column_stack([rx * scale * cos_angles, offset_y, rz * scale * sin_angles])
        local_yz = np.column_stack([offset_x, ry * scale * cos_angles, rz * scale * sin_angles])
        rings.append(xyz_to_zyx(center_xyz + local_xy @ rot.T).astype(np.float32, copy=False))
        rings.append(xyz_to_zyx(center_xyz + local_xz @ rot.T).astype(np.float32, copy=False))
        rings.append(xyz_to_zyx(center_xyz + local_yz @ rot.T).astype(np.float32, copy=False))
    return rings


def make_all_rings(
    cells: list[CellRecord],
    segments: int = 96,
    rings_per_axis: int = 2,
    radius_scale: float = 1.0,
) -> tuple[list[np.ndarray], list[str]]:
    rings: list[np.ndarray] = []
    owners: list[str] = []
    for cell in cells:
        for ring in make_cell_rings(cell, segments, rings_per_axis, radius_scale):
            rings.append(ring)
            owners.append(cell.name)
    return rings, owners
