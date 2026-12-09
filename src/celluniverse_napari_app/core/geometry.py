from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .models import CellRecord


def rotation_matrix_from_euler(theta_x: float, theta_y: float, theta_z: float) -> np.ndarray:
    """Return the world-from-local Rz * Ry * Rx rotation in float64."""
    cx, sx = math.cos(theta_x), math.sin(theta_x)
    cy, sy = math.cos(theta_y), math.sin(theta_y)
    cz, sz = math.cos(theta_z), math.sin(theta_z)
    return np.asarray(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_euler(rotation: np.ndarray) -> tuple[float, float, float]:
    """Convert a world-from-local matrix to Rz * Ry * Rx Euler angles."""
    matrix = np.asarray(rotation, dtype=np.float64)
    horizontal = math.hypot(matrix[0, 0], matrix[1, 0])
    theta_y = math.atan2(-matrix[2, 0], horizontal)
    theta_z = math.atan2(matrix[1, 0], matrix[0, 0]) if horizontal > 8 * np.finfo(float).eps else 0.
    # Remove yaw first. Row 1 of Rz(-yaw) @ matrix gives cos(roll)
    # and -sin(roll) even at the poles, where the last row loses precision.
    cz, sz = math.cos(theta_z), math.sin(theta_z)
    theta_x = math.atan2(sz * matrix[0, 2] - cz * matrix[1, 2],
                         cz * matrix[1, 1] - sz * matrix[0, 1])
    return theta_x, theta_y, theta_z


def physical_ellipsoid_to_raw_coordinates(
    radius_a: float,
    radius_b: float,
    radius_c: float,
    theta_x: float,
    theta_y: float,
    theta_z: float,
    z_display_scale: float,
) -> tuple[float, float, float, float, float, float]:
    """Convert a physical-space Cell Lumen ellipsoid to Studio raw XYZ.

    Cell Lumen's PCA operates after Z has been scaled into XY pixel units,
    while Studio stores raw TIFF coordinates and lets napari apply its layer
    scale. Studio rotates ellipsoids in physical space, so the local radii only
    need the inverse local-axis scale and the physical rotation is retained.
    This prevents a rigid rotation from being stretched by napari's anisotropic
    Z scale.
    """
    values = np.asarray(
        [radius_a, radius_b, radius_c, theta_x, theta_y, theta_z, z_display_scale],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)) or np.any(values[:3] <= 0.0) or z_display_scale <= 0.0:
        # Malformed experimental fields must not inject NaNs into the renderer.
        # The importer applies its established lower-radius clamp afterward.
        safe_a = radius_a if math.isfinite(radius_a) and radius_a > 0.0 else 1.0
        safe_b = radius_b if math.isfinite(radius_b) and radius_b > 0.0 else 1.0
        safe_c = radius_c if math.isfinite(radius_c) and radius_c > 0.0 else 1.0
        safe_scale = z_display_scale if math.isfinite(z_display_scale) and z_display_scale > 0.0 else 1.0
        return safe_a, safe_b, safe_c / safe_scale, 0.0, 0.0, 0.0

    return (
        float(radius_a),
        float(radius_b),
        float(radius_c / z_display_scale),
        float(theta_x),
        float(theta_y),
        float(theta_z),
    )



def recalibrate_raw_ellipsoid(
    radius_a: float, radius_b: float, radius_c: float,
    theta_x: float, theta_y: float, theta_z: float,
    source_z_scale: float, target_z_scale: float,
) -> tuple[float, float, float, float, float, float]:
    """Preserve a raw TIFF ellipsoid when Studio's display calibration changes.

    A saved local C radius is in slices, while its Euler rotation acts after
    source calibration. Construct the raw world tensor first, then express it
    in the current display basis. Centers are already raw and stay unchanged.
    """
    values = np.asarray([radius_a, radius_b, radius_c, theta_x, theta_y,
                         theta_z, source_z_scale, target_z_scale], dtype=float)
    if not np.isfinite(values).all() or np.any(values[[0, 1, 2, 6, 7]] <= 0):
        raise ValueError("Ellipsoid radii and source/display calibration must be positive and finite")
    original = tuple(float(x) for x in values[:6])
    if source_z_scale == target_z_scale:
        return original
    rotation = rotation_matrix_from_euler(theta_x, theta_y, theta_z)
    source = np.diag([1., 1., source_z_scale])
    target = np.diag([1., 1., target_z_scale])
    raw_basis = np.linalg.solve(source, rotation @ source)
    raw_tensor = raw_basis @ np.diag(values[:3] ** 2) @ raw_basis.T
    current_basis = np.linalg.solve(target, rotation @ target)
    current_tensor = current_basis @ np.diag(values[:3] ** 2) @ current_basis.T
    # Keep unchanged fields where scaling commutes with the rotation (e.g.
    # unrotated cells), with a tolerance limited to floating-point roundoff.
    tolerance = 64 * np.finfo(float).eps * max(1., np.linalg.norm(raw_tensor))
    if np.linalg.norm(raw_tensor - current_tensor) <= tolerance:
        return original
    physical_tensor = target @ raw_tensor @ target
    eigenvalues, basis = np.linalg.eigh((physical_tensor + physical_tensor.T) * .5)
    if np.any(eigenvalues <= 0) or not np.isfinite(eigenvalues).all():
        raise ValueError("Calibrated ellipsoid tensor is not positive definite")
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, basis = eigenvalues[order], basis[:, order]
    for column in range(3):
        largest = int(np.argmax(np.abs(basis[:, column])))
        if basis[largest, column] < 0:
            basis[:, column] *= -1
    if np.linalg.det(basis) < 0:
        basis[:, -1] *= -1
    a, b, c = np.sqrt(eigenvalues) / np.asarray([1., 1., target_z_scale])
    return float(a), float(b), float(c), *rotation_matrix_to_euler(basis)


def rotation_matrix(cell: CellRecord) -> np.ndarray:
    return rotation_matrix_from_euler(
        cell.theta_x,
        cell.theta_y,
        cell.theta_z,
    ).astype(np.float32)


def xyz_to_zyx(points_xyz: np.ndarray) -> np.ndarray:
    return points_xyz[:, [2, 1, 0]]


def cell_center_zyx(cell: CellRecord) -> np.ndarray:
    return np.asarray([cell.z, cell.y, cell.x], dtype=np.float32)


def rotate_local_raw_vectors_in_physical_space(
    cell: CellRecord,
    vectors_xyz: np.ndarray,
    layer_scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Rigidly rotate raw-coordinate vectors without anisotropic distortion.

    Napari applies ``layer_scale_zyx`` after receiving layer data. Rotating the
    raw vectors first makes the later Z scale stretch or squash the cell as its
    orientation changes. Converting to physical XYZ before rotation and back
    afterward makes rotation a true rigid transform on screen.
    """
    vectors = np.asarray(vectors_xyz, dtype=np.float64)
    scale_xyz = np.asarray(layer_scale_zyx, dtype=np.float64).reshape(-1)[-3:][::-1]
    if not np.all(np.isfinite(scale_xyz)) or np.any(scale_xyz <= 0.0):
        scale_xyz = np.ones(3, dtype=np.float64)
    physical_vectors = vectors * scale_xyz
    rotated_physical = physical_vectors @ rotation_matrix(cell).astype(np.float64).T
    return rotated_physical / scale_xyz


def raw_world_vector_to_local_raw(
    cell: CellRecord,
    vector_xyz: np.ndarray,
    layer_scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Invert the physical-space rotation used by editable axis handles."""
    vector = np.asarray(vector_xyz, dtype=np.float64)
    scale_xyz = np.asarray(layer_scale_zyx, dtype=np.float64).reshape(-1)[-3:][::-1]
    if not np.all(np.isfinite(scale_xyz)) or np.any(scale_xyz <= 0.0):
        scale_xyz = np.ones(3, dtype=np.float64)
    local_physical = (vector * scale_xyz) @ rotation_matrix(cell).astype(np.float64)
    return local_physical / scale_xyz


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
    layer_scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> list[np.ndarray]:
    cos_angles, sin_angles, offsets = _ring_samples(segments, rings_per_axis)

    center_xyz = np.asarray([cell.x, cell.y, cell.z], dtype=np.float32)
    rx = max(1.0, cell.a * radius_scale)
    ry = max(1.0, cell.b * radius_scale)
    rz = max(1.0, cell.c * radius_scale)
    rings: list[np.ndarray] = []

    for offset in offsets:
        scale = float(np.sqrt(max(0.0, 1.0 - offset * offset)))
        offset_x = np.full_like(cos_angles, rx * offset)
        offset_y = np.full_like(cos_angles, ry * offset)
        offset_z = np.full_like(cos_angles, rz * offset)
        local_xy = np.column_stack([rx * scale * cos_angles, ry * scale * sin_angles, offset_z])
        local_xz = np.column_stack([rx * scale * cos_angles, offset_y, rz * scale * sin_angles])
        local_yz = np.column_stack([offset_x, ry * scale * cos_angles, rz * scale * sin_angles])
        for local_ring in (local_xy, local_xz, local_yz):
            rotated_raw = rotate_local_raw_vectors_in_physical_space(
                cell,
                local_ring,
                layer_scale_zyx,
            )
            rings.append(xyz_to_zyx(center_xyz + rotated_raw).astype(np.float32, copy=False))
    return rings


def make_cell_slice_contour(
    cell: CellRecord, slice_position: float, *, axis: int = 0,
    segments: int = 96, layer_scale_zyx=(1.0, 1.0, 1.0),
) -> np.ndarray | None:
    """Exact ellipsoid/plane intersection in raw ZYX, including physical rotation."""
    scale = np.asarray(layer_scale_zyx, dtype=float)[-3:][::-1]
    if np.any(scale <= 0) or not np.all(np.isfinite(scale)):
        scale = np.ones(3)
    radii = np.maximum(1.0, [cell.a, cell.b, cell.c])
    transform = (rotation_matrix(cell).astype(float) * (scale * radii)) / scale[:, None]
    inverse = np.linalg.inv(transform)
    quadratic = (inverse.T @ inverse)[::-1, ::-1]
    center = np.asarray([cell.z, cell.y, cell.x], dtype=float)
    axes = [i for i in range(3) if i != axis]
    distance = float(slice_position) - center[axis]
    matrix = quadratic[np.ix_(axes, axes)]
    linear = quadratic[axes, axis] * distance
    offset = -np.linalg.solve(matrix, linear)
    extent = 1.0 - quadratic[axis, axis] * distance**2 - linear @ offset
    if extent <= 1e-12:
        return None  # Outside or tangent: no finite-area contour.
    values, vectors = np.linalg.eigh(matrix)
    angles = np.linspace(0, 2 * np.pi, segments + 1)
    ellipse = np.column_stack((np.cos(angles), np.sin(angles)))
    ellipse = (ellipse * np.sqrt(extent / values)) @ vectors.T + offset
    points = np.tile(center, (segments + 1, 1))
    points[:, axis] = slice_position
    points[:, axes] += ellipse
    return points.astype(np.float32)


def make_all_rings(
    cells: list[CellRecord],
    segments: int = 96,
    rings_per_axis: int = 2,
    radius_scale: float = 1.0,
    layer_scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[list[np.ndarray], list[str]]:
    rings: list[np.ndarray] = []
    owners: list[str] = []
    for cell in cells:
        for ring in make_cell_rings(
            cell,
            segments,
            rings_per_axis,
            radius_scale,
            layer_scale_zyx,
        ):
            rings.append(ring)
            owners.append(cell.name)
    return rings, owners
