"""Round contour meshes whose thickness survives anisotropic voxel scaling.

Path coordinates and returned vertices use napari's raw ZYX convention. Frames
are built in physical space, then transformed back to raw coordinates. Keep the
returned centers and offsets to change diameter without rebuilding topology::

    centers, offsets, faces, colors = tube_mesh(paths, rgba, scale_zyx)
    vertices = centers + offsets * (physical_diameter / 2)

Invalid paths are omitted as complete paths rather than joining across damaged
points. Invalid scale or mismatched colors are caller errors and raise ValueError.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np


def _unit(vector):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-12 else None


def _transport(normal, before, after):
    """Minimal rotation between successive tangents, without a fixed up axis."""
    axis = np.cross(before, after)
    cosine = float(np.clip(np.dot(before, after), -1, 1))
    if cosine > -1 + 1e-8:
        result = normal + np.cross(axis, normal)
        result += np.cross(axis, np.cross(axis, normal)) / (1 + cosine)
    else:
        # A reversal has no unique minimal axis. Keep the existing perpendicular
        # direction rather than divide by a vanishing rotation denominator.
        result = normal
    result = _unit(result - after * np.dot(result, after))
    if result is None:
        result = _unit(np.cross(after, np.eye(3)[np.argmin(abs(after))]))
    return result


def _frames(points, closed, planarity_tolerance=0.):
    if closed:
        tangents = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    else:
        tangents = np.empty_like(points)
        tangents[0], tangents[-1] = points[1] - points[0], points[-1] - points[-2]
        tangents[1:-1] = points[2:] - points[:-2]
    lengths = np.linalg.norm(tangents, axis=1)
    for i in np.flatnonzero(lengths <= 1e-12):
        # A sharp reversal can cancel centered differences; use the outgoing
        # nonzero segment, including the closing segment for a loop.
        tangents[i] = points[(i + 1) % len(points)] - points[i]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    if closed:
        # Ellipsoid rings are planar, including after physical calibration and
        # arbitrary rigid rotation. One stable area normal handles the whole
        # ring, avoiding a Python transport step for each of thousands of points.
        # Project per tangent to absorb the input float32 rounding error while
        # keeping the physical tube section exactly circular and perpendicular.
        centered = points - points.mean(axis=0)
        plane = _unit(np.sum(np.cross(centered, np.roll(centered, -1, axis=0)), axis=0))
        extent = np.linalg.norm(np.ptp(points, axis=0))
        if plane is not None and np.max(np.abs(centered @ plane)) <= max(1e-10, extent * 1e-6, planarity_tolerance):
            normals = plane - np.sum(tangents * plane, axis=1)[:, None] * tangents
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            return normals, np.cross(tangents, normals)
    elif len(points) == 2:
        normal = _unit(np.cross(tangents[0], np.eye(3)[np.argmin(abs(tangents[0]))]))
        normals = np.tile(normal, (2, 1))
        return normals, np.cross(tangents, normals)
    normals = np.empty_like(points)
    normals[0] = _unit(np.cross(tangents[0], np.eye(3)[np.argmin(abs(tangents[0]))]))
    for i in range(1, len(points)):
        normals[i] = _transport(normals[i - 1], tangents[i - 1], tangents[i])
    if closed:
        end = _transport(normals[-1], tangents[-1], tangents[0])
        twist = np.arctan2(np.dot(tangents[0], np.cross(end, normals[0])),
                           np.dot(end, normals[0]))
        # Distribute the residual frame rotation around the whole loop. There is
        # one ordinary segment at the seam, with no duplicated closing ring.
        angle = twist * np.arange(len(points)) / len(points)
        normals = (normals * np.cos(angle)[:, None]
                   + np.cross(tangents, normals) * np.sin(angle)[:, None])
    return normals, np.cross(tangents, normals)


def tube_mesh(paths, path_colors, scale_zyx=(1, 1, 1), sides=12):
    """Return centers, unit-radius offsets, triangle indices and vertex RGBA.

    Closed paths repeat their first point at the end; open paths receive caps.
    Every valid path has a separate tube, so adjacent ellipsoid rings cannot
    become connected by a spurious triangle. Twelve sides approximate a round
    section without using camera-facing ribbons. ``scale_zyx`` must contain
    three positive finite physical voxel spacings. Width is a physical diameter,
    not a screen-pixel width; camera perspective still affects apparent size.
    """
    scale = np.asarray(scale_zyx, dtype=np.float64)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Tube voxel scale must contain three positive finite spacings")
    if int(sides) != sides or sides < 6:
        raise ValueError("Round tubes need at least six sides")
    sides = int(sides)
    paths, path_colors = list(paths), list(path_colors)
    if len(paths) != len(path_colors):
        raise ValueError("Each contour path needs one color")
    theta = np.arange(sides) * (2 * np.pi / sides)
    centers, offsets, triangles, colors = [], [], [], []
    offset = 0
    for path, color in zip(paths, path_colors):
        source = np.asarray(path)
        points = np.asarray(source, dtype=np.float64)
        rgba = np.asarray(color, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2
                or not np.isfinite(points).all() or rgba.shape not in ((3,), (4,))
                or not np.isfinite(rgba).all()):
            continue
        if len(rgba) == 3:
            rgba = np.append(rgba, 1.)
        physical = points * scale
        tolerance = max(1e-10, float(np.linalg.norm(np.ptp(physical, axis=0))) * 1e-7)
        closure_tolerance = tolerance
        if np.issubdtype(source.dtype, np.floating):
            # make_cell_rings transforms and translates float32 samples. At
            # large image coordinates the repeated endpoint can differ by an
            # input ULP even though its mathematical location is identical.
            # Include that coordinate precision in closure detection only;
            # unrelated consecutive samples must not be merged by this margin.
            magnitude = np.max(np.abs(source), axis=0)
            endpoint_roundoff = np.max(np.abs(np.spacing(magnitude)) * scale)
            closure_tolerance = max(tolerance, float(endpoint_roundoff) * 2)
        keep = np.r_[True, np.linalg.norm(np.diff(physical, axis=0), axis=1) > tolerance]
        points, physical = points[keep], physical[keep]
        if len(points) < 2:
            continue
        closed = np.linalg.norm(physical[-1] - physical[0]) <= closure_tolerance
        if closed:
            points, physical = points[:-1], physical[:-1]
            if len(points) < 3:
                continue
        normal, side = _frames(physical, closed, planarity_tolerance=closure_tolerance)
        directions = (normal[:, None, :] * np.cos(theta)[None, :, None]
                      + side[:, None, :] * np.sin(theta)[None, :, None])
        path_centers = np.repeat(points, sides, axis=0)
        path_offsets = directions.reshape(-1, 3) / scale
        grid = np.arange(len(points) * sides).reshape(-1, sides)
        before = grid if closed else grid[:-1]
        after = np.roll(grid, -1, axis=0) if closed else grid[1:]
        across = np.roll(before, -1, axis=1)
        diagonal = np.roll(after, -1, axis=1)
        faces = np.concatenate((np.stack((before, after, across), axis=-1).reshape(-1, 3),
                                np.stack((across, after, diagonal), axis=-1).reshape(-1, 3)))
        if not closed:
            cap_start = len(path_centers)
            cap_end = cap_start + 1
            path_centers = np.concatenate((path_centers, points[[0, -1]]))
            path_offsets = np.concatenate((path_offsets, np.zeros((2, 3))))
            caps = np.concatenate((np.column_stack((np.full(sides, cap_start),
                                                    np.roll(grid[0], -1), grid[0])),
                                   np.column_stack((np.full(sides, cap_end),
                                                    grid[-1], np.roll(grid[-1], -1)))))
            faces = np.concatenate((faces, caps))
        centers.append(path_centers)
        offsets.append(path_offsets)
        triangles.append(faces + offset)
        colors.append(np.tile(np.clip(rgba, 0, 1), (len(path_centers), 1)))
        offset += len(path_centers)
    if not centers:
        return (np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.int32), np.empty((0, 4), dtype=np.float32))
    return (np.concatenate(centers).astype(np.float32),
            np.concatenate(offsets).astype(np.float32),
            np.concatenate(triangles).astype(np.int32),
            np.concatenate(colors).astype(np.float32))


def contour_path_key(path):
    """Exact geometry key, including precision used for endpoint tolerance."""
    array = np.asarray(path)
    return array.dtype.str, array.shape, array.tobytes()


class TubeMeshCache:
    """Bounded CPU geometry shared by the editor's synchronized views.

    Selecting a cell removes its contours from a background chunk. Only that
    chunk's combined buffers change; all the other contour sections are still
    identical. Cache those sections, independent of color and line diameter.
    Keys contain the coordinates rather than cell IDs so edits, changed
    calibration, and another dataset cannot reuse stale geometry.
    """

    def __init__(self, max_bytes=64 * 1024 * 1024):
        self.max_bytes = int(max_bytes)
        self.bytes_used = 0
        self._entries = OrderedDict()

    def mesh(self, paths, path_colors, scale_zyx=(1, 1, 1), sides=12):
        paths, path_colors = list(paths), list(path_colors)
        scale = np.asarray(scale_zyx, dtype=np.float64)
        if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Tube voxel scale must contain three positive finite spacings")
        if int(sides) != sides or sides < 6:
            raise ValueError("Round tubes need at least six sides")
        if len(paths) != len(path_colors):
            raise ValueError("Each contour path needs one color")
        centers, offsets, faces, rgba_buffers = [], [], [], []
        vertex_offset = 0
        for path, color in zip(paths, path_colors):
            rgba = np.asarray(color, dtype=np.float64)
            if rgba.shape not in ((3,), (4,)) or not np.isfinite(rgba).all():
                continue
            if len(rgba) == 3:
                rgba = np.append(rgba, 1.)
            path_key = contour_path_key(path)
            key = (tuple(scale), int(sides), path_key)
            cached = self._entries.pop(key, None)
            if cached is None:
                geometry = tube_mesh([path], [(1., 1., 1., 1.)], scale, sides)[:3]
                size = len(path_key[2]) + sum(array.nbytes for array in geometry)
                cached = (geometry, size)
                if size <= self.max_bytes:
                    while self._entries and self.bytes_used + size > self.max_bytes:
                        _, (_, removed_bytes) = self._entries.popitem(last=False)
                        self.bytes_used -= removed_bytes
                    self._entries[key] = cached
                    self.bytes_used += size
            else:
                self._entries[key] = cached
            path_centers, path_offsets, path_faces = cached[0]
            if not len(path_faces):
                continue
            centers.append(path_centers)
            offsets.append(path_offsets)
            faces.append(path_faces + vertex_offset)
            rgba_buffers.append(np.broadcast_to(np.clip(rgba, 0, 1), (len(path_centers), 4)))
            vertex_offset += len(path_centers)
        if not centers:
            return tube_mesh([], [], scale, sides)
        return (np.concatenate(centers), np.concatenate(offsets),
                np.concatenate(faces), np.concatenate(rgba_buffers).astype(np.float32))


# All callers run on the GUI thread. Keep one byte budget across the owner and
# up to four synchronized panes, rather than multiplying caches per window.
editor_tube_mesh_cache = TubeMeshCache()
