"""Read-only movement and historical ellipsoid overlays for every 3D viewer.

The owner supplies its observations, keyed by dataset frame. No proximity match,
row-index match or inferred binary-name ancestry is performed here. All paths
follow the same explicit identities used by lineage editing. Geometry is raw
ZYX; the one Vispy line visual receives calibrated XYZ, like napari's scene.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import numpy as np

from ..core.geometry import make_cell_rings
from ..tracking.cell_identity import node_id, parent_id


OFF, TRAJECTORIES, GHOSTS = 0, 1, 2
MODE_NAMES = ("History off", "Movement trajectories", "Historical ellipsoid outlines")


@dataclass(frozen=True)
class HistoryGeometry:
    segments: np.ndarray
    colors: np.ndarray
    observation_count: int = 0
    identity_count: int = 0
    historical_cell_count: int = 0
    frame_count: int = 0

    @property
    def segment_count(self) -> int:
        return len(self.segments)


def _empty(**counts) -> HistoryGeometry:
    return HistoryGeometry(np.empty((0, 2, 3), np.float32), np.empty((0, 4), np.float32), **counts)


def _color(cell, color_for_cell):
    value = color_for_cell(cell) if color_for_cell else getattr(cell, "lineage_color_rgb", None)
    if value is None:
        from ..annotations.annotation_metadata import annotation_color
        value = annotation_color(cell)
    if isinstance(value, str):
        from vispy.color import Color
        value = Color(value).rgba
    rgba = np.asarray(value, dtype=float).reshape(-1)
    if len(rgba) not in (3, 4) or not np.isfinite(rgba).all():
        rgba = np.array((.58, .60, .64, 1.))
    if len(rgba) == 3:
        rgba = np.r_[rgba, 1.]
    return np.clip(rgba, 0., 1.).astype(np.float32)


def build_history_geometry(
    cells_by_frame: Mapping[int, Iterable], current_frame: int, mode: int,
    *, scale_zyx=(1., 1., 1.), selected_node_ids=None,
    color_for_cell: Callable | None = None,
    node_for_cell: Callable = node_id, parent_for_cell: Callable = parent_id,
) -> HistoryGeometry:
    """Build all available history through ``current_frame``, without a frame cap.

    Selected tracks include their real ancestors, never their unrelated siblings.
    Without selection, trajectories follow current cells and their ancestors;
    outlines include all past observations. Repeated IDs in one frame
    are ambiguous and cannot produce trajectories. Gaps stay explicit straight
    path segments between observations; no missing ellipsoids are synthesized.
    """
    if mode not in (OFF, TRAJECTORIES, GHOSTS):
        raise ValueError("History mode must be off, trajectories or outlines")
    scale = np.asarray(scale_zyx, dtype=float)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("History voxel scale must contain three positive finite spacings")
    if mode == OFF:
        return _empty()

    rows, tracks, parents, ambiguous, frames = [], {}, {}, set(), set()
    for frame in sorted(cells_by_frame):
        if frame > current_frame:
            continue
        seen = set()
        for cell in cells_by_frame[frame]:
            center = np.asarray((cell.z, cell.y, cell.x), dtype=np.float32)
            if not np.isfinite(center).all():
                continue
            node = str(node_for_cell(cell) or "")
            parent = str(parent_for_cell(cell) or "")
            rows.append((frame, node, cell, center))
            frames.add(frame)
            if node:
                if node in seen:
                    ambiguous.add(node)
                seen.add(node)
                tracks.setdefault(node, []).append((frame, cell, center))
                if parent and parent != node:
                    if node in parents and parents[node] != parent:
                        ambiguous.add(node)
                    parents[node] = parent

    wanted = None
    if mode == TRAJECTORIES or selected_node_ids is not None:
        wanted = (set(map(str, selected_node_ids)) if selected_node_ids is not None
                  else {node for frame, node, _, _ in rows if frame == current_frame and node})
        pending = list(wanted)
        while pending:
            parent = parents.get(pending.pop())
            if parent and parent not in wanted:
                wanted.add(parent)
                pending.append(parent)

    segments, colors = [], []
    historical = 0
    landmarks = set()
    if mode == TRAJECTORIES:
        for node, observations in tracks.items():
            if node in ambiguous or (wanted is not None and node not in wanted):
                continue
            for before, after in zip(observations, observations[1:]):
                if before[0] < after[0]:
                    segments.append(np.stack((before[2], after[2])))
                    colors.append(_color(after[1], color_for_cell))
            parent = parents.get(node)
            if parent not in tracks:
                landmarks.add((observations[0][0], node))
            if parent in tracks and parent not in ambiguous:
                earlier = [row for row in tracks[parent] if row[0] < observations[0][0]]
                if earlier:
                    segments.append(np.stack((earlier[-1][2], observations[0][2])))
                    colors.append(_color(observations[0][1], color_for_cell))
                    # A branching mother is represented at its final observed
                    # position before the daughter appears.
                    children = [child for child, mother in parents.items() if mother == parent
                                and child not in ambiguous]
                    if len(children) >= 2:
                        landmarks.add((earlier[-1][0], parent))
    if mode == GHOSTS or landmarks:
        first = min(frames, default=current_frame)
        for frame, node, cell, _center in rows:
            if mode == TRAJECTORIES:
                if (frame, node) not in landmarks:
                    continue
            elif frame >= current_frame or (wanted is not None and node not in wanted):
                continue
            values = [getattr(cell, key, float("nan")) for key in
                      ("a", "b", "c", "theta_x", "theta_y", "theta_z")]
            if not np.isfinite(values).all() or min(values[:3]) <= 0:
                continue
            rgba = _color(cell, color_for_cell)
            rgba[3] *= .22 + .50 * (frame - first + 1) / max(1, current_frame - first)
            rings = make_cell_rings(cell, segments=49, rings_per_axis=1, layer_scale_zyx=scale)
            for ring in rings:
                # Alternating independent segments create real gaps, so the
                # renderer cannot reconnect adjacent dashes or different cells.
                dashed = np.stack((ring[:-1:2], ring[1::2]), axis=1)
                segments.extend(dashed)
                colors.extend([rgba] * len(dashed))
            historical += 1

    counts = dict(observation_count=len(rows), identity_count=len(tracks) - len(ambiguous),
                  historical_cell_count=historical, frame_count=len(frames))
    if not segments:
        return _empty(**counts)
    return HistoryGeometry(np.asarray(segments, np.float32), np.asarray(colors, np.float32), **counts)


def _geometry_key(cells_by_frame, current_frame, mode, kwargs):
    """Check edits cheaply before building potentially millions of dashes.

    Current geometry never belongs to ghosts. Its lineage is still relevant:
    changing a selected daughter's mother must change the ancestry filter.
    """
    get_node = kwargs.get("node_for_cell", node_id)
    get_parent = kwargs.get("parent_for_cell", parent_id)
    get_color = kwargs.get("color_for_cell")
    selected = kwargs.get("selected_node_ids")
    selected = None if selected is None else tuple(sorted(map(str, selected)))
    rows = []
    for frame in sorted(cells_by_frame):
        if frame > current_frame:
            continue
        for cell in cells_by_frame[frame]:
            identity = (frame, get_node(cell), get_parent(cell))
            xyz = tuple(float(getattr(cell, key)) for key in ("x", "y", "z"))
            if mode == GHOSTS and frame == current_frame:
                rows.append((identity, bool(np.isfinite(xyz).all())))
                continue
            shape = (tuple(float(getattr(cell, key, float("nan"))) for key in
                           ("a", "b", "c", "theta_x", "theta_y", "theta_z")) if mode in (GHOSTS, TRAJECTORIES) else ())
            rows.append((identity, xyz, shape, tuple(_color(cell, get_color))))
    return (mode, current_frame, tuple(kwargs.get("scale_zyx", (1., 1., 1.))), selected, tuple(rows))


class CellHistoryOverlay:
    """One non-interactive scene visual; scientific layers remain untouched."""

    def __init__(self, viewer, canvas, *, line_factory=None):
        self.viewer, self.canvas = viewer, canvas
        self.mode = OFF
        self.geometry = _empty()
        self.status = MODE_NAMES[OFF]
        self._line = None
        self._line_factory = line_factory
        self._source = None
        self._closed = False
        self._geometry_key = None
        self._scene_key = None
        self._scale_zyx = np.ones(3, dtype=np.float32)
        self._dims_events = []
        for field in ("ndisplay", "order"):
            emitter = getattr(getattr(viewer.dims, "events", None), field, None)
            if emitter is not None:
                emitter.connect(self._on_dims_changed)
                self._dims_events.append(emitter)

    def set_mode(self, mode):
        if mode not in (OFF, TRAJECTORIES, GHOSTS):
            raise ValueError("History mode must be 0, 1 or 2")
        if self._closed:
            return
        self.mode = int(mode)
        if self._source is not None and mode != OFF:
            args, kwargs = self._source
            self.update(*args, **kwargs)
        else:
            self.status = MODE_NAMES[mode]
            self._sync_visible()

    def cycle(self):
        self.set_mode((self.mode + 1) % 3)
        return self.mode

    def update(self, cells_by_frame, current_frame, **kwargs):
        if self._closed:
            return
        self._source = ((cells_by_frame, current_frame), kwargs)
        if self.mode == OFF:
            self.status = MODE_NAMES[OFF]
            self._sync_visible()
            return
        key = _geometry_key(cells_by_frame, current_frame, self.mode, kwargs)
        if key != self._geometry_key:
            self.geometry = build_history_geometry(cells_by_frame, current_frame, self.mode, **kwargs)
            self._geometry_key = key
            self._scene_key = None
        self._scale_zyx = np.asarray(kwargs.get("scale_zyx", (1., 1., 1.)), dtype=np.float32)
        if self.geometry.segment_count:
            if self._line is None:
                if self._line_factory is None:
                    from vispy.scene import visuals
                    factory = visuals.Line
                else:
                    factory = self._line_factory
                self._line = factory(parent=self.canvas.view.scene, method="gl")
                self._line.interactive = False
                self._line.set_gl_state("translucent", depth_test=True)
            self._upload_scene()
            count = self.geometry.segment_count if self.mode == TRAJECTORIES else self.geometry.historical_cell_count
            unit = "path segments" if self.mode == TRAJECTORIES else "earlier ellipsoids"
            self.status = f"{MODE_NAMES[self.mode]} · {count} {unit} · {self.geometry.frame_count} available frames"
        elif self.mode == TRAJECTORIES:
            self.status = "No linked movement yet; load or link observations across frames"
        else:
            self.status = "No earlier ellipsoids available before this frame"
        self._sync_visible()

    def _displayed_axes(self):
        dims = self.viewer.dims
        ndim = getattr(dims, "ndim", 3)
        displayed = getattr(dims, "displayed", tuple(range(ndim - 3, ndim)))
        axes = tuple(int(axis) - (ndim - 3) for axis in reversed(displayed))
        # The owner gives one 3D frame. If the user displays time as a spatial
        # axis, there is no valid three-spatial-axis projection of that frame.
        return axes if len(axes) == 3 and set(axes) == {0, 1, 2} else None

    def _upload_scene(self):
        axes = self._displayed_axes()
        if self._line is None or axes is None or not self.geometry.segment_count:
            return
        key = (id(self.geometry), tuple(self._scale_zyx), axes, self.mode)
        if key == self._scene_key:
            return
        positions = (self.geometry.segments.reshape(-1, 3) * self._scale_zyx)[:, axes].copy()
        self._line.set_data(pos=positions, color=np.repeat(self.geometry.colors, 2, axis=0),
                            connect="segments", width=2.0 if self.mode == TRAJECTORIES else 1.2)
        self._scene_key = key

    def _on_dims_changed(self, event=None):
        self._upload_scene()
        self._sync_visible()

    def _sync_visible(self, event=None):
        if self._line is not None:
            self._line.visible = (not self._closed and self.mode != OFF and
                                  self.geometry.segment_count > 0 and self.viewer.dims.ndisplay == 3
                                  and self._displayed_axes() is not None)
        self._request_draw()

    def _request_draw(self):
        # napari 0.6 wraps SceneCanvas in VispyCanvas, which has no update().
        canvas = getattr(self.canvas, "_scene_canvas", self.canvas)
        canvas.update()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for emitter in self._dims_events:
            emitter.disconnect(self._on_dims_changed)
        self._dims_events.clear()
        if self._line is not None:
            self._line.parent = None
            self._line = None
        self._source = None
        self._geometry_key = self._scene_key = None
        self._request_draw()
