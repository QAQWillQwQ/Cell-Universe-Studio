"""Noninteractive cell numbers shared by each 3D workspace."""

from __future__ import annotations

import math
import weakref

import numpy as np

from ..tracking.cell_identity import CellIdentityIndex


CELL_NUMBER_LAYER = "Cell numbers"


def _text_color(color):
    if isinstance(color, str):
        value = color.lstrip("#")
        if len(value) in (6, 8):
            try:
                color = [int(value[index:index + 2], 16) / 255 for index in (0, 2, 4)]
            except ValueError:
                color = None
    try:
        rgb = np.asarray(color, dtype=float).reshape(-1)[:3]
        if len(rgb) == 3 and np.isfinite(rgb).all():
            return tuple(np.clip(rgb, 0, 1)) + (1.0,)
    except (TypeError, ValueError):
        pass
    return (0.8, 0.8, 0.8, 1.0)


def number_text_size(center_size: float, zoom: float, longest: int) -> float:
    """Fit the short number inside the projected center; never force a large font."""
    diameter = max(0.0, float(center_size)) * max(.001, float(zoom))
    desired = diameter * .38 / max(1.0, .62 * int(longest))
    return max(1.0, min(7.0, desired)) if math.isfinite(desired) else 1.0


class CellNumberOverlay:
    """Keep labels over the original colored center markers.

    No sphere replacement, scientific ID mutation, or mouse callback is used.
    Font size follows the projected center diameter and stays small.
    The caller controls visibility independently of diagnostic annotation mode.
    """

    def __init__(self, viewer):
        self._viewer = weakref.ref(viewer)
        self.layer = None
        self._center_size = 2.0
        self._longest = 1
        self._zoom_events = getattr(getattr(getattr(viewer, "camera", None), "events", None), "zoom", None)
        if self._zoom_events is not None:
            self._zoom_events.connect(self._on_zoom)

    def _font_size(self):
        viewer = self._viewer()
        zoom = getattr(getattr(viewer, "camera", None), "zoom", 1.0)
        return number_text_size(self._center_size, zoom, self._longest)

    def _on_zoom(self, _event=None):
        if self.layer is not None and self.layer.visible:
            self.layer.text.size = self._font_size()

    def hide(self):
        if self.layer is not None and self.layer.visible:
            self.layer.visible = False

    def refresh(self, cells, *, identity: CellIdentityIndex, frame_index=None,
                scale=(1.0, 1.0, 1.0), center_size=2.0, visible=True, colors=None):
        viewer = self._viewer()
        if viewer is None:
            return
        if not visible or not cells:
            self.hide()
            return
        identities = [identity.for_cell(cell, frame_index) for cell in cells]
        entries = [(index, cell, item) for index, (cell, item) in enumerate(zip(cells, identities))
                   if item is not None]
        if not entries:
            self.hide()
            return
        labels = [str(item.number) for _, _, item in entries]
        points = np.asarray([(cell.z, cell.y, cell.x) for _, cell, _ in entries], dtype=np.float32)
        properties = {
            "label": labels,
            "cell_number": [item.number for _, _, item in entries],
            "parent_number": ["" if item.parent_number is None else str(item.parent_number) for _, _, item in entries],
            "node_id": [item.node_id for _, _, item in entries],
            "description": [item.description for _, _, item in entries],
        }
        text_colors = [_text_color(colors[index] if colors is not None else getattr(cell, "lineage_color_rgb", None))
                       for index, cell, _ in entries]
        self._center_size = float(center_size)
        self._longest = max(map(len, labels), default=1)
        text = {"string": "{label}", "size": self._font_size(), "color": np.asarray(text_colors),
                "anchor": "center", "scaling": False, "blending": "translucent_no_depth"}
        layers = viewer.layers
        selection = getattr(layers, "selection", None)
        active = getattr(selection, "active", None)
        # Napari slices points asynchronously. Replacing a count-changing label
        # layer avoids publishing new features against stale slice indices.
        if self.layer is not None and self.layer in layers and len(self.layer.data) != len(points):
            layers.remove(self.layer)
            self.layer = None
        if self.layer is None or self.layer not in layers:
            self.layer = viewer.add_points(
                points, name=CELL_NUMBER_LAYER, scale=scale, size=0,
                face_color="transparent", border_color="transparent", border_width=0,
                properties=properties, text=text, blending="translucent_no_depth",
            )
            self.layer.editable = False
            self.layer.mode = "pan_zoom"
        else:
            self.layer.data = points
            self.layer.features = properties
            self.layer.scale = scale
            self.layer.text = text
        self.layer.visible = True
        # Annotation labels must stay above both the center points and mesh.
        current = list(layers).index(self.layer)
        if current != len(layers) - 1:
            layers.move(current, len(layers) - 1)
        if selection is not None:
            selection.active = active

    def close(self):
        if self._zoom_events is not None:
            self._zoom_events.disconnect(self._on_zoom)
            self._zoom_events = None
        self.hide()
