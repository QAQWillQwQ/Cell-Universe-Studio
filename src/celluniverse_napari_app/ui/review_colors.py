"""Preserve imported family display metadata without granting review trust.

Gray still identifies observations without family or category display metadata.
An algorithm's saved family color is independent of manual link confirmation.
"""
from __future__ import annotations

import colorsys
import math
from types import SimpleNamespace

from ..annotations.annotation_metadata import UNMARKED_COLOR, annotation_color, uses_lineage_color


def _stored_color(cell):
    value = getattr(cell, "lineage_color_rgb", None)
    try:
        color = tuple(float(channel) for channel in value)
    except (TypeError, ValueError):
        return None
    if len(color) != 3 or not all(math.isfinite(channel) and 0 <= channel <= 1 for channel in color):
        return None
    return color


def _root(cell):
    return str(getattr(cell, "lineage_root_id", "") or
               getattr(cell, "source_node_id", "") or getattr(cell, "name", ""))


def founder_palette(founders):
    """Distinct stable colors aligned with input cells, without mutating metadata."""
    founders = tuple(founders)
    colors = [None] * len(founders)
    used = set()
    # Sort by scientific identity so changing a row's order does not recolor it.
    order = sorted(range(len(founders)), key=lambda index: (
        _root(founders[index]), str(getattr(founders[index], "source_node_id", "")),
        str(getattr(founders[index], "name", "")), index))
    for rank, index in enumerate(order):
        color = _stored_color(founders[index])
        attempt = rank
        while color is None or tuple(round(channel * 255) for channel in color) in used:
            color = colorsys.hsv_to_rgb((.08 + attempt * .61803398875) % 1., .82, 1.)
            attempt += 1
        colors[index] = color
        used.add(tuple(round(channel * 255) for channel in color))
    return tuple(colors)


class ReviewColorPalette:
    """Build founder lookups once per changed review, then resolve in O(1).

    The owner invalidates this view-only palette when founder identity or color
    changes. No cells, lineage links or CSV fields are modified.
    """

    def __init__(self, founders=()):
        founders = tuple(founders)
        colors = founder_palette(founders)
        self.by_object = {id(cell): color for cell, color in zip(founders, colors)}
        by_root = {}
        duplicates = set()
        for cell, color in zip(founders, colors):
            root = _root(cell)
            if root in by_root:
                duplicates.add(root)
            else:
                by_root[root] = color
        self.by_root = {root: color for root, color in by_root.items() if root not in duplicates}


def review_color(cell, *, frame_index, first_frame_index, founders=(), palette=None):
    """Return RGB for this view; first_frame_index is the dataset's first frame."""
    if frame_index == first_frame_index:
        palette = palette if palette is not None else ReviewColorPalette(founders)
        color = palette.by_object.get(id(cell))
        if color is not None:
            return color
        return _stored_color(cell) or (1., .5736, .18)
    if uses_lineage_color(cell):
        # Inherit a founder's displayed color even if invalid/duplicate imported
        # colors needed a distinct display palette on the starting frame. A
        # saved family display mode must survive unreviewed algorithm links.
        palette = palette if palette is not None else ReviewColorPalette(founders)
        color = palette.by_root.get(_root(cell))
        if color is not None:
            return color
        color = _stored_color(cell)
        if color is not None:
            return color
    category = str(getattr(cell, "object_category", "") or "").strip()
    if category:
        # Avoid the global annotation_color family's optional prediction mode.
        return annotation_color(SimpleNamespace(object_category=category))
    return UNMARKED_COLOR
