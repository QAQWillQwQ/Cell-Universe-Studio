"""Display policy for manual synchronized lineage review, without cell edits.

Prediction-family colors remain available in other workspaces. Manual review
uses gray to distinguish an unlinked, uncategorized observation from a reviewed
relationship, while the first dataset frame identifies its founder families.
"""
from __future__ import annotations

import colorsys
import math
from types import SimpleNamespace

from ..annotations.annotation_metadata import UNMARKED_COLOR, annotation_color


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


def review_color(cell, *, frame_index, first_frame_index, founders=()):
    """Return RGB for this view; first_frame_index is the dataset's first frame."""
    founders = tuple(founders)
    if frame_index == first_frame_index:
        for index, founder in enumerate(founders):
            if founder is cell:
                return founder_palette(founders)[index]
        return _stored_color(cell) or (1., .5736, .18)
    if bool(getattr(cell, "manual_lineage_linked", False)):
        # Inherit a founder's displayed color even if invalid/duplicate imported
        # colors needed a distinct display palette on the starting frame.
        matches = [index for index, founder in enumerate(founders) if _root(founder) == _root(cell)]
        if len(matches) == 1:
            return founder_palette(founders)[matches[0]]
        color = _stored_color(cell)
        if color is not None:
            return color
    category = str(getattr(cell, "object_category", "") or "").strip()
    if category:
        # Avoid the global annotation_color family's optional prediction mode.
        return annotation_color(SimpleNamespace(object_category=category))
    return UNMARKED_COLOR
