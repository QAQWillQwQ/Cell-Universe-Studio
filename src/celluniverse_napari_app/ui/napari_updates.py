"""Publish a complete Points state before any renderer callback observes it."""
from __future__ import annotations

import traceback

from ..runtime.runtime_diagnostics import record_event, record_exception


def update_points(layer, positions, **attributes):
    """Update hidden as well as visible points without stale text/color slices.

    Napari skips regular slicing while a layer is hidden. Its data setter and
    features setter can otherwise emit text events against the previous frame's
    indices. Block all affected emitters, then force one synchronous slice of
    the finished state. This is shared by Initializer and synchronized review.
    """
    context = {"layer": layer.name, "old_count": len(layer.data),
               "new_count": len(positions), "visible": bool(layer.visible)}
    record_event("points_update_begin", **context)
    try:
        with (layer.events.blocker_all(), layer._face.events.blocker_all(),
              layer._border.events.blocker_all(), layer.text.events.blocker_all()):
            layer.data = positions
            for name, value in attributes.items():
                setattr(layer, name, value)
        layer._refresh_sync(data_displayed=True, highlight=True, extent=True, force=True)
    except Exception:
        record_exception("points_update:" + layer.name, traceback.format_exc())
        raise
    record_event("points_update_complete", **context, displayed_count=len(layer._indices_view))
