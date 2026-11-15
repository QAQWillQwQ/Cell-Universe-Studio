"""Display a saved assessment without changing geometry, identities or biology.

CSV contract: append these exact labels to cellLabels; put the GT filename,
SHA256, run and matching criterion in description. Missing GT objects have no
prediction row and must stay in the separate audit report.
"""
from .annotation_metadata import parse_cell_labels

PREFIX = "GT audit: "
CONFIRMED_REASONS = {"center unmatched", "wrong lineage link", "missing lineage link"}
RED = (1.0, 0.05, 0.12, 1.0)
OVERLAY_NAME = "Saved GT audit errors"


def audit_reasons(cell):
    return tuple(label[len(PREFIX):] for label in parse_cell_labels(getattr(cell, "cell_labels", ()))
                 if label.startswith(PREFIX) and label[len(PREFIX):] in CONFIRMED_REASONS)


def audit_details(cell):
    reasons = audit_reasons(cell)
    if not reasons:
        return ""
    return ("Saved GT audit: " + "; ".join(reasons) + ".\n"
            "Red X replaces this prediction's center. Shell color still shows its lineage family. "
            "A wrong link does not mean its position or shape is wrong.\n"
            "This assessment belongs to the saved CSV, not a new live comparison. "
            "After correction, remove its GT audit labels or run the comparison again.\n"
            + (str(getattr(cell, "description", "") or "") or "Audit source details were not recorded."))


def style_audit_centers(layer, cells):
    """Keep point order/pick IDs and all geometry handles; only errors become X."""
    import numpy as np
    if layer is None or len(layer.data) != len(cells):
        return
    flagged = np.array([bool(audit_reasons(c)) if c is not None else False for c in cells])
    symbols = np.where(flagged, "x", "disc")
    if not np.array_equal(np.asarray(layer.symbol), symbols):
        layer.symbol = symbols
    if flagged.any():
        colors = np.asarray(layer.face_color).copy()
        colors[flagged, :3] = RED[:3]
        layer.face_color = colors
        sizes = np.asarray(layer.size).copy()
        # A 0.01 size is the editor's explicit hidden-center sentinel.
        shown = flagged & (sizes > 0.02)
        sizes[shown] = np.maximum(sizes[shown], 8.0)
        layer.size = sizes
    # Property is visible in Napari's point status and retained with frame updates.
    details = [audit_details(c) if c is not None else "" for c in cells]
    properties = dict(layer.properties)
    if list(properties.get("saved_gt_audit", [])) != details:
        properties["saved_gt_audit"] = details
        layer.properties = properties
    from .annotation_metadata import hide_abnormal_center_disks
    hide_abnormal_center_disks(layer, cells)


def sync_audit_overlay(viewer, cells, scale, *, visible):
    """Diagnostic sphere mode hides normal center layers; retain the red X."""
    import numpy as np
    marked = [c for c in cells if audit_reasons(c)]
    layer = viewer.layers[OVERLAY_NAME] if OVERLAY_NAME in viewer.layers else None
    if not marked or not visible:
        if layer is not None:
            layer.visible = False
        return
    positions = np.asarray([(c.z, c.y, c.x) for c in marked], dtype=np.float32)
    properties = {"saved_gt_audit": [audit_details(c) for c in marked]}
    if layer is None:
        layer = viewer.add_points(positions, name=OVERLAY_NAME, size=12, symbol="x",
                                  face_color=list(RED), border_color="white", border_width=.04,
                                  properties=properties, scale=scale,
                                  blending="translucent_no_depth", out_of_slice_display=True)
        layer.editable = False
        layer.mode = "pan_zoom"
    else:
        from ..ui.napari_updates import update_points
        update_points(layer, positions, properties=properties, scale=scale)
    layer.visible = True
