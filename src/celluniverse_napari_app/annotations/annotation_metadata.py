"""Object annotations are independent of biological lineage state."""

import colorsys
import hashlib
import math
import json
import uuid


OBJECT_CATEGORY_CHOICES = ("Unknown Spheroid", "Non-cell Object", "Debris", "Imaging Artifact", "Cell")
UNMARKED_COLOR = (0.58, 0.60, 0.64)
CELL_LABEL_CHOICES = (
    "Abnormal Spheroid", "Diffuse Chromatin", "Closely Apposed Daughter Pair",
    "Extremely Bright Cell", "Middle Dark Cell", "Extremely Dark Cell",
)
PAIR_LABEL = "Closely Apposed Daughter Pair"
BRIGHTNESS_LABEL_DESCRIPTIONS = {
    "Extremely Bright Cell": "Very bright relative to other cells in this frame.",
    "Middle Dark Cell": "Intermediate brightness relative to other cells in this frame.",
    "Extremely Dark Cell": "Very dim relative to other cells in this frame.",
}


def parse_cell_labels(value):
    """JSON preserves commas, Unicode and arbitrary custom labels in CSV."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            value = [value] if value.strip() else []
        if isinstance(value, str):
            value = [value]
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(item.strip() for item in value if isinstance(item, str) and item.strip()))


def cell_labels_json(cell):
    return json.dumps(parse_cell_labels(getattr(cell, "cell_labels", ())), ensure_ascii=False)


def is_abnormal_spheroid(cell):
    labels = parse_cell_labels(getattr(cell, "cell_labels", ()))
    return any(label.casefold() == "abnormal spheroid" for label in labels) or str(getattr(cell, "object_category", "")).casefold() in {"abnormal spheroid", "unknown spheroid"}


def apply_cell_label(targets, label, *, remove=False):
    """Validate the entire batch before mutation. Pair IDs are not lineage IDs."""
    label = str(label).strip()
    if not targets or not label:
        return False
    if label == PAIR_LABEL and not remove:
        if len(targets) != 2 or targets[0] is targets[1] or targets[0].frame != targets[1].frame:
            raise ValueError("Select exactly two distinct daughter cells in the same frame for this label.")
        if any(getattr(cell, "label_pair_id", "") for cell in targets):
            ids = {getattr(cell, "label_pair_id", "") for cell in targets}
            if len(ids) != 1 or "" in ids:
                raise ValueError("A cell belongs to another labelled pair. Remove its pair label first.")
    changed = any((label in parse_cell_labels(getattr(cell, "cell_labels", ()))) == remove for cell in targets)
    if label == PAIR_LABEL and not remove and not getattr(targets[0], "label_pair_id", ""):
        changed = True
    if not changed:
        return False
    pair_id = (getattr(targets[0], "label_pair_id", "") or uuid.uuid4().hex) if label == PAIR_LABEL and not remove else ""
    for cell in targets:
        labels = parse_cell_labels(getattr(cell, "cell_labels", ()))
        cell.cell_labels = tuple(item for item in labels if item != label) if remove else tuple(dict.fromkeys((*labels, label)))
        if label == PAIR_LABEL:
            cell.label_pair_id = pair_id
    return True


def populate_cell_label_menu(menu, targets, apply, parent):
    """Shared UI for initializer and both synchronized layouts."""
    from qtpy import QtCore, QtGui, QtWidgets
    labels = menu.addMenu("Add Label")
    for label in CELL_LABEL_CHOICES:
        action = labels.addAction(label)
        if label == "Abnormal Spheroid":
            pixmap = QtGui.QPixmap(48, 48)
            pixmap.fill(QtCore.Qt.transparent)
            painter = QtGui.QPainter(pixmap)
            painter.setRenderHint(QtGui.QPainter.TextAntialiasing)
            font = painter.font()
            font.setPixelSize(40)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QtGui.QColor("#ff74dc"))
            painter.drawText(pixmap.rect(), QtCore.Qt.AlignCenter, "?")
            painter.end()
            action.setIcon(QtGui.QIcon(pixmap))
            action.setIconVisibleInMenu(True)
        action.triggered.connect(lambda checked=False, value=label: apply(value, False))
        if label == PAIR_LABEL:
            action.setToolTip("Exactly two daughter cells in the same frame; does not create a lineage link.")
        elif label in BRIGHTNESS_LABEL_DESCRIPTIONS:
            action.setToolTip(BRIGHTNESS_LABEL_DESCRIPTIONS[label] +
                              " Human visual annotation, not an automatic intensity threshold.")
    def custom():
        value, accepted = QtWidgets.QInputDialog.getText(parent, "Custom cell label", "Label for selected cells:")
        if accepted and value.strip():
            apply(value.strip(), False)
    labels.addAction("Custom label…", custom)
    existing = sorted({label for cell in targets for label in parse_cell_labels(getattr(cell, "cell_labels", ()))})
    if existing:
        remove = menu.addMenu("Remove Label")
        for label in existing:
            remove.addAction(label, lambda checked=False, value=label: apply(value, True))


def hide_abnormal_center_disks(layer, cells):
    """Keep invisible hit targets, replacing disks and borders with the ? overlay."""
    import numpy as np
    if layer is None or len(layer.data) != len(cells):
        return
    mask = np.asarray([c is not None and is_abnormal_spheroid(c) for c in cells], dtype=bool)
    borders = np.array(layer.border_color, copy=True)
    previous = getattr(layer, "_studio_abnormal_borders", None)
    if previous is not None and previous.shape == borders.shape:
        restore = ~mask & (borders[:, 3] == 0)
        borders[restore] = previous[restore]
    base = borders.copy()
    if previous is not None and previous.shape == base.shape:
        keep = mask & (base[:, 3] == 0)
        base[keep] = previous[keep]
    layer._studio_abnormal_borders = base
    borders[mask, 3] = 0
    if not np.array_equal(layer.border_color, borders):
        layer.border_color = borders
    faces = np.array(layer.face_color, copy=True)
    faces[mask, 3] = 0
    if not np.array_equal(layer.face_color, faces):
        layer.face_color = faces


def sync_abnormal_markers(viewer, cells, scale, *, visible=True, color_for_cell=None):
    """Text overlay shares the real centers, without changing their pick IDs."""
    import numpy as np
    name = "Abnormal spheroid markers"
    marked = [c for c in cells if is_abnormal_spheroid(c)]
    positions = np.asarray([(c.z, c.y, c.x) for c in marked], dtype=np.float32).reshape(-1, 3)
    layer = viewer.layers[name] if name in viewer.layers else None
    if not len(positions) or not visible:
        if layer is not None:
            if layer.visible:
                from ..runtime.runtime_diagnostics import record_event
                record_event("abnormal_markers_hidden", previous_count=len(layer.data),
                             marker_count=len(positions), centers_visible=visible)
            layer.visible = False
        return
    colors = ['#ff74dc'] * len(marked)
    if color_for_cell is not None:
        colors = ['#' + ''.join(f'{round(v * 255):02x}' for v in color_for_cell(c, alpha=1.)[:3])
                  for c in marked]
    properties = {"marker": ["?"] * len(marked), "family_color": colors}
    if layer is None:
        layer = viewer.add_points(positions, name=name, scale=scale, size=1,
            face_color="transparent", border_color="transparent",
            properties=properties,
            text={"string": "{marker}", "size": 18, "color": {"feature": "family_color"}, "anchor": "center",
                  "blending": "translucent_no_depth"},
            blending="translucent_no_depth")
        layer.editable = False
        layer.mode = "pan_zoom"
    else:
        if (not np.array_equal(layer.data, positions)
                or not np.array_equal(layer.properties.get("family_color"), colors)):
            from ..ui.napari_updates import update_points
            update_points(layer, positions, properties=properties, scale=scale)
        if not np.array_equal(layer.scale, scale):
            layer.scale = scale
    if not layer.visible:
        layer.visible = True
    # Text has its own GL state, independent of the transparent hit markers.
    if layer.text.blending != "translucent_no_depth":
        layer.text.blending = "translucent_no_depth"
    if viewer.layers[-1] is not layer:
        viewer.layers.move(list(viewer.layers).index(layer), len(viewer.layers))


def uses_lineage_color(cell):
    """Family color is display metadata, not evidence of a reviewed link."""
    return bool(getattr(cell, "manual_lineage_linked", False)
                or getattr(cell, "lineage_color_mode", "") == "family")


def annotation_color(cell):
    if uses_lineage_color(cell):
        color = getattr(cell, "lineage_color_rgb", None)
        if color is not None and len(color) == 3 and all(math.isfinite(v) for v in color):
            return tuple(max(0.0, min(1.0, float(v))) for v in color)
    category = str(getattr(cell, "object_category", "") or "").strip()
    if category:
        hue = int.from_bytes(hashlib.sha256(category.casefold().encode("utf-8")).digest()[:4], "big") / 2**32
        return colorsys.hsv_to_rgb(hue, 0.72, 1.0)
    return UNMARKED_COLOR
