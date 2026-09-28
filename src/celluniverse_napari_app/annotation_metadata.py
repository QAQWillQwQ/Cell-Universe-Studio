"""Object annotations are independent of biological lineage state."""

import colorsys
import hashlib
import math


OBJECT_CATEGORY_CHOICES = ("Unknown Spheroid", "Non-cell Object", "Debris", "Imaging Artifact", "Cell")
UNMARKED_COLOR = (0.58, 0.60, 0.64)


def annotation_color(cell):
    if getattr(cell, "manual_lineage_linked", False):
        color = getattr(cell, "lineage_color_rgb", None)
        if color is not None and len(color) == 3 and all(math.isfinite(v) for v in color):
            return tuple(max(0.0, min(1.0, float(v))) for v in color)
    category = str(getattr(cell, "object_category", "") or "").strip()
    if category:
        hue = int.from_bytes(hashlib.sha256(category.casefold().encode("utf-8")).digest()[:4], "big") / 2**32
        return colorsys.hsv_to_rgb(hue, 0.72, 1.0)
    return UNMARKED_COLOR
