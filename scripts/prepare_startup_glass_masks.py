"""Prepare optical containment data; the supplied artwork stays byte identical.

This is an asset preparation step, never a startup dependency. Alpha components
separate the two handwritten rows even where their bounding boxes overlap.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "src/celluniverse_napari_app/resources/startup_clear"


def main():
    source = ART / "glass_title.png"
    rgba = np.asarray(Image.open(source).convert("RGBA"))
    alpha = rgba[:, :, 3]
    components, _ = ndimage.label(alpha > 180)
    row_masks = [np.zeros(alpha.shape, dtype=bool) for _ in range(2)]
    records = []
    for index, region in enumerate(ndimage.find_objects(components), 1):
        if region is None:
            continue
        part = components[region] == index
        if int(part.sum()) < 800:
            continue  # Detached export speckles are not glass vessels.
        y, x = np.nonzero(part)
        row = int(float(np.median(y + region[0].start)) > 600)
        row_masks[row][region] |= part
        records.append({"row": row, "pixels": int(part.sum()),
                        "bounds": [region[1].start, region[0].start,
                                   region[1].stop, region[0].stop]})
    boxes = []
    native = np.zeros(alpha.shape, dtype=np.float64)
    for row, core in enumerate(row_masks):
        y, x = np.nonzero(core)
        if not len(x):
            raise ValueError("Both title rows must have nonempty vessels")
        boxes.append([int(x.min()) - 4, int(y.min()) - 4,
                      int(x.max() - x.min()) + 9, int(y.max() - y.min()) + 9])
        edge = ndimage.binary_dilation(core, iterations=1) * alpha / 255.0
        native = np.maximum(native, edge)
        fill = ndimage.gaussian_filter(ndimage.binary_erosion(core, iterations=2).astype(float), .65)
        fill = np.minimum(fill, edge)
        Image.fromarray(np.uint8(np.clip(fill * 255, 0, 255)), "L").save(ART / f"row_{row}_alpha.png")
    mask = np.full(rgba.shape, 255, dtype=np.uint8)
    mask[:, :, 3] = np.uint8(np.clip(native * 255, 0, 255))
    Image.fromarray(mask, "RGBA").save(ART / "vessel_mask.png")
    metadata = {"source": "Transparent Glass “Cell Universe Studio” Logo.png",
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "size": [int(rgba.shape[1]), int(rgba.shape[0])], "chambers": boxes,
                "components": records,
                "note": "Original artwork unchanged. Masks are alpha containment data, not rendered progress frames."}
    (ART / "artwork.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
