"""Trace the existing alpha masks into geometry for native glass shapes.

This produces containment paths, not a retouched image or rendered effect.
The original artwork and the earlier liquid animation stay untouched.
"""
from pathlib import Path
import hashlib
import json

import cv2


def main():
    root = Path(__file__).resolve().parents[1] / "src/celluniverse_napari_app/resources"
    source = root / "startup_clear"
    output = root / "startup_growing"
    output.mkdir(exist_ok=True)
    rows = []
    hashes = {}
    for index in range(2):
        path = source / f"row_{index}_alpha.png"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (941, 1672):
            raise ValueError(f"Unexpected glyph mask: {path}")
        binary = (mask >= 128).astype("uint8") * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        # Includes inner counters (holes), not just the outer silhouette.
        outlines = [cv2.approxPolyDP(c, .45, True).reshape(-1, 2).tolist()
                    for c in contours if abs(cv2.contourArea(c)) >= 3]
        x, y, w, h = cv2.boundingRect(binary)
        rows.append({"bounds": [x, y, w, h], "contours": outlines})
    document = {"schema": 1, "size": [1672, 941], "rows": rows,
                "fill_rule": "even_odd", "source_sha256": hashes,
                "note": "Alpha geometry only; native SwiftUI draws the glass material."}
    path = output / "glyph_paths.json"
    path.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    print(f"Wrote {path.name}: {sum(len(c) for row in rows for c in row['contours'])} vertices")


if __name__ == "__main__":
    main()
