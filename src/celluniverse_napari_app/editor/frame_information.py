"""Current-frame counts for the initializer and synchronized review."""
from collections import defaultdict
import re
from pathlib import Path

from ..annotations.annotation_metadata import is_abnormal_spheroid
from ..tracking.cell_identity import node_id, parent_id


def frame_dataset_name(editor, tiff):
    declared = getattr(editor, "_lineage_dataset_name", "")
    if declared:
        return str(declared)
    directory = Path(tiff).parent
    for part in reversed(directory.parts):
        if re.fullmatch(r"pos[ _-]?\d+", part, re.IGNORECASE):
            return part
    if directory.name.lower() in {"images", "tiff", "tiffs", "frames"}:
        directory = directory.parent
    return directory.name or Path(tiff).stem


def initializer_tab_title(editor, image, source):
    source = Path(source)
    image = Path(image)
    gallery = getattr(editor, "_tab_gallery_title", "")
    dataset = frame_dataset_name(editor, image)
    if image.parent.name.isdecimal():
        # CTC directories 01 and 02 identify sequences within a dataset.
        sequence = image.parent.name
        name = gallery if gallery and not gallery.isdecimal() else image.parent.parent.name
        return f"{name} · {sequence}"
    if gallery:
        return gallery
    if source == image and dataset == image.parent.name and not re.fullmatch(r"pos[ _-]?\d+", dataset, re.I):
        return source.stem
    return dataset


def frame_information(dataset, frame, cells, previous):
    normal = [cell for cell in cells if not is_abnormal_spheroid(cell)]
    abnormal = len(cells) - len(normal)
    previous_ids = {node_id(cell) for cell in previous if not is_abnormal_spheroid(cell)}
    daughters = defaultdict(set)
    pairs = defaultdict(list)
    for cell in normal:
        parent, child = parent_id(cell), node_id(cell)
        if parent and child and parent in previous_ids and child not in previous_ids:
            daughters[parent].add(child)
        if getattr(cell, "category", "") == "split" and getattr(cell, "pair_id", ""):
            pairs[cell.pair_id].append(cell)
    mothers = {parent for parent, children in daughters.items() if len(children) >= 2}
    divisions = len(mothers) + sum(
        len(pair) == 2 and not any(parent_id(cell) in mothers for cell in pair)
        for pair in pairs.values()
    )
    parts = [dataset, f"Frame {frame}", f"{len(normal)} cell" + ("s" if len(normal) != 1 else "")]
    if divisions:
        parts.append(f"{divisions} division" + ("s" if divisions != 1 else ""))
    if abnormal:
        parts.append(f"{abnormal} abnormal spheroid" + ("s" if abnormal != 1 else ""))
    return " · ".join(parts)
