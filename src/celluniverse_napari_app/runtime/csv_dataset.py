"""Dataset bindings for annotation CSVs and immutable Studio checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def run_manifest(source):
    from .run_layout import run_path
    for directory in Path(source).parents:
        marker = run_path(directory, "studio_session_input.json")
        if marker.is_file():
            try:
                value = json.loads(marker.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if isinstance(value, dict) and value.get("schema") == "cell_universe_assisted_v1":
                return directory, value
    return None


def run_dataset_binding(source):
    source = Path(source)
    run = run_manifest(source)
    if run is None:
        receipt = source.with_suffix(".assisted.json")
        if receipt.is_file():
            try:
                info = json.loads(receipt.read_text(encoding="utf-8"))
                if (isinstance(info, dict) and info.get("session_dir")
                        and hashlib.sha256(source.read_bytes()).hexdigest() == info.get("csv_sha256")):
                    run = run_manifest(Path(info["session_dir"]) / source.name)
            except (ValueError, OSError, TypeError):
                pass
    if run:
        name, folder = run[1].get("dataset"), run[1].get("input_dir")
        if name and isinstance(folder, str) and Path(folder).is_absolute():
            return name, Path(folder)
    return None


def managed_csv(source):
    path = Path(source)
    if path.suffix.casefold() != ".csv" or not path.is_file():
        return False
    from ..algorithms.detection_csv import detector_sidecar
    if detector_sidecar(path) is not None or run_manifest(path):
        return True
    receipt = path.with_suffix(".assisted.json")
    if receipt.is_file():
        try:
            value = json.loads(receipt.read_text(encoding="utf-8"))
            return bool(isinstance(value, dict) and value.get("session_dir") and value.get("csv_sha256"))
        except (ValueError, OSError):
            pass
    return False


def check_loaded_acquisition(source, rows, volume_paths):
    """Check explicit bindings even when the user opens annotations on an existing viewer."""
    declared = {value for row in rows if (value := row.get("datasetTiffFolder"))}
    names = {value.strip().casefold() for row in rows if (value := row.get("datasetName"))}
    if len(declared) > 1 or len(names) > 1:
        raise ValueError("The cell records refer to different datasets or TIFF acquisitions.")
    if declared:
        folder = Path(declared.pop())
    else:
        binding = run_dataset_binding(source)
        if binding is None:
            return
        _, folder = binding
    if folder.is_absolute() and folder.is_dir():
        actual = {Path(volume).parent.resolve() for volume in volume_paths}
        if actual != {folder.resolve()}:
            raise ValueError(f"This CSV belongs to the TIFF acquisition in {folder}. "
                             "Open it from Cell Initializer to load its matching images.")
