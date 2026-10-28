#!/usr/bin/env python3
"""Create explicit read cases from local Gallery settings without changing them.

Only the generated case JSON is written. Paths remain outside the app/source
payload so another tester can supply their own datasets on Mac or Windows.
"""
import argparse
import json
from pathlib import Path


def gallery_cases() -> dict:
    from PyQt5 import QtCore
    from celluniverse_napari_app.datasets.dataset_gallery import (
        DATASET_SETTINGS_KEY, DatasetRecord, dataset_sequence_records,
        default_dataset_records, tiff_files,
    )
    from celluniverse_napari_app.datasets.dataset_ground_truth import (
        _ground_truth_sequence_directory, direct_tiff_files, find_ground_truth_path,
    )
    settings = QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
    raw = str(settings.value(DATASET_SETTINGS_KEY, "") or "")
    records = [DatasetRecord(**value) for value in json.loads(raw)] if raw else default_dataset_records()
    cases = []
    for record in records:
        for sequence in dataset_sequence_records(record):
            files = tiff_files(sequence.tiff_path)
            if not files:
                raise FileNotFoundError(f"No image TIFF for {sequence.title}: {sequence.tiff_path}")
            case = {"id": sequence.dataset_id, "image": str(files[0].resolve())}
            gt = sequence.ground_truth or find_ground_truth_path(sequence.tiff_path)
            if gt is not None:
                directory = _ground_truth_sequence_directory(gt)
                labels = direct_tiff_files(directory) if directory else []
                if not labels:
                    raise FileNotFoundError(f"No GT label TIFF in {gt}")
                case["label"] = str(labels[0].resolve())
            if sequence.geff is not None:
                case["geff"] = str(sequence.geff.resolve())
            cases.append(case)
    return {"schema": "studio_dataset_read_cases_v1", "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = gallery_cases()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"case_count": len(document["cases"]), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
