import csv
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from celluniverse_napari_app.algorithms.auto_detection_receipt import FINISH_FILE, SCHEMA
from celluniverse_napari_app.algorithms.detection_csv import verified_detection_csv, write_editable_detection
from celluniverse_napari_app.algorithms.output_calibration import record_reconciled_calibration
from celluniverse_napari_app.editor.initial_state_tool import prepare_gallery_result_csv
from celluniverse_napari_app.runtime.csv_dataset import managed_csv
from celluniverse_napari_app.tracking.lineage_selection import inspect_csv_selection


@pytest.fixture
def detector(tmp_path):
    raw = tmp_path / "Pos4" / "SPIMA" / "SPIMA_t031.tif"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"frame 31")
    source = tmp_path / "saved run" / "cells.csv"
    source.parent.mkdir()
    source.write_text("name,x,y,z,majorRadius,bRadius,minorRadius\ncell,8,9,12,12,8,4\n")
    record = dict(schema=SCHEMA, raw=str(raw), evidence_valid=True, output_csv=str(source),
                  output_csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  pins={str(raw): hashlib.sha256(raw.read_bytes()).hexdigest()}, output_z_scale=4.)
    (source.parent / FINISH_FILE).write_text(json.dumps(record))
    return source, raw


def test_digest_and_exact_acquisition(detector, tmp_path):
    source, raw = detector
    selection = inspect_csv_selection([source], for_generation=False)
    assert (selection.dataset_name, selection.frames, selection.tiff_folder) == ("Pos4", (31,), raw.parent)
    duplicate = tmp_path / "another" / raw.name
    duplicate.parent.mkdir()
    duplicate.write_bytes(raw.read_bytes())
    with pytest.raises(ValueError, match="another TIFF"):
        prepare_gallery_result_csv(source, [duplicate], 7)
    raw.write_bytes(b"modified TIFF")
    with pytest.raises(ValueError, match="SHA256"):
        inspect_csv_selection([source], for_generation=False)
    source.write_text(source.read_text().replace("cell,8", "cell,7"))
    with pytest.raises(ValueError, match="CSV no longer matches"):
        inspect_csv_selection([source], for_generation=False)


def test_portable_editable_copy_and_relocated_receipts(detector, tmp_path):
    source, raw = detector
    reconciled = source.parent / "fine_shape" / "cells__fine_shape" / "reconciled_cells.csv"
    reconciled.parent.mkdir(parents=True)
    shutil.copyfile(source, reconciled)
    (reconciled.parent / "summary.csv").write_text(f"key,value\nsource,{raw}\nmodel_z_scale,4\n")
    record_reconciled_calibration(source, reconciled, 4., raw)
    moved = tmp_path / "Run on external drive"
    source.parent.rename(moved)
    source, reconciled = moved / source.name, moved / "fine_shape" / "cells__fine_shape" / reconciled.name
    native = prepare_gallery_result_csv(source, [raw], 4)[0][0][1]
    filtered = prepare_gallery_result_csv(reconciled, [raw], 4)[0][0][1]
    assert (native.z, native.c) == (filtered.z, filtered.c) == (12., 1.)
    assert managed_csv(source) and managed_csv(reconciled)
    output = write_editable_detection(SimpleNamespace(_auto_detect_input_path=raw, _auto_detect_csv=source,
                                                      z_display_scale=lambda: 4.), reconciled)
    assert not managed_csv(output)
    separate = tmp_path / "portable.csv"
    output.rename(separate)
    with separate.open() as stream:
        row = next(csv.DictReader(stream))
    assert (row["datasetName"], row["datasetTiffFolder"], row["autoLineageReviewStatus"]) == ("Pos4", str(raw.parent), "not_reviewed")
    copy = prepare_gallery_result_csv(separate, [raw], 4)[0][0][1]
    assert (copy.x, copy.y, copy.z, copy.a, copy.b, copy.c) == (native.x, native.y, native.z, native.a, native.b, native.c)
    source.write_text(source.read_text().replace("cell,8", "cell,7"))
    with pytest.raises(ValueError, match="reconciled|Reconciled"):
        verified_detection_csv(reconciled, ("minorRadius",))


def test_damaged_receipt_never_falls_back_to_filename(detector):
    source, raw = detector
    (source.parent / FINISH_FILE).write_text("{")
    with pytest.raises(ValueError, match="receipt"):
        inspect_csv_selection([source], for_generation=False)
