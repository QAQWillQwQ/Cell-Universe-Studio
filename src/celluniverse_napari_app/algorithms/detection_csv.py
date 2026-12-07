"""Reopen Studio single-frame detector CSVs using their run evidence."""
from dataclasses import dataclass
import csv
import io
import json
import math
from pathlib import Path
import re

from .auto_detection_receipt import FINISH_FILE, START_FILE, SCHEMA
from .output_calibration import SIDECAR_NAME, verified_reconciled_scale, _sha


@dataclass(frozen=True)
class DetectionCsv:
    raw: Path
    output_z_scale: float


def native_output_z_scale(path, receipt, output, *, recorded_path=None):
    """Read units from the executed final stage, including baseline and ML branches."""
    recorded_path = recorded_path or path
    expected_csv = receipt.get("output_csv")
    if expected_csv and Path(expected_csv).resolve() == recorded_path.resolve():
        expected_hash = receipt.get("output_csv_sha256")
        if expected_hash and _sha(path) != expected_hash:
            raise ValueError("Cell Lumen CSV no longer matches its run receipt")
    if receipt.get("status") == "applied" and receipt.get("evidence_valid") and expected_csv and Path(expected_csv).resolve() == recorded_path.resolve():
        if not expected_hash:
            raise ValueError("Cell Lumen CSV no longer matches its run receipt")
        evidence = receipt.get("evidence_dir")
        if evidence:
            request = json.loads((Path(evidence) / "native_request.json").read_text())
            if receipt.get("raw") and Path(request["raw"]).resolve() != Path(receipt["raw"]).resolve():
                raise ValueError("Cell Lumen calibration evidence belongs to another TIFF")
            if request.get("checkpoint_sha256") != receipt.get("checkpoint_sha256"):
                raise ValueError("Cell Lumen calibration evidence belongs to another model")
            scale = float(request["physical_z_scale"])
            if math.isfinite(scale) and scale > 0:
                return scale
            raise ValueError("Cell Lumen output calibration is invalid")
    if output:
        # These are emitted by the actual standalone run, after runtime
        # profile resolution. A neural request on its own does not prove
        # what a failed/abstained run ultimately wrote.
        declared_outputs = re.findall(r"^CSV output: (.+)$", output, re.MULTILINE)
        datasets = list(re.finditer(
            r"^\[CellLumen Dataset\].*?\beffective_z_scaling=([0-9.eE+\-]+)",
            output, re.MULTILINE,
        ))
        if declared_outputs and Path(declared_outputs[-1].strip()).resolve() == recorded_path.resolve() and datasets:
            last_dataset = datasets[-1]
            final_output = output[last_dataset.end():]
            refined = re.findall(
                r"^\[CellLumen FinalImageShapeRefine\].*?\boutput_z_scale=([0-9.eE+\-]+)",
                final_output, re.MULTILINE,
            )
            if refined:
                scale = float(refined[-1])
                if math.isfinite(scale) and scale > 0:
                    return scale
            # No shape stage: the resolved config and actual detector
            # dataset record together establish the baseline units. This
            # covers unmodified brightness profiles without any ML.
            enabled = re.findall(r"^finalImageShapeRefineEnabled:\s*([01])\s*$", output[:last_dataset.start()], re.MULTILINE)
            if enabled and enabled[-1] == "0":
                scale = float(last_dataset.group(1))
                if math.isfinite(scale) and scale > 0:
                    return scale
    raise ValueError(
        "Cell Lumen CSV has no verified output calibration. Keep its run receipt "
        "or complete current-run log; the viewer calibration cannot determine inference units."
    )


def detector_sidecar(path, fields=None):
    """Identify only a detector's own output in this directory."""
    has_native_fields = fields is not None and "annotationZScale" not in fields
    looks_native = has_native_fields and ("minorRadius" in fields or path.name == "cells.csv" or "__cell_lumen__" in path.name)
    if path.name == "reconciled_cells.csv":
        sidecar = path.parent / SIDECAR_NAME
        if sidecar.exists() or has_native_fields:
            return sidecar
    receipt = path.parent / FINISH_FILE
    if receipt.is_file():
        try:
            info = json.loads(receipt.read_text(encoding="utf-8"))
            if Path(info.get("output_csv", "")).name == path.name:
                return receipt
        except (ValueError, AttributeError, TypeError):
            pass
        if looks_native:
            raise ValueError(f"The detector receipt does not identify this native CSV: {path.name}")
    elif looks_native and (path.parent / START_FILE).exists():
        raise ValueError("This detector run has no completed output receipt.")
    elif has_native_fields and (path.name == "cells.csv" or "__cell_lumen__" in path.name) and {
        "name", "z", "majorRadius", "bRadius", "minorRadius"
    }.issubset(fields):
        raise ValueError("This native detector CSV needs its original run receipt and TIFF. "
                         "Open it in its run folder or open the separate Editable cells.csv.")
    return None


def verified_detection_csv(path, fields, *, csv_digest=None):
    path = Path(path).resolve()
    sidecar = detector_sidecar(path, fields)
    if sidecar is None:
        return None
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        declared = Path(record["output_csv"])
        raw = Path(record["raw"])
        if not raw.is_absolute() or declared.name != path.name:
            raise ValueError("The detection receipt refers to another CSV or TIFF.")
        if (csv_digest or _sha(path)) != record["output_csv_sha256"]:
            raise ValueError("The detection CSV no longer matches its recorded SHA256.")
        if sidecar.name == SIDECAR_NAME:
            original = Path(record["source_csv"])
            if original.parent == declared.parent:
                source = path.parent / original.name
            elif original.parent == declared.parent.parent:
                source = path.parent.parent / original.name
            elif (declared.parent.parent.name == "fine_shape" and
                  original.parent == declared.parent.parent.parent):
                # Studio keeps each refinement under fine_shape/<run>/.
                source = path.parent.parent.parent / original.name
            else:
                raise ValueError("The FineShape source is outside the saved detection run.")
            scale = verified_reconciled_scale(path, source, record["output_z_scale"], raw, relocated=True)
        else:
            if record.get("schema") != SCHEMA or record.get("evidence_valid") is not True:
                raise ValueError("This detection has no verified final output.")
            if _sha(raw) != record["pins"].get(str(raw)):
                raise ValueError("The TIFF no longer matches the detector's SHA256.")
            if "output_z_scale" in record:
                scale = float(record["output_z_scale"])
                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError("The saved native Z calibration is invalid.")
            else:
                output = ""
                if record.get("status") == "applied" and record.get("evidence_dir"):
                    local_evidence = Path(record["evidence_dir"]).relative_to(declared.parent)
                    if ".." in local_evidence.parts:
                        raise ValueError("Invalid native calibration evidence path.")
                    record["evidence_dir"] = str(path.parent / local_evidence)
                else:
                    logs = [item for item in (path.parent / "logs").glob("CellLumen_*.log") if not item.name.startswith("._")]
                    if (path.parent / "worker.log").is_file():
                        logs.append(path.parent / "worker.log")
                    matches = []
                    for log in logs:
                        contents = log.read_text(encoding="utf-8", errors="replace")
                        if f"Input frame: {raw}" in contents.splitlines() and f"CSV output: {declared}" in contents.splitlines():
                            matches.append(contents)
                    if len(matches) != 1:
                        raise ValueError("This detector CSV needs its matching native log to recover the ellipsoid Z units.")
                    output = matches[0]
                scale = native_output_z_scale(path, record, output, recorded_path=declared)
        return DetectionCsv(raw.resolve(), scale)
    except (OSError, ValueError, AttributeError, TypeError, KeyError) as exc:
        raise ValueError(f"Could not verify the TIFF and ellipsoid calibration for {path.name}: {exc}") from exc


def write_editable_detection(editor, source):
    """Save the complete single-frame detection, before any optional GT display filter."""
    from ..annotations.gt_save_transaction import save_files
    from ..editor.frame_information import frame_dataset_name
    from ..editor.initial_state_tool import prepare_gallery_result_csv, resolve_csv_columns

    with source.open(encoding="utf-8-sig", newline="") as stream:
        headers = csv.DictReader(stream).fieldnames or []
    if "datasetName" in headers and "datasetTiffFolder" in headers:
        return None
    raw = Path(editor._auto_detect_input_path or editor.volume_path).resolve()
    scale = editor.z_display_scale()
    binding = verified_detection_csv(source, headers)
    if binding is None:
        # Frozen review files are verified against the active TIFF before the
        # GUI accepts them. Their saved rows may already use Studio geometry.
        if "minorRadius" in headers and "cRadius" not in headers:
            binding = DetectionCsv(raw, editor._native_output_z_scale(source))
    records, fields, rows = prepare_gallery_result_csv(source, [raw], scale, allow_empty=True, _detector=binding)
    if len(records) != len(rows):
        raise ValueError("Some detection rows do not belong to the active TIFF.")
    source_columns = resolve_csv_columns(fields)
    geometry = {source_columns[role] for role in ("a", "b", "c", "display_c", "z", "z_raw", "z_scaled", "theta_x", "theta_y", "theta_z")
                if role in source_columns}
    fields = [field for field in fields if field not in geometry]
    fields = list(dict.fromkeys([*fields, "file", "frame", "name", "x", "y", "z", "aRadius", "bRadius", "cRadius",
                                "displayZ", "displayCRadius", "theta_x", "theta_y", "theta_z", "annotationZScale",
                                "datasetName", "datasetTiffFolder", "autoLineageReviewStatus"]))
    name = frame_dataset_name(None, raw)
    if name.isdecimal():
        name = raw.parent.parent.name
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields, extrasaction="ignore")
    writer.writeheader()
    for _index, cell in records:
        writer.writerow(dict(rows[cell.source_csv_row], file=raw.name, frame=cell.frame, name=cell.name,
                             x=cell.x, y=cell.y, z=cell.z * scale, aRadius=cell.a, bRadius=cell.b,
                             cRadius=cell.c * scale, displayZ=cell.z, displayCRadius=cell.c,
                             theta_x=cell.theta_x, theta_y=cell.theta_y, theta_z=cell.theta_z,
                             annotationZScale=scale, datasetName=name, datasetTiffFolder=str(raw.parent),
                             autoLineageReviewStatus="not_reviewed"))
    target = Path(editor._auto_detect_csv or source).parent / "Editable cells.csv"
    save_files({target: stream.getvalue().encode("utf-8")}, expected={target: None})
    return target
