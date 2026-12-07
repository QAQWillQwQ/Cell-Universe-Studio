"""Carry native ellipsoid units through an unchanged-row reconciliation.

FineShape currently copies representative CSV rows; it does not refit those
ellipsoids. Their calibration may be inherited only while that contract holds.
"""
from __future__ import annotations

from collections import defaultdict, deque
import csv
import hashlib
import json
import math
from pathlib import Path

SCHEMA = "studio_reconciled_output_calibration_v1"
SIDECAR_NAME = "reconciled_cells.calibration.json"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not fields or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError("Malformed CSV cannot establish output calibration")
    return fields, rows


def _evidence(source_csv: Path, output_csv: Path, source_scale: float,
              raw: Path, summary_path: Path, expected_raw_sha256: str | None = None) -> dict:
    source, output, raw, summary = [Path(p).resolve() for p in (source_csv, output_csv, raw, summary_path)]
    scale = float(source_scale)
    if not math.isfinite(scale) or scale <= 0 or source == output:
        raise ValueError("Invalid source calibration for reconciled cells")
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        values = {row["key"]: row["value"] for row in csv.DictReader(stream)}
    if Path(values.get("source", "")).resolve() != raw:
        raise ValueError("FineShape calibration summary belongs to another TIFF")
    actual_scale = float(values.get("model_z_scale", "nan"))
    if not math.isfinite(actual_scale) or not math.isclose(actual_scale, scale, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(
            f"FineShape used model z scale {actual_scale:g}, but native ellipsoids require {scale:g}. "
            "Rerun FineShape with the verified native output calibration."
        )
    source_fields, source_rows = _csv(source)
    output_fields, output_rows = _csv(output)
    if source_fields != output_fields:
        raise ValueError("Reconciled CSV fields differ from the native source")
    # Compare every original value, including centers, all axes, rotations,
    # frame and identity. This is stricter than covariance equivalence and also
    # prevents a duplicate output from borrowing the same source row twice.
    available = defaultdict(deque)
    for index, row in enumerate(source_rows, 1):
        available[tuple(row[field] for field in source_fields)].append(index)
    source_indices = []
    for row in output_rows:
        matches = available[tuple(row[field] for field in source_fields)]
        if not matches:
            raise ValueError("Reconciled CSV changed or duplicated a native row; its geometry calibration cannot be inherited")
        source_indices.append(matches.popleft())
    raw_sha256 = _sha(raw)
    if expected_raw_sha256 is not None and raw_sha256 != expected_raw_sha256:
        raise ValueError("TIFF no longer matches the native run receipt")
    return dict(
        schema=SCHEMA, derivation="unchanged_native_row_subset",
        source_csv=str(source), source_csv_sha256=_sha(source),
        output_csv=str(output), output_csv_sha256=_sha(output),
        raw=str(raw), raw_sha256=raw_sha256,
        summary=str(summary), summary_sha256=_sha(summary),
        source_rows=len(source_rows), output_rows=len(output_rows),
        source_row_indices=source_indices,
        center_z_units="raw_tiff_index", ellipsoid_axes_units="native_scaled_xyz",
        output_z_scale=scale,
    )


def record_reconciled_calibration(source_csv: Path, output_csv: Path,
                                  source_scale: float, raw: Path, *,
                                  expected_raw_sha256: str | None = None) -> Path:
    output = Path(output_csv).resolve()
    evidence = _evidence(source_csv, output, source_scale, raw,
                         output.parent / "summary.csv", expected_raw_sha256)
    sidecar = output.parent / SIDECAR_NAME
    temporary = sidecar.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    temporary.replace(sidecar)
    return sidecar


def verified_reconciled_scale(output_csv: Path, source_csv: Path,
                              source_scale: float, raw: Path, *, relocated: bool = False) -> float:
    output = Path(output_csv).resolve()
    sidecar = output.parent / SIDECAR_NAME
    recorded = json.loads(sidecar.read_text(encoding="utf-8"))
    expected = _evidence(source_csv, output, source_scale, raw, output.parent / "summary.csv")
    if relocated:
        # Studio moves the complete run from temporary storage to Algorithm Outputs.
        # All four file digests and the verified source-row subset still have to match.
        for key in ("output_csv", "source_csv", "summary"):
            if Path(recorded[key]).name != Path(expected[key]).name:
                raise ValueError("FineShape evidence refers to different files")
            recorded[key] = expected[key]
    if recorded != expected:
        raise ValueError("Reconciled CSV no longer matches its calibration receipt")
    return expected["output_z_scale"]
