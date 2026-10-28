"""Explicit read-only dataset acceptance, never an inference or save fallback.

Cases live outside the app and contain paths selected by the tester. One image
and label volume per case are fully decoded; GEFF node arrays are read in full.
Reports do not claim that all frames or real GPU presentation were exercised.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


def _array_summary(value) -> dict:
    import numpy as np
    array = np.ascontiguousarray(value)
    return {"shape": list(array.shape), "dtype": array.dtype.str,
            "sha256": hashlib.sha256(memoryview(array).cast("B")).hexdigest()}


def _tiff_summary(filename: str, *, labels=False) -> dict:
    import numpy as np
    import tifffile
    path = Path(filename).expanduser().resolve(strict=True)
    with tifffile.TiffFile(path) as tif:
        # Some TIFF versions return an int rather than an enum for this tag.
        compression = int(tif.pages[0].compression)
        array = tif.asarray()  # No OpenCV fallback may hide an absent decoder.
    if array.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D TIFF stack: {path}")
    result = {"path": str(path), "compression": compression, **_array_summary(array)}
    if labels:
        from ..datasets.dataset_ground_truth import _label_centers_zyx
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"GT label TIFF must contain integer IDs: {path}")
        centers, ids = _label_centers_zyx(array)
        result.update(objects=len(ids), centers=_array_summary(centers), ids=_array_summary(ids))
    return result


def verify_dataset_reads(document: dict, *, progress=None) -> dict:
    if document.get("schema") != "studio_dataset_read_cases_v1":
        raise ValueError("Unknown dataset acceptance cases format")
    cases = document.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset acceptance requires at least one explicit case")
    results, seen = [], set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"]:
            raise ValueError("Each dataset acceptance case needs an ID")
        name = case["id"]
        if name in seen:
            raise ValueError("Duplicate dataset acceptance case: " + name)
        seen.add(name)
        if not case.get("image") and not case.get("geff"):
            raise ValueError("A dataset case must include an image TIFF or GEFF")
        if progress:
            progress(name)
        result = {"id": name}
        try:
            for key in ("image", "label"):
                if case.get(key):
                    result[key] = _tiff_summary(case[key], labels=key == "label")
            if case.get("geff"):
                from ..datasets.biohub_data import read_geff_points
                path = Path(case["geff"]).expanduser().resolve(strict=True)
                data = read_geff_points(path)
                result["geff"] = {"path": str(path), "nodes": len(data.node_ids),
                                  "points": _array_summary(data.points_tzyx),
                                  "ids": _array_summary(data.node_ids), "scale": list(data.scale_tzyx)}
        except Exception as exc:
            raise RuntimeError(f"Dataset read case {name} failed: {type(exc).__name__}: {exc}") from exc
        results.append(result)
    return {"schema": "studio_dataset_read_acceptance_v1", "status": "passed",
            "frozen": bool(getattr(sys, "frozen", False)), "cases": results,
            "scope": "One full image and label TIFF per case; full GEFF node arrays. No files changed, no inference or GPU test."}


def compare_dataset_reads(expected: dict, actual: dict) -> None:
    if (expected.get("status") != "passed" or actual.get("status") != "passed"
            or not expected.get("cases") or expected.get("cases") != actual.get("cases")):
        raise RuntimeError("Packaged dataset reads differ from the verified source results")


def run_dataset_read_test(arguments: list[str]) -> int:
    if len(arguments) != 5 or arguments[1] != "--cases" or arguments[3] != "--report":
        raise ValueError("Expected --studio-dataset-read-test --cases PATH --report PATH")
    destination = Path(arguments[4]).expanduser().absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        document = json.loads(Path(arguments[2]).read_text(encoding="utf-8"))
        report = verify_dataset_reads(document, progress=lambda name: print("[dataset read] " + name, flush=True))
    except Exception as exc:
        report = {"schema": "studio_dataset_read_acceptance_v1", "status": "failed",
                  "frozen": bool(getattr(sys, "frozen", False)), "error": str(exc),
                  "error_type": type(exc).__name__}
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "case_count": len(report.get("cases", []))}), flush=True)
    return 0 if report["status"] == "passed" else 1
