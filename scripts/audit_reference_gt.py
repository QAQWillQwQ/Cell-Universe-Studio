#!/usr/bin/env python3
"""Audit two GT libraries without confusing diagnostics with annotations.

No data changes by default. --prune-studio archives confirmed diagnostics,
removes only those files from the requested Studio library and rebuilds its
existing manifest. The original library is always read only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import zipfile

_status_path = Path(__file__).resolve().parents[1] / "src/celluniverse_napari_app/annotations/annotation_status.py"
_status_spec = importlib.util.spec_from_file_location("studio_annotation_status", _status_path)
_status = importlib.util.module_from_spec(_status_spec)
_status_spec.loader.exec_module(_status)
annotation_status = _status.annotation_status


def _fold(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def diagnostic_reason(fields: list[str]) -> str:
    """Positive diagnostic signatures, not just a folder-name blacklist."""
    names = {_fold(name) for name in fields}
    signatures = (
        ({"predictioncsv", "matched", "miss", "detected"}, "algorithm frame evaluation metrics"),
        ({"assignedgt", "nearestgt", "assigneddistance"}, "predicted center matching diagnostic"),
        ({"pairrank", "assignmentclass", "assignedgta"}, "predicted pair conflict diagnostic"),
        ({"preferredthreshold", "rmsstandard", "rmshigh"}, "threshold comparison diagnostic"),
        ({"aratiomedian", "variant", "maximumoverlapfraction"}, "shape evaluation summary"),
        ({"rmslogaxiserror", "outputname", "centerdistancescaledpx"}, "shape evaluation targets"),
        ({"yamlpath", "yamlsha256", "outputpath"}, "YAML runtime history index"),
        ({"originaloutputrelativepath", "currentoutputrelativepath"}, "algorithm output history index"),
        ({"recordgroup", "configrelativepath", "metricbasis"}, "algorithm results history index"),
        ({"configpath", "detected", "matched", "validationrecord"}, "algorithm validation history index"),
        ({"rankbynearestdistance", "nearestcuname", "gtdistance"}, "GT to algorithm distance comparison"),
        ({"rankbynearestdistance", "nearestcuname", "nearestdistance"}, "GT to algorithm distance comparison"),
        ({"pointtype", "displayname", "colorname"}, "mixed GT and candidate diagnostic points"),
        ({"delayedparentlabel", "childlabel", "originalparentx"}, "GT correction change log, not an annotation table"),
    )
    return next((reason for required, reason in signatures if required <= names), "")


def _frame(value: str) -> int | None:
    stem = Path(value.replace("\\", "/")).stem
    for pattern in (r"(?:^|[^a-z0-9])(?:frame|timepoint|time|tp)[\s_.-]*(\d+)(?=$|[^0-9])",
                    r"(?:^|[^a-z0-9])t[\s_.-]*(\d+)(?=$|[^0-9])"):
        match = re.search(pattern, stem, re.I)
        if match:
            return int(match[1])
    match = re.search(r"(\d+)$", stem)
    if match:
        return int(match[1])
    numbers = re.findall(r"\d+", stem)
    return int(numbers[-1]) if numbers else None


def _unfinished(relative: Path) -> bool:
    return annotation_status(relative) == "unfinished"


def inspect_csv(path: Path, root: Path) -> dict:
    relative = path.relative_to(root)
    raw = path.read_bytes()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or ())
        reason = diagnostic_reason(fields)
        lookup = {_fold(name): name for name in fields}
        axes = {axis: next((lookup[key] for key in aliases if key in lookup), "")
                for axis, aliases in {"x": ("x", "centerx"), "y": ("y", "centery"),
                                      "z": ("z", "zinterp", "zscaledforcelluniverse", "zrawslice", "zraw")}.items()}
        frame_column = lookup.get("frame", "")
        file_column = lookup.get("file", lookup.get("sourcefile", ""))
        rows, valid, frames = 0, 0, set()
        for row in reader:
            rows += 1
            if reason or not all(axes.values()):
                continue
            try:
                if not all(math.isfinite(float(row.get(axes[axis], ""))) for axis in "xyz"):
                    continue
            except (TypeError, ValueError):
                continue
            valid += 1
            frame = _frame(row.get(file_column, "")) if row.get(file_column, "") else None
            if frame is None and str(row.get(frame_column, "")).isdigit():
                frame = int(row[frame_column])
            if frame is not None:
                frames.add(frame)
        if valid and not frames:
            match = re.match(r"^[^\w]*(?:initial[_ -]*)?(\d+)(?:[_ .]|$)", path.stem, re.I)
            if match:
                frames.add(int(match[1]))
        if not rows and not reason and all(axes.values()):
            match = re.match(r"^[^\w]*(?:initial[_ -]*)?(\d+)_0cells(?![a-z0-9])", path.stem, re.I)
            if match:
                frames.add(int(match[1]))
        kind = "diagnostic" if reason else "gt" if valid or (not rows and frames) else "unknown"
    parts = relative.parts
    dataset = "/".join(parts[:2]) if parts[0] == "Dr.Pavac's Datasets" and not reason else parts[0]
    return {"path": relative.as_posix(), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
            "kind": kind, "reason": reason, "dataset": dataset, "unfinished": _unfinished(relative),
            "rows": rows, "valid_cell_rows": valid, "frames": sorted(frames), "columns": fields}


def inventory(root: Path) -> dict[str, dict]:
    root = root.resolve(strict=True)
    result = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.suffix.casefold() != ".csv":
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Linked CSV outside audit scope: {path}")
        record = inspect_csv(path, root)
        result[record["path"]] = record
    return result


def summarize(records: dict[str, dict]) -> dict:
    datasets = defaultdict(lambda: {"csv_files": 0, "frames": set(), "unfinished_csv_files": 0, "unfinished_frames": set()})
    for item in records.values():
        if item["kind"] != "gt":
            continue
        dataset = datasets[item["dataset"]]
        dataset["csv_files"] += 1
        dataset["frames"].update(item["frames"])
        if item["unfinished"]:
            dataset["unfinished_csv_files"] += 1
            dataset["unfinished_frames"].update(item["frames"])
    return {"csv_files": len(records), "kinds": dict(Counter(item["kind"] for item in records.values())),
            "datasets": {key: {name: sorted(value) if isinstance(value, set) else value
                               for name, value in dataset.items()} for key, dataset in sorted(datasets.items())}}


def audit(original: Path, studio: Path) -> dict:
    left, right = inventory(original), inventory(studio)
    common = set(left) & set(right)
    left_gt, right_gt = {p for p, r in left.items() if r["kind"] == "gt"}, {p for p, r in right.items() if r["kind"] == "gt"}
    return {"schema": "studio_gt_audit_v1", "original": summarize(left), "studio": summarize(right),
            "only_original_csv": sorted(set(left) - set(right)), "only_studio_csv": sorted(set(right) - set(left)),
            "missing_gt_in_studio": sorted(left_gt - right_gt), "extra_gt_in_studio": sorted(right_gt - left_gt),
            "content_differences": sorted(p for p in common if left[p]["sha256"] != right[p]["sha256"]),
            "gt_content_differences": sorted(p for p in left_gt & right_gt if left[p]["sha256"] != right[p]["sha256"]),
            "studio_diagnostics": [r for r in right.values() if r["kind"] == "diagnostic"],
            "original_diagnostics": [r for r in left.values() if r["kind"] == "diagnostic"],
            "unknown_csv": {"original": [r for r in left.values() if r["kind"] == "unknown"],
                            "studio": [r for r in right.values() if r["kind"] == "unknown"]},
            "files": {"original": list(left.values()), "studio": list(right.values())}}


def prune_studio(original: Path, studio: Path, archive: Path) -> None:
    """Archive before deleting; no source CSV is edited or removed."""
    original, studio = original.resolve(strict=True), studio.resolve(strict=True)
    if original == studio or original.is_relative_to(studio) or studio.is_relative_to(original):
        raise ValueError("Original and Studio libraries must be disjoint")
    records = inventory(studio)
    diagnostics = [r for r in records.values() if r["kind"] == "diagnostic"]
    if not diagnostics:
        return
    if any(r["kind"] == "unknown" for r in records.values()):
        raise ValueError("Unknown CSV format needs review before pruning")
    if archive.exists():
        raise FileExistsError(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as saved:
        for item in diagnostics:
            saved.write(studio / item["path"], item["path"])
        saved.writestr("audit_records.json", json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
    with zipfile.ZipFile(archive) as saved:
        if saved.testzip() is not None:
            raise ValueError("Diagnostic archive integrity check failed")
        for item in diagnostics:
            if hashlib.sha256(saved.read(item["path"])).hexdigest() != item["sha256"]:
                raise ValueError("Diagnostic archive content differs")
    manifest_path = studio / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    keep = {name: record for name, record in records.items() if record["kind"] == "gt"}
    for item in diagnostics:
        path = studio / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Diagnostic changed during audit: {path}")
    for item in diagnostics:
        path = studio / item["path"]
        path.unlink()
        parent = path.parent
        while parent != studio:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
    manifest["files"] = [{"path": item["path"], "sha256": item["sha256"], "bytes": item["bytes"],
                          "status": annotation_status(Path(item["path"]))} for item in keep.values()]
    manifest["csv_files"] = len(keep)
    manifest["csv_bytes"] = sum(item["bytes"] for item in keep.values())
    manifest["unfinished_csv_files"] = sum(item["unfinished"] for item in keep.values())
    manifest["candidate_csv_files"] = sum(item["status"] == "candidate" for item in manifest["files"])
    manifest["providers"] = dict(sorted(Counter(Path(item["path"]).parts[0] for item in keep.values()).items()))
    manifest["note"] = "Reference GT annotations only, including unfinished drafts. Algorithm metrics, diagnostics, change logs, tuning YAML and code are excluded."
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    after = audit(original, studio)
    if after["missing_gt_in_studio"] or after["extra_gt_in_studio"] or after["gt_content_differences"]:
        raise ValueError("Pruned library does not match the source GT annotations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--studio", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--prune-studio", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.prune_studio:
        if args.archive is None:
            parser.error("--prune-studio requires --archive")
        prune_studio(args.original, args.studio, args.archive)
    report = audit(args.original, args.studio)
    report["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"files", "original_diagnostics", "studio_diagnostics"}}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
