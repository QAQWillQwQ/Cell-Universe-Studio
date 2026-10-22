#!/usr/bin/env python3
"""Copy a selected CSV library byte for byte; never migrate tuning YAML/code.

The explicit source is user data, not an algorithm resource or build dependency.
The installed app reads this snapshot; edits belong in writable user folders.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "src/celluniverse_napari_app/resources/ground_truth"
_audit_spec = importlib.util.spec_from_file_location("studio_reference_gt_audit", Path(__file__).with_name("audit_reference_gt.py"))
_audit = importlib.util.module_from_spec(_audit_spec)
_audit_spec.loader.exec_module(_audit)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_library(source: Path, destination: Path) -> dict:
    source, destination = source.resolve(strict=True), destination.resolve()
    if source == destination or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Source and snapshot must be separate directories")
    files = sorted(p for p in source.rglob("*") if p.is_file() and not p.name.startswith(".") and p.suffix.casefold() == ".csv")
    if not files:
        raise ValueError("No CSV files found; existing snapshot was not changed")
    candidates = []
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError(f"Linked CSV is outside the requested copy scope: {path}")
        item = _audit.inspect_csv(path, source)
        if item["kind"] == "unknown":
            raise ValueError(f"Unknown CSV schema needs review before migration: {path.relative_to(source)}")
        if item["kind"] == "gt":
            candidates.append(path)
    files = candidates
    if not files:
        raise ValueError("No GT annotation CSV files found; diagnostics were not copied")
    records = []
    names = set()
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError(f"Linked CSV is outside the requested copy scope: {path}")
        relative = path.relative_to(source)
        if relative.as_posix().casefold() in names:
            raise ValueError(f"Case-insensitive filename conflict: {relative}")
        names.add(relative.as_posix().casefold())
        target = destination / relative
        if target.is_symlink() or not target.resolve().is_relative_to(destination):
            raise ValueError(f"Snapshot destination leaves its library: {relative}")
        expected = sha256(path)
        if target.exists() and sha256(target) != expected:
            raise ValueError(f"Snapshot file differs; no overwrite without review: {relative}")
        records.append({"path": relative.as_posix(), "sha256": expected, "bytes": path.stat().st_size,
                        "status": "unfinished" if any(re.search(r"(?:^|[^a-z])(unfinished|incomplete|drafts?)(?:$|[^a-z])", part.casefold()) for part in relative.parts[:-1]) else "reference"})
    for record in records:
        relative = Path(record["path"])
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source / relative, target)
        if sha256(target) != record["sha256"] or sha256(source / relative) != record["sha256"]:
            raise RuntimeError(f"Source or copy changed during migration: {relative}")
    # Absolute author machine paths deliberately do not enter the portable file.
    report = {"schema": "studio_reference_gt_v1", "source_directory_name": source.name,
              "note": "Reference GT annotations only, including unfinished drafts. Algorithm metrics, diagnostics, change logs, tuning YAML and code are excluded.",
              "csv_files": len(records), "csv_bytes": sum(item["bytes"] for item in records),
              "unfinished_csv_files": sum(item["status"] == "unfinished" for item in records),
              "providers": dict(sorted(Counter(Path(item["path"]).parts[0] for item in records).items())),
              "files": records}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()
    report = copy_library(args.source, args.destination)
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
