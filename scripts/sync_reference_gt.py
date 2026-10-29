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
import zipfile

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


def _archive_previous(destination: Path, archive: Path, records: list[dict]) -> None:
    """Keep exact old bytes before replacing a managed reference snapshot."""
    archive = archive.expanduser().resolve()
    if archive == destination or archive.is_relative_to(destination):
        raise ValueError("Archive must be outside the active reference library")
    if archive.exists():
        raise FileExistsError(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as saved:
        for record in records:
            saved.write(destination / record["path"], record["path"])
        saved.write(destination / "manifest.json", "previous_manifest.json")
        saved.writestr("RESTORE.txt", "These CSVs were retired from the active reference snapshot.\n"
                      "Extract into a separate folder to review or recover them. Do not replace the\n"
                      "current manifest with previous_manifest.json: it describes the entire old library.\n"
                      "Source annotation files were never modified. SHA256 values are in receipt.json.\n")
        saved.writestr("receipt.json", json.dumps({"schema": "studio_reference_gt_retired_v1", "files": records},
                                               indent=2, ensure_ascii=False) + "\n")
    with zipfile.ZipFile(archive) as saved:
        if saved.testzip() is not None:
            raise ValueError("Retired GT archive integrity check failed")
        for record in records:
            if hashlib.sha256(saved.read(record["path"])).hexdigest() != record["sha256"]:
                raise ValueError(f"Retired GT archive content differs: {record['path']}")


def copy_library(source: Path, destination: Path, *, refresh: bool = False,
                 archive: Path | None = None) -> dict:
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
    observed = {}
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
        observed[target] = target.read_bytes() if target.exists() else None
        if not refresh and observed[target] is not None and hashlib.sha256(observed[target]).hexdigest() != expected:
            raise ValueError(f"Snapshot file differs; no overwrite without review: {relative}")
        records.append({"path": relative.as_posix(), "sha256": expected, "bytes": path.stat().st_size,
                        "status": _audit.annotation_status(relative)})
    actual = {path.relative_to(destination).as_posix(): path for path in destination.rglob("*")
              if path.is_file() and not path.name.startswith(".") and path.suffix.casefold() == ".csv"}
    wanted = {record["path"] for record in records}
    actual_folded = {name.casefold(): name for name in actual}
    for name in wanted:
        existing_name = actual_folded.get(name.casefold())
        if existing_name is not None and existing_name != name:
            raise ValueError(f"Case-only snapshot rename needs manual review: {existing_name} -> {name}")
    retired_names = sorted(set(actual) - wanted)
    changed_names = sorted(record["path"] for record in records
                           if record["path"] in actual and sha256(actual[record["path"]]) != record["sha256"])
    replace_names = sorted(set(retired_names) | set(changed_names))
    if retired_names and not refresh:
        raise ValueError("Snapshot contains retired or unlisted CSVs; review with --refresh --archive before replacing its manifest")
    old_payloads = {}
    if replace_names:
        if archive is None:
            raise ValueError("Refreshing changed or retired GT requires --archive to preserve previous bytes")
        if archive.resolve().is_relative_to(source):
            raise ValueError("Archive must be outside the source annotation library")
        manifest_path = destination / "manifest.json"
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("schema") != "studio_reference_gt_v1":
            raise ValueError("Unknown snapshot manifest; review before refreshing")
        managed = {record["path"]: record for record in previous.get("files", ())}
        retired_records = []
        for name in replace_names:
            path = actual[name]
            if path.is_symlink() or not path.resolve().is_relative_to(destination):
                raise ValueError(f"Snapshot destination leaves its library: {name}")
            data = path.read_bytes()
            old_payloads[path] = data
            record = managed.get(name, {})
            if record.get("sha256") != hashlib.sha256(data).hexdigest() or record.get("bytes") != len(data):
                raise ValueError(f"Unmanaged or edited snapshot CSV needs manual review: {name}")
            retired_records.append(dict(record, reason="replaced" if name in changed_names else "retired upstream"))
        _archive_previous(destination, archive, retired_records)
    # Absolute author machine paths deliberately do not enter the portable file.
    report = {"schema": "studio_reference_gt_v1", "source_directory_name": source.name,
              "note": "Reference annotation snapshots only, including unfinished drafts and unverified lineage candidates. Reference is an inventory status, not scientific validation; original NeedsReview and Predicted names are preserved. Algorithm metrics, diagnostics, change logs, tuning YAML and code are excluded.",
              "csv_files": len(records), "csv_bytes": sum(item["bytes"] for item in records),
              "unfinished_csv_files": sum(item["status"] == "unfinished" for item in records),
              "candidate_csv_files": sum(item["status"] == "candidate" for item in records),
              "providers": dict(sorted(Counter(Path(item["path"]).parts[0] for item in records).items())),
              "files": records}
    # Reuse the same checked write/rollback transaction as the editor. The
    # script loads this stdlib-only module directly, so no GUI install is needed.
    transaction_path = ROOT / "src/celluniverse_napari_app/annotations/gt_save_transaction.py"
    spec = importlib.util.spec_from_file_location("studio_reference_transaction", transaction_path)
    transaction = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transaction)
    writes, expected = {}, dict(observed)
    expected.update(old_payloads)
    for record in records:
        relative = Path(record["path"])
        data = (source / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise RuntimeError(f"Source changed during migration: {relative}")
        target = destination / relative
        existing = observed[target]
        if existing != data:
            writes[target] = data
    manifest_path = destination / "manifest.json"
    expected[manifest_path] = manifest_path.read_bytes() if manifest_path.exists() else None
    writes[manifest_path] = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    transaction.save_files(writes, removals=[actual[name] for name in retired_names], expected=expected)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--refresh", action="store_true",
                        help="Match the authoritative source, archiving only unchanged managed old copies")
    parser.add_argument("--archive", type=Path,
                        help="New ZIP outside the libraries for retired or replaced snapshot CSVs")
    args = parser.parse_args()
    report = copy_library(args.source, args.destination, refresh=args.refresh, archive=args.archive)
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
