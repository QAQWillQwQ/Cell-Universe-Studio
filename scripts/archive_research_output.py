#!/usr/bin/env python3
"""Archive the completed October 2026 development sessions, without deleting data.

Dry run by default. Only the named historical artifacts below are eligible.
Installed apps, package candidates, build caches and user annotations stay put.
Old receipts remain byte for byte intact; manifest.json maps their old paths.
Stop any process writing these sessions before --apply. No process is killed.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import re

G2_REPORTS = {
    "frozen_pos3_execution_and_gt_20261015.json",
    "frozen_pos8_f100_execution_and_gt_20261015.json",
    "unseen_failure_audit_20261015.html", "unseen_failure_comparison_20261015.png",
    "unseen_gt_inventory_20261015.json", "unseen_packaged_batch_progress_20261015.json",
    "unseen_packaged_evaluation_20261015.json",
}
G2_SCRIPTS = {
    "evaluate_frozen_pos3_20261015.py", "evaluate_unseen_packaged_20261015.py",
    "plot_unseen_failures_20261015.py", "run_unseen_packaged_20261015.py",
    "write_unseen_audit_20261015.py",
}
NATIVE_NAMES = {
    "native_migration_python_probe.json", "native_migration_real_f5_brightness",
    "native_migration_real_f5_brightness.log", "native_migration_real_f5_g2",
    "native_migration_real_f5_g2.log", "native_migration_real_f5_g2_verified",
    "native_migration_real_f5_g2_verified.log", "native_platform_candidates.json",
    "native_platform_g2_real_f5", "native_portability_build.log",
    "native_portability_smoke", "native_portability_smoke_verified",
    "standalone_environment_check.json", "standalone_source_runtime_probe.json",
    "standalone_audit", "standalone_hayes_pos1_f1f2_20261015",
}
REPLAY_NAMES = {
    "replay_responsiveness_build.log", "replay_responsiveness_delivery.json",
    "replay_review_build.log", "replay_review_delivery.json", "replay_review_tests.log",
}


def category(path: Path) -> str | None:
    name = path.name
    if name in G2_REPORTS:
        return "packaged_g2_20261015/reports"
    if name in G2_SCRIPTS or re.fullmatch(r"frozen_g2_\w+_driver\.(py|log)", name):
        return "packaged_g2_20261015/legacy_drivers"
    if re.fullmatch(r"frozen_g2_pos\d+_f\d+(?:_[a-z]+)?_20261015", name):
        return "packaged_g2_20261015/runs"
    if name in NATIVE_NAMES:
        return "native_migration_20261015"
    if name in REPLAY_NAMES:
        return "replay_20261013"
    return None


def inventory(path: Path) -> list[dict]:
    """Hash regular files and preserve empty directories; never follow symlinks."""
    if path.is_symlink():
        raise ValueError(f"Refusing to relocate a symlink: {path}")
    records = []
    for item in [path, *sorted(path.rglob("*"))] if path.is_dir() else [path]:
        if item.is_symlink():
            raise ValueError(f"Refusing to relocate a symlink: {item}")
        relative = str(item.relative_to(path))
        if item.is_dir():
            records.append({"path": relative, "kind": "directory"})
        elif item.is_file():
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            records.append({"path": relative, "kind": "file", "bytes": item.stat().st_size,
                            "sha256": digest.hexdigest()})
        else:
            raise ValueError(f"Unsupported file type: {item}")
    return records


def make_plan(root: Path) -> list[dict]:
    root = root.resolve(strict=True)
    plan = []
    for source in sorted(root.iterdir()):
        group = category(source)
        if group is None:
            continue
        target = root / "experiments" / group / source.name
        if os.path.lexists(target):
            raise FileExistsError(f"Archive destination already exists: {target}")
        for parent in target.parents:
            if parent == root:
                break
            if parent.is_symlink():
                raise ValueError(f"Archive parent must not be a symlink: {parent}")
        plan.append({"source": str(source), "destination": str(target),
                     "inventory": inventory(source), "status": "planned"})
    return plan


def write_json(path: Path, document: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def apply_plan(plan: list[dict], receipt: Path) -> dict:
    # Fail before the first move if a source changed after planning.
    for entry in plan:
        if inventory(Path(entry["source"])) != entry["inventory"]:
            raise ValueError(f"Source changed; stop its writer first: {entry['source']}")
        if os.path.lexists(entry["destination"]):
            raise FileExistsError(entry["destination"])
    receipt.mkdir(parents=True, exist_ok=False)
    report = {"schema": "studio_research_archive_v1", "status": "moving",
              "policy": "No deletion. Original receipt contents are unchanged. Resolve old path prefixes using entries.",
              "entries": plan}
    manifest = receipt / "manifest.json"
    write_json(manifest, report)
    try:
        for entry in plan:
            source, target = Path(entry["source"]), Path(entry["destination"])
            target.parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(target):
                raise FileExistsError(target)
            source.rename(target)
            entry["status"] = "moved"
            write_json(manifest, report)
            if inventory(target) != entry["inventory"]:
                raise ValueError(f"Verification failed after move: {target}")
            entry["status"] = "verified"
            write_json(manifest, report)
        report["status"] = "verified"
    except Exception as exc:
        report["status"] = "interrupted"
        report["error"] = str(exc)
        # Keep originals and manifest for recovery; never discard failed evidence.
        raise
    finally:
        write_json(manifest, report)
    links = "\n".join(
        f'<tr><td>{html.escape(Path(e["source"]).name)}</td>'
        f'<td><a href="{html.escape(os.path.relpath(e["destination"], receipt))}">'
        f'{html.escape(os.path.relpath(e["destination"], receipt.parent))}</a></td></tr>'
        for e in plan
    )
    (receipt / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Studio research archive</title>'
        '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;background:#f6f8fc;color:#192436}'
        'td{padding:9px;border-bottom:1px solid #ddd}a{color:#075ea8}</style>'
        '<h1>Studio research archive</h1><p>Historical scripts are evidence, not maintained entry points. '
        'Use scripts/verify_packaged_detection.py for new execution checks. Original logs and receipts '
        'retain their old absolute paths; manifest.json maps each old prefix to its new location.</p>'
        '<p>The Oct 15 unseen batch was interrupted. Files present here do not certify a completed '
        '29-frame assessment. No training or inference ran during this archive.</p>'
        '<p><a href="manifest.json">Full SHA256 inventory and relocation map</a></p><table>' + links + '</table>',
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "output")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    plan = make_plan(args.output)
    print(json.dumps({"items": len(plan), "files": sum(i["kind"] == "file" for e in plan for i in e["inventory"]),
                      "moves": [{k: e[k] for k in ("source", "destination")} for e in plan]}, indent=2))
    if args.apply and plan:
        result = apply_plan(plan, args.output.resolve() / "experiments" / "archive_20261017")
        print(result["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
