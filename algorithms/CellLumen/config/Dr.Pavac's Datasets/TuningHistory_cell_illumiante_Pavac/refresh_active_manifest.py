#!/usr/bin/env python3
"""Refresh evidence links for the active Pavac tuning branches.

This script never evaluates detections and never invents result numbers. It only
records exact YAML paths written by Cell Lumen into run.log. Missing persistent
evidence stays explicit so a temporary experiment cannot be mistaken for an
archived result.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from pathlib import Path


ARCHIVE = Path(__file__).resolve().parent
OUTPUT = Path(
    "/Volumes/T9/🦠Cell Universe/🟣Output/⚡️CellLumen_AllRun🧪/"
    "❇️Pavac_Dataset"
)
ACTIVE_DIRS = ("08_pos7&8", "09_unified&pos5", "10_original_lowQ")
ACTIVE_ENTRY_POINTS = (
    ARCHIVE.parent / "CellLuminate_pavac_ComprehensiveBest",
    ARCHIVE.parent / "Original_LowQuiality_Dataset" / "Cell_illuminate_yaml",
    ARCHIVE.parent / "Pos7",
    ARCHIVE.parent / "Pos8",
)
ACTIVE_ENTRY_FILES = (
    ARCHIVE / "01_best_history" / "CellLuminate_DensityTailRouting_08042026.1313.yaml",
    ARCHIVE / "01_best_history" / "CellLuminate_RecallDensityShape_08042026.1204.yaml",
    ARCHIVE / "01_best_history" / "⚜️DensityValleySupport_08012026.2254.yaml",
)
CONFIG_RE = re.compile(r"^Config file:\s*(.+?)\s*$", re.MULTILINE)
BASE_RE = re.compile(r"^\s*base_config\s*:\s*(.+?)\s*$", re.MULTILINE)
FRAME_RESULT_RE = re.compile(
    r"^frame=(\d+)\s+gt=(\d+)\s+detected=(\d+)\s+matched=(\d+)\s+"
    r"missing=(\d+)\s+extra=(\d+)"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def yaml_metadata(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    match = BASE_RE.search(text)
    base = match.group(1).strip().strip("'\"") if match else ""
    version_match = re.search(r"(?:^|_)(v\d{3})(?:_|\.)", path.name)
    version = version_match.group(1) if version_match else ""
    return version, base


def collect_yamls() -> list[Path]:
    paths: set[Path] = set()
    for dirname in ACTIVE_DIRS:
        paths.update((ARCHIVE / dirname).glob("*.yaml"))
    for root in ACTIVE_ENTRY_POINTS:
        if root.exists():
            paths.update(root.glob("*.yaml"))
    paths.update(path for path in ACTIVE_ENTRY_FILES if path.exists())
    return sorted(paths)


def run_log_config(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    match = CONFIG_RE.search(text)
    return match.group(1).strip() if match else ""


def load_verified_frame_results() -> dict[tuple[str, str], tuple[str, str]]:
    """Load only frame metrics that are present in saved validation files."""
    verified: dict[tuple[str, str], tuple[str, str]] = {}

    unified_root = OUTPUT / "Regression" / "20260804_unified_v002_all30"
    unified_validation = unified_root / "validation_all30.txt"
    if unified_validation.exists():
        datasets = iter(("pos0", "pos1", "pos7", "pos8"))
        dataset = next(datasets)
        for line in unified_validation.read_text(encoding="utf-8", errors="replace").splitlines():
            match = FRAME_RESULT_RE.match(line)
            if match:
                frame, gt, detected, matched, missing, extra = match.groups()
                leaf = f"Regression/20260804_unified_v002_all30/{dataset}_f{int(frame):03d}"
                metrics = (
                    f"gt={gt};detected={detected};matched={matched};"
                    f"missing={missing};extra={extra}"
                )
                verified[("PAVAC_unified_v002_density_tail_routing_20260804.yaml", leaf)] = (
                    metrics,
                    "Regression/20260804_unified_v002_all30/validation_all30.txt",
                )
            elif line.startswith("summary "):
                try:
                    dataset = next(datasets)
                except StopIteration:
                    pass

    formal_root = OUTPUT / "Diagnostics" / "20260804_pos78_v040_density_fcb_formal"
    for dataset, filename in (("pos7", "pos7_validation.log"), ("pos8", "pos8_validation.log")):
        validation = formal_root / filename
        if not validation.exists():
            continue
        for line in validation.read_text(encoding="utf-8", errors="replace").splitlines():
            match = FRAME_RESULT_RE.match(line)
            if not match:
                continue
            frame, gt, detected, matched, missing, extra = match.groups()
            leaf = f"Diagnostics/20260804_pos78_v040_density_fcb_formal/{dataset}_f{int(frame):03d}"
            metrics = (
                f"gt={gt};detected={detected};matched={matched};"
                f"missing={missing};extra={extra}"
            )
            verified[("PAVAC_pos78_v040_generalized_recall_shape_candidate_20260804.yaml", leaf)] = (
                metrics,
                f"Diagnostics/20260804_pos78_v040_density_fcb_formal/{filename}",
            )
    return verified


def main() -> None:
    yamls = collect_yamls()
    by_name: dict[str, list[Path]] = defaultdict(list)
    for yaml_path in yamls:
        by_name[yaml_path.name].append(yaml_path)

    persistent: dict[Path, list[Path]] = defaultdict(list)
    if OUTPUT.exists():
        for log_path in OUTPUT.rglob("run.log"):
            config = run_log_config(log_path)
            if not config:
                continue
            basename = Path(config).name
            matches = by_name.get(basename, [])
            if len(matches) == 1:
                persistent[matches[0]].append(log_path.parent)

    temporary: dict[Path, list[Path]] = defaultdict(list)
    verified = load_verified_frame_results()
    tmp_root = Path("/private/tmp")
    if tmp_root.exists():
        tmp_dirs = [
            path
            for path in tmp_root.iterdir()
            if path.is_dir()
            and ("original" in path.name.lower() or "pavac" in path.name.lower())
        ]
        for tmp_dir in tmp_dirs:
            for log_path in tmp_dir.rglob("run.log"):
                config = run_log_config(log_path)
                if not config:
                    continue
                basename = Path(config).name
                matches = by_name.get(basename, [])
                if len(matches) == 1:
                    temporary[matches[0]].append(log_path.parent)

    rows: list[dict[str, str]] = []
    for yaml_path in yamls:
        version, base = yaml_metadata(yaml_path)
        archive_path = relative_or_absolute(yaml_path, ARCHIVE)
        common = {
            "yaml_path": archive_path,
            "version_id": version,
            "yaml_sha256": sha256(yaml_path),
            "base_config": base,
        }
        evidence_rows = []
        evidence_rows.extend(
            ("persistent_run_log", path) for path in sorted(set(persistent[yaml_path]))
        )
        evidence_rows.extend(
            ("temporary_run_log", path) for path in sorted(set(temporary[yaml_path]))
        )
        if not evidence_rows:
            rows.append(
                {
                    **common,
                    "evidence": "unmapped",
                    "output_path": "",
                    "result_metrics": "",
                    "validation_record": "",
                    "notes": "No exact persistent or current temporary run.log mapping found.",
                }
            )
            continue
        for evidence, output_path in evidence_rows:
            root = OUTPUT if evidence == "persistent_run_log" else Path("/private/tmp")
            output_value = relative_or_absolute(output_path, root)
            metrics, validation_record = verified.get(
                (yaml_path.name, output_value), ("", "")
            )
            rows.append(
                {
                    **common,
                    "evidence": evidence,
                    "output_path": output_value,
                    "result_metrics": metrics,
                    "validation_record": validation_record,
                    "notes": (
                        "Exact Config file path recorded by run.log. Saved validation proves listed metrics."
                        if evidence == "persistent_run_log" and metrics
                        else "Exact Config file path recorded by run.log. Metrics require a separate validation record."
                        if evidence == "persistent_run_log"
                        else "Temporary evidence only; do not cite as a permanent archived output."
                    ),
                }
            )

    manifest = ARCHIVE / "ACTIVE_YAML_OUTPUT_MANIFEST.csv"
    columns = (
        "yaml_path",
        "version_id",
        "yaml_sha256",
        "base_config",
        "evidence",
        "output_path",
        "result_metrics",
        "validation_record",
        "notes",
    )
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    mapped_yamls = {path for path, outputs in persistent.items() if outputs}
    temporary_yamls = {path for path, outputs in temporary.items() if outputs}
    unmapped_yamls = [
        path for path in yamls if path not in mapped_yamls and path not in temporary_yamls
    ]
    coverage = ARCHIVE / "ACTIVE_YAML_COVERAGE.md"
    with coverage.open("w", encoding="utf-8") as handle:
        handle.write("# Active Pavac YAML evidence coverage\n\n")
        handle.write("Generated by `refresh_active_manifest.py`. Result numbers are never inferred.\n\n")
        handle.write(f"- YAML files inspected: {len(yamls)}\n")
        handle.write(f"- YAML with persistent run.log mapping: {len(mapped_yamls)}\n")
        handle.write(f"- YAML with temporary run.log mapping only: {len(temporary_yamls - mapped_yamls)}\n")
        handle.write(f"- YAML without exact output mapping: {len(unmapped_yamls)}\n")
        handle.write(f"- Persistent output leaf directories mapped: {sum(len(set(v)) for v in persistent.values())}\n\n")
        handle.write("## Why a YAML is marked unmapped\n\n")
        handle.write(
            "`unmapped` means no mounted persistent output `run.log` names the exact YAML, "
            "and no matching current `/private/tmp` run remains. It does not mean the config "
            "was never tested. Original low-quality experiments were mostly temporary and "
            "their directories are no longer present. Renamed standalone entry points may "
            "have verified aggregate evidence in `VERIFIED_ACTIVE_RESULTS.csv`, but still "
            "remain unmapped here when the saved run log records a different historical "
            "filename. No output path or metric is reconstructed from memory.\n\n"
        )
        handle.write("## Unmapped YAML\n\n")
        for path in unmapped_yamls:
            handle.write(f"- `{relative_or_absolute(path, ARCHIVE)}`\n")


if __name__ == "__main__":
    main()
