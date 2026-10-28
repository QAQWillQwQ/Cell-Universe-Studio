#!/usr/bin/env python3
"""Check a relocated explicit G2 candidate against a saved real-frame reference.

This is execution and migration evidence only. It never promotes the candidate,
trains a model, uses GT for inference, or changes any preset.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import tempfile

import yaml

from celluniverse_napari_app.runtime import portable_config
from native_portability_verify_migration import PRESETS, run_one
from prepare_platform_presets import Resources, validate_document
from verify_cell_lumen_backend import compare_csv_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm-root", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True,
                        help="JSON output from prepare_platform_presets.py")
    parser.add_argument("--reference-report", type=Path, required=True,
                        help="Existing native_portability_verify_migration.py report.json")
    parser.add_argument("--ml-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.algorithm_root.resolve(strict=True)
    candidates = json.loads(args.candidate_report.read_text(encoding="utf-8"))
    resources = Resources(root)
    for path in candidates["candidates"].values():
        validate_document(yaml.safe_load(Path(path).read_text(encoding="utf-8")), resources)
    report = json.loads(args.reference_report.read_text(encoding="utf-8"))
    reference = next(run for run in report["runs"] if run["name"] == "g2_reference")
    raw = Path(report["input_tiff"]).resolve(strict=True)
    if portable_config.sha256(raw) != report["input_sha256"]:
        raise ValueError("Reference TIFF changed")
    selected = Path(tempfile.mkdtemp(prefix="studio_platform_renamed_")) / "relocated_candidate.yaml"
    shutil.copyfile(candidates["candidates"][PRESETS["g2"]], selected)
    output = args.output.resolve()
    run = run_one("g2_platform_candidate", root, selected, raw, output,
                  args.ml_python.expanduser().absolute())
    comparison = compare_csv_files(Path(reference["csv"]), Path(run["csv"]),
                                   absolute_tolerance=0, relative_tolerance=0)
    receipt = {
        "scope": "One real frame; execution and numeric equivalence only. No GT accuracy or "
                 "cross-platform validation. Candidate remains UNVERIFIED.",
        "source_reference_report": str(args.reference_report.resolve()),
        "reference_report_sha256": portable_config.sha256(args.reference_report),
        "reference_csv_sha256": portable_config.sha256(Path(reference["csv"])),
        "input_sha256": report["input_sha256"],
        "candidate_resource_hashes_verified": len(candidates["candidates"]),
        "run": run, "comparison": asdict(comparison),
    }
    (output / "comparison.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    if not comparison.matches:
        raise SystemExit("Candidate differs from historical reference; see comparison.json")


if __name__ == "__main__":
    main()
