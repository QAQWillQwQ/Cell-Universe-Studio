#!/usr/bin/env python3
"""Compare historical pinned outputs after relocation without rebinding presets.

This checks migration fidelity on the supplied real TIFF, not GT accuracy.
G2 must complete a model forward pass and apply its result in every G2 run.
An optional rebuilt backend is measured separately; it never becomes a preset pin.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from celluniverse_napari_app.runtime import portable_config
from verify_cell_lumen_backend import compare_csv_files, run_backend

PRESETS = {
    "g2": "Cell_illuminate_G2GeometrySelectionRelation_20261004.1522.yaml",
    "brightness_v3": "🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v3.yaml",
}


def run_one(name, root, selected, raw, output, ml_python, binary_override=None):
    output.mkdir(parents=True, exist_ok=False)
    os.environ["CELL_GENESIS_CPP_ROOT"] = str(root)
    os.environ["CELL_GENESIS_ML_PYTHON"] = str(ml_python)
    source = portable_config.read_document(selected)
    pinned = portable_config.portable_binary(source)
    config = portable_config.materialize_config(selected, output)
    executable = binary_override or pinned
    started = time.monotonic()
    run = run_backend(name, executable, raw, config, None, output, output,
                      seed=12345, threads=1, timeout_seconds=900)
    elapsed = time.monotonic() - started
    (output / "stdout.log").write_text(run.stdout, encoding="utf-8")
    (output / "stderr.log").write_text(run.stderr, encoding="utf-8")
    workers = [json.loads(p.read_text()) for p in output.glob("neural_controller/*/worker_report.json")]
    bridges = [json.loads(p.read_text()) for p in output.glob("neural_controller/*/bridge_status.json")]
    requests = [json.loads(p.read_text()) for p in output.glob("neural_controller/*/native_request.json")]
    detail = {"name": name, "root": str(root), "selected_renamed_yaml": str(selected),
              "selected_yaml_sha256": portable_config.sha256(selected),
              "resolved_yaml": str(config), "pinned_binary": str(pinned),
              "executable": str(executable), "binary_sha256": portable_config.sha256(executable),
              "override_is_experimental_only": binary_override is not None,
              "returncode": run.returncode, "error": run.error, "elapsed_seconds": elapsed,
              "command": list(run.command), "workers": workers, "bridges": bridges,
              "csv": str(run.csv_path)}
    (output / "run_receipt.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    if run.returncode != 0 or not run.csv_path.is_file():
        raise RuntimeError(f"{name} failed; see {output}")
    if name.startswith("g2"):
        if not workers or not any(int(w.get("model_forward_calls", 0)) > 0 for w in workers):
            raise RuntimeError(f"{name} had no model forward pass")
        if not any(b.get("status") == "applied" for b in bridges):
            raise RuntimeError(f"{name} did not apply ML; baseline fallback is not a migration pass")
        if not requests:
            raise RuntimeError(f"{name} lacks a native request")
        for request in requests:
            for key in ("runtime_path", "package_manifest_path", "checkpoint_path", "normalizer_path",
                        "endpoint_marker_path", "ledger_path", "shape_settings_path", "training_domain_path"):
                if key in request and not Path(request[key]).resolve().is_relative_to(root):
                    raise RuntimeError(f"{name} escapes explicit algorithm root: {key}")
    return detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--studio-root", type=Path, required=True)
    parser.add_argument("--tiff", type=Path, required=True)
    parser.add_argument("--ml-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuilt-binary", type=Path)
    parser.add_argument("--preset", choices=tuple(PRESETS), action="append")
    args = parser.parse_args()
    reference = args.reference_root.resolve(strict=True)
    studio = args.studio_root.resolve(strict=True)
    raw = args.tiff.resolve(strict=True)
    ml_python = Path(os.path.abspath(args.ml_python.expanduser()))
    if not ml_python.is_file():
        raise FileNotFoundError(ml_python)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rebuilt = args.rebuilt_binary.resolve(strict=True) if args.rebuilt_binary else None
    os.environ["CELL_GENESIS_ML_PYTHON"] = str(ml_python)
    if "g2" in (args.preset or PRESETS):
        portable_config.discover_ml_python()
    report = {"input_tiff": str(raw), "input_sha256": portable_config.sha256(raw),
              "scope": "migration equivalence only; no GT or training; historical pins unchanged",
              "runs": [], "comparisons": []}
    # The renamed files deliberately live outside either source tree. Keep the
    # temporary folder to make saved receipts and commands directly reproducible.
    relocated = Path(tempfile.mkdtemp(prefix="studio_migration_renamed_"))
    report["relocated_yaml_directory"] = str(relocated)
    for key in args.preset or PRESETS:
        original = reference / "config/Yaml_Cell_Illuminate" / PRESETS[key]
        vendored = studio / "config/Yaml_Cell_Illuminate" / PRESETS[key]
        if portable_config.sha256(original) != portable_config.sha256(vendored):
            raise RuntimeError(f"{key} YAML bytes differ before relocation")
        selected = relocated / f"renamed_{key}.yaml"
        shutil.copyfile(vendored, selected)
        reference_run = run_one(key + "_reference", reference, selected, raw,
                                output / key / "reference", ml_python)
        print(key, "reference completed", flush=True)
        studio_run = run_one(key + "_studio", studio, selected, raw,
                             output / key / "studio", ml_python)
        print(key, "standalone completed", flush=True)
        report["runs"] += [reference_run, studio_run]
        comparison = compare_csv_files(Path(reference_run["csv"]), Path(studio_run["csv"]),
                                       absolute_tolerance=0, relative_tolerance=0)
        report["comparisons"].append({"preset": key, "kind": "historical_pinned_migration",
                                       **asdict(comparison)})
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not comparison.matches:
            raise RuntimeError(f"{key} pinned migration changed output")
        if rebuilt:
            rebuilt_run = run_one(key + "_rebuilt_experimental", studio, selected, raw,
                                  output / key / "rebuilt_experimental", ml_python, rebuilt)
            report["runs"].append(rebuilt_run)
            result = compare_csv_files(Path(reference_run["csv"]), Path(rebuilt_run["csv"]),
                                       absolute_tolerance=0, relative_tolerance=0)
            report["comparisons"].append({"preset": key, "kind": "new_backend_evidence_only",
                                           **asdict(result)})
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
