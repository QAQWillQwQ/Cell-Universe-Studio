#!/usr/bin/env python3
"""Run portable single-frame presets from a frozen App, without per-frame scripts.

This is a developer execution probe, not GUI, GT accuracy or Store certification.
The source resolver prepares the config; the App supplies native and ML runtimes.
Output must be a NEW directory. Model training and YAML edits are never performed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from celluniverse_napari_app.runtime import portable_config
from verify_cell_lumen_backend import compare_csv_files, run_backend


@dataclass(frozen=True)
class BundleLayout:
    bundle: Path
    base: Path
    algorithms: Path
    worker: Path


def bundle_layout(bundle: Path) -> BundleLayout:
    bundle = bundle.expanduser().resolve(strict=True)
    if (bundle / "Contents").is_dir():
        base, worker = bundle / "Contents/Frameworks", bundle / "Contents/MacOS/CellGenesisWorker"
    else:
        base, worker = bundle / "_internal", bundle / "CellGenesisWorker.exe"
    root = base / "algorithms/CellLumen"
    if not worker.is_file() or not root.is_dir():
        raise ValueError("Not a standalone Studio bundle with algorithms and CellGenesisWorker. "
                         "The local launcher App requires an external Python and is not supported by this probe.")
    if not root.resolve().is_relative_to(bundle) or not worker.resolve().is_relative_to(bundle):
        raise ValueError("Bundled runtime cannot point outside the selected application")
    return BundleLayout(bundle, base, root, worker)


@contextmanager
def frozen_resolution(layout: BundleLayout):
    """Mirror the frozen resolver only in this single-threaded CLI, then restore it."""
    missing = object()
    saved = {key: getattr(sys, key, missing) for key in ("frozen", "_MEIPASS", "executable")}
    env_keys = ("CELL_GENESIS_CPP_ROOT", "CELLUNIVERSE_CPP_ROOT", "CELL_GENESIS_ML_PYTHON",
                "CELLUNIVERSE_PYTHON", "CELL_GENESIS_CELL_LUMEN_BINARY")
    env = {key: os.environ.get(key) for key in env_keys}
    try:
        for key in env_keys:
            os.environ.pop(key, None)
        os.environ["CELL_GENESIS_CPP_ROOT"] = str(layout.algorithms)
        sys.frozen, sys._MEIPASS, sys.executable = True, str(layout.base), str(layout.worker)
        portable_config._probe_python.cache_clear()
        yield
    finally:
        portable_config._probe_python.cache_clear()
        for key, value in saved.items():
            if value is missing:
                delattr(sys, key)
            else:
                setattr(sys, key, value)
        for key, value in env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def case_id(tiff: Path) -> str:
    # Two positions often both contain t005.tif. Do not merge their outputs.
    stem = re.sub(r"[^a-zA-Z0-9_.-]", "_", tiff.stem)[:60] or "frame"
    return stem + "_" + hashlib.sha256(str(tiff.resolve()).encode()).hexdigest()[:12]


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def controller_receipts(output: Path) -> list[dict]:
    records = []
    for folder in sorted((output / "neural_controller").glob("*")):
        if not folder.is_dir():
            continue
        record = {"directory": str(folder), "worker": {}, "bridge": {}}
        for key, name in (("worker", "worker_report.json"), ("bridge", "bridge_status.json")):
            path = folder / name
            if path.is_file():
                record[key] = json.loads(path.read_text(encoding="utf-8"))
        records.append(record)
    return records


def ml_was_applied(controllers: list[dict]) -> bool:
    # The forward call and applied status must belong to the SAME invocation.
    return any(c["worker"].get("status") == "completed"
               and c["worker"].get("model_forward_calls", 0) > 0
               and c["bridge"].get("status") == "applied" for c in controllers)


def run_case(layout: BundleLayout, preset: Path, tiff: Path, output: Path, *,
             seed: int, threads: int, timeout: float, require_ml: bool,
             reference: Path | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"input": str(tiff), "preset": str(preset), "passed": False,
              "status": "running", "require_ml": require_ml}
    write_json(output / "report.json", report)
    try:
        report.update(input_sha256=portable_config.sha256(tiff),
                      preset_sha256=portable_config.sha256(preset),
                      worker_sha256=portable_config.sha256(layout.worker))
        with frozen_resolution(layout):
            document = portable_config.read_document(preset)
            if "hayes_demo" in document:
                raise ValueError("Hayes needs the sequence runner and replay receipts, not a single-frame probe")
            binary = portable_config.portable_binary(document)
            if binary is None:
                raise ValueError("This probe requires an explicit portable runtime binding")
            if not binary.resolve().is_relative_to(layout.bundle):
                raise ValueError("Resolved native backend is outside the selected bundle")
            config = portable_config.materialize_config(preset, output)
            report.update(binary=str(binary), binary_sha256=portable_config.sha256(binary),
                          resolved_config=str(config), resolved_config_sha256=portable_config.sha256(config))
            run = run_backend("packaged", binary, tiff, config, None, output, output,
                              seed=seed, threads=threads, timeout_seconds=timeout)
        (output / "stdout.log").write_text(run.stdout, encoding="utf-8")
        (output / "stderr.log").write_text(run.stderr, encoding="utf-8")
        controllers = controller_receipts(output)
        report.update(command=list(run.command), returncode=run.returncode, error=run.error,
                      csv=str(run.csv_path), controllers=controllers, ml_applied=ml_was_applied(controllers))
        if run.error or run.returncode != 0 or not run.csv_path.is_file():
            raise ValueError(run.error or f"Detection failed or CSV absent (exit {run.returncode})")
        with run.csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        if not rows or not rows[0]:
            raise ValueError("Detection CSV has no header")
        report.update(csv_sha256=portable_config.sha256(run.csv_path), detections=len(rows) - 1)
        if require_ml and not report["ml_applied"]:
            raise ValueError("ML execution was required, but no matched worker and bridge confirm it was applied")
        if reference:
            comparison = compare_csv_files(reference, run.csv_path, absolute_tolerance=0, relative_tolerance=0)
            report.update(reference_csv=str(reference), reference_sha256=portable_config.sha256(reference),
                          comparison=asdict(comparison))
            if not comparison.matches:
                raise ValueError("Exact reference CSV comparison failed")
        report.update(passed=True, status="completed")
    except Exception as exc:
        report.update(status="failed", error=str(exc))
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(output / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--preset", type=Path, required=True, help="Bundled YAML name or external movable YAML path")
    parser.add_argument("--tiff", type=Path, action="append", required=True, help="Repeat for multiple inputs")
    parser.add_argument("--output", type=Path, required=True, help="New run directory; existing data is never overwritten")
    parser.add_argument("--require-ml", action="store_true", help="Fail on brightness fallback; use for eligible G2 inputs")
    parser.add_argument("--reference-csv", type=Path, help="Exact numeric comparison, single TIFF only; never an inference input")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if args.threads < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("threads and timeout must be positive")
    if args.reference_csv and len(args.tiff) != 1:
        parser.error("reference-csv is only supported with one TIFF")
    try:
        layout = bundle_layout(args.bundle)
        preset = args.preset.expanduser()
        if len(preset.parts) == 1 and not preset.is_file():
            preset = layout.algorithms / "config/Yaml_Cell_Illuminate" / preset
        preset = preset.resolve(strict=True)
        tiffs = [path.expanduser().resolve(strict=True) for path in args.tiff]
        if any(not p.is_file() for p in [preset, *tiffs]):
            raise ValueError("Preset and TIFFs must be files")
        if len(set(tiffs)) != len(tiffs):
            raise ValueError("Duplicate TIFF input; provide each file once")
        reference = args.reference_csv.expanduser().resolve(strict=True) if args.reference_csv else None
        output = args.output.expanduser().resolve()
        if output.is_relative_to(layout.bundle):
            raise ValueError("Output must be outside the application bundle")
        output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    summary = {"schema": "studio_packaged_detection_probe_v1", "status": "running", "bundle": str(layout.bundle),
               "scope": "Source harness resolves configuration; bundled native and ML code execute. No GUI, GT accuracy, training or Store certification.",
               "seed": args.seed, "threads": args.threads, "planned_inputs": [str(p) for p in tiffs], "cases": []}
    write_json(output / "summary.json", summary)
    for tiff in tiffs:
        case_output = output / "runs" / case_id(tiff)
        result = run_case(layout, preset, tiff, case_output, seed=args.seed, threads=args.threads,
                          timeout=args.timeout, require_ml=args.require_ml, reference=reference)
        summary["cases"].append({"input": str(tiff), "report": str(case_output / "report.json"),
                                 "passed": result["passed"], "error": result.get("error")})
        write_json(output / "summary.json", summary)
        print(f"{tiff.name}: {'PASS' if result['passed'] else 'FAIL'} ({result['elapsed_seconds']:.1f}s)", flush=True)
        if not result["passed"]:
            break  # Preserve completed cases and stop on a broken runtime.
    summary["passed"] = len(summary["cases"]) == len(tiffs) and all(c["passed"] for c in summary["cases"])
    summary["status"] = "completed" if summary["passed"] else "failed"
    write_json(output / "summary.json", summary)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
