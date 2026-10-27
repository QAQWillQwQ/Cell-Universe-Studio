#!/usr/bin/env python3
"""Exercise a Windows candidate without a developer PATH, never certify a release.

The Python used to create TIFF fixtures is a build harness. Only the bundled
worker and native EXEs execute the runtime checks. Real comparison inputs must
be explicitly provided; a synthetic I/O pass is not ML or scientific acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "cell_genesis_windows_acceptance_v1"
OVERRIDES = {"PATH", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV",
             "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QML2_IMPORT_PATH", "OPENCV_DIR"}


def pe_arch(path: Path) -> str:
    with path.open("rb") as stream:
        header = stream.read(64)
        if len(header) != 64 or header[:2] != b"MZ":
            raise ValueError(f"Not a Windows PE file: {path}")
        stream.seek(int.from_bytes(header[60:64], "little"))
        pe = stream.read(6)
    if pe[:4] != b"PE\0\0":
        raise ValueError(f"Invalid PE header: {path}")
    architecture = {0x8664: "x64", 0xAA64: "arm64"}.get(int.from_bytes(pe[4:6], "little"))
    if not architecture:
        raise ValueError(f"Unsupported Windows PE architecture: {path}")
    return architecture


def contained_file(root: Path, relative: str) -> Path:
    # Manifests are portable JSON, not platform-specific command strings.
    if not isinstance(relative, str):
        raise ValueError("Manifest path must be a relative string")
    parts = PurePosixPath(relative)
    if not relative or parts.is_absolute() or "\\" in relative or ":" in relative or ".." in parts.parts:
        raise ValueError(f"Unsafe relative manifest path: {relative}")
    path = (root / parts).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or escaped manifest file: {relative}")
    return path


def clean_environment(bundle: Path, environ: dict[str, str]) -> dict[str, str]:
    environment = {key: value for key, value in environ.items()
                   if key.upper() not in OVERRIDES
                   and not key.upper().startswith(("CELL_GENESIS_", "CELLUNIVERSE_", "QT_"))}
    normalized = {key.upper(): value for key, value in environ.items()}
    system = Path(normalized.get("SYSTEMROOT", r"C:\Windows"))
    # Deliberately omit the repository, vcpkg, Conda, Python and user PATH.
    environment["PATH"] = os.pathsep.join(map(str, (bundle, bundle / "_internal", system / "System32", system)))
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def load_cases(manifest: Path) -> list[dict]:
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA or not isinstance(document.get("cases"), list) or not document["cases"]:
        raise ValueError(f"Expected {SCHEMA} with nonempty cases")
    root, cases = manifest.parent.resolve(), []
    for item in document["cases"]:
        if not isinstance(item, dict) or not isinstance(item.get("preset"), str) or not item["preset"]:
            raise ValueError("Each case requires its exact original preset name")
        if not isinstance(item.get("require_ml"), bool):
            raise ValueError("Each case must explicitly set require_ml true or false")
        result = {"preset": item["preset"], "require_ml": item["require_ml"]}
        for name in ("tiff", "reference_csv"):
            path = contained_file(root, item.get(name))
            expected = item.get(name + "_sha256")
            if not isinstance(expected, str) or len(expected) != 64 or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Fixture SHA256 mismatch for {name}: {path.name}")
            result[name] = path
        cases.append(result)
    return cases


def candidate_layout(bundle: Path, candidate_relative: str) -> tuple[Path, dict]:
    algorithms = bundle / "_internal/algorithms/CellLumen"
    relative = PurePosixPath(candidate_relative)
    if len(relative.parts) != 2 or relative.parts[0] != "runtime" or not relative.parts[1].startswith("platform_windows_x86_64_"):
        raise ValueError("Select one explicit runtime/platform_windows_x86_64_* experiment")
    provenance_path = contained_file(algorithms, relative.as_posix() + "/provenance.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if (provenance.get("status") != "UNVERIFIED_PLATFORM_CANDIDATE" or provenance.get("production_eligible") is not False
            or provenance.get("target") != "windows_x86_64" or provenance.get("historical_presets_changed") is not False):
        raise ValueError("Platform provenance must retain its experimental status and original preset identities")
    for executable in (bundle / "Cell Universe Studio.exe", bundle / "CellGenesisWorker.exe",
                       algorithms / "build/celluniverse.exe", algorithms / "build/standalone_candidate_ledger_audit.exe",
                       provenance_path.parent / "native/celluniverse.exe", provenance_path.parent / "native/standalone_candidate_ledger_audit.exe"):
        if not executable.resolve(strict=True).is_relative_to(bundle) or pe_arch(executable) != "x64":
            raise ValueError(f"Missing or incompatible bundled Windows x64 executable: {executable}")
    for native in (algorithms / "build", provenance_path.parent / "native"):
        for dll in native.glob("*.dll"):
            if not dll.resolve().is_relative_to(bundle) or pe_arch(dll) != "x64":
                raise ValueError(f"Native DLL does not belong to Windows x64 candidate: {dll}")
    return algorithms, provenance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--candidate-relative", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory outside the candidate")
    parser.add_argument("--acceptance-manifest", type=Path, help="Explicit hashed TIFF and reference CSV cases")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Execute the runtime probe on Windows x64; static tests on another OS are not a Windows pass")
    bundle, output = args.bundle.resolve(strict=True), args.output.resolve()
    if output.is_relative_to(bundle) or bundle.is_relative_to(output):
        parser.error("Evidence must be separate from the application")
    algorithms, provenance = candidate_layout(bundle, args.candidate_relative)
    cases = load_cases(args.acceptance_manifest.resolve(strict=True)) if args.acceptance_manifest else []
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "cell_genesis_windows_runtime_probe_v1", "passed": False,
              "production_eligible": False, "scope": "Bundled worker and synthetic native I/O with no developer PATH; real exact comparisons only if fixtures supplied.",
              "real_detection_acceptance": "pending" if not cases else "running", "comparison_cases": []}
    environment = clean_environment(bundle, dict(os.environ))

    def run(command: list[str], name: str) -> None:
        with (output / (name + ".log")).open("wb") as stream:
            subprocess.run(command, check=True, cwd=output, env=environment, stdout=stream, stderr=subprocess.STDOUT, timeout=900)

    try:
        run([str(bundle / "CellGenesisWorker.exe"), "--studio-self-test", "--report", str(output / "worker.json")], "worker")
        run([sys.executable, str(ROOT / "scripts/native_portability_smoke.py"),
             "--binary", str(algorithms / "build/celluniverse.exe"),
             "--ledger", str(algorithms / "build/standalone_candidate_ledger_audit.exe"),
             "--config", str(algorithms / "config/Yaml_Cell_Illuminate/🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v3.yaml"),
             "--output", str(output / "native-smoke")], "native")
        for number, case in enumerate(cases):
            binding = provenance.get("candidates", {}).get(case["preset"], {})
            uri = binding.get("path", "")
            if not uri.startswith("celluniverse://"):
                raise ValueError(f"Preset is not in selected platform experiment: {case['preset']}")
            preset = contained_file(algorithms, uri.removeprefix("celluniverse://"))
            command = [sys.executable, str(ROOT / "scripts/verify_packaged_detection.py"), "--bundle", str(bundle),
                       "--preset", str(preset), "--tiff", str(case["tiff"]), "--reference-csv", str(case["reference_csv"]),
                       "--output", str(output / f"comparison-{number:03d}")]
            if case["require_ml"]:
                command.append("--require-ml")
            run(command, f"comparison-{number:03d}")
            report["comparison_cases"].append({"preset": case["preset"], "passed": True, "require_ml": case["require_ml"]})
        report["passed"] = True
        if cases:
            report["real_detection_acceptance"] = "passed_supplied_cases_only"
    except Exception as exc:
        report["error"] = str(exc)
        if cases:
            report["real_detection_acceptance"] = "failed_or_blocked"
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
