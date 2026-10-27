#!/usr/bin/env python3
"""Native Windows build after the double click PowerShell prerequisite setup.

Every attempt gets its own directory. Only a successful checked build updates
the launcher receipt. Neither Dist nor previous applications are removed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
EXES = ("celluniverse.exe", "standalone_candidate_ledger_audit.exe")
TESTS = ("test_windows_build.py", "test_standalone_packaging.py", "test_windows_distribution.py",
         "test_frozen_distribution_acceptance.py", "test_selected_platform_presets.py",
         "test_macos_compatibility.py", "test_source_snapshot.py", "test_reference_gt_library.py",
         "test_standalone_resources.py")
PRIMARY_PRESETS = ("🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v3.yaml",
                   "Cell_illuminate_G2GeometrySelectionRelation_20261004.1522.yaml")


def require_primary_presets(candidate: dict) -> list[str]:
    missing = [name for name in PRIMARY_PRESETS if name not in candidate.get("candidates", {})]
    if missing:
        raise RuntimeError("Required Windows preset copies are missing: " + ", ".join(missing))
    return list(PRIMARY_PRESETS)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_long_paths(output: Path) -> None:
    """Test real Python file I/O, not just an assumed registry value."""
    output.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="path-probe-", dir=output) as directory:
            nested = Path(directory) / ("a" * 90) / ("b" * 90) / ("c" * 90)
            nested.mkdir(parents=True)
            file = nested / "probe.txt"
            file.write_text("ok", encoding="utf-8")
            if file.read_text(encoding="utf-8") != "ok":
                raise OSError("Long path readback failed")
    except OSError as exc:
        raise RuntimeError("Windows long paths are not available to Python. Enable Win32 long paths (or use the Python installer's Disable path length limit option), restart Windows, then retry. Also pull with git -c core.longpaths=true pull. No global policy was changed by this script.") from exc


def require_x64(path: Path) -> None:
    with path.open("rb") as stream:
        head = stream.read(64)
        if len(head) < 64 or head[:2] != b"MZ":
            raise RuntimeError(f"Not a Windows executable or DLL: {path}")
        stream.seek(int.from_bytes(head[60:64], "little"))
        pe = stream.read(6)
    if pe != b"PE\0\0\x64\x86":
        raise RuntimeError(f"Not Windows x64 PE: {path}")


def safe_output(output: Path, repo: Path = ROOT) -> Path:
    output = output.expanduser().resolve()
    repo = repo.resolve()
    # Prevent build products from mixing into source or the installed app.
    protected = [repo / name for name in ("Dist", "src", "native", "algorithms", "scripts", "tests", "packaging", ".git")]
    if output == repo or repo.is_relative_to(output) or any(
        output == path.resolve() or output.is_relative_to(path.resolve()) for path in protected
    ):
        raise ValueError("Choose a dedicated output folder outside source and Dist")
    return output


def build_environment(output: Path, inherited: dict) -> dict:
    # Keep compiler PATH, but never let a developer's Python/Qt overrides leak.
    environment = {key: value for key, value in inherited.items()
                   if not key.upper().startswith(("PYTHON", "QT_", "QML", "CELL_GENESIS_", "CELLUNIVERSE_"))}
    for name, relative in {"TEMP": "temp", "TMP": "temp", "TMPDIR": "temp",
                           "NUMBA_CACHE_DIR": "cache/numba", "MPLCONFIGDIR": "cache/matplotlib",
                           "XDG_CACHE_HOME": "cache/xdg", "PYINSTALLER_CONFIG_DIR": "cache/pyinstaller"}.items():
        path = output / relative
        path.mkdir(parents=True, exist_ok=True)
        environment[name] = str(path)
    environment.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                       PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT / "tests"))
    return environment


class Runner:
    def __init__(self, output: Path, environment: dict):
        self.output, self.environment, self.steps = output, environment, []

    def run(self, name: str, command: list[str]) -> None:
        print(f"\n>>> {name}\n{subprocess.list2cmdline(command)}", flush=True)
        log = self.output / (name + ".log")
        step = {"step": name, "command": command, "log": str(log), "passed": False}
        self.steps.append(step)
        with log.open("w", encoding="utf-8") as stream:
            with subprocess.Popen(command, cwd=ROOT, env=self.environment, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
                for line in process.stdout:
                    stream.write(line)
                    stream.flush()
                    print(line, end="", flush=True)
                result = process.wait()
        step["exit_code"] = result
        if result:
            raise RuntimeError(f"{name} failed ({result}). See {log}")
        step["passed"] = True


def stage_native(release: Path, destination: Path, crt: Path) -> dict:
    # App-local CRT is essential on a teammate's PC without Visual Studio.
    crt_files = sorted(crt.glob("*.dll"))
    if not crt_files or not (crt / "msvcp140.dll").is_file():
        raise RuntimeError(f"Visual C++ redistributable DLLs missing: {crt}")
    files = [release / name for name in EXES] + sorted(release.glob("*.dll")) + crt_files
    if not list(release.glob("*opencv*.dll")):
        raise RuntimeError("OpenCV app-local DLLs missing; vcpkg staging did not complete")
    selected = {}
    for path in files:
        require_x64(path)
        key = path.name.casefold()
        if key in selected and digest(path) != digest(selected[key]):
            raise RuntimeError(f"Conflicting runtime DLLs: {path.name}")
        selected[key] = path
    destination.mkdir(parents=True, exist_ok=True)
    for old in destination.glob("*.dll"):
        if old.name.casefold() not in selected:
            raise RuntimeError(f"Unexpected old DLL {old}. Move the ignored algorithms/CellLumen/build folder aside, then retry; no file was deleted.")
    for source in selected.values():
        target = destination / source.name
        if target.is_symlink():
            raise RuntimeError(f"Refuse to overwrite a linked runtime file: {target}")
        shutil.copy2(source, target)
    report = {"files": {path.name: digest(path) for path in selected.values()}}
    (destination / "windows_stage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def find_crt(visual_studio: Path) -> Path:
    candidates = list((visual_studio / "VC/Redist/MSVC").glob("*/x64/Microsoft.VC143.CRT"))
    if not candidates:
        raise RuntimeError("VS 2022 x64 CRT missing. Install the recommended C++ Build Tools components.")
    return max(candidates, key=lambda path: tuple(int(part) for part in path.parents[1].name.split(".")))


def publish_latest(repo: Path, output: Path, report: dict) -> Path:
    package = json.loads((output / "package/package_report.json").read_text(encoding="utf-8"))
    probe = json.loads((output / "runtime-probe/report.json").read_text(encoding="utf-8"))
    executable = output / "package/dist/Cell Universe Studio/Cell Universe Studio.exe"
    if package.get("status") != "completed" or probe.get("passed") is not True:
        raise RuntimeError("Build reports did not pass; previous launcher remains unchanged")
    require_x64(executable)
    receipt = {"schema": "studio_local_windows_build_v1", "status": "checks_passed",
               "executable": str(executable), "build": str(output), "production_eligible": False,
               "real_detection_acceptance": probe.get("real_detection_acceptance", "pending"),
               "gui_acceptance": "pending_user_test", "source": report.get("source")}
    destination = repo / "output/windows/latest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name("latest-" + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    return executable


def build(args) -> Path:
    if sys.platform != "win32" or platform.machine().lower() not in {"amd64", "x86_64"} or struct.calcsize("P") != 8:
        raise RuntimeError("Build on native Windows x64, not macOS cross compilation")
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("This build entry requires Python 3.11 x64")
    root = safe_output(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    check_long_paths(root)
    if shutil.disk_usage(root).free < 8 * 1024 ** 3:
        raise RuntimeError("Need at least 8 GiB free after installing the build dependencies")
    output = root / ("run-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    output.mkdir(exist_ok=False)
    print(f"Build evidence: {output}", flush=True)
    runner = Runner(output, build_environment(output, dict(os.environ)))
    report = {"status": "building", "production_eligible": False, "started_utc": datetime.now(timezone.utc).isoformat(),
              "steps": runner.steps, "python": sys.version, "source": {}}
    py = sys.executable
    algorithm = ROOT / "algorithms/CellLumen"
    try:
        for name, directory in (("studio", ROOT), ("vcpkg", args.vcpkg_root)):
            report["source"][name] = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
        report["source"]["studio_status"] = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
        runner.run("resources", [py, "-B", str(ROOT / "scripts/setup_standalone.py"), "--resources-only", "--json", str(output / "resources.json")])
        runner.run("python-environment", [py, str(ROOT / "scripts/package_studio.py"), "--check-environment"])
        for index, pattern in enumerate(TESTS):
            runner.run(f"tests-{index}", [py, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", pattern, "-v"])
        runner.run("tests-workspace", [py, "-B", "-m", "pytest", "tests/test_packaging_workspace.py", "-q"])
        runner.run("dependencies", [py, "-m", "pip", "freeze"])
        native = output / "native"
        runner.run("native-configure", ["cmake", "-S", str(ROOT / "native"), "-B", str(native),
                   "-G", "Visual Studio 17 2022", "-A", "x64", f"-DCMAKE_GENERATOR_INSTANCE={args.visual_studio}",
                   f"-DCMAKE_TOOLCHAIN_FILE={args.vcpkg_root / 'scripts/buildsystems/vcpkg.cmake'}",
                   f"-DPython3_EXECUTABLE={py}", f"-DCELLUNIVERSE_CPP_ROOT={algorithm}", "-DVCPKG_APPLOCAL_DEPS=ON"])
        runner.run("native-build", ["cmake", "--build", str(native), "--config", "Release", "--parallel", str(args.jobs)])
        runner.run("native-tests", ["ctest", "--test-dir", str(native), "-C", "Release", "--output-on-failure"])
        report["native_stage"] = stage_native(native / "Release", algorithm / "build", find_crt(args.visual_studio))
        # Late import: the bootstrap installs PyYAML before this script starts.
        from prepare_platform_presets import prepare
        candidate = prepare(algorithm, algorithm / "build" / EXES[0], algorithm / "build" / EXES[1])
        report["primary_presets"] = require_primary_presets(candidate)
        (output / "native-platform.json").write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
        package_command = [py, "-B", str(ROOT / "scripts/package_studio.py"), "--output", str(output / "package"),
                           "--platform-candidate", candidate["directory"]]
        if getattr(args, "dataset_cases", None):
            package_command += ["--dataset-cases", str(args.dataset_cases.resolve(strict=True))]
        runner.run("package", package_command)
        command = [py, str(ROOT / "packaging/windows/verify_candidate.py"), "--bundle",
                   str(output / "package/dist/Cell Universe Studio"), "--candidate-relative",
                   Path(candidate["directory"]).relative_to(algorithm).as_posix(), "--output", str(output / "runtime-probe")]
        if args.acceptance_manifest:
            command += ["--acceptance-manifest", str(args.acceptance_manifest.resolve(strict=True))]
        runner.run("runtime-check", command)
        executable = publish_latest(ROOT, output, report)
        report.update(status="checks_passed", executable=str(executable), scientific_acceptance="See runtime-probe/report.json; not store certification")
        print(f"\nReady for your Windows test: {executable}\nCopy the WHOLE containing folder, not the EXE alone.", flush=True)
        return executable
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        (output / "build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--vcpkg-root", type=Path)
    parser.add_argument("--visual-studio", type=Path)
    parser.add_argument("--check-paths", action="store_true", help="Only check long file paths; no dependencies or build")
    parser.add_argument("--acceptance-manifest", type=Path)
    parser.add_argument("--dataset-cases", type=Path, help="Read-only image and GT cases to compare before and after packaging")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        if args.check_paths:
            check_long_paths(safe_output(args.output_root))
            print("Long path file I/O passed")
            return 0
        if args.vcpkg_root is None or args.visual_studio is None:
            parser.error("--vcpkg-root and --visual-studio are required for a build")
        build(args)
    except Exception as exc:
        print(f"BUILD FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
