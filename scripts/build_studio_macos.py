#!/usr/bin/env python3
"""Build a local or standalone Mac App; only explicit --install replaces Dist."""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import marshal
import os
from pathlib import Path
import plistlib
import shlex
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = Path("/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld")
SHARED_PYTHON = BUILD_ROOT / "Required_Build_Resources/Python_3.12_Studio_And_Algorithms/bin/python"
TARGET = ROOT / "Dist/Cell Universe Studio.app"
APP_ID = "org.celluniverse.CellGenesisStudio"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_build_root():
    """Require the chosen storage; never create a missing mounted volume."""
    root = BUILD_ROOT.expanduser().absolute()
    volume = Path(*root.parts[:3]) if root.parts[:2] == ("/", "Volumes") and len(root.parts) > 2 else None
    for attempt in range(3):
        if (volume is None or volume.is_mount()) and root.is_dir():
            break
        if attempt < 2:
            time.sleep(1)
    else:
        if volume is not None and not volume.is_mount():
            raise RuntimeError(f"Connect {volume.name} and ensure {root} exists before building. No system disk fallback is used.")
        raise RuntimeError(f"Build root does not exist: {root}. Create it or explicitly choose --build-root.")
    root = root.resolve()
    if root == Path(root.anchor) or root == ROOT.resolve() or ROOT.resolve().is_relative_to(root) or root.is_relative_to(ROOT.resolve()):
        raise ValueError("Choose a dedicated build root outside the Studio checkout, not a filesystem or source root")
    return root


def mounted_output(output, *, existing=False):
    root = require_build_root()
    output = output.expanduser().resolve()
    if not output.is_relative_to(root) or output == root:
        raise ValueError("New candidates must be inside " + str(BUILD_ROOT))
    if output.relative_to(root).parts[0] in {"Required_Build_Resources", "Build_History"}:
        raise ValueError("Candidates cannot overwrite required build resources or historical evidence")
    if output.exists() and not existing:
        raise ValueError("Choose a new build directory; existing output is preserved: " + str(output))
    if existing and not output.is_dir():
        raise ValueError("Completed candidate directory does not exist: " + str(output))
    return output


def clean_environment():
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith(("PYTHON", "CONDA", "QT_", "QML", "CELL_GENESIS_FINE_TOPOLOGY_")) or key in {
                "VIRTUAL_ENV", "CELL_GENESIS_FROZEN_WORKER", "CELL_GENESIS_ML_PYTHON"}:
            env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    return env


def verify_signature(bundle):
    info = plistlib.loads((bundle / "Contents/Info.plist").read_bytes())
    if info.get("CFBundleIdentifier") != APP_ID:
        raise ValueError("Unexpected application identity")
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(bundle)], check=True)


def probe(bundle, output, dataset_cases=None):
    metadata = plistlib.loads((bundle / "Contents/Info.plist").read_bytes())
    exe = bundle / "Contents/MacOS" / metadata["CFBundleExecutable"]
    results = {}
    commands = [("runtime", "--studio-self-test", []), ("gui", "--studio-gui-self-test", [])]
    if dataset_cases:
        commands.append(("datasets", "--studio-dataset-read-test", ["--cases", str(dataset_cases)]))
    for name, flag, extra in commands:
        print("Checking " + name + " from " + str(bundle), flush=True)
        report = output / ("checked_" + name + ".json")
        env = clean_environment()
        env.update(QT_QPA_PLATFORM="offscreen", CELL_GENESIS_USE_TMP_NAPARI_DIRS="1",
                   CELL_GENESIS_DISABLE_GLASS="1")  # Offscreen handles are not Cocoa NSViews.
        with (output / ("checked_" + name + ".log")).open("w") as log:
            subprocess.run([str(exe), flag, *extra, "--report", str(report)],
                           env=env, cwd="/private/tmp", stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=600)
        result = json.loads(report.read_text())
        if result["status"] != "passed":
            raise RuntimeError(name + " did not pass")
        results[name] = result
    return results


def local_build(output, python, dataset_cases=None):
    if not python.is_file():
        raise RuntimeError("Shared Python is missing. Connect T9 or pass --python with a complete local environment.")
    output.mkdir(parents=True)
    packaging = load("local_packaging_checks", ROOT / "scripts/package_studio.py")
    packaging.validate_default_backends(ROOT / "algorithms/CellLumen")
    bundle = output / "dist/Cell Universe Studio.app"
    resources = bundle / "Contents/Resources"
    native = bundle / "Contents/MacOS/CellGenesisStudio"
    frameworks = bundle / "Contents/Frameworks"
    native.parent.mkdir(parents=True)
    frameworks.mkdir()
    resources.mkdir()
    snapshot = load("local_snapshot", ROOT / "packaging/source_snapshot.py")
    before = snapshot.capture(ROOT)
    shutil.copytree(ROOT / "src", resources / "app/src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "._*", ".DS_Store"))
    # The full tracking pipeline belongs to this app, not a neighboring C++ checkout.
    shutil.copytree(ROOT / "algorithms/FullPipeline", resources / "app/algorithms/FullPipeline",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "._*", ".DS_Store"))
    if (ROOT / "resources/intracktive").is_dir():
        shutil.copytree(ROOT / "resources/intracktive", resources / "app/resources/intracktive")
    for source, target in (("local_launcher.py", "local_launcher.py"), ("launcher.py", "standalone_entry.py")):
        shutil.copyfile(ROOT / "packaging" / source, resources / target)
    config = {"mode": "local", "python": str(python), "algorithms": str(ROOT / "algorithms/CellLumen"),
              "algorithms_relative_to_repository": "algorithms/CellLumen",
              "note": "Requires this local environment and algorithm checkout. Not a distributable standalone App."}
    (resources / "local_runtime.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    script = """#!/bin/zsh
set -eu
resources="${0:A:h}"
python_executable=PYTHON_EXECUTABLE
if [[ ! -x "$python_executable" ]]; then
  message="Studio Local requires its shared Python. Connect T9 or rebuild with an available --python."
  print -u2 -- "$message"
  /usr/bin/osascript -e 'display alert "Studio local environment is unavailable" message "Connect T9, or rebuild Studio Local with an available Python environment."' || true
  exit 1
fi
exec /usr/bin/env -u PYTHONHOME -u PYTHONPATH -u PYTHONOPTIMIZE -u QT_PLUGIN_PATH -u QT_QPA_PLATFORM_PLUGIN_PATH -u QML2_IMPORT_PATH -u QT_API "$python_executable" -I -B "$resources/local_launcher.py" "$@"
""".replace("PYTHON_EXECUTABLE", shlex.quote(str(python)))
    (resources / "launcher.zsh").write_text(script)
    env = clean_environment()
    # Compiler caches and scratch files stay on the build volume too.
    scratch = output / "temp"
    scratch.mkdir()
    env.update(TMPDIR=str(scratch), CLANG_MODULE_CACHE_PATH=str(output / "clang_cache"))
    subprocess.run(["/usr/bin/clang", "-mmacosx-version-min=26.0", str(ROOT / "native/macos_app_launcher.c"),
                    "-o", str(native)], env=env, check=True)
    bridge = frameworks / "libCellGenesisGlass.dylib"
    native_ui = load("local_ui_bridge", ROOT / "packaging/macos_native.py")
    shutil.copyfile(native_ui.build_glass_bridge(ROOT, output / "native_ui"), bridge)
    swift_bridges = []
    for build_bridge in (native_ui.build_growing_glass_bridge, native_ui.build_scan_glass_bridge):
        source = build_bridge(ROOT, output / "native_ui")
        target = frameworks / source.name
        shutil.copyfile(source, target)
        swift_bridges.append(target)
    shutil.copyfile(native_ui.build_window_dock(ROOT, output / "native_ui"), frameworks / "CellUniverseWindowDock")
    (frameworks / "CellUniverseWindowDock").chmod(0o755)
    # Use the PNG already owned by Studio. Pillow writes ICNS directly, including
    # on exFAT where iconutil may reject otherwise valid iconset directories.
    png = ROOT / "src/celluniverse_napari_app/resources/CellGenesisStudio.png"
    from PIL import Image
    with Image.open(png) as image:
        image.save(resources / "Studio.icns", format="ICNS")
    info = {"CFBundleIdentifier": APP_ID, "CFBundleName": "Cell Universe Studio", "CFBundleDisplayName": "Cell Universe Studio",
            "CFBundleExecutable": native.name, "CFBundlePackageType": "APPL", "CFBundleIconFile": "Studio.icns",
            "CFBundleShortVersionString": "0.1.1", "CFBundleVersion": "8", "LSMinimumSystemVersion": "26.0",
            "NSHighResolutionCapable": True, "StudioBuildMode": "local"}
    (bundle / "Contents/Info.plist").write_bytes(plistlib.dumps(info))
    native_ui.clear_generated_bundle_metadata(bundle)
    for binary in (native, bridge, *swift_bridges, frameworks / "CellUniverseWindowDock"):
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(binary)], check=True)
    # Signing Mach-O files on exFAT can recreate AppleDouble ._* companions.
    # These are metadata, not executable bundle members. Remove them after
    # inner signing too, then seal the clean application resource tree.
    native_ui.clear_generated_bundle_metadata(bundle)
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(bundle)], check=True)
    verify_signature(bundle)
    checks = probe(bundle, output, dataset_cases)
    # Compare every copied source and data file, not only a visible UI module.
    for relative, digest in before["files"].items():
        if relative.startswith("src/"):
            copied = resources / "app" / relative
            if hashlib.sha256(copied.read_bytes()).hexdigest() != digest:
                raise RuntimeError("Copied source changed: " + relative)
    checks['full_pipeline_payload'] = snapshot.verify_resource_copy(
        before, 'algorithms/FullPipeline', resources / 'app/algorithms/FullPipeline')
    snapshot.verify_unchanged(ROOT, before)
    report = {"status": "completed", "mode": "local", "artifact": str(bundle), "runtime": config,
              "artifact_bytes": sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file()),
              "source_inputs": before, "checks": checks}
    (output / "package_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def preserve_old(bundle, archive):
    snapshot = load("retired_snapshot", ROOT / "packaging/source_snapshot.py")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as saved:
        frozen = bundle / "Contents/MacOS" / plistlib.loads((bundle / "Contents/Info.plist").read_bytes())["CFBundleExecutable"]
        if frozen.is_file() and not (bundle / "Contents/Resources/local_runtime.json").exists():
            container, modules = snapshot._archive_modules(frozen)
            for name in modules.toc:
                if name == "celluniverse_napari_app" or name.startswith("celluniverse_napari_app."):
                    saved.writestr("frozen_python/" + name + ".marshal", marshal.dumps(modules.extract(name)))
            saved.writestr("frozen_python/launcher.marshal", container.extract("launcher"))
        for path in bundle.rglob("*"):
            full_pipeline_resource = 'FullPipeline' in path.parts and 'algorithms' in path.parts
            if (path.is_file() and not path.is_symlink()
                    and (full_pipeline_resource or path.suffix in {".py", ".csv", ".yaml", ".yml", ".json"})):
                if full_pipeline_resource or "celluniverse_napari_app" in path.parts or path.name in {
                        "source_snapshot.json", "local_runtime.json", "local_launcher.py", "standalone_entry.py"}:
                    saved.write(path, "resources/" + str(path.relative_to(bundle)))
    with zipfile.ZipFile(archive) as saved:
        if not saved.namelist() or saved.testzip() is not None:
            raise RuntimeError("Historical source archive failed validation")


def remove_generated(path):
    """Remove only generated staging data; tolerate exFAT entries already gone."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Refusing to clean a linked directory")
    resolved = path.resolve()
    staging = path.parent == TARGET.parent and path.name.startswith(".Studio-local-") and path.suffix == ".app"
    external = False
    if resolved.is_relative_to(BUILD_ROOT.resolve()):
        relative = resolved.relative_to(BUILD_ROOT.resolve())
        external = (len(relative.parts) >= 2 and relative.parts[0] not in {"Required_Build_Resources", "Build_History"}
                    and path.name in {"Cell Universe Studio.app", "Cell Genesis Studio.app", "temp", "clang_cache", "Studio.iconset", "native_ui"})
    if not (staging or external):
        raise ValueError("Not a generated cleanup directory: " + str(path))
    def missing_is_clean(function, filename, error):
        if not isinstance(error[1], FileNotFoundError):
            raise error[1]
    shutil.rmtree(path, onerror=missing_is_clean)


def clone_local_file(source, target):
    """APFS copy on write keeps old and staged files independent, unlike links."""
    if sys.platform != "darwin":
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    clone = getattr(libc, "clonefile", None)
    if clone is None:
        return False
    clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    clone.restype = ctypes.c_int
    return clone(os.fsencode(source), os.fsencode(target), 0) == 0


def stage_local_bundle(source, staging, previous, expected):
    """Reuse verified unchanged APFS data while retaining a complete new bundle."""
    counts = dict(cloned_files=0, cloned_bytes=0, copied_files=0, copied_bytes=0)

    def copy(source_file, target_file):
        relative = Path(source_file).relative_to(source)
        old = previous / relative
        record = expected.get(str(relative), {})
        if not isinstance(record, dict):
            record = {}
        if (old.is_file() and not old.is_symlink()
                and old.resolve().is_relative_to(previous.resolve())
                and old.stat().st_size == record.get("bytes")
                and hashlib.sha256(old.read_bytes()).hexdigest() == record.get("sha256")
                and clone_local_file(old, target_file)):
            # Metadata belongs to the candidate, not the previous release.
            shutil.copystat(source_file, target_file)
            counts["cloned_files"] += 1
            counts["cloned_bytes"] += record["bytes"]
        else:
            shutil.copy2(source_file, target_file)
            counts["copied_files"] += 1
            counts["copied_bytes"] += Path(source_file).stat().st_size
        return str(target_file)

    try:
        shutil.copytree(source, staging, symlinks=True,
                        ignore=shutil.ignore_patterns("._*"), copy_function=copy)
    except BaseException:
        # Never leave a partial local app consuming the remaining disk space.
        if staging.is_dir():
            remove_generated(staging)
        raise
    return counts


def finish_product_rename(legacy, target, installer):
    """Keep the old outer directory identity so Finder and Dock bookmarks follow.

    Both bundles are on the same local filesystem. The new Contents were
    verified before this call; the old source has already been archived.
    """
    installer.require_closed()
    retired = target.parent / (".Studio-local-rename-" + uuid.uuid4().hex[:8] + ".app")
    expected = installer.bundle_files(target)
    installer.exchange_bundles(legacy / "Contents", target / "Contents")
    try:
        target.rename(retired)
        try:
            legacy.rename(target)
        except BaseException:
            retired.rename(target)
            raise
    except BaseException:
        installer.exchange_bundles(legacy / "Contents", target / "Contents")
        raise
    try:
        verify_signature(target)
        if installer.bundle_files(target) != expected:
            raise RuntimeError("Renamed bundle differs from verified application")
    except BaseException:
        target.rename(legacy)
        retired.rename(target)
        installer.exchange_bundles(legacy / "Contents", target / "Contents")
        raise
    remove_generated(retired)


def install_local(report, output, dataset_cases=None):
    installer = load("studio_atomic_install", ROOT / "scripts/install_verified_macos_app.py")
    source = Path(report["artifact"])
    snapshot = load("install_local_snapshot", ROOT / "packaging/source_snapshot.py")
    snapshot.verify_unchanged(ROOT, report["source_inputs"])
    expected = installer.bundle_files(source)
    staging = TARGET.parent / (".Studio-local-" + uuid.uuid4().hex[:8] + ".app")
    TARGET.parent.mkdir(exist_ok=True)
    history = BUILD_ROOT / "Build_History" / (output.name + "_install_" + uuid.uuid4().hex[:8])
    history.mkdir(parents=True, exist_ok=False)
    with (TARGET.parent / ".cell_genesis_install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        installer.require_closed()
        legacy = TARGET.with_name("Cell Genesis Studio.app")
        if legacy.exists():
            verify_signature(legacy)
            preserve_old(legacy, history / "legacy_source.zip")
        if TARGET.exists():
            verify_signature(TARGET)
            preserve_old(TARGET, history / "previous_source.zip")
        # exFAT stores extended attributes in AppleDouble companions. AppKit
        # ignores those on the source volume, but copying them as ordinary
        # APFS files introduces unsealed resources into the signed bundle.
        storage = stage_local_bundle(source, staging, TARGET, expected)
        (history / "staging_storage.json").write_text(json.dumps(storage, indent=2) + "\n")
        verify_signature(staging)
        if installer.bundle_files(staging) != expected:
            raise RuntimeError("Staging differs from the verified candidate")
        installer.require_closed()
        previous = TARGET.exists()
        if previous:
            # Finder and Dock bookmarks follow the outer directory identity,
            # including after the containing checkout has been renamed. Keep
            # that directory and atomically exchange only its verified payload.
            installer.exchange_bundles(staging / "Contents", TARGET / "Contents")
        else:
            staging.rename(TARGET)
        try:
            verify_signature(TARGET)
            installed = probe(TARGET, history, dataset_cases)
            if installer.bundle_files(TARGET) != expected:
                raise RuntimeError("Installed bundle differs from candidate")
        except BaseException:
            if previous:
                installer.require_closed()
                installer.exchange_bundles(staging / "Contents", TARGET / "Contents")
            raise
        if legacy.exists():
            finish_product_rename(legacy, TARGET, installer)
        receipt = {"status": "installed", "mode": "local", "target": str(TARGET),
                   "artifact_bytes": report["artifact_bytes"], "checks": installed}
        (history / "install_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
        if previous:
            remove_generated(staging)
        remove_generated(source)
        for name in ("temp", "clang_cache", "Studio.iconset", "native_ui"):
            if (output / name).is_dir():
                remove_generated(output / name)
        print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


def main():
    global BUILD_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local", "standalone"), required=True)
    parser.add_argument("--python", type=Path, default=SHARED_PYTHON)
    parser.add_argument("--build-root", type=Path, default=BUILD_ROOT,
                        help="Existing dedicated build directory; defaults to this workstation's T9 storage")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--install", action="store_true", help="Install the validated local build at the fixed Dist path")
    parser.add_argument("--install-existing", action="store_true", help="Resume installing a completed local --output after closing Studio")
    parser.add_argument("--dataset-cases", type=Path)
    args = parser.parse_args()
    BUILD_ROOT = args.build_root.expanduser().absolute()
    if sys.platform != "darwin":
        parser.error("Build Mac Apps on macOS. Windows uses Build Studio Windows.cmd.")
    if args.mode == "standalone" and args.install:
        parser.error("Standalone produces a separate distributable candidate; Dist is the local installation.")
    if args.install_existing:
        if args.mode != "local" or args.output is None:
            parser.error("--install-existing requires --mode local and its completed --output")
        output = mounted_output(args.output, existing=True)
        report = json.loads((output / "package_report.json").read_text())
        if report.get("status") != "completed" or report.get("mode") != "local" or Path(report["artifact"]) != output / "dist/Cell Universe Studio.app":
            parser.error("Output does not contain a completed local candidate")
        install_local(report, output, args.dataset_cases)
        return
    output = mounted_output(args.output or BUILD_ROOT / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + args.mode))
    python = args.python.expanduser().absolute()  # Keep venv path; resolve() can escape to base Conda.
    if args.mode == "standalone":
        subprocess.run([str(python), "-B", str(ROOT / "scripts/package_studio.py"), "--output", str(output),
                        *(["--dataset-cases", str(args.dataset_cases)] if args.dataset_cases else [])], check=True,
                       env=clean_environment(), cwd=ROOT)
    else:
        report = local_build(output, python, args.dataset_cases)
        if args.install:
            install_local(report, output, args.dataset_cases)
        else:
            print(json.dumps({key: report[key] for key in ("status", "mode", "artifact", "artifact_bytes")}, indent=2))


if __name__ == "__main__":
    main()
