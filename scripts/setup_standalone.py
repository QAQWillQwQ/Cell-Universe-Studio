#!/usr/bin/env python3
"""Check this checkout's algorithm resources; optionally build native source.

No dependency installation, inference, checkpoint changes or release rebinding is
performed. The resource root is always explicit or inside this Studio checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
from urllib.parse import unquote, urlsplit

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "algorithms" / "CellLumen"
PREFIX = "celluniverse://"
PYTHON_URI = PREFIX + "python/ml"
PYTHON_MODULES = (
    "numpy", "scipy", "torch", "cv2", "yaml", "tifffile", "PIL", "dask",
    "napari", "qtpy", "PyQt5", "PyQt5.QtWebEngineWidgets", "imageio", "skimage", "imagecodecs",
)
FUNCTIONAL_PROBE = """
import hashlib, io, json, sys
assert sys.version_info >= (3, 11), 'Python 3.11 or newer required'
assert __debug__, 'Assertions must remain enabled'
import cv2, numpy as np, scipy, torch, tifffile, yaml, imagecodecs
from scipy.optimize import milp
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy import ndimage
from PyQt5 import QtCore, QtWebEngineWidgets
x=np.ones((3, 3), dtype=np.float32)
assert torch.from_numpy(x).numpy().shape == (3, 3)
b=io.BytesIO(); torch.save({'x': torch.from_numpy(x)}, b); b.seek(0)
assert torch.load(b, map_location='cpu', weights_only=True)['x'].shape == (3, 3)
assert milp(np.array([1.]), integrality=np.array([1])).success
cKDTree(x).query(x); Rotation.identity().as_matrix(); ndimage.label(x)
cv2.GaussianBlur(x, (3, 3), 1.)
assert hashlib.file_digest(io.BytesIO(b'probe'), 'sha256').hexdigest()
pixels=np.arange(72,dtype=np.uint16).reshape(2,6,6)
for compression in ('lzw','deflate','packbits'):
    stream=io.BytesIO(); tifffile.imwrite(stream,pixels,compression=compression,photometric='minisblack')
    stream.seek(0); assert np.array_equal(tifffile.imread(stream),pixels)
raw=pixels.tobytes()
assert imagecodecs.zstd_decode(imagecodecs.zstd_encode(raw)) == raw
assert imagecodecs.blosc_decode(imagecodecs.blosc_encode(raw)) == raw
print(json.dumps({'numpy':np.__version__, 'scipy':scipy.__version__,
                  'torch':torch.__version__, 'opencv':cv2.__version__,
                  'qt':QtCore.QT_VERSION_STR}))
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError(f"Invalid resource path: {relative!r}")
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError(f"Resource leaves algorithm root: {relative}")
    resolved = (root / value).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Resource leaves algorithm root: {relative}")
    return resolved


def resource_path(root: Path, uri: str) -> Path:
    parsed = urlsplit(uri)
    if parsed.scheme != "celluniverse" or parsed.query or parsed.fragment:
        raise ValueError(f"Invalid resource URI: {uri}")
    return local_path(root, unquote(parsed.netloc + parsed.path))


def _sha_check(path: Path, expected: str, label: str, result: dict) -> None:
    result["hash_checks"] += 1
    if not isinstance(expected, str) or len(expected) != 64:
        result["errors"].append(f"Incomplete SHA256 binding: {label}")
    elif not path.is_file():
        result["errors"].append(f"Missing resource: {label} -> {path}")
    elif sha256(path) != expected:
        result["errors"].append(f"SHA256 mismatch: {label} -> {path}")


def check_preset(path: Path, root: Path) -> dict:
    """Check a YAML even when moved outside the algorithm directory."""
    import yaml

    root = root.resolve()
    result = {"name": path.name, "path": str(path), "hash_checks": 0,
              "resources": [], "native": [], "errors": []}
    packages = {}
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("YAML root must be a mapping")
        if not (document.get("studio_runtime") or document.get("hayes_demo")):
            raise ValueError("Published preset lacks a portable runtime binding")

        def walk(value, location=""):
            if isinstance(value, list):
                for index, item in enumerate(value):
                    walk(item, f"{location}[{index}]")
            elif isinstance(value, dict):
                for key, item in value.items():
                    where = f"{location}.{key}".strip(".")
                    if key == "resourceSha256":
                        if not isinstance(item, dict):
                            raise ValueError("resourceSha256 must be a mapping")
                        for uri, expected in item.items():
                            _sha_check(resource_path(root, uri), expected, uri, result)
                    if isinstance(item, str) and item.startswith(PREFIX):
                        if item == PYTHON_URI:
                            continue
                        target = resource_path(root, item)
                        result["resources"].append(str(target))
                        if not target.is_file():
                            result["errors"].append(f"Missing resource at {where}: {target}")
                        expected = value.get(key[:-4] + "Sha256") if key.endswith("Path") else value.get("sha256")
                        if expected is not None:
                            _sha_check(target, expected, where, result)
                        if key in ("binaryPath", "ledgerPath") or (key == "path" and location == "hayes_demo.binary"):
                            result["native"].append(str(target))
                        if key == "packageManifestPath" and target.is_file():
                            packages[str(target)] = value
                    walk(item, where)
        walk(document)
        for filename, controller in packages.items():
            package_file = Path(filename)
            contract = json.loads(package_file.read_text(encoding="utf-8"))
            base = package_file.parent.parent if contract.get("schema") == "cell_lumen_selection_package_v1" else package_file.parent
            for relative, expected in contract.get("files", {}).items():
                dependency = local_path(base, relative)
                if not dependency.is_relative_to(root):
                    raise ValueError(f"Package dependency leaves algorithm root: {relative}")
                _sha_check(dependency, expected, relative, result)
            fields = {"checkpoint": "checkpointSha256", "normalizer": "normalizerSha256",
                      "endpoint_marker": "endpointMarkerSha256", "ledger": "ledgerSha256",
                      "shape_settings": "shapeSettingsSha256", "training_domain": "trainingDomainSha256"}
            for component, expected in contract.get("components", {}).items():
                field = fields.get(component)
                if field and controller.get(field) != expected:
                    result["errors"].append(f"Package component pin differs from YAML: {package_file.name}.{component}")
        result["resources"] = sorted(set(result["resources"]))
        result["native"] = sorted(set(result["native"]))
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        result["errors"].append(str(exc))
    result["passed"] = not result["errors"]
    return result


def inspect_native(path: Path, system: str | None = None, machine: str | None = None) -> dict:
    """Inspect bytes without executing a possibly incompatible binary."""
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    machine = {"aarch64": "arm64", "amd64": "x86_64", "x64": "x86_64"}.get(machine, machine)
    result = {"path": str(path), "format": "unknown", "architectures": [], "compatible": False,
              "host": {"system": system, "architecture": machine}}
    try:
        with path.open("rb") as stream:
            head = stream.read(64)
            if head[:4] in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe"):
                cpu = struct.unpack_from("<I", head, 4)[0]
                result.update(format="Mach-O", architectures=[{0x100000c: "arm64", 0x1000007: "x86_64"}.get(cpu, str(cpu))])
            elif head[:4] == b"\xca\xfe\xba\xbe":
                count = struct.unpack_from(">I", head, 4)[0]
                if count > 32:
                    raise ValueError("Unreasonable universal binary architecture count")
                stream.seek(8)
                arches = [struct.unpack_from(">I", stream.read(20), 0)[0] for _ in range(count)]
                result.update(format="Mach-O", architectures=[{0x100000c: "arm64", 0x1000007: "x86_64"}.get(cpu, str(cpu)) for cpu in arches])
            elif head[:2] == b"MZ":
                offset = struct.unpack_from("<I", head, 60)[0]
                stream.seek(offset)
                pe = stream.read(6)
                if pe[:4] != b"PE\0\0":
                    raise ValueError("Invalid PE signature")
                cpu = struct.unpack_from("<H", pe, 4)[0]
                result.update(format="PE", architectures=[{0x8664: "x86_64", 0xaa64: "arm64", 0x14c: "x86"}.get(cpu, str(cpu))])
            elif head[:4] == b"\x7fELF":
                cpu = struct.unpack_from("<H" if head[5] == 1 else ">H", head, 18)[0]
                result.update(format="ELF", architectures=[{62: "x86_64", 183: "arm64"}.get(cpu, str(cpu))])
        expected = {"Darwin": "Mach-O", "Windows": "PE", "Linux": "ELF"}.get(system)
        result["compatible"] = result["format"] == expected and machine in result["architectures"]
        if not result["compatible"]:
            result["reason"] = (f"Pinned {result['format']} {','.join(result['architectures']) or 'unknown'} backend cannot run on "
                                f"{system} {machine}. A separately built binary does not replace historical YAML pins. "
                                "A verified platform binding is required; ML must not silently fall back.")
    except (OSError, ValueError, struct.error) as exc:
        result["reason"] = str(exc)
    return result


def check_resources(root: Path) -> dict:
    root = root.resolve()
    result = {"algorithm_root": str(root), "presets": [], "hash_checks": 0, "errors": []}
    try:
        manifest = json.loads((root / "portable_releases_manifest.json").read_text(encoding="utf-8"))
        for relative, binding in manifest["files"].items():
            _sha_check(local_path(root, relative), binding["sha256"], relative, result)
        expected_names = manifest["presets"]
        if not expected_names:
            raise ValueError("No published presets registered")
        folder = root / "config" / "Yaml_Cell_Illuminate"
        names = sorted(set(expected_names) | {p.name for p in folder.glob("*.yaml")})
        for name in names:
            if Path(name).name != name:
                raise ValueError(f"Invalid preset name: {name}")
            preset = check_preset(folder / name, root)
            result["presets"].append(preset)
            result["hash_checks"] += preset["hash_checks"]
            result["errors"].extend(f"{name}: {error}" for error in preset["errors"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result["errors"].append(str(exc))
    result["passed"] = not result["errors"]
    return result


def check_tracked_algorithm_resources(repo: Path, root: Path) -> dict:
    """Catch local-only assets and unexpanded LFS pointers before a teammate clones.

    This deliberately checks the Git index only when requested. Exported source
    archives and frozen applications have no Git metadata and use hash checks.
    Import records identify source files, not their current hashes: reviewed
    platform fixes may legitimately differ from the initial import.
    """
    result = {"checked_files": 0, "errors": []}
    try:
        repo, root = repo.resolve(), root.resolve()
        top = Path(subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
                                          text=True, stderr=subprocess.PIPE).strip()).resolve()
        if top != repo:
            raise ValueError("Run the tracked-resource check in the Studio Git repository, not its parent repository")
        tracked = set(subprocess.check_output(["git", "-C", str(repo), "ls-files", "-z"]).decode("utf-8").split("\0"))
        names = {"SOURCE_IMPORT.json", "portable_releases_manifest.json"}
        source = json.loads((root / "SOURCE_IMPORT.json").read_text(encoding="utf-8"))
        # The import receipt also recorded Finder metadata and one old run log.
        # They are evidence of the original copy, not source/runtime inputs.
        names.update(name for name in source["files"]
                     if Path(name).name != ".DS_Store" and not name.startswith("scripts/output/"))
        releases = json.loads((root / "portable_releases_manifest.json").read_text(encoding="utf-8"))
        names.update(releases["files"])  # Never exclude anything bound by a release.
        for name in sorted(names):
            path = local_path(root, name)
            relative = path.relative_to(repo).as_posix()
            result["checked_files"] += 1
            if relative not in tracked:
                result["errors"].append(f"Algorithm file is not tracked by Studio Git: {relative}")
            if not path.is_file():
                result["errors"].append(f"Missing tracked algorithm file: {relative}")
                continue
            with path.open("rb") as stream:
                if stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    result["errors"].append(f"Unexpanded Git LFS pointer: {relative}; fetch actual assets before use")
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        result["errors"].append(str(exc))
    result["passed"] = not result["errors"]
    return result


def check_python() -> dict:
    result = {"executable": sys.executable, "version": platform.python_version(), "errors": [], "versions": {}}
    if sys.version_info < (3, 11):
        result["errors"].append("Python 3.11 or newer is required by the frozen ML runtimes")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
        result["errors"].append("Python assertions must remain enabled; unset PYTHONOPTIMIZE")
    for name in PYTHON_MODULES:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError, ModuleNotFoundError):
            found = False
        if not found:
            result["errors"].append(f"Missing Python module: {name}")
    if not result["errors"]:
        try:
            process = subprocess.run([sys.executable, "-E", "-B", "-c", FUNCTIONAL_PROBE],
                                     capture_output=True, text=True, timeout=45)
            if process.returncode:
                result["errors"].append("Functional dependency check failed: " + process.stderr[-1600:])
            else:
                result["versions"] = json.loads(process.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
            result["errors"].append(str(exc))
    result["passed"] = not result["errors"]
    return result


def build_native(root: Path, cmake_args: list[str], jobs: int) -> dict:
    cmake = shutil.which("cmake")
    if not cmake:
        raise RuntimeError("CMake is missing. Install CMake and OpenCV development libraries before --build.")
    build = root / "build"
    commands = [[cmake, "-S", str(REPO / "native"), "-B", str(build),
                 "-DCMAKE_BUILD_TYPE=Release", f"-DCELLUNIVERSE_CPP_ROOT={root}", *cmake_args],
                [cmake, "--build", str(build), "--config", "Release", "--target", "celluniverse",
                 "standalone_candidate_ledger_audit", "--parallel", str(jobs)]]
    for command in commands:
        print("Running:", subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, check=True)
    staged = []
    suffix = ".exe" if os.name == "nt" else ""
    for stem in ("celluniverse", "standalone_candidate_ledger_audit"):
        filename = stem + suffix
        generated = next((candidate for candidate in (build / "Release" / filename, build / filename)
                          if candidate.is_file()), None)
        if generated is None:
            raise RuntimeError(f"CMake finished without expected executable: {filename}")
        destination = build / filename
        if generated != destination:
            shutil.copy2(generated, destination)
        staged.append(str(destination))
    return {"directory": str(build), "commands": commands, "default_executables": staged,
            "historical_presets_rebound": False,
            "note": "Built current source only. Original YAMLs, model manifests and checkpoints are unchanged."}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check resources, platform and Python (also the default)")
    parser.add_argument("--resources-only", action="store_true", help="Static hashes only; not proof an algorithm can run")
    parser.add_argument("--require-tracked", action="store_true", help="Also require algorithm source and assets in this Studio Git index, with no LFS pointers")
    parser.add_argument("--algorithm-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--preset", type=Path, help="Also verify a moved or renamed published preset against the explicit root")
    parser.add_argument("--json", type=Path, help="Save machine readable results to this file")
    parser.add_argument("--build", action="store_true", help="Build current native source; never substitute historical pinned executables")
    parser.add_argument("--cmake-arg", action="append", default=[], help="One configure argument, e.g. --cmake-arg=-DOpenCV_DIR=...")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        import yaml  # noqa: F401
    except ImportError:
        print('PyYAML missing. Activate your environment and run: python -m pip install -e ".[g2]"', file=sys.stderr)
        return 2
    root = args.algorithm_root.expanduser().resolve()
    report = {"schema": "studio_standalone_check_v1", "scope": "static resources" if args.resources_only else "resources, platform and Python"}
    report["resources"] = check_resources(root)
    errors = list(report["resources"]["errors"])
    if args.require_tracked:
        report["tracked_resources"] = check_tracked_algorithm_resources(REPO, root)
        errors.extend(report["tracked_resources"]["errors"])
    if args.preset:
        report["moved_preset"] = check_preset(args.preset.expanduser().resolve(), root)
        errors.extend(report["moved_preset"]["errors"])
    if args.build and not errors:
        try:
            report["build"] = build_native(root, args.cmake_arg, args.jobs)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            errors.append(f"Native build failed: {exc}")
    if not args.resources_only:
        paths = {p for entry in report["resources"]["presets"] for p in entry["native"]}
        report["native"] = [inspect_native(Path(p)) for p in sorted(paths)]
        errors.extend(f"{item['path']}: {item.get('reason', 'incompatible')}" for item in report["native"] if not item["compatible"])
        report["python"] = check_python()
        errors.extend(report["python"]["errors"])
    report.update(passed=not errors, errors=errors,
                  limitations=["No inference, clean machine test, GPU test or application store certification is performed.",
                               "Native architecture compatibility does not verify dynamic library availability or output equivalence."])
    for entry in report["resources"]["presets"]:
        print(f"{'PASS' if entry['passed'] else 'FAIL'} {entry['name']} ({entry['hash_checks']} checks)")
    print(f"Resources: {report['resources']['hash_checks']} SHA256 checks")
    if args.require_tracked:
        print(f"Git resource closure: {report['tracked_resources']['checked_files']} files checked")
    for error in errors:
        print("FAIL:", error)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("PASS" if report["passed"] else "FAIL", "-", report["scope"])
    print("No inference performed. Historical release pins and models were not changed.")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
