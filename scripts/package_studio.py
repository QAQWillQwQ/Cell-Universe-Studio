#!/usr/bin/env python3
"""Build and check a self contained candidate; never replace the installed app.

This produces a reviewable candidate, not an assertion of store compliance.
Signing credentials, platform validation and third party license review are
separate release gates. Original YAML and source runtime files stay unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import plistlib
import subprocess
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
NAME = "Cell Universe Studio"
SCHEMA = "cell_genesis_bundle_artifacts_v1"
MACH_HEADERS = {b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe",
                b"\xfe\xed\xfa\xce", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}
_dependencies_spec = importlib.util.spec_from_file_location("studio_packaging_dependencies", ROOT / "packaging/dependencies.py")
_dependencies = importlib.util.module_from_spec(_dependencies_spec)
_dependencies_spec.loader.exec_module(_dependencies)
_setup_spec = importlib.util.spec_from_file_location("studio_packaging_setup", ROOT / "scripts/setup_standalone.py")
_setup = importlib.util.module_from_spec(_setup_spec)
_setup_spec.loader.exec_module(_setup)
_workspace_spec = importlib.util.spec_from_file_location("studio_build_workspace", ROOT / "packaging/build_workspace.py")
_workspace = importlib.util.module_from_spec(_workspace_spec)
_workspace_spec.loader.exec_module(_workspace)
_snapshot_spec = importlib.util.spec_from_file_location("studio_source_snapshot", ROOT / "packaging/source_snapshot.py")
_snapshot = importlib.util.module_from_spec(_snapshot_spec)
_snapshot_spec.loader.exec_module(_snapshot)
PACKAGE_SCHEMAS = {"native_neural_package_actual_views_v3", "cell_lumen_selection_package_v1"}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_reference_gt_payload(source: Path, bundled: Path) -> dict:
    """Require the full byte-exact reference library in the finished bundle."""
    from celluniverse_napari_app.annotations.ground_truth_library import verify_library
    source_report = verify_library(source)
    bundle_report = verify_library(bundled)
    if sha256(source / "manifest.json") != sha256(bundled / "manifest.json") or source_report != bundle_report:
        raise RuntimeError("Bundled reference GT library does not match the source snapshot")
    return bundle_report


def native_kind(path: Path) -> str | None:
    with path.open("rb") as stream:
        head = stream.read(4)
    return "macho" if head in MACH_HEADERS else "pe" if head[:2] == b"MZ" else None


def macho_identity(path: Path) -> dict:
    """Identify executable bytes while allowing dylib paths and signatures to change.

    Only thin Mach-O 64 is supported. Every file-backed section and all of
    __LINKEDIT outside the code signature are checked. Unsupported formats fail
    closed; magic bytes alone are never evidence of equivalent computation.
    """
    data = path.read_bytes()
    if data[:4] == b"\xcf\xfa\xed\xfe":
        endian = "<"
    elif data[:4] == b"\xfe\xed\xfa\xcf":
        endian = ">"
    else:
        raise RuntimeError(f"Dependency relocation requires a supported thin Mach-O 64: {path}")
    if len(data) < 32:
        raise RuntimeError(f"Truncated Mach-O header: {path}")
    _, cpu, subtype, filetype, count, command_bytes, flags, reserved = struct.unpack_from(endian + "IiiIIIII", data)
    limit = 32 + command_bytes
    if limit > len(data):
        raise RuntimeError(f"Invalid Mach-O load command bounds: {path}")
    sections, segments, commands, libraries = [], [], [], []
    signature = None
    linkedit = None
    cursor = 32
    for _ in range(count):
        if cursor + 8 > limit:
            raise RuntimeError(f"Invalid Mach-O command count: {path}")
        command, size = struct.unpack_from(endian + "II", data, cursor)
        if size < 8 or cursor + size > limit:
            raise RuntimeError(f"Invalid Mach-O command size: {path}")
        payload = data[cursor:cursor + size]
        if command == 0x19:  # LC_SEGMENT_64
            if size < 72:
                raise RuntimeError(f"Invalid Mach-O segment: {path}")
            _, _, rawname, address, virtual_size, offset, file_size, maximum, initial, nsects, segflags = struct.unpack_from(endian + "II16sQQQQiiII", payload)
            name = rawname.rstrip(b"\0").decode("ascii")
            if offset + file_size > len(data) or 72 + 80 * nsects > size:
                raise RuntimeError(f"Invalid Mach-O segment bounds: {path}")
            if name == "__LINKEDIT":
                linkedit = (offset, file_size)
            else:
                segments.append((name, address, virtual_size, maximum, initial, segflags))
            for index in range(nsects):
                values = struct.unpack_from(endian + "16s16sQQIIIIIIII", payload, 72 + index * 80)
                section, segment, address, length, offset, align, reloff, nreloc, sflags, r1, r2, r3 = values
                zerofill = (sflags & 0xff) in {1, 12, 18}
                if (not zerofill and offset + length > len(data)) or reloff + nreloc * 8 > len(data):
                    raise RuntimeError(f"Invalid Mach-O section bounds: {path}")
                digest = "zerofill" if zerofill else hashlib.sha256(data[offset:offset + length]).hexdigest()
                relocation = hashlib.sha256(data[reloff:reloff + nreloc * 8]).hexdigest()
                sections.append((section.hex(), segment.hex(), address, length, align, sflags, r1, r2, r3, digest, relocation))
        elif command == 0x1d:  # LC_CODE_SIGNATURE
            if size != 16:
                raise RuntimeError(f"Invalid code signature command: {path}")
            signature = struct.unpack_from(endian + "II", payload, 8)
        elif command in {0xc, 0xd, 0x80000018, 0x8000001f, 0x20, 0x80000023}:
            if size < 24:
                raise RuntimeError(f"Invalid dylib command: {path}")
            name_offset, timestamp, version, compatibility = struct.unpack_from(endian + "IIII", payload, 8)
            if not 24 <= name_offset < size:
                raise RuntimeError(f"Invalid dylib name: {path}")
            name = payload[name_offset:].split(b"\0", 1)[0].decode("utf-8")
            libraries.append((command, Path(name).name, timestamp, version, compatibility))
        elif command == 0x8000001c:  # LC_RPATH: audited separately after relocation.
            pass
        else:
            commands.append((command, payload.hex()))
        cursor += size
    if cursor != limit or not sections:
        raise RuntimeError(f"Malformed or sectionless Mach-O: {path}")
    link_digest = None
    if linkedit is not None:
        start, length = linkedit
        end = start + length
        if signature is not None:
            sigstart, sigsize = signature
            if not start <= sigstart <= sigstart + sigsize <= end:
                raise RuntimeError(f"Signature lies outside __LINKEDIT: {path}")
            link_bytes = data[start:sigstart] + data[sigstart + sigsize:end]
        else:
            link_bytes = data[start:end]
        link_digest = hashlib.sha256(link_bytes.rstrip(b"\0")).hexdigest()
    return {"header": (cpu, subtype, filetype, flags, reserved), "segments": segments,
            "sections": sections, "commands": commands, "libraries": libraries,
            "linkedit_without_signature": link_digest}


def verify_native_relocation(source: Path, destination: Path) -> None:
    if native_kind(source) != "macho" or native_kind(destination) != "macho":
        raise RuntimeError(f"Changed native format has no verified relocation rule: {source}")
    if macho_identity(source) != macho_identity(destination):
        raise RuntimeError(f"Native code or data changed; not a dependency relocation: {source}")


def _package_manifest(path: Path) -> dict | None:
    if path.suffix != ".json":
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        return None
    if isinstance(value, dict) and value.get("schema") in PACKAGE_SCHEMAS and isinstance(value.get("components"), dict):
        return value
    return None


def manifest_ledger_bindings(source_root: Path, selected: Path | None) -> dict[str, set[str]]:
    """Bind each manifest to the ledger paths named by its included controllers."""
    bindings = {}
    root = source_root.resolve()
    digests = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".yaml", ".yml"}:
            continue
        if not _dependencies.include_resource(path.relative_to(root), selected):
            continue
        text = path.read_text(encoding="utf-8")
        if "packageManifestPath" not in text:
            continue
        import yaml
        document = yaml.safe_load(text)
        seen = set()

        def walk(value):
            if not isinstance(value, (dict, list)) or id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, dict):
                if "packageManifestPath" in value:
                    targets = {}
                    for field in ("packageManifestPath", "ledgerPath"):
                        uri = value.get(field)
                        if not isinstance(uri, str):
                            raise RuntimeError(f"Missing {field} beside package manifest in {path}")
                        target = _setup.resource_path(root, uri)
                        relative = target.relative_to(root)
                        if not target.is_file() or not _dependencies.include_resource(relative, selected):
                            raise RuntimeError(f"Controller references an absent or excluded resource: {uri}")
                        if target not in digests:
                            digests[target] = sha256(target)
                        expected = value.get(field[:-4] + "Sha256")
                        if expected != digests[target]:
                            raise RuntimeError(f"Controller source SHA256 mismatch for {field} in {path}")
                        targets[field] = relative.as_posix()
                    bindings.setdefault(targets["packageManifestPath"], set()).add(targets["ledgerPath"])
                for child in value.values():
                    walk(child)
            else:
                for child in value:
                    walk(child)

        walk(document)
    return bindings


def validate_default_backends(root: Path, *, system: str | None = None, machine: str | None = None) -> list[dict]:
    system = system or platform.system()
    suffix = ".exe" if system == "Windows" else ""
    reports = []
    for name in ("celluniverse", "standalone_candidate_ledger_audit"):
        target = root / "build" / (name + suffix)
        if not target.is_file():
            raise RuntimeError(f"Missing default native backend: {target}. Build and stage native targets before packaging.")
        report = _setup.inspect_native(target, system=system, machine=machine)
        if not report["compatible"]:
            raise RuntimeError(f"Incompatible default native backend: {target}: {report.get('reason', '')}")
        reports.append(report)
    return reports


def prepare_artifact(source_root: Path, bundled_root: Path, *, platform_candidate: Path | None = None) -> dict:
    """Record native dependency relocation, then refresh derived manifest pins.

    Only native artifacts may initially differ. Rebuilt algorithm source is not
    considered equivalent by this mapping; it needs its own comparison receipt.
    """
    changed = {}
    replacements = {}
    json_resources = []
    selected = _dependencies.platform_candidate(source_root, platform_candidate)
    bindings = manifest_ledger_bindings(source_root, selected)
    native_resources = {}
    for existing in (bundled_root / "runtime").glob("platform_*"):
        if existing.is_dir() and (selected is None or existing.relative_to(bundled_root) != selected):
            raise RuntimeError(f"Unselected platform experiment present in bundle: {existing.name}")
    for source in sorted(source_root.rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(source_root)
        if not _dependencies.include_resource(relative, selected):
            continue
        destination = bundled_root / relative
        if not destination.is_file():
            raise RuntimeError(f"Missing bundled algorithm resource: {relative}")
        before, after = sha256(source), sha256(destination)
        if native_kind(source) is not None:
            native_resources[relative.as_posix()] = (before, after)
            replacements.setdefault(before, set()).add(after)
        package_document = _package_manifest(source)
        if package_document is not None:
            json_resources.append((source, destination, before, package_document))
            continue
        if before == after:
            continue
        if native_kind(source) is None:
            raise RuntimeError(f"Unexpected mutation of algorithm resource: {relative}")
        verify_native_relocation(source, destination)
        changed[relative.as_posix()] = {"source_sha256": before, "packaged_sha256": after,
                                      "kind": "dependency_relocation"}
    # Frozen package manifests identify bundled ledger executables by checksum.
    # Only copies are rewritten, and the manifest's original digest is retained.
    for source, destination, before, document in json_resources:
        updated = {**document, "components": dict(document["components"])}
        ledger = updated["components"].get("ledger")
        ledger_paths = bindings.get(source.relative_to(source_root).as_posix(), set())
        if ledger_paths:
            targets = set()
            for ledger_path in ledger_paths:
                identity = native_resources.get(ledger_path)
                if identity is None or identity[0] != ledger:
                    raise RuntimeError(f"Package ledger does not match its controller source: {source} -> {ledger_path}")
                targets.add(identity[1])
        else:
            targets = replacements.get(ledger, set()) if isinstance(ledger, str) else set()
        if len(targets) > 1:
            raise RuntimeError(f"Ambiguous relocated ledger for package manifest: {source}. Each manifest must bind one packaged ledger identity.")
        if targets:
            updated["components"]["ledger"] = next(iter(targets))
        current = json.loads(destination.read_text(encoding="utf-8"))
        if current != document and current != updated:
            raise RuntimeError(f"Unexpected mutation of package manifest: {source.relative_to(source_root)}")
        if updated != document:
            destination.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            changed[source.relative_to(source_root).as_posix()] = {
                "source_sha256": before, "packaged_sha256": sha256(destination),
                "kind": "derived_manifest"}
    manifest = {"schema": SCHEMA, "platform": sys.platform, "machine": platform.machine(),
                "production_eligible": False,
                "selected_platform_candidate": selected.as_posix() if selected is not None else None,
                "files": changed}
    (bundled_root / "bundle_artifacts.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_packaged_payload(source_root: Path, bundled_root: Path, mapping: dict, *,
                            platform_candidate: Path | None = None) -> int:
    """Check the final sealed bytes, including unchanged checkpoints and scripts."""
    recorded = json.loads((bundled_root / "bundle_artifacts.json").read_text(encoding="utf-8"))
    if recorded != mapping:
        raise RuntimeError("Bundle artifact mapping changed after preparation")
    selected = _dependencies.platform_candidate(source_root, platform_candidate)
    checked = 0
    for source in source_root.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(source_root)
        if not _dependencies.include_resource(relative, selected):
            continue
        destination = bundled_root / relative
        record = mapping["files"].get(relative.as_posix())
        expected = record["packaged_sha256"] if record else sha256(source)
        if not destination.is_file() or sha256(destination) != expected:
            raise RuntimeError(f"Bundled resource changed after preparation or signing: {relative}")
        checked += 1
    return checked


def bind_monitor_backends(bundle: Path, cell_lumen: Path, provenance: dict) -> tuple[dict, dict]:
    """Bind snapshotted Monitor detectors to the same relocated binaries as Auto Detect.

    Relative dylib imports stop working if a Mach-O is copied out of the App.
    A small pinned launcher survives that copy and verifies the native image
    in the installed App. Propagate changed SHA256 literals through the release
    dependency graph. Every other byte of the source profiles is retained.
    """
    import re

    original = ROOT / "algorithms/FullPipeline/engine"
    embedded = bundle / "Contents/Resources/algorithms/FullPipeline/engine"
    prefix = "algorithms/FullPipeline/engine/"
    release = dict(provenance["files"])
    derived = {}
    hashes = {}
    native_dir = Path("runtime/cell_lumen_g2_expanded108_s300r300/native")
    for name in ("celluniverse", "standalone_candidate_ledger_audit"):
        relative = native_dir / name
        source = original / relative
        if sha256(ROOT / "algorithms/CellLumen" / relative) != sha256(source):
            raise RuntimeError("Monitor detector source differs from packaged detector: " + name)
        native = cell_lumen / relative
        verify_native_relocation(source, native)
        executable_hash = sha256(native)
        script = (
            '#!/bin/sh\nset -eu\n'
            f'native="${{CELL_GENESIS_CPP_ROOT:?Missing Studio runtime}}/{relative.as_posix()}"\n'
            'digest=$(/usr/bin/shasum -a 256 < "$native")\n'
            f'if [ "${{digest%% *}}" != "{executable_hash}" ]; then\n'
            '    echo "Bundled detector identity changed" >&2\n    exit 1\nfi\n'
            'exec "$native" "$@"\n'
        ).encode()
        raw_hash = sha256(source)
        hashes[raw_hash] = hashlib.sha256(script).hexdigest()
        derived[relative] = script

    # Follow only existing digest references. If two intermediate bindings
    # change on different passes, always derive the new bytes from the source.
    documents = {Path(name[len(prefix):]): (ROOT / name).read_bytes() for name in release
                 if name.startswith(prefix) and Path(name).suffix in {".yaml", ".json", ".py"}}
    digest_pattern = re.compile(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
    for _ in range(len(documents) + 1):
        previous = hashes.copy()
        for relative, raw in documents.items():
            updated = digest_pattern.sub(lambda match: previous.get(
                match[0].decode(), match[0].decode()).encode(), raw)
            if updated != raw:
                hashes[release[prefix + relative.as_posix()]] = hashlib.sha256(updated).hexdigest()
                derived[relative] = updated
        if hashes == previous:
            break
    else:
        raise RuntimeError("Cyclic digest references in Monitor release")

    bindings = {}
    for relative, data in derived.items():
        key = prefix + relative.as_posix()
        before = release[key]
        after = hashlib.sha256(data).hexdigest()
        path = embedded / relative
        if not path.resolve().is_relative_to(embedded.resolve()):
            raise RuntimeError("Monitor data links outside its release: " + str(relative))
        if path.exists() and sha256(path) not in {before, after}:
            raise RuntimeError("Unexpected packaged Monitor resource: " + str(relative))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if relative.parent == native_dir:
            path.chmod(0o755)
        release[key] = after
        bindings[relative.as_posix()] = {"source_sha256": before, "packaged_sha256": after}

    # The historical dispatch invokes executable Python adapters by shebang.
    for name in ("hayes_native_brightness_retry.py", "acquisition_native_detector.py",
                 "cell_lumen_surface_detector.py", "cell_lumen_radial_center_detector.py"):
        (embedded / "scripts" / name).chmod(0o755)
    python = bundle / "Contents/MacOS/python3"
    if not python.exists():
        python.symlink_to("CellGenesisWorker")
    if python.resolve(strict=True) != (python.parent / "CellGenesisWorker").resolve(strict=True):
        raise RuntimeError("Monitor interpreter does not resolve to this App's worker")
    return {"files": release}, bindings


def archive_macos_candidate(bundle: Path, output: Path) -> dict:
    """Keep executable permissions and framework links when the app is transferred."""
    import tempfile
    import zipfile

    archive = output / "Cell-Universe-Studio-macOS.zip"
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        partial = Path(temporary) / archive.name
        subprocess.run(["/usr/bin/ditto", "-c", "-k", "--sequesterRsrc", "--keepParent",
                        str(bundle), str(partial)], check=True)
        with zipfile.ZipFile(partial) as saved:
            saved.getinfo(f"{bundle.name}/Contents/Info.plist")
            if corrupt := saved.testzip():
                raise ValueError(f"Unreadable transfer archive member: {corrupt}")
        digest = sha256(partial)
        partial.replace(archive)
    return {"path": str(archive), "bytes": archive.stat().st_size, "sha256": digest}


def monitor_acceptance_sandbox(bundle: Path, evidence: Path) -> list[str]:
    """Prevent a candidate on a developer Mac from silently borrowing its build environment."""
    protected = {ROOT, ROOT.parent / "C++", Path("/opt/anaconda3"), Path("/opt/homebrew"),
                 Path("/usr/local"), Path("/Volumes/T9"), Path(sys.prefix), Path(sys.base_prefix)}
    # macOS itself supplies /usr/bin and /System/Library. Only protect developer prefixes.
    protected.difference_update({Path("/"), Path("/usr"), Path("/System"), Path("/System/Library")})
    terms = " ".join("(subpath " + json.dumps(str(path.resolve()), ensure_ascii=False) + ")"
                     for path in sorted(protected))
    allowed = [bundle.resolve(), evidence.resolve()]
    # Package output and inputs may reside on T9 or inside the source repository.
    exclusions = " ".join("(require-not (subpath " + json.dumps(str(path), ensure_ascii=False) + "))"
                          for path in allowed)
    profile = ("(version 1)(allow default)(deny network*)"
               "(deny file-read-data file-map-executable (require-all (require-any " + terms +
               ") " + exclusions + "))")
    return ["/usr/bin/sandbox-exec", "-p", profile]


def check_monitor_run(worker: Path, resources: Path, output: Path, environment: dict) -> dict:
    """Exercise the native detector and a complete temporal transition with frozen workers."""
    import tempfile
    import numpy as np
    import tifffile
    from celluniverse_napari_app.runtime.run_layout import SETUP_NAME, run_path

    directory = Path(tempfile.mkdtemp(prefix="monitor smoke ", dir=output))
    images = directory / "TIFFs"
    images.mkdir()
    z, y, x = np.indices((19, 96, 96))
    for frame in (1, 2):
        image = np.full(z.shape, 140.0)
        for cx, cy in ((30, 30), (64, 60)):
            image += 9000 * np.exp(-0.5 * (((x - cx - frame + 1) / 6) ** 2
                                            + ((y - cy) / 6) ** 2 + ((z - 9) / 2.8) ** 2))
        tifffile.imwrite(images / f"smoke_t{frame:03d}.tif", image.astype("uint16"), photometric="minisblack")
    engine = resources / "algorithms/FullPipeline/engine"
    session = directory / "run"
    parameters = directory / "renamed monitor parameters.yml"
    release = json.loads((engine.parent / "SOURCE_IMPORT.json").read_text(encoding="utf-8"))
    parameters.write_bytes((engine / release["scientific_default_profile"]).read_bytes())
    session.mkdir()
    config = session / SETUP_NAME
    config.write_text(json.dumps({"schema": "cell_universe_assisted_v1", "mode": "automatic", "engine_yaml": str(parameters),
                                  "start": 1, "end": 2, "dataset": "Smoke", "input_dir": str(images),
                                  "output_root": str(session), "studio_source": str(resources / "pipeline_studio_source")}))
    # Match the environment of a Finder launch. In particular, do not inherit a
    # developer DYLD/Tcl/Python path, conda activation or alternate science engine.
    environment = {name: value for name, value in environment.items() if
                   name in {"HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"}}
    environment = {**environment, "CELLUNIVERSE_STUDIO_SESSION_DIR": str(session),
                   "QT_QPA_PLATFORM": "offscreen", "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                   "PYTHONDONTWRITEBYTECODE": "1"}
    # Disposable caches stay in the isolated evidence directory, including when
    # the candidate itself resides on a protected external build drive.
    # The worker takes its session lock in the user's Application Support.
    # Test a fresh account without touching any real run's lock or settings.
    for variable, name in (("HOME", "home"), ("TMPDIR", "temp"), ("NUMBA_CACHE_DIR", "numba"),
                           ("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "cache")):
        destination = directory / name
        destination.mkdir()
        environment[variable] = str(destination)
    sandbox = monitor_acceptance_sandbox(resources.parent.parent, directory)
    with (directory / "worker.log").open("wb") as log:
        for args in (["prepare", "--config", str(config), "--cpp-root", str(engine)], ["run", "--session", str(session)]):
            subprocess.run([*sandbox, str(worker), "-B", str(engine / "scripts/assisted_pipeline.py"), *args],
                           env=environment, cwd=directory, check=True, timeout=600, stdout=log, stderr=subprocess.STDOUT)
    status = json.loads(run_path(session, "status.json").read_text())
    csv = run_path(session, "result.csv")
    if (status.get("state") != "completed" or status.get("completed_transitions") != 1 or
            not status.get("full_algorithm_stages_completed") or sha256(csv) != status.get("csv_sha256")):
        raise RuntimeError("Packaged Monitor did not complete both frames and verify its CSV: " + str(directory))
    runtime_report = directory / "runtime.json"
    native = resources / "algorithms/CellLumen/runtime/cell_lumen_g2_expanded108_s300r300/native/celluniverse"
    native_output = directory / "detector"
    native_output.mkdir()
    config = run_path(session, "transitions") / "f0001/Smoke/baseline/brightness_config.yaml"
    probes = {"worker": [str(worker), "--studio-self-test", "--report", str(runtime_report)],
              "detector": [str(native), "--cell-lumen", str(images / "smoke_t001.tif"), str(native_output),
                           str(config), str(native_output / "cells.csv")]}
    libraries = {}
    bundle = resources.parent.parent.resolve()
    for name, command in probes.items():
        loader_log = directory / (name + "_libraries.log")
        with loader_log.open("wb") as trace:
            subprocess.run([*sandbox, "/usr/bin/env", "DYLD_PRINT_LIBRARIES=1", *command], cwd=directory, env=environment,
                           stdout=subprocess.DEVNULL, stderr=trace, check=True, timeout=180)
        libraries[name] = check_loaded_macos_images(loader_log, bundle)
    runtime = json.loads(runtime_report.read_text())
    if not runtime.get("frozen") or Path(runtime["executable"]).resolve() != worker.resolve():
        raise RuntimeError("Monitor runtime probe did not run inside the relocated worker")
    return {"frames": 2, "completed_transitions": 1, "csv_sha256": status["csv_sha256"],
            "loaded_mach_images": libraries, "developer_paths_denied": True, "network_denied": True, "evidence": str(directory), "clean_machine_verified": False}


def check_loaded_macos_images(log: Path, bundle: Path) -> int:
    """Require actual dyld images for the executable, SDK libraries and App dependencies."""
    import re
    pattern = re.compile(r"^dyld\[\d+\]: <[0-9A-Fa-f-]+> (/.*)$")
    images = {Path(match[1]).resolve() for line in log.read_text(errors="replace").splitlines()
              if (match := pattern.match(line))}
    if not any(path.is_relative_to(bundle) for path in images):
        raise RuntimeError("No relocated App images were recorded in " + str(log))
    system_roots = (Path("/System/Library"), Path("/usr/lib"), Path("/Library/Apple/System"),
                    Path("/System/Volumes/Preboot/Cryptexes"), Path("/private/preboot/Cryptexes"))
    external = [str(path) for path in images if not any(path.is_relative_to(root) for root in (bundle, *system_roots))]
    if external:
        raise RuntimeError("Monitor loaded native code outside this App or macOS: " + ", ".join(sorted(external)))
    return len(images)


def check_relocated_monitor(bundle: Path, output: Path, environment: dict) -> dict:
    """Move the candidate, keeping the original install and user sessions untouched."""
    import tempfile
    directory = Path(tempfile.mkdtemp(prefix="Transfer to another Mac ", dir=output))
    moved = directory / bundle.name
    bundle.rename(moved)
    try:
        result = check_monitor_run(moved / "Contents/MacOS/CellGenesisWorker", moved / "Contents/Resources",
                                   output, environment)
        return dict(result, relocated=True)
    finally:
        moved.rename(bundle)
        directory.rmdir()


def seal_candidate(bundle: Path, source_root: Path, bundled_root: Path, mapping: dict, *,
                   platform_candidate: Path | None = None) -> int:
    if sys.platform == "darwin":
        # PyInstaller already signed nested code. Sign only the outer app after
        # manifest changes: --deep here could mutate the ledger hashes we pinned.
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(bundle)], check=True)
        subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(bundle)], check=True)
    return verify_packaged_payload(source_root, bundled_root, mapping, platform_candidate=platform_candidate)


def audit_macos_dependencies(bundle: Path) -> dict:
    """Reject external Homebrew/Conda libraries and absent bundled dependencies."""
    bundle = bundle.resolve()
    files = [path for path in bundle.rglob("*")
             if path.is_file() and not any(part.startswith("._") for part in path.parts)]
    names = {path.name for path in files}
    errors, checked = [], 0
    for path in sorted({path.resolve() for path in files}):
        if native_kind(path) != "macho":
            continue
        checked += 1
        output = subprocess.run(["/usr/bin/otool", "-L", str(path)], text=True,
                                capture_output=True, check=True).stdout
        for line in output.splitlines()[1:]:
            dependency = line.strip().split(" (", 1)[0]
            if not dependency or dependency.endswith(":"):
                continue
            if dependency.startswith(("/usr/lib/", "/System/Library/")):
                continue
            if dependency.startswith("/"):
                errors.append(f"{path.relative_to(bundle)} -> external {dependency}")
            elif dependency.startswith("@loader_path/"):
                resolved = path.parent / dependency[len("@loader_path/"):]
                if not resolved.is_file():
                    errors.append(f"{path.relative_to(bundle)} -> missing {dependency}")
            elif dependency.startswith(("@rpath/", "@executable_path/")):
                if Path(dependency).name not in names:
                    # otool -L also prints LC_ID_DYLIB. Rust extension modules
                    # can use an install name different from their filename.
                    identity = subprocess.run(["/usr/bin/otool", "-D", str(path)],
                                              text=True, capture_output=True, check=True).stdout
                    own_ids = {line.strip() for line in identity.splitlines()[1:]}
                    if dependency not in own_ids:
                        errors.append(f"{path.relative_to(bundle)} -> absent {dependency}")
            else:
                errors.append(f"{path.relative_to(bundle)} -> unresolved {dependency}")
    return {"checked_native_files": checked, "errors": errors,
            "note": "Imports are also exercised by frozen self test; GPU and all YAML routes need separate tests."}


def inventory_dependencies() -> list[dict]:
    return sorted([{"name": dist.metadata.get("Name", "unknown"), "version": dist.version,
                    "license": dist.metadata.get("License-Expression") or dist.metadata.get("License", "unknown")}
                   for dist in importlib.metadata.distributions()], key=lambda row: row["name"].lower())


def check_environment(environment: dict | None = None) -> dict:
    modules = ("PyInstaller", "napari", "PyQt5.QtWebEngineWidgets", "torch", "cv2", "numpy", "yaml",
               "scipy.ndimage", "scipy.spatial", "scipy.optimize", "scipy.fft", "tifffile", "imagecodecs", "imageio_ffmpeg")
    errors = []
    if sys.version_info < (3, 11):
        errors.append("Python 3.11 or later is required by the frozen G2 runtime")
    for module in modules:
        probe = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True,
                               env=environment, timeout=120)
        if probe.returncode:
            errors.append(f"{module}: {probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else 'import failed'}")
    codecs = None
    if not errors:
        probe = subprocess.run([sys.executable, "-c",
            "import json; from celluniverse_napari_app.validation.codec_acceptance import verify_codecs; print(json.dumps(verify_codecs()))"],
            capture_output=True, text=True, env=environment, timeout=120)
        if probe.returncode:
            errors.append("Codec decode check failed: " + probe.stderr[-1600:])
        else:
            codecs = json.loads(probe.stdout.strip().splitlines()[-1])
    return {"python": sys.executable, "version": sys.version, "errors": errors, "codecs": codecs}


def artifact_paths(destination: Path) -> tuple[Path, Path, Path]:
    if sys.platform == "darwin":
        bundle = destination / (NAME + ".app")
        return bundle, bundle / "Contents/Frameworks/algorithms/CellLumen", bundle / "Contents/MacOS/CellGenesisWorker"
    bundle = destination / NAME
    return bundle, bundle / "_internal/algorithms/CellLumen", bundle / "CellGenesisWorker.exe"


def build(output: Path, *, prepare_only: bool = False, platform_candidate: Path | None = None,
          dataset_cases: Path | None = None) -> dict:
    if sys.platform not in {"darwin", "win32"}:
        raise RuntimeError("Build on native macOS or Windows; cross compilation is not supported")
    if sys.platform == "win32" and platform_candidate is None:
        raise RuntimeError("Windows needs an explicit --platform-candidate generated from its native EXEs; historical Mac bindings are not a Windows release.")
    output = output.expanduser().resolve()
    installed = (ROOT / "Dist").resolve()
    if output == installed or output.is_relative_to(installed) or installed.is_relative_to(output):
        raise RuntimeError("Prepare outside Dist; the installed app must stay intact")
    destination = output / "dist"
    if not prepare_only and destination.exists() and any(destination.iterdir()):
        raise RuntimeError("Build destination already contains files. Choose a fresh --output; existing apps were not changed.")
    workspace = _workspace.workspace_plan(output, prepare_only=prepare_only)
    build_environment = _workspace.build_environment(workspace)
    environment_check = check_environment(build_environment)
    if environment_check["errors"]:
        raise RuntimeError("The packaging interpreter must contain every dependency:\n" + "\n".join(environment_check["errors"]))
    from celluniverse_napari_app.annotations.ground_truth_library import verify_library
    from celluniverse_napari_app.ui.loader_assets import verify_loader_assets, verify_loader_payload
    reference_source = ROOT / "src/celluniverse_napari_app/resources/ground_truth"
    verify_library(reference_source)
    loader_source = ROOT / "src/celluniverse_napari_app/resources/loader"
    verify_loader_assets(loader_source)
    dataset_baseline = None
    if dataset_cases is not None:
        from celluniverse_napari_app.validation.dataset_acceptance import verify_dataset_reads
        dataset_cases = dataset_cases.expanduser().resolve(strict=True)
        dataset_baseline = verify_dataset_reads(json.loads(dataset_cases.read_text(encoding="utf-8")),
            progress=lambda name: print("[source dataset read] " + name, flush=True))
        (output / "source_dataset_reads.json").write_text(json.dumps(dataset_baseline, indent=2) + "\n", encoding="utf-8")
    source = ROOT / "algorithms/CellLumen"
    selected = _dependencies.platform_candidate(source, platform_candidate)
    for directory in ("src", "includes", "runtime", "config"):
        if not (source / directory).is_dir():
            raise RuntimeError(f"Missing vendored algorithm directory: {directory}")
    default_native = validate_default_backends(source)
    (output / "package_report.json").write_text(json.dumps({
        "schema": "cell_genesis_package_candidate_v1", "status": "building",
        "production_eligible": False, "artifact": str(artifact_paths(destination)[0]),
    }, indent=2) + "\n", encoding="utf-8")
    input_record = output / "build_source_snapshot.json"
    if prepare_only and input_record.is_file():
        provenance = json.loads(input_record.read_text(encoding="utf-8"))
        _snapshot.verify_unchanged(ROOT, provenance)
    else:
        # For old outputs, never pretend that a snapshot taken now was observed
        # before their build. Their actual bytecode still must match below.
        provenance = _snapshot.capture(ROOT, captured_before_freeze=not prepare_only)
        if not prepare_only:
            input_record.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if not prepare_only:
        build_environment.pop("CELL_GENESIS_PACKAGE_PLATFORM_CANDIDATE", None)
        if selected is not None:
            build_environment["CELL_GENESIS_PACKAGE_PLATFORM_CANDIDATE"] = str(source / selected)
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
                        "--distpath", str(destination), "--workpath", str(output / "work"),
                        str(ROOT / "packaging/studio.spec")], cwd=ROOT, env=build_environment, check=True)
    source_unchanged = _snapshot.verify_unchanged(ROOT, provenance)
    bundle, resources, worker = artifact_paths(destination)
    python_source_audit = _snapshot.verify_frozen_python(bundle, ROOT)
    # PyInstaller relocates resources into Resources and links Frameworks entries.
    if sys.platform == "darwin" and not resources.is_dir():
        resources = bundle / "Contents/Resources/algorithms/CellLumen"
    if not worker.is_file() or not resources.is_dir():
        raise RuntimeError("Frozen worker or algorithm payload is missing")
    validate_default_backends(resources)
    if sys.platform == "darwin":
        previous_index = resources / "bundle_artifacts.json"
        if previous_index.is_file():
            previous = json.loads(previous_index.read_text())
            for relative, record in previous.get("files", {}).items():
                if record.get("kind") != "derived_manifest":
                    continue
                rel = Path(relative)
                if rel.is_absolute() or ".." in rel.parts:
                    raise RuntimeError("Invalid previous resource mapping")
                original, copied = source / rel, resources / rel
                if sha256(original) != record["source_sha256"] or sha256(copied) not in {record["packaged_sha256"], record["source_sha256"]}:
                    raise RuntimeError(f"Previously derived manifest changed: {relative}")
                copied.write_bytes(original.read_bytes())
        native_spec = importlib.util.spec_from_file_location("studio_native_isolation", ROOT / "packaging/macos_native.py")
        native_module = importlib.util.module_from_spec(native_spec)
        native_spec.loader.exec_module(native_module)
        native_sources = [path for path in source.rglob("*") if path.is_file()
                          and _dependencies.include_resource(path.relative_to(source), selected)
                          and native_kind(path) == "macho"]
        native_module.isolate_native_dependencies(bundle, source, resources, native_sources)
    mapping = prepare_artifact(source, resources, platform_candidate=platform_candidate)
    if sys.platform == "darwin":
        # New data must follow PyInstaller's Resources + Frameworks symlink
        # layout, otherwise codesign treats the JSON as an unsigned code object.
        data_root = bundle / "Contents/Resources/algorithms/CellLumen"
        data_root.mkdir(parents=True, exist_ok=True)
        index = resources / "bundle_artifacts.json"
        target = data_root / index.name
        if index != target and not index.is_symlink():
            target.write_bytes(index.read_bytes())
            index.unlink()
            index.symlink_to(os.path.relpath(target, index.parent))
    if selected is not None:
        selection = {"schema": "cell_genesis_selected_platform_candidate_v1",
                     "directory": selected.as_posix(),
                     "default_source_preset": "Cell_illuminate_G2GeometrySelectionRelation_20261004.1522.yaml"}
        # This is an explicit build choice, not permission to enable whichever
        # experimental folder happens to be present on a developer machine.
        selection_root = (bundle / "Contents/Resources/algorithms/CellLumen") if sys.platform == "darwin" else resources
        selection_root.mkdir(parents=True, exist_ok=True)
        receipt = selection_root / "selected_platform_candidate.json"
        receipt.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
        if sys.platform == "darwin" and resources != selection_root:
            link = resources / receipt.name
            if not link.exists():
                link.symlink_to(os.path.relpath(receipt, link.parent))
    licenses = inventory_dependencies()
    metadata_root = bundle / ("Contents/Resources" if sys.platform == "darwin" else "_internal")
    pipeline_inputs, bindings = (bind_monitor_backends(bundle, resources, provenance)
                                 if sys.platform == "darwin" else (provenance, {}))
    full_pipeline_audit = _snapshot.verify_resource_copy(
        pipeline_inputs, 'algorithms/FullPipeline', metadata_root / 'algorithms/FullPipeline')
    full_pipeline_audit.update(byte_identical=not bindings, verified_bindings=bindings)
    (metadata_root / 'full_pipeline_payload.json').write_text(
        json.dumps(full_pipeline_audit, indent=2) + '\n', encoding='utf-8')
    reader_inputs = {'files': {name: digest for name, digest in provenance['files'].items()
                              if name.startswith('src/celluniverse_napari_app/') and name.endswith('.py')}}
    pipeline_reader_audit = _snapshot.verify_resource_copy(
        reader_inputs, 'src', metadata_root / 'pipeline_studio_source')
    (metadata_root / 'pipeline_studio_source.json').write_text(
        json.dumps(pipeline_reader_audit, indent=2) + '\n', encoding='utf-8')
    reference_report = verify_reference_gt_payload(reference_source, metadata_root / "celluniverse_napari_app/resources/ground_truth")
    (metadata_root / "python_dependencies.json").write_text(
        json.dumps(licenses, indent=2) + "\n", encoding="utf-8")
    (metadata_root / "source_snapshot.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (metadata_root / "frozen_python_source.json").write_text(json.dumps(python_source_audit, indent=2) + "\n", encoding="utf-8")
    native_audit = audit_macos_dependencies(bundle) if sys.platform == "darwin" else {
        "errors": [], "note": "Windows dependency closure requires the clean runner smoke and native detection tests."}
    if native_audit["errors"]:
        raise RuntimeError("External native dependencies remain:\n" + "\n".join(native_audit["errors"][:30]))
    compatibility = None
    if sys.platform == "darwin":
        compatibility_spec = importlib.util.spec_from_file_location("studio_macos_compatibility", ROOT / "packaging/macos_compatibility.py")
        compatibility_module = importlib.util.module_from_spec(compatibility_spec)
        compatibility_spec.loader.exec_module(compatibility_module)
        compatibility = compatibility_module.audit_bundle(bundle)
        if compatibility["errors"] or not compatibility["minimum_system_version"]:
            raise RuntimeError("macOS compatibility audit failed: " + repr(compatibility))
        plist_path = bundle / "Contents/Info.plist"
        document = plistlib.loads(plist_path.read_bytes())
        document["LSMinimumSystemVersion"] = compatibility["minimum_system_version"]
        plist_path.write_bytes(plistlib.dumps(document))
        (metadata_root / "macos_compatibility.json").write_text(json.dumps(compatibility, indent=2) + "\n", encoding="utf-8")
    # Local candidate only. Developer ID or App Store signing happens later.
    verified_resources = seal_candidate(bundle, source, resources, mapping, platform_candidate=platform_candidate)
    loader_report = verify_loader_payload(loader_source, metadata_root / "celluniverse_napari_app/resources/loader")
    report_path = output / "frozen_self_test.json"
    environment = {key: value for key, value in build_environment.items()
                   if key not in {"PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX", "VIRTUAL_ENV", "CELL_GENESIS_CPP_ROOT", "CELL_GENESIS_ML_PYTHON"}}
    environment["PYTHONNOUSERSITE"] = "1"
    subprocess.run([str(worker), "--studio-self-test", "--report", str(report_path)],
                   env=environment, check=True, timeout=180)
    gui_report_path = output / "frozen_gui_self_test.json"
    gui_environment = {**environment, "QT_QPA_PLATFORM": "offscreen"}
    subprocess.run([str(worker), "--studio-gui-self-test", "--report", str(gui_report_path)],
                   env=gui_environment, check=True, timeout=180)
    monitor_report = check_relocated_monitor(bundle, output, environment) if sys.platform == "darwin" else None
    dataset_report = None
    if dataset_cases is not None:
        from celluniverse_napari_app.validation.dataset_acceptance import compare_dataset_reads
        dataset_report_path = output / "frozen_dataset_reads.json"
        subprocess.run([str(worker), "--studio-dataset-read-test", "--cases", str(dataset_cases),
                        "--report", str(dataset_report_path)], env=environment, check=True, timeout=600)
        dataset_report = json.loads(dataset_report_path.read_text(encoding="utf-8"))
        compare_dataset_reads(dataset_baseline, dataset_report)
        if not dataset_report.get("frozen"):
            raise RuntimeError("Dataset acceptance did not run in the packaged worker")
    result = {"schema": "cell_genesis_package_candidate_v1", "artifact": str(bundle),
              "status": "completed",
              "platform": sys.platform, "machine": platform.machine(),
              "macos_compatibility": compatibility,
              "workspace": workspace, "source_snapshot_files": len(provenance["files"]),
              "source_inputs": source_unchanged, "frozen_python_source": python_source_audit,
              "production_eligible": False, "native_dependencies": native_audit,
              "default_native_backends": default_native,
              "relocated_artifacts": len(mapping["files"]),
              "reference_ground_truth": reference_report,
              "loading_animation": loader_report,
              "dataset_reads": dataset_report, "full_monitor_run": monitor_report,
              "codec_environment": environment_check["codecs"],
              "final_resource_hashes_verified": verified_resources,
              "self_test": json.loads(report_path.read_text(encoding="utf-8")),
              "gui_self_test": json.loads(gui_report_path.read_text(encoding="utf-8")),
              "pending": ["All preset detection and replay checks on clean macOS and Windows",
                          "Distribution license approval including Qt and model rights",
                          "Real distribution signing and platform submission review",
                          "Mac App Store sandbox file access and child process validation"]}
    if sys.platform == "darwin":
        result["transfer_archive"] = archive_macos_candidate(bundle, output)
    (output / "package_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/standalone")
    parser.add_argument("--prepare-existing", action="store_true", help="Finalize an existing PyInstaller output; no rebuild")
    parser.add_argument("--check-environment", action="store_true", help="Check a single interpreter has GUI, ML and packaging dependencies")
    parser.add_argument("--plan", action="store_true", help="Read only disk estimate; no imports, build or files created")
    parser.add_argument("--platform-candidate", type=Path, help="Explicit runtime/platform_* experiment to include; all are excluded by default")
    parser.add_argument("--dataset-cases", type=Path, help="Explicit read-only real dataset cases; source and packaged pixels must match")
    args = parser.parse_args()
    if args.plan:
        result = _workspace.workspace_plan(args.output, prepare_only=args.prepare_existing)
        print(json.dumps(result, indent=2))
        return 0 if result["space_ok"] else 1
    if args.check_environment:
        result = check_environment()
        print(json.dumps(result, indent=2))
        return 1 if result["errors"] else 0
    print(json.dumps(build(args.output, prepare_only=args.prepare_existing, platform_candidate=args.platform_candidate,
                           dataset_cases=args.dataset_cases), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
