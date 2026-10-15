#!/usr/bin/env python3
"""Create explicit UNVERIFIED platform candidates; never change historical presets.

The new backend and ledger are frozen under runtime/platform_<target>_<digest>.
Learned weights and Python source retain their existing exact bytes and pins.
Candidate generation is not scientific validation or permission to publish.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import tempfile
from urllib.parse import unquote, urlsplit

import yaml

SCHEMA = "cell_genesis_platform_candidates_v1"
STATUS = "UNVERIFIED_PLATFORM_CANDIDATE"
PREFIX = "celluniverse://"
PYTHON_URI = PREFIX + "python/ml"
G2_NAME = "Cell_illuminate_G2GeometrySelectionRelation_20261004.1522.yaml"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_json(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def resource_relative(uri: str) -> str:
    parsed = urlsplit(uri)
    if parsed.scheme != "celluniverse" or parsed.query or parsed.fragment:
        raise ValueError(f"Not a portable resource: {uri}")
    value = unquote(parsed.netloc + parsed.path)
    path = PurePosixPath(value)
    if path.is_absolute() or "\\" in value or any(x in (".", "..") for x in value.split("/")):
        raise ValueError(f"Resource escapes algorithm root: {uri}")
    return path.as_posix()


def binary_target(path: Path) -> str:
    with path.open("rb") as stream:
        header = stream.read(4096)
    magic = header[:4]
    cpu_names = {0x0100000C: "arm64", 0x01000007: "x86_64"}
    if magic in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"):
        endian = "<" if magic == b"\xcf\xfa\xed\xfe" else ">"
        cpu = struct.unpack(endian + "I", header[4:8])[0]
        if cpu not in cpu_names:
            raise ValueError(f"Unsupported Mach-O CPU: {path}")
        return "macos_" + cpu_names[cpu]
    if magic in (b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca"):
        endian = ">" if magic[:2] == b"\xca\xfe" else "<"
        count = struct.unpack(endian + "I", header[4:8])[0]
        stride = 32 if magic in (b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca") else 20
        if not 1 <= count <= 32 or len(header) < 8 + count * stride:
            raise ValueError("Invalid universal Mach-O header")
        cpus = {struct.unpack(endian + "I", header[8+i*stride:12+i*stride])[0] for i in range(count)}
        if not cpus.issubset(cpu_names):
            raise ValueError("Unsupported universal Mach-O CPU")
        return "macos_" + "_".join(sorted(cpu_names[x] for x in cpus))
    if header[:2] == b"MZ" and len(header) >= 64:
        offset = int.from_bytes(header[60:64], "little")
        with path.open("rb") as stream:
            stream.seek(offset)
            pe = stream.read(6)
        if pe[:4] != b"PE\0\0":
            raise ValueError("Invalid Windows executable header")
        machine = int.from_bytes(pe[4:6], "little")
        cpu = {0x8664: "x86_64", 0xAA64: "arm64"}.get(machine)
        if not cpu:
            raise ValueError("Only Windows x64 and ARM64 candidates are supported")
        return "windows_" + cpu
    if magic == b"\x7fELF" and len(header) >= 20:
        endian = "little" if header[5] == 1 else "big"
        machine = int.from_bytes(header[18:20], endian)
        cpu = {62: "x86_64", 183: "arm64"}.get(machine)
        if cpu:
            return "linux_" + cpu
    raise ValueError(f"Unrecognized native executable: {path}")


class Resources:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve(strict=True)
        self.planned: dict[str, bytes] = {}
        self.hashes: dict[str, str] = {}

    def path(self, uri: str) -> Path:
        relative = resource_relative(uri)
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"Missing or escaped resource: {uri}")
        return path

    def read(self, uri: str) -> bytes:
        relative = resource_relative(uri)
        return self.planned[relative] if relative in self.planned else self.path(uri).read_bytes()

    def hash(self, uri: str) -> str:
        if uri not in self.hashes:
            self.hashes[uri] = digest(self.read(uri))
        return self.hashes[uri]

    def plan(self, relative: str, data: bytes) -> str:
        if relative in self.planned and self.planned[relative] != data:
            raise ValueError(f"Conflicting generated resource: {relative}")
        self.planned[relative] = data
        uri = PREFIX + relative
        self.hashes[uri] = digest(data)
        return uri

    def verify(self, uri: str, expected: str) -> None:
        if not isinstance(expected, str) or len(expected) != 64 or self.hash(uri) != expected:
            raise ValueError(f"Resource hash mismatch: {uri}")


def walk_maps(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk_maps(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_maps(child)


def validate_document(document: dict, resources: Resources) -> None:
    for node in walk_maps(document):
        for key, value in node.items():
            if isinstance(value, str) and value.startswith(PREFIX) and value != PYTHON_URI:
                resources.read(value)
                hash_key = key[:-4] + "Sha256" if key.endswith("Path") else "sha256" if key == "path" else None
                if hash_key and hash_key in node:
                    resources.verify(value, node[hash_key])
        for uri, expected in node.get("resourceSha256", {}).items():
            resources.verify(uri, expected)
        if "packageManifestPath" not in node:
            continue
        package = json.loads(resources.read(node["packageManifestPath"]))
        if package.get("production_eligible") is not False:
            raise ValueError("Neural package must retain production_eligible=false")
        runtime_parent = PurePosixPath(resource_relative(node["runtimePath"])).parent
        selection = package["schema"] == "cell_lumen_selection_package_v1"
        source_root = runtime_parent.parent if selection else runtime_parent
        for relative, expected in package.get("files", {}).items():
            resources.verify(PREFIX + str(source_root / relative), expected)
        components = package.get("components", {})
        for component, stem in (("checkpoint", "checkpoint"), ("normalizer", "normalizer"),
                                ("endpoint_marker", "endpointMarker"), ("ledger", "ledger"),
                                ("shape_settings", "shapeSettings"), ("training_domain", "trainingDomain")):
            if component in components and components[component] != node[stem + "Sha256"]:
                raise ValueError(f"Manifest and YAML disagree: {component}")


def prepare(algorithm_root: Path, binary: Path, ledger: Path) -> dict:
    root = algorithm_root.expanduser().resolve(strict=True)
    binary, ledger = binary.expanduser().resolve(strict=True), ledger.expanduser().resolve(strict=True)
    target = binary_target(binary)
    if target != binary_target(ledger):
        raise ValueError("Backend and candidate ledger target different platforms")
    # vcpkg places OpenCV and its runtime DLLs beside the built executables.
    # Preserve that loader layout after freezing a Windows candidate. Hash the
    # dependencies too: replacing a DLL must create a different candidate.
    dependencies: dict[str, tuple[str, bytes]] = {}
    if target.startswith("windows_"):
        for folder in sorted({binary.parent, ledger.parent}):
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() != ".dll":
                    continue
                if binary_target(path) != target:
                    raise ValueError(f"Native DLL target differs from backend: {path}")
                data = path.read_bytes()
                key = path.name.casefold()
                if key in dependencies and dependencies[key][1] != data:
                    raise ValueError(f"Conflicting native DLL copies: {path.name}")
                dependencies.setdefault(key, (path.name, data))
    source_dir = root / "config/Yaml_Cell_Illuminate"
    sources = sorted(source_dir.glob("*.yaml"))
    if not sources:
        raise ValueError("No historical YAML presets found")
    originals = {p.name: p.read_bytes() for p in sources}
    documents = {name: yaml.safe_load(data) for name, data in originals.items()}
    resources = Resources(root)
    for doc in documents.values():
        if not isinstance(doc, dict) or not ("studio_runtime" in doc or "hayes_demo" in doc):
            raise ValueError("Only portable native or Hayes presets can be derived")
        validate_document(doc, resources)
    native_data, ledger_data = binary.read_bytes(), ledger.read_bytes()
    identity = {"schema": SCHEMA, "target": target,
                "generator_sha256": digest(Path(__file__).read_bytes()),
                "binary_sha256": digest(native_data), "ledger_sha256": digest(ledger_data),
                "native_dependencies": {name: digest(data) for name, data in dependencies.values()},
                "source_presets": {name: digest(data) for name, data in originals.items()}}
    release_id = digest(encode_json(identity))[:20]
    relative_root = f"runtime/platform_{target}_{release_id}"
    final = root / relative_root
    if not final.resolve().is_relative_to(root):
        raise ValueError("Platform candidate output escapes algorithm root")
    extension = ".exe" if target.startswith("windows_") else ""
    binary_uri = resources.plan(relative_root + "/native/celluniverse" + extension, native_data)
    ledger_uri = resources.plan(relative_root + "/native/standalone_candidate_ledger_audit" + extension, ledger_data)
    for name, data in dependencies.values():
        resources.plan(relative_root + "/native/" + name, data)
    candidates = {}
    provenance = {**identity, "status": STATUS, "production_eligible": False,
                  "validation": "Not validated. No accuracy or historical equivalence claim.",
                  "historical_presets_changed": False, "candidates": {}}

    def provenance_for(name):
        return {"schema": SCHEMA, "status": STATUS, "target": target,
                "production_eligible": False, "recommended": False,
                "source_preset": PREFIX + "config/Yaml_Cell_Illuminate/" + name,
                "source_preset_sha256": identity["source_presets"][name],
                "binary_sha256": identity["binary_sha256"], "ledger_sha256": identity["ledger_sha256"],
                "note": "Explicit platform experiment. Historical validation does not transfer to this build."}

    def save_candidate(name, doc):
        doc["platform_candidate"] = provenance_for(name)
        slug = re.sub(r"[^A-Za-z0-9]+", "_", Path(name).stem).strip("_")[:110]
        relative = relative_root + "/presets/UNVERIFIED_" + slug + ".yaml"
        body = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False).encode("utf-8")
        uri = resources.plan(relative, body)
        validate_document(doc, resources)
        candidates[name] = uri
        provenance["candidates"][name] = {"path": uri, "sha256": digest(body), "status": STATUS}

    for name, source in documents.items():
        if "hayes_demo" in source:
            continue
        doc = copy.deepcopy(source)
        doc["studio_runtime"]["binaryPath"] = binary_uri
        doc["studio_runtime"]["binarySha256"] = identity["binary_sha256"]
        if isinstance(doc.get("unified_density_profile_yaml"), dict):
            meta = doc["unified_density_profile_yaml"]
            meta["status"] = STATUS
            meta["name"] = str(meta.get("name", name)) + " [UNVERIFIED platform candidate]"
        for node in walk_maps(doc):
            if "ledgerPath" not in node:
                continue
            original_ledger_sha = node["ledgerSha256"]
            node["ledgerPath"], node["ledgerSha256"] = ledger_uri, identity["ledger_sha256"]
            manifest_uri = node["packageManifestPath"]
            package = json.loads(resources.read(manifest_uri))
            if "ledger" in package.get("components", {}):
                if package["components"]["ledger"] != original_ledger_sha:
                    raise ValueError("Original ledger manifest binding is inconsistent")
                package["components"]["ledger"] = identity["ledger_sha256"]
                package["platform_candidate"] = {"status": STATUS, "target": target,
                    "source_manifest": manifest_uri, "source_manifest_sha256": node["packageManifestSha256"],
                    "source_ledger_sha256": original_ledger_sha, "new_ledger_sha256": identity["ledger_sha256"]}
                manifest_relative = relative_root + "/manifests/" + node["packageManifestSha256"] + ".json"
                data = encode_json(package)
                node["packageManifestPath"] = resources.plan(manifest_relative, data)
                node["packageManifestSha256"] = digest(data)
        save_candidate(name, doc)
    for name, source in documents.items():
        if "hayes_demo" not in source:
            continue
        doc = copy.deepcopy(source)
        spec = doc["hayes_demo"]
        origin = Path(resource_relative(spec["source_config"]["path"])).name
        if origin not in candidates:
            raise ValueError(f"Hayes source preset was not derived: {origin}")
        spec["status"] = STATUS
        spec["binary"] = {"path": binary_uri, "sha256": identity["binary_sha256"]}
        spec["source_config"] = {"path": candidates[origin], "sha256": resources.hash(candidates[origin])}
        save_candidate(name, doc)
    provenance["files"] = {relative[len(relative_root)+1:]: digest(data)
                           for relative, data in resources.planned.items()}
    resources.plan(relative_root + "/provenance.json", encode_json(provenance))
    # Commit one complete directory, or verify an identical existing directory.
    # A later invocation must never silently repair or overwrite modified output.
    if final.exists():
        expected_files = {relative[len(relative_root)+1:] for relative in resources.planned}
        actual_files = {p.relative_to(final).as_posix() for p in final.rglob("*") if p.is_file()}
        if actual_files != expected_files:
            raise ValueError(f"Existing platform candidate directory was modified: {final}")
        for relative, data in resources.planned.items():
            if (root / relative).read_bytes() != data:
                raise ValueError(f"Existing immutable candidate differs: {relative}")
    else:
        final.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".platform_prepare_", dir=final.parent))
        try:
            for relative, data in resources.planned.items():
                destination = staging / relative[len(relative_root)+1:]
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as stream:
                    stream.write(data)
                if "/native/" in relative:
                    destination.chmod(0o755)
            if final.exists():
                raise ValueError("Another process published this candidate concurrently; rerun to verify it")
            staging.rename(final)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    for name, data in originals.items():
        if (source_dir / name).read_bytes() != data:
            raise RuntimeError("Historical preset changed during generation; investigate concurrent edits")
    return {"status": STATUS, "target": target, "directory": str(final),
            "candidate_count": len(candidates), "historical_presets_unchanged": True,
            "provenance": str(final / "provenance.json"),
            "candidates": {name: str(root / resource_relative(uri)) for name, uri in candidates.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm-root", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.algorithm_root, args.binary, args.ledger), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
