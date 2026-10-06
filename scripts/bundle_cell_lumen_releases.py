#!/usr/bin/env python3
"""Copy the small resource closure of published YAMLs without changing pins."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

import yaml

LEGACY_RESOURCE_ALIASES = {
    "config/C.elegans developing embryo/initial.csv_C.elegan/initial_files/00_core_start_points/initial_embryo_0.csv":
        "config/C.elegans developing embryo/initial.csv_C.elegan/initial_files/00_core_start_points/f0_C.elegan.csv",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resource_references(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from resource_references(child)
    elif isinstance(value, list):
        for child in value:
            yield from resource_references(child)
    elif isinstance(value, str) and value.startswith("celluniverse://"):
        if value != "celluniverse://python/ml":
            yield value.removeprefix("celluniverse://")


def bundle_releases(cpp_root: Path, destination: Path) -> dict:
    cpp_root = cpp_root.resolve()
    destination = destination.resolve()
    source_configs = cpp_root / "config/Yaml_Cell_Illuminate"
    presets = sorted(source_configs.glob("*.yaml"))
    if not presets:
        raise ValueError(f"No stable Cell Illuminate YAMLs found: {source_configs}")
    copied = {}
    resource_pins = {}

    def source_path(relative: str) -> Path:
        name = PurePosixPath(relative)
        if name.is_absolute() or ".." in name.parts or not name.parts:
            raise ValueError(f"Resource must stay inside the Cell Lumen tree: {relative}")
        source = (cpp_root / relative).resolve()
        if not source.is_relative_to(cpp_root):
            raise ValueError(f"Resource escapes the Cell Lumen tree: {relative}")
        if not source.is_file():
            alias = LEGACY_RESOURCE_ALIASES.get(relative)
            if alias is None:
                raise FileNotFoundError(f"Published YAML resource is missing: {source}")
            source = (cpp_root / alias).resolve()
            expected = resource_pins.get(relative)
            if not source.is_relative_to(cpp_root) or not source.is_file():
                raise FileNotFoundError(f"Renamed published resource is missing: {source}")
            if expected is None or digest(source) != expected:
                raise ValueError(f"Renamed published resource differs from its pin: {source}")
        return source

    def copy_file(source: Path, relative: str | None = None):
        relative = relative or source.relative_to(cpp_root).as_posix()
        if relative in copied:
            return
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        value = digest(source)
        if digest(target) != value:
            raise ValueError(f"Bundled resource changed during copy: {source}")
        copied[relative] = {"sha256": value, "bytes": source.stat().st_size}

    pending = []
    for preset in presets:
        document = yaml.safe_load(preset.read_text(encoding="utf-8"))
        for uri, expected in document.get("studio_runtime", {}).get("resourceSha256", {}).items():
            if uri.startswith("celluniverse://"):
                relative = uri.removeprefix("celluniverse://")
                if relative in resource_pins and resource_pins[relative] != expected:
                    raise ValueError(f"Published resource has conflicting pins: {uri}")
                resource_pins[relative] = expected
        references = list(resource_references(document))
        if not references:
            raise ValueError(f"Published YAML has no portable runtime binding: {preset}")
        copy_file(preset)
        pending.extend(references)

    packages = set()
    while pending:
        requested = pending.pop()
        source = source_path(requested)
        copy_file(source, requested)
        relative = PurePosixPath(requested)
        # Copy only referenced runtime packages, including their Python imports.
        # The package manifests below also name any required sibling modules.
        if relative.parts[0] == "runtime" and len(relative.parts) > 2:
            package = cpp_root.joinpath(*relative.parts[:2])
            if package not in packages:
                packages.add(package)
                for file in sorted(package.rglob("*")):
                    if file.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in file.relative_to(package).parts):
                        copy_file(source_path(file.relative_to(cpp_root).as_posix()))
                        if file.name == "package_manifest.json":
                            contract = json.loads(file.read_text(encoding="utf-8"))
                            base = file.parent.parent if contract.get("schema") == "cell_lumen_selection_package_v1" else file.parent
                            for item, expected in contract.get("files", {}).items():
                                dependency = (base / item).resolve()
                                if not dependency.is_relative_to(cpp_root):
                                    raise ValueError(f"Package dependency escapes the Cell Lumen tree: {item}")
                                dependency = source_path(dependency.relative_to(cpp_root).as_posix())
                                if digest(dependency) != expected:
                                    raise ValueError(f"Package dependency differs from its pin: {dependency}")
                                pending.append(dependency.relative_to(cpp_root).as_posix())

    result = {"schema": 1, "presets": [p.name for p in presets], "files": copied}
    (destination / "portable_releases_manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    result = bundle_releases(args.cpp_root, args.destination)
    print(f"Bundled {len(result['presets'])} portable YAMLs and {len(result['files'])} exact resources.")
