from __future__ import annotations

from .._locations import repository_root_for

import os
import sys
import hashlib
import json
import platform
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Mapping

from ..runtime import paths
from ..runtime.portable_config import materialize_config, portable_binary, read_document


DEFAULT_CONFIG_NAME = "C_elegans_DensityAuto_Best.yaml"
BIOPHYSICS_CONFIG_NAME = "C.elegans_BioPhysicsRule.yaml"
FALLBACK_CONFIG_NAME = "CONCENTRATED_SINGLE_FILE_DENSITY_SWITCH_CANDIDATE_NOT_RUN_VERIFIED_20260609.yaml"
DEFAULT_INITIAL_PRIOR_NAME = "initial_embryo_0.csv"

ENV_APP_CONTENTS = "CELL_GENESIS_APP_CONTENTS"
ENV_BINARY = "CELL_GENESIS_CELL_LUMEN_BINARY"
ENV_DEFAULT_CONFIG = "CELL_GENESIS_CELL_LUMEN_DEFAULT_CONFIG"
ENV_FALLBACK_CONFIG = "CELL_GENESIS_CELL_LUMEN_FALLBACK_CONFIG"
ENV_INITIAL_PRIOR = "CELL_GENESIS_CELL_LUMEN_INITIAL_PRIOR"


@dataclass(frozen=True)
class CellLumenRuntime:
    binary: Path
    default_config: Path
    fallback_config: Path
    initial_prior: Path | None
    source: str
    biophysics_config: Path | None = None
    scripts_dir: Path | None = None
    platform_candidate_configs: tuple[Path, ...] = ()

    @property
    def preset_configs(self) -> tuple[Path, ...]:
        ordered = (self.default_config, self.biophysics_config, self.fallback_config,
                   *self.platform_candidate_configs)
        ordered = tuple(path for path in ordered if path is not None)
        return tuple(path for index, path in enumerate(ordered) if path not in ordered[:index])

    def initial_prior_for_config(self, config_path: Path) -> Path | None:
        if self.initial_prior is None:
            return None
        if _normalized_path(config_path) != _normalized_path(self.default_config):
            return None
        return self.initial_prior

    def process_arguments(
        self,
        input_tiff: Path,
        output_dir: Path,
        config_path: Path,
        csv_output: Path,
    ) -> list[str]:
        resolved_config = materialize_config(config_path, output_dir)
        arguments = [
            "--cell-lumen",
            str(input_tiff),
            str(output_dir),
            str(resolved_config),
            str(csv_output),
        ]
        initial_prior = self.initial_prior_for_config(config_path)
        if initial_prior is not None:
            if not initial_prior.exists():
                raise FileNotFoundError(
                    f"The Cell Lumen initial prior for the default config is missing: {initial_prior}"
                )
            arguments.append(str(initial_prior))
        return arguments


def runtime_for_config(runtime: CellLumenRuntime, config_path: Path) -> CellLumenRuntime:
    """Use the registered backend only for its exact, verified release YAML.

    Ordinary configs retain discovery/override behavior. A registered release
    must not silently run an older executable from the application bundle.
    """
    config = _normalized_path(config_path)
    index_path = config.parent / "cell_lumen_neural_stage_release.json"
    release = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {}
    registered = release.get("yaml") == config.name
    if registered and hashlib.sha256(config.read_bytes()).hexdigest() != release.get("yaml_sha256"):
        raise ValueError("The registered stage YAML changed. Its release hash no longer matches.")
    document = read_document(config)
    portable = portable_binary(document)
    if portable is not None:
        label = "unverified platform candidate backend (hash checked)" if document.get("platform_candidate") else "verified portable YAML backend"
        return replace(runtime, binary=portable, source=label)
    if not registered:
        return runtime
    relative = release.get("binary_relative_path")
    expected = release.get("binary_sha256")
    if not relative and not expected:
        return runtime  # Older indices have no backend attestation.
    if not isinstance(relative, str) or not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("The stage release has an incomplete backend binding.")
    binary = (config.parent / relative).resolve(strict=False)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise FileNotFoundError(f"The backend registered for this stage is unavailable: {binary}")
    digest = hashlib.sha256()
    with binary.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"The backend does not match this stage release: {binary}")
    return replace(runtime, binary=binary, source="verified YAML release backend")


def _normalized_path(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def _selected_platform_runtime(runtime: CellLumenRuntime, cpp_root: Path) -> CellLumenRuntime:
    """Use only the explicit build selection, never scan arbitrary experiments.

    Historical presets retain their original bindings. A Windows package can
    instead select separately generated, visibly unverified native candidates.
    Invalid selection metadata fails closed rather than falling back to a
    historical executable for another operating system.
    """
    receipt_path = cpp_root / "selected_platform_candidate.json"
    if not receipt_path.is_file():
        return runtime
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema") != "cell_genesis_selected_platform_candidate_v1":
        raise ValueError("Unsupported packaged platform selection schema")
    directory = receipt.get("directory")
    if not isinstance(directory, str):
        raise ValueError("Packaged platform selection needs a relative directory")
    relative = PurePosixPath(directory)
    if (relative.is_absolute() or "\\" in directory or len(relative.parts) != 2
            or relative.parts[0] != "runtime" or not relative.name.startswith("platform_")
            or any(part in (".", "..") for part in directory.split("/"))):
        raise ValueError("Packaged platform selection escapes the algorithm tree")
    root = cpp_root.resolve()
    selected = (root / relative).resolve()
    if not selected.is_relative_to(root):
        raise ValueError("Packaged platform selection escapes the algorithm tree")
    provenance = json.loads((selected / "provenance.json").read_text(encoding="utf-8"))
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(
        platform.machine().lower(), platform.machine().lower())
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
    target = f"{system}_{machine}"
    if (provenance.get("schema") != "cell_genesis_platform_candidates_v1"
            or provenance.get("status") != "UNVERIFIED_PLATFORM_CANDIDATE"
            or provenance.get("production_eligible") is not False
            or provenance.get("target") != target):
        raise ValueError("Packaged platform candidate status or target is invalid")
    candidates: dict[str, Path] = {}
    for source_name, entry in provenance.get("candidates", {}).items():
        uri = entry.get("path", "")
        prefix = "celluniverse://" + relative.as_posix() + "/presets/"
        if not isinstance(uri, str) or not uri.startswith(prefix):
            raise ValueError("Packaged platform preset is outside the selected directory")
        preset_relative = PurePosixPath(uri[len("celluniverse://"):])
        if "\\" in uri or any(part in (".", "..") for part in uri.split("/")):
            raise ValueError("Packaged platform preset escapes its selected directory")
        preset = (root / preset_relative).resolve()
        if not preset.is_relative_to(selected / "presets") or preset.suffix.lower() not in {".yaml", ".yml"}:
            raise ValueError("Packaged platform preset escapes its selected directory")
        if (entry.get("status") != "UNVERIFIED_PLATFORM_CANDIDATE"
                or hashlib.sha256(preset.read_bytes()).hexdigest() != entry.get("sha256")):
            raise ValueError("Packaged platform preset hash or status is invalid")
        document = read_document(preset)
        metadata = document.get("platform_candidate", {})
        if (metadata.get("target") != target or metadata.get("production_eligible") is not False
                or metadata.get("status") != "UNVERIFIED_PLATFORM_CANDIDATE"):
            raise ValueError("Packaged YAML lost its unverified platform status")
        candidates[source_name] = preset
    default = candidates.get(receipt.get("default_source_preset"))
    if default is None:
        raise ValueError("Packaged platform selection has no valid default preset")
    return replace(runtime, default_config=default, fallback_config=default,
                   biophysics_config=None, initial_prior=None,
                   source="unverified selected platform candidate",
                   platform_candidate_configs=tuple(candidates.values()))


def _runtime_from_app_contents(contents: Path) -> CellLumenRuntime:
    contents = _normalized_path(contents)
    config_dir = contents / "Resources" / "CellLumen" / "config"
    return CellLumenRuntime(
        binary=contents / "Helpers" / paths.executable_name("celluniverse"),
        default_config=config_dir / DEFAULT_CONFIG_NAME,
        fallback_config=config_dir / FALLBACK_CONFIG_NAME,
        initial_prior=config_dir / DEFAULT_INITIAL_PRIOR_NAME,
        source="app bundle",
        biophysics_config=config_dir / BIOPHYSICS_CONFIG_NAME,
        scripts_dir=contents / "Resources" / "CellLumen" / "scripts",
    )


def _find_app_contents(*paths: Path) -> Path | None:
    for path in paths:
        resolved = _normalized_path(path)
        for candidate in (resolved, *resolved.parents):
            if candidate.name == "Contents" and candidate.parent.suffix == ".app":
                return candidate
    return None


def _runtime_from_development_tree(module_path: Path) -> CellLumenRuntime:
    studio_root = repository_root_for(module_path)
    cpp_root = paths.resolve_cpp_root(studio_root)
    config_root = cpp_root / "config" / "C.elegans developing embryo"
    config_dir = config_root / "cell_Luminate_BestYaml"
    # Configuration housekeeping moved this frozen fallback out of BestYaml.
    # Resolve its current explicit archive location in development while the
    # app bundle continues to expose the stable basename in one config folder.
    fallback_config = (
        config_root
        / "cellLumen_Tuning_C.elegan"
        / "Best_until_now"
        / FALLBACK_CONFIG_NAME
    )
    initial_dir = (
        config_root
        / "initial.csv_C.elegan"
        / "initial_files"
        / "00_core_start_points"
    )
    return CellLumenRuntime(
        binary=cpp_root / "build" / paths.executable_name("celluniverse"),
        default_config=config_dir / DEFAULT_CONFIG_NAME,
        fallback_config=fallback_config,
        initial_prior=initial_dir / DEFAULT_INITIAL_PRIOR_NAME,
        source="development tree",
        biophysics_config=config_dir / BIOPHYSICS_CONFIG_NAME,
        scripts_dir=cpp_root / "scripts",
    )


def discover_cell_lumen_runtime(
    environ: Mapping[str, str] | None = None,
    *,
    module_path: Path | None = None,
    argv0: Path | None = None,
) -> CellLumenRuntime:
    """Locate the unchanged Cell Lumen backend in a bundle or development tree."""
    env = os.environ if environ is None else environ
    module_file = Path(__file__) if module_path is None else Path(module_path)
    executable_path = Path(sys.argv[0]) if argv0 is None else Path(argv0)

    contents_text = env.get(ENV_APP_CONTENTS, "").strip()
    if getattr(sys, "frozen", False) and getattr(sys, "_MEIPASS", None):
        runtime = _runtime_from_development_tree(module_file)
    elif contents_text:
        runtime = _runtime_from_app_contents(Path(contents_text))
    else:
        contents = _find_app_contents(module_file, executable_path)
        runtime = (
            _runtime_from_app_contents(contents)
            if contents is not None
            else _runtime_from_development_tree(module_file)
        )

    if getattr(sys, "frozen", False):
        return _selected_platform_runtime(runtime, runtime.binary.parent.parent)

    replacements: dict[str, object] = {}
    path_overrides = {
        "binary": ENV_BINARY,
        "default_config": ENV_DEFAULT_CONFIG,
        "fallback_config": ENV_FALLBACK_CONFIG,
        "initial_prior": ENV_INITIAL_PRIOR,
    }
    for field_name, variable_name in path_overrides.items():
        value = env.get(variable_name, "").strip()
        if value:
            replacements[field_name] = _normalized_path(Path(value))
    if replacements:
        replacements["source"] = "environment override"
        runtime = replace(runtime, **replacements)

    return runtime
