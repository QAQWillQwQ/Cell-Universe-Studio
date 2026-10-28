from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml

from ..runtime import paths


BEST_RESULTS_ENV = "CELL_GENESIS_BIOHUB_BEST_RESULTS_DIR"
DEFAULT_BEST_RESULTS_DIR = (
    paths.output_root()
    / "⚡️CellLumen_AllRun🧪"
    / "🟣Biohub_Kaggle_Data"
    / "Best"
)

_BEST_CONFIG_PATTERN = re.compile(
    r"^(?P<sample>[A-Za-z0-9]+_[A-Za-z0-9]+)_Best_"
    r"(?P<experiment>EXP\d{3})_",
    re.IGNORECASE,
)
_BIOHUB_TIFF_PATTERN = re.compile(
    r"^(?P<sample>[A-Za-z0-9]+_[A-Za-z0-9]+).*_t(?P<frame>\d+)$",
    re.IGNORECASE,
)


class BiohubBestError(RuntimeError):
    """Base error for a Biohub Best result that cannot be used safely."""


class BiohubSampleMismatchError(BiohubBestError):
    """Raised before inference when a sample-specific config is crossed."""


@dataclass(frozen=True)
class BiohubBestIdentity:
    sample: str
    experiment: str


@dataclass(frozen=True)
class BiohubTiffIdentity:
    sample: str
    frame: int


@dataclass(frozen=True)
class AutoDetectionConfigProfile:
    path: Path
    best_identity: BiohubBestIdentity | None
    has_cpp_runtime: bool
    has_temporal_pipeline: bool
    has_biophysics_constraints: bool


@dataclass(frozen=True)
class FrozenBestFrame:
    identity: BiohubBestIdentity
    frame: int
    csv_path: Path
    candidate_root: Path
    result_directory: Path
    registry_path: Path
    method: str


def parse_best_config_identity(path: Path) -> BiohubBestIdentity | None:
    match = _BEST_CONFIG_PATTERN.match(path.name)
    if match is None:
        return None
    return BiohubBestIdentity(
        sample=match.group("sample").lower(),
        experiment=match.group("experiment").upper(),
    )


def parse_biohub_tiff_identity(path: Path) -> BiohubTiffIdentity | None:
    match = _BIOHUB_TIFF_PATTERN.match(path.stem)
    if match is None:
        return None
    return BiohubTiffIdentity(
        sample=match.group("sample").lower(),
        frame=int(match.group("frame")),
    )


def _deep_merge(base: dict, overrides: dict) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        if key == "base_config":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_merged_yaml(path: Path, seen: set[Path] | None = None) -> dict:
    resolved = path.expanduser().resolve()
    chain = set() if seen is None else set(seen)
    if resolved in chain:
        raise BiohubBestError(f"Cyclic base_config chain at {resolved}")
    chain.add(resolved)
    if not resolved.is_file():
        raise BiohubBestError(f"Config file does not exist: {resolved}")

    document = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise BiohubBestError(f"YAML root must be a mapping: {resolved}")
    base_value = document.get("base_config")
    if not base_value:
        return document
    base_path = Path(str(base_value)).expanduser()
    if not base_path.is_absolute():
        base_path = resolved.parent / base_path
    return _deep_merge(load_merged_yaml(base_path, chain), document)


def _cpp_runtime_document(document: dict) -> dict:
    """Mirror the C++ default-profile expansion used by loadConfigYamlNode."""

    metadata = document.get("unified_density_profile_yaml")
    profiles = document.get("profiles")
    if not isinstance(metadata, dict) or not isinstance(profiles, dict):
        return document

    default_profile = metadata.get("default_profile")
    if not default_profile:
        default_profile = next(iter(profiles), None)
    profile = profiles.get(default_profile)
    if not isinstance(profile, dict):
        return {}
    expanded = profile.get("expanded_config")
    return expanded if isinstance(expanded, dict) else {}


def inspect_auto_detection_config(path: Path) -> AutoDetectionConfigProfile:
    resolved = path.expanduser().resolve()
    merged = load_merged_yaml(resolved)
    cpp_runtime = _cpp_runtime_document(merged)
    required_cpp_sections = {"cellType", "cell", "simulation", "prob"}
    has_cpp_runtime = required_cpp_sections.issubset(cpp_runtime)
    temporal_sections = (
        "biohub_candidate_pipeline",
        "biohub_temporal_peak_rescue",
        "biohub_temporal_motion_rescue",
        "biohub_temporal_foreground_lobe_rescue",
        "biohub_temporal_dropout_peak_rescue",
        "biohub_temporal_geometry_rescue",
    )
    has_temporal_pipeline = any(
        isinstance(document.get(name), dict) and document[name].get("enabled", True)
        for document in (merged, cpp_runtime)
        for name in temporal_sections
    )
    biophysics_section = merged.get("standalone_cell_lumen_biophysics")
    has_biophysics_constraints = (
        isinstance(biophysics_section, dict)
        and biophysics_section.get("enabled", True)
    )
    return AutoDetectionConfigProfile(
        path=resolved,
        best_identity=parse_best_config_identity(resolved),
        has_cpp_runtime=has_cpp_runtime,
        has_temporal_pipeline=has_temporal_pipeline,
        has_biophysics_constraints=has_biophysics_constraints,
    )


def best_results_directories(
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    env = os.environ if environ is None else environ
    candidates: list[Path] = []
    override = env.get(BEST_RESULTS_ENV, "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(DEFAULT_BEST_RESULTS_DIR)
    unique: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved not in unique:
            unique.append(resolved)
    return tuple(unique)


def _parse_frame_interval(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", text)
    if match is None:
        raise BiohubBestError(f"Invalid frame_interval in BEST_RESULTS.csv: {text!r}")
    return int(match.group(1)), int(match.group(2))


def locate_frozen_best_frame(
    config_path: Path,
    tiff_path: Path,
    environ: Mapping[str, str] | None = None,
) -> FrozenBestFrame:
    identity = parse_best_config_identity(config_path)
    if identity is None:
        raise BiohubBestError(f"Not a named Biohub Best config: {config_path.name}")
    tiff_identity = parse_biohub_tiff_identity(tiff_path)
    if tiff_identity is None:
        raise BiohubBestError(
            "Biohub Best configs require a TIFF named with its sample and frame, "
            "for example 6bba_0c7fa718_..._t000.tif."
        )
    if tiff_identity.sample != identity.sample:
        raise BiohubSampleMismatchError(
            f"Config {identity.sample} {identity.experiment} does not match TIFF "
            f"sample {tiff_identity.sample}. Choose the Best YAML from the matching "
            "sample directory before running."
        )

    searched: list[Path] = []
    for best_dir in best_results_directories(environ):
        registry = best_dir / "BEST_RESULTS.csv"
        searched.append(registry)
        if not registry.is_file():
            continue
        with registry.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        matches = [
            row
            for row in rows
            if row.get("sample", "").lower() == identity.sample
            and row.get("experiment", "").upper() == identity.experiment
        ]
        if len(matches) != 1:
            continue
        row = matches[0]
        first_frame, last_frame = _parse_frame_interval(row.get("frame_interval", ""))
        if not first_frame <= tiff_identity.frame <= last_frame:
            raise BiohubBestError(
                f"Frame {tiff_identity.frame} is outside the frozen Best interval "
                f"{first_frame}-{last_frame}."
            )
        result_directory = best_dir / row["link_name"]
        sample_directory = result_directory / identity.sample
        candidate_roots = sorted(
            path
            for path in sample_directory.glob("*_candidate_cells")
            if path.is_dir()
        )
        if len(candidate_roots) != 1:
            raise BiohubBestError(
                f"Expected exactly one candidate root under {sample_directory}; "
                f"found {len(candidate_roots)}."
            )
        candidate_root = candidate_roots[0]
        frame_csv = candidate_root / f"t{tiff_identity.frame:03d}.csv"
        if not frame_csv.is_file():
            raise BiohubBestError(f"Frozen Best frame CSV is missing: {frame_csv}")
        with frame_csv.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
        if not {"x", "y", "z"}.issubset(header):
            raise BiohubBestError(f"Frozen Best CSV has an invalid header: {frame_csv}")
        return FrozenBestFrame(
            identity=identity,
            frame=tiff_identity.frame,
            csv_path=frame_csv,
            candidate_root=candidate_root,
            result_directory=result_directory,
            registry_path=registry,
            method=row.get("method", "unknown"),
        )

    locations = "\n".join(f"- {path}" for path in searched)
    raise BiohubBestError(
        "Could not locate the verified frozen Biohub Best result registry. Searched:\n"
        f"{locations}\nSet {BEST_RESULTS_ENV} to the mounted Best results directory."
    )
