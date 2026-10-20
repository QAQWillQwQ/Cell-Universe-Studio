"""Resolve standalone Studio resources and optional development overrides.

The frozen payload and this checkout's algorithms take priority over sibling
repositories. Existing data drives are reused when available; user documents
provide writable defaults on machines without that drive.
"""

from __future__ import annotations

import functools
import os
import sys
from pathlib import Path
from typing import Mapping


ENV_PROJECT_ROOT = "CELL_GENESIS_PROJECT_ROOT"
ENV_CPP_ROOT = "CELL_GENESIS_CPP_ROOT"
ENV_DATA_ROOT = "CELL_GENESIS_DATA_ROOT"
ENV_OUTPUT_ROOT = "CELL_GENESIS_OUTPUT_ROOT"
ENV_INTRACKTIVE_ROOT = "CELL_GENESIS_INTRACKTIVE_ROOT"

# The original macOS development layout. These stay as the last resort so the
# Mac laptop resolves identically with no environment configured.
LEGACY_PROJECT_ROOT = Path("/Users/wangyiding/CellUniverse")
LEGACY_DATA_ROOT = Path("/Volumes/T9/\U0001f9a0Cell Universe/\U0001f4bfData")
LEGACY_OUTPUT_ROOT = Path("/Volumes/T9/\U0001f9a0Cell Universe/\U0001f7e3Output")

# ``paths`` lives at <studio>/src/celluniverse_napari_app/paths.py.
STUDIO_ROOT = Path(__file__).resolve().parents[2]


def _from_environment(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    return Path(value).expanduser().resolve(strict=False)


def _first_existing(candidates) -> Path | None:
    """Return the first candidate that exists, spelled exactly as built.

    The candidate is deliberately not resolved. Resolving would rewrite a
    symlinked checkout into its target, so a macOS tree whose ``C++`` or
    ``inTRACKtive`` entry is a symlink would start reporting a different path
    string than the literals this module replaced.
    """

    for candidate in candidates:
        try:
            if candidate.is_dir():
                return candidate
        except OSError:
            continue
    return None


def _candidate_cpp_roots(studio_root: Path):
    """Yield bundled algorithms first, then legacy development layouts."""

    # A single Studio checkout owns its algorithm. Explicit overrides still win.
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        yield Path(frozen) / "algorithms" / "CellLumen"
    yield studio_root / "algorithms" / "CellLumen"
    parent = studio_root.parent
    # The macOS layout: ~/CellUniverse/{Cell_Genesis_Studio,C++}
    yield parent / "C++"
    # A vendored copy inside this checkout.
    yield studio_root / "C++"
    # A separately cloned algorithm repository beside the studio checkout, such
    # as D:/Cell-Lumen-Universe_Cell-Tracking-in-3D/C++ next to
    # D:/Cell_Genesis_Studio. Windows users clone the two repositories as peers
    # rather than nesting one inside the other.
    try:
        siblings = sorted(entry for entry in parent.iterdir() if entry.is_dir())
    except OSError:
        return
    for sibling in siblings:
        if sibling == studio_root:
            continue
        yield sibling / "C++"


def resolve_cpp_root(
    studio_root: Path,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the ``C++`` tree for one studio checkout.

    Discovery is anchored on the caller's ``studio_root`` rather than on this
    module's location so that ``native_runtime`` keeps honouring the synthetic
    checkout paths its tests hand it. When nothing exists the macOS sibling
    layout is still returned, which is what the previous code always built.
    """

    env = os.environ if environ is None else environ
    value = env.get(ENV_CPP_ROOT, "").strip()
    if value:
        return Path(value).expanduser().resolve(strict=False)
    found = _first_existing(_candidate_cpp_roots(studio_root))
    if found is not None:
        return found
    return studio_root.parent / "C++"


@functools.lru_cache(maxsize=None)
def _located_cpp_root() -> Path | None:
    """Return a configured or discovered ``C++`` tree, or None when absent."""

    override = _from_environment(ENV_CPP_ROOT)
    if override is not None:
        return override
    return _first_existing(_candidate_cpp_roots(STUDIO_ROOT))


@functools.lru_cache(maxsize=None)
def cpp_root() -> Path:
    """Locate the read only CellUniverse C++ source and config tree."""

    located = _located_cpp_root()
    if located is not None:
        return located
    return project_root() / "C++"


@functools.lru_cache(maxsize=None)
def project_root() -> Path:
    """Locate the CellUniverse work tree that contains ``C++`` and helpers.

    The work tree is the parent of the ``C++`` checkout. On macOS that is
    ``~/CellUniverse``; on a Windows machine that clones the algorithm
    repository as a peer it is that repository's own root. Deriving it from
    the located ``C++`` tree keeps both layouts consistent without asking for
    a second environment variable.
    """

    override = _from_environment(ENV_PROJECT_ROOT)
    if override is not None:
        return override
    located = _located_cpp_root()
    if located is not None:
        if located.name == "CellLumen" and located.parent.name == "algorithms":
            return located.parent.parent
        return located.parent
    return STUDIO_ROOT


@functools.lru_cache(maxsize=None)
def data_root() -> Path:
    """Locate the dataset gallery library root."""

    override = _from_environment(ENV_DATA_ROOT)
    if override is not None:
        return override
    return LEGACY_DATA_ROOT if LEGACY_DATA_ROOT.is_dir() else Path.home() / "Documents" / "Cell Genesis Studio" / "Data"


@functools.lru_cache(maxsize=None)
def output_root() -> Path:
    """Locate the external results drive that holds run outputs."""

    override = _from_environment(ENV_OUTPUT_ROOT)
    if override is not None:
        return override
    return LEGACY_OUTPUT_ROOT if LEGACY_OUTPUT_ROOT.is_dir() else Path.home() / "Documents" / "Cell Genesis Studio" / "Output"


@functools.lru_cache(maxsize=None)
def intracktive_root() -> Path:
    """Locate the local inTRACKtive frontend checkout."""

    override = _from_environment(ENV_INTRACKTIVE_ROOT)
    if override is not None:
        return override
    found = _first_existing(
        (STUDIO_ROOT.parent / "inTRACKtive", STUDIO_ROOT / "inTRACKtive")
    )
    if found is not None:
        return found
    return LEGACY_PROJECT_ROOT / "inTRACKtive"


def executable_name(stem: str) -> str:
    """Return a platform correct executable filename for a bare stem."""

    return f"{stem}.exe" if sys.platform == "win32" else stem


def annotation_config_roots() -> tuple[Path, ...]:
    """Find optional user annotation trees independently of bundled algorithms.

    Legacy annotations stay external and writable; discovering them never
    changes the backend selected by cpp_root(). Missing trees are harmless on
    standalone installations, where the dataset Save folder is authoritative.
    """
    candidates = []
    project = _from_environment(ENV_PROJECT_ROOT)
    explicit = _from_environment(ENV_CPP_ROOT)
    if project is not None:
        candidates.append(project / "C++" / "config")
    if explicit is not None:
        candidates.append(explicit / "config")
    candidates.extend(root / "config" for root in _candidate_cpp_roots(STUDIO_ROOT)
                      if root.name != "CellLumen")
    candidates.append(LEGACY_PROJECT_ROOT / "C++" / "config")
    result = []
    for candidate in candidates:
        # User annotations may have been consolidated without changing the
        # algorithm root. Treat that library as an optional external data tree.
        for data_root in (candidate / "Cell_Datasets_Ground_Truth", candidate):
            if data_root.is_dir() and data_root not in result:
                result.append(data_root)
    return tuple(result)


def algorithm_resource_roots(root: Path) -> tuple[Path, ...]:
    """Allow only PyInstaller's two algorithm trees inside this frozen Mac App."""
    root = root.resolve()
    result = [root]
    base = Path(getattr(sys, "_MEIPASS", "/nonexistent")).resolve()
    if (getattr(sys, "frozen", False) and sys.platform == "darwin"
            and base.name == "Frameworks" and base.parent.name == "Contents"):
        contents = base.parent.resolve()
        peers = [(contents / folder / "algorithms/CellLumen").resolve()
                 for folder in ("Frameworks", "Resources")]
        if root in peers and all(p.is_relative_to(contents) for p in peers):
            result.extend(p for p in peers if p not in result)
    return tuple(result)
