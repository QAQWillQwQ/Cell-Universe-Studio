"""Portable, explicitly selected GT save roots and dataset destinations.

Nothing here guesses a user's home, source checkout, or removable drive. A root
is selected once; only its dataset subdirectory changes as the editor changes
datasets. No filesystem traversal is done by a render or frame change handler.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
from typing import Iterable

from .annotation_paths import dataset_directory, dataset_output_key, human_directory, human_score, position
from .ground_truth_library import ReferenceDataset, infer_reference, reference_root

ROOTS_SETTING = "initializer/gt_save_roots_v1"


class RootResolutionError(ValueError):
    """A save root or dataset cannot be resolved safely."""


def _within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _frozen_library(path: Path) -> bool:
    # Also disallow selecting a different installed Mac bundle while running
    # from source. Editing it would break its signature and bundled manifest.
    if any(part.casefold().endswith(".app") for part in path.parts):
        return True
    if bool(getattr(sys, "frozen", False)) and _within(path, reference_root().resolve()):
        return True
    return False


def normalize_root(value: str | Path) -> Path:
    text = str(value).strip()
    if not text:
        raise RootResolutionError("Choose a GT root folder first.")
    root = Path(text).expanduser().resolve()
    if (root / "ground_truth").is_dir():
        root = (root / "ground_truth").resolve()
    elif root.name.casefold() == "resources":
        # A new source checkout may not have a library yet. Do not scatter a
        # second dataset tree beside resources/ground_truth.
        root = root / "ground_truth"
    if _frozen_library(root):
        raise RootResolutionError("The installed application's GT library is read-only. Choose an external folder.")
    return root


def _normalized_roots(values: Iterable[str | Path], *, available: bool) -> tuple[Path, ...]:
    roots: list[Path] = []
    for value in values:
        root = normalize_root(value)
        same_location = root in roots
        if not same_location and root.exists():
            try:
                same_location = any(other.exists() and root.samefile(other) for other in roots)
            except OSError as error:
                raise RootResolutionError(f"Could not inspect GT root: {root}") from error
        if same_location:
            continue
        if any(_within(root, other) or _within(other, root) for other in roots):
            raise RootResolutionError("GT root folders must not contain one another.")
        if available and not root.is_dir():
            raise RootResolutionError(f"GT root is not available. Reconnect or choose its folder:\n{root}")
        roots.append(root)
    return tuple(roots)


def load_roots(settings) -> tuple[Path, ...]:
    """Load roots even when a drive is absent, so it cannot silently drop out."""
    value = settings.value(ROOTS_SETTING, "")
    if not value:
        return ()
    try:
        values = json.loads(value) if isinstance(value, str) else value
        if not isinstance(values, (list, tuple)) or not all(isinstance(p, str) for p in values):
            raise ValueError("not a path list")
        return _normalized_roots(values, available=False)
    except (TypeError, ValueError, OSError) as error:
        raise RootResolutionError(f"GT save root settings need attention: {error}") from error


def store_roots(settings, values: Iterable[str | Path]) -> tuple[Path, ...]:
    roots = _normalized_roots(values, available=True)
    settings.setValue(ROOTS_SETTING, json.dumps([str(p) for p in roots], ensure_ascii=False))
    return roots


def _safe_relative(value: str | Path) -> Path:
    text = str(value).strip().replace("\\", "/")
    posix = PurePosixPath(text)
    windows = PureWindowsPath(text)
    if not text or posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts:
        raise RootResolutionError("The dataset folder must be a relative folder inside every selected GT root.")
    if any(re.search(r'[<>:"|?*\x00-\x1f]', part) or part.endswith((".", " ")) for part in posix.parts):
        raise RootResolutionError("The dataset folder contains a name that Windows cannot use.")
    if any(re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part, re.IGNORECASE)
           for part in posix.parts):
        raise RootResolutionError("The dataset folder contains a reserved Windows device name.")
    return Path(*posix.parts)


def load_relative_directory(settings, source: Path) -> str:
    value = str(settings.value(dataset_output_key(source) + "/sync_relative", "") or "").strip()
    return _safe_relative(value).as_posix() if value else ""


def store_relative_directory(settings, source: Path, value: str | Path) -> str:
    relative = _safe_relative(value).as_posix() if str(value).strip() else ""
    settings.setValue(dataset_output_key(source) + "/sync_relative", relative)
    return relative


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.casefold().replace("pavak", "pavac"))


def _same_name(left: str, right: str) -> bool:
    a, b = _compact(left), _compact(right)
    if a == b:
        return True
    if "elegan" in a and "elegan" in b:
        return True
    if "pavac" in a and "pavac" in b and "original" not in a + b:
        return True
    return False


def _children(path: Path) -> tuple[Path, ...]:
    try:
        return tuple(p for p in path.iterdir() if p.is_dir() and not p.name.startswith("."))
    except FileNotFoundError:
        return ()
    except OSError as error:
        raise RootResolutionError(f"Could not inspect GT folder:\n{path}\n{error}") from error


def _existing_relative(root: Path, relative: Path) -> Path:
    result = root
    for part in relative.parts:
        exact = result / part
        if exact.is_dir():
            result = exact
            continue
        if exact.exists():
            raise RootResolutionError(f"A file blocks the dataset folder: {exact}")
        matches = [p for p in _children(result) if _same_name(p.name, part)]
        if len(matches) > 1:
            raise RootResolutionError(f"More than one dataset folder matches {part}. Choose its relative folder explicitly.")
        result = matches[0] if matches else exact
    return result


def _sequence(source: Path) -> str:
    dataset = dataset_directory(source)
    return next((p.name for p in (dataset, *list(dataset.parents)[:3]) if re.fullmatch(r"0[12]", p.name)), "")


def _safe_name(name: str) -> str:
    result = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(". ") or "Dataset"
    # Windows device names remain reserved even with an extension.
    if re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", result, re.IGNORECASE):
        result = "Dataset_" + result
    return result


def _dataset_relative(source: Path, reference: ReferenceDataset | None) -> Path:
    if reference is not None:
        return _safe_relative(reference.relative)
    dataset = dataset_directory(source)
    context = " ".join(p.name for p in (dataset, *list(dataset.parents)[:3]))
    compact = _compact(context)
    sequence = _sequence(source)
    identity = hashlib.sha256(str(dataset).encode("utf-8")).hexdigest()[:8]
    # These sequences have no confirmed reference, but new annotations still
    # need a safe home separate from the existing sequence 01/unknown files.
    for token, family in (("hl60", "HL60"), ("a549", "A549 lung cancer"),
                          ("elegan", "C.elegan_Developing_Embryo"), ("drosophila", "Drosophila embryo")):
        if token in compact:
            return Path(family) / ("Sequence_" + sequence if sequence else "Unassociated")
    pos = position(dataset.name)
    if pos is not None:
        # Do not identify providers from a position number alone.
        provider = next((p.name for p in dataset.parents if "pavac" in _compact(p.name)), "")
        if provider:
            return Path("Dr.Pavac's Datasets") / f"Pos{pos}"
        return Path(_safe_name(dataset.parent.name)) / f"{_safe_name(dataset.name)}_{identity}"
    if dataset.name in {"01", "02"}:
        return Path(_safe_name(dataset.parent.name)) / f"Sequence_{dataset.name}_{identity}"
    # A generic name like 'cells' or 'Pos1' does not prove dataset identity.
    # Keep unrelated sources separate; a user can explicitly map a relocated
    # dataset to the same portable relative folder in the save dialog.
    return Path(f"{_safe_name(dataset.name)}_{identity}")


def _normal_destination(dataset: Path) -> Path:
    human = human_directory(dataset)
    if human is not None:
        return human
    # Ambiguity must not silently create a third competing manual directory.
    if len([p for p in _children(dataset) if human_score(p) > 0]) > 1:
        raise RootResolutionError(f"Several annotation folders exist in {dataset}. Choose a relative dataset folder explicitly.")
    try:
        if dataset.is_dir() and any(p.is_file() and p.suffix.casefold() == ".csv" for p in dataset.iterdir()):
            return dataset
    except OSError as error:
        raise RootResolutionError(f"Could not inspect dataset CSV folder: {dataset}") from error
    return dataset / "Human_Annotation"


def _checked_target(root: Path, target: Path) -> Path:
    resolved = target.resolve()
    if not _within(resolved, root) or _frozen_library(resolved):
        raise RootResolutionError(f"The dataset folder escapes its selected GT root:\n{target}")
    return resolved


def resolve_directories(
    roots: Iterable[str | Path], source: Path, reference: ReferenceDataset | None = None,
    preferred: str | Path | None = None, relative_subdirectory: str | Path | None = None,
) -> tuple[Path, ...]:
    """Resolve selected roots, never silently omitting an unavailable location.

    An explicit root-relative mapping also supports new datasets and intentionally
    saving unfinished work. Otherwise unfinished/imported draft directories are
    not carried into the default destination for newly completed GT.
    """
    normalized = _normalized_roots(roots, available=True)
    if not normalized:
        return ()
    if relative_subdirectory:
        relative = _safe_relative(relative_subdirectory)
        return tuple(_checked_target(root, root / relative) for root in normalized)
    source = Path(source)
    reference = reference or infer_reference(source)
    relative = _dataset_relative(source, reference)
    datasets = tuple(_existing_relative(root, relative) for root in normalized)
    preferred_path = Path(preferred).expanduser().resolve() if preferred else None
    preferred_tail = None
    preferred_under_normal = False
    if preferred_path is not None:
        for dataset in datasets:
            if _within(preferred_path, dataset):
                tail = preferred_path.relative_to(dataset)
                if not any(re.search(r"unfinished|incomplete|draft", part, re.IGNORECASE) for part in tail.parts):
                    normal = _normal_destination(dataset)
                    if _within(preferred_path, normal):
                        # Root A may spell this Human_Annotation while root B
                        # uses Human_Anotation_pos1. Carry only deeper custom
                        # subfolders across, not the origin's Human spelling.
                        preferred_tail = preferred_path.relative_to(normal)
                        preferred_under_normal = True
                    else:
                        preferred_tail = tail
                break
    return tuple(_checked_target(root, (_normal_destination(dataset) if preferred_under_normal else dataset) / preferred_tail
                                 if preferred_tail is not None else _normal_destination(dataset))
                 for root, dataset in zip(normalized, datasets))
