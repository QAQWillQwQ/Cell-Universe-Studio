from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


TIFF_SUFFIXES = {".tif", ".tiff"}
_NON_IMAGE_DIRECTORY = re.compile(
    r"(?:^|_)(?:GT|ST|SEG|TRA|ERR_SEG)(?:$|_)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GroundTruthPointData:
    points_tzyx: np.ndarray
    node_ids: np.ndarray
    source: Path


@dataclass(frozen=True)
class LocalDatasetDiscovery:
    selected_root: Path
    tiff_directory: Path
    ground_truth_path: Path | None
    geff_path: Path | None
    title: str


def discover_local_datasets(root: Path, *, max_depth: int = 8) -> list[LocalDatasetDiscovery]:
    """Find every usable TIFF sequence below a user selected folder.

    TIFF files are grouped by their real containing directory.  Parent folders
    that only contain nested sequences are not treated as image data, which
    keeps PAVAK style Pos1 and Pos2 folders independent.
    """
    selected = Path(root).expanduser()
    if not selected.is_dir():
        raise FileNotFoundError(f"Dataset folder is unavailable: {selected}")
    root_depth = len(selected.parts)
    groups: list[tuple[Path, list[Path]]] = []
    visited = 0
    for current, directories, _files in os.walk(selected):
        path = Path(current)
        depth = len(path.parts) - root_depth
        if depth > max_depth or visited >= 2000:
            directories[:] = []
            continue
        visited += 1
        directories[:] = [name for name in directories if not name.startswith(".")]
        files = direct_tiff_files(path)
        if files and not _is_ground_truth_directory(path):
            groups.append((path, files))
    if not groups:
        raise FileNotFoundError("No usable TIFF sequence was found in the selected dataset folder.")
    discoveries: list[LocalDatasetDiscovery] = []
    for image_dir, _files in sorted(groups, key=lambda item: _natural_parts(str(item[0]))):
        ground_truth = find_ground_truth_path(image_dir, selected_root=selected)
        geff = find_geff_path(selected, tiff_directory=image_dir)
        base_title = title_from_dataset_path(selected, image_dir)
        relative = image_dir.relative_to(selected)
        meaningful = next(
            (part for part in relative.parts if re.match(r"^(?:pos|position)\s*\d+$", part, re.I)),
            None,
        )
        title = f"{base_title} · {meaningful}" if meaningful and meaningful.casefold() not in base_title.casefold() else base_title
        discoveries.append(LocalDatasetDiscovery(selected, image_dir, ground_truth, geff, title))
    return discoveries


def _natural_parts(value: str) -> tuple[tuple[int, object], ...]:
    return tuple(
        (0, int(token)) if token.isdigit() else (1, token.casefold())
        for token in re.split(r"(\d+)", value)
        if token
    )


def direct_tiff_files(directory: Path) -> list[Path]:
    path = Path(directory)
    if not path.is_dir():
        return []
    try:
        files = [
            item
            for item in path.iterdir()
            if item.is_file()
            and not item.name.startswith((".", "._"))
            and item.suffix.casefold() in TIFF_SUFFIXES
        ]
    except OSError:
        return []
    return sorted(files, key=lambda item: _natural_parts(item.name))


def _is_ground_truth_directory(path: Path) -> bool:
    return bool(_NON_IMAGE_DIRECTORY.search(path.name))


def discover_tiff_directory(root: Path, *, max_depth: int = 5) -> Path:
    selected = Path(root).expanduser()
    if direct_tiff_files(selected) and not _is_ground_truth_directory(selected):
        return selected

    candidates: list[tuple[int, int, tuple[object, ...], Path]] = []
    root_depth = len(selected.parts)
    visited = 0
    for current, directories, _files in os.walk(selected):
        path = Path(current)
        depth = len(path.parts) - root_depth
        directories[:] = [
            name
            for name in directories
            if not name.startswith(".")
            and not _is_ground_truth_directory(Path(name))
            and depth < max_depth
        ]
        if depth > max_depth:
            directories[:] = []
            continue
        visited += 1
        if visited > 800:
            directories[:] = []
            continue
        files = direct_tiff_files(path)
        if not files or _is_ground_truth_directory(path):
            continue
        name_bonus = 2 if re.fullmatch(r"\d+", path.name) else 0
        candidates.append((-len(files), -name_bonus, _natural_parts(str(path)), path))
    if not candidates:
        raise FileNotFoundError(
            "No TIFF sequence was found in the selected dataset folder."
        )
    candidates.sort()
    return candidates[0][3]


def _ground_truth_sequence_directory(path: Path) -> Path | None:
    candidate = Path(path)
    if direct_tiff_files(candidate):
        return candidate
    for name in ("TRA", "SEG", "tra", "seg"):
        child = candidate / name
        if direct_tiff_files(child):
            return child
    return None


def find_ground_truth_path(
    tiff_directory: Path,
    *,
    selected_root: Path | None = None,
) -> Path | None:
    image_dir = Path(tiff_directory).expanduser()
    base = image_dir.name
    candidates = [
        image_dir.parent / f"{base}_GT",
        image_dir.parent / f"{base}-GT",
        image_dir / "GT",
    ]
    root = Path(selected_root).expanduser() if selected_root is not None else image_dir.parent
    if root.is_dir():
        try:
            for child in root.iterdir():
                if not child.is_dir():
                    continue
                folded = child.name.casefold()
                compact = re.sub(r"[^a-z0-9]", "", folded)
                if folded in {f"{base.casefold()}_gt", f"{base.casefold()}-gt"}:
                    candidates.append(child)
                elif folded.endswith("_gt") and base.casefold() in folded:
                    candidates.append(child)
                elif "groundtruth" in compact:
                    candidates.append(child)
                candidates.append(child / f"{base}_GT")
                candidates.append(child / f"{base}-GT")
        except OSError:
            pass
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        sequence = _ground_truth_sequence_directory(candidate)
        if sequence is not None:
            return candidate
    return None


def find_geff_path(
    selected_root: Path,
    *,
    tiff_directory: Path,
    max_depth: int = 5,
) -> Path | None:
    root = Path(selected_root).expanduser()
    root_depth = len(root.parts)
    matches: list[Path] = []
    visited = 0
    truncated = False
    for current, directories, _files in os.walk(root):
        path = Path(current)
        depth = len(path.parts) - root_depth
        if depth > max_depth or visited > 800:
            truncated = truncated or visited > 800
            directories[:] = []
            continue
        visited += 1
        geff_children = [
            path / name for name in directories if name.casefold().endswith(".geff")
        ]
        matches.extend(geff_children)
        directories[:] = [
            name
            for name in directories
            if not name.startswith(".") and not name.casefold().endswith(".geff")
        ]
    if not matches or truncated:
        return None
    image_dir = Path(tiff_directory).expanduser()
    image_name = image_dir.name.casefold()

    def sequence_keys(parts: tuple[str, ...]) -> dict[str, set[int]]:
        result: dict[str, set[int]] = {}
        for part in parts:
            position = re.fullmatch(r"pos(?:ition)?[_ -]*(\d+)", part, re.I)
            if position is not None:
                result.setdefault("position", set()).add(int(position.group(1)))
            elif part.isdigit():
                result.setdefault("sequence", set()).add(int(part))
        return result

    try:
        image_parts = image_dir.relative_to(root).parts
    except ValueError:
        image_parts = ()
    requested = sequence_keys((*image_parts, image_dir.name))
    compatible: list[Path] = []
    associated: list[Path] = []
    for candidate in matches:
        keys = sequence_keys((*candidate.relative_to(root).parent.parts, candidate.stem))
        # Even one GEFF is unsafe when it explicitly belongs to another Pos
        # or numbered sequence. Do not attach 02 truth to 01 images.
        if any(not values.intersection(keys[kind]) for kind, values in requested.items() if kind in keys):
            continue
        compatible.append(candidate)
        if any(values.intersection(keys.get(kind, set())) for kind, values in requested.items()):
            associated.append(candidate)
    exact = [candidate for candidate in compatible if candidate.stem.casefold() == image_name]
    if exact:
        return exact[0] if len(exact) == 1 else None
    if associated:
        return associated[0] if len(associated) == 1 else None
    # Keep the normal demo with one GEFF and no sequence ambiguity. A root
    # with multiple unmatched files must never pick an arbitrary first entry.
    return compatible[0] if len(matches) == len(compatible) == 1 else None


def title_from_dataset_path(selected_root: Path, tiff_directory: Path) -> str:
    selected = Path(selected_root)
    image_dir = Path(tiff_directory)
    source = selected.name
    if source.casefold() in {"train", "test", "tif", "images", "image", "data"}:
        source = selected.parent.name
    if re.fullmatch(r"\d+", source) and image_dir.parent.name:
        source = image_dir.parent.name
    source = re.sub(
        r"(?:[_\s-]*(?:training[_\s-]*dataset|dataset|training|train))$",
        "",
        source,
        flags=re.IGNORECASE,
    )
    source = re.sub(r"[_\s-]+", " ", source).strip()
    return source or "Local Dataset"


def discover_local_dataset(root: Path) -> LocalDatasetDiscovery:
    selected = Path(root).expanduser()
    if not selected.is_dir():
        raise FileNotFoundError(f"Dataset folder is unavailable: {selected}")
    image_dir = discover_tiff_directory(selected)
    ground_truth = find_ground_truth_path(image_dir, selected_root=selected)
    geff = find_geff_path(selected, tiff_directory=image_dir)
    return LocalDatasetDiscovery(
        selected_root=selected,
        tiff_directory=image_dir,
        ground_truth_path=ground_truth,
        geff_path=geff,
        title=title_from_dataset_path(selected, image_dir),
    )


def _frame_number(path: Path, fallback: int) -> int:
    match = re.search(r"(\d+)(?!.*\d)", path.stem)
    return int(match.group(1)) if match is not None else int(fallback)


def _label_centers_zyx(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    volume = np.asarray(labels)
    if volume.ndim == 2:
        volume = volume[np.newaxis, ...]
    if volume.ndim != 3:
        raise ValueError(f"A ground truth label TIFF must be 2D or 3D, found {volume.shape}.")
    flat = volume.reshape(-1)
    occupied = flat != 0
    if not np.any(occupied):
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.uint64)
    linear = np.flatnonzero(occupied)
    ids, inverse = np.unique(flat[occupied], return_inverse=True)
    z, y, x = np.unravel_index(linear, volume.shape)
    counts = np.bincount(inverse).astype(np.float64)
    centers = np.column_stack(
        [
            np.bincount(inverse, weights=axis) / counts
            for axis in (z, y, x)
        ]
    ).astype(np.float32)
    return centers, ids.astype(np.uint64, copy=False)


def read_label_ground_truth(
    path: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> GroundTruthPointData:
    selected = Path(path).expanduser()
    sequence = _ground_truth_sequence_directory(selected)
    if sequence is None:
        raise FileNotFoundError(
            f"No TRA or SEG ground truth label TIFF sequence was found in {selected}."
        )
    import tifffile
    files = direct_tiff_files(sequence)
    all_points: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    for index, file_path in enumerate(files):
        labels = np.asarray(tifffile.imread(file_path))
        centers, ids = _label_centers_zyx(labels)
        if len(centers):
            frame = np.full((len(centers), 1), _frame_number(file_path, index), dtype=np.float32)
            all_points.append(np.concatenate((frame, centers), axis=1))
            all_ids.append(ids)
        if progress is not None:
            progress(index + 1, len(files))
    points = (
        np.concatenate(all_points, axis=0)
        if all_points
        else np.empty((0, 4), dtype=np.float32)
    )
    node_ids = (
        np.concatenate(all_ids, axis=0)
        if all_ids
        else np.empty((0,), dtype=np.uint64)
    )
    return GroundTruthPointData(points, node_ids, sequence)
