"""All-or-nothing GT writes across user-selected directories.

This is an application-level transaction, not a distributed filesystem. Each
replacement is atomic; an ordinary I/O failure rolls back earlier replacements.
Unexpected external changes are never overwritten during rollback. In that case
the original bytes remain in explicitly reported recovery files.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import threading

_LOCK = threading.RLock()


class SaveConflictError(OSError):
    """A target changed after its expected contents were recorded."""


class SaveRollbackError(OSError):
    """A rollback needs manual recovery because another writer changed a file."""

    def __init__(self, message: str, recovery_paths: Iterable[Path]):
        self.recovery_paths = tuple(recovery_paths)
        locations = "\n".join(str(path) for path in self.recovery_paths)
        super().__init__(message + ("\nOriginal data recovery files:\n" + locations if locations else ""))


def _path(value: Path, *, writable: bool = True) -> Path:
    path = Path(value).expanduser()
    if path.is_symlink():
        raise ValueError(f"Choose the real CSV path, not a symbolic link: {path}")
    path = path.resolve()
    if writable and any(part.casefold().endswith(".app") for part in path.parts):
        raise PermissionError(f"An installed App is read only. Choose an external GT folder: {path}")
    frozen_root = getattr(sys, "_MEIPASS", None)
    if writable and frozen_root and path.is_relative_to(Path(frozen_root).resolve()):
        raise PermissionError(f"Bundled resources are read only. Choose an external GT folder: {path}")
    return path


def _state(path: Path) -> bytes | None:
    try:
        if not path.is_file():
            if path.exists():
                raise ValueError(f"GT target is not a regular file: {path}")
            return None
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _check(path: Path, expected: bytes | None) -> None:
    if path.is_symlink() or _state(path) != expected:
        raise SaveConflictError(f"GT file changed outside this save. Nothing was accepted as saved: {path}")


def _mkdirs(parent: Path, created: list[Path]) -> None:
    missing = []
    current = parent
    while not current.exists():
        missing.append(current)
        current = current.parent
    if not current.is_dir():
        raise NotADirectoryError(str(current))
    if not stat.S_IMODE(current.stat().st_mode) & 0o222:
        raise PermissionError(f"GT folder is read only: {current}")
    for directory in reversed(missing):
        try:
            directory.mkdir()
            created.append(directory)
        except FileExistsError:
            if not directory.is_dir():
                raise


def _stage(path: Path, data: bytes, *, original: bool = False) -> Path:
    label = "original" if original else "new"
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.studio-sync-{label}-", suffix=".tmp", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            staged.chmod(stat.S_IMODE(path.stat().st_mode))
        return staged
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def _library_csv_paths(root: Path) -> set[Path]:
    paths = set()
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.casefold() == ".csv" and not path.name.startswith("."):
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Source GT library must not contain symbolic CSV links: {path}")
            paths.add(path.resolve())
    return paths


def _check_listing(root: Path, paths: set[Path]) -> None:
    if _library_csv_paths(root) != paths:
        raise SaveConflictError(f"Source GT library changed during this save. No save was accepted: {root}")


def _manifest_writes(writes: Mapping[Path, bytes], removals: set[Path], roots: Iterable[Path],
                     observed: dict[Path, bytes | None], listings: dict[Path, set[Path]]) -> dict[Path, bytes]:
    """Generate metadata only for explicitly selected, unpackaged source roots."""
    result = {}
    for value in roots:
        root = _path(value)
        if root.parts[-4:] != ("src", "celluniverse_napari_app", "resources", "ground_truth"):
            raise ValueError(f"Manifest updates require a Studio source GT library: {root}")
        target = root / "manifest.json"
        document = json.loads(target.read_text(encoding="utf-8"))
        if document.get("schema") != "studio_reference_gt_v1":
            raise ValueError(f"Unknown GT manifest format: {target}")
        listings[root] = _library_csv_paths(root)
        payloads = {path: path.read_bytes() for path in listings[root]}
        for path, data in payloads.items():
            observed.setdefault(path, data)
        for path in removals:
            payloads.pop(path, None)
        for path, data in writes.items():
            if path.is_relative_to(root) and path.suffix.casefold() == ".csv":
                payloads[path] = data
        records = []
        providers: Counter[str] = Counter()
        seen = set()
        for path, data in sorted(payloads.items(), key=lambda pair: str(pair[0]).casefold()):
            if not path.is_relative_to(root):
                raise ValueError(f"GT symbolic link escapes the source library: {path}")
            relative = path.relative_to(root)
            name = relative.as_posix()
            if name.casefold() in seen:
                raise ValueError(f"GT filenames differ only by case: {name}")
            seen.add(name.casefold())
            unfinished = any(re.search(r"(?:^|[^a-z])(unfinished|incomplete|drafts?)(?:$|[^a-z])", part.casefold())
                             for part in relative.parts[:-1])
            records.append({"path": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                            "status": "unfinished" if unfinished else "reference"})
            providers[relative.parts[0]] += 1
        document.update(files=records, csv_files=len(records), csv_bytes=sum(record["bytes"] for record in records),
                        unfinished_csv_files=sum(record["status"] == "unfinished" for record in records),
                        providers=dict(sorted(providers.items())))
        result[target] = (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return result


def save_files(writes: Mapping[Path, bytes], *, removals: Iterable[Path] = (),
               expected: Mapping[Path, bytes | None] | None = None,
               manifest_roots: Iterable[Path] = ()) -> tuple[Path, ...]:
    """Commit identical or related files, or restore every original on failure.

    ``expected[path] = None`` means that path must not exist. Omitted targets
    are snapshotted on entry. Callers should pass previously imported bytes
    for overwrite sources and ``None`` for newly confirmed filenames. A source
    that is only read can also be included in ``expected``.

    Manifest updates, if requested, are committed and rolled back together with
    CSVs. Session baselines, dirty flags and success UI remain the caller's job.
    """
    with _LOCK:
        planned: dict[Path, bytes] = {}
        for value, data in writes.items():
            path = _path(value)
            if not isinstance(data, bytes):
                raise TypeError("GT transaction payloads must be bytes")
            if path in planned and planned[path] != data:
                raise ValueError(f"Conflicting payloads for the same GT target: {path}")
            planned[path] = data
        removed = {_path(path) for path in removals}
        if removed & planned.keys():
            raise ValueError("A GT path cannot be written and removed in the same save")
        csv_paths = tuple(planned)
        explicit = {_path(path, writable=False): data for path, data in (expected or {}).items()}
        for path in (*planned, *removed):
            explicit.setdefault(path, _state(path))
        # Freeze the old manifest before generating its new content, so another
        # source save cannot be silently overwritten while metadata is prepared.
        manifest_targets = {_path(root) / "manifest.json" for root in manifest_roots}
        for path in manifest_targets:
            explicit.setdefault(path, _state(path))
        listings: dict[Path, set[Path]] = {}
        metadata = _manifest_writes(planned, removed, (path.parent for path in manifest_targets), explicit, listings)
        if planned.keys() & metadata.keys():
            raise ValueError("Pass manifest roots, not an explicit manifest payload")
        planned.update(metadata)
        targets = csv_paths + tuple(sorted(removed, key=str)) + tuple(metadata)
        originals = {path: _state(path) for path in targets}
        for path, data in explicit.items():
            _check(path, data)
        for path, data in originals.items():
            if data is not None and not stat.S_IMODE(path.stat().st_mode) & 0o222:
                raise PermissionError(f"GT file is read only: {path}")
        created: list[Path] = []
        staged: dict[Path, Path] = {}
        backups: dict[Path, Path] = {}
        committed: list[Path] = []
        keep: set[Path] = set()
        try:
            for path in targets:
                _mkdirs(path.parent, created)
                if originals[path] is not None:
                    backups[path] = _stage(path, originals[path], original=True)
                if path in planned:
                    staged[path] = _stage(path, planned[path])
            for path, data in explicit.items():
                _check(path, data)
            for path, data in originals.items():
                _check(path, data)
            for root, paths in listings.items():
                _check_listing(root, paths)
            for path in targets:
                _check(path, originals[path])
                if path in planned:
                    os.replace(staged[path], path)
                else:
                    path.unlink(missing_ok=True)
                committed.append(path)
            # Do not accept a successful save if another writer replaced any
            # output while the remaining directories were being committed.
            for path in targets:
                _check(path, planned.get(path))
            for path, data in explicit.items():
                if path not in originals:
                    _check(path, data)
            for root, paths in listings.items():
                final_paths = (paths | {path for path in planned if path.is_relative_to(root) and path.suffix.casefold() == ".csv"}) - removed
                _check_listing(root, final_paths)
        except BaseException as failure:
            problems = []
            for path in reversed(committed):
                try:
                    _check(path, planned.get(path))
                    if originals[path] is None:
                        path.unlink(missing_ok=True)
                    else:
                        os.replace(backups[path], path)
                except BaseException as rollback_failure:
                    if path in backups:
                        keep.add(backups[path])
                    problems.append(f"{path}: {rollback_failure}")
            if problems:
                raise SaveRollbackError("Save failed and automatic recovery could not restore every path. "
                                        "Keep editing data open.\n" + "\n".join(problems), keep) from failure
            raise
        finally:
            for temporary in (*staged.values(), *backups.values()):
                if temporary not in keep:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        # Cleanup cannot turn a fully committed save into an
                        # apparent failure after rollback is no longer needed.
                        pass
            for directory in reversed(created):
                try:
                    directory.rmdir()
                except OSError:
                    pass
        if metadata:
            from .ground_truth_library import manifest
            manifest.cache_clear()
        return csv_paths
