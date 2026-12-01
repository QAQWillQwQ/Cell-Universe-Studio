from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from PyQt5 import QtCore


OUTPUT_ROOT_SETTING = "storage/output_root"
STORAGE_REVISION_SETTING = "storage/revision"
OUTPUT_ROOT_ENV = "CELL_GENESIS_OUTPUT_DIR"
AUTO_CACHE_ENV = "CELL_GENESIS_AUTO_CACHE_DIR"
RESULTS_FOLDER_NAME = "Algorithm Outputs"
MANUAL_FOLDER_NAME = "Manual Initials"
MANIFEST_NAME = "result.json"


def _bump_storage_revision(settings: QtCore.QSettings) -> None:
    try:
        revision = int(settings.value(STORAGE_REVISION_SETTING, 0) or 0)
    except (TypeError, ValueError):
        revision = 0
    settings.setValue(STORAGE_REVISION_SETTING, revision + 1)


def safe_name(value: str, fallback: str = "unknown") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._]+", "_", str(value)).strip("._")
    return cleaned or fallback


def default_output_root() -> Path:
    configured = os.environ.get(OUTPUT_ROOT_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    documents = QtCore.QStandardPaths.writableLocation(
        QtCore.QStandardPaths.DocumentsLocation
    )
    if documents:
        return Path(documents) / "Cell Genesis Studio"
    app_data = QtCore.QStandardPaths.writableLocation(
        QtCore.QStandardPaths.AppDataLocation
    )
    base = Path(app_data) if app_data else Path.home() / ".cell_genesis_studio"
    return base / "User Files"


def output_root(settings: QtCore.QSettings | None = None) -> Path:
    configured = os.environ.get(OUTPUT_ROOT_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    if settings is not None:
        saved = str(settings.value(OUTPUT_ROOT_SETTING, "") or "").strip()
        if saved:
            return Path(saved).expanduser()
    return default_output_root()


def set_output_root(settings: QtCore.QSettings, path: Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    settings.setValue(OUTPUT_ROOT_SETTING, str(resolved))
    _bump_storage_revision(settings)
    settings.sync()
    return resolved


def legacy_output_root() -> Path:
    return Path.home() / "Cell Genesis Studio" / "output" / "manual_initials" / "auto_detect"


def transient_output_root() -> Path:
    configured = os.environ.get(AUTO_CACHE_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    cache = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.CacheLocation)
    base = Path(cache) if cache else Path.home() / ".cache" / "Cell Genesis Studio"
    return base / "auto_detection"


def infer_dataset_name(source: Path | None) -> str:
    if source is None:
        return "unknown_dataset"
    path = Path(source)
    candidate = path.name if path.is_dir() else path.parent.name
    if candidate.lower() in {"01", "02", "images", "tiff", "tiffs", "frames"}:
        candidate = path.parent.parent.name if path.is_file() else path.parent.name
    return safe_name(candidate, "unknown_dataset")


def result_basename(
    dataset: str,
    frame: int,
    output_type: str,
    config_name: str,
) -> str:
    return "__".join(
        (
            safe_name(dataset, "unknown_dataset"),
            f"f{max(0, int(frame)):04d}",
            safe_name(output_type, "cell_lumen"),
            safe_name(config_name, "default_yaml"),
        )
    )


@dataclass
class PendingAutoResult:
    path: Path
    dataset: str
    frame: int
    output_type: str
    config_name: str
    source_tiff: str
    created_at: str

    @property
    def display_name(self) -> str:
        return result_basename(
            self.dataset,
            self.frame,
            self.output_type,
            self.config_name,
        )


@dataclass(frozen=True)
class StoredOutput:
    path: Path
    name: str
    dataset: str
    frame: str
    output_type: str
    config_name: str
    size_bytes: int
    modified: float
    location: str
    related_paths: tuple[Path, ...] = ()


def create_transient_result(
    *,
    workspace_id: str,
    dataset: str,
    frame: int,
    output_type: str,
    config_name: str,
    source_tiff: Path,
) -> PendingAutoResult:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{timestamp}_{uuid.uuid4().hex[:8]}"
    path = transient_output_root() / safe_name(workspace_id, "main") / run_name
    path.mkdir(parents=True, exist_ok=False)
    return PendingAutoResult(
        path=path,
        dataset=safe_name(dataset, "unknown_dataset"),
        frame=max(0, int(frame)),
        output_type=safe_name(output_type, "cell_lumen"),
        config_name=safe_name(config_name, "default_yaml"),
        source_tiff=str(source_tiff),
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def directory_size(path: Path) -> int:
    target = Path(path)
    if target.is_file():
        try:
            return target.stat().st_size
        except OSError:
            return 0
    total = 0
    if not target.is_dir():
        return total
    for root, _directories, files in os.walk(target):
        for filename in files:
            try:
                total += (Path(root) / filename).stat().st_size
            except OSError:
                continue
    return total


def _unique_destination(base: Path) -> Path:
    if not base.exists():
        return base
    for suffix in range(2, 10000):
        candidate = base.with_name(f"{base.name}__{suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"Too many stored results named {base.name}")


def persist_result(
    pending: PendingAutoResult,
    settings: QtCore.QSettings | None = None,
) -> Path:
    source = Path(pending.path)
    if not source.is_dir():
        raise FileNotFoundError(f"Temporary algorithm result is missing: {source}")
    timestamp = datetime.fromisoformat(pending.created_at).strftime("%Y%m%d_%H%M%S")
    destination_root = output_root(settings) / RESULTS_FOLDER_NAME
    destination_root.mkdir(parents=True, exist_ok=True)
    destination = _unique_destination(
        destination_root / f"{pending.display_name}__{timestamp}"
    )
    manifest = asdict(pending)
    manifest["path"] = str(destination)
    manifest["saved_at"] = datetime.now(timezone.utc).isoformat()
    manifest["size_bytes"] = directory_size(source)
    (source / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    shutil.move(str(source), str(destination))
    if settings is not None:
        _bump_storage_revision(settings)
        settings.sync()
    return destination


def discard_result(pending: PendingAutoResult) -> None:
    path = Path(pending.path)
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _stored_output(
    path: Path,
    *,
    location: str,
    related_paths: tuple[Path, ...] = (),
) -> StoredOutput:
    manifest_path = path / MANIFEST_NAME if path.is_dir() else Path()
    manifest: dict[str, object] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            manifest = {}
    all_paths = (path, *related_paths)
    stats = [candidate.stat() for candidate in all_paths if candidate.exists()]
    modified = max((stat.st_mtime for stat in stats), default=0.0)
    legacy_frame = ""
    frame_match = re.search(r"(?:frame|t)?(\d+)(?:_\d+)?$", path.stem, re.IGNORECASE)
    if frame_match is not None:
        legacy_frame = str(int(frame_match.group(1)))
    legacy_type = "fine_shape" if related_paths else "cell_lumen"
    return StoredOutput(
        path=path,
        name=path.stem if location == "Legacy" and path.is_file() else path.name,
        dataset=str(manifest.get("dataset", "legacy" if location == "Legacy" else "unknown")),
        frame=str(manifest.get("frame", legacy_frame)),
        output_type=str(manifest.get("output_type", legacy_type if location == "Legacy" else "result")),
        config_name=str(manifest.get("config_name", "")),
        size_bytes=sum(directory_size(candidate) for candidate in all_paths),
        modified=modified,
        location=location,
        related_paths=related_paths,
    )


def scan_outputs(settings: QtCore.QSettings | None = None, *, root: Path | None = None) -> list[StoredOutput]:
    records: list[StoredOutput] = []
    managed = (root if root is not None else output_root(settings)) / RESULTS_FOLDER_NAME
    if managed.is_dir():
        for path in managed.iterdir():
            if path.name.startswith("."):
                continue
            try:
                records.append(_stored_output(path, location="Managed"))
            except OSError:
                continue

    legacy = legacy_output_root()
    try:
        same_location = managed.resolve() == legacy.resolve()
    except OSError:
        same_location = False
    if legacy.is_dir() and not same_location:
        legacy_items = [path for path in legacy.iterdir() if not path.name.startswith(".")]
        fine_shape = legacy / "fine_shape"
        legacy_items = [path for path in legacy_items if path != fine_shape]
        fine_shape_items = {
            path.name: path
            for path in fine_shape.iterdir()
            if fine_shape.is_dir() and not path.name.startswith(".")
        } if fine_shape.is_dir() else {}
        for path in legacy_items:
            try:
                related: tuple[Path, ...] = ()
                if path.is_file() and path.suffix.lower() == ".csv":
                    match = fine_shape_items.pop(path.stem, None)
                    if match is not None:
                        related = (match,)
                records.append(
                    _stored_output(path, location="Legacy", related_paths=related)
                )
            except OSError:
                continue
        for path in fine_shape_items.values():
            try:
                records.append(_stored_output(path, location="Legacy"))
            except OSError:
                continue
    records.extend(scan_diagnostic_reports())
    return sorted(records, key=lambda record: record.modified, reverse=True)


def scan_diagnostic_reports() -> list[StoredOutput]:
    """List saved diagnostic reports as ordinary generated files.

    They belong in the same table as everything else the app writes. The
    dataset, frame and config are read out of each report rather than parsed
    from its name, so the row says what the file actually claims.
    """

    from ..diagnostics.diagnostics import diagnostics_root

    root = diagnostics_root()
    if not root.is_dir():
        return []
    records: list[StoredOutput] = []
    for path in sorted(root.glob("*.json")):
        try:
            stat = path.stat()
        except OSError:
            continue
        dataset = "unknown"
        frame = ""
        config_name = ""
        note_count = 0
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        if isinstance(payload, dict):
            dataset = str(payload.get("dataset", {}).get("name", dataset) or dataset)
            frame_number = payload.get("frame", {}).get("number", "")
            frame = "" if frame_number in ("", None, -1) else str(frame_number)
            config_name = str(payload.get("config", {}).get("name", "") or "")
            try:
                note_count = int(payload.get("note_count", 0))
            except (TypeError, ValueError):
                note_count = 0
        label = "diagnostic"
        if note_count:
            label = f"diagnostic · {note_count} label{'s' if note_count != 1 else ''}"
        records.append(
            StoredOutput(
                path=path,
                name=path.stem,
                dataset=dataset,
                frame=frame,
                output_type=label,
                config_name=config_name,
                size_bytes=int(stat.st_size),
                modified=float(stat.st_mtime),
                location="Diagnostics",
            )
        )
    return records


def delete_stored_output(record: StoredOutput) -> None:
    for target in (record.path, *record.related_paths):
        path = Path(target)
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def human_size(size_bytes: int) -> str:
    value = float(max(0, int(size_bytes)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"
