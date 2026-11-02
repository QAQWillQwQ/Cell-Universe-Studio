from __future__ import annotations

from .._locations import RESOURCE_ROOT

import json
import hashlib
import re
import sys
import tempfile
import threading
import traceback
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ..runtime import paths
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .dataset_ground_truth import discover_local_dataset, discover_local_datasets, find_ground_truth_path
from ..runtime.file_dialog_history import choose_directory
from ..ui.native_glass import (
    apply_macos_vibrancy,
    glass_effects_enabled,
    remove_macos_vibrancy,
    set_native_glass_state,
)
from ..ui.ui_activity import ui_activity_monitor
from ..ui.loading_indicators import LoadingIndicator
from ..ui.gallery_card_surface import GradientCardSurface
from ..ui.visual_style import fancy_effects_enabled, visual_style_controller


DATASET_SETTINGS_KEY = "dataset_gallery/items_v1"
LAST_LOCAL_DATASET_KEY = "dataset_gallery/last_local_dataset_directory"
PREVIEW_CACHE_VERSION = 3
SMOOTH_PREVIEW_ROOT = RESOURCE_ROOT / 'cell_background/gallery'
MISSING_DATASET_HINT = "Dataset folder is not connected. Choose your TIFF folder."

DATA_ROOT = paths.data_root()
ZEBRAFISH_ROOT = (
    DATA_ROOT / "Zebrafish Embryo_Biohub - Cell Tracking During Development"
)


@dataclass(frozen=True)
class DatasetRecord:
    dataset_id: str
    title: str
    tiff_directory: str
    geff_path: str = ""
    source_zarr: str = ""
    expected_frames: int = 0
    ground_truth_path: str = ""
    source_root: str = ""

    @property
    def tiff_path(self) -> Path:
        return Path(self.tiff_directory).expanduser()

    @property
    def geff(self) -> Path | None:
        return Path(self.geff_path).expanduser() if self.geff_path else None

    @property
    def zarr(self) -> Path | None:
        return Path(self.source_zarr).expanduser() if self.source_zarr else None

    @property
    def ground_truth(self) -> Path | None:
        return (
            Path(self.ground_truth_path).expanduser()
            if self.ground_truth_path
            else None
        )


@dataclass(frozen=True)
class PreparedDataset:
    record: DatasetRecord
    ground_truth_points_tzyx: np.ndarray | None = None
    ground_truth_node_ids: np.ndarray | None = None
    ground_truth_source: Path | None = None
    tiff_paths: tuple[Path, ...] = ()
    first_volume: np.ndarray | None = None


def default_dataset_records() -> list[DatasetRecord]:
    return [
        DatasetRecord(
            "c_elegans_embryo",
            "C. elegans embryo",
            str(
                DATA_ROOT
                / "In_Use/C.elegans_developing embryo_Fluo-N3DH-CE_Training 1.54G/01"
            ),
        ),
        DatasetRecord(
            "drosophila_embryo",
            "Developing Drosophila Melanogaster embryo",
            str(
                DATA_ROOT / "In_Use/Developing Drosophila Melanogaster embryo 7.08G/02"
            ),
        ),
        DatasetRecord(
            "zebrafish_embryo",
            "zebrafish embryo",
            str(ZEBRAFISH_ROOT / "TIF/train/6bba_0c7fa718"),
            geff_path=str(
                ZEBRAFISH_ROOT
                / "_archive/biohub-cell-tracking-during-development/train/6bba_0c7fa718.geff"
            ),
            source_zarr=str(
                ZEBRAFISH_ROOT
                / "_archive/biohub-cell-tracking-during-development/train/6bba_0c7fa718.zarr"
            ),
            expected_frames=100,
        ),
        DatasetRecord(
            "a549_matrigel",
            "A549 Lung Cancer cells embedded in a Matrigel matrix",
            str(
                DATA_ROOT
                / "In_Use/A549 Lung Cancer cells embedded in a Matrigel matrix/01"
            ),
        ),
    ]


def _natural_key(path: Path) -> tuple[object, ...]:
    return tuple(
        int(token) if token.isdigit() else token.casefold()
        for token in re.split(r"(\d+)", path.name)
        if token
    )


def tiff_files(directory: Path) -> list[Path]:
    path = Path(directory)
    if not path.is_dir():
        return []
    return sorted(
        [
            item
            for item in path.iterdir()
            if item.is_file()
            and not item.name.startswith((".", "._"))
            and item.suffix.casefold() in {".tif", ".tiff"}
        ],
        key=_natural_key,
    )


def dataset_sequence_records(record: DatasetRecord) -> list[DatasetRecord]:
    """Return independent numeric TIFF sequences that belong to one dataset."""
    if record.source_root:
        root = Path(record.source_root).expanduser()
        try:
            discoveries = discover_local_datasets(root)
        except (FileNotFoundError, OSError):
            discoveries = []
        if len(discoveries) > 1:
            sequences: list[DatasetRecord] = []
            name_counts: dict[str, int] = {}
            for discovery in discoveries:
                key = discovery.tiff_directory.name.casefold()
                name_counts[key] = name_counts.get(key, 0) + 1
            for discovery in discoveries:
                relative = discovery.tiff_directory.relative_to(root)
                title = discovery.tiff_directory.name
                if name_counts.get(title.casefold(), 0) > 1 and len(relative.parts) > 1:
                    title = " / ".join(relative.parts[-2:])
                else:
                    title = title.strip()
                canonical = str(discovery.tiff_directory.resolve())
                suffix = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:10]
                sequences.append(
                    replace(
                        record,
                        dataset_id=f"{record.dataset_id}__sequence_{suffix}",
                        title=title or "Dataset",
                        tiff_directory=str(discovery.tiff_directory),
                        geff_path=str(discovery.geff_path or ""),
                        source_zarr="",
                        expected_frames=0,
                        ground_truth_path=str(discovery.ground_truth_path or ""),
                        source_root="",
                    )
                )
            return sequences
    current = record.tiff_path
    root = current.parent if re.fullmatch(r"\d+", current.name) else current
    if not root.is_dir():
        return [record]
    try:
        children = sorted(
            (
                child
                for child in root.iterdir()
                if child.is_dir()
                and re.fullmatch(r"\d+", child.name)
                and tiff_files(child)
            ),
            key=_natural_key,
        )
    except OSError:
        return [record]
    if len(children) < 2:
        return [record]

    sequences: list[DatasetRecord] = []
    for child in children:
        ground_truth = find_ground_truth_path(child, selected_root=root)
        suffix = re.sub(r"[^a-zA-Z0-9]+", "_", child.name).strip("_")
        sequences.append(
            replace(
                record,
                dataset_id=f"{record.dataset_id}__sequence_{suffix}",
                title=child.name,
                tiff_directory=str(child),
                geff_path="",
                source_zarr="",
                expected_frames=0,
                ground_truth_path=str(ground_truth or ""),
            )
        )
    return sequences


def _has_complete_expected_sequence(record: DatasetRecord, files: list[Path]) -> bool:
    if record.expected_frames <= 0:
        return bool(files)
    frame_numbers: set[int] = set()
    for path in files:
        match = re.search(r"(\d+)(?!.*\d)", path.stem)
        if match is not None:
            frame_numbers.add(int(match.group(1)))
    return all(frame in frame_numbers for frame in range(record.expected_frames))


class DatasetRegistry:
    def __init__(self, settings: QtCore.QSettings | None = None) -> None:
        self.settings = settings or QtCore.QSettings(
            "CellGenesisStudio", "CellGenesisStudio"
        )

    def records(self) -> list[DatasetRecord]:
        defaults = {record.dataset_id: record for record in default_dataset_records()}
        saved_text = str(self.settings.value(DATASET_SETTINGS_KEY, "") or "").strip()
        saved: list[DatasetRecord] = []
        if saved_text:
            try:
                parsed: list[DatasetRecord] = []
                remaining = dict(defaults)
                for item in json.loads(saved_text):
                    record = DatasetRecord(**item)
                    default = remaining.get(record.dataset_id)
                    # Extra resources belong to the original sample, not to a
                    # user's replacement folder. Never restore its old Zarr,
                    # GEFF or fixed frame count after a card was remapped.
                    if default is not None and record.tiff_path == default.tiff_path:
                        record = replace(
                            record,
                            geff_path=record.geff_path or default.geff_path,
                            source_zarr=record.source_zarr or default.source_zarr,
                            expected_frames=record.expected_frames
                            or default.expected_frames,
                        )
                    parsed.append(record)
                    remaining.pop(record.dataset_id, None)
                saved = parsed
                defaults = remaining
            except Exception:
                saved = []
        records = saved + list(defaults.values())
        enriched: list[DatasetRecord] = []
        for record in records:
            if record.geff is None and record.ground_truth is None:
                detected_gt = find_ground_truth_path(record.tiff_path)
                if detected_gt is not None:
                    record = replace(record, ground_truth_path=str(detected_gt))
            enriched.append(record)
        records = enriched
        if not saved_text:
            self.save(records)
        return records

    def save(self, records: list[DatasetRecord]) -> None:
        payload = [asdict(record) for record in records]
        self.settings.setValue(
            DATASET_SETTINGS_KEY, json.dumps(payload, ensure_ascii=False)
        )
        self.settings.sync()

    def update_tiff_directory(self, dataset_id: str, directory: Path) -> DatasetRecord:
        selected_root = Path(directory).expanduser()
        discoveries = discover_local_datasets(selected_root)
        records = self.records()
        updated: DatasetRecord | None = None
        for index, record in enumerate(records):
            if record.dataset_id != dataset_id:
                continue
            discovery = discoveries[0]
            grouped = len(discoveries) > 1
            selected = selected_root if grouped else discovery.tiff_directory
            unchanged = not grouped and selected.resolve() == record.tiff_path.resolve()
            geff_path = str(discovery.geff_path or "") if not grouped else ""
            source_zarr = record.source_zarr if unchanged else ""
            ground_truth_path = str(discovery.ground_truth_path or "") if not grouped else ""
            tif_root = next(
                (
                    candidate
                    for candidate in (selected, *selected.parents)
                    if candidate.name.casefold() == "tif"
                ),
                None,
            )
            if not grouped and tif_root is not None and (record.geff_path or record.source_zarr):
                archive = (
                    tif_root.parent
                    / "_archive"
                    / "biohub-cell-tracking-during-development"
                    / "train"
                )
                geff_candidate = archive / f"{selected.name}.geff"
                zarr_candidate = archive / f"{selected.name}.zarr"
                if geff_candidate.is_dir():
                    geff_path = str(geff_candidate)
                if zarr_candidate.is_dir():
                    source_zarr = str(zarr_candidate)
            updated = replace(
                record,
                tiff_directory=str(selected),
                geff_path=geff_path,
                source_zarr=source_zarr,
                ground_truth_path=ground_truth_path,
                source_root=str(selected_root) if grouped else "",
                expected_frames=record.expected_frames if unchanged else 0,
            )
            records[index] = updated
            break
        if updated is None:
            raise KeyError(dataset_id)
        self.save(records)
        return updated

    def add_local_dataset(self, selected_root: Path) -> DatasetRecord:
        discoveries = discover_local_datasets(selected_root)
        discovery = discoveries[0]
        canonical = str(discovery.selected_root.resolve())
        dataset_id = "local_" + hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]
        records = self.records()
        record = DatasetRecord(
            dataset_id=dataset_id,
            title=discovery.title,
            tiff_directory=str(discovery.tiff_directory),
            geff_path=(str(discovery.geff_path) if discovery.geff_path else ""),
            ground_truth_path=(
                str(discovery.ground_truth_path)
                if discovery.ground_truth_path is not None
                else ""
            ),
        )
        for index, existing in enumerate(records):
            if existing.dataset_id == dataset_id:
                records[index] = record
                break
        else:
            records.append(record)
        self.save(records)
        return record

    def add_local_datasets(self, selected_root: Path) -> list[DatasetRecord]:
        selected = Path(selected_root).expanduser().resolve()
        discoveries = discover_local_datasets(selected)
        records = self.records()
        if len(discoveries) > 1:
            canonical = str(selected)
            dataset_id = "local_" + hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]
            record = DatasetRecord(
                dataset_id=dataset_id,
                title=re.sub(r"[_-]+", " ", selected.name).strip() or "Local Dataset",
                tiff_directory=str(selected),
                source_root=str(selected),
            )

            def belongs_to_selected_root(item: DatasetRecord) -> bool:
                if not item.dataset_id.startswith("local_"):
                    return False
                try:
                    path = item.tiff_path.resolve()
                except OSError:
                    return False
                return path == selected or selected in path.parents

            records = [
                item
                for item in records
                if item.dataset_id != dataset_id and not belongs_to_selected_root(item)
            ]
            records.append(record)
            self.save(records)
            return [record]

        result: list[DatasetRecord] = []
        for discovery in discoveries:
            canonical = str(discovery.tiff_directory.resolve())
            dataset_id = "local_" + hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]
            record = DatasetRecord(
                dataset_id=dataset_id,
                title=discovery.title,
                tiff_directory=str(discovery.tiff_directory),
                geff_path=str(discovery.geff_path) if discovery.geff_path else "",
                ground_truth_path=str(discovery.ground_truth_path) if discovery.ground_truth_path else "",
            )
            found = next((index for index, item in enumerate(records) if item.dataset_id == dataset_id), None)
            if found is None:
                records.append(record)
            else:
                records[found] = record
            result.append(record)
        self.save(records)
        return result

    def remove_dataset(self, dataset_id: str) -> None:
        if not dataset_id.startswith("local_"):
            raise ValueError("Built in datasets cannot be removed.")
        self.save([record for record in self.records() if record.dataset_id != dataset_id])

    def move_to_top(self, dataset_id: str) -> None:
        records = self.records()
        selected = next((item for item in records if item.dataset_id == dataset_id), None)
        if selected is None:
            return
        self.save([selected] + [item for item in records if item.dataset_id != dataset_id])


class _PreviewSignals(QtCore.QObject):
    finished = QtCore.pyqtSignal(str, str, str)
    missing = QtCore.pyqtSignal(str, str, str)
    failed = QtCore.pyqtSignal(str, str, str)


class _PreparationSignals(QtCore.QObject):
    progress = QtCore.pyqtSignal(int, int)
    finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(object, str)
    cancelled = QtCore.pyqtSignal(object)


class DatasetPreparationCancelled(Exception):
    """Internal cooperative stop for one Gallery dataset request."""


class DatasetPreparationTask(QtCore.QRunnable):
    """Complete a registered Zarr backed TIFF sequence outside the GUI thread."""

    def __init__(self, record: DatasetRecord) -> None:
        super().__init__()
        self.record = record
        self.signals = _PreparationSignals()
        self._cancel_requested = threading.Event()

    def cancel(self) -> None:
        self._cancel_requested.set()

    def _check_cancelled(self) -> None:
        if self._cancel_requested.is_set():
            raise DatasetPreparationCancelled

    def _report_progress(self, current: int, total: int) -> None:
        self._check_cancelled()
        self.signals.progress.emit(current, total)

    @QtCore.pyqtSlot()
    def run(self) -> None:
        try:
            source = self.record.zarr
            files = tiff_files(self.record.tiff_path)
            self._check_cancelled()
            if self.record.expected_frames and not _has_complete_expected_sequence(
                self.record,
                files,
            ):
                if source is None or not source.is_dir():
                    raise FileNotFoundError(
                        "The complete TIFF sequence and its source Zarr path are unavailable."
                    )
                from .biohub_data import ensure_biohub_tiff_sequence

                ensure_biohub_tiff_sequence(
                    source,
                    self.record.tiff_path,
                    progress=self._report_progress,
                )
                files = tiff_files(self.record.tiff_path)
                self._check_cancelled()
            if not files:
                raise FileNotFoundError(
                    "No TIFF frames are available for this dataset."
                )
            if self.record.expected_frames and not _has_complete_expected_sequence(
                self.record,
                files,
            ):
                raise RuntimeError(
                    f"The TIFF sequence is missing one or more frames from 0 through "
                    f"{self.record.expected_frames - 1}."
                )
            # Directory enumeration, TIFF header checks and the first full frame
            # are the slowest part on an external disk.  Finish them here so a
            # card click never blocks Qt's event loop before feedback can paint.
            from ..editor.initial_state_tool import (
                _compatible_tiff_sequence_paths,
                read_volume,
            )

            first_volume = np.asarray(read_volume(files[0]))
            self._check_cancelled()
            if first_volume.ndim != 3:
                raise ValueError(
                    f"A frame must load as a 3D TIFF stack, but {files[0].name} "
                    f"has shape {first_volume.shape}."
                )
            files = _compatible_tiff_sequence_paths(
                files,
                tuple(first_volume.shape),
                first_volume.dtype,
            )
            self._check_cancelled()
            if not files:
                raise ValueError("No compatible TIFF frames were found in this dataset.")
            geff = self.record.geff
            if geff is not None and not geff.is_dir():
                raise FileNotFoundError(f"Ground truth path is unavailable: {geff}")
            ground_truth_path = self.record.ground_truth
            if ground_truth_path is not None and not ground_truth_path.is_dir():
                raise FileNotFoundError(
                    f"Ground truth path is unavailable: {ground_truth_path}"
                )

            points: np.ndarray | None = None
            node_ids: np.ndarray | None = None
            ground_truth_source: Path | None = None
            if geff is not None:
                from .biohub_data import read_geff_points

                ground_truth = read_geff_points(geff)
                self._check_cancelled()
                points = ground_truth.points_tzyx
                node_ids = ground_truth.node_ids
                ground_truth_source = geff
            elif ground_truth_path is not None:
                from .dataset_ground_truth import read_label_ground_truth

                ground_truth = read_label_ground_truth(
                    ground_truth_path,
                    progress=self._report_progress,
                )
                points = ground_truth.points_tzyx
                node_ids = ground_truth.node_ids
                ground_truth_source = ground_truth.source
            self.signals.finished.emit(
                PreparedDataset(
                    self.record,
                    points,
                    node_ids,
                    ground_truth_source,
                    tuple(files),
                    first_volume,
                )
            )
        except DatasetPreparationCancelled:
            # Do not package or retain any partial arrays after the user stops.
            self.signals.cancelled.emit(self.record)
        except Exception:
            self.signals.failed.emit(self.record, traceback.format_exc())


def _preview_cache_fallback(dataset_id: str) -> Path:
    base = Path(
        QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.CacheLocation)
    )
    return base / "dataset_gallery" / dataset_id / "preview.gif"


def preview_cache_candidates(record: DatasetRecord) -> tuple[Path, ...]:
    local = record.tiff_path / ".cell_genesis_studio" / "gallery" / "preview.gif"
    temporary = (
        Path(tempfile.gettempdir())
        / "cell_genesis_studio_cache"
        / "dataset_gallery"
        / record.dataset_id
        / "preview.gif"
    )
    return local, _preview_cache_fallback(record.dataset_id), temporary


def _preview_metadata_path(preview_path: Path) -> Path:
    return preview_path.with_name(f"{preview_path.name}.json")


def _preview_source_signature(
    record: DatasetRecord, files: list[Path]
) -> dict[str, object]:
    if not files:
        return {
            "directory": str(record.tiff_path.absolute()),
            "count": 0,
            "samples": [],
        }
    sample_indices = sorted(
        {
            0,
            len(files) - 1,
            *(round(index * (len(files) - 1) / 4) for index in range(1, 4)),
        }
    )
    samples = []
    for index in sample_indices:
        path = files[index]
        stat = path.stat()
        samples.append(
            {
                "name": path.name,
                "size": int(stat.st_size),
                "modified_ns": int(stat.st_mtime_ns),
            }
        )
    return {
        "directory": str(record.tiff_path.absolute()),
        "count": len(files),
        "samples": samples,
    }


def _valid_preview_file(path: Path) -> bool:
    try:
        from PIL import Image

        with Image.open(path) as image:
            frame_count = int(getattr(image, "n_frames", 1))
            image.seek(max(0, frame_count - 1))
            image.load()
        return frame_count > 0
    except Exception:
        return False


def existing_preview_path(
    record: DatasetRecord,
    files: list[Path] | None = None,
) -> Path | None:
    source_files = files if files is not None else tiff_files(record.tiff_path)
    if not source_files:
        return None
    bundled = bundled_smooth_preview(record)
    if bundled is not None:
        return bundled
    signature = _preview_source_signature(record, source_files)
    for candidate in preview_cache_candidates(record):
        metadata_path = _preview_metadata_path(candidate)
        if (
            not candidate.is_file()
            or candidate.stat().st_size <= 0
            or not metadata_path.is_file()
        ):
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if (
            metadata.get("version") == PREVIEW_CACHE_VERSION
            and metadata.get("source") == signature
            and _valid_preview_file(candidate)
        ):
            return candidate
    return None


def bundled_smooth_preview(record: DatasetRecord) -> Path | None:
    """Resolve stable built in datasets to prebuilt smooth Gallery animation."""

    normalized = str(record.tiff_path).replace("\\", "/").casefold()
    sequence = record.tiff_path.name.casefold()
    asset = ""
    if "pavak_2026/original_data" in normalized:
        asset = "pavak"
    elif "c.elegans_developing embryo" in normalized:
        asset = "c_elegans"
    elif "simulated_nuclei_hl60" in normalized and sequence in {"01", "02"}:
        asset = f"hl60_{sequence}"
    elif "developing drosophila melanogaster" in normalized and sequence in {"01", "02"}:
        asset = f"drosophila_{sequence}"
    elif "zebrafish embryo_biohub" in normalized:
        asset = "zebrafish"
    elif "a549 lung cancer cells embedded" in normalized and sequence in {"01", "02"}:
        asset = f"a549_{sequence}"
    elif "fluo-c3dl-mda231_training_dataset" in normalized and sequence in {"01", "02"}:
        asset = f"mda231_{sequence}"
    candidate = SMOOTH_PREVIEW_ROOT / f"{asset}.gif"
    return candidate if asset and candidate.is_file() else None


def _viridis_lut():
    import numpy as np

    anchors = np.asarray(
        [
            (68, 1, 84),
            (59, 82, 139),
            (33, 145, 140),
            (94, 201, 98),
            (253, 231, 37),
        ],
        dtype=np.float32,
    )
    positions = np.linspace(0.0, 1.0, len(anchors))
    x = np.linspace(0.0, 1.0, 256)
    return np.column_stack(
        [np.interp(x, positions, anchors[:, channel]) for channel in range(3)]
    ).astype(np.uint8)


def _tiff_projection(path: Path):
    import numpy as np
    import tifffile

    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        shape = tuple(int(value) for value in series.shape)
        if len(shape) == 2:
            return np.asarray(series.asarray())
        if len(shape) != 3:
            raise ValueError(f"Expected a 3D TIFF frame, found {shape} in {path.name}.")
        z_size, y_size, x_size = shape
        xy_step = max(1, int(max(y_size / 420.0, x_size / 680.0)))
        page_count = len(series.pages)
        if page_count == z_size:
            z_step = max(1, z_size // 32)
            projection = None
            for z_index in range(0, z_size, z_step):
                plane = np.asarray(series.pages[z_index].asarray())[
                    ::xy_step, ::xy_step
                ]
                projection = (
                    plane.copy()
                    if projection is None
                    else np.maximum(projection, plane)
                )
            return np.asarray(projection)
        volume = np.asarray(series.asarray())
        return volume[:, ::xy_step, ::xy_step].max(axis=0)


def _projection_image(projection, low: float, high: float):
    import numpy as np
    from PIL import Image

    projection = np.asarray(projection, dtype=np.float32)
    normalized = np.clip((projection - low) * (255.0 / (high - low)), 0, 255).astype(
        np.uint8
    )
    rgb = _viridis_lut()[normalized]
    image = Image.fromarray(rgb, mode="RGB")
    image.thumbnail((640, 360), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (640, 360), (2, 3, 6))
    canvas.paste(image, ((640 - image.width) // 2, (360 - image.height) // 2))
    return canvas


class PreviewGenerationTask(QtCore.QRunnable):
    def __init__(self, record: DatasetRecord) -> None:
        super().__init__()
        self.record = record
        self.request_id = uuid.uuid4().hex
        self.cancelled = False
        self.signals = _PreviewSignals()

    def cancel(self) -> None:
        self.cancelled = True

    @QtCore.pyqtSlot()
    def run(self) -> None:
        try:
            files = tiff_files(self.record.tiff_path)
            if not files:
                self.signals.missing.emit(
                    self.record.dataset_id,
                    self.request_id,
                    MISSING_DATASET_HINT,
                )
                return
            ground_truth = self.record.ground_truth
            if ground_truth is not None and not ground_truth.is_dir():
                self.signals.missing.emit(
                    self.record.dataset_id,
                    self.request_id,
                    "Ground Truth Path Lost, Please Choose",
                )
                return
            geff = self.record.geff
            if geff is not None and not geff.is_dir():
                self.signals.missing.emit(
                    self.record.dataset_id,
                    self.request_id,
                    "Ground Truth Path Lost, Please Choose",
                )
                return
            source = self.record.zarr
            if (
                self.record.expected_frames
                and not _has_complete_expected_sequence(self.record, files)
                and (source is None or not source.is_dir())
            ):
                self.signals.missing.emit(
                    self.record.dataset_id,
                    self.request_id,
                    "Source Path Lost, Please Choose",
                )
                return
            if self.cancelled:
                return
            cached = existing_preview_path(self.record, files)
            if cached is not None:
                self.signals.finished.emit(
                    self.record.dataset_id,
                    self.request_id,
                    str(cached),
                )
                return
            frame_total = min(10, len(files))
            if frame_total == 1:
                selected = [files[0]]
            else:
                selected = [
                    files[round(index * (len(files) - 1) / (frame_total - 1))]
                    for index in range(frame_total)
                ]
            import numpy as np
            from PIL import Image

            projections = []
            for path in selected:
                if self.cancelled:
                    return
                try:
                    projection = np.asarray(_tiff_projection(path), dtype=np.float32)
                except Exception:
                    continue
                if projection.ndim == 2 and projection.size:
                    projections.append(projection)
            if not projections:
                raise ValueError("No readable TIFF frame is available for this preview.")
            finite_parts = [
                projection[np.isfinite(projection)] for projection in projections
            ]
            finite_parts = [part for part in finite_parts if part.size]
            if finite_parts:
                low, high = np.percentile(np.concatenate(finite_parts), (1.0, 99.7))
                if high <= low:
                    high = low + 1.0
            else:
                low, high = 0.0, 1.0
            source_frames = [
                _projection_image(projection, float(low), float(high))
                for projection in projections
            ]
            frames = []
            for index, frame in enumerate(source_frames):
                following = source_frames[(index + 1) % len(source_frames)]
                frames.extend(
                    Image.blend(frame, following, amount / 3.0)
                    for amount in range(3)
                )
            if self.cancelled:
                return
            destination: Path | None = None
            for candidate in preview_cache_candidates(self.record):
                probe = candidate.parent / f".write_test_{uuid.uuid4().hex}"
                try:
                    candidate.parent.mkdir(parents=True, exist_ok=True)
                    probe.write_bytes(b"")
                    destination = candidate
                    break
                except OSError:
                    continue
                finally:
                    probe.unlink(missing_ok=True)
            if destination is None:
                raise OSError("No writable Dataset Gallery preview cache is available.")
            temporary = destination.with_name(
                f".{destination.name}.{uuid.uuid4().hex}.partial"
            )
            try:
                if self.cancelled:
                    return
                frames[0].save(
                    temporary,
                    format="GIF",
                    save_all=True,
                    append_images=frames[1:],
                    duration=50,
                    loop=0,
                    optimize=False,
                )
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            metadata_path = _preview_metadata_path(destination)
            metadata_temporary = metadata_path.with_name(
                f".{metadata_path.name}.{uuid.uuid4().hex}.partial"
            )
            try:
                metadata_temporary.write_text(
                    json.dumps(
                        {
                            "version": PREVIEW_CACHE_VERSION,
                            "source": _preview_source_signature(self.record, files),
                            "selected_frames": [path.name for path in selected],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                metadata_temporary.replace(metadata_path)
            finally:
                metadata_temporary.unlink(missing_ok=True)
            self.signals.finished.emit(
                self.record.dataset_id,
                self.request_id,
                str(destination),
            )
        except Exception:
            self.signals.failed.emit(
                self.record.dataset_id,
                self.request_id,
                traceback.format_exc(),
            )


def _cancel_preview_task(pool: QtCore.QThreadPool, task: PreviewGenerationTask) -> bool:
    """Cancel a preview without racing Qt's QRunnable auto deletion.

    QThreadPool auto-deletes a QRunnable as soon as ``run`` returns. The GUI
    thread can therefore still hold the Python wrapper while its C++ object is
    already gone, or the object can disappear between ``cancel`` and
    ``tryTake``. Both states simply mean there is no queued work left to take.
    """

    try:
        task.cancel()
    except RuntimeError:
        return False
    try:
        return bool(pool.tryTake(task))
    except RuntimeError:
        return False


class NativeGlassDatasetCard(QtWidgets.QFrame):
    """A surface whose native glass exists only while it is in the viewport."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._glass_requested = False
        self._glass_viewport_requested = False
        self._glass_result = 0
        self._glass_attempts = 0
        self._glass_pending = False
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        self.setAutoFillBackground(False)
        visual_style_controller().styleChanged.connect(self._visual_style_changed)

    @QtCore.pyqtSlot(str)
    def _visual_style_changed(self, _style) -> None:
        self.set_native_glass_active(self._glass_viewport_requested)
        self.update()

    def set_native_glass_active(self, active: bool) -> None:
        self._glass_viewport_requested = bool(active)
        active = bool(active) and fancy_effects_enabled()
        if active == self._glass_requested:
            if not active and self._glass_result == 0 and not self._glass_pending:
                return
            if active and (
                self._glass_result in (1, 2)
                or self._glass_pending
                or self._glass_attempts >= 2
            ):
                return
        self._glass_requested = active
        if not active:
            if self._glass_result in (1, 2):
                remove_macos_vibrancy(self)
            self._glass_result = 0
            self._glass_attempts = 0
            self._glass_pending = False
            set_native_glass_state(self, 0)
            return
        if self._glass_result in (1, 2) or self._glass_pending:
            return
        self._glass_pending = True
        QtCore.QTimer.singleShot(0, self._install_native_glass)

    def _install_native_glass(self) -> None:
        self._glass_pending = False
        if (not fancy_effects_enabled() or not self._glass_requested
                or not self.isVisible() or self._glass_result in (1, 2)):
            return
        if self._glass_attempts >= 2:
            return
        self._glass_attempts += 1
        radius, red, green, blue, alpha = self._native_glass_appearance()
        self._glass_result = apply_macos_vibrancy(
            self,
            corner_radius=radius,
            tint_red=red,
            tint_green=green,
            tint_blue=blue,
            tint_alpha=alpha,
        )
        set_native_glass_state(self, self._glass_result)
        if self._glass_result == 0 and self._glass_attempts < 2:
            self._glass_pending = True
            QtCore.QTimer.singleShot(120, self._install_native_glass)

    def _native_glass_appearance(self) -> tuple[float, float, float, float, float]:
        return 12.0, 0.18, 0.08, 0.30, 0.08


class DatasetGlassTitle(NativeGlassDatasetCard):
    """Native Liquid Glass title capsule used above Gallery imagery."""

    def __init__(self, text: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("DatasetGlassTitle")
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(11, 6, 11, 6)
        self.label = QtWidgets.QLabel(text, self)
        self.label.setObjectName("DatasetCardTitle")
        self.label.setWordWrap(True)
        self.label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        layout.addWidget(self.label)
        self._backdrop_widget: QtWidgets.QLabel | None = None
        self._frosted_cache_key: tuple[object, ...] | None = None
        self._frosted_cache: QtGui.QPixmap | None = None

    @QtCore.pyqtSlot(str)
    def _visual_style_changed(self, style) -> None:
        self._frosted_cache_key = None
        self._frosted_cache = None
        super()._visual_style_changed(style)
        # Minimal and Fancy use different type sizes. The card itself need
        # not resize during a hot switch, so refresh this fixed-height label.
        self.setFixedHeight(max(46, self.heightForWidth(self.width())))

    def setText(self, text: str) -> None:
        self.label.setText(text)

    def text(self) -> str:
        return self.label.text()

    def heightForWidth(self, width: int) -> int:
        return self.label.heightForWidth(max(1, width - 22)) + 12

    def bind_backdrop(self, widget: QtWidgets.QLabel) -> None:
        """Use the live GIF directly below this capsule as its glass source."""

        self._backdrop_widget = widget
        self.refresh_backdrop()

    def refresh_backdrop(self, *_args) -> None:
        if not fancy_effects_enabled() or bool(self.property("nativeGlassActive")):
            return
        self._frosted_cache_key = None
        self._frosted_cache = None
        self.update()

    def _source_pixmap(self) -> tuple[QtGui.QPixmap | None, int]:
        source = self._backdrop_widget
        if source is None:
            return None, -1
        movie = source.movie()
        if movie is not None:
            return movie.currentPixmap(), movie.currentFrameNumber()
        pixmap = source.pixmap()
        return pixmap, 0

    @staticmethod
    def _blur_pixmap(pixmap: QtGui.QPixmap, radius: float) -> QtGui.QPixmap:
        # Downsample then smoothly expand the small title crop. It gives a
        # stable frosted blur per GIF frame without allocating a graphics scene
        # or attaching effects that can leak resources during rapid scrolling.
        divisor = max(3, int(round(radius / 2.2)))
        reduced = pixmap.scaled(
            max(1, pixmap.width() // divisor),
            max(1, pixmap.height() // divisor),
            QtCore.Qt.IgnoreAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        return reduced.scaled(
            pixmap.size(),
            QtCore.Qt.IgnoreAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )

    def _frosted_backdrop(self) -> QtGui.QPixmap | None:
        source = self._backdrop_widget
        source_pixmap, frame = self._source_pixmap()
        if source is None or source_pixmap is None or source_pixmap.isNull():
            return None
        # PyQt's QWidget.mapTo(sibling) overload can crash for native child
        # views. Global positions are stable for the separate GIF/glass views.
        source_top_left = (
            self.mapToGlobal(QtCore.QPoint(0, 0))
            - source.mapToGlobal(QtCore.QPoint(0, 0))
        )
        key = (
            frame,
            self.width(),
            self.height(),
            source.width(),
            source.height(),
            source_pixmap.cacheKey(),
            source_top_left.x(),
            source_top_left.y(),
        )
        if key == self._frosted_cache_key and self._frosted_cache is not None:
            return self._frosted_cache

        padding = 18
        expanded_size = QtCore.QSize(
            max(1, self.width() + padding * 2),
            max(1, self.height() + padding * 2),
        )
        sample = QtGui.QPixmap(expanded_size)
        sample.fill(QtGui.QColor(3, 5, 9, 255))
        painter = QtGui.QPainter(sample)
        pixmap_left = (source.width() - source_pixmap.width()) // 2
        pixmap_top = (source.height() - source_pixmap.height()) // 2
        # A small optical enlargement makes structures under the capsule bend
        # instead of only looking like a transparent dark overlay.
        sample_in_source = QtCore.QRectF(
            source_top_left.x() - padding - pixmap_left,
            source_top_left.y() - padding - pixmap_top,
            expanded_size.width(),
            expanded_size.height(),
        )
        optical_scale = 1.045
        source_center = sample_in_source.center()
        refracted_source = QtCore.QRectF(
            0.0,
            0.0,
            sample_in_source.width() / optical_scale,
            sample_in_source.height() / optical_scale,
        )
        refracted_source.moveCenter(source_center)
        painter.drawPixmap(QtCore.QRectF(sample.rect()), source_pixmap, refracted_source)
        painter.end()
        blurred = self._blur_pixmap(sample, 13.0)
        result = blurred.copy(
            padding,
            padding,
            max(1, self.width()),
            max(1, self.height()),
        )
        self._frosted_cache_key = key
        self._frosted_cache = result
        return result

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = QtCore.QRectF(self.rect()).adjusted(0.6, 0.6, -0.6, -0.6)
        path = QtGui.QPainterPath()
        path.addRoundedRect(rect, 9.0, 9.0)
        if not fancy_effects_enabled():
            painter.fillPath(path, self.palette().color(QtGui.QPalette.Window))
            painter.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.Mid), 1.0))
            painter.drawPath(path)
            painter.end()
            return
        painter.setClipPath(path)
        backdrop = (
            self._frosted_backdrop()
            if glass_effects_enabled() and not bool(self.property("nativeGlassActive"))
            else None
        )
        if backdrop is not None:
            painter.setOpacity(0.92)
            painter.drawPixmap(self.rect(), backdrop)
            painter.setOpacity(1.0)
        gradient = QtGui.QLinearGradient(rect.topLeft(), rect.bottomRight())
        if glass_effects_enabled():
            gradient.setColorAt(0.0, QtGui.QColor(58, 67, 84, 118))
            gradient.setColorAt(0.48, QtGui.QColor(18, 24, 35, 88))
            gradient.setColorAt(1.0, QtGui.QColor(52, 38, 73, 108))
        else:
            gradient.setColorAt(0.0, QtGui.QColor(35, 41, 52, 235))
            gradient.setColorAt(1.0, QtGui.QColor(20, 24, 32, 235))
        painter.fillPath(path, gradient)
        painter.setClipping(False)
        painter.setPen(QtGui.QPen(QtGui.QColor(239, 245, 255, 142), 1.15))
        painter.drawPath(path)
        painter.end()

    def _native_glass_appearance(self) -> tuple[float, float, float, float, float]:
        # Match the bottom playback bar, which already has the intended thick
        # clear glass appearance in this application.
        return 11.0, 0.08, 0.12, 0.22, 0.08


class DatasetCard(GradientCardSurface):
    activated = QtCore.pyqtSignal(object)
    synchronizedRequested = QtCore.pyqtSignal(object, int)
    choosePathRequested = QtCore.pyqtSignal(str)

    def __init__(
        self, record: DatasetRecord, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.record = record
        self.movie: QtGui.QMovie | None = None
        self.path_available: bool | None = None
        self.setObjectName("DatasetCard")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setMinimumSize(420, 270)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )

        layout = QtWidgets.QVBoxLayout(self)
        margin = self.CONTENT_MARGIN
        layout.setContentsMargins(margin, margin, margin, margin)
        self.preview_host = QtWidgets.QFrame(self)
        self.preview_host.setObjectName("DatasetPreviewHost")
        if sys.platform == "darwin":
            self.preview_host.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        self.preview_stack = QtWidgets.QStackedLayout(self.preview_host)
        self.preview_stack.setContentsMargins(0, 0, 0, 0)

        self.preview_label = QtWidgets.QLabel(
            "Preview will be generated in the background"
        )
        self.preview_label.setObjectName("DatasetPreview")
        if sys.platform == "darwin":
            self.preview_label.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        self.preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_label.setWordWrap(True)
        self.preview_stack.addWidget(self.preview_label)
        self.preview_loading = LoadingIndicator(self.preview_label, compact=True)
        self.preview_loading.setMaximumWidth(220)
        loading_layout = QtWidgets.QVBoxLayout(self.preview_label)
        loading_layout.addStretch(1)
        loading_layout.addWidget(self.preview_loading, 0, QtCore.Qt.AlignCenter)
        loading_layout.addStretch(1)
        self._preview_pending = False
        self._preview_animation_enabled = True
        self._preview_loading_timer = QtCore.QTimer(self)
        self._preview_loading_timer.setSingleShot(True)
        self._preview_loading_timer.setInterval(120)
        self._preview_loading_timer.timeout.connect(self._show_preview_loading)

        self.lost_widget = QtWidgets.QWidget()
        lost_layout = QtWidgets.QVBoxLayout(self.lost_widget)
        lost_layout.setContentsMargins(30, 30, 30, 30)
        lost_layout.addStretch(1)
        self.lost_label = QtWidgets.QLabel(MISSING_DATASET_HINT)
        self.lost_label.setObjectName("DatasetPathLost")
        self.lost_label.setAlignment(QtCore.Qt.AlignCenter)
        self.lost_label.setWordWrap(True)
        self.choose_button = QtWidgets.QPushButton("Choose Folder")
        self.choose_button.setObjectName("DatasetChoosePath")
        self.choose_button.clicked.connect(
            lambda: self.choosePathRequested.emit(self.record.dataset_id)
        )
        lost_layout.addWidget(self.lost_label)
        lost_layout.addWidget(self.choose_button, 0, QtCore.Qt.AlignHCenter)
        lost_layout.addStretch(1)
        self.preview_stack.addWidget(self.lost_widget)
        layout.addWidget(self.preview_host, 1)

        self.display_title = " ".join(self.record.title.split())
        self.title_label = DatasetGlassTitle(self.display_title, self.preview_host)
        self.title_label.bind_backdrop(self.preview_label)
        title_shadow = QtWidgets.QGraphicsDropShadowEffect(self.title_label)
        title_shadow.setBlurRadius(16)
        title_shadow.setOffset(0, 2)
        title_shadow.setColor(QtGui.QColor(0, 0, 0, 135))
        if sys.platform != "darwin":
            self.title_label.setGraphicsEffect(title_shadow)
        self.set_checking()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        metrics = self.title_label.fontMetrics()
        natural_width = (
            max(
                (
                    metrics.horizontalAdvance(line)
                    for line in self.display_title.splitlines()
                ),
                default=180,
            )
            + 56
        )
        width = min(max(180, natural_width), max(180, self.preview_host.width() - 28))
        self.title_label.setFixedWidth(width)
        self.title_label.setFixedHeight(max(46, self.title_label.heightForWidth(width)))
        self.title_label.move(12, 12)
        self.title_label.raise_()
        self._update_movie_size()

    def _update_movie_size(self) -> None:
        if self.movie is None:
            return
        available = self.preview_label.size()
        if available.width() <= 0 or available.height() <= 0:
            return
        source = QtCore.QSize(640, 360)
        source.scale(available, QtCore.Qt.KeepAspectRatio)
        self.movie.setScaledSize(source)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton and self.path_available:
            self.activated.emit(self.record)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:
        menu = QtWidgets.QMenu(self)
        change_folder = menu.addAction("Change dataset folder...")
        menu.addSeparator()
        pin = menu.addAction("Place at top")
        remove = menu.addAction("Delete local dataset card")
        remove.setEnabled(self.record.dataset_id.startswith("local_"))
        menu.addSeparator()
        synchronized = {
            menu.addAction(f"Open in {count} synchronized views"): count
            for count in (2, 4)
        }
        for entry in synchronized:
            entry.setEnabled(self.path_available is not False)
        action = menu.exec_(event.globalPos())
        if action is change_folder:
            self.choosePathRequested.emit(self.record.dataset_id)
        elif action in synchronized:
            self.synchronizedRequested.emit(self.record, synchronized[action])
        elif action is pin:
            page = self.window().findChild(DatasetGalleryPage)
            if page is not None:
                page.pin_dataset(self.record.dataset_id)
        elif action is remove:
            page = self.window().findChild(DatasetGalleryPage)
            if page is not None:
                page.remove_dataset(self.record.dataset_id)

    def refresh_path_state(self) -> None:
        if tiff_files(self.record.tiff_path):
            self.set_path_available()
        else:
            self.set_path_missing()

    def set_checking(self) -> None:
        self.path_available = None
        self.preview_stack.setCurrentWidget(self.preview_label)
        self.title_label.setVisible(True)
        self.preview_label.setText("")
        self._set_preview_loading(True, "Checking local dataset…")
        self.preview_host.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, False)
        self.setCursor(QtCore.Qt.ArrowCursor)
        self.title_label.raise_()

    def set_path_available(self) -> None:
        self.path_available = True
        self.preview_stack.setCurrentWidget(self.preview_label)
        self.title_label.setVisible(True)
        self.preview_host.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.title_label.raise_()

    def set_path_missing(self, reason: str = MISSING_DATASET_HINT) -> None:
        self._set_preview_loading(False)
        self.path_available = False
        self.lost_label.setText(reason)
        self.preview_stack.setCurrentWidget(self.lost_widget)
        self.title_label.setVisible(True)
        self.preview_host.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, False)
        self.setCursor(QtCore.Qt.ArrowCursor)
        self.title_label.raise_()

    def clear_preview(self) -> None:
        if self.movie is not None:
            self.movie.stop()
            self.movie.deleteLater()
            self.movie = None
        self.preview_label.clear()

    def update_record(self, record: DatasetRecord) -> None:
        self.record = record
        self.display_title = " ".join(record.title.split())
        self.title_label.setText(self.display_title)
        self.clear_preview()
        self.set_checking()

    def set_generating(self) -> None:
        self.set_path_available()
        if self.movie is None:
            self.preview_label.setText("")
            self._set_preview_loading(True, "Generating preview…")

    def set_preview(self, path: Path, *, start: bool) -> None:
        self._set_preview_loading(False)
        if self.movie is not None:
            self.movie.stop()
            self.movie.deleteLater()
        self.movie = QtGui.QMovie(str(path), b"gif", self)
        self.movie.setCacheMode(QtGui.QMovie.CacheNone)
        self.preview_label.setMovie(self.movie)
        self.movie.frameChanged.connect(self.title_label.refresh_backdrop)
        self.preview_label.setText("")
        self.set_path_available()
        self._update_movie_size()
        if start:
            self.movie.start()
        else:
            self.movie.jumpToFrame(0)
        self.title_label.raise_()

    def set_preview_error(self) -> None:
        self._set_preview_loading(False)
        if self.preview_stack.currentWidget() is self.preview_label:
            self.preview_label.setText("Preview unavailable\nClick to open the dataset")

    def set_animation_running(self, running: bool) -> None:
        self.setMotionEnabled(running)
        self._preview_animation_enabled = bool(running)
        if self._preview_pending:
            self._set_preview_loading(True)
        if self.movie is None:
            return
        if running:
            if self.movie.state() == QtGui.QMovie.Paused:
                self.movie.setPaused(False)
            elif self.movie.state() == QtGui.QMovie.NotRunning:
                self.movie.start()
        elif self.movie.state() == QtGui.QMovie.Running:
            self.movie.setPaused(True)

    def _set_preview_loading(self, active, text=""):
        self._preview_pending = bool(active)
        self._preview_loading_timer.stop()
        self.preview_loading.setBusy(False)
        if text:
            self.preview_loading.setLabelText(text)
            self.preview_label.setAccessibleName(text)
        if active and self._preview_animation_enabled:
            self._preview_loading_timer.start()

    def _show_preview_loading(self):
        if self._preview_pending and self._preview_animation_enabled:
            self.preview_loading.setRange(0, 0)
            self.preview_loading.setBusy(True)


class DatasetGroupCard(GradientCardSurface):
    """Gallery card that previews several independent sequences side by side."""

    activated = QtCore.pyqtSignal(object)
    synchronizedRequested = QtCore.pyqtSignal(object, int)
    choosePathRequested = QtCore.pyqtSignal(str)

    def __init__(
        self,
        record: DatasetRecord,
        sequences: list[DatasetRecord],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.record = record
        self.sequences = sequences
        self.preview_sequences = sequences[:1] if record.source_root else sequences
        self.movies: dict[str, QtGui.QMovie] = {}
        self.preview_labels: dict[str, QtWidgets.QLabel] = {}
        self.preview_loading = {}
        self._preview_pending = set()
        self._preview_animation_enabled = True
        self.setObjectName("DatasetCard")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setMinimumSize(420, 270)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        layout = QtWidgets.QVBoxLayout(self)
        margin = self.CONTENT_MARGIN
        layout.setContentsMargins(margin, margin, margin, margin)
        host = QtWidgets.QFrame()
        host.setObjectName("DatasetPreviewHost")
        if sys.platform == "darwin":
            host.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        preview_layout = QtWidgets.QHBoxLayout(host)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(6)
        for sequence in self.preview_sequences:
            tile = QtWidgets.QFrame()
            tile.setObjectName("DatasetSequencePreview")
            tile_layout = QtWidgets.QVBoxLayout(tile)
            tile_layout.setContentsMargins(0, 0, 0, 0)
            tile_layout.setSpacing(0)
            label = QtWidgets.QLabel("Checking local dataset…")
            label.setObjectName("DatasetPreview")
            if sys.platform == "darwin":
                label.setAttribute(QtCore.Qt.WA_NativeWindow, True)
            label.setAlignment(QtCore.Qt.AlignCenter)
            badge = QtWidgets.QLabel(sequence.title, tile)
            badge.setObjectName("DatasetSequenceBadge")
            badge.setAlignment(QtCore.Qt.AlignCenter)
            tile_layout.addWidget(label, 1)
            tile_layout.addWidget(badge, 0)
            preview_layout.addWidget(tile, 1)
            self.preview_labels[sequence.dataset_id] = label
            indicator = LoadingIndicator(label, compact=True)
            indicator.setMaximumWidth(220)
            indicator.setLabelText("Checking local dataset…")
            label.setText("")
            label.setAccessibleName("Checking local dataset…")
            busy_layout = QtWidgets.QVBoxLayout(label)
            busy_layout.addStretch(1)
            busy_layout.addWidget(indicator, 0, QtCore.Qt.AlignCenter)
            busy_layout.addStretch(1)
            self.preview_loading[sequence.dataset_id] = indicator
        self._preview_loading_timer = QtCore.QTimer(self)
        self._preview_loading_timer.setSingleShot(True)
        self._preview_loading_timer.setInterval(120)
        self._preview_loading_timer.timeout.connect(self._show_preview_loading)
        for sequence in self.preview_sequences:
            self._preview_pending.add(sequence.dataset_id)
        if self._preview_pending:
            self._preview_loading_timer.start()
        layout.addWidget(host, 1)
        self.title_label = DatasetGlassTitle(" ".join(record.title.split()), host)
        if self.preview_sequences:
            self.title_label.bind_backdrop(
                self.preview_labels[self.preview_sequences[0].dataset_id]
            )
        self.title_label.adjustSize()
        self.title_label.move(12, 12)
        self.title_label.raise_()
        host.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.choose_button = QtWidgets.QPushButton("Change dataset folder...")
        self.choose_button.setToolTip("Reconnect this card after moving or copying its TIFF folders.")
        self.choose_button.clicked.connect(lambda: self.choosePathRequested.emit(self.record.dataset_id))
        layout.addWidget(self.choose_button, 0, QtCore.Qt.AlignRight)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        host_width = self.title_label.parentWidget().width()
        width = min(380, max(180, host_width - 28), self.title_label.sizeHint().width() + 24)
        self.title_label.setFixedSize(width, max(46, self.title_label.heightForWidth(width)))
        for dataset_id, movie in self.movies.items():
            label = self.preview_labels[dataset_id]
            size = QtCore.QSize(640, 360)
            size.scale(label.size(), QtCore.Qt.KeepAspectRatio)
            movie.setScaledSize(size)
        self.title_label.raise_()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.activated.emit(self.record)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:
        menu = QtWidgets.QMenu(self)
        change_folder = menu.addAction("Change dataset folder...")
        menu.addSeparator()
        pin = menu.addAction("Place at top")
        remove = menu.addAction("Delete local dataset card")
        remove.setEnabled(self.record.dataset_id.startswith("local_"))
        menu.addSeparator()
        synchronized = {
            menu.addAction(f"Open in {count} synchronized views"): count
            for count in (2, 4)
        }
        action = menu.exec_(event.globalPos())
        if action is change_folder:
            self.choosePathRequested.emit(self.record.dataset_id)
            return
        if action in synchronized:
            self.synchronizedRequested.emit(self.record, synchronized[action])
            return
        page = self.window().findChild(DatasetGalleryPage)
        if page is not None and action is pin:
            page.pin_dataset(self.record.dataset_id)
        elif page is not None and action is remove:
            page.remove_dataset(self.record.dataset_id)

    def set_generating(self, sequence: DatasetRecord) -> None:
        self.preview_labels[sequence.dataset_id].setText("")
        self._set_preview_loading(sequence, True, "Generating preview…")

    def set_preview(self, sequence: DatasetRecord, path: Path, *, start: bool) -> None:
        self._set_preview_loading(sequence, False)
        old = self.movies.pop(sequence.dataset_id, None)
        if old is not None:
            old.stop()
            old.deleteLater()
        label = self.preview_labels[sequence.dataset_id]
        movie = QtGui.QMovie(str(path), b"gif", self)
        movie.setCacheMode(QtGui.QMovie.CacheNone)
        label.setMovie(movie)
        movie.frameChanged.connect(self.title_label.refresh_backdrop)
        self.movies[sequence.dataset_id] = movie
        self.resizeEvent(QtGui.QResizeEvent(self.size(), self.size()))
        if start:
            movie.start()
        else:
            movie.jumpToFrame(0)
        self.title_label.raise_()

    def clear_preview(self, sequence: DatasetRecord) -> None:
        movie = self.movies.pop(sequence.dataset_id, None)
        if movie is not None:
            movie.stop()
            movie.deleteLater()
        self.preview_labels[sequence.dataset_id].clear()

    def set_missing(self, sequence: DatasetRecord, reason: str) -> None:
        self._set_preview_loading(sequence, False)
        self.preview_labels[sequence.dataset_id].setText(reason)
        self.title_label.raise_()

    def set_error(self, sequence: DatasetRecord) -> None:
        self._set_preview_loading(sequence, False)
        self.preview_labels[sequence.dataset_id].setText("Preview unavailable")
        self.title_label.raise_()

    def set_animation_running(self, running: bool) -> None:
        self.setMotionEnabled(running)
        self._preview_animation_enabled = bool(running)
        self._preview_loading_timer.stop()
        for indicator in self.preview_loading.values():
            indicator.setBusy(False)
        if running and self._preview_pending:
            self._preview_loading_timer.start()
        for movie in self.movies.values():
            if running:
                if movie.state() == QtGui.QMovie.Paused:
                    movie.setPaused(False)
                elif movie.state() == QtGui.QMovie.NotRunning:
                    movie.start()
            elif movie.state() == QtGui.QMovie.Running:
                movie.setPaused(True)

    def _set_preview_loading(self, sequence, active, text=""):
        key = sequence.dataset_id
        indicator = self.preview_loading[key]
        if text:
            indicator.setLabelText(text)
            self.preview_labels[key].setAccessibleName(text)
        if active:
            self._preview_pending.add(key)
            if self._preview_animation_enabled:
                self._preview_loading_timer.start()
        else:
            self._preview_pending.discard(key)
            indicator.setBusy(False)
            if not self._preview_pending:
                self._preview_loading_timer.stop()

    def _show_preview_loading(self):
        if self._preview_animation_enabled:
            for key in self._preview_pending:
                self.preview_loading[key].setRange(0, 0)
                self.preview_loading[key].setBusy(True)


class CreateDatasetCard(QtWidgets.QFrame):
    activated = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CreateDatasetCard")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setMinimumSize(420, 270)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Expanding,
        )
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.addStretch(1)
        plus = QtWidgets.QLabel("+")
        plus.setObjectName("CreateDatasetPlus")
        plus.setAlignment(QtCore.Qt.AlignCenter)
        plus.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        label = QtWidgets.QLabel("Create New Local Dataset")
        label.setObjectName("CreateDatasetTitle")
        label.setAlignment(QtCore.Qt.AlignCenter)
        label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        hint = QtWidgets.QLabel(
            "Choose your existing TIFF folder. This creates a saved shortcut, not a copy of your image data."
        )
        hint.setObjectName("CreateDatasetHint")
        hint.setAlignment(QtCore.Qt.AlignCenter)
        hint.setWordWrap(True)
        hint.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        layout.addWidget(plus, 0, QtCore.Qt.AlignHCenter)
        layout.addSpacing(6)
        layout.addWidget(label)
        layout.addSpacing(7)
        layout.addWidget(hint)
        layout.addStretch(1)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.activated.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class DatasetGalleryPage(QtWidgets.QScrollArea):
    scrollingChanged = QtCore.pyqtSignal(bool)
    datasetRequested = QtCore.pyqtSignal(object)
    synchronizedDatasetRequested = QtCore.pyqtSignal(object, int)

    def __init__(self, settings=None, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("DatasetGalleryPage")
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.registry = DatasetRegistry(settings)
        self.cards: dict[str, DatasetCard | DatasetGroupCard] = {}
        self._preview_targets: dict[str, tuple[object, DatasetRecord]] = {}
        self._preview_jobs: dict[str, PreviewGenerationTask] = {}
        self._missing_preview_ids: set[str] = set()
        self._directory_availability: dict[str, bool] = {}
        self._storage_rebuild_scheduled = False
        self._pending_dataset_requests: set[str] = set()
        self._preview_pool = QtCore.QThreadPool(self)
        self._preview_pool.setMaxThreadCount(1)
        self._animations_running = False
        self._scroll_active = False
        self._scroll_idle_timer = QtCore.QTimer(self)
        self._scroll_idle_timer.setSingleShot(True)
        self._scroll_idle_timer.setInterval(140)
        self._scroll_idle_timer.timeout.connect(self._finish_scroll)
        self._detail_content: QtWidgets.QWidget | None = None
        self._path_watch_timer = QtCore.QTimer(self)
        self._path_watch_timer.setInterval(1000)
        self._path_watch_timer.timeout.connect(self._refresh_mounted_dataset_paths)
        self._glass_refresh_timer = QtCore.QTimer(self)
        self._glass_refresh_timer.setSingleShot(True)
        self._glass_refresh_timer.setInterval(70)
        self._glass_refresh_timer.timeout.connect(self._refresh_visible_card_glass)
        self.verticalScrollBar().valueChanged.connect(self._scroll_changed)
        self.viewport().installEventFilter(self)
        self._build_ui()
        self._activity_monitor = ui_activity_monitor()
        self._activity_monitor.activityChanged.connect(self._sync_activity)

    def eventFilter(self, watched, event):
        if watched is self.viewport() and event.type() in (
            QtCore.QEvent.Resize,
            QtCore.QEvent.Show,
        ):
            self._schedule_card_glass_refresh()
        return super().eventFilter(watched, event)

    def _glass_cards(self, root=None) -> list[NativeGlassDatasetCard | GradientCardSurface]:
        root = root or self.widget()
        if root is None:
            return []
        return [*root.findChildren(NativeGlassDatasetCard), *root.findChildren(GradientCardSurface)]

    def _scroll_changed(self, *_args) -> None:
        # Pause once per scrolling burst, not on every trackpad event. QMovie
        # decoding and translucent background composition share the GUI thread.
        if not self._scroll_active:
            self._scroll_active = True
            self._pause_card_animations()
            self.scrollingChanged.emit(True)
        self._scroll_idle_timer.start()

    def _finish_scroll(self) -> None:
        self._scroll_idle_timer.stop()
        self._scroll_active = False
        self.scrollingChanged.emit(False)
        self._refresh_visible_card_glass()

    def _schedule_card_glass_refresh(self, *_args) -> None:
        self._glass_refresh_timer.start()

    def _refresh_visible_card_glass(self) -> None:
        if self._scroll_active:
            return
        viewport = self.viewport().rect().adjusted(0, -48, 0, 48)
        for card in self._glass_cards():
            top_left = card.mapTo(self.viewport(), QtCore.QPoint(0, 0))
            card_rect = QtCore.QRect(top_left, card.size())
            visible = self.isVisible() and card_rect.intersects(viewport)
            card.set_native_glass_active(visible)
            if hasattr(card, "set_animation_running"):
                card.set_animation_running(self._animations_running and visible)

    def _disable_card_glass(self, root=None) -> None:
        for card in self._glass_cards(root):
            card.set_native_glass_active(False)

    def _pause_card_animations(self, root=None) -> None:
        roots = [root] if root is not None else [self.widget(), self.gallery_content]
        seen: set[int] = set()
        for content in roots:
            for card in self._glass_cards(content):
                if id(card) not in seen and hasattr(card, "set_animation_running"):
                    card.set_animation_running(False)
                    seen.add(id(card))

    @QtCore.pyqtSlot(bool)
    def _sync_activity(self, *_args) -> None:
        running = self.isVisible() and self._activity_monitor.active
        self._animations_running = running
        if running:
            self._path_watch_timer.start()
            QtCore.QTimer.singleShot(0, self._refresh_mounted_dataset_paths)
            QtCore.QTimer.singleShot(0, self.start_missing_previews)
            if self._storage_rebuild_scheduled:
                QtCore.QTimer.singleShot(0, self._rebuild_after_storage_return)
            self._refresh_visible_card_glass()
        else:
            self._path_watch_timer.stop()
            self._scroll_idle_timer.stop()
            if self._scroll_active:
                self._scroll_active = False
                self.scrollingChanged.emit(False)
            self._glass_refresh_timer.stop()
            self._pause_card_animations()
            # Only decorative previews are cancelled. Dataset preparation after
            # an explicit Open request is owned by the main window, not this pool.
            for dataset_id in list(self._preview_jobs):
                if dataset_id not in self._pending_dataset_requests:
                    self._cancel_preview_job(dataset_id)

    def _new_content(self, title_text: str) -> tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
        content = QtWidgets.QWidget()
        content.setObjectName("DatasetGalleryContents")
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(34, 26, 34, 34)
        layout.setSpacing(22)
        title = QtWidgets.QLabel(title_text)
        title.setObjectName("DatasetGalleryTitle")
        title_shadow = QtWidgets.QGraphicsDropShadowEffect(title)
        title_shadow.setBlurRadius(16.0)
        title_shadow.setOffset(0.0, 2.0)
        title_shadow.setColor(QtGui.QColor(0, 0, 0, 205))
        title.setGraphicsEffect(title_shadow)
        layout.addWidget(title)
        return content, layout

    def _build_ui(self) -> None:
        self.gallery_content, layout = self._new_content("Dataset Gallery")
        self.setup_hint = QtWidgets.QLabel(
            "First time here? Choose a TIFF folder on a sample card, or use Create New Local Dataset below. "
            "Studio remembers your folders on this computer. Image datasets are not included with the app."
        )
        self.setup_hint.setObjectName("DatasetGallerySetupHint")
        self.setup_hint.setWordWrap(True)
        layout.addWidget(self.setup_hint)
        self.grid = QtWidgets.QGridLayout()
        self.grid.setHorizontalSpacing(20)
        self.grid.setVerticalSpacing(20)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, 1)
        for record in self.registry.records():
            self._add_dataset_card(record)
        self.create_card = CreateDatasetCard()
        self.create_card.activated.connect(self.create_local_dataset)
        self._position_create_card()
        layout.addLayout(self.grid, 1)
        self.setWidget(self.gallery_content)

    def _add_dataset_card(self, record: DatasetRecord):
        sequences = dataset_sequence_records(record)
        if len(sequences) > 1:
            card = DatasetGroupCard(record, sequences)
            card.activated.connect(lambda _record, r=record: self._show_sequence_choices(r))
            for sequence in card.preview_sequences:
                self._preview_targets[sequence.dataset_id] = (card, sequence)
        else:
            card = DatasetCard(record)
            card.activated.connect(self._validate_and_request_dataset)
            self._preview_targets[record.dataset_id] = (card, record)
        card.choosePathRequested.connect(self.choose_dataset_path)
        card.synchronizedRequested.connect(self._request_synchronized_dataset)
        index = len(self.cards)
        self.cards[record.dataset_id] = card
        self.grid.addWidget(card, index // 2, index % 2)
        return card

    def _position_create_card(self) -> None:
        index = len(self.cards)
        self.grid.addWidget(self.create_card, index // 2, index % 2)

    def _request_synchronized_dataset(self, record: DatasetRecord, pane_count: int) -> None:
        if pane_count not in (2, 4):
            return
        sequences = dataset_sequence_records(record)
        if len(sequences) > 1:
            self._show_sequence_choices(record, pane_count=pane_count)
        else:
            self.synchronizedDatasetRequested.emit(sequences[0] if sequences else record, pane_count)

    def _show_sequence_choices(self, record: DatasetRecord, *, pane_count: int | None = None) -> None:
        self._cancel_preview_jobs()
        self._preview_targets.clear()
        sequences = dataset_sequence_records(record)
        content, layout = self._new_content(record.title)
        top = QtWidgets.QHBoxLayout()
        back = QtWidgets.QPushButton("←  Back to Dataset Gallery")
        back.setObjectName("DatasetGalleryBackButton")
        back.clicked.connect(self._show_gallery_root)
        hint = QtWidgets.QLabel(
            f"Choose a dataset sequence for {pane_count} synchronized views"
            if pane_count in (2, 4) else "Choose a dataset sequence"
        )
        hint.setObjectName("DatasetSequenceHint")
        top.addWidget(back, 0)
        top.addStretch(1)
        top.addWidget(hint, 0)
        layout.insertLayout(0, top)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(20)
        selection_mode = {"pane_count": pane_count}

        def request_sequence(selected, explicit_count=None):
            count = explicit_count if explicit_count in (2, 4) else selection_mode["pane_count"]
            # Consume the originating context-menu choice once. Returning to
            # this picker after opening/cancelling must leave normal clicks normal.
            selection_mode["pane_count"] = None
            hint.setText("Choose a dataset sequence")
            if count in (2, 4):
                self.synchronizedDatasetRequested.emit(selected, count)
            else:
                self._validate_and_request_dataset(selected)

        for index, sequence in enumerate(sequences):
            card = DatasetCard(sequence)
            card.activated.connect(request_sequence)
            # This is already an explicit leaf choice; rediscovering numeric
            # siblings here would loop back into the same group picker.
            card.synchronizedRequested.connect(request_sequence)
            card.title_label.setText(sequence.title)
            self._preview_targets[sequence.dataset_id] = (card, sequence)
            grid.addWidget(card, index // 2, index % 2)
            cached = existing_preview_path(sequence)
            if cached is not None:
                card.set_preview(cached, start=self._animations_running and not self._scroll_active)
            else:
                self._start_preview(sequence, card)
        layout.addLayout(grid, 1)
        old = self.takeWidget()
        if old is not None:
            self._pause_card_animations(old)
            self._disable_card_glass(old)
        if old is not self.gallery_content and old is not None:
            old.deleteLater()
        self._detail_content = content
        self.setWidget(content)
        self._schedule_card_glass_refresh()

    def _show_gallery_root(self) -> None:
        self._cancel_preview_jobs()
        old = self.takeWidget()
        if old is not None:
            self._pause_card_animations(old)
        if old is not None and old is not self.gallery_content:
            self._disable_card_glass(old)
            old.deleteLater()
        self._detail_content = None
        self.setWidget(self.gallery_content)
        self._schedule_card_glass_refresh()
        self._restore_gallery_targets()
        QtCore.QTimer.singleShot(0, self.start_missing_previews)
        if self._storage_rebuild_scheduled:
            QtCore.QTimer.singleShot(0, self._rebuild_after_storage_return)

    def _restore_gallery_targets(self) -> None:
        self._preview_targets.clear()
        for card in self.cards.values():
            if isinstance(card, DatasetGroupCard):
                for sequence in card.preview_sequences:
                    self._preview_targets[sequence.dataset_id] = (card, sequence)
            else:
                self._preview_targets[card.record.dataset_id] = (card, card.record)

    @QtCore.pyqtSlot()
    def create_local_dataset(self) -> None:
        saved = str(self.registry.settings.value(LAST_LOCAL_DATASET_KEY, "") or "")
        start = Path(saved).expanduser() if saved else Path.home()
        if not start.is_dir():
            start = Path.home()
        selected = choose_directory(
            self,
            "Create New Local Dataset",
            "gallery_local_dataset",
            start,
        )
        if not selected:
            return
        self.registry.settings.setValue(LAST_LOCAL_DATASET_KEY, selected)
        self.registry.settings.sync()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            records = self.registry.add_local_datasets(Path(selected))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot create dataset", str(exc))
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._rebuild_gallery_cards()

    def pin_dataset(self, dataset_id: str) -> None:
        self.registry.move_to_top(dataset_id)
        self._rebuild_gallery_cards()

    def remove_dataset(self, dataset_id: str) -> None:
        if not dataset_id.startswith("local_"):
            return
        answer = QtWidgets.QMessageBox.question(
            self, "Delete dataset card", "Remove this local dataset card? The files will not be deleted."
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        self.registry.remove_dataset(dataset_id)
        self._rebuild_gallery_cards()

    def _rebuild_gallery_cards(self) -> None:
        self._cancel_preview_jobs()
        for card in list(self.cards.values()):
            card.set_native_glass_active(False)
            card.deleteLater()
        self.cards.clear()
        self._preview_targets.clear()
        self._missing_preview_ids.clear()
        self._directory_availability.clear()
        while self.grid.count():
            item = self.grid.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self.create_card:
                widget.deleteLater()
        for record in self.registry.records():
            self._add_dataset_card(record)
        self._position_create_card()
        self.start_missing_previews()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_activity()
        self._schedule_card_glass_refresh()

    def hideEvent(self, event) -> None:
        self._scroll_idle_timer.stop()
        if self._scroll_active:
            self._scroll_active = False
            self.scrollingChanged.emit(False)
        self._path_watch_timer.stop()
        self._animations_running = False
        # The current widget can be a sequence-detail view whose cards are not
        # stored in ``self.cards``. Stop every movie in the visible hierarchy
        # so navigating to Initializer cannot leave hidden GIF decoders hot.
        self._pause_card_animations()
        self._cancel_preview_jobs()
        self._glass_refresh_timer.stop()
        self._disable_card_glass()
        super().hideEvent(event)

    def _cancel_preview_jobs(self) -> None:
        jobs = list(self._preview_jobs.values())
        self._preview_jobs.clear()
        self._pending_dataset_requests.clear()
        for task in jobs:
            _cancel_preview_task(self._preview_pool, task)

    def _cancel_preview_job(self, dataset_id: str) -> None:
        task = self._preview_jobs.pop(dataset_id, None)
        if task is None:
            return
        _cancel_preview_task(self._preview_pool, task)

    @QtCore.pyqtSlot()
    def _refresh_mounted_dataset_paths(self) -> None:
        if self._scroll_active:
            return
        if not self.isVisible() or not self._animations_running:
            return
        storage_returned = False
        for dataset_id, (target, record) in list(self._preview_targets.items()):
            directory_available = record.tiff_path.is_dir()
            previous_availability = self._directory_availability.get(dataset_id)
            self._directory_availability[dataset_id] = directory_available
            if not directory_available:
                self._missing_preview_ids.add(dataset_id)
                self._pending_dataset_requests.discard(dataset_id)
                self._cancel_preview_job(dataset_id)
                if isinstance(target, DatasetCard):
                    if target.path_available is not False or target.movie is not None:
                        target.clear_preview()
                        target.set_path_missing(MISSING_DATASET_HINT)
                else:
                    if dataset_id in target.movies:
                        target.clear_preview(record)
                    target.set_missing(record, MISSING_DATASET_HINT)
                continue
            if previous_availability is not False:
                continue
            storage_returned = True

        # Records made while a disk was absent may only describe the dataset root.
        # Discover all sequence folders again once storage returns instead of trying
        # to revive those incomplete cards one by one.
        if storage_returned and self.widget() is self.gallery_content:
            self._schedule_storage_rebuild()

    def _schedule_storage_rebuild(self) -> None:
        if self._storage_rebuild_scheduled:
            return
        self._storage_rebuild_scheduled = True
        QtCore.QTimer.singleShot(0, self._rebuild_after_storage_return)

    def _rebuild_after_storage_return(self) -> None:
        if (
            not self.isVisible()
            or not self._animations_running
            or self.widget() is not self.gallery_content
        ):
            return
        if not self._storage_rebuild_scheduled:
            return
        self._storage_rebuild_scheduled = False
        self._rebuild_gallery_cards()

    @QtCore.pyqtSlot()
    def start_missing_previews(self) -> None:
        if self._scroll_active:
            return
        if not self.isVisible() or not self._animations_running:
            return
        for dataset_id, (target, record) in list(self._preview_targets.items()):
            if dataset_id in self._preview_jobs:
                continue
            if not record.tiff_path.is_dir():
                self._directory_availability[dataset_id] = False
                self._missing_preview_ids.add(dataset_id)
                if isinstance(target, DatasetCard):
                    target.set_path_missing(MISSING_DATASET_HINT)
                else:
                    target.set_missing(record, MISSING_DATASET_HINT)
                continue
            if isinstance(target, DatasetCard) and target.movie is not None:
                continue
            if isinstance(target, DatasetGroupCard) and dataset_id in target.movies:
                continue
            cached = existing_preview_path(record)
            if cached is not None:
                self._directory_availability[dataset_id] = True
                self._missing_preview_ids.discard(dataset_id)
                if isinstance(target, DatasetCard):
                    target.set_preview(cached, start=self._animations_running and not self._scroll_active)
                else:
                    target.set_preview(
                        record,
                        cached,
                        start=self._animations_running and not self._scroll_active,
                    )
                continue
            self._start_preview(record, target)

    def _start_preview(self, record: DatasetRecord, target) -> None:
        if not self.isVisible() or not self._animations_running:
            return
        task = PreviewGenerationTask(record)
        task.signals.finished.connect(self._preview_finished)
        task.signals.missing.connect(self._preview_missing)
        task.signals.failed.connect(self._preview_failed)
        self._preview_targets[record.dataset_id] = (target, record)
        self._preview_jobs[record.dataset_id] = task
        if isinstance(target, DatasetCard):
            target.set_generating()
        else:
            target.set_generating(record)
        self._preview_pool.start(task)

    @QtCore.pyqtSlot(object)
    def _validate_and_request_dataset(self, record: DatasetRecord) -> None:
        # Full external-drive validation belongs to DatasetPreparationTask.
        # Doing it here froze the Gallery before its loading UI could appear.
        self.datasetRequested.emit(record)

    def _current_preview_job(self, dataset_id: str, request_id: str):
        task = self._preview_jobs.get(dataset_id)
        target = self._preview_targets.get(dataset_id)
        if task is None or target is None or task.request_id != request_id or task.record != target[1]:
            return None
        return task, target[0], target[1]

    @QtCore.pyqtSlot(str, str, str)
    def _preview_finished(self, dataset_id: str, request_id: str, path: str) -> None:
        current = self._current_preview_job(dataset_id, request_id)
        if current is None:
            return
        _task, target, record = current
        self._preview_jobs.pop(dataset_id, None)
        self._missing_preview_ids.discard(dataset_id)
        if isinstance(target, DatasetCard):
            target.set_preview(Path(path), start=self._animations_running and not self._scroll_active)
        else:
            target.set_preview(record, Path(path), start=self._animations_running and not self._scroll_active)
        if dataset_id in self._pending_dataset_requests:
            self._pending_dataset_requests.discard(dataset_id)
            self.datasetRequested.emit(record)

    @QtCore.pyqtSlot(str, str, str)
    def _preview_missing(self, dataset_id: str, request_id: str, reason: str) -> None:
        current = self._current_preview_job(dataset_id, request_id)
        if current is None:
            return
        _task, target, record = current
        self._preview_jobs.pop(dataset_id, None)
        self._missing_preview_ids.add(dataset_id)
        self._pending_dataset_requests.discard(dataset_id)
        if isinstance(target, DatasetCard):
            target.set_path_missing(reason)
        else:
            target.set_missing(record, reason)

    @QtCore.pyqtSlot(str, str, str)
    def _preview_failed(self, dataset_id: str, request_id: str, details: str) -> None:
        current = self._current_preview_job(dataset_id, request_id)
        if current is None:
            return
        _task, target, record = current
        self._preview_jobs.pop(dataset_id, None)
        self._missing_preview_ids.discard(dataset_id)
        self._pending_dataset_requests.discard(dataset_id)
        if isinstance(target, DatasetCard):
            target.set_path_available()
            target.set_preview_error()
        else:
            target.set_error(record)
        print(f"Dataset preview failed for {dataset_id}:\n{details}")

    @QtCore.pyqtSlot(str)
    def choose_dataset_path(self, dataset_id: str) -> None:
        card = self.cards.get(dataset_id)
        if not isinstance(card, (DatasetCard, DatasetGroupCard)):
            return
        current = card.record.tiff_path
        start = current if current.is_dir() else next((p for p in current.parents if p.is_dir()), Path.home())
        selected = choose_directory(
            self,
            f"Choose TIFF folder for {card.record.title}",
            "gallery_tiff_folder",
            start,
        )
        if not selected:
            return
        try:
            self.registry.update_tiff_directory(dataset_id, Path(selected))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "No TIFF frames", str(exc))
            return
        # A chosen root can switch between a single sequence and a group. Build
        # the correct card type and discard no-longer-relevant preview requests.
        self._rebuild_gallery_cards()
