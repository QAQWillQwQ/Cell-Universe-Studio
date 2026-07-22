from __future__ import annotations

import json
import hashlib
import re
import tempfile
import traceback
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .dataset_ground_truth import discover_local_dataset, find_ground_truth_path


DATASET_SETTINGS_KEY = "dataset_gallery/items_v1"
LAST_LOCAL_DATASET_KEY = "dataset_gallery/last_local_dataset_directory"
PREVIEW_CACHE_VERSION = 2

DATA_ROOT = Path("/Volumes/T9/🦠Cell Universe/💿Data")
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
                    if default is not None:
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
        records = self.records()
        updated: DatasetRecord | None = None
        for index, record in enumerate(records):
            if record.dataset_id != dataset_id:
                continue
            selected = Path(directory).expanduser()
            geff_path = record.geff_path
            source_zarr = record.source_zarr
            ground_truth_path = record.ground_truth_path
            tif_root = next(
                (
                    candidate
                    for candidate in (selected, *selected.parents)
                    if candidate.name.casefold() == "tif"
                ),
                None,
            )
            if tif_root is not None and (record.geff_path or record.source_zarr):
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
                ground_truth_path=(
                    str(find_ground_truth_path(selected) or "")
                    if not geff_path
                    else ground_truth_path
                ),
            )
            records[index] = updated
            break
        if updated is None:
            raise KeyError(dataset_id)
        self.save(records)
        return updated

    def add_local_dataset(self, selected_root: Path) -> DatasetRecord:
        discovery = discover_local_dataset(selected_root)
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


class _PreviewSignals(QtCore.QObject):
    finished = QtCore.pyqtSignal(str, str, str)
    missing = QtCore.pyqtSignal(str, str, str)
    failed = QtCore.pyqtSignal(str, str, str)


class _PreparationSignals(QtCore.QObject):
    progress = QtCore.pyqtSignal(int, int)
    finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(object, str)


class DatasetPreparationTask(QtCore.QRunnable):
    """Complete a registered Zarr backed TIFF sequence outside the GUI thread."""

    def __init__(self, record: DatasetRecord) -> None:
        super().__init__()
        self.record = record
        self.signals = _PreparationSignals()

    @QtCore.pyqtSlot()
    def run(self) -> None:
        try:
            source = self.record.zarr
            files = tiff_files(self.record.tiff_path)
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
                    progress=lambda current, total: self.signals.progress.emit(
                        current, total
                    ),
                )
                files = tiff_files(self.record.tiff_path)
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
                points = ground_truth.points_tzyx
                node_ids = ground_truth.node_ids
                ground_truth_source = geff
            elif ground_truth_path is not None:
                from .dataset_ground_truth import read_label_ground_truth

                ground_truth = read_label_ground_truth(
                    ground_truth_path,
                    progress=lambda current, total: self.signals.progress.emit(
                        current, total
                    ),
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
                )
            )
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
                    "Local Path Lost, Please Choose",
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

            projections = []
            for path in selected:
                if self.cancelled:
                    return
                projections.append(np.asarray(_tiff_projection(path), dtype=np.float32))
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
            frames = [
                _projection_image(projection, float(low), float(high))
                for projection in projections
            ]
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
                    duration=260,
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


class DatasetCard(QtWidgets.QFrame):
    activated = QtCore.pyqtSignal(object)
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
        layout.setContentsMargins(8, 8, 8, 8)
        self.preview_host = QtWidgets.QFrame(self)
        self.preview_host.setObjectName("DatasetPreviewHost")
        self.preview_stack = QtWidgets.QStackedLayout(self.preview_host)
        self.preview_stack.setContentsMargins(0, 0, 0, 0)

        self.preview_label = QtWidgets.QLabel(
            "Preview will be generated in the background"
        )
        self.preview_label.setObjectName("DatasetPreview")
        self.preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_label.setWordWrap(True)
        self.preview_stack.addWidget(self.preview_label)

        self.lost_widget = QtWidgets.QWidget()
        lost_layout = QtWidgets.QVBoxLayout(self.lost_widget)
        lost_layout.setContentsMargins(30, 30, 30, 30)
        lost_layout.addStretch(1)
        self.lost_label = QtWidgets.QLabel("Local Path Lost, Please Choose")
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
        self.title_label = QtWidgets.QLabel(self.display_title, self.preview_host)
        self.title_label.setObjectName("DatasetCardTitle")
        self.title_label.setWordWrap(True)
        self.title_label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        title_shadow = QtWidgets.QGraphicsDropShadowEffect(self.title_label)
        title_shadow.setBlurRadius(16)
        title_shadow.setOffset(0, 2)
        title_shadow.setColor(QtGui.QColor(0, 0, 0, 135))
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
        self.title_label.setFixedHeight(max(38, self.title_label.heightForWidth(width)))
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

    def refresh_path_state(self) -> None:
        if tiff_files(self.record.tiff_path):
            self.set_path_available()
        else:
            self.set_path_missing()

    def set_checking(self) -> None:
        self.path_available = None
        self.preview_stack.setCurrentWidget(self.preview_label)
        self.title_label.setVisible(True)
        self.preview_label.setText("Checking local dataset…")
        self.preview_host.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, False)
        self.setCursor(QtCore.Qt.ArrowCursor)

    def set_path_available(self) -> None:
        self.path_available = True
        self.preview_stack.setCurrentWidget(self.preview_label)
        self.title_label.setVisible(True)
        self.preview_host.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.setCursor(QtCore.Qt.PointingHandCursor)

    def set_path_missing(self, reason: str = "Local Path Lost, Please Choose") -> None:
        self.path_available = False
        self.lost_label.setText(reason)
        self.preview_stack.setCurrentWidget(self.lost_widget)
        self.title_label.setVisible(True)
        self.preview_host.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, False)
        self.setCursor(QtCore.Qt.ArrowCursor)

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
            self.preview_label.setText("Generating preview…")

    def set_preview(self, path: Path, *, start: bool) -> None:
        if self.movie is not None:
            self.movie.stop()
            self.movie.deleteLater()
        self.movie = QtGui.QMovie(str(path), b"gif", self)
        self.movie.setCacheMode(QtGui.QMovie.CacheAll)
        self.preview_label.setMovie(self.movie)
        self.preview_label.setText("")
        self.set_path_available()
        self._update_movie_size()
        if start:
            self.movie.start()

    def set_preview_error(self) -> None:
        if self.preview_stack.currentWidget() is self.preview_label:
            self.preview_label.setText("Preview unavailable\nClick to open the dataset")

    def set_animation_running(self, running: bool) -> None:
        if self.movie is None:
            return
        if running:
            self.movie.start()
        else:
            self.movie.stop()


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
            "Choose a folder containing TIFF frames. Ground truth data will be detected automatically."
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
    datasetRequested = QtCore.pyqtSignal(object)

    def __init__(
        self,
        settings: QtCore.QSettings | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("DatasetGalleryPage")
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.registry = DatasetRegistry(settings)
        self.cards: dict[str, DatasetCard] = {}
        self._preview_jobs: dict[str, PreviewGenerationTask] = {}
        self._pending_dataset_requests: set[str] = set()
        self._preview_pool = QtCore.QThreadPool(self)
        self._preview_pool.setMaxThreadCount(1)
        self._animations_running = False
        self._build_ui()

    def _build_ui(self) -> None:
        content = QtWidgets.QWidget()
        content.setObjectName("DatasetGalleryContents")
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(34, 26, 34, 34)
        layout.setSpacing(22)
        title = QtWidgets.QLabel("Dataset Gallery")
        title.setObjectName("DatasetGalleryTitle")
        title.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Fixed)
        layout.addWidget(title)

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
        self.setWidget(content)

    def _add_dataset_card(self, record: DatasetRecord) -> DatasetCard:
        existing = self.cards.get(record.dataset_id)
        if existing is not None:
            existing.update_record(record)
            return existing
        card = DatasetCard(record)
        card.activated.connect(self._validate_and_request_dataset)
        card.choosePathRequested.connect(self.choose_dataset_path)
        index = len(self.cards)
        self.cards[record.dataset_id] = card
        self.grid.addWidget(card, index // 2, index % 2)
        return card

    def _position_create_card(self) -> None:
        index = len(self.cards)
        self.grid.addWidget(self.create_card, index // 2, index % 2)

    @QtCore.pyqtSlot()
    def create_local_dataset(self) -> None:
        saved = str(self.registry.settings.value(LAST_LOCAL_DATASET_KEY, "") or "")
        start = Path(saved).expanduser() if saved else Path.home()
        if not start.is_dir():
            start = Path.home()
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Create New Local Dataset",
            str(start),
        )
        if not selected:
            return
        self.registry.settings.setValue(LAST_LOCAL_DATASET_KEY, selected)
        self.registry.settings.sync()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            record = self.registry.add_local_dataset(Path(selected))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Cannot create dataset",
                str(exc),
            )
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        previous_task = self._preview_jobs.pop(record.dataset_id, None)
        if previous_task is not None:
            previous_task.cancel()
            self._preview_pool.tryTake(previous_task)
        card = self._add_dataset_card(record)
        self._position_create_card()
        self._start_preview_job(card)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._animations_running = True
        for card in self.cards.values():
            card.set_animation_running(True)
        QtCore.QTimer.singleShot(0, self.start_missing_previews)

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        self._animations_running = False
        for card in self.cards.values():
            card.set_animation_running(False)
        self._cancel_preview_jobs()
        super().hideEvent(event)

    def _cancel_preview_jobs(self) -> None:
        jobs = list(self._preview_jobs.values())
        self._preview_jobs.clear()
        self._pending_dataset_requests.clear()
        for task in jobs:
            task.cancel()
            self._preview_pool.tryTake(task)

    @QtCore.pyqtSlot()
    def start_missing_previews(self) -> None:
        for dataset_id, card in self.cards.items():
            if dataset_id in self._preview_jobs:
                continue
            if card.movie is None:
                card.set_checking()
            self._start_preview_job(card)

    def _start_preview_job(self, card: DatasetCard) -> None:
        task = PreviewGenerationTask(card.record)
        task.signals.finished.connect(self._preview_finished)
        task.signals.missing.connect(self._preview_missing)
        task.signals.failed.connect(self._preview_failed)
        self._preview_jobs[card.record.dataset_id] = task
        self._preview_pool.start(task)

    @QtCore.pyqtSlot(object)
    def _validate_and_request_dataset(self, record: DatasetRecord) -> None:
        dataset_id = record.dataset_id
        if dataset_id in self._pending_dataset_requests:
            return
        jobs = list(self._preview_jobs.items())
        self._preview_jobs.clear()
        for _key, task in jobs:
            task.cancel()
            self._preview_pool.tryTake(task)
        self._pending_dataset_requests.clear()
        self._pending_dataset_requests.add(dataset_id)
        card = self.cards.get(dataset_id)
        if card is not None:
            self._start_preview_job(card)

    def _current_preview_job(
        self,
        dataset_id: str,
        request_id: str,
    ) -> tuple[PreviewGenerationTask, DatasetCard] | None:
        task = self._preview_jobs.get(dataset_id)
        card = self.cards.get(dataset_id)
        if (
            task is None
            or card is None
            or task.request_id != request_id
            or task.record != card.record
        ):
            return None
        return task, card

    @QtCore.pyqtSlot(str, str, str)
    def _preview_finished(self, dataset_id: str, request_id: str, path: str) -> None:
        current = self._current_preview_job(dataset_id, request_id)
        if current is None:
            return
        _task, card = current
        self._preview_jobs.pop(dataset_id, None)
        card.set_preview(Path(path), start=self._animations_running)
        if dataset_id in self._pending_dataset_requests:
            self._pending_dataset_requests.discard(dataset_id)
            self.datasetRequested.emit(card.record)

    @QtCore.pyqtSlot(str, str, str)
    def _preview_missing(self, dataset_id: str, request_id: str, reason: str) -> None:
        current = self._current_preview_job(dataset_id, request_id)
        if current is None:
            return
        _task, card = current
        self._preview_jobs.pop(dataset_id, None)
        self._pending_dataset_requests.discard(dataset_id)
        card.set_path_missing(reason)

    @QtCore.pyqtSlot(str, str, str)
    def _preview_failed(self, dataset_id: str, request_id: str, details: str) -> None:
        current = self._current_preview_job(dataset_id, request_id)
        if current is None:
            return
        _task, card = current
        self._preview_jobs.pop(dataset_id, None)
        self._pending_dataset_requests.discard(dataset_id)
        card.set_path_available()
        card.set_preview_error()
        print(f"Dataset preview failed for {dataset_id}:\n{details}")

    @QtCore.pyqtSlot(str)
    def choose_dataset_path(self, dataset_id: str) -> None:
        card = self.cards.get(dataset_id)
        if card is None:
            return
        current = card.record.tiff_path
        start = (
            current
            if current.is_dir()
            else next(
                (parent for parent in current.parents if parent.is_dir()),
                Path.home(),
            )
        )
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            f"Choose TIFF folder for {card.record.title.replace(chr(10), ' ')}",
            str(start),
        )
        if not selected:
            return
        directory = Path(selected)
        try:
            discovery = discover_local_dataset(directory)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "No TIFF frames",
                str(exc),
            )
            return
        previous_task = self._preview_jobs.pop(dataset_id, None)
        if previous_task is not None:
            previous_task.cancel()
            self._preview_pool.tryTake(previous_task)
        self._pending_dataset_requests.discard(dataset_id)
        updated = self.registry.update_tiff_directory(
            dataset_id,
            discovery.tiff_directory,
        )
        card.update_record(updated)
        self.start_missing_previews()
