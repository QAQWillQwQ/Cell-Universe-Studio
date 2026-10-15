#!/usr/bin/env python3
"""Convert local Cell Tracking Challenge data to Biohub Zarr + GEFF pairs.

The converter is deliberately conservative:

* only frames with dense CTC TRA labels are exported;
* physical voxel sizes are read from the TIFF resolution tags;
* images are written one frame at a time and can resume after interruption;
* centroids are cached per frame with atomic file replacement;
* final ``.zarr`` and ``.geff`` directories are promoted only after validation;
* existing completed outputs are never overwritten.

The generated data matches the fields consumed by the downloaded Biohub
``train_unet_transformer.py`` and ``predict_unet_transformer.py`` scripts.
It contains center points and lineage edges, not segmentation or ellipsoid
shape supervision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


CONVERTER_SCHEMA_VERSION = 1
FRAME_INDEX_RE = re.compile(r"(\d+)$")

DEFAULT_OUTPUT_DIR = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/Zarr+GEFF_Train"
)
DEFAULT_C_ELEGANS_ROOT = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/In_Use/"
    "C.elegans_developing embryo_Fluo-N3DH-CE_Training 1.54G"
)
DEFAULT_CHO_ROOT = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/Cell_Tracking_Challenge/"
    "Hamster Ovarian_CHO nuclei overexpressing GFP-PCNA"
)
DEFAULT_MDA231_ROOT = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/Cell_Tracking_Challenge/"
    "MDA231 human breast carcinoma cells infected with a pMSCV vector "
    "including the GFP sequence, embedded in a collagen matrix/"
    "Fluo-C3DL-MDA231_Training_DataSet"
)


@dataclass(frozen=True)
class SequenceSpec:
    dataset_key: str
    stem: str
    root: Path
    raw_subdir: str
    tra_subdir: str
    expected_voxel_size_zyx_um: tuple[float, float, float]


@dataclass(frozen=True)
class TrackRow:
    track_id: int
    start: int
    end: int
    parent_id: int


@dataclass
class ConversionPlan:
    spec: SequenceSpec
    raw_files: list[Path]
    label_files: list[Path]
    source_times: list[int]
    image_shape_zyx: tuple[int, int, int]
    image_dtype: str
    voxel_size_zyx_um: tuple[float, float, float]
    track_rows: list[TrackRow]
    source_signature: str

    @property
    def frame_count(self) -> int:
        return len(self.source_times)

    @property
    def output_shape_tzyx(self) -> tuple[int, int, int, int]:
        return (self.frame_count, *self.image_shape_zyx)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def remove_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def parse_frame_index(path: Path) -> int:
    match = FRAME_INDEX_RE.search(path.stem)
    if match is None:
        raise ValueError(f"Cannot parse a frame number from {path}")
    return int(match.group(1))


def indexed_tiffs(directory: Path, prefix: str) -> dict[int, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    result: dict[int, Path] = {}
    for path in sorted(directory.glob(f"{prefix}*.tif")):
        if path.name.startswith("._"):
            continue
        index = parse_frame_index(path)
        if index in result:
            raise ValueError(
                f"Duplicate frame {index} in {directory}: "
                f"{result[index].name} and {path.name}"
            )
        result[index] = path
    if not result:
        raise FileNotFoundError(f"No {prefix}*.tif files in {directory}")
    return result


def require_contiguous(values: Sequence[int], description: str) -> None:
    if not values:
        raise ValueError(f"No values for {description}")
    expected = list(range(values[0], values[-1] + 1))
    if list(values) != expected:
        missing = sorted(set(expected) - set(values))
        raise ValueError(
            f"{description} is not contiguous; first missing values: {missing[:10]}"
        )


def read_track_rows(path: Path) -> list[TrackRow]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing CTC lineage table: {path}")
    rows: list[TrackRow] = []
    seen: set[int] = set()
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(
                f"{path}:{line_number}: expected 4 integers, got {fields!r}"
            )
        track_id, start, end, parent_id = (int(field) for field in fields)
        if track_id <= 0 or track_id in seen:
            raise ValueError(f"{path}:{line_number}: invalid track id {track_id}")
        # Some published CTC packages contain a table-only phantom row whose
        # start/end fields are reversed and whose id never occurs in any TRA
        # volume.  Keep the row in the provenance signature, then accept it
        # only if build_graph confirms that it has no nodes and no children.
        if start > end:
            print(
                f"WARNING: {path}:{line_number}: track {track_id} has reversed "
                f"range {start}..{end}; it must be absent from all TRA masks",
                file=sys.stderr,
            )
        if parent_id < 0 or parent_id == track_id:
            raise ValueError(
                f"{path}:{line_number}: invalid parent id {parent_id}"
            )
        seen.add(track_id)
        rows.append(TrackRow(track_id, start, end, parent_id))
    if not rows:
        raise ValueError(f"No track rows in {path}")
    unknown_parents = sorted(
        {row.parent_id for row in rows if row.parent_id and row.parent_id not in seen}
    )
    if unknown_parents:
        raise ValueError(f"Unknown parent track ids in {path}: {unknown_parents[:10]}")
    return rows


def rational_float(value: object, description: str) -> float:
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        numerator = float(value.numerator)
        denominator = float(value.denominator)
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        numerator = float(value[0])
        denominator = float(value[1])
    else:
        result = float(value)
        if not math.isfinite(result) or result <= 0:
            raise ValueError(f"Invalid {description}: {value!r}")
        return result
    if denominator == 0:
        raise ValueError(f"Invalid zero denominator for {description}: {value!r}")
    result = numerator / denominator
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"Invalid {description}: {value!r}")
    return result


def micrometers_per_pixel(resolution: object, resolution_unit: int) -> float:
    pixels_per_unit = rational_float(resolution, "TIFF resolution")
    if resolution_unit == 3:  # centimeter
        micrometers_per_unit = 10_000.0
    elif resolution_unit == 2:  # inch
        micrometers_per_unit = 25_400.0
    else:
        raise ValueError(
            "TIFF resolution unit must be centimeter (3) or inch (2); "
            f"got {resolution_unit}"
        )
    return micrometers_per_unit / pixels_per_unit


def read_voxel_size_um(tiff_path: Path) -> tuple[float, float, float]:
    """Read (Z, Y, X) micrometers from CTC TIFF resolution tags.

    CTC stores X/Y in the standard resolution tags.  Its private tag 65001
    stores Z pixels per centimeter using the same rational convention.
    """
    import tifffile

    with tifffile.TiffFile(tiff_path) as tiff:
        tags = tiff.pages[0].tags
        unit_tag = tags.get("ResolutionUnit")
        x_tag = tags.get("XResolution")
        y_tag = tags.get("YResolution")
        z_tag = tags.get(65001)
        if unit_tag is None or x_tag is None or y_tag is None or z_tag is None:
            raise ValueError(
                f"{tiff_path} lacks XResolution, YResolution, ResolutionUnit, "
                "or CTC Z-resolution tag 65001"
            )
        unit = int(unit_tag.value)
        x_um = micrometers_per_pixel(x_tag.value, unit)
        y_um = micrometers_per_pixel(y_tag.value, unit)
        z_um = micrometers_per_pixel(z_tag.value, unit)
    return (z_um, y_um, x_um)


def read_volume(path: Path) -> np.ndarray:
    import tifffile

    volume = np.asarray(tifffile.imread(path))
    if volume.ndim == 2:
        volume = volume[np.newaxis, :, :]
    if volume.ndim != 3:
        raise ValueError(f"Expected a 2D/3D TIFF at {path}, got shape {volume.shape}")
    return volume


def close_tuple(
    left: Sequence[float], right: Sequence[float], absolute_tolerance: float = 1e-3
) -> bool:
    return len(left) == len(right) and all(
        math.isclose(a, b, rel_tol=1e-5, abs_tol=absolute_tolerance)
        for a, b in zip(left, right)
    )


def source_signature(paths: Iterable[Path], metadata: dict[str, object]) -> str:
    digest = hashlib.sha256()
    digest.update(
        json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")
    )
    for path in paths:
        stat = path.stat()
        digest.update(str(path).encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def make_plan(spec: SequenceSpec, max_frames: int | None = None) -> ConversionPlan:
    raw_map = indexed_tiffs(spec.root / spec.raw_subdir, "t")
    tra_dir = spec.root / spec.tra_subdir
    label_map = indexed_tiffs(tra_dir, "man_track")
    source_times = sorted(label_map)
    require_contiguous(source_times, f"{spec.stem} TRA frames")
    if max_frames is not None:
        if max_frames < 2:
            raise ValueError("--max-frames must be at least 2")
        source_times = source_times[:max_frames]
    missing_raw = [time for time in source_times if time not in raw_map]
    if missing_raw:
        raise ValueError(
            f"{spec.stem} is missing raw TIFFs for TRA frames {missing_raw[:10]}"
        )
    raw_files = [raw_map[time] for time in source_times]
    label_files = [label_map[time] for time in source_times]
    first_image = read_volume(raw_files[0])
    first_label = read_volume(label_files[0])
    if first_image.shape != first_label.shape:
        raise ValueError(
            f"{spec.stem} raw/TRA shape mismatch: "
            f"{first_image.shape} versus {first_label.shape}"
        )
    voxel_size = read_voxel_size_um(raw_files[0])
    if not close_tuple(voxel_size, spec.expected_voxel_size_zyx_um):
        raise ValueError(
            f"{spec.stem} TIFF voxel size {voxel_size} does not match expected "
            f"{spec.expected_voxel_size_zyx_um} um"
        )
    rows = read_track_rows(tra_dir / "man_track.txt")
    metadata = {
        "converter_schema_version": CONVERTER_SCHEMA_VERSION,
        "stem": spec.stem,
        "source_times": source_times,
        "shape": list(first_image.shape),
        "dtype": str(first_image.dtype),
        "voxel_size_zyx_um": list(voxel_size),
        "track_rows": [asdict(row) for row in rows],
    }
    signature = source_signature(
        [*raw_files, *label_files, tra_dir / "man_track.txt"], metadata
    )
    return ConversionPlan(
        spec=spec,
        raw_files=raw_files,
        label_files=label_files,
        source_times=source_times,
        image_shape_zyx=tuple(int(value) for value in first_image.shape),
        image_dtype=str(first_image.dtype),
        voxel_size_zyx_um=tuple(float(value) for value in voxel_size),
        track_rows=rows,
        source_signature=signature,
    )


def expected_histogram_length(dtype: np.dtype) -> int:
    if dtype == np.dtype(np.uint8):
        return 256
    if dtype == np.dtype(np.uint16):
        return 65_536
    raise TypeError(
        f"Exact resumable quantiles currently support uint8/uint16, got {dtype}"
    )


def add_to_histogram(histogram: np.ndarray, image: np.ndarray) -> None:
    if image.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise TypeError(f"Unsupported image dtype: {image.dtype}")
    histogram += np.bincount(
        image.reshape(-1), minlength=histogram.shape[0]
    ).astype(np.uint64, copy=False)


def histogram_quantile(histogram: np.ndarray, quantile: float) -> float:
    total = int(histogram.sum())
    if total <= 0:
        raise ValueError("Cannot compute a quantile from an empty histogram")
    rank = quantile * (total - 1)
    lower_rank = int(math.floor(rank))
    upper_rank = int(math.ceil(rank))
    cumulative = np.cumsum(histogram, dtype=np.uint64)
    lower_value = int(np.searchsorted(cumulative, lower_rank + 1, side="left"))
    upper_value = int(np.searchsorted(cumulative, upper_rank + 1, side="left"))
    fraction = rank - lower_rank
    return float(lower_value + fraction * (upper_value - lower_value))


def zarr_attrs(plan: ConversionPlan, quantiles: dict[str, float]) -> dict[str, object]:
    return {
        "multiscales": [
            {
                "version": "0.5",
                "name": plan.spec.stem,
                "axes": [
                    {"name": "t", "type": "time", "unit": "frame"},
                    {"name": "z", "type": "space", "unit": "micrometer"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
                "datasets": [
                    {
                        "path": "0",
                        "coordinateTransformations": [
                            {
                                "type": "scale",
                                "scale": [1.0, *plan.voxel_size_zyx_um],
                            }
                        ],
                    }
                ],
            }
        ],
        "image_statistics": {"quantiles": quantiles},
        "conversion": {
            "schema_version": CONVERTER_SCHEMA_VERSION,
            "source": "Cell Tracking Challenge TIFF + TRA",
            "source_signature": plan.source_signature,
            "source_frame_range": [plan.source_times[0], plan.source_times[-1]],
            "coordinates": "GEFF z/y/x are voxel-index coordinates; physical "
            "scale is stored in multiscales",
        },
    }


def initialize_or_open_partial_image(
    plan: ConversionPlan, work_dir: Path
) -> tuple[object, np.ndarray, dict[str, object]]:
    import zarr
    from zarr.codecs import BloscCodec, BloscShuffle

    partial_path = work_dir / "image.zarr.partial"
    state_path = work_dir / "state.json"
    histogram_path = work_dir / "histogram.npy"
    dtype = np.dtype(plan.image_dtype)
    histogram_size = expected_histogram_length(dtype)

    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("source_signature") != plan.source_signature:
            raise RuntimeError(
                f"Resume state for {plan.spec.stem} belongs to different source "
                f"data. Inspect or remove {work_dir}."
            )
        if not partial_path.exists() or not histogram_path.exists():
            raise RuntimeError(
                f"Incomplete resume state in {work_dir}; use --reset-work after "
                "inspecting the directory."
            )
        root = zarr.open_group(str(partial_path), mode="a")
        image_array = root["0"]
        if tuple(image_array.shape) != plan.output_shape_tzyx:
            raise RuntimeError(
                f"Resume Zarr shape mismatch: {image_array.shape} versus "
                f"{plan.output_shape_tzyx}"
            )
        saved_histogram = np.load(histogram_path, allow_pickle=False)
        if (
            saved_histogram.shape != (histogram_size,)
            or saved_histogram.dtype != np.uint64
        ):
            raise RuntimeError(f"Invalid resume histogram: {histogram_path}")
        # Rebuild from exactly the frames committed by state.json.  The image,
        # histogram and state live in separate files, so a power loss after
        # saving the histogram but before advancing next_image_index could
        # otherwise count the last frame twice on resume.
        committed_frames = int(state.get("next_image_index", 0))
        if committed_frames < 0 or committed_frames > plan.frame_count:
            raise RuntimeError(
                f"Invalid next_image_index {committed_frames} in {state_path}"
            )
        histogram = np.zeros(histogram_size, dtype=np.uint64)
        for frame_index in range(committed_frames):
            add_to_histogram(histogram, np.asarray(image_array[frame_index]))
        atomic_save_npy(histogram_path, histogram)
        return image_array, histogram, state

    if partial_path.exists() or histogram_path.exists():
        raise RuntimeError(
            f"Found untracked partial files in {work_dir}; use --reset-work only "
            "after inspecting them."
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(partial_path), mode="w", zarr_format=3)
    image_array = root.create_array(
        "0",
        shape=plan.output_shape_tzyx,
        dtype=dtype,
        chunks=(1, *plan.image_shape_zyx),
        compressors=[
            BloscCodec(
                typesize=dtype.itemsize,
                cname="zstd",
                clevel=1,
                shuffle=BloscShuffle.bitshuffle,
            )
        ],
    )
    histogram = np.zeros(histogram_size, dtype=np.uint64)
    state: dict[str, object] = {
        "schema_version": CONVERTER_SCHEMA_VERSION,
        "stem": plan.spec.stem,
        "source_signature": plan.source_signature,
        "next_image_index": 0,
        "started_at": utc_now(),
        "updated_at": utc_now(),
    }
    atomic_save_npy(histogram_path, histogram)
    atomic_write_json(state_path, state)
    return image_array, histogram, state


def write_images(plan: ConversionPlan, work_dir: Path) -> dict[str, float]:
    image_array, histogram, state = initialize_or_open_partial_image(plan, work_dir)
    state_path = work_dir / "state.json"
    histogram_path = work_dir / "histogram.npy"
    start_index = int(state.get("next_image_index", 0))
    if start_index < 0 or start_index > plan.frame_count:
        raise RuntimeError(f"Invalid next_image_index {start_index} in {state_path}")
    for local_time in range(start_index, plan.frame_count):
        frame = read_volume(plan.raw_files[local_time])
        if frame.shape != plan.image_shape_zyx or str(frame.dtype) != plan.image_dtype:
            raise ValueError(
                f"Raw frame changed shape/dtype at {plan.raw_files[local_time]}: "
                f"{frame.shape} {frame.dtype}"
            )
        image_array[local_time] = frame
        add_to_histogram(histogram, frame)
        atomic_save_npy(histogram_path, histogram)
        state["next_image_index"] = local_time + 1
        state["updated_at"] = utc_now()
        atomic_write_json(state_path, state)
        print(
            f"[{plan.spec.stem}] image {local_time + 1}/{plan.frame_count} "
            f"(source t={plan.source_times[local_time]})",
            flush=True,
        )

    quantiles = {
        "0.001": histogram_quantile(histogram, 0.001),
        "0.999": histogram_quantile(histogram, 0.999),
    }
    import zarr

    partial_root = zarr.open_group(
        str(work_dir / "image.zarr.partial"), mode="a"
    )
    partial_root.attrs.update(zarr_attrs(plan, quantiles))
    state["quantiles"] = quantiles
    state["image_complete"] = True
    state["updated_at"] = utc_now()
    atomic_write_json(state_path, state)
    return quantiles


def extract_centroids(mask: np.ndarray) -> tuple[np.ndarray, ...]:
    if mask.ndim == 2:
        mask = mask[np.newaxis, :, :]
    if mask.ndim != 3 or not np.issubdtype(mask.dtype, np.integer):
        raise TypeError(f"Expected an integer ZYX label image, got {mask.shape} {mask.dtype}")
    z_indices, y_indices, x_indices = np.nonzero(mask)
    if z_indices.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )
    labels = mask[z_indices, y_indices, x_indices].astype(np.int64, copy=False)
    maximum = int(labels.max())
    counts = np.bincount(labels, minlength=maximum + 1)
    sum_z = np.bincount(labels, weights=z_indices, minlength=maximum + 1)
    sum_y = np.bincount(labels, weights=y_indices, minlength=maximum + 1)
    sum_x = np.bincount(labels, weights=x_indices, minlength=maximum + 1)
    present = np.flatnonzero(counts)
    present = present[present > 0]
    present_counts = counts[present]
    return (
        present.astype(np.int64, copy=False),
        sum_z[present] / present_counts,
        sum_y[present] / present_counts,
        sum_x[present] / present_counts,
        present_counts.astype(np.int64, copy=False),
    )


def cache_centroids(plan: ConversionPlan, work_dir: Path) -> list[Path]:
    cache_dir = work_dir / "centroids"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_paths: list[Path] = []
    for local_time, (source_time, label_path) in enumerate(
        zip(plan.source_times, plan.label_files)
    ):
        cache_path = cache_dir / f"{local_time:06d}.npz"
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as cached:
                cached_source = int(cached["source_time"])
                lengths = {
                    len(cached[key]) for key in ("track_id", "z", "y", "x", "voxel_count")
                }
            if cached_source != source_time or len(lengths) != 1:
                raise RuntimeError(f"Invalid centroid cache: {cache_path}")
        else:
            mask = read_volume(label_path)
            if mask.shape != plan.image_shape_zyx:
                raise ValueError(
                    f"TRA shape changed at {label_path}: {mask.shape} versus "
                    f"{plan.image_shape_zyx}"
                )
            track_id, z, y, x, voxel_count = extract_centroids(mask)
            atomic_save_npz(
                cache_path,
                source_time=np.asarray(source_time, dtype=np.int64),
                track_id=track_id,
                z=z,
                y=y,
                x=x,
                voxel_count=voxel_count,
            )
            print(
                f"[{plan.spec.stem}] TRA {local_time + 1}/{plan.frame_count}: "
                f"{len(track_id)} centers",
                flush=True,
            )
        cache_paths.append(cache_path)
    return cache_paths


def build_graph(
    plan: ConversionPlan, centroid_paths: Sequence[Path], output_path: Path
) -> dict[str, object]:
    import polars as pl
    import tracksdata as td

    rows_by_id = {row.track_id: row for row in plan.track_rows}
    node_records: list[dict[str, float | int]] = []
    node_keys: list[tuple[int, int]] = []
    per_track_source_times: dict[int, list[int]] = {}
    selected_time_set = set(plan.source_times)

    for local_time, centroid_path in enumerate(centroid_paths):
        source_time = plan.source_times[local_time]
        with np.load(centroid_path, allow_pickle=False) as data:
            track_ids = data["track_id"].astype(np.int64, copy=False)
            zs = data["z"].astype(np.float64, copy=False)
            ys = data["y"].astype(np.float64, copy=False)
            xs = data["x"].astype(np.float64, copy=False)
        for track_id_value, z, y, x in zip(track_ids, zs, ys, xs):
            track_id = int(track_id_value)
            track_row = rows_by_id.get(track_id)
            if track_row is None:
                raise ValueError(
                    f"{plan.spec.stem} TRA mask at t={source_time} contains "
                    f"unknown track id {track_id}"
                )
            if not (track_row.start <= source_time <= track_row.end):
                raise ValueError(
                    f"Track {track_id} appears at t={source_time}, outside its "
                    f"declared range {track_row.start}..{track_row.end}"
                )
            node_keys.append((source_time, track_id))
            node_records.append(
                {
                    "t": local_time,
                    "z": float(z),
                    "y": float(y),
                    "x": float(x),
                    "source_t": source_time,
                    "ctc_track_id": track_id,
                }
            )
            per_track_source_times.setdefault(track_id, []).append(source_time)

    duplicate_keys = len(node_keys) - len(set(node_keys))
    if duplicate_keys:
        raise ValueError(f"Found {duplicate_keys} duplicate (time, track) nodes")

    children_by_parent: dict[int, list[int]] = {}
    for row in plan.track_rows:
        if row.parent_id:
            children_by_parent.setdefault(row.parent_id, []).append(row.track_id)
    for row in plan.track_rows:
        if row.start <= row.end:
            continue
        observed_times = per_track_source_times.get(row.track_id, [])
        child_ids = children_by_parent.get(row.track_id, [])
        if observed_times or child_ids:
            raise ValueError(
                f"Malformed track-table row {row.track_id} ({row.start}..{row.end}) "
                f"is not inert: observed_times={observed_times}, children={child_ids}"
            )

    for track_row in plan.track_rows:
        expected_times = [
            time
            for time in range(track_row.start, track_row.end + 1)
            if time in selected_time_set
        ]
        observed_times = sorted(per_track_source_times.get(track_row.track_id, []))
        if expected_times != observed_times:
            missing = sorted(set(expected_times) - set(observed_times))
            extra = sorted(set(observed_times) - set(expected_times))
            raise ValueError(
                f"Track {track_row.track_id} has incomplete TRA labels; "
                f"missing={missing[:10]}, extra={extra[:10]}"
            )

    graph = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        graph.add_node_attr_key(key, pl.Float64, -999999.0)
    graph.add_node_attr_key("source_t", pl.Int64, -1)
    graph.add_node_attr_key("ctc_track_id", pl.Int64, -1)
    graph_node_ids = graph.bulk_add_nodes(node_records)
    graph_id_by_key = dict(zip(node_keys, graph_node_ids))

    edge_pairs: set[tuple[int, int]] = set()
    temporal_edge_count = 0
    division_edge_count = 0
    gap_division_edge_count = 0
    for track_id, times in per_track_source_times.items():
        sorted_times = sorted(times)
        for source_time, target_time in zip(sorted_times, sorted_times[1:]):
            if target_time != source_time + 1:
                raise ValueError(
                    f"Track {track_id} contains a time gap {source_time}->{target_time}"
                )
            edge_pairs.add(
                (
                    graph_id_by_key[(source_time, track_id)],
                    graph_id_by_key[(target_time, track_id)],
                )
            )
            temporal_edge_count += 1

    for child in plan.track_rows:
        if child.parent_id == 0:
            continue
        parent = rows_by_id[child.parent_id]
        parent_key = (parent.end, parent.track_id)
        child_key = (child.start, child.track_id)
        if parent_key in graph_id_by_key and child_key in graph_id_by_key:
            edge_pairs.add((graph_id_by_key[parent_key], graph_id_by_key[child_key]))
            division_edge_count += 1
            if child.start != parent.end + 1:
                gap_division_edge_count += 1

    edge_records = [
        {"source_id": source_id, "target_id": target_id}
        for source_id, target_id in sorted(edge_pairs)
    ]
    if edge_records:
        graph.bulk_add_edges(edge_records)
    # GEFF's Zarr writer uses hard links for exclusive metadata creation.
    # exFAT (the T9 volume) does not support hard links, so serialize the
    # small graph on APFS first, then copy it into the resumable T9 partial
    # directory.  The final output is still promoted only after validation.
    # Ignore TMPDIR here: users may intentionally place pip/temp caches on the
    # exFAT T9 volume, which would reintroduce the hard-link failure.  macOS
    # exposes both paths below on the internal APFS volume; Linux uses /tmp.
    local_temp_root = next(
        (
            candidate
            for candidate in (Path("/private/tmp"), Path("/tmp"))
            if candidate.is_dir() and os.access(candidate, os.W_OK)
        ),
        None,
    )
    if local_temp_root is None:
        raise RuntimeError("No writable local temporary directory for GEFF export")
    with tempfile.TemporaryDirectory(
        prefix=f"{plan.spec.stem}-geff-", dir=local_temp_root
    ) as temp_dir:
        local_geff = Path(temp_dir) / "tracks.geff"
        graph.to_geff(local_geff, overwrite=True, zarr_format=3)
        remove_path(output_path)
        shutil.copytree(local_geff, output_path)
    return {
        "node_count": len(node_records),
        "edge_count": len(edge_records),
        "temporal_edge_count": temporal_edge_count,
        "division_edge_count": division_edge_count,
        "gap_division_edge_count": gap_division_edge_count,
        "root_track_count": sum(
            row.parent_id == 0 and row.start <= row.end for row in plan.track_rows
        ),
        "ignored_inert_track_ids": [
            row.track_id for row in plan.track_rows if row.start > row.end
        ],
    }


def validate_pair(
    plan: ConversionPlan, image_path: Path, graph_path: Path
) -> dict[str, object]:
    import tracksdata as td
    import zarr

    root = zarr.open_group(str(image_path), mode="r")
    if "0" not in root:
        raise ValueError(f"{image_path} has no array named '0'")
    image_array = root["0"]
    if tuple(image_array.shape) != plan.output_shape_tzyx:
        raise ValueError(
            f"{image_path} shape is {image_array.shape}, expected {plan.output_shape_tzyx}"
        )
    if str(image_array.dtype) != plan.image_dtype:
        raise ValueError(
            f"{image_path} dtype is {image_array.dtype}, expected {plan.image_dtype}"
        )
    attrs = dict(root.attrs)
    quantiles = attrs.get("image_statistics", {}).get("quantiles", {})
    if "0.001" not in quantiles or "0.999" not in quantiles:
        raise ValueError(f"{image_path} lacks required 0.001/0.999 quantiles")
    if not float(quantiles["0.001"]) < float(quantiles["0.999"]):
        raise ValueError(f"Invalid intensity quantiles in {image_path}: {quantiles}")
    scale = attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0][
        "scale"
    ][-3:]
    if not close_tuple(scale, plan.voxel_size_zyx_um):
        raise ValueError(
            f"{image_path} voxel scale {scale} does not match "
            f"{plan.voxel_size_zyx_um}"
        )
    for local_time in sorted({0, plan.frame_count // 2, plan.frame_count - 1}):
        source = read_volume(plan.raw_files[local_time])
        converted = np.asarray(image_array[local_time])
        if not np.array_equal(source, converted):
            raise ValueError(
                f"Zarr data differs from raw TIFF at local frame {local_time}"
            )

    result = td.graph.IndexedRXGraph.from_geff(graph_path)
    graph = result[0] if isinstance(result, tuple) else result
    node_table = graph.node_attrs()
    edge_table = graph.edge_attrs()
    required_node_columns = {"node_id", "t", "z", "y", "x"}
    if not required_node_columns.issubset(set(node_table.columns)):
        raise ValueError(
            f"{graph_path} node columns are {node_table.columns}; "
            f"required {sorted(required_node_columns)}"
        )
    coordinates = node_table.select(["t", "z", "y", "x"]).to_numpy()
    if coordinates.size and not np.isfinite(coordinates).all():
        raise ValueError(f"{graph_path} contains non-finite node coordinates")
    bounds = np.asarray(plan.output_shape_tzyx, dtype=np.float64)
    if coordinates.size and (
        (coordinates < 0).any() or (coordinates >= bounds[np.newaxis, :]).any()
    ):
        raise ValueError(f"{graph_path} contains out-of-bounds nodes")
    nonadjacent_edge_count = 0
    if edge_table.height:
        node_times = {
            int(node_id): int(time)
            for node_id, time in node_table.select(["node_id", "t"]).iter_rows()
        }
        for source_id, target_id in edge_table.select(
            ["source_id", "target_id"]
        ).iter_rows():
            time_delta = node_times[int(target_id)] - node_times[int(source_id)]
            if time_delta <= 0:
                raise ValueError(
                    f"{graph_path} contains a non-forward edge "
                    f"{source_id}->{target_id} with dt={time_delta}"
                )
            if time_delta != 1:
                nonadjacent_edge_count += 1
    return {
        "shape_tzyx": list(plan.output_shape_tzyx),
        "dtype": plan.image_dtype,
        "voxel_size_zyx_um": list(plan.voxel_size_zyx_um),
        "quantiles": {key: float(value) for key, value in quantiles.items()},
        "node_count": int(node_table.height),
        "edge_count": int(edge_table.height),
        "nonadjacent_lineage_edge_count": nonadjacent_edge_count,
        "sampled_image_frames_verified": sorted(
            {0, plan.frame_count // 2, plan.frame_count - 1}
        ),
    }


def final_paths(output_dir: Path, stem: str) -> tuple[Path, Path, Path]:
    return (
        output_dir / f"{stem}.zarr",
        output_dir / f"{stem}.geff",
        output_dir / f"{stem}.conversion.json",
    )


def convert_sequence(plan: ConversionPlan, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    final_image, final_graph, final_manifest = final_paths(output_dir, plan.spec.stem)
    work_dir = output_dir / ".ctc_to_biohub_work" / plan.spec.stem
    partial_image = work_dir / "image.zarr.partial"
    partial_graph = work_dir / "tracks.geff.partial"

    if final_image.exists() and final_graph.exists() and final_manifest.exists():
        previous = json.loads(final_manifest.read_text(encoding="utf-8"))
        if previous.get("source_signature") != plan.source_signature:
            raise RuntimeError(
                f"Existing output {plan.spec.stem} came from different source data; "
                "it was not overwritten."
            )
        validation = validate_pair(plan, final_image, final_graph)
        print(f"[{plan.spec.stem}] existing completed pair verified; skipping")
        return previous | {"validation": validation}
    if final_manifest.exists() and not (final_image.exists() and final_graph.exists()):
        raise RuntimeError(
            f"Manifest exists but output pair is incomplete for {plan.spec.stem}"
        )
    if final_image.exists() and partial_image.exists():
        raise RuntimeError(
            f"Both final and partial Zarr exist for {plan.spec.stem}; inspect {work_dir}"
        )
    if final_graph.exists() and partial_graph.exists():
        raise RuntimeError(
            f"Both final and partial GEFF exist for {plan.spec.stem}; inspect {work_dir}"
        )

    quantiles: dict[str, float]
    if final_image.exists():
        import zarr

        root = zarr.open_group(str(final_image), mode="r")
        quantiles = {
            key: float(value)
            for key, value in root.attrs["image_statistics"]["quantiles"].items()
        }
    else:
        quantiles = write_images(plan, work_dir)

    centroid_paths = cache_centroids(plan, work_dir)
    graph_stats: dict[str, object]
    if final_graph.exists():
        graph_stats = {}
    else:
        graph_stats = build_graph(plan, centroid_paths, partial_graph)

    image_to_validate = final_image if final_image.exists() else partial_image
    graph_to_validate = final_graph if final_graph.exists() else partial_graph
    validation = validate_pair(plan, image_to_validate, graph_to_validate)
    if graph_stats:
        if validation["node_count"] != graph_stats["node_count"]:
            raise RuntimeError("GEFF node count changed after serialization")
        if validation["edge_count"] != graph_stats["edge_count"]:
            raise RuntimeError("GEFF edge count changed after serialization")

    if not final_image.exists():
        os.replace(partial_image, final_image)
    if not final_graph.exists():
        os.replace(partial_graph, final_graph)
    final_validation = validate_pair(plan, final_image, final_graph)
    manifest: dict[str, object] = {
        "status": "complete",
        "converter_schema_version": CONVERTER_SCHEMA_VERSION,
        "created_at": utc_now(),
        "dataset_key": plan.spec.dataset_key,
        "stem": plan.spec.stem,
        "source_root": str(plan.spec.root),
        "source_raw_directory": str(plan.spec.root / plan.spec.raw_subdir),
        "source_tra_directory": str(plan.spec.root / plan.spec.tra_subdir),
        "source_signature": plan.source_signature,
        "source_frame_range": [plan.source_times[0], plan.source_times[-1]],
        "source_frame_count": plan.frame_count,
        "output_image": str(final_image),
        "output_graph": str(final_graph),
        "quantiles": quantiles,
        "graph": graph_stats,
        "validation": final_validation,
        "training_semantics": {
            "image": "raw fluorescence intensity",
            "nodes": "centroids of CTC TRA instance labels",
            "edges": "same-track temporal edges plus CTC parent-child division edges",
            "shape_supervision": False,
        },
    }
    atomic_write_json(final_manifest, manifest)
    print(
        f"[{plan.spec.stem}] COMPLETE: {final_validation['node_count']} nodes, "
        f"{final_validation['edge_count']} edges"
    )
    return manifest


def write_five_fold_splits(output_dir: Path, stems: Sequence[str]) -> Path:
    unique_stems = sorted(set(stems))
    if len(unique_stems) < 2:
        raise ValueError("At least two completed sequences are required for splits")
    folds: list[dict[str, list[str]]] = []
    for fold_index in range(5):
        test = [unique_stems[fold_index % len(unique_stems)]]
        train = [stem for stem in unique_stems if stem not in test]
        folds.append({"train": train, "test": test})
    path = output_dir / "dataset_splits.json"
    atomic_write_json(path, folds)
    return path


def default_specs(args: argparse.Namespace) -> list[SequenceSpec]:
    suffix = args.name_suffix
    return [
        SequenceSpec(
            "c_elegans",
            f"C_elegans_01{suffix}",
            args.c_elegans_root,
            "01",
            "GroundTruth_Embryo/TRA",
            (1.0, 0.09, 0.09),
        ),
        SequenceSpec(
            "cho",
            f"CHO_01{suffix}",
            args.cho_root,
            "01",
            "01_GT/TRA",
            (1.0, 0.202, 0.202),
        ),
        SequenceSpec(
            "cho",
            f"CHO_02{suffix}",
            args.cho_root,
            "02",
            "02_GT/TRA",
            (1.0, 0.202, 0.202),
        ),
        SequenceSpec(
            "mda231",
            f"MDA231_01{suffix}",
            args.mda231_root,
            "01",
            "01_GT/TRA",
            (6.0, 1.242, 1.242),
        ),
        SequenceSpec(
            "mda231",
            f"MDA231_02{suffix}",
            args.mda231_root,
            "02",
            "02_GT/TRA",
            (6.0, 1.242, 1.242),
        ),
    ]


def plan_summary(plan: ConversionPlan) -> dict[str, object]:
    return {
        "dataset_key": plan.spec.dataset_key,
        "stem": plan.spec.stem,
        "raw_directory": str(plan.spec.root / plan.spec.raw_subdir),
        "tra_directory": str(plan.spec.root / plan.spec.tra_subdir),
        "source_frame_range": [plan.source_times[0], plan.source_times[-1]],
        "frame_count": plan.frame_count,
        "shape_tzyx": list(plan.output_shape_tzyx),
        "dtype": plan.image_dtype,
        "voxel_size_zyx_um": list(plan.voxel_size_zyx_um),
        "track_count": len(plan.track_rows),
        "source_signature": plan.source_signature,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert CTC TIFF+TRA data into Biohub-compatible Zarr+GEFF pairs."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("c_elegans", "cho", "mda231"),
        default=("c_elegans", "cho", "mda231"),
        help="Dataset groups to convert (default: all three).",
    )
    parser.add_argument("--c-elegans-root", type=Path, default=DEFAULT_C_ELEGANS_ROOT)
    parser.add_argument("--cho-root", type=Path, default=DEFAULT_CHO_ROOT)
    parser.add_argument("--mda231-root", type=Path, default=DEFAULT_MDA231_ROOT)
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Convert only the first N annotated frames (for smoke tests).",
    )
    parser.add_argument(
        "--name-suffix",
        default="",
        help="Suffix appended to every output stem (recommended for smoke tests).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Validate sources and print the conversion plan without writing output.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate already completed outputs without converting anything.",
    )
    parser.add_argument(
        "--reset-work",
        action="store_true",
        help="Delete only resumable temporary work for selected sequences; never finals.",
    )
    parser.add_argument(
        "--no-splits",
        action="store_true",
        help="Do not write dataset_splits.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selected_keys = set(args.datasets)
    specs = [spec for spec in default_specs(args) if spec.dataset_key in selected_keys]
    plans = [make_plan(spec, max_frames=args.max_frames) for spec in specs]
    summaries = [plan_summary(plan) for plan in plans]
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    if args.inspect_only:
        return 0

    if args.reset_work:
        for plan in plans:
            work_dir = args.output_dir / ".ctc_to_biohub_work" / plan.spec.stem
            remove_path(work_dir)
            print(f"Removed temporary work: {work_dir}")
        if args.verify_only:
            return 0

    manifests: list[dict[str, object]] = []
    if args.verify_only:
        for plan in plans:
            image_path, graph_path, manifest_path = final_paths(
                args.output_dir, plan.spec.stem
            )
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Missing manifest: {manifest_path}")
            validation = validate_pair(plan, image_path, graph_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("source_signature") != plan.source_signature:
                raise RuntimeError(f"Source signature mismatch for {plan.spec.stem}")
            print(
                f"[{plan.spec.stem}] VERIFIED: {validation['node_count']} nodes, "
                f"{validation['edge_count']} edges"
            )
            manifests.append(manifest | {"validation": validation})
    else:
        for plan in plans:
            manifests.append(convert_sequence(plan, args.output_dir))

    completed_stems = [str(manifest["stem"]) for manifest in manifests]
    splits_path: Path | None = None
    if not args.no_splits and len(completed_stems) >= 2:
        splits_path = write_five_fold_splits(args.output_dir, completed_stems)
        print(f"Wrote five-fold split file: {splits_path}")
    aggregate = {
        "status": "complete",
        "converter_schema_version": CONVERTER_SCHEMA_VERSION,
        "updated_at": utc_now(),
        "output_dir": str(args.output_dir),
        "dataset_splits": str(splits_path) if splits_path else None,
        "sequences": manifests,
    }
    atomic_write_json(args.output_dir / "conversion_manifest.json", aggregate)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(
            "\nInterrupted safely. Re-run the same command to continue from the "
            "last committed frame.",
            file=sys.stderr,
        )
        raise SystemExit(130)
