from __future__ import annotations

import itertools
import json
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class GeffPointData:
    points_tzyx: np.ndarray
    node_ids: np.ndarray
    scale_tzyx: tuple[float, float, float, float]


def _array_metadata(path: Path) -> dict[str, object]:
    metadata_path = Path(path) / "zarr.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Zarr metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("zarr_format") != 3 or metadata.get("node_type") != "array":
        raise ValueError(f"Expected a Zarr v3 array: {path}")
    return metadata


def _numpy_dtype(metadata: dict[str, object]) -> np.dtype:
    dtype = np.dtype(str(metadata["data_type"]))
    for codec in metadata.get("codecs", []):
        if codec.get("name") != "bytes":
            continue
        endian = codec.get("configuration", {}).get("endian")
        if endian == "little":
            dtype = dtype.newbyteorder("<")
        elif endian == "big":
            dtype = dtype.newbyteorder(">")
    return dtype


def _decode_chunk_bytes(raw: bytes, metadata: dict[str, object]) -> bytes:
    decoded = raw
    for codec in reversed(metadata.get("codecs", [])):
        name = codec.get("name")
        configuration = codec.get("configuration", {})
        if name == "bytes":
            continue
        if name == "zstd":
            from numcodecs import Zstd

            decoded = Zstd().decode(decoded)
            continue
        if name == "blosc":
            from numcodecs import Blosc

            shuffle_name = str(configuration.get("shuffle", "noshuffle"))
            shuffle = {
                "noshuffle": Blosc.NOSHUFFLE,
                "shuffle": Blosc.SHUFFLE,
                "bitshuffle": Blosc.BITSHUFFLE,
            }.get(shuffle_name, Blosc.NOSHUFFLE)
            decoded = Blosc(
                cname=str(configuration.get("cname", "zstd")),
                clevel=int(configuration.get("clevel", 1)),
                shuffle=shuffle,
                blocksize=int(configuration.get("blocksize", 0)),
            ).decode(decoded)
            continue
        raise ValueError(f"Unsupported Zarr v3 codec: {name}")
    return bytes(decoded)


def _chunk_shape(metadata: dict[str, object]) -> tuple[int, ...]:
    return tuple(
        int(value) for value in metadata["chunk_grid"]["configuration"]["chunk_shape"]
    )


def _decode_chunk(
    array_path: Path,
    metadata: dict[str, object],
    indices: tuple[int, ...],
) -> np.ndarray | None:
    separator = str(
        metadata.get("chunk_key_encoding", {})
        .get("configuration", {})
        .get("separator", "/")
    )
    if separator == "/":
        path = Path(array_path) / "c" / Path(*(str(index) for index in indices))
    else:
        path = Path(array_path) / (
            "c" + separator + separator.join(str(index) for index in indices)
        )
    if not path.is_file():
        return None
    decoded = _decode_chunk_bytes(path.read_bytes(), metadata)
    dtype = _numpy_dtype(metadata)
    values = np.frombuffer(decoded, dtype=dtype)
    full_chunk_shape = _chunk_shape(metadata)
    array_shape = tuple(int(value) for value in metadata["shape"])
    actual_shape = tuple(
        min(chunk_size, array_size - index * chunk_size)
        for array_size, chunk_size, index in zip(array_shape, full_chunk_shape, indices)
    )
    if values.size == math.prod(full_chunk_shape):
        return values.reshape(full_chunk_shape)
    if values.size == math.prod(actual_shape):
        return values.reshape(actual_shape)
    raise ValueError(
        f"Zarr chunk {path} has {values.size} values; expected "
        f"{math.prod(actual_shape)} or {math.prod(full_chunk_shape)}."
    )


def read_zarr_v3_array(path: Path) -> np.ndarray:
    array_path = Path(path)
    metadata = _array_metadata(array_path)
    shape = tuple(int(value) for value in metadata["shape"])
    chunks = _chunk_shape(metadata)
    fill_value = metadata.get("fill_value", 0)
    result = np.full(shape, fill_value, dtype=_numpy_dtype(metadata))
    chunk_counts = tuple(math.ceil(size / chunk) for size, chunk in zip(shape, chunks))
    for indices in itertools.product(*(range(count) for count in chunk_counts)):
        decoded = _decode_chunk(array_path, metadata, tuple(indices))
        if decoded is None:
            continue
        slices = tuple(
            slice(index * chunk, min(size, (index + 1) * chunk))
            for index, size, chunk in zip(indices, shape, chunks)
        )
        target_shape = tuple(value.stop - value.start for value in slices)
        result[slices] = decoded[tuple(slice(0, size) for size in target_shape)]
    return result


def biohub_zarr_shape(source_zarr: Path) -> tuple[int, int, int, int]:
    metadata = _array_metadata(Path(source_zarr) / "0")
    shape = tuple(int(value) for value in metadata["shape"])
    if len(shape) != 4:
        raise ValueError(f"Expected TZYX Biohub data, found shape {shape}.")
    return shape


def biohub_zarr_scale(source_zarr: Path) -> tuple[float, float, float, float]:
    metadata_path = Path(source_zarr) / "zarr.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            multiscales = metadata.get("attributes", {}).get("multiscales", [])
            for multiscale in multiscales:
                for dataset in multiscale.get("datasets", []):
                    if str(dataset.get("path")) != "0":
                        continue
                    for transformation in dataset.get(
                        "coordinateTransformations", []
                    ):
                        if transformation.get("type") == "scale":
                            scale = tuple(
                                float(value) for value in transformation.get("scale", [])
                            )
                            if len(scale) == 4:
                                return scale
        except Exception:
            pass
    return 1.0, 1.625, 0.40625, 0.40625


def read_biohub_zarr_frame(source_zarr: Path, timepoint: int) -> np.ndarray:
    array_path = Path(source_zarr) / "0"
    metadata = _array_metadata(array_path)
    shape = tuple(int(value) for value in metadata["shape"])
    chunks = _chunk_shape(metadata)
    if len(shape) != 4 or len(chunks) != 4:
        raise ValueError(f"Expected a four dimensional TZYX Zarr array: {array_path}")
    if timepoint < 0 or timepoint >= shape[0]:
        raise IndexError(f"Timepoint {timepoint} is outside 0 through {shape[0] - 1}.")

    result = np.full(
        shape[1:], metadata.get("fill_value", 0), dtype=_numpy_dtype(metadata)
    )
    time_chunk = timepoint // chunks[0]
    local_time = timepoint % chunks[0]
    spatial_counts = tuple(
        math.ceil(size / chunk) for size, chunk in zip(shape[1:], chunks[1:])
    )
    for spatial_indices in itertools.product(
        *(range(count) for count in spatial_counts)
    ):
        indices = (time_chunk, *spatial_indices)
        decoded = _decode_chunk(array_path, metadata, indices)
        if decoded is None or local_time >= decoded.shape[0]:
            continue
        slices = tuple(
            slice(index * chunk, min(size, (index + 1) * chunk))
            for index, size, chunk in zip(spatial_indices, shape[1:], chunks[1:])
        )
        target_shape = tuple(value.stop - value.start for value in slices)
        result[slices] = decoded[
            (local_time, *[slice(0, size) for size in target_shape])
        ]
    return np.asarray(result)


def read_geff_points(geff_path: Path) -> GeffPointData:
    path = Path(geff_path)
    root = json.loads((path / "zarr.json").read_text(encoding="utf-8"))
    geff = root.get("attributes", {}).get("geff", {})
    axes = geff.get("axes", [])
    axis_scales = {
        str(axis.get("name")): float(axis.get("scale") or 1.0) for axis in axes
    }
    node_ids = np.asarray(read_zarr_v3_array(path / "nodes" / "ids"), dtype=np.uint64)
    values = {
        name: np.asarray(
            read_zarr_v3_array(path / "nodes" / "props" / name / "values"),
            dtype=np.int64,
        )
        for name in ("t", "z", "y", "x")
    }
    lengths = {len(node_ids), *(len(values[name]) for name in values)}
    if len(lengths) != 1:
        raise ValueError("GEFF node ids and TZYX properties have different lengths.")
    points = np.column_stack([values[name] for name in ("t", "z", "y", "x")]).astype(
        np.float32,
        copy=False,
    )
    return GeffPointData(
        points_tzyx=points,
        node_ids=node_ids,
        scale_tzyx=tuple(axis_scales.get(name, 1.0) for name in ("t", "z", "y", "x")),
    )


def ensure_biohub_tiff_sequence(
    source_zarr: Path,
    output_directory: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> list[Path]:
    import tifffile

    source = Path(source_zarr)
    output = Path(output_directory)
    frame_count, _z, _y, _x = biohub_zarr_shape(source)
    _time_scale, z_scale, y_scale, x_scale = biohub_zarr_scale(source)
    output.mkdir(parents=True, exist_ok=True)
    prefix = source.stem
    paths = [
        output / f"{prefix}_ZYX_uint16_lossless_deflate_t{frame:03d}.tif"
        for frame in range(frame_count)
    ]
    existing_manifest_path = output / "TIFF_EXPORT_MANIFEST.json"
    existing_reports: dict[int, dict[str, object]] = {}

    for frame, destination in enumerate(paths):
        volume: np.ndarray | None = None
        if destination.is_file() and destination.stat().st_size > 0:
            try:
                volume = read_biohub_zarr_frame(source, frame)
                decoded = np.asarray(tifffile.imread(destination))
                if np.array_equal(decoded, volume):
                    existing_reports[frame] = {
                        "sample": prefix,
                        "timepoint": frame,
                        "output": str(destination),
                        "shape_zyx": list(volume.shape),
                        "dtype": str(volume.dtype),
                        "minimum": int(volume.min()),
                        "maximum": int(volume.max()),
                        "mean": float(volume.mean()),
                        "bytes": destination.stat().st_size,
                        "status": "VERIFIED_EXISTING",
                    }
                    if progress is not None:
                        progress(frame + 1, frame_count)
                    continue
            except Exception:
                volume = None
        if volume is None:
            volume = read_biohub_zarr_frame(source, frame)
        partial = destination.with_name(
            f".{destination.name}.{uuid.uuid4().hex}.partial"
        )
        try:
            tifffile.imwrite(
                partial,
                volume,
                photometric="minisblack",
                ome=True,
                metadata={
                    "axes": "ZYX",
                    "PhysicalSizeX": x_scale,
                    "PhysicalSizeXUnit": "µm",
                    "PhysicalSizeY": y_scale,
                    "PhysicalSizeYUnit": "µm",
                    "PhysicalSizeZ": z_scale,
                    "PhysicalSizeZUnit": "µm",
                },
                compression="zlib",
            )
            decoded = np.asarray(tifffile.imread(partial))
            if not np.array_equal(decoded, volume):
                raise RuntimeError(f"TIFF verification failed for frame {frame}.")
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
        existing_reports[frame] = {
            "sample": prefix,
            "timepoint": frame,
            "output": str(destination),
            "shape_zyx": list(volume.shape),
            "dtype": str(volume.dtype),
            "minimum": int(volume.min()),
            "maximum": int(volume.max()),
            "mean": float(volume.mean()),
            "bytes": destination.stat().st_size,
            "status": "PASS",
        }
        if progress is not None:
            progress(frame + 1, frame_count)

    manifest = {
        "schema": "biohub_lossless_tiff_export_v1",
        "sample": prefix,
        "split": "train",
        "source_zarr": str(source),
        "source_shape_tzyx": list(biohub_zarr_shape(source)),
        "exported_interval": [0, frame_count - 1],
        "exported_frames": frame_count,
        "axes_per_tiff": "ZYX",
        "dtype": "uint16",
        "compression": "lossless_deflate_ome_tiff",
        "physical_size_zyx_um": [z_scale, y_scale, x_scale],
        "total_bytes": sum(path.stat().st_size for path in paths),
        "frames": [existing_reports[index] for index in sorted(existing_reports)],
        "status": "PASS",
    }
    temporary_manifest = existing_manifest_path.with_name(
        f".{existing_manifest_path.name}.{uuid.uuid4().hex}.partial"
    )
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(existing_manifest_path)
    return paths
