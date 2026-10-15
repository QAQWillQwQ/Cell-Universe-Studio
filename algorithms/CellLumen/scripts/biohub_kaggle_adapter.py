#!/usr/bin/env python3
"""Stream Biohub Zarr v3 samples into the optional Cell Lumen shadow path.

This adapter deliberately leaves the established TIFF and Cell Universe entry
points unchanged.  It reads exactly one TZYX chunk at a time, presents that ZYX
frame to the existing C++ detector as a transient TIFF, and records the source
Zarr reference so later temporal features can return to the original pixels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import tifffile
import zarr


VOXEL_SCALE_TZYX = (1.0, 1.625, 0.40625, 0.40625)
REQUIRED_SHADOW_FILES = (
    "split_labels.tif",
    "merged_labels.tif",
    "foreground.tif",
    "contours.tif",
    "candidates.csv",
    "conflicts.csv",
    "candidate_rle.csv",
    "same_frame_pair_features.csv",
    "metadata.csv",
)


def image_array(sample: Path):
    sample = sample.resolve()
    if sample.suffix != ".zarr" or not sample.is_dir():
        raise ValueError(f"Expected a Biohub .zarr sample directory: {sample}")
    array = zarr.open_array(sample / "0", mode="r")
    if array.ndim != 4:
        raise ValueError(f"Expected TZYX data, found shape {array.shape}")
    if np.dtype(array.dtype) != np.dtype(np.uint16):
        raise TypeError(f"Expected uint16 Biohub pixels, found {array.dtype}")
    return array


def image_metadata(sample: Path) -> dict[str, object]:
    root = json.loads((sample / "zarr.json").read_text())
    array = json.loads((sample / "0" / "zarr.json").read_text())
    multiscale = root["attributes"]["multiscales"][0]
    axes = tuple(axis["name"] for axis in multiscale["axes"])
    scale = tuple(
        multiscale["datasets"][0]["coordinateTransformations"][0]["scale"]
    )
    return {
        "sample": sample.stem,
        "path": str(sample.resolve()),
        "axes": axes,
        "shape": tuple(array["shape"]),
        "dtype": array["data_type"],
        "chunk_shape": tuple(array["chunk_grid"]["configuration"]["chunk_shape"]),
        "codecs": array["codecs"],
        "scale": scale,
        "image_statistics": root["attributes"].get("image_statistics", {}),
    }


def read_geff(geff: Path) -> dict[str, object]:
    geff = geff.resolve()
    if not geff.is_dir():
        raise FileNotFoundError(f"GEFF directory not found: {geff}")
    metadata = json.loads((geff / "zarr.json").read_text())["attributes"]["geff"]
    ids = np.asarray(zarr.open_array(geff / "nodes" / "ids", mode="r")[:])
    props = {
        name: np.asarray(
            zarr.open_array(geff / "nodes" / "props" / name / "values", mode="r")[:]
        )
        for name in ("t", "z", "y", "x")
    }
    edges = np.asarray(zarr.open_array(geff / "edges" / "ids", mode="r")[:])
    return {
        "metadata": metadata,
        "ids": ids,
        "t": props["t"],
        "z": props["z"],
        "y": props["y"],
        "x": props["x"],
        "edges": edges,
    }


def audit_dataset(dataset: Path) -> dict[str, object]:
    dataset = dataset.resolve()
    train = sorted((dataset / "train").glob("*.zarr"))
    test = sorted((dataset / "test").glob("*.zarr"))
    if not train or not test:
        raise FileNotFoundError(f"Biohub train/test samples not found under {dataset}")

    shapes: Counter[tuple[int, ...]] = Counter()
    chunks: Counter[tuple[int, ...]] = Counter()
    dtypes: Counter[str] = Counter()
    scales: Counter[tuple[float, ...]] = Counter()
    embryos: Counter[str] = Counter()
    missing_chunks: list[dict[str, object]] = []
    graph_failures: list[dict[str, object]] = []
    annotated_nodes = 0
    estimated_nodes = 0
    edges_total = 0

    for sample in train:
        metadata = image_metadata(sample)
        shape = tuple(int(v) for v in metadata["shape"])
        chunk = tuple(int(v) for v in metadata["chunk_shape"])
        shapes[shape] += 1
        chunks[chunk] += 1
        dtypes[str(metadata["dtype"])] += 1
        scales[tuple(float(v) for v in metadata["scale"])] += 1
        embryos[sample.stem.split("_", 1)[0]] += 1
        expected_chunks = math.prod(math.ceil(s / c) for s, c in zip(shape, chunk))
        actual_chunks = sum(1 for item in (sample / "0" / "c").rglob("*") if item.is_file())
        if actual_chunks != expected_chunks:
            missing_chunks.append(
                {"sample": sample.stem, "actual": actual_chunks, "expected": expected_chunks}
            )

        geff_path = sample.with_suffix(".geff")
        try:
            graph = read_geff(geff_path)
            ids = graph["ids"]
            edges = graph["edges"]
            props = [graph[name] for name in ("t", "z", "y", "x")]
            if any(len(prop) != len(ids) for prop in props) or edges.ndim != 2 or edges.shape[1] != 2:
                raise ValueError("GEFF array shapes disagree")
            known = set(int(value) for value in ids)
            if edges.size and not set(int(value) for value in edges.reshape(-1)).issubset(known):
                raise ValueError("GEFF edge references an unknown node")
            id_to_t = {int(node): int(t) for node, t in zip(ids, graph["t"])}
            if any(id_to_t[int(a)] >= id_to_t[int(b)] for a, b in edges):
                raise ValueError("GEFF edge does not point forward in time")
            annotated_nodes += len(ids)
            edges_total += len(edges)
            estimated_nodes += int(
                graph["metadata"]["extra"]["estimated_number_of_nodes"]
            )
        except Exception as exc:
            graph_failures.append({"sample": sample.stem, "error": str(exc)})

    train_ids = {path.stem for path in train}
    test_ids = {path.stem for path in test}
    return {
        "dataset": str(dataset),
        "train_samples": len(train),
        "train_geff": len(list((dataset / "train").glob("*.geff"))),
        "visible_test_samples": len(test),
        "embryos": dict(sorted(embryos.items())),
        "shape_counts": {str(key): value for key, value in shapes.items()},
        "chunk_counts": {str(key): value for key, value in chunks.items()},
        "dtype_counts": dict(dtypes),
        "scale_counts": {str(key): value for key, value in scales.items()},
        "annotated_nodes": annotated_nodes,
        "estimated_nodes": estimated_nodes,
        "annotation_fraction": annotated_nodes / max(1, estimated_nodes),
        "annotated_edges": edges_total,
        "visible_test_ids": sorted(test_ids),
        "visible_test_copied_from_train": sorted(test_ids & train_ids),
        "missing_image_chunks": missing_chunks,
        "graph_failures": graph_failures,
        "status": "PASS" if not missing_chunks and not graph_failures else "FAIL",
    }


def write_frame_tiff(sample: Path, timepoint: int, output: Path) -> dict[str, object]:
    array = image_array(sample)
    if timepoint < 0 or timepoint >= array.shape[0]:
        raise IndexError(f"Timepoint {timepoint} outside T={array.shape[0]}")
    volume = np.asarray(array[timepoint])
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    try:
        tifffile.imwrite(
            partial,
            volume,
            photometric="minisblack",
            ome=True,
            metadata={
                "axes": "ZYX",
                "PhysicalSizeX": VOXEL_SCALE_TZYX[3],
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": VOXEL_SCALE_TZYX[2],
                "PhysicalSizeYUnit": "µm",
                "PhysicalSizeZ": VOXEL_SCALE_TZYX[1],
                "PhysicalSizeZUnit": "µm",
            },
            compression="zlib",
        )
        decoded = np.asarray(tifffile.imread(partial))
        if not np.array_equal(decoded, volume):
            raise RuntimeError(f"TIFF round trip changed pixels: {partial}")
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return {
        "sample": sample.stem,
        "timepoint": timepoint,
        "output": str(output),
        "shape_zyx": list(volume.shape),
        "dtype": str(volume.dtype),
        "minimum": int(volume.min()),
        "maximum": int(volume.max()),
        "mean": float(volume.mean()),
        "status": "PASS",
    }


def export_frame_range(args: argparse.Namespace) -> dict[str, object]:
    sample = args.sample.resolve()
    array = image_array(sample)
    first = args.first_frame
    last = array.shape[0] - 1 if args.last_frame is None else args.last_frame
    if first < 0 or last < first or last >= array.shape[0]:
        raise ValueError(f"Invalid frame interval {first}..{last} for T={array.shape[0]}")
    output_dir = args.output_dir.resolve() / args.split / sample.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, object]] = []
    for timepoint in range(first, last + 1):
        output = output_dir / (
            f"{sample.stem}_ZYX_uint16_lossless_deflate_t{timepoint:03d}.tif"
        )
        if args.resume and output.is_file():
            source = np.asarray(array[timepoint])
            try:
                decoded = np.asarray(tifffile.imread(output))
                matches = np.array_equal(decoded, source)
            except Exception:
                matches = False
            if matches:
                reports.append(
                    {
                        "sample": sample.stem,
                        "timepoint": timepoint,
                        "output": str(output),
                        "bytes": output.stat().st_size,
                        "status": "VERIFIED_EXISTING",
                    }
                )
                continue
            print(f"[Biohub TIFF export] replacing invalid partial result: {output}")
        print(f"[Biohub TIFF export] {sample.stem}: t={timepoint}/{last}")
        report = write_frame_tiff(sample, timepoint, output)
        report["bytes"] = output.stat().st_size
        reports.append(report)
    manifest = {
        "schema": "biohub_lossless_tiff_export_v1",
        "sample": sample.stem,
        "split": args.split,
        "source_zarr": str(sample),
        "source_shape_tzyx": list(array.shape),
        "exported_interval": [first, last],
        "exported_frames": len(reports),
        "axes_per_tiff": "ZYX",
        "dtype": "uint16",
        "compression": "lossless_deflate_ome_tiff",
        "physical_size_zyx_um": list(VOXEL_SCALE_TZYX[1:]),
        "total_bytes": sum(int(report["bytes"]) for report in reports),
        "frames": reports,
        "status": "PASS",
    }
    manifest_path = output_dir / "TIFF_EXPORT_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["manifest"] = str(manifest_path)
    return manifest


def atomic_write_text(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def write_dataset_export_index(
    output_dir: Path,
    dataset: Path,
    rows: list[dict[str, object]],
    first: int,
    last: int,
    free_bytes_at_start: int,
    status: str,
) -> None:
    fieldnames = (
        "split",
        "sample",
        "source_zarr",
        "output_directory",
        "first_frame",
        "last_frame",
        "frame_count",
        "total_bytes",
        "manifest",
        "status",
        "error",
    )
    csv_path = output_dir / "BIOHUB_TIFF_EXPORT_INDEX.csv"
    csv_temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with csv_temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in rows)
    csv_temporary.replace(csv_path)

    payload = {
        "schema": "biohub_lossless_tiff_dataset_export_v1",
        "source_dataset": str(dataset),
        "output_root": str(output_dir),
        "deterministic_layout": "{split}/{sample}/{sample}_ZYX_uint16_lossless_deflate_tNNN.tif",
        "exported_interval": [first, last],
        "sample_rows": len(rows),
        "passed_samples": sum(row.get("status") == "PASS" for row in rows),
        "failed_samples": sum(row.get("status") == "FAIL" for row in rows),
        "total_tiff_frames": sum(int(row.get("frame_count", 0)) for row in rows),
        "total_tiff_bytes": sum(int(row.get("total_bytes", 0)) for row in rows),
        "free_bytes_at_start": free_bytes_at_start,
        "free_bytes_now": shutil.disk_usage(output_dir).free,
        "index_csv": str(csv_path),
        "status": status,
        "samples": rows,
    }
    atomic_write_text(
        output_dir / "BIOHUB_TIFF_EXPORT_INDEX.json",
        json.dumps(payload, indent=2) + "\n",
    )


def export_dataset(args: argparse.Namespace) -> dict[str, object]:
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    samples: list[tuple[str, Path]] = []
    for split in args.splits:
        split_samples = sorted((dataset / split).glob("*.zarr"))
        if not split_samples:
            raise FileNotFoundError(f"No .zarr samples found in {dataset / split}")
        samples.extend((split, sample) for sample in split_samples)

    first = args.first_frame
    last = args.last_frame
    if first < 0 or last < first:
        raise ValueError(f"Invalid frame interval {first}..{last}")
    first_array = image_array(samples[0][1])
    if last >= first_array.shape[0]:
        raise ValueError(f"Last frame {last} outside T={first_array.shape[0]}")

    frame_count = last - first + 1
    raw_frame_bytes = math.prod(first_array.shape[1:]) * np.dtype(first_array.dtype).itemsize
    raw_budget = math.ceil(len(samples) * frame_count * raw_frame_bytes * 1.02)
    reserve_bytes = math.ceil(args.min_free_gib * (2**30))
    free_at_start = shutil.disk_usage(output_dir).free
    if free_at_start < raw_budget + reserve_bytes:
        raise RuntimeError(
            "Insufficient safe free space: "
            f"free={free_at_start / 2**30:.2f} GiB, "
            f"conservative export budget={raw_budget / 2**30:.2f} GiB, "
            f"required reserve={args.min_free_gib:.2f} GiB"
        )

    readme = (
        "Biohub lossless TIFF visualization export\n\n"
        "Directory mapping:\n"
        "  {split}/{sample}/{sample}_ZYX_uint16_lossless_deflate_tNNN.tif\n\n"
        "The split and sample directory names exactly match the source Kaggle "
        "Zarr location. Each sample directory contains TIFF_EXPORT_MANIFEST.json.\n"
        "BIOHUB_TIFF_EXPORT_INDEX.csv and .json map every output back to its "
        "absolute source Zarr path. Existing TIFFs are decoded and compared "
        "pixel-for-pixel before resume skips them.\n"
    )
    atomic_write_text(output_dir / "README.txt", readme)

    rows: list[dict[str, object]] = []
    for index, (split, sample) in enumerate(samples, start=1):
        free_now = shutil.disk_usage(output_dir).free
        if free_now < reserve_bytes:
            write_dataset_export_index(
                output_dir, dataset, rows, first, last, free_at_start, "STOPPED_LOW_SPACE"
            )
            raise RuntimeError(
                f"Stopped before {sample.stem}: free space fell below "
                f"the {args.min_free_gib:.2f} GiB reserve"
            )
        print(
            f"[Biohub dataset export] {index}/{len(samples)} "
            f"{split}/{sample.stem}; free={free_now / 2**30:.2f} GiB"
        )
        namespace = argparse.Namespace(
            sample=sample,
            output_dir=output_dir,
            split=split,
            first_frame=first,
            last_frame=last,
            resume=args.resume,
        )
        row: dict[str, object] = {
            "split": split,
            "sample": sample.stem,
            "source_zarr": str(sample.resolve()),
            "output_directory": str((output_dir / split / sample.stem).resolve()),
            "first_frame": first,
            "last_frame": last,
            "frame_count": 0,
            "total_bytes": 0,
            "manifest": "",
            "status": "FAIL",
            "error": "",
        }
        try:
            report = export_frame_range(namespace)
            row.update(
                {
                    "frame_count": report["exported_frames"],
                    "total_bytes": report["total_bytes"],
                    "manifest": report["manifest"],
                    "status": "PASS",
                }
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        current_status = "RUNNING" if row["status"] == "PASS" else "FAIL"
        write_dataset_export_index(
            output_dir, dataset, rows, first, last, free_at_start, current_status
        )
        if row["status"] != "PASS":
            raise RuntimeError(f"Failed to export {split}/{sample.stem}: {row['error']}")

    write_dataset_export_index(
        output_dir, dataset, rows, first, last, free_at_start, "PASS"
    )
    return {
        "dataset": str(dataset),
        "output_dir": str(output_dir),
        "samples": len(rows),
        "frames_per_sample": frame_count,
        "total_frames": sum(int(row["frame_count"]) for row in rows),
        "total_bytes": sum(int(row["total_bytes"]) for row in rows),
        "free_gib_at_start": free_at_start / 2**30,
        "free_gib_at_end": shutil.disk_usage(output_dir).free / 2**30,
        "status": "PASS",
    }


def read_key_value_csv(path: Path) -> dict[str, str]:
    with path.open(newline="") as handle:
        return {row["key"]: row["value"] for row in csv.DictReader(handle)}


def write_key_value_csv(path: Path, values: dict[str, str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("key", "value"))
        writer.writeheader()
        writer.writerows({"key": key, "value": value} for key, value in values.items())
    temporary.replace(path)


def shadow_complete(path: Path) -> bool:
    return all((path / name).is_file() for name in REQUIRED_SHADOW_FILES)


def run_shadow(args: argparse.Namespace) -> dict[str, object]:
    sample = args.sample.resolve()
    array = image_array(sample)
    first = args.first_frame
    last = array.shape[0] - 1 if args.last_frame is None else args.last_frame
    if first < 0 or last < first or last >= array.shape[0]:
        raise ValueError(f"Invalid frame interval {first}..{last} for T={array.shape[0]}")
    binary = args.celluniverse.resolve()
    config = args.config.resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"Cell Universe binary not found: {binary}")
    if not config.is_file():
        raise FileNotFoundError(f"Cell Lumen config not found: {config}")

    output = args.output_dir.resolve() / sample.stem
    output.mkdir(parents=True, exist_ok=True)
    frame_reports: list[dict[str, object]] = []
    keep_dir = output / "source_tiff" if args.keep_tiffs else None
    if keep_dir is not None:
        keep_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="biohub_cell_lumen_") as temporary:
        temporary_dir = Path(temporary)
        for timepoint in range(first, last + 1):
            frame_name = f"t{timepoint:03d}"
            artifact = output / "cell_lumen_shadow" / frame_name
            if args.resume and shadow_complete(artifact):
                frame_reports.append(
                    {"frame": frame_name, "artifact": str(artifact), "status": "SKIPPED_EXISTING"}
                )
                continue
            tiff_path = (keep_dir if keep_dir is not None else temporary_dir) / f"{frame_name}.tif"
            print(f"[Biohub adapter] {sample.stem} frame {timepoint}/{last}: decode one Zarr chunk")
            frame_report = write_frame_tiff(sample, timepoint, tiff_path)
            command = [
                str(binary),
                "--cell-lumen-shadow",
                str(tiff_path),
                str(output),
                str(config),
            ]
            completed = subprocess.run(command, text=True, capture_output=True)
            log_path = output / f"{frame_name}_cell_lumen.log"
            log_path.write_text(completed.stdout + completed.stderr)
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Cell Lumen failed for {sample.stem} {frame_name}; see {log_path}"
                )
            if not shadow_complete(artifact):
                raise RuntimeError(f"Incomplete shadow artifact: {artifact}")

            metadata_path = artifact / "metadata.csv"
            metadata = read_key_value_csv(metadata_path)
            metadata.update(
                {
                    "source_dataset": sample.stem,
                    "source_zarr": str(sample),
                    "source_timepoint": str(timepoint),
                    "source_axes": "TZYX",
                    "source_scale_tzyx": ";".join(str(v) for v in VOXEL_SCALE_TZYX),
                    "transient_tiff": "0" if keep_dir is not None else "1",
                }
            )
            write_key_value_csv(metadata_path, metadata)
            frame_report.update(
                {"frame": frame_name, "artifact": str(artifact), "log": str(log_path)}
            )
            frame_reports.append(frame_report)

    manifest = {
        "schema": "biohub_cell_lumen_shadow_v1",
        "sample": sample.stem,
        "source_zarr": str(sample),
        "source_shape_tzyx": list(array.shape),
        "source_dtype": str(array.dtype),
        "voxel_scale_tzyx": list(VOXEL_SCALE_TZYX),
        "frame_interval": [first, last],
        "celluniverse": str(binary),
        "config": str(config),
        "initial_csv_used": False,
        "legacy_entry_point_changed": False,
        "frames": frame_reports,
        "status": "PASS",
    }
    manifest_path = output / "biohub_shadow_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["manifest"] = str(manifest_path)
    return manifest


def run_final_cells(args: argparse.Namespace) -> dict[str, object]:
    """Run the same --cell-lumen CSV entry point used by Cell Genesis Studio.

    Shadow candidates intentionally preserve more hypotheses and recompute
    connected-component centers.  This separate adapter is required whenever a
    parameter, such as center-seed blending, changes only the final Cell Lumen
    output.  Keeping both runners prevents conclusions from the wrong layer.
    """
    sample = args.sample.resolve()
    array = image_array(sample)
    first = args.first_frame
    last = array.shape[0] - 1 if args.last_frame is None else args.last_frame
    if first < 0 or last < first or last >= array.shape[0]:
        raise ValueError(f"Invalid frame interval {first}..{last} for T={array.shape[0]}")
    binary = args.celluniverse.resolve()
    config = args.config.resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"Cell Universe binary not found: {binary}")
    if not config.is_file():
        raise FileNotFoundError(f"Cell Lumen config not found: {config}")

    output = args.output_dir.resolve() / sample.stem
    csv_dir = output / "final_cells"
    csv_dir.mkdir(parents=True, exist_ok=True)
    frame_reports: list[dict[str, object]] = []
    environment = os.environ.copy()
    environment["CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF"] = "1"

    with tempfile.TemporaryDirectory(prefix="biohub_cell_lumen_final_") as temporary:
        temporary_dir = Path(temporary)
        for timepoint in range(first, last + 1):
            frame_name = f"t{timepoint:03d}"
            csv_path = csv_dir / f"{frame_name}.csv"
            log_path = output / f"{frame_name}_final_cell_lumen.log"
            if args.resume and csv_path.is_file() and csv_path.stat().st_size > 0:
                frame_reports.append(
                    {
                        "frame": frame_name,
                        "csv": str(csv_path),
                        "log": str(log_path),
                        "status": "SKIPPED_EXISTING",
                    }
                )
                continue
            tiff_path = temporary_dir / f"{frame_name}.tif"
            print(f"[Biohub final adapter] {sample.stem} frame {timepoint}/{last}")
            frame_report = write_frame_tiff(sample, timepoint, tiff_path)
            command = [
                str(binary),
                "--cell-lumen",
                str(tiff_path),
                str(output),
                str(config),
                str(csv_path),
            ]
            completed = subprocess.run(
                command,
                text=True,
                capture_output=True,
                env=environment,
            )
            log_path.write_text(completed.stdout + completed.stderr)
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Final Cell Lumen failed for {sample.stem} {frame_name}; see {log_path}"
                )
            if not csv_path.is_file() or csv_path.stat().st_size == 0:
                raise RuntimeError(f"Final Cell Lumen did not write CSV: {csv_path}")
            with csv_path.open(newline="") as handle:
                rows = sum(1 for _ in csv.DictReader(handle))
            frame_report.update(
                {
                    "frame": frame_name,
                    "csv": str(csv_path),
                    "log": str(log_path),
                    "detected_cells": rows,
                }
            )
            frame_reports.append(frame_report)

    manifest = {
        "schema": "biohub_cell_lumen_final_csv_v1",
        "sample": sample.stem,
        "source_zarr": str(sample),
        "source_shape_tzyx": list(array.shape),
        "source_dtype": str(array.dtype),
        "voxel_scale_tzyx": list(VOXEL_SCALE_TZYX),
        "frame_interval": [first, last],
        "celluniverse": str(binary),
        "config": str(config),
        "initial_csv_used": False,
        "entry_point": "--cell-lumen",
        "frames": frame_reports,
        "status": "PASS",
    }
    manifest_path = output / "biohub_final_cells_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["manifest"] = str(manifest_path)
    return manifest


def projected_preview(
    sample: Path,
    geff: Path | None,
    candidates: Path | None,
    timepoint: int,
    output: Path,
) -> dict[str, object]:
    import matplotlib.pyplot as plt

    array = image_array(sample)
    if timepoint < 0 or timepoint >= array.shape[0]:
        raise IndexError(f"Timepoint {timepoint} outside T={array.shape[0]}")
    volume = np.asarray(array[timepoint])
    low, high = np.quantile(volume, (0.01, 0.999))
    dz, dy, dx = VOXEL_SCALE_TZYX[1:]
    points = np.empty((0, 3), dtype=np.float64)
    if geff is not None:
        graph = read_geff(geff)
        selected = graph["t"] == timepoint
        points = np.column_stack((graph["z"][selected], graph["y"][selected], graph["x"][selected]))
    candidate_points = np.empty((0, 3), dtype=np.float64)
    if candidates is not None:
        with candidates.open(newline="") as handle:
            rows = [
                row
                for row in csv.DictReader(handle)
                if row["hypothesis"] == "split"
                and row["is_primary_component"] == "1"
            ]
        candidate_points = np.asarray(
            [
                [
                    float(row["center_z_voxel"]),
                    float(row["center_y"]),
                    float(row["center_x"]),
                ]
                for row in rows
            ],
            dtype=np.float64,
        ).reshape((-1, 3))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    axes[0].imshow(volume.max(axis=0), cmap="gray", vmin=low, vmax=high, extent=(0, volume.shape[2]*dx, volume.shape[1]*dy, 0))
    axes[0].set(title="XY maximum projection", xlabel="x (um)", ylabel="y (um)")
    axes[1].imshow(volume.max(axis=1), cmap="gray", vmin=low, vmax=high, extent=(0, volume.shape[2]*dx, volume.shape[0]*dz, 0), aspect="auto")
    axes[1].set(title="XZ maximum projection", xlabel="x (um)", ylabel="z (um)")
    axes[2].imshow(volume.max(axis=2), cmap="gray", vmin=low, vmax=high, extent=(0, volume.shape[1]*dy, volume.shape[0]*dz, 0), aspect="auto")
    axes[2].set(title="YZ maximum projection", xlabel="y (um)", ylabel="z (um)")
    if len(points):
        z, y, x = points.T
        axes[0].scatter(x*dx, y*dy, s=28, facecolors="none", edgecolors="#ff3b30", linewidths=1.2)
        axes[1].scatter(x*dx, z*dz, s=28, facecolors="none", edgecolors="#ff3b30", linewidths=1.2)
        axes[2].scatter(y*dy, z*dz, s=28, facecolors="none", edgecolors="#ff3b30", linewidths=1.2)
    if len(candidate_points):
        z, y, x = candidate_points.T
        axes[0].scatter(x*dx, y*dy, s=8, c="#00e5ff", alpha=0.65)
        axes[1].scatter(x*dx, z*dz, s=8, c="#00e5ff", alpha=0.65)
        axes[2].scatter(y*dy, z*dz, s=8, c="#00e5ff", alpha=0.65)
    fig.suptitle(
        f"{sample.stem}, t={timepoint}, sparse GEFF={len(points)}, "
        f"Cell Lumen primary={len(candidate_points)}"
    )
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)
    return {
        "output": str(output),
        "timepoint": timepoint,
        "sparse_geff_nodes": len(points),
        "cell_lumen_primary_candidates": len(candidate_points),
        "status": "PASS",
    }


def launch_napari(sample: Path, geff: Path | None) -> dict[str, object]:
    try:
        import napari
    except ImportError as exc:
        raise RuntimeError("The visualize command requires a Python environment with napari") from exc
    array = image_array(sample)
    viewer = napari.Viewer(ndisplay=3)
    viewer.add_image(
        array,
        name=sample.stem,
        colormap="gray",
        scale=VOXEL_SCALE_TZYX,
        rendering="mip",
    )
    point_count = 0
    if geff is not None:
        graph = read_geff(geff)
        points = np.column_stack((graph["t"], graph["z"], graph["y"], graph["x"]))
        point_count = len(points)
        viewer.add_points(
            points,
            name="sparse GEFF nodes",
            scale=VOXEL_SCALE_TZYX,
            size=3.0,
            face_color="transparent",
            border_color="red",
        )
    napari.run()
    return {"sample": sample.stem, "sparse_geff_nodes": point_count, "status": "CLOSED"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="Validate dataset metadata, chunks, and GEFF graphs")
    audit.add_argument("dataset", type=Path)

    info = subparsers.add_parser("info", help="Show one sample's axes, scale, shape, and codecs")
    info.add_argument("sample", type=Path)

    export = subparsers.add_parser("export-frame", help="Losslessly export one Zarr frame to TIFF")
    export.add_argument("sample", type=Path)
    export.add_argument("--timepoint", type=int, required=True)
    export.add_argument("--output", type=Path, required=True)

    export_range = subparsers.add_parser(
        "export-range", help="Losslessly export a consecutive Zarr frame interval"
    )
    export_range.add_argument("sample", type=Path)
    export_range.add_argument("--output-dir", type=Path, required=True)
    export_range.add_argument("--split", choices=("train", "test"), required=True)
    export_range.add_argument("--first-frame", type=int, default=0)
    export_range.add_argument("--last-frame", type=int)
    export_range.add_argument("--resume", action="store_true")

    export_all = subparsers.add_parser(
        "export-dataset",
        help="Losslessly export one frame interval for every train/test sample",
    )
    export_all.add_argument("dataset", type=Path)
    export_all.add_argument("--output-dir", type=Path, required=True)
    export_all.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "test"),
        default=("train", "test"),
    )
    export_all.add_argument("--first-frame", type=int, default=0)
    export_all.add_argument("--last-frame", type=int, default=19)
    export_all.add_argument("--resume", action="store_true")
    export_all.add_argument(
        "--min-free-gib",
        type=float,
        default=20.0,
        help="Stop before free disk space falls below this reserve",
    )

    shadow = subparsers.add_parser("run-shadow", help="Stream frames through C++ Cell Lumen shadow")
    shadow.add_argument("sample", type=Path)
    shadow.add_argument("--output-dir", type=Path, required=True)
    shadow.add_argument("--celluniverse", type=Path, required=True)
    shadow.add_argument("--config", type=Path, required=True)
    shadow.add_argument("--first-frame", type=int, default=0)
    shadow.add_argument("--last-frame", type=int)
    shadow.add_argument("--resume", action="store_true")
    shadow.add_argument("--keep-tiffs", action="store_true")

    final_cells = subparsers.add_parser(
        "run-final",
        help="Stream frames through the Cell Genesis Studio --cell-lumen CSV path",
    )
    final_cells.add_argument("sample", type=Path)
    final_cells.add_argument("--output-dir", type=Path, required=True)
    final_cells.add_argument("--celluniverse", type=Path, required=True)
    final_cells.add_argument("--config", type=Path, required=True)
    final_cells.add_argument("--first-frame", type=int, default=0)
    final_cells.add_argument("--last-frame", type=int)
    final_cells.add_argument("--resume", action="store_true")

    preview = subparsers.add_parser("preview", help="Save physical-scale XY/XZ/YZ projections")
    preview.add_argument("sample", type=Path)
    preview.add_argument("--geff", type=Path)
    preview.add_argument("--candidates", type=Path)
    preview.add_argument("--timepoint", type=int, default=0)
    preview.add_argument("--output", type=Path, required=True)

    visualize = subparsers.add_parser("visualize", help="Open lazy 4D Zarr plus GEFF points in napari")
    visualize.add_argument("sample", type=Path)
    visualize.add_argument("--geff", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "audit":
            result = audit_dataset(args.dataset)
        elif args.command == "info":
            result = image_metadata(args.sample)
        elif args.command == "export-frame":
            result = write_frame_tiff(args.sample, args.timepoint, args.output)
        elif args.command == "export-range":
            result = export_frame_range(args)
        elif args.command == "export-dataset":
            result = export_dataset(args)
        elif args.command == "run-shadow":
            result = run_shadow(args)
        elif args.command == "run-final":
            result = run_final_cells(args)
        elif args.command == "preview":
            result = projected_preview(
                args.sample,
                args.geff,
                args.candidates,
                args.timepoint,
                args.output,
            )
        elif args.command == "visualize":
            result = launch_napari(args.sample, args.geff)
        else:
            raise AssertionError(args.command)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=__import__("sys").stderr)
        return 1
    print(json.dumps(result, indent=2, default=lambda value: list(value) if isinstance(value, tuple) else str(value)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
