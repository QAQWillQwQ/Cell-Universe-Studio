#!/usr/bin/env python3
"""Audit likely within-nucleus duplicate centers using raw-image evidence only.

This is intentionally separate from sparse TRA acceptance.  It reproduces the
detector's geometric ``near_pairs`` definition, then measures the raw intensity
saddle between each pair.  High bridge ratios indicate two centers separated
by only a shallow brightness valley; the reported ratio bands are diagnostics,
not labels or runtime thresholds.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Iterable

import cv2
import numpy as np

from run_drosophila_full_sequence_no_gt import identity_sha256, path_mentions_ground_truth


DEFAULT_DATASET = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/"
    "Developing Drosophila Melanogaster embryo 7.08G"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_csv_ints(text: str) -> list[int]:
    values: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, stop = map(int, part.split("-", 1))
            values.extend(range(start, stop + 1))
        else:
            values.append(int(part))
    return sorted(set(values))


def read_detections(path: Path, z_scale: float) -> list[dict]:
    detections = []
    with path.open(newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            detections.append(
                {
                    "index": index,
                    "name": row["name"],
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z_raw": float(row["z"]),
                    "z_scaled": float(row["z"]) * z_scale,
                    "major_radius": float(row["majorRadius"]),
                }
            )
    return detections


def geometric_near_pairs(detections: list[dict]) -> list[tuple[int, int, float, float]]:
    """Reproduce the C++ near-pair formula from CSV-serialized centers."""
    if len(detections) < 2:
        return []
    max_radius = np.float32(max(item["major_radius"] for item in detections))
    cell_size = float(max(np.float32(4.0), np.float32(0.55) * max_radius))
    buckets: dict[tuple[int, int], list[int]] = {}
    pairs: list[tuple[int, int, float, float]] = []
    for right, detection in enumerate(detections):
        key = (
            math.floor(detection["x"] / cell_size),
            math.floor(detection["y"] / cell_size),
        )
        for gx in range(key[0] - 1, key[0] + 2):
            for gy in range(key[1] - 1, key[1] + 2):
                for left in buckets.get((gx, gy), []):
                    other = detections[left]
                    threshold32 = max(
                        np.float32(4.0),
                        np.float32(0.55)
                        * min(
                            np.float32(detection["major_radius"]),
                            np.float32(other["major_radius"]),
                        ),
                    )
                    dx = np.float32(detection["x"]) - np.float32(other["x"])
                    dy = np.float32(detection["y"]) - np.float32(other["y"])
                    dz = abs(
                        np.float32(detection["z_scaled"])
                        - np.float32(other["z_scaled"])
                    )
                    threshold = float(threshold32)
                    if np.float32(dx * dx + dy * dy) <= np.float32(
                        threshold32 * threshold32
                    ) and dz <= max(
                        np.float32(10.0), np.float32(2.0) * threshold32
                    ):
                        distance = math.sqrt(
                            float(dx) ** 2 + float(dy) ** 2 + float(dz) ** 2
                        )
                        pairs.append((left, right, threshold, distance))
        buckets.setdefault(key, []).append(right)
    pairs.sort()
    return pairs


def read_stack(path: Path) -> np.ndarray:
    ok, slices = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
    if not ok or not slices:
        raise RuntimeError(f"failed to read raw TIFF: {path}")
    volume = np.stack(slices)
    if volume.ndim != 3:
        raise RuntimeError(
            f"expected grayscale 3D TIFF, got shape={volume.shape}: {path}"
        )
    return volume


def line_sample_coordinates(start: dict, stop: dict) -> list[tuple[float, float, float]]:
    dx = stop["x"] - start["x"]
    dy = stop["y"] - start["y"]
    dz_scaled = stop["z_scaled"] - start["z_scaled"]
    distance = math.sqrt(dx * dx + dy * dy + dz_scaled * dz_scaled)
    sample_count = max(9, min(81, int(math.ceil(distance * 1.5)) + 1))
    return [
        (
            start["x"] + fraction * dx,
            start["y"] + fraction * dy,
            start["z_raw"]
            + fraction * (stop["z_raw"] - start["z_raw"]),
        )
        for fraction in np.linspace(0.0, 1.0, sample_count)
    ]


def trilinear_centerline_values(
    volume: np.ndarray, start: dict, stop: dict
) -> np.ndarray:
    """True XYZ-trilinear samples along the center-to-center segment."""
    depth, height, width = volume.shape
    values = []
    for x, y, z in line_sample_coordinates(start, stop):
        x = max(0.0, min(width - 1.0, x))
        y = max(0.0, min(height - 1.0, y))
        z = max(0.0, min(depth - 1.0, z))
        x0, y0, z0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        x1, y1, z1 = min(width - 1, x0 + 1), min(height - 1, y0 + 1), min(
            depth - 1, z0 + 1
        )
        fx, fy, fz = x - x0, y - y0, z - z0
        c000 = float(volume[z0, y0, x0])
        c001 = float(volume[z0, y0, x1])
        c010 = float(volume[z0, y1, x0])
        c011 = float(volume[z0, y1, x1])
        c100 = float(volume[z1, y0, x0])
        c101 = float(volume[z1, y0, x1])
        c110 = float(volume[z1, y1, x0])
        c111 = float(volume[z1, y1, x1])
        c00 = (1.0 - fx) * c000 + fx * c001
        c01 = (1.0 - fx) * c010 + fx * c011
        c10 = (1.0 - fx) * c100 + fx * c101
        c11 = (1.0 - fx) * c110 + fx * c111
        c0 = (1.0 - fy) * c00 + fy * c01
        c1 = (1.0 - fy) * c10 + fy * c11
        values.append((1.0 - fz) * c0 + fz * c1)
    return np.asarray(values, dtype=np.float64)


def z_interpolated_xy_tube_values(
    volume: np.ndarray, start: dict, stop: dict, z_scale: float
) -> np.ndarray:
    """Z-interpolated 3x3 XY tube mean; robust to one noisy centerline pixel."""
    values = []
    depth, height, width = volume.shape
    for x, y, z in line_sample_coordinates(start, stop):
        z = max(0.0, min(depth - 1.0, z))
        x0 = int(round(x))
        y0 = int(round(y))
        z0 = int(math.floor(z))
        z1 = min(depth - 1, z0 + 1)
        z0 = max(0, min(depth - 1, z0))
        alpha = z - math.floor(z)
        x_lo, x_hi = max(0, x0 - 1), min(width, x0 + 2)
        y_lo, y_hi = max(0, y0 - 1), min(height, y0 + 2)
        plane0 = float(np.mean(volume[z0, y_lo:y_hi, x_lo:x_hi]))
        plane1 = float(np.mean(volume[z1, y_lo:y_hi, x_lo:x_hi]))
        values.append((1.0 - alpha) * plane0 + alpha * plane1)
    return np.asarray(values, dtype=np.float64)


def endpoint_core(volume: np.ndarray, detection: dict, z_scale: float) -> float:
    physical_radius = max(2.0, min(4.0, 0.22 * detection["major_radius"]))
    depth, height, width = volume.shape
    x0 = max(0, int(math.floor(detection["x"] - physical_radius)))
    x1 = min(width, int(math.ceil(detection["x"] + physical_radius)) + 1)
    y0 = max(0, int(math.floor(detection["y"] - physical_radius)))
    y1 = min(height, int(math.ceil(detection["y"] + physical_radius)) + 1)
    raw_z_radius = max(1.0, physical_radius / z_scale)
    z0 = max(0, int(math.floor(detection["z_raw"] - raw_z_radius)))
    z1 = min(depth, int(math.ceil(detection["z_raw"] + raw_z_radius)) + 1)
    patch = volume[z0:z1, y0:y1, x0:x1]
    zz, yy, xx = np.indices(patch.shape, dtype=np.float64)
    xx += x0
    yy += y0
    zz += z0
    mask = (
        (xx - detection["x"]) ** 2
        + (yy - detection["y"]) ** 2
        + ((zz - detection["z_raw"]) * z_scale) ** 2
        <= physical_radius**2
    )
    samples = patch[mask]
    if not samples.size:
        return float(volume[
            min(depth - 1, max(0, int(round(detection["z_raw"])))),
            min(height - 1, max(0, int(round(detection["y"])))),
            min(width - 1, max(0, int(round(detection["x"])))),
        ])
    return float(np.percentile(samples, 85.0))


def raw_pair_evidence(
    volume: np.ndarray,
    left: dict,
    right: dict,
    z_scale: float,
    frame_background: float,
) -> dict:
    tube_line = z_interpolated_xy_tube_values(volume, left, right, z_scale)
    centerline = trilinear_centerline_values(volume, left, right)
    trim = max(1, int(math.floor(0.15 * len(tube_line))))
    tube_interior = (
        tube_line[trim:-trim] if len(tube_line) > 2 * trim else tube_line
    )
    center_interior = (
        centerline[trim:-trim] if len(centerline) > 2 * trim else centerline
    )
    tube_saddle = float(np.min(tube_interior))
    center_saddle = float(np.min(center_interior))
    left_core = endpoint_core(volume, left, z_scale)
    right_core = endpoint_core(volume, right, z_scale)
    limiting_core = min(left_core, right_core)
    raw_ratio = tube_saddle / limiting_core if limiting_core > 0 else 0.0
    center_raw_ratio = center_saddle / limiting_core if limiting_core > 0 else 0.0
    denominator = limiting_core - frame_background
    background_ratio = (
        (tube_saddle - frame_background) / denominator
        if denominator > 1e-9
        else 0.0
    )
    center_background_ratio = (
        (center_saddle - frame_background) / denominator
        if denominator > 1e-9
        else 0.0
    )
    return {
        "tube_saddle_intensity": tube_saddle,
        "centerline_saddle_intensity": center_saddle,
        "left_core_intensity": left_core,
        "right_core_intensity": right_core,
        "frame_background": frame_background,
        "tube_raw_bridge_ratio": raw_ratio,
        "centerline_raw_bridge_ratio": center_raw_ratio,
        "tube_background_normalized_bridge_ratio": background_ratio,
        "centerline_background_normalized_bridge_ratio": center_background_ratio,
        # Compatibility alias used by the aggregate: the robust XY tube ratio.
        "background_normalized_bridge_ratio": background_ratio,
    }


def percentile_or_none(values: Iterable[float], q: float) -> float | None:
    values = list(values)
    return float(np.percentile(values, q)) if values else None


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("run must be LABEL=/absolute/run/path")
    label, raw_path = value.split("=", 1)
    if not label:
        raise argparse.ArgumentTypeError("run label cannot be empty")
    return label, Path(raw_path).resolve()


def runtime_z_scale(run_root: Path, sequence: str, frame: int) -> float:
    result_path = run_root / f"seq{sequence}" / f"frame{frame:03d}" / "runtime_result.json"
    if result_path.is_file():
        with result_path.open() as handle:
            result = json.load(handle)
        log_path = Path(result["log_path"])
    else:
        log_path = run_root / f"seq{sequence}" / f"frame{frame:03d}" / "run.log"
    if not log_path.is_file():
        raise FileNotFoundError(f"runtime log missing: {log_path}")
    with log_path.open(errors="replace") as handle:
        for line in handle:
            match = re.match(r"^z_scaling:\s*([0-9eE+.\-]+)\s*$", line)
            if match:
                value = float(match.group(1))
                if not math.isfinite(value) or value <= 0:
                    raise RuntimeError(f"invalid runtime z_scaling in {log_path}: {value}")
                return value
    raise RuntimeError(f"effective z_scaling missing from runtime log: {log_path}")


def validate_frozen_run(
    run_label: str,
    run_root: Path,
    sequences: list[str],
    frames: list[int],
    *,
    allow_unfrozen: bool,
) -> dict[str, str]:
    freeze_path = run_root / "runtime_freeze.json"
    if not freeze_path.is_file():
        if allow_unfrozen:
            return {}
        raise FileNotFoundError(
            f"run {run_label!r} has no runtime_freeze.json; use only frozen full runs"
        )
    with freeze_path.open() as handle:
        freeze = json.load(handle)
    if freeze.get("schema_version") != 2 and not allow_unfrozen:
        raise RuntimeError(f"run does not use strict freeze schema v2: {freeze_path}")
    if freeze.get("failure_count") != 0 or freeze.get("complete_count") != freeze.get(
        "job_count"
    ):
        raise RuntimeError(f"run is not completely frozen: {freeze_path}")
    manifest_path = run_root / "runtime_input_manifest.json"
    with manifest_path.open() as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != 2 and not allow_unfrozen:
        raise RuntimeError(f"runtime manifest is not strict schema v2: {manifest_path}")
    if freeze.get("input_identity_sha256") is not None:
        if freeze["input_identity_sha256"] != identity_sha256(manifest):
            raise RuntimeError(f"freeze/input identity mismatch: {run_root}")
    hashes = freeze.get("prediction_csv_sha256", {})
    for sequence in sequences:
        for frame in frames:
            key = f"seq{sequence}_frame{frame:03d}"
            if key not in hashes:
                raise RuntimeError(f"frozen prediction missing {key}: {freeze_path}")
    return hashes


def atomic_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure Drosophila near-pair saddles from raw TIFF only."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run", action="append", type=parse_run, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequences", default="01,02")
    parser.add_argument("--frames", default="0-49")
    parser.add_argument("--z-scale", type=float, default=5.0)
    parser.add_argument(
        "--allow-unfrozen-input",
        action="store_true",
        help="Diagnostic only: allow legacy runs without runtime_freeze.json.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.z_scale) or args.z_scale <= 0:
        raise ValueError("z-scale must be finite and positive")
    sequences = sorted(set(part.strip() for part in args.sequences.split(",") if part.strip()))
    frames = parse_csv_ints(args.frames)
    args.dataset_root = args.dataset_root.resolve()
    if path_mentions_ground_truth(args.dataset_root):
        raise RuntimeError(f"ground-truth dataset root rejected: {args.dataset_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frozen_hashes = {
        run_label: validate_frozen_run(
            run_label,
            run_root,
            sequences,
            frames,
            allow_unfrozen=args.allow_unfrozen_input,
        )
        for run_label, run_root in args.run
    }

    pair_rows: list[dict] = []
    frame_rows: list[dict] = []
    source_manifest: dict[str, dict] = {}
    for sequence in sequences:
        for frame in frames:
            raw_path = (args.dataset_root / sequence / f"t{frame:03d}.tif").resolve()
            if raw_path.parent != args.dataset_root / sequence:
                raise RuntimeError(f"raw input escaped sequence directory: {raw_path}")
            if path_mentions_ground_truth(raw_path):
                raise RuntimeError(f"ground-truth path rejected: {raw_path}")
            if not raw_path.is_file():
                raise FileNotFoundError(raw_path)
            candidates = []
            for run_label, run_root in args.run:
                csv_path = run_root / f"seq{sequence}" / f"frame{frame:03d}.csv"
                if not csv_path.is_file():
                    raise FileNotFoundError(
                        f"requested prediction is missing for {run_label}: {csv_path}"
                    )
                actual_hash = sha256(csv_path)
                key = f"seq{sequence}_frame{frame:03d}"
                expected_hash = frozen_hashes[run_label].get(key)
                if expected_hash is not None and actual_hash != expected_hash:
                    raise RuntimeError(f"prediction hash changed after freeze: {csv_path}")
                effective_z_scale = runtime_z_scale(run_root, sequence, frame)
                if not math.isclose(
                    effective_z_scale, args.z_scale, rel_tol=0.0, abs_tol=1e-9
                ):
                    raise RuntimeError(
                        f"z-scale mismatch for {run_label} seq{sequence} f{frame:03d}: "
                        f"runtime={effective_z_scale} requested={args.z_scale}"
                    )
                detections = read_detections(csv_path, args.z_scale)
                pairs = geometric_near_pairs(detections)
                candidates.append(
                    (run_label, csv_path, actual_hash, detections, pairs)
                )

            volume = read_stack(raw_path)
            positive = volume[volume > 0]
            frame_background = float(np.percentile(positive, 20.0)) if positive.size else 0.0
            source_manifest[f"raw_seq{sequence}_frame{frame:03d}"] = {
                "path": str(raw_path),
                "sha256": sha256(raw_path),
                "size_bytes": raw_path.stat().st_size,
                "mtime_ns": raw_path.stat().st_mtime_ns,
            }
            for run_label, csv_path, prediction_hash, detections, pairs in candidates:
                source_manifest[f"prediction_{run_label}_seq{sequence}_frame{frame:03d}"] = {
                    "path": str(csv_path),
                    "sha256": prediction_hash,
                    "size_bytes": csv_path.stat().st_size,
                    "mtime_ns": csv_path.stat().st_mtime_ns,
                }
                current_rows = []
                for left_index, right_index, threshold, distance in pairs:
                    left = detections[left_index]
                    right = detections[right_index]
                    evidence = raw_pair_evidence(
                        volume, left, right, args.z_scale, frame_background
                    )
                    row = {
                        "run": run_label,
                        "sequence": sequence,
                        "frame": frame,
                        "left_name": left["name"],
                        "right_name": right["name"],
                        "scaled_distance": distance,
                        "geometric_xy_threshold": threshold,
                        **evidence,
                    }
                    current_rows.append(row)
                    pair_rows.append(row)
                ratios = [row["background_normalized_bridge_ratio"] for row in current_rows]
                frame_rows.append(
                    {
                        "run": run_label,
                        "sequence": sequence,
                        "frame": frame,
                        "detected_count": len(detections),
                        "geometric_near_pairs": len(pairs),
                        "near_pairs_per_1000_detections": 1000.0 * len(pairs) / max(1, len(detections)),
                        "bridge_ratio_median": percentile_or_none(ratios, 50),
                        "bridge_ratio_p10": percentile_or_none(ratios, 10),
                        "bridge_ratio_p90": percentile_or_none(ratios, 90),
                        "shallow_bridge_ge_0_50": sum(value >= 0.50 for value in ratios),
                        "shallow_bridge_ge_0_65": sum(value >= 0.65 for value in ratios),
                        "shallow_bridge_ge_0_80": sum(value >= 0.80 for value in ratios),
                    }
                )
            del volume, positive

    pair_path = args.output_dir / "raw_near_pair_evidence.csv"
    frame_path = args.output_dir / "raw_near_pair_frame_summary.csv"
    pair_fields = [
        "run",
        "sequence",
        "frame",
        "left_name",
        "right_name",
        "scaled_distance",
        "geometric_xy_threshold",
        "tube_saddle_intensity",
        "centerline_saddle_intensity",
        "left_core_intensity",
        "right_core_intensity",
        "frame_background",
        "tube_raw_bridge_ratio",
        "centerline_raw_bridge_ratio",
        "tube_background_normalized_bridge_ratio",
        "centerline_background_normalized_bridge_ratio",
        "background_normalized_bridge_ratio",
    ]
    frame_fields = [
        "run",
        "sequence",
        "frame",
        "detected_count",
        "geometric_near_pairs",
        "near_pairs_per_1000_detections",
        "bridge_ratio_median",
        "bridge_ratio_p10",
        "bridge_ratio_p90",
        "shallow_bridge_ge_0_50",
        "shallow_bridge_ge_0_65",
        "shallow_bridge_ge_0_80",
    ]
    atomic_csv(pair_path, pair_fields, pair_rows)
    atomic_csv(frame_path, frame_fields, frame_rows)

    aggregate = {}
    for run_label, _ in args.run:
        selected = [row for row in frame_rows if row["run"] == run_label]
        selected_pairs = [row for row in pair_rows if row["run"] == run_label]
        ratios = [row["background_normalized_bridge_ratio"] for row in selected_pairs]
        aggregate[run_label] = {
            "frames": len(selected),
            "detected_count": sum(row["detected_count"] for row in selected),
            "geometric_near_pairs": len(selected_pairs),
            "near_pairs_per_1000_detections": 1000.0 * len(selected_pairs) / max(
                1, sum(row["detected_count"] for row in selected)
            ),
            "bridge_ratio_median": percentile_or_none(ratios, 50),
            "bridge_ratio_p10": percentile_or_none(ratios, 10),
            "bridge_ratio_p90": percentile_or_none(ratios, 90),
            "shallow_bridge_ge_0_50": sum(value >= 0.50 for value in ratios),
            "shallow_bridge_ge_0_65": sum(value >= 0.65 for value in ratios),
            "shallow_bridge_ge_0_80": sum(value >= 0.80 for value in ratios),
        }
    with (args.output_dir / "raw_near_pair_summary.json").open("w") as handle:
        json.dump(
            {
                "evaluated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "protocol": (
                    "raw-only centerline + XY-tube intensity saddle audit; ratios "
                    "may be below zero or above one and are diagnostics, not "
                    "probabilities, biological labels, or detector inputs"
                ),
                "frozen_input_required": not args.allow_unfrozen_input,
                "z_scale": args.z_scale,
                "aggregate": aggregate,
                "sources": source_manifest,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    print(json.dumps(aggregate, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
