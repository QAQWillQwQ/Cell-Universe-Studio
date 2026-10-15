#!/usr/bin/env python3
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from collections import defaultdict

import cv2
import numpy as np


DEFAULT_DATASET = "/Volumes/T9/🦠Cell Universe/💿Data/Developing Drosophila Melanogaster embryo 7.08G"


def file_metadata(path):
    stat = os.stat(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": path,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "mtime_utc": datetime.datetime.fromtimestamp(
            stat.st_mtime, tz=datetime.timezone.utc
        ).isoformat(),
        "sha256": digest.hexdigest(),
    }


def read_stack(path):
    ok, slices = cv2.imreadmulti(path, flags=cv2.IMREAD_UNCHANGED)
    if not ok or not slices:
        raise RuntimeError(f"failed to read TIFF stack: {path}")
    return np.stack(slices)


def gt_centroids(dataset_root, sequence, frame):
    path = os.path.join(dataset_root, f"{sequence}_GT", "TRA", f"man_track{frame:03d}.tif")
    stack = read_stack(path)
    flat = stack.reshape(-1)
    mask = flat > 0
    if not np.any(mask):
        return []

    labels = flat[mask].astype(np.int64)
    linear = np.nonzero(mask)[0].astype(np.int64)
    _, height, width = stack.shape
    z = linear // (height * width)
    rem = linear % (height * width)
    y = rem // width
    x = rem % width

    max_label = int(labels.max())
    counts = np.bincount(labels, minlength=max_label + 1)
    sx = np.bincount(labels, weights=x, minlength=max_label + 1)
    sy = np.bincount(labels, weights=y, minlength=max_label + 1)
    sz = np.bincount(labels, weights=z, minlength=max_label + 1)
    centers = []
    for label in np.nonzero(counts)[0]:
        count = int(counts[label])
        if label <= 0 or count <= 0:
            continue
        centers.append({
            "label": int(label),
            "x": float(sx[label] / count),
            "y": float(sy[label] / count),
            "z": float(sz[label] / count),
            "voxels": count,
        })
    return centers


def detections_from_csv(path):
    detections = []
    if not os.path.exists(path):
        return detections
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                detections.append({
                    "name": row["name"],
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z"]),
                    "majorRadius": float(row["majorRadius"]),
                    "minorRadius": float(row["minorRadius"]),
                })
            except (KeyError, ValueError) as exc:
                raise RuntimeError(f"bad CellLumen CSV row in {path}: {row}") from exc
    return detections


def scaled_distance(a, b, z_scale):
    dx = a["x"] - b["x"]
    dy = a["y"] - b["y"]
    dz = (a["z"] - b["z"]) * z_scale
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def maximum_cardinality_match(gt, detections, z_scale, threshold):
    # A nearest-first greedy pass can report a false miss when an early GT takes
    # the only candidate available to a neighboring GT.  TRA acceptance is a
    # one-to-one coverage question, so use an augmenting-path maximum matching.
    adjacency = []
    for g in gt:
        candidates = []
        for di, detection in enumerate(detections):
            distance = scaled_distance(g, detection, z_scale)
            if distance <= threshold:
                candidates.append((distance, di))
        candidates.sort()
        adjacency.append(candidates)

    detection_to_gt = {}

    def augment(gt_index, seen_detections):
        for _, detection_index in adjacency[gt_index]:
            if detection_index in seen_detections:
                continue
            seen_detections.add(detection_index)
            previous_gt = detection_to_gt.get(detection_index)
            if previous_gt is None or augment(previous_gt, seen_detections):
                detection_to_gt[detection_index] = gt_index
                return True
        return False

    # Constrained GT first reduces reassignment and gives deterministic results.
    for gt_index in sorted(range(len(gt)), key=lambda index: (len(adjacency[index]), index)):
        augment(gt_index, set())

    matches = []
    for detection_index, gt_index in detection_to_gt.items():
        distance = scaled_distance(gt[gt_index], detections[detection_index], z_scale)
        matches.append((distance, gt[gt_index], detections[detection_index]))
    matches.sort(key=lambda item: item[0])

    nearest = []
    for g in gt:
        if detections:
            best = min(scaled_distance(g, d, z_scale) for d in detections)
        else:
            best = float("inf")
        nearest.append(best)

    return matches, nearest


def lineage_summary(dataset_root, sequence):
    path = os.path.join(dataset_root, f"{sequence}_GT", "TRA", "man_track.txt")
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            label, start, end, parent = map(int, line.split())
            rows.append({"label": label, "start": start, "end": end, "parent": parent})

    child_counts = defaultdict(int)
    for row in rows:
        if row["parent"] != 0:
            child_counts[row["parent"]] += 1

    division_parents = {parent: count for parent, count in child_counts.items() if count >= 2}
    roots = [row for row in rows if row["parent"] == 0]
    first = min(row["start"] for row in rows)
    last = max(row["end"] for row in rows)
    frame_count = last - first + 1
    explicit_divisions = len(division_parents)
    return {
        "sequence": sequence,
        "track_rows": len(rows),
        "root_tracks": len(roots),
        "first_frame": first,
        "last_frame": last,
        "frame_count": frame_count,
        "nonzero_parent_rows": sum(1 for row in rows if row["parent"] != 0),
        "explicit_division_parents": explicit_divisions,
        "explicit_divisions_per_root": explicit_divisions / len(roots) if roots else 0.0,
        "explicit_divisions_per_root_per_frame": explicit_divisions / (len(roots) * frame_count) if roots and frame_count else 0.0,
    }


def parse_frames(text):
    frames = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start, end = map(int, chunk.split("-", 1))
            frames.extend(range(start, end + 1))
        else:
            frames.append(int(chunk))
    return sorted(set(frames))


def validate_frozen_predictions(run_dir, sequences, frames, allow_unfrozen=False):
    """Validate every prediction before any GT/TRA path is opened."""
    freeze_path = os.path.join(run_dir, "runtime_freeze.json")
    if not os.path.isfile(freeze_path):
        if allow_unfrozen:
            return {
                "strict": False,
                "warning": "runtime_freeze.json missing; diagnostic override used",
            }
        raise RuntimeError(
            "GT evaluation refused: runtime_freeze.json is missing. Complete and "
            "freeze the raw-only run first."
        )
    with open(freeze_path) as handle:
        freeze = json.load(handle)
    if freeze.get("schema_version") != 2 and not allow_unfrozen:
        raise RuntimeError("GT evaluation refused: strict runtime freeze schema v2 required")
    if freeze.get("failure_count") != 0 or freeze.get("complete_count") != freeze.get(
        "job_count"
    ):
        raise RuntimeError("GT evaluation refused: raw-only run is incomplete or failed")
    manifest_path = os.path.join(run_dir, "runtime_input_manifest.json")
    if not os.path.isfile(manifest_path):
        raise RuntimeError("GT evaluation refused: runtime input manifest is missing")
    manifest_meta = file_metadata(manifest_path)
    expected_manifest_hash = freeze.get("runtime_input_manifest_sha256")
    if expected_manifest_hash is not None and manifest_meta["sha256"] != expected_manifest_hash:
        raise RuntimeError("GT evaluation refused: runtime input manifest changed after freeze")
    prediction_hashes = freeze.get("prediction_csv_sha256", {})
    validated = {}
    for sequence in sequences:
        for frame in frames:
            key = f"seq{sequence}_frame{frame:03d}"
            csv_path = os.path.join(run_dir, f"seq{sequence}", f"frame{frame:03d}.csv")
            if key not in prediction_hashes:
                raise RuntimeError(f"GT evaluation refused: frozen prediction missing {key}")
            if not os.path.isfile(csv_path):
                raise RuntimeError(f"GT evaluation refused: prediction file missing {csv_path}")
            prediction_meta = file_metadata(csv_path)
            if prediction_meta["sha256"] != prediction_hashes[key]:
                raise RuntimeError(
                    f"GT evaluation refused: prediction changed after freeze: {csv_path}"
                )
            validated[key] = prediction_meta
    return {
        "strict": freeze.get("schema_version") == 2,
        "freeze": file_metadata(freeze_path),
        "runtime_input_manifest": manifest_meta,
        "validated_predictions": validated,
    }


def evaluate(args):
    frames = parse_frames(args.frames)
    sequences = [seq.strip() for seq in args.sequences.split(",") if seq.strip()]
    thresholds = [float(value) for value in args.thresholds.split(",")]

    # This gate intentionally runs before lineage_summary, gt_centroids, or any
    # construction/opening of a *_GT/TRA path.
    runtime_freeze_validation = validate_frozen_predictions(
        args.run_dir,
        sequences,
        frames,
        allow_unfrozen=args.allow_unfrozen_run,
    )

    os.makedirs(args.report_dir, exist_ok=True)

    frame_rows = []
    gt_sources = {}
    gt_lineage_sources = {}
    prediction_sources = {}
    lineage_rows = []
    for seq in sequences:
        lineage_path = os.path.join(
            args.dataset_root, f"{seq}_GT", "TRA", "man_track.txt"
        )
        gt_lineage_sources[f"seq{seq}"] = file_metadata(lineage_path)
        lineage_rows.append(lineage_summary(args.dataset_root, seq))
    for seq in sequences:
        for frame in frames:
            gt_path = os.path.join(
                args.dataset_root, f"{seq}_GT", "TRA", f"man_track{frame:03d}.tif"
            )
            gt_sources[f"seq{seq}_frame{frame:03d}"] = file_metadata(gt_path)
            gt = gt_centroids(args.dataset_root, seq, frame)
            csv_path = os.path.join(args.run_dir, f"seq{seq}", f"frame{frame:03d}.csv")
            if os.path.exists(csv_path):
                prediction_sources[f"seq{seq}_frame{frame:03d}"] = file_metadata(csv_path)
            detections = detections_from_csv(csv_path)
            for threshold in thresholds:
                matches, nearest = maximum_cardinality_match(
                    gt, detections, args.z_scale, threshold
                )
                finite_nearest = [d for d in nearest if math.isfinite(d)]
                match_distances = [match[0] for match in matches]
                nearest_covered = sum(distance <= threshold for distance in nearest)
                frame_rows.append({
                    "sequence": seq,
                    "frame": frame,
                    "threshold_scaled_px": threshold,
                    "gt_count": len(gt),
                    "detected_count": len(detections),
                    "matched_gt": len(matches),
                    "recall_on_labeled_gt": len(matches) / len(gt) if gt else 0.0,
                    "unmatched_gt": len(gt) - len(matches),
                    # TRA marks only a sparse tracked subset in these sequences.
                    # An unmatched prediction can still be a visible real nucleus,
                    # so do not call this biological false positive / extra.
                    "detections_unmatched_to_sparse_tra": len(detections) - len(matches),
                    "sparse_tra_match_fraction_of_detections": len(matches) / len(detections) if detections else 0.0,
                    "gt_with_any_detection_in_radius": nearest_covered,
                    "median_nearest_scaled_px": float(np.median(finite_nearest)) if finite_nearest else None,
                    "p90_nearest_scaled_px": float(np.percentile(finite_nearest, 90)) if finite_nearest else None,
                    "max_nearest_scaled_px": max(finite_nearest) if finite_nearest else None,
                    "max_matched_distance_scaled_px": max(match_distances) if match_distances else None,
                })

    frame_csv = os.path.join(args.report_dir, "evaluation_frame_summary.csv")
    with open(frame_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0].keys()))
        writer.writeheader()
        writer.writerows(frame_rows)

    lineage_json = os.path.join(args.report_dir, "gt_lineage_summary.json")
    with open(lineage_json, "w") as handle:
        json.dump(lineage_rows, handle, indent=2)

    evaluation_manifest = {
        "evaluated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_root": args.dataset_root,
        "run_dir": args.run_dir,
        "sequences": sequences,
        "frames": frames,
        "z_scale": args.z_scale,
        "matching_thresholds_scaled_px": thresholds,
        "matcher": "maximum-cardinality one-to-one within scaled Euclidean radius",
        "gt_scope_warning": (
            "TRA is a sparse tracked subset. Predictions unmatched to TRA are not "
            "automatically biological false positives."
        ),
        "gt_sources": gt_sources,
        "gt_lineage_sources": gt_lineage_sources,
        "prediction_sources": prediction_sources,
        "runtime_freeze_validation": runtime_freeze_validation,
    }
    manifest_json = os.path.join(args.report_dir, "evaluation_manifest.json")
    with open(manifest_json, "w") as handle:
        json.dump(evaluation_manifest, handle, indent=2)

    print(json.dumps({
        "frame_summary_csv": frame_csv,
        "lineage_summary_json": lineage_json,
        "evaluation_manifest_json": manifest_json,
        "lineage": lineage_rows,
        "rows": frame_rows,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Evaluate Drosophila CellLumen CSVs against sparse TRA center markers.")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--sequences", default="01,02")
    parser.add_argument("--frames", default="0,10,20,30,40,49")
    parser.add_argument("--z-scale", type=float, default=5.0)
    parser.add_argument("--thresholds", default="8,12,16")
    parser.add_argument(
        "--allow-unfrozen-run",
        action="store_true",
        help="Diagnostic only; final acceptance requires strict runtime freeze v2.",
    )
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
