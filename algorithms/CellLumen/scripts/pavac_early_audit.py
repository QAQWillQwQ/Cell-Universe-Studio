#!/usr/bin/env python3
"""Freeze trusted Pavac annotations and audit predictions after detection.

Annotation rows are grouped by their acquisition file, never the annotation
filename. The manifest is evaluation-only; no annotations enter the detector.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from validate_pavac_centers import (
    _minimum_cost_maximum_matching,
    center_distance,
    match_centers,
    read_detection,
)


REPO = Path(__file__).resolve().parents[2]
OUTPUT = Path("/Volumes/T9/🦠Cell Universe/🟣Output/🎯Goal Set_Cell Lumen Pavac高质量3D Segmentation")
DATA = Path("/Volumes/T9/🦠Cell Universe/💿Data/PAVAK_2026")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(path: Path, pos1_source: Path | None = None) -> dict:
    base = REPO / "C++/config/Dr.Pavac's Datasets"
    sources = {0: sorted((base / "Pos0/Human").glob("*.csv")),
               1: [pos1_source or base / "Pos1/Human/🎞️f1~15_pos1.csv"],
               8: sorted((base / "Pos8/Human").glob("*.csv"))}
    frames = defaultdict(dict)
    source_metadata = []
    duplicates = []
    for pos, paths in sources.items():
        for source in paths:
            used = 0
            with source.open(encoding="utf-8-sig", newline="") as handle:
                for row_number, row in enumerate(csv.DictReader(handle), 2):
                    if row.get("isTrash", "").lower() in {"1", "true", "yes"}:
                        continue
                    match = re.search(r"(?:^|_)t(\d+)(?:\.|$)", row["file"])
                    if match is None:
                        raise ValueError(f"No acquisition frame: {source}:{row_number}")
                    frame = int(match.group(1))
                    if (pos == 1 and not 1 <= frame <= 15) or (pos == 8 and not 1 <= frame <= 25):
                        continue
                    used += 1
                    item = {"name": row["name"], "x": float(row["x"]),
                            "y": float(row["y"]), "z": float(row["displayZ"]),
                            "radii": [float(row["aRadius"]), float(row["bRadius"]), float(row["displayCRadius"])],
                            "angles": [float(row.get(axis) or 0.0) for axis in ("theta_x", "theta_y", "theta_z")],
                            "shape_z_scale": float(row.get("voxel_size_z") or 4.0) / float(row.get("voxel_size_x") or 1.0),
                            "source": str(source), "source_row": row_number}
                    key = (pos, frame)
                    previous = frames[key].get(item["name"])
                    if previous is not None:
                        for field in ("x", "y", "z"):
                            if not math.isclose(item[field], previous[field], abs_tol=1e-6):
                                raise ValueError(f"Conflicting annotation {key} {item['name']}: {source}")
                        duplicates.append({"pos": pos, "frame": frame, "name": item["name"],
                                           "kept_source": previous["source"], "duplicate_source": str(source)})
                    else:
                        frames[key][item["name"]] = item
            if used:
                source_metadata.append({"path": str(source), "sha256": sha256(source), "used_rows": used})
    records = []
    directories = {0: "CleanData_pos0_2.45G", 1: "CleanData_pos1", 8: "SPIMA"}
    for (pos, frame), rows in sorted(frames.items()):
        raw = DATA / f"Pos{pos}" / directories[pos] / f"SPIMA_t{frame:03d}.tif"
        if not raw.is_file():
            raise FileNotFoundError(raw)
        records.append({"pos": pos, "frame": frame, "key": f"pos{pos}_f{frame:03d}",
                        "raw": str(raw), "gt_count": len(rows), "manual": list(rows.values())})
    expected = {0: {1, 4, 5, 6, 7, 20, 28, 35, 70, 86, 107}, 1: set(range(1, 16)), 8: set(range(1, 26))}
    for pos, want in expected.items():
        actual = {record["frame"] for record in records if record["pos"] == pos}
        if actual != want:
            raise ValueError(f"Unexpected trusted coverage Pos{pos}: {actual} != {want}")
    manifest = {"schema": "pavac_trusted_annotations_v1", "sources": source_metadata,
                "duplicate_rows": duplicates, "coordinate_rule": "manual displayZ and prediction z are raw slice coordinates; multiply Z difference by evaluation z_scale",
                "frames": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def ellipsoid_radius(point: dict, manual: dict) -> float:
    """Distance from GT center in units of its saved, rotated ellipsoid.

    Studio rotates in physical space with Rz * Ry * Rx. Saved voxel spacing
    applies to both the local C radius and world Z displacement; after inverse
    rotation a radius <= 1 lies in the annotated ellipsoid. This is only a
    shape sensitivity diagnostic, because the user does not require exact GT
    radii and some legacy annotations use a different display calibration.
    """
    tx, ty, tz = manual.get("angles", (0.0, 0.0, 0.0))
    cx, sx = math.cos(tx), math.sin(tx)
    cy, sy = math.cos(ty), math.sin(ty)
    cz, sz = math.cos(tz), math.sin(tz)
    rotation = ((cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
                (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
                (-sy, cy * sx, cy * cx))
    scale = manual.get("shape_z_scale", 4.0)
    delta = (point["x"] - manual["x"], point["y"] - manual["y"], (point["z"] - manual["z"]) * scale)
    local = [sum(rotation[i][j] * delta[i] for i in range(3)) for j in range(3)]
    radii = [manual["radii"][0], manual["radii"][1], manual["radii"][2] * scale]
    return math.sqrt(sum((local[i] / radii[i]) ** 2 for i in range(3))) if min(radii) > 0 else float("inf")


def evaluate(manifest: dict, run_root: Path, report: Path, threshold: float, z_scale: float, dense_fraction: float) -> dict:
    metrics = []
    details = []
    spatial_review = []
    for frame in manifest["frames"]:
        prediction = run_root / frame["key"] / "initial.csv"
        record = {k: frame[k] for k in ("pos", "frame", "key", "gt_count")}
        if not prediction.is_file():
            metrics.append(dict(record, status="missing_output"))
            continue
        manual = frame["manual"]
        detections = read_detection(prediction, 4.0)
        detection_match, manual_match = match_centers(detections, manual, threshold, z_scale,
                                                     dense_fraction, "max-cardinality-min-distance")
        distances = [center_distance(detections[i], manual[j], z_scale)
                     for i, j in enumerate(detection_match) if j >= 0]
        missing = [i for i, j in enumerate(manual_match) if j < 0]
        extra = [i for i, j in enumerate(detection_match) if j < 0]
        normalized = [[ellipsoid_radius(detection, gt) for gt in manual] for detection in detections]
        containment_adjacency = [[j for j, radius in enumerate(row) if radius <= 1.0] for row in normalized]
        _, containment_matches = _minimum_cost_maximum_matching(containment_adjacency, normalized, len(manual))
        matched_normalized = [normalized[i][j] for i, j in enumerate(detection_match) if j >= 0]
        for j, gt in enumerate(manual):
            nearest_index = min(range(len(detections)), key=lambda i: center_distance(detections[i], gt, z_scale), default=None)
            inside = [detections[i]["name"] for i in range(len(detections)) if normalized[i][j] <= 1.0]
            spatial_review.append(dict(record, gt_name=gt["name"], matched_detection=detections[manual_match[j]]["name"] if manual_match[j] >= 0 else None,
                                       matched_ellipsoid_radius=normalized[manual_match[j]][j] if manual_match[j] >= 0 else None,
                                       nearest_detection=detections[nearest_index]["name"] if nearest_index is not None else None,
                                       nearest_distance=center_distance(detections[nearest_index], gt, z_scale) if nearest_index is not None else None,
                                       nearest_ellipsoid_radius=normalized[nearest_index][j] if nearest_index is not None else None,
                                       closest_ellipsoid_radius=min((row[j] for row in normalized), default=None),
                                       detections_inside_gt=inside))
        metrics.append(dict(record, status="ok" if not missing and not extra else "mismatch",
                            detected=len(detections), matched=len(distances), missing=len(missing), extra=len(extra),
                            count_delta=len(detections) - len(manual), counts_equal=len(detections) == len(manual),
                            center_mean=sum(distances) / len(distances) if distances else None,
                            center_max=max(distances, default=None),
                            uniquely_matched_inside_gt=sum(i >= 0 for i in containment_matches),
                            assigned_centers_inside_gt=sum(radius <= 1.0 for radius in matched_normalized),
                            assigned_ellipsoid_radius_max=max(matched_normalized, default=None),
                            prediction_sha256=sha256(prediction)))
        for kind, indices, population, others in (("missing", missing, manual, detections),
                                                 ("extra", extra, detections, manual)):
            for i in indices:
                cell = population[i]
                nearest = min(others, key=lambda other: center_distance(cell, other, z_scale), default=None)
                details.append(dict(record, kind=kind, cell=cell,
                                    nearest=nearest,
                                    distance=center_distance(cell, nearest, z_scale) if nearest else None,
                                    nearest_gt_ellipsoid_radius=ellipsoid_radius(nearest, cell) if nearest and kind == "missing" else ellipsoid_radius(cell, nearest) if nearest else None))
    summary = {"frames": len(metrics), "evaluated_frames": sum(m["status"] != "missing_output" for m in metrics),
               "gt": sum(m["gt_count"] for m in metrics),
               "matched": sum(m.get("matched", 0) for m in metrics),
               "missing": sum(m.get("missing", 0) for m in metrics),
               "extra": sum(m.get("extra", 0) for m in metrics),
               "uniquely_matched_inside_gt": sum(m.get("uniquely_matched_inside_gt", 0) for m in metrics),
               "frames_count_equal": sum(m.get("counts_equal", False) for m in metrics),
               "threshold": threshold, "z_scale": z_scale, "dense_fraction": dense_fraction,
               "matching_objective": "maximum cardinality, then minimum total physical center distance",
               "shape_rule": "Rz Ry Rx inverse rotation with saved GT voxel spacing; normalized radius <= 1 is inside; diagnostic only",
               "pass_scope": "provided_manifest_frames_only",
               "strict_pass": bool(metrics) and all(m["status"] == "ok" for m in metrics)}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"summary": summary, "metrics": metrics, "details": details,
                                 "spatial_review": spatial_review}, ensure_ascii=False, indent=2) + "\n")
    with report.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for m in metrics for k in m)))
        writer.writeheader()
        writer.writerows(metrics)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    for metric in metrics:
        if metric["status"] == "mismatch":
            print(f"{metric['key']} gt={metric['gt_count']} detected={metric['detected']} missing={metric['missing']} extra={metric['extra']}", flush=True)
    return summary


def run(manifest: dict, binary: Path, config: Path, run_root: Path, threads: int) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    provenance = {"binary": str(binary), "binary_sha256": sha256(binary),
                  "config": str(config), "config_sha256": sha256(config),
                  "threads": threads, "skip_tiff": True}
    provenance_path = run_root / "provenance.json"
    if provenance_path.exists():
        previous = json.loads(provenance_path.read_text())
        if any(previous.get(key) != provenance[key] for key in ("binary_sha256", "config_sha256", "threads", "skip_tiff")):
            raise ValueError("Run provenance changed; select a fresh --run-root to preserve the existing evidence")
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    environment = dict(os.environ, CELLUNIVERSE_THREADS=str(threads), CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF="1")
    priority = {"pos0_f007": 0, "pos1_f001": 1, "pos8_f001": 2}
    for frame in sorted(manifest["frames"], key=lambda record: (priority.get(record["key"], 3), record["pos"], record["frame"])):
        output = run_root / frame["key"]
        output.mkdir(exist_ok=True)
        if (output / "run.json").is_file() and (output / "initial.csv").is_file():
            previous = json.loads((output / "run.json").read_text())
            if previous.get("returncode") == 0:
                continue
        command = [str(binary), "--cell-lumen", frame["raw"], str(output), str(config), str(output / "initial.csv")]
        start = time.monotonic()
        print(f"running {frame['key']}", flush=True)
        with (output / "run.log").open("w") as log:
            result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - start
        (output / "run.json").write_text(json.dumps({"command": command, "returncode": result.returncode, "elapsed_seconds": elapsed}, ensure_ascii=False, indent=2) + "\n")
        print(f"finished {frame['key']} rc={result.returncode} seconds={elapsed:.2f}", flush=True)
        if result.returncode:
            raise RuntimeError(f"Detector failed: {output / 'run.log'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("manifest", "run", "evaluate"))
    parser.add_argument("--manifest", type=Path, default=OUTPUT / "trusted_gt_manifest.json")
    parser.add_argument("--pos1-gt", type=Path,
                        help="Explicit Pos1 f1–15 CSV for manifest creation, including a renamed annotation file")
    parser.add_argument("--run-root", type=Path, default=OUTPUT / "baseline_current_source")
    parser.add_argument("--binary", type=Path, default=OUTPUT / "baseline_snapshot/celluniverse_current_source")
    parser.add_argument("--config", type=Path, default=OUTPUT / "baseline_snapshot/🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v3.yaml")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frames", default="", help="Optional comma-separated manifest keys, such as pos0_f007,pos8_f001")
    parser.add_argument("--threshold", type=float, default=18.0)
    parser.add_argument("--z-scale", type=float, default=4.0)
    parser.add_argument("--dense-fraction", type=float, default=0.0,
                        help="Primary center audit uses 0; use 0.45 for sensitivity to close neighbors")
    args = parser.parse_args()
    if args.pos1_gt is not None and args.mode != "manifest":
        parser.error("--pos1-gt only applies when creating a manifest; run/evaluate use its frozen records")
    if args.mode == "manifest":
        manifest = build_manifest(args.manifest, args.pos1_gt)
        print(f"manifest={args.manifest} frames={len(manifest['frames'])} gt={sum(f['gt_count'] for f in manifest['frames'])}")
        return 0
    manifest = json.loads(args.manifest.read_text())
    if args.frames:
        requested = {key.strip() for key in args.frames.split(",") if key.strip()}
        available = {frame["key"] for frame in manifest["frames"]}
        if requested - available:
            parser.error(f"Unknown frame keys: {sorted(requested - available)}")
        manifest["frames"] = [frame for frame in manifest["frames"] if frame["key"] in requested]
    if args.mode == "run":
        run(manifest, args.binary, args.config, args.run_root, args.threads)
    summary = evaluate(manifest, args.run_root, args.report or args.run_root / "evaluation.json", args.threshold,
                       args.z_scale, args.dense_fraction)
    return 0 if summary["strict_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
