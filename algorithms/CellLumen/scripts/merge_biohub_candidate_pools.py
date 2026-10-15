#!/usr/bin/env python3
"""Merge opt-in Biohub candidate pools without ground-truth access.

Different Cell Lumen ambiguity generators can be complementary: one physical
carve-out can retain a boundary center while another exposes centers inside a
large merged foreground region. This utility preserves the first pool exactly,
adds novel coordinates from later pools, and records every duplicate decision.
It never accepts GEFF annotations as input.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from build_biohub_temporal_peak_candidates import (
    FINAL_FIELDS,
    VOXEL_SCALE_ZYX_UM,
    sha256_files,
    write_csv,
)


@dataclass(frozen=True)
class NamedRoot:
    name: str
    root: Path


def parse_named_root(value: str) -> NamedRoot:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("candidate roots must use NAME=/absolute/path")
    root = Path(raw_path).expanduser().resolve()
    if not root.is_dir():
        raise argparse.ArgumentTypeError(f"candidate root does not exist: {root}")
    return NamedRoot(name=name.strip(), root=root)


def row_point(row: dict[str, str]) -> np.ndarray:
    return np.asarray(
        (float(row["z"]), float(row["y"]), float(row["x"])),
        dtype=np.float64,
    ) * VOXEL_SCALE_ZYX_UM


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if list(reader.fieldnames or []) != list(FINAL_FIELDS):
            raise ValueError(
                f"Unexpected final-cell columns in {path}: {reader.fieldnames}"
            )
        return list(reader)


def build(args: argparse.Namespace) -> dict[str, object]:
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    if len(args.candidate_root) < 2:
        raise ValueError("At least two --candidate-root values are required")
    if args.dedup_radius_um < 0.0:
        raise ValueError("--dedup-radius-um cannot be negative")

    candidate_root = output / args.sample_name / "merged_candidate_cells"
    source_files: list[Path] = [Path(__file__).resolve()]
    output_files: list[Path] = []
    audit_rows: list[dict[str, object]] = []
    source_input_counts = {item.name: 0 for item in args.candidate_root}
    source_added_counts = {item.name: 0 for item in args.candidate_root}
    total_output = 0

    for frame in range(args.first_frame, args.last_frame + 1):
        accepted_rows: list[dict[str, str]] = []
        accepted_points: list[np.ndarray] = []
        for source_index, source in enumerate(args.candidate_root):
            path = source.root / f"t{frame:03d}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing candidate CSV: {path}")
            source_files.append(path)
            rows = read_rows(path)
            source_input_counts[source.name] += len(rows)

            # The first pool is the frozen base and is copied byte-for-byte at
            # row level. Later pools contribute only spatially novel centers.
            if source_index == 0:
                accepted_rows.extend(rows)
                accepted_points.extend(row_point(row) for row in rows)
                source_added_counts[source.name] += len(rows)
                for ordinal in range(len(rows)):
                    audit_rows.append(
                        {
                            "frame": frame,
                            "source": source.name,
                            "source_row": ordinal + 1,
                            "nearest_existing_um": "",
                            "selected": 1,
                            "decision": "frozen_base",
                        }
                    )
                continue

            existing_tree = (
                cKDTree(np.asarray(accepted_points, dtype=np.float64))
                if accepted_points
                else None
            )
            source_selected_points: list[np.ndarray] = []
            for ordinal, row in enumerate(rows, start=1):
                point = row_point(row)
                distances: list[float] = []
                if existing_tree is not None:
                    distances.append(float(existing_tree.query(point, k=1)[0]))
                if source_selected_points:
                    distances.append(
                        float(
                            np.min(
                                np.linalg.norm(
                                    np.asarray(source_selected_points) - point,
                                    axis=1,
                                )
                            )
                        )
                    )
                nearest = min(distances, default=float("inf"))
                selected = nearest > args.dedup_radius_um
                if selected:
                    accepted_rows.append(row)
                    accepted_points.append(point)
                    source_selected_points.append(point)
                    source_added_counts[source.name] += 1
                audit_rows.append(
                    {
                        "frame": frame,
                        "source": source.name,
                        "source_row": ordinal,
                        "nearest_existing_um": nearest,
                        "selected": int(selected),
                        "decision": "selected" if selected else "spatial_duplicate",
                    }
                )

        destination = candidate_root / f"t{frame:03d}.csv"
        write_csv(destination, FINAL_FIELDS, accepted_rows)
        output_files.append(destination)
        total_output += len(accepted_rows)

    output.mkdir(parents=True, exist_ok=True)
    audit_path = output / "candidate_pool_merge_audit.csv"
    write_csv(
        audit_path,
        [
            "frame",
            "source",
            "source_row",
            "nearest_existing_um",
            "selected",
            "decision",
        ],
        audit_rows,
    )
    manifest = {
        "schema": "biohub_cell_lumen_candidate_pool_merge_v1",
        "sample": args.sample_name,
        "frame_interval": [args.first_frame, args.last_frame],
        "dedup_radius_um": args.dedup_radius_um,
        "candidate_roots": [
            {"name": item.name, "root": str(item.root)}
            for item in args.candidate_root
        ],
        "source_input_counts": source_input_counts,
        "source_added_counts": source_added_counts,
        "total_candidate_count": total_output,
        "source_files_sha256": sha256_files(source_files),
        "candidate_files_sha256": sha256_files(output_files),
        "candidate_root": str(candidate_root),
        "merge_audit_csv": str(audit_path),
        "ground_truth_used_for_inference": False,
        "legacy_outputs_modified": False,
        "status": "PASS",
    }
    (output / "biohub_candidate_pool_merge_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-root",
        action="append",
        type=parse_named_root,
        required=True,
        help="Repeat NAME=/absolute/path in precedence order.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-name", required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=99)
    parser.add_argument("--dedup-radius-um", type=float, default=0.5)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.first_frame < 0 or args.last_frame < args.first_frame:
        raise ValueError("Invalid frame interval")
    print(json.dumps(build(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
