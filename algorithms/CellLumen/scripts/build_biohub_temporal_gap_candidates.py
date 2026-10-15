#!/usr/bin/env python3
"""Build opt-in temporal gap hypotheses from Cell Lumen candidate tracks.

The generator is deliberately independent of Biohub GEFF annotations.  It
uses only detector outputs before and after a short missing interval, preserving
the original final CSV files and writing hypotheses into a new directory for
downstream graph optimization or recall auditing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import yaml


VOXEL_SCALE_ZYX_UM = np.asarray((1.625, 0.40625, 0.40625), dtype=np.float64)
FINAL_FIELDS = (
    "file",
    "name",
    "x",
    "y",
    "z",
    "majorRadius",
    "bRadius",
    "minorRadius",
)


@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    max_gap_frames: int = 2
    endpoint_temporal_support_radius_um: float = 7.0
    conservative_novelty_radius_um: float = 7.0
    base_endpoint_radius_um: float = 4.0
    missing_node_exclusion_radius_um: float = 10.0
    max_motion_per_frame_um: float = 10.0
    bridge_dedup_radius_um: float = 2.0


@dataclass(frozen=True)
class Cell:
    frame: int
    candidate_id: int
    x: float
    y: float
    z: float
    major_radius: float
    b_radius: float
    minor_radius: float
    voxel_count: int = 0
    mean_intensity: float = math.nan

    @property
    def zyx(self) -> np.ndarray:
        return np.asarray((self.z, self.y, self.x), dtype=np.float64)


@dataclass(frozen=True)
class BridgeNode:
    node_id: int
    pair_id: int
    frame: int
    interpolation_fraction: float
    x: float
    y: float
    z: float
    major_radius: float
    b_radius: float
    minor_radius: float

    @property
    def zyx(self) -> np.ndarray:
        return np.asarray((self.z, self.y, self.x), dtype=np.float64)


def deep_merge(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    merged = dict(base)
    for key, value in override.items():
        if key == "base_config":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)  # type: ignore[arg-type]
        else:
            merged[key] = value
    return merged


def resolve_config(path: Path, chain: tuple[Path, ...] = ()) -> tuple[dict[str, object], list[Path]]:
    path = path.resolve()
    if path in chain:
        raise ValueError(f"Circular base_config chain: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Expected a YAML mapping: {path}")
    base_reference = raw.get("base_config")
    if base_reference is None:
        return dict(raw), [path]
    base_path = (path.parent / str(base_reference)).resolve()
    base, sources = resolve_config(base_path, chain + (path,))
    return deep_merge(base, raw), sources + [path]


def load_settings(config: Path) -> tuple[Settings, list[Path]]:
    resolved, sources = resolve_config(config)
    section = resolved.get("biohub_temporal_gap_rescue", {})
    if not isinstance(section, dict):
        raise TypeError("biohub_temporal_gap_rescue must be a YAML mapping")
    defaults = asdict(Settings())
    unknown = sorted(set(section) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown temporal gap settings: {', '.join(unknown)}")
    defaults.update(section)
    settings = Settings(**defaults)
    if not settings.enabled:
        raise RuntimeError(
            "Temporal gap rescue is disabled. Use a child YAML that explicitly sets "
            "biohub_temporal_gap_rescue.enabled: true."
        )
    if settings.max_gap_frames < 1:
        raise ValueError("max_gap_frames must be at least 1")
    for key, value in asdict(settings).items():
        if key != "enabled" and float(value) <= 0:
            raise ValueError(f"{key} must be positive")
    return settings, sources


def physical_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm((left - right) * VOXEL_SCALE_ZYX_UM))


def nearest(
    cell: Cell | BridgeNode,
    others: Sequence[Cell | BridgeNode],
) -> tuple[int | None, float]:
    if not others:
        return None, math.inf
    distances = np.asarray(
        [physical_distance(cell.zyx, other.zyx) for other in others],
        dtype=np.float64,
    )
    index = int(np.argmin(distances))
    return index, float(distances[index])


def locate_frame_file(roots: Sequence[Path], relative: Path, required: bool = True) -> Path | None:
    matches = [root / relative for root in roots if (root / relative).is_file()]
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous frame file {relative}: {matches}")
    if matches:
        return matches[0]
    if required:
        raise FileNotFoundError(f"Missing {relative} under roots: {list(roots)}")
    return None


def read_shadow(path: Path, frame: int) -> list[Cell]:
    cells: list[Cell] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["hypothesis"] != "split" or row["is_primary_component"] != "1":
                continue
            cells.append(
                Cell(
                    frame=frame,
                    candidate_id=int(row["candidate_id"]),
                    x=float(row["center_x"]),
                    y=float(row["center_y"]),
                    z=float(row["center_z_voxel"]),
                    major_radius=float(row["major_radius"]),
                    b_radius=float(row["b_radius"]),
                    minor_radius=float(row["minor_radius"]),
                    voxel_count=int(row["voxel_count"]),
                    mean_intensity=float(row["mean_intensity"]),
                )
            )
    return cells


def read_final(path: Path, frame: int) -> list[Cell]:
    cells: list[Cell] = []
    with path.open(newline="") as handle:
        for candidate_id, row in enumerate(csv.DictReader(handle), start=1):
            cells.append(
                Cell(
                    frame=frame,
                    candidate_id=candidate_id,
                    x=float(row["x"]),
                    y=float(row["y"]),
                    z=float(row["z"]),
                    major_radius=float(row["majorRadius"]),
                    b_radius=float(row["bRadius"]),
                    minor_radius=float(row["minorRadius"]),
                )
            )
    return cells


def mutual_nearest_support(
    source: Cell,
    source_frame: Sequence[Cell],
    neighbor_frame: Sequence[Cell],
    radius_um: float,
) -> float:
    neighbor_index, distance = nearest(source, neighbor_frame)
    if neighbor_index is None or distance > radius_um:
        return math.inf
    reverse_index, _ = nearest(neighbor_frame[neighbor_index], source_frame)
    if reverse_index is None or source_frame[reverse_index].candidate_id != source.candidate_id:
        return math.inf
    return distance


def interpolate(left: Cell, right: Cell, pair_id: int, node_id: int, frame: int) -> BridgeNode:
    fraction = (frame - left.frame) / (right.frame - left.frame)
    return BridgeNode(
        node_id=node_id,
        pair_id=pair_id,
        frame=frame,
        interpolation_fraction=fraction,
        x=(1.0 - fraction) * left.x + fraction * right.x,
        y=(1.0 - fraction) * left.y + fraction * right.y,
        z=(1.0 - fraction) * left.z + fraction * right.z,
        major_radius=(1.0 - fraction) * left.major_radius + fraction * right.major_radius,
        b_radius=(1.0 - fraction) * left.b_radius + fraction * right.b_radius,
        minor_radius=(1.0 - fraction) * left.minor_radius + fraction * right.minor_radius,
    )


def sha256_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(set(path.resolve() for path in paths), key=str):
        digest.update(str(path).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def build(args: argparse.Namespace) -> dict[str, object]:
    settings, config_sources = load_settings(args.config)
    if args.first_frame < args.context_first_frame:
        raise ValueError("first_frame cannot precede context_first_frame")
    if args.last_frame > args.context_last_frame:
        raise ValueError("last_frame cannot exceed context_last_frame")

    weak_roots = [path.resolve() for path in args.weak_shadow_root]
    conservative_roots = [path.resolve() for path in args.conservative_final_root]
    base_roots = [path.resolve() for path in args.base_final_root]
    for root in weak_roots + conservative_roots + base_roots:
        if not root.is_dir():
            raise NotADirectoryError(root)

    weak: dict[int, list[Cell]] = {}
    conservative: dict[int, list[Cell]] = {}
    base: dict[int, list[Cell]] = {}
    source_files: list[Path] = list(config_sources)
    for frame in range(args.context_first_frame, args.context_last_frame + 1):
        weak_path = locate_frame_file(
            weak_roots, Path(f"t{frame:03d}") / "candidates.csv", required=True
        )
        assert weak_path is not None
        weak[frame] = read_shadow(weak_path, frame)
        source_files.append(weak_path)

        base_path = locate_frame_file(base_roots, Path(f"t{frame:03d}.csv"), required=True)
        assert base_path is not None
        base[frame] = read_final(base_path, frame)
        source_files.append(base_path)

        conservative_path = locate_frame_file(
            conservative_roots, Path(f"t{frame:03d}.csv"), required=False
        )
        if conservative_path is not None:
            conservative[frame] = read_final(conservative_path, frame)
            source_files.append(conservative_path)

    left_support: dict[tuple[int, int], float] = {}
    right_support: dict[tuple[int, int], float] = {}
    for frame in range(args.context_first_frame, args.context_last_frame + 1):
        if frame > args.context_first_frame:
            for cell in weak[frame]:
                left_support[(frame, cell.candidate_id)] = mutual_nearest_support(
                    cell,
                    weak[frame],
                    weak[frame - 1],
                    settings.endpoint_temporal_support_radius_um,
                )
        if frame < args.context_last_frame:
            for cell in weak[frame]:
                right_support[(frame, cell.candidate_id)] = mutual_nearest_support(
                    cell,
                    weak[frame],
                    weak[frame + 1],
                    settings.endpoint_temporal_support_radius_um,
                )

    endpoint_cache: dict[tuple[int, int, str], tuple[bool, float, float, float]] = {}

    def endpoint_status(cell: Cell, side: str) -> tuple[bool, float, float, float]:
        key = (cell.frame, cell.candidate_id, side)
        if key in endpoint_cache:
            return endpoint_cache[key]
        support = (
            left_support.get((cell.frame, cell.candidate_id), math.inf)
            if side == "left"
            else right_support.get((cell.frame, cell.candidate_id), math.inf)
        )
        conservative_distance = nearest(cell, conservative.get(cell.frame, []))[1]
        base_distance = nearest(cell, base[cell.frame])[1]
        valid = (
            support <= settings.endpoint_temporal_support_radius_um
            and conservative_distance > settings.conservative_novelty_radius_um
            and base_distance <= settings.base_endpoint_radius_um
        )
        result = (valid, support, conservative_distance, base_distance)
        endpoint_cache[key] = result
        return result

    accepted_pairs: list[dict[str, object]] = []
    proposed_nodes: list[BridgeNode] = []
    rejection_counts = {
        "pair_trials": 0,
        "left_endpoint_rejected": 0,
        "right_endpoint_rejected": 0,
        "motion_rejected": 0,
        "occupied_gap_rejected": 0,
        "accepted_pairs": 0,
    }

    pair_id = 0
    next_node_id = 1
    for left_frame in range(args.context_first_frame + 1, args.last_frame + 1):
        for gap_frames in range(1, settings.max_gap_frames + 1):
            right_frame = left_frame + gap_frames + 1
            missing_frames = list(range(left_frame + 1, right_frame))
            if not missing_frames or missing_frames[0] < args.first_frame:
                continue
            if missing_frames[-1] > args.last_frame or right_frame >= args.context_last_frame:
                continue
            for left in weak[left_frame]:
                left_valid, left_temporal, left_novelty, left_base = endpoint_status(left, "left")
                for right in weak[right_frame]:
                    rejection_counts["pair_trials"] += 1
                    if not left_valid:
                        rejection_counts["left_endpoint_rejected"] += 1
                        continue
                    right_valid, right_temporal, right_novelty, right_base = endpoint_status(
                        right, "right"
                    )
                    if not right_valid:
                        rejection_counts["right_endpoint_rejected"] += 1
                        continue
                    span_um = physical_distance(left.zyx, right.zyx)
                    step_um = span_um / (gap_frames + 1)
                    if step_um > settings.max_motion_per_frame_um:
                        rejection_counts["motion_rejected"] += 1
                        continue

                    tentative = [
                        interpolate(left, right, pair_id + 1, next_node_id + index, frame)
                        for index, frame in enumerate(missing_frames)
                    ]
                    gap_base_distances = [nearest(node, base[node.frame])[1] for node in tentative]
                    if any(
                        distance <= settings.missing_node_exclusion_radius_um
                        for distance in gap_base_distances
                    ):
                        rejection_counts["occupied_gap_rejected"] += 1
                        continue

                    pair_id += 1
                    accepted_pairs.append(
                        {
                            "pair_id": pair_id,
                            "gap_frames": gap_frames,
                            "left_frame": left.frame,
                            "left_candidate_id": left.candidate_id,
                            "left_z": left.z,
                            "left_y": left.y,
                            "left_x": left.x,
                            "right_frame": right.frame,
                            "right_candidate_id": right.candidate_id,
                            "right_z": right.z,
                            "right_y": right.y,
                            "right_x": right.x,
                            "endpoint_span_um": span_um,
                            "motion_per_frame_um": step_um,
                            "left_previous_mutual_nearest_um": left_temporal,
                            "right_next_mutual_nearest_um": right_temporal,
                            "left_conservative_novelty_um": left_novelty,
                            "right_conservative_novelty_um": right_novelty,
                            "left_base_representation_um": left_base,
                            "right_base_representation_um": right_base,
                            "minimum_gap_base_distance_um": min(gap_base_distances),
                        }
                    )
                    proposed_nodes.extend(tentative)
                    next_node_id += len(tentative)

    rejection_counts["accepted_pairs"] = len(accepted_pairs)

    # Multiple endpoint pairs may propose essentially the same missing center.
    # Keep one spatial hypothesis per frame while retaining every accepted pair
    # in the audit table for later graph scoring.
    selected_nodes: list[BridgeNode] = []
    deduplicated_nodes = 0
    for node in proposed_nodes:
        same_frame = [selected for selected in selected_nodes if selected.frame == node.frame]
        if same_frame and nearest(node, same_frame)[1] <= settings.bridge_dedup_radius_um:
            deduplicated_nodes += 1
            continue
        selected_nodes.append(node)

    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    candidate_root = output / args.sample_name / "temporal_gap_candidate_cells"
    candidate_root.mkdir(parents=True, exist_ok=True)

    nodes_by_frame: dict[int, list[BridgeNode]] = {}
    for node in selected_nodes:
        nodes_by_frame.setdefault(node.frame, []).append(node)

    output_files: list[Path] = []
    base_candidate_count = 0
    for frame in range(args.first_frame, args.last_frame + 1):
        source = locate_frame_file(base_roots, Path(f"t{frame:03d}.csv"), required=True)
        assert source is not None
        with source.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        base_candidate_count += len(rows)
        for ordinal, node in enumerate(nodes_by_frame.get(frame, []), start=1):
            rows.append(
                {
                    "file": f"t{frame:03d}.tif",
                    "name": f"t{frame:03d}_temporal_gap_{ordinal:04d}",
                    "x": f"{node.x:.9g}",
                    "y": f"{node.y:.9g}",
                    "z": f"{node.z:.9g}",
                    "majorRadius": f"{node.major_radius:.9g}",
                    "bRadius": f"{node.b_radius:.9g}",
                    "minorRadius": f"{node.minor_radius:.9g}",
                }
            )
        destination = candidate_root / f"t{frame:03d}.csv"
        write_csv(destination, FINAL_FIELDS, rows)
        output_files.append(destination)

    pair_fields = list(accepted_pairs[0]) if accepted_pairs else ["pair_id"]
    write_csv(output / "temporal_gap_pairs.csv", pair_fields, accepted_pairs)
    node_rows = [asdict(node) for node in selected_nodes]
    node_fields = list(node_rows[0]) if node_rows else ["node_id"]
    write_csv(output / "temporal_gap_nodes.csv", node_fields, node_rows)

    manifest = {
        "schema": "biohub_cell_lumen_temporal_gap_hypotheses_v1",
        "sample": args.sample_name,
        "config": str(args.config.resolve()),
        "resolved_config_chain": [str(path) for path in config_sources],
        "settings": asdict(settings),
        "frame_interval": [args.first_frame, args.last_frame],
        "context_interval": [args.context_first_frame, args.context_last_frame],
        "weak_shadow_roots": [str(path) for path in weak_roots],
        "conservative_final_roots": [str(path) for path in conservative_roots],
        "base_final_roots": [str(path) for path in base_roots],
        "source_files_sha256": sha256_files(source_files),
        "candidate_files_sha256": sha256_files(output_files),
        "base_candidate_count": base_candidate_count,
        "accepted_endpoint_pairs": len(accepted_pairs),
        "proposed_bridge_nodes_before_deduplication": len(proposed_nodes),
        "deduplicated_bridge_nodes": deduplicated_nodes,
        "selected_bridge_hypotheses": len(selected_nodes),
        "total_candidate_count": base_candidate_count + len(selected_nodes),
        "selected_bridge_hypotheses_by_frame": {
            str(frame): len(nodes) for frame, nodes in sorted(nodes_by_frame.items())
        },
        "filter_counts": rejection_counts,
        "candidate_root": str(candidate_root),
        "accepted_pairs_csv": str(output / "temporal_gap_pairs.csv"),
        "selected_nodes_csv": str(output / "temporal_gap_nodes.csv"),
        "ground_truth_used_for_inference": False,
        "legacy_outputs_modified": False,
        "important_limitation": (
            "These are temporal hypotheses, not final selected cells. A graph optimizer "
            "must choose among them before competition submission."
        ),
        "status": "PASS",
    }
    (output / "biohub_temporal_gap_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weak-shadow-root", type=Path, action="append", required=True)
    parser.add_argument("--conservative-final-root", type=Path, action="append", required=True)
    parser.add_argument("--base-final-root", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-name", required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=19)
    parser.add_argument("--context-first-frame", type=int, default=0)
    parser.add_argument("--context-last-frame", type=int, default=21)
    return parser


def main() -> int:
    result = build(build_parser().parse_args())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
