#!/usr/bin/env python3
"""Build a non-destructive audit index for Biohub Cell Lumen experiments.

The Biohub GEFF annotations are sparse, so unmatched candidates cannot be
called false positives and a true F1 score cannot be calculated.  This index
therefore reports ``ExtraEst~`` from the sample-level node-count estimate and
``F1~NA`` while preserving the measurable miss count, sparse-GT recall, and
total candidate burden.  The extra estimate is explicitly approximate because
the metadata provides one count for the complete time series, not each frame.

Original run directories are never moved or renamed.  The script creates
human-readable symbolic links so absolute paths embedded in manifests and
evaluation JSON files remain valid for reproducibility.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path


SUMMARY_PRIORITY = (
    "evaluation_final_csv",
    "evaluation_primary_split",
    "evaluation_all_split",
    "evaluation_merged",
    "evaluation",
)

RAW_RECALL_BEST = "0716_final_exp012_low_threshold_default_center_f000_019"
RESEARCH_BASE = "0716_exp012_low_threshold_shadow_probe_f000_019"
BEST_FINAL_OUTPUT = "0716_final_exp012_low_threshold_default_center_f000_019"
TEMPORAL_RECALL_CEILING = "0716_exp016_temporal_gap_hypotheses_f000_019"
FROZEN_FINAL_OUTPUTS = {
    "0717_✅_exp036_Miss0_EstCountPlus6118_Recall1.000_dropout_peak_repro_f000_099",
    "0717_✅_exp063_Miss0_EstCountPlus35497_Recall1.000_pruned_boundary_temporal_geometry_repro_6bba_0e7c0d07_f000_099",
}


@dataclass(frozen=True)
class RunRecord:
    source: Path
    sample: str
    evaluation: Path | None
    candidate_mode: str
    first_frame: int | None
    last_frame: int | None
    candidates: int | None
    sparse_gt: int | None
    matched: int | None
    misses: int | None
    recall: float | None
    config_recorded: str
    config: str
    status: str


@dataclass(frozen=True)
class NodeEstimate:
    total_nodes: int
    first_frame: int
    last_frame: int
    annotation_first_frame: int
    annotation_last_frame: int
    sample_zarr: Path

    @property
    def frame_count(self) -> int:
        return self.last_frame - self.first_frame + 1

    def proportional_count(self, first_frame: int, last_frame: int) -> float:
        selected_frames = last_frame - first_frame + 1
        return self.total_nodes * selected_frames / self.frame_count


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def read_node_estimate(geff: Path, sample_zarr: Path) -> NodeEstimate:
    metadata = load_json(geff / "zarr.json")
    geff_metadata = metadata["attributes"]["geff"]
    total_nodes = int(geff_metadata["extra"]["estimated_number_of_nodes"])
    time_axis = next(axis for axis in geff_metadata["axes"] if axis["name"] == "t")
    image_metadata_path = sample_zarr / "0" / "zarr.json"
    image_metadata = load_json(image_metadata_path)
    shape = image_metadata.get("shape")
    if not isinstance(shape, list) or not shape or int(shape[0]) <= 0:
        raise ValueError(f"Invalid image-array shape in {image_metadata_path}")
    frame_count = int(shape[0])
    return NodeEstimate(
        total_nodes=total_nodes,
        first_frame=0,
        last_frame=frame_count - 1,
        annotation_first_frame=int(time_axis["min"]),
        annotation_last_frame=int(time_axis["max"]),
        sample_zarr=sample_zarr,
    )


def canonical_evaluation(run: Path) -> Path | None:
    for directory in SUMMARY_PRIORITY:
        candidate = run / directory / "evaluation_summary.json"
        if candidate.is_file():
            return candidate
    audit = run / "audit_summary.json"
    if audit.is_file():
        return audit
    return None


def manifest_config(run: Path) -> str:
    manifests = sorted(run.glob("**/biohub_*_manifest.json"))
    for manifest in manifests:
        data = load_json(manifest)
        config = data.get("config")
        if config:
            return str(config)
    return ""


def config_rename_map() -> dict[str, str]:
    """Map immutable manifest basenames to the current archived YAML paths.

    Historical manifests deliberately retain the absolute config path written
    at run time. After configuration cleanup that path may no longer exist, so
    result indexes expose both the original record and this audited live path.
    """
    root = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "biohub_kaggle"
    )
    mapping: dict[str, str] = {}
    audits = list(root.glob("experiments/*/CONFIG_RENAME_AUDIT.csv"))
    audits.extend(root.glob("Best/*/CONFIG_RENAME_AUDIT.csv"))
    for audit in sorted(audits):
        with audit.open(newline="") as handle:
            for row in csv.DictReader(handle):
                old_name = row["old_config_file"]
                current = (audit.parent / row["new_config_file"]).resolve()
                prior = mapping.get(old_name)
                if prior is not None and prior != str(current):
                    raise ValueError(f"Ambiguous archived config name: {old_name}")
                mapping[old_name] = str(current)
    return mapping


def current_config_path(recorded: str, rename_map: dict[str, str]) -> str:
    if not recorded:
        return ""
    if Path(recorded).is_file():
        return recorded
    return rename_map.get(Path(recorded).name, recorded)


def run_sample(run: Path) -> str:
    """Return the sample recorded by evaluation or inference manifests.

    Result roots contain experiments from multiple Biohub samples.  The GEFF
    node-count estimate is sample-specific, so silently mixing those runs
    would produce incorrect ExtraEst values.  Prefer structured metadata over
    directory-name inference; the latter is intentionally not used here.
    """
    structured_files: list[Path] = []
    evaluation = canonical_evaluation(run)
    if evaluation is not None:
        structured_files.append(evaluation)
    structured_files.extend(sorted(run.glob("**/biohub_*_manifest.json")))
    for path in structured_files:
        data = load_json(path)
        sample = data.get("sample")
        if sample:
            return str(sample)
    return ""


def read_record(
    run: Path,
    sample: str,
    rename_map: dict[str, str],
) -> RunRecord:
    evaluation = canonical_evaluation(run)
    config_recorded = manifest_config(run)
    config = current_config_path(config_recorded, rename_map)
    if evaluation is None:
        return RunRecord(
            source=run,
            sample=sample,
            evaluation=None,
            candidate_mode="",
            first_frame=None,
            last_frame=None,
            candidates=None,
            sparse_gt=None,
            matched=None,
            misses=None,
            recall=None,
            config_recorded=config_recorded,
            config=config,
            status="AUXILIARY_OR_UNEVALUATED",
        )

    data = load_json(evaluation)
    if data.get("schema") == "biohub_cross_source_nms_audit_v1":
        best = data["best_operating_point"]
        interval = data["frame_interval"]
        return RunRecord(
            source=run,
            sample=sample,
            evaluation=evaluation,
            candidate_mode="cross_source_nms_audit_only",
            first_frame=int(interval[0]),
            last_frame=int(interval[1]),
            candidates=int(best["selected_candidates"]),
            sparse_gt=int(best["sparse_gt_nodes"]),
            matched=int(best["matched_sparse_gt"]),
            misses=int(best["misses"]),
            recall=float(best["sparse_gt_recall"]),
            config_recorded=config_recorded,
            config=config,
            status="AUDIT_ONLY_NOT_MATERIALIZED",
        )
    interval = data.get("frame_interval", [None, None])
    return RunRecord(
        source=run,
        sample=sample,
        evaluation=evaluation,
        candidate_mode=str(data.get("candidate_mode", "")),
        first_frame=int(interval[0]) if interval[0] is not None else None,
        last_frame=int(interval[1]) if interval[1] is not None else None,
        candidates=int(data["total_candidates"]),
        sparse_gt=int(data["sparse_gt_nodes"]),
        matched=int(data["matched_sparse_gt_nodes"]),
        misses=int(data["unmatched_sparse_gt_nodes"]),
        recall=float(data["sparse_gt_recall"]),
        config_recorded=config_recorded,
        config=config,
        status=str(data.get("status", "")),
    )


def sort_key(record: RunRecord) -> tuple[object, ...]:
    if record.misses is None:
        return (1, 10**9, 1, 1, 0, 10**9, record.source.name)
    frame_count = (
        record.last_frame - record.first_frame + 1
        if record.first_frame is not None and record.last_frame is not None
        else 0
    )
    return (
        0,
        record.misses,
        0 if record.source.name in FROZEN_FINAL_OUTPUTS else 1,
        0 if record.status == "PASS" else 1,
        -frame_count,
        record.candidates or 10**9,
        record.source.name,
    )


def marker(record: RunRecord) -> str:
    if record.matched is not None and record.matched == record.sparse_gt:
        if record.source.name in FROZEN_FINAL_OUTPUTS:
            return "✅◆_"
        if record.source.name == TEMPORAL_RECALL_CEILING:
            return "✅🚀_"
        return "✅_"
    if record.source.name == RAW_RECALL_BEST == BEST_FINAL_OUTPUT:
        return "⭐◆_"
    if record.source.name == RAW_RECALL_BEST:
        return "⭐_"
    if record.source.name == RESEARCH_BASE:
        return "⚜️_"
    if record.source.name == BEST_FINAL_OUTPUT:
        return "◆_"
    return ""


def estimated_excess(record: RunRecord, estimate: NodeEstimate) -> tuple[float, float]:
    if record.candidates is None or record.first_frame is None or record.last_frame is None:
        return (float("nan"), float("nan"))
    expected = estimate.proportional_count(record.first_frame, record.last_frame)
    return (record.candidates - expected, record.candidates / expected)


def link_name(record: RunRecord, sequence: int, estimate: NodeEstimate) -> str:
    method = record.source.name
    for prefix in ("0716_", "0717_"):
        method = method.removeprefix(prefix)
    if record.misses is None:
        metrics = "MissNA_ExtraEst~NA_F1~NA_RecallNA_CandNA"
    else:
        excess, _ = estimated_excess(record, estimate)
        excess_text = f"{excess:+.0f}"
        metrics = (
            f"Miss{record.misses:03d}_ExtraEst~{excess_text}_F1~NA_"
            f"Recall{100.0 * (record.recall or 0.0):05.2f}_"
            f"Cand{record.candidates:05d}"
        )
    return f"{sequence:02d}_{marker(record)}{metrics}_{method}"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def build_index(
    root: Path,
    index_name: str,
    estimate: NodeEstimate,
    sample_name: str,
) -> Path:
    index = root / index_name
    index.mkdir(parents=True, exist_ok=True)

    # Only remove links generated inside this audit index.  Original outputs
    # and any real directories are deliberately untouchable.
    for child in index.iterdir():
        if child.is_symlink():
            child.unlink()

    runs = [
        path
        for path in root.iterdir()
        if path.is_dir() and path.name != index_name and not path.name.startswith("_RESULT_INDEX")
    ]
    sample_runs = [(run, run_sample(run)) for run in runs]
    rename_map = config_rename_map()
    records = sorted(
        (
            read_record(run, sample, rename_map)
            for run, sample in sample_runs
            if sample == sample_name
        ),
        key=sort_key,
    )
    if not records:
        raise RuntimeError(f"No structured experiment records found for {sample_name}")
    record_names = {record.source.name for record in records}
    rows: list[dict[str, object]] = []

    for sequence, record in enumerate(records, start=1):
        name = link_name(record, sequence, estimate)
        link = index / name
        relative_target = os.path.relpath(record.source, start=index)
        link.symlink_to(relative_target, target_is_directory=True)
        if record.first_frame is None or record.last_frame is None:
            expected_nodes: float | str = "NA"
            excess_nodes: float | str = "NA"
            candidate_ratio: float | str = "NA"
        else:
            expected_nodes = estimate.proportional_count(
                record.first_frame, record.last_frame
            )
            excess_nodes, candidate_ratio = estimated_excess(record, estimate)
        rows.append(
            {
                "rank": sequence,
                "marker": marker(record).rstrip("_"),
                "sample": record.sample,
                "link_name": name,
                "original_directory": record.source.name,
                "frame_interval": (
                    f"{record.first_frame}-{record.last_frame}"
                    if record.first_frame is not None
                    else "NA"
                ),
                "candidate_mode": record.candidate_mode or "NA",
                "candidates": record.candidates if record.candidates is not None else "NA",
                "sparse_gt": record.sparse_gt if record.sparse_gt is not None else "NA",
                "matched_sparse_gt": record.matched if record.matched is not None else "NA",
                "miss": record.misses if record.misses is not None else "NA",
                "sparse_gt_recall": (
                    f"{record.recall:.9f}" if record.recall is not None else "NA"
                ),
                "estimated_nodes_proportional": (
                    f"{expected_nodes:.3f}" if isinstance(expected_nodes, float) else "NA"
                ),
                "extra_estimated_proportional": (
                    f"{excess_nodes:+.3f}" if isinstance(excess_nodes, float) else "NA"
                ),
                "candidate_to_estimate_ratio": (
                    f"{candidate_ratio:.6f}" if isinstance(candidate_ratio, float) else "NA"
                ),
                "extra": "APPROXIMATE_FROM_FULL_SEQUENCE_ESTIMATE",
                "f1": "NA_SPARSE_GT",
                "config_recorded": record.config_recorded,
                "config": record.config,
                "evaluation_json": str(record.evaluation or ""),
                "status": record.status,
            }
        )

    write_csv(index / "RESULTS_INDEX.csv", rows)
    sample_specific_markers = ""
    if RAW_RECALL_BEST in record_names:
        sample_specific_markers = f"""
- `⭐◆`: highest measured frames 0-19 recall and best final-CSV output
  (`{RAW_RECALL_BEST}`).
- `⚜️`: recommended candidate-pool base for targeted temporal rescue
  (`{RESEARCH_BASE}`).
"""
    readme = f"""# Biohub Cell Lumen Result Index

This is a non-destructive index of {len(records)} original output directories
for Biohub sample `{sample_name}`.
Every result link points to the untouched run directory containing its logs,
manifests, candidate files, and evaluations.

## Naming

- `MissNNN`: unmatched sparse GEFF centers within the official 7 um radius.
- `ExtraEst~NNN`: candidate count minus a proportional share of the metadata
  estimate.  This sample estimates {estimate.total_nodes:,} nodes over the
  image Zarr's {estimate.frame_count} frames; a 20-frame run is therefore compared with
  {estimate.proportional_count(0, 19):,.0f}.  The tilde is essential: cell
  counts can vary over time and the metadata contains no per-frame estimate.
- `F1~NA`: true precision and F1 cannot be computed from sparse GEFF labels.
- `RecallNN.NN`: recall measured only on available sparse GEFF centers.
- `CandNNNNN`: total detector candidates in the selected evaluation layer.
- `✅`: every available sparse GT center in that evaluated interval matched.
- `✅◆`: independently reproduced full-sequence frozen result.
- `✅🚀`: all sparse GT centers matched by the EXP016 temporal-hypothesis
  candidate pool.  This is the measured recall ceiling, not a final graph.
{sample_specific_markers}

`RESULTS_INDEX.csv` contains exact source paths. `config_recorded` preserves
the immutable path written by the historical manifest; `config` translates a
renamed path to the current audited YAML location when available.
Original directories were not renamed because their JSON manifests contain
absolute paths whose mutation would weaken reproducibility.

`ExtraEst~` is a candidate-burden diagnostic, not an official false-positive
count.  Shadow runs intentionally contain mutually exclusive hypotheses.  The
competition's over-prediction penalty must ultimately be measured on the final
selected graph across all {estimate.frame_count} frames.

The paired image Zarr, not the sparse GEFF time-axis extent, defines the full
sequence length. Sparse annotations in this sample occur only over frames
{estimate.annotation_first_frame}-{estimate.annotation_last_frame}; that range
must not be used to extrapolate `estimated_number_of_nodes`.
"""
    (index / "README.md").write_text(readme)
    manifest = {
        "schema": "biohub_cell_lumen_result_index_v1",
        "root": str(root),
        "index": str(index),
        "sample": sample_name,
        "run_count": len(records),
        "raw_recall_best": RAW_RECALL_BEST if RAW_RECALL_BEST in record_names else None,
        "research_base": RESEARCH_BASE if RESEARCH_BASE in record_names else None,
        "best_final_output": (
            BEST_FINAL_OUTPUT if BEST_FINAL_OUTPUT in record_names else None
        ),
        "temporal_recall_ceiling": (
            TEMPORAL_RECALL_CEILING
            if TEMPORAL_RECALL_CEILING in record_names
            else None
        ),
        "estimated_number_of_nodes_full_sequence": estimate.total_nodes,
        "estimated_node_frame_interval": [estimate.first_frame, estimate.last_frame],
        "sparse_annotation_frame_interval": [
            estimate.annotation_first_frame,
            estimate.annotation_last_frame,
        ],
        "sample_zarr": str(estimate.sample_zarr),
        "estimated_nodes_first_20_proportional": estimate.proportional_count(0, 19),
        "ground_truth_is_sparse": True,
        "extra_is_exact": False,
        "extra_proxy": "candidate_count_minus_proportional_full_sequence_estimate",
        "f1_is_computable": False,
        "original_directories_modified": False,
    }
    (index / "INDEX_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--geff", type=Path, required=True)
    parser.add_argument(
        "--sample-zarr",
        type=Path,
        help="Paired image Zarr; defaults to the GEFF sibling with .zarr suffix.",
    )
    parser.add_argument(
        "--sample-name",
        required=True,
        help="Only index runs whose structured metadata records this sample.",
    )
    parser.add_argument("--index-name", default="_RESULT_INDEX_0716")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    geff = args.geff.resolve()
    if not geff.is_dir():
        raise NotADirectoryError(geff)
    sample_zarr = (
        args.sample_zarr.resolve()
        if args.sample_zarr is not None
        else geff.with_suffix(".zarr")
    )
    if not sample_zarr.is_dir():
        raise NotADirectoryError(sample_zarr)
    estimate = read_node_estimate(geff, sample_zarr)
    index = build_index(root, args.index_name, estimate, args.sample_name)
    print(index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
