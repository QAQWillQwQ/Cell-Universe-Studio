"""Resolve a showcase from one Studio GT CSV without altering annotations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json

from ..tracking.lineage_selection import (
    CsvSelection, TiffMatch, assert_selection_unchanged, inspect_csv_selection, resolve_tiffs,
)


# Highest first. Keep the UI, saved jobs and worker defaults in sync.
RESOLUTIONS = {
    (3840, 2160): "4K UHD", (1920, 1080): "Full HD", (1280, 720): "HD",
    (960, 540): "Share", (640, 360): "Small", (480, 270): "Email",
}
# H.264 constant rate factor, GIF palette size
QUALITY_PRESETS = {"Maximum": (14, 256), "Balanced": (18, 192), "Compact": (23, 128)}


@dataclass(frozen=True)
class VideoSource:
    selection: CsvSelection
    matches: tuple[TiffMatch, ...]
    needs_review: bool


def inspect_video_source(csv_path, settings=None, tiff_folder=None) -> VideoSource:
    selection = inspect_csv_selection([csv_path], for_generation=False)
    if selection.gaps:
        raise ValueError("GT CSV is missing frames: " + ", ".join(map(str, selection.gaps)))
    if tiff_folder:
        from ..datasets.dataset_ground_truth import direct_tiff_files
        from ..editor.initial_state_tool import natural_tiff_sort_key
        folder = Path(tiff_folder).expanduser().resolve()
        volumes = tuple(sorted(direct_tiff_files(folder), key=natural_tiff_sort_key))
        if not volumes:
            raise ValueError("No original TIFF frames found in this folder.")
        matches = (TiffMatch(volumes, folder, folder.name, "Chosen TIFF folder"),)
    else:
        matches = resolve_tiffs(selection, settings)
    with selection.paths[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    needs_review = "needsreview" in selection.paths[0].name.casefold() or any(
        row.get("autoLineageStatus", "").casefold() == "needs_review"
        or row.get("autoLineageReviewStatus", "").casefold() == "not_reviewed" for row in rows)
    return VideoSource(selection, matches, needs_review)


def prepare_video_source(source: VideoSource, match: TiffMatch):
    """Use the editor's exact TIFF mapping, radii and saved physical calibration."""
    from ..tracking.auto_lineage_io import load_selection
    from ..editor.initial_state_tool import read_tiff_voxel_size_metadata
    assert_selection_unchanged(source.selection)
    scale = source.selection.scale_zyx
    if scale is None:
        metadata = read_tiff_voxel_size_metadata(match.volume_paths[0])
        if not all(axis in metadata for axis in "zyx"):
            raise ValueError("No complete voxel calibration in CSV or TIFF. Save calibrated GT in Cell Initializer first.")
        scale = tuple(metadata[axis][0] for axis in "zyx")
    z_scale = scale[0] / ((scale[1] + scale[2]) * .5)
    prepared = load_selection(source.selection.paths, match.volume_paths, z_scale,
                              scale, source.selection.dataset_name)
    if prepared.frames != source.selection.frames:
        raise ValueError("GT frames do not match the TIFF sequence; choose its original TIFF folder.")
    assert_selection_unchanged(source.selection)
    return prepared


def export_worker_command(arguments: list[str]) -> list[str]:
    import os
    import sys
    if getattr(sys, "frozen", False):
        worker = Path(sys.executable).with_name("CellGenesisWorker" + (".exe" if os.name == "nt" else ""))
        return [str(worker), "--studio-video-export", *arguments]
    return [sys.executable, "-B", "-u", "-m", "celluniverse_napari_app.export.showcase", *arguments]


def write_export_job(path, source: VideoSource, match: TiffMatch, **options) -> None:
    """Pin both source snapshot and exact sequence; don't resolve differently in a worker."""
    assert_selection_unchanged(source.selection)
    document = dict(options, csv=str(source.selection.paths[0]),
                    csv_sha256=source.selection.source_hashes[source.selection.paths[0]],
                    volumes=[str(p) for p in match.volume_paths], needs_review=source.needs_review)
    Path(path).write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")


def source_from_job(job):
    csv_path = Path(job["csv"])
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != job["csv_sha256"]:
        raise ValueError("GT CSV changed after selection. Choose it again before exporting.")
    selection = inspect_csv_selection([csv_path], for_generation=False)
    volumes = tuple(Path(p) for p in job["volumes"])
    if not volumes or not all(p.is_file() for p in volumes):
        raise ValueError("Original TIFF sequence is unavailable. Connect its disk or choose a new folder.")
    source = VideoSource(selection, (), bool(job["needs_review"]))
    match = TiffMatch(volumes, volumes[0].parent, selection.dataset_name, "Confirmed sequence")
    return source, prepare_video_source(source, match)
