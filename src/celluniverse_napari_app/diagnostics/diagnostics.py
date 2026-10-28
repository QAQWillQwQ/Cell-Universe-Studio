"""Human observations about specific cells, written for a model to read.

The point of this file format is to remove guessing. When someone says "these
ones are over split", the report says exactly which centers they meant, in the
same coordinates the run used, next to the config and the log that produced
them. A model reading it never has to infer which cells were being discussed.
"""

from __future__ import annotations

from .._locations import STUDIO_ROOT

import json
import os
import re
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path


REPORT_SCHEMA_VERSION = 1

# Short labels people actually reach for, offered as one click presets. Free
# text stays available; these only save typing for the common calls.
PRESET_OBSERVATIONS: tuple[str, ...] = (
    "Over split, one cell detected as several",
    "Under split, several cells merged into one",
    "Missed completely, no detection here",
    "False positive, detection with no cell",
    "Center offset from the real cell",
    "Boundary wrong on an irregular long cell",
    "Internal bright peak split into extras",
    "Dim cell lost in background",
)


def _slug(value: str, *, limit: int = 48) -> str:
    """Filesystem safe fragment that a person can still read at a glance."""

    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "-", str(value)).strip("-._")
    if not cleaned:
        cleaned = "unknown"
    return cleaned[:limit]


@dataclass
class DiagnosticCell:
    """One cell the observation is about, kept in run coordinates."""

    name: str
    index: int
    x: float
    y: float
    z: float
    category: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class DiagnosticNote:
    observation: str
    cells: list[DiagnosticCell] = field(default_factory=list)
    created_at: str = ""

    def as_dict(self) -> dict:
        return {
            "observation": self.observation,
            "cell_count": len(self.cells),
            "cells": [cell.as_dict() for cell in self.cells],
            "created_at": self.created_at,
        }


@dataclass
class DiagnosticReport:
    """Everything a model needs to act on one frame's observations."""

    dataset_name: str = ""
    dataset_path: str = ""
    frame_path: str = ""
    frame_number: int = -1
    frame_index: int = -1
    config_path: str = ""
    config_name: str = ""
    voxel_size_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0)
    total_detected_cells: int = 0
    notes: list[DiagnosticNote] = field(default_factory=list)
    # Every detection on the frame, not just the labelled ones, so a reader
    # can see what the run produced around the cells being discussed.
    detections: list[dict] = field(default_factory=list)
    # Where the heavy outputs live. The 3D mask is tens of megabytes and has
    # no business inside a JSON a model has to read, so it is referenced.
    artifacts: dict = field(default_factory=dict)
    run_log: list[str] = field(default_factory=list)
    created_at: str = ""
    schema_version: int = REPORT_SCHEMA_VERSION

    def as_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "reading_guide": (
                "Every entry under notes is a human eye observation about the "
                "cells listed with it. Coordinates are voxel indices in the "
                "frame named by frame_path, x y z, matching the run that "
                "produced them. detections lists every cell the run found on "
                "this frame with its ellipsoid geometry, artifacts points at "
                "the heavy outputs such as the 3D instance mask, and run_log "
                "is the Cell Lumen output for that run."
            ),
            "dataset": {
                "name": self.dataset_name,
                "path": self.dataset_path,
            },
            "frame": {
                "path": self.frame_path,
                "number": self.frame_number,
                "sequence_index": self.frame_index,
            },
            "config": {
                "path": self.config_path,
                "name": self.config_name,
            },
            "voxel_size_xyz": list(self.voxel_size_xyz),
            "total_detected_cells": self.total_detected_cells,
            "note_count": len(self.notes),
            "notes": [note.as_dict() for note in self.notes],
            "detections": list(self.detections),
            "artifacts": dict(self.artifacts),
            "run_log": list(self.run_log),
        }


def _user_data_directory(
    *, environ: dict[str, str] | None = None, system: str | None = None,
    home: Path | None = None,
) -> Path:
    """Choose durable per-user state without assuming macOS on every host."""
    env = os.environ if environ is None else environ
    host = sys.platform if system is None else system
    user_home = Path.home() if home is None else Path(home)
    if host == "win32":
        configured = env.get("LOCALAPPDATA", "").strip() or env.get("APPDATA", "").strip()
        base = Path(configured).expanduser() if configured else user_home / "AppData" / "Local"
    elif host == "darwin":
        base = user_home / "Library" / "Application Support"
    else:
        configured = env.get("XDG_DATA_HOME", "").strip()
        candidate = Path(configured).expanduser() if configured else None
        # XDG defines relative directory values as invalid. Never turn them
        # into an accidental dependency on the application's working folder.
        base = candidate if candidate is not None and candidate.is_absolute() else user_home / ".local" / "share"
    return base / "Cell Genesis Studio"


def diagnostics_root() -> Path:
    """Where reports live. Beside the other durable app state."""

    configured = os.environ.get("CELL_GENESIS_DIAGNOSTICS_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    recovery = os.environ.get("CELL_GENESIS_RECOVERY_DIR", "").strip()
    if recovery:
        return Path(recovery).expanduser().parent / "diagnostics"
    project_root = STUDIO_ROOT
    source_target = project_root / ".diagnostics"
    # Preserve the established source-workflow location when writable. Frozen
    # apps must never try to save reports into their installed resource tree.
    if (not getattr(sys, "frozen", False)
            and (project_root / "pyproject.toml").is_file()
            and os.access(source_target if source_target.exists() else project_root, os.W_OK)):
        return source_target
    return _user_data_directory() / "diagnostics"


def report_filename(dataset_name: str, config_name: str, frame_number: int) -> str:
    """Name the file so the dataset, config and frame read straight off it."""

    frame = f"f{int(frame_number):04d}" if int(frame_number) >= 0 else "fNA"
    return f"{_slug(dataset_name)}__{_slug(config_name)}__{frame}.json"


def report_path(dataset_name: str, config_name: str, frame_number: int) -> Path:
    return diagnostics_root() / report_filename(dataset_name, config_name, frame_number)


def save_report(report: DiagnosticReport) -> Path:
    """Write one frame's report, replacing any earlier one for that frame."""

    target = report_path(report.dataset_name, report.config_name, report.frame_number)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not report.created_at:
        report.created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    payload = json.dumps(report.as_dict(), indent=2, ensure_ascii=False)
    # Write beside the target and swap, so an interrupted save cannot leave a
    # half written report where a model would read it as complete.
    scratch = target.with_suffix(".json.partial")
    scratch.write_text(payload, encoding="utf-8")
    os.replace(scratch, target)
    return target


def load_report(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def existing_reports() -> list[Path]:
    root = diagnostics_root()
    if not root.is_dir():
        return []
    return sorted(root.glob("*.json"))


# One colour per label, reused by the canvas halos and the manager list so a
# ring on screen and a row in the panel are obviously the same label. Picked to
# stay apart from the green centres, the red GT dots and the viridis volume.
# Viridis runs dark purple, blue, teal, green, yellow. It contains no
# magenta and no orange at all, so those hues are the ones that stay legible
# anywhere on the volume. A yellow ring on a yellow cell was invisible, which
# is exactly what this palette exists to avoid. White is in for contrast
# against the dark end, and adjacent entries are kept far apart in hue so two
# labels next to each other never read as the same colour.
# Six rather than eight. The violets that would have filled the list out sit
# at hue 290, right on the edge of the viridis dark purple, so they are left
# out and the list cycles instead. Neighbours alternate warm and cool so two
# labels beside each other never read as one.
NOTE_COLORS: tuple[str, ...] = (
    "#FF2D95",
    "#FF6A00",
    "#FFFFFF",
    "#FF0059",
    "#FF9E40",
    "#FF5C8A",
)


def note_color(index: int) -> str:
    """Stable colour for the label at this position."""

    return NOTE_COLORS[int(index) % len(NOTE_COLORS)]


def notes_from_payload(payload: dict) -> list[DiagnosticNote]:
    """Rebuild labels from a saved report so they can be edited again."""

    notes: list[DiagnosticNote] = []
    if not isinstance(payload, dict):
        return notes
    for raw_note in payload.get("notes", []) or []:
        if not isinstance(raw_note, dict):
            continue
        cells: list[DiagnosticCell] = []
        for raw_cell in raw_note.get("cells", []) or []:
            if not isinstance(raw_cell, dict):
                continue
            try:
                cells.append(
                    DiagnosticCell(
                        name=str(raw_cell.get("name", "")),
                        index=int(raw_cell.get("index", -1)),
                        x=float(raw_cell.get("x", 0.0)),
                        y=float(raw_cell.get("y", 0.0)),
                        z=float(raw_cell.get("z", 0.0)),
                        category=str(raw_cell.get("category", "") or ""),
                    )
                )
            except (TypeError, ValueError):
                continue
        notes.append(
            DiagnosticNote(
                observation=str(raw_note.get("observation", "") or ""),
                cells=cells,
                created_at=str(raw_note.get("created_at", "") or ""),
            )
        )
    return notes


def save_report_to(report: DiagnosticReport, target: Path) -> Path:
    """Write a report back over the exact file it was imported from.

    Editing an imported report has to land on that file, not on whatever name
    the current dataset and config would generate, otherwise the edit quietly
    becomes a second report and the original stays stale.
    """

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    report.created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    payload = json.dumps(report.as_dict(), indent=2, ensure_ascii=False)
    scratch = target.with_suffix(".json.partial")
    scratch.write_text(payload, encoding="utf-8")
    os.replace(scratch, target)
    return target
