"""Lossless CSV boundary for automatic lineage proposals.

Geometry interpretation belongs to the existing Studio importer.  This module
only adds strict selection checks and preserves original CSV values for export;
it never writes to an input GT or silently chooses between overlapping versions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from collections import Counter
from datetime import datetime
from functools import lru_cache
import csv
import ctypes
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class SourceRow:
    source: Path
    row_index: int
    frame: int
    values: dict[str, str]


@dataclass
class PreparedLineageInput:
    cells_by_frame: dict[int, list[Any]]
    rows_by_frame: dict[int, list[SourceRow]]
    frame_indices: dict[int, int]
    fieldnames: tuple[str, ...]
    frames: tuple[int, ...]
    gaps: tuple[int, ...]
    dataset_name: str
    source_hashes: dict[Path, str]
    frames_by_source: dict[Path, tuple[int, ...]]
    scale_zyx: tuple[float, float, float]
    z_display_scale: float
    volume_paths: tuple[Path, ...]
    identity_evidence: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def revalidate_sources(self) -> None:
        for path, expected in self.source_hashes.items():
            if not path.is_file() or _sha256(path) != expected:
                raise ValueError(f"Source GT changed since selection; reload before exporting: {path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _identity_evidence(path: Path) -> set[str]:
    """Use recognisable acquisition identities, never cell labels as evidence."""
    from ..annotations.ground_truth_library import infer_reference
    result: set[str] = set()
    reference = infer_reference(path)
    if reference is not None:
        result.add("reference:" + reference.key)
    text = str(path).casefold()
    if any(word in text for word in ("pavac", "pavak")):
        matches = re.findall(r"(?:^|[^a-z0-9])pos(?:ition)?[_ -]*([0-9]+)(?=$|[^0-9])", text)
        result.update("position:" + str(int(item)) for item in matches)
    # A CTC provider plus the explicit sequence directory is stronger evidence
    # than 01/02 alone, which occurs in many unrelated acquisitions.
    for provider in ("a549", "hl60", "mda231", "drosophila", "elegan", "zebrafish"):
        if provider in text:
            result.add("provider:" + provider)
            sequence = next((p for p in reversed(path.parts[:-1]) if p in {"01", "02"}), None)
            if sequence:
                result.add("sequence:" + sequence)
    return result


def _check_identities(evidence: set[str]) -> None:
    for category in ("reference", "position", "provider", "sequence", "declared"):
        values = {item for item in evidence if item.startswith(category + ":")}
        if len(values) > 1:
            raise ValueError("Selected CSVs contain different dataset identities: " + ", ".join(sorted(values)))


@lru_cache(maxsize=256)
def _voxel_columns(headers: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(key for key in headers if _key(key) in {"voxelsizex", "voxelsizey", "voxelsizez"})


def _validate_row(row: Mapping[str, str], path: Path, row_index: int, *, require_shape: bool = True) -> dict[str, str]:
    from ..editor.initial_state_tool import resolve_csv_columns
    columns = resolve_csv_columns(k for k, v in row.items() if str(v or "").strip())
    required = {"x", "y"}
    if not required.issubset(columns) or not {"z", "z_raw", "z_scaled"}.intersection(columns):
        raise ValueError(f"Missing cell center geometry in {path.name}, row {row_index + 2}")
    ellipsoid = {"a", "c"}.issubset(columns)
    bbox = all("bbox_" + axis + "_" + side in columns for axis in "xyz" for side in ("min", "max"))
    if require_shape and not ellipsoid and not bbox:
        raise ValueError(f"3D shape is required, not centroid only: {path.name}, row {row_index + 2}")
    numeric_roles = {"x", "y", "z", "z_raw", "z_scaled", "a", "b", "c", "display_c",
                     "theta_x", "theta_y", "theta_z"}
    numeric_roles.update("bbox_" + axis + "_" + side for axis in "xyz" for side in ("min", "max"))
    for role in numeric_roles.intersection(columns):
        value = row[columns[role]]
        try:
            number = float(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid {role} in {path.name}, row {row_index + 2}") from exc
        if not math.isfinite(number) or (role in {"a", "b", "c", "display_c"} and number <= 0):
            raise ValueError(f"Nonfinite or nonpositive {role} in {path.name}, row {row_index + 2}")
    for key in _voxel_columns(tuple(row)):
        value = row[key]
        if str(value or "").strip():
            try:
                number = float(value)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid voxel calibration in {path.name}, row {row_index + 2}") from exc
            if not math.isfinite(number) or number <= 0:
                raise ValueError(f"Invalid voxel calibration in {path.name}, row {row_index + 2}")
    if bbox:
        for axis in "xyz":
            if float(row[columns[f"bbox_{axis}_max"]]) <= float(row[columns[f"bbox_{axis}_min"]]):
                raise ValueError(f"Empty bounding box in {path.name}, row {row_index + 2}")
    return columns


def load_selection(
    paths: Sequence[Path | str], volume_paths: Sequence[Path | str], z_display_scale: float,
    scale_zyx: Sequence[float] = (1.0, 1.0, 1.0), dataset_name: str = "",
) -> PreparedLineageInput:
    """Read a deliberate selection without changing sources or creating output.

    Returned frame keys are actual TIFF frame numbers (or existing Studio
    sequence indices when TIFF names contain none). Missing frames are reported
    in ``gaps`` for the UI to reject before construction.
    """
    from ..editor.initial_state_tool import infer_tiff_frame_number, result_cells_from_csv_for_sequence, resolve_csv_columns
    scales = tuple(float(v) for v in scale_zyx)
    if len(scales) != 3 or not all(math.isfinite(v) and v > 0 for v in scales):
        raise ValueError("Calibration needs three finite positive ZYX voxel sizes")
    z_scale = float(z_display_scale)
    if not math.isfinite(z_scale) or z_scale <= 0:
        raise ValueError("The Z display scale must be finite and positive")
    volumes = tuple(Path(p).expanduser() for p in volume_paths)
    if not volumes:
        raise ValueError("Open a TIFF sequence before selecting lineage CSVs")
    names = [p.name.casefold() for p in volumes]
    if len(names) != len(set(names)):
        raise ValueError("TIFF filenames are ambiguous; open only one dataset sequence")
    numbers = [infer_tiff_frame_number(p) for p in volumes]
    if any(v is None for v in numbers) and not all(v is None for v in numbers):
        raise ValueError("TIFF names mix numbered and unnumbered frames")
    frame_numbers = [i if frame is None else int(frame) for i, frame in enumerate(numbers)]
    ambiguous_frames = {frame for frame, count in Counter(frame_numbers).items() if count > 1}
    if frame_numbers != sorted(frame_numbers):
        raise ValueError("The opened TIFF sequence must be ordered by frame number")
    selected = tuple(dict.fromkeys(Path(p).expanduser().resolve() for p in paths))
    if not selected:
        raise ValueError("Select at least one GT CSV")
    cells_by_frame: dict[int, list[Any]] = {}
    rows_by_frame: dict[int, list[SourceRow]] = {}
    # Auxiliary crops can share a frame number with the real image. Resolve
    # selected rows first, then retain only their unambiguous volume indices.
    frame_indices: dict[int, int] = {}
    hashes: dict[Path, str] = {}
    source_frames: dict[Path, tuple[int, ...]] = {}
    fields: list[str] = []
    evidence: set[str] = set()
    declared_names: set[str] = set()
    for volume in volumes:
        evidence.update(_identity_evidence(volume))
    for source in selected:
        if source.suffix.casefold() != ".csv" or not source.is_file():
            raise ValueError(f"GT selection must be an existing CSV: {source}")
        hashes[source] = _sha256(source)
        with source.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            source_fields = list(reader.fieldnames or ())
            if not source_fields or len(set(source_fields)) != len(source_fields):
                raise ValueError(f"Empty or duplicate CSV headers: {source.name}")
            rows = list(reader)
        if not rows:
            raise ValueError(f"No cell rows in {source.name}")
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f"Malformed CSV row length in {source.name}")
        folded_groups: dict[str, list[str]] = {}
        for field in source_fields:
            folded_groups.setdefault(_key(field), []).append(field)
        for row in rows:
            if any(len({row[key].strip() for key in group if row[key].strip()}) > 1
                   for group in folded_groups.values() if len(group) > 1):
                raise ValueError(f"Conflicting equivalent CSV headers in {source.name}")
        fields.extend(f for f in source_fields if f not in fields)
        if not any(str(row.get("datasetName") or "").strip() for row in rows):
            evidence.update(_identity_evidence(source))
        for index, row in enumerate(rows):
            _validate_row(row, source, index)
            declared = str(row.get("datasetName") or "").strip()
            if declared:
                declared_names.add(declared)
                evidence.add("declared:" + _key(declared))
                evidence.update(_identity_evidence(Path(declared)))
            else:
                evidence.update("declared:" + _key(value) for key, value in row.items()
                                if _key(key) in {"dataset", "datasetname", "datasetid", "acquisitionid"}
                                and str(value or "").strip())
            file_columns = resolve_csv_columns(k for k, v in row.items() if str(v or "").strip())
            if "file" in file_columns:
                evidence.update(_identity_evidence(Path(row[file_columns["file"]].replace("\\", "/"))))
        _check_identities(evidence)
        imported = result_cells_from_csv_for_sequence(source, list(volumes), z_scale)
        if len(imported) != len(rows) or {c.source_csv_row for _, c in imported} != set(range(len(rows))):
            raise ValueError(f"Some rows in {source.name} do not match the opened TIFF sequence; nothing was selected")
        imported_frames: dict[int, list[tuple[Any, SourceRow]]] = {}
        for time_index, cell in imported:
            index = cell.source_csv_row
            frame = frame_numbers[time_index]
            row = rows[index]
            columns = resolve_csv_columns(k for k, v in row.items() if str(v or "").strip())
            if frame in ambiguous_frames:
                file_value = row.get(columns.get("file", ""), "").replace("\\", "/")
                if Path(file_value).name.casefold() != volumes[time_index].name.casefold():
                    raise ValueError(f"Ambiguous frame {frame} in {source.name}, row {index + 2}; "
                                     "use the exact TIFF filename to distinguish channels and crops")
            if frame in frame_indices and frame_indices[frame] != time_index:
                raise ValueError(f"CSV rows for frame {frame} refer to different TIFF channels or crops")
            frame_indices[frame] = time_index
            if "frame" in columns:
                try:
                    declared = float(row[columns["frame"]])
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid frame in {source.name}, row {index + 2}") from exc
                if not math.isfinite(declared) or declared != frame:
                    raise ValueError(f"File and frame disagree in {source.name}, row {index + 2}")
            imported_frames.setdefault(frame, []).append((cell, SourceRow(source, index, frame, dict(row))))
        overlap = set(imported_frames).intersection(cells_by_frame)
        if overlap:
            raise ValueError("Overlapping CSV versions for frame(s) " + ", ".join(map(str, sorted(overlap)))
                             + "; choose exactly one source per frame")
        for frame, values in imported_frames.items():
            cells_by_frame[frame] = [cell for cell, _ in values]
            rows_by_frame[frame] = [row for _, row in values]
        source_frames[source] = tuple(sorted(imported_frames))
    frames = tuple(sorted(cells_by_frame))
    missing = tuple(frame for frame in range(frames[0], frames[-1] + 1) if frame not in cells_by_frame)
    label = dataset_name.strip() or next(iter(sorted(declared_names)), "") or next((v.split(":", 1)[1] for v in sorted(evidence) if v.startswith("reference:")), "")
    if not label:
        label = volumes[0].parent.name or "Dataset"
    prepared = PreparedLineageInput(cells_by_frame, rows_by_frame, frame_indices, tuple(fields), frames, missing,
                                    label, hashes, source_frames, scales, z_scale, volumes, tuple(sorted(evidence)),
                                    ("TIFF names have no frame numbers; Studio sequence indices are used",) if all(v is None for v in numbers) else ())
    prepared.revalidate_sources()
    return prepared


_LINEAGE_FIELDS = ("name", "nodeId", "parentId", "lineageRoot", "lineageColor", "lineageColorMode", "manualLineageLinked")
_PROPOSAL_FIELDS = ("autoLineageStatus", "autoLineageEvidence", "autoLineageSource", "autoLineageReviewStatus")
_OBJECT_LABEL_FIELDS = ("autoObjectLabelStatus", "autoObjectLabelEvidence")
_GEOMETRY_ATTRS = ("frame", "x", "y", "z", "a", "b", "c", "theta_x", "theta_y", "theta_z")


def candidate_filename(prepared: PreparedLineageInput, timestamp: datetime | None = None) -> str:
    dataset = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", prepared.dataset_name).strip(". ")[:80] or "Dataset"
    stamp = (timestamp or datetime.now().astimezone()).strftime("%Y%m%d_%H%M%S_%f")
    return f"🎞️f{prepared.frames[0]}~{prepared.frames[-1]}⚠️{dataset}_Lineage_NeedsReview_{stamp}.csv"


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return value


def _publish_exclusive(temporary: Path, destination: Path) -> None:
    """Commit complete bytes to a new path without replacing existing files.

    Native no-replace publication is preferred. exFAT lacks both hard links
    and exclusive rename on macOS, so reserve a unique new target first and
    atomically replace only our still-owned reservation. A reservation may be
    visible briefly, but partially written CSV contents never are.
    """
    try:
        os.link(temporary, destination)
        return
    except FileExistsError:
        raise
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.EXDEV, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP}:
            raise
    if sys.platform == "win32":
        os.rename(temporary, destination)  # Windows rename refuses an existing path.
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(os.fsencode(temporary), os.fsencode(destination), ctypes.c_uint(4))
    elif hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, os.fsencode(temporary), -100, os.fsencode(destination), ctypes.c_uint(1))
    else:
        _publish_reserved(temporary, destination)
        return
    if result:
        error = ctypes.get_errno()
        if error in {errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP}:
            _publish_reserved(temporary, destination)
            return
        raise OSError(error, os.strerror(error), str(destination))


def _publish_reserved(temporary: Path, destination: Path) -> None:
    marker = ("Studio lineage export reservation " + secrets.token_hex(24) + "\n").encode("ascii")
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    owned = None
    marker_complete = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            stat = os.fstat(handle.fileno())
            owned = (stat.st_dev, stat.st_ino)
            handle.write(marker)
            handle.flush()
            os.fsync(handle.fileno())
            # exFAT assigns the real inode only after allocating the first
            # data cluster; fstat before the write can be a virtual inode.
            stat = os.fstat(handle.fileno())
            owned = (stat.st_dev, stat.st_ino)
            marker_complete = True
        current = destination.stat()
        if destination.read_bytes() != marker:
            raise FileExistsError("Export reservation changed; refusing to overwrite another file")
        os.replace(temporary, destination)
        owned = None
    finally:
        if owned is not None and destination.exists():
            current = destination.stat()
            remaining = destination.read_bytes()
            ours = remaining == marker if marker_complete else marker.startswith(remaining)
            if ours and (marker_complete or (current.st_dev, current.st_ino) == owned):
                destination.unlink()


def _stage_bytes(destination: Path, payload: bytes) -> Path:
    fd, name = tempfile.mkstemp(prefix=".studio_lineage_", suffix=".tmp", dir=str(destination.parent))
    path = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def export_proposal(prepared: PreparedLineageInput, proposal: Any, destination: Path | str,
                    *, reviewed_frames: Sequence[int] = ()) -> tuple[Path, Path]:
    """Export a separate candidate and review report only on explicit UI action."""
    prepared.revalidate_sources()
    if prepared.gaps:
        raise ValueError("Cannot export automatic lineage across missing frames")
    target = Path(destination).expanduser()
    if target.is_dir():
        target /= candidate_filename(prepared)
    target = target.absolute()
    if target.suffix.casefold() != ".csv" or not target.parent.is_dir():
        raise ValueError("Choose a new CSV in an existing output folder")
    if target.resolve() in prepared.source_hashes:
        raise ValueError("A candidate must never overwrite its source GT")
    report_path = target.with_suffix(".review.json")
    if target.exists() or report_path.exists():
        raise FileExistsError("Candidate or review report already exists; choose a new filename")
    cells = proposal.cells_by_frame
    anchor = int(proposal.anchor_frame)
    if anchor not in prepared.frames or set(cells) != set(prepared.frames):
        raise ValueError("Proposal frames do not match the selected sources")
    reviewed = set(int(frame) for frame in reviewed_frames)
    if not reviewed.issubset(prepared.frames):
        raise ValueError("Reviewed frames are not in this proposal")
    events = list(proposal.events)
    annotation_report = getattr(proposal, "summary", {}).get("object_annotations", {})
    annotation_changes = {}
    for change in annotation_report.get("changes", ()):
        frame, index = change.get("frame"), change.get("cell_index")
        if (not isinstance(frame, int) or isinstance(frame, bool) or frame not in cells
                or not isinstance(index, int) or isinstance(index, bool)
                or not 0 <= index < len(cells[frame])
                or change.get("added_labels") != ["Abnormal Spheroid"]):
            raise ValueError("Invalid object annotation change; only recorded Abnormal Spheroid additions are allowed")
        if (frame, index) in annotation_changes:
            raise ValueError("Duplicate object annotation change")
        seed_frame, seed_node = change.get("seed_frame"), change.get("seed_node_id")
        if (not isinstance(seed_frame, int) or isinstance(seed_frame, bool)
                or seed_frame not in prepared.cells_by_frame or seed_frame > frame
                or not any((getattr(seed, "source_node_id", "") or seed.name) == seed_node
                           and any(str(label).strip().casefold() == "abnormal spheroid" for label in seed.cell_labels)
                           for seed in prepared.cells_by_frame[seed_frame])):
            raise ValueError("Object annotation must refer to an explicitly marked source object")
        annotation_changes[frame, index] = change
    rows: list[dict[str, str]] = []
    fields = list(dict.fromkeys((*prepared.fieldnames, *_LINEAGE_FIELDS, *_PROPOSAL_FIELDS, "cellLabels", "datasetName", "datasetTiffFolder",
                                *(_OBJECT_LABEL_FIELDS if annotation_changes else ()))))
    for frame in prepared.frames:
        if len(cells[frame]) != len(prepared.cells_by_frame[frame]):
            raise ValueError(f"Proposal changed the number of original shapes in frame {frame}")
        for index, (cell, original, source_row) in enumerate(zip(cells[frame], prepared.cells_by_frame[frame], prepared.rows_by_frame[frame])):
            if any(getattr(cell, key) != getattr(original, key) for key in _GEOMETRY_ATTRS):
                raise ValueError(f"Proposal changed original geometry in frame {frame}, cell {index + 1}")
            row = dict(source_row.values, datasetName=prepared.dataset_name,
                       datasetTiffFolder=str(prepared.volume_paths[0].parent.resolve()))
            annotation = annotation_changes.get((frame, index))
            if annotation is not None:
                before_labels = set(original.cell_labels)
                after_labels = set(cell.cell_labels)
                if ("Abnormal Spheroid" in before_labels or "Abnormal Spheroid" not in after_labels
                        or not before_labels.issubset(after_labels)):
                    raise ValueError("Recorded object annotation does not match a new label addition")
                if frame <= anchor and after_labels != before_labels | {"Abnormal Spheroid"}:
                    raise ValueError("Object annotation must not rewrite other trusted prefix labels")
            elif frame <= anchor and tuple(cell.cell_labels) != tuple(original.cell_labels):
                raise ValueError("Trusted prefix label changes require explicit object annotation evidence")
            if frame > anchor:
                color = getattr(cell, "lineage_color_rgb", None)
                rgb = "" if color is None else "#" + "".join(f"{max(0, min(255, round(float(v) * 255))):02x}" for v in color)
                assignments = {"name": cell.name, "nodeId": cell.source_node_id or cell.name,
                               "parentId": cell.source_parent_id, "lineageRoot": cell.lineage_root_id,
                               "lineageColor": rgb, "lineageColorMode": getattr(cell, "lineage_color_mode", ""),
                               "manualLineageLinked": "1" if cell.manual_lineage_linked else "0"}
                # Keep aliases consistent so an existing legacy parser cannot
                # prefer stale IDs over the canonical fields added below.
                aliases = {"name": {"name", "cellname", "label"}, "nodeId": {"nodeid", "cellid", "trackid", "id"},
                           "parentId": {"parentid", "parenttrackid", "trackparentid", "motherid", "parentname", "predecessor", "parent"},
                           "lineageRoot": {"lineageroot", "lineagerootid", "lineageid", "lineage", "rootid", "roottrackid", "founderid", "founder", "familyid", "family"},
                           "lineageColor": {"lineagecolor"}, "lineageColorMode": {"lineagecolormode"},
                           "manualLineageLinked": {"manuallineagelinked"}}
                for canonical, value in assignments.items():
                    for key in tuple(row):
                        if _key(key) in aliases[canonical]:
                            row[key] = str(value)
                    row[canonical] = str(value)
                label_text = json.dumps(list(cell.cell_labels), ensure_ascii=False)
                for key in tuple(row):
                    if _key(key) == "celllabels":
                        row[key] = label_text
                row["cellLabels"] = label_text
                matched = [event for event in events if int(getattr(event, "frame_to", -1)) == frame
                           and index in tuple(getattr(event, "child_indices", ()))]
                row["autoLineageStatus"] = "needs_review"
                row["autoLineageEvidence"] = json.dumps(_json_value(matched), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                row["autoLineageSource"] = f"{source_row.source.name}:row{source_row.row_index + 2}"
                row["autoLineageReviewStatus"] = "human_checked" if frame in reviewed else "not_reviewed"
            if annotation is not None:
                label_text = json.dumps(list(cell.cell_labels), ensure_ascii=False)
                for key in tuple(row):
                    if _key(key) == "celllabels":
                        row[key] = label_text
                row["cellLabels"] = label_text
                row["autoObjectLabelStatus"] = "needs_review"
                row["autoObjectLabelEvidence"] = json.dumps(_json_value(annotation), ensure_ascii=False,
                                                             allow_nan=False, separators=(",", ":"))
            rows.append(row)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    csv_bytes = buffer.getvalue().encode("utf-8-sig")
    report = {"schema": "studio_auto_lineage_candidate_v1", "algorithm_output": "proposal_not_verified_gt",
              "created_at": datetime.now().astimezone().isoformat(), "dataset": prepared.dataset_name,
              "frames": list(prepared.frames), "anchor_frame": anchor, "reviewed_frames": sorted(reviewed),
              "review_status": "human_checked_not_certified" if set(prepared.frames).difference(range(prepared.frames[0], anchor + 1)).issubset(reviewed) else "needs_review",
              "source_sha256": {str(p): h for p, h in prepared.source_hashes.items()},
              "candidate_sha256": hashlib.sha256(csv_bytes).hexdigest(), "parameters": _json_value(proposal.options),
              "summary": _json_value(getattr(proposal, "summary", {})), "events": _json_value(events),
              "identity_evidence": list(prepared.identity_evidence), "scale_zyx": list(prepared.scale_zyx),
              "z_display_scale": prepared.z_display_scale, "geometry": "Original CSV geometry values preserved without rewriting",
              "prefix_annotations": "Existing identities and links preserved. Only explicitly recorded abnormal object label additions may change prefix annotation fields; source CSVs stay unchanged.",
              "limitations": "Every proposed link needs human review. Fixed input geometry is preserved, not independently validated. Image evidence, if used, is described in the algorithm summary; a low assignment cost is not proof of biological identity."}
    report_bytes = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    staged_csv = _stage_bytes(target, csv_bytes)
    staged_report = None
    published_csv = False
    try:
        staged_report = _stage_bytes(report_path, report_bytes)
        prepared.revalidate_sources()
        _publish_exclusive(staged_csv, target)
        published_csv = True
        # The report is the final commit marker and records the exact CSV hash.
        # This is a rollback-capable pair, not a filesystem-wide transaction.
        _publish_exclusive(staged_report, report_path)
    except BaseException:
        if published_csv and target.is_file() and _sha256(target) == hashlib.sha256(csv_bytes).hexdigest():
            target.unlink()
        raise
    finally:
        staged_csv.unlink(missing_ok=True)
        if staged_report is not None:
            staged_report.unlink(missing_ok=True)
    return target, report_path


def save_review_receipt(csv_path: Path | str, reviewed_frames: Sequence[int],
                        total_frames: Sequence[int]) -> Path:
    """Record the hash of the *current* edited CSV, never overwrite a proposal.

    A checklist is human acknowledgement, not a certification of scientific
    correctness. Corrections made in Studio's regular editor stay in that CSV.
    """
    source = Path(csv_path).expanduser().resolve(strict=True)
    if source.suffix.casefold() != ".csv" or not source.is_file():
        raise ValueError("Review receipt needs an existing CSV")
    frames = {int(frame) for frame in total_frames}
    reviewed = {int(frame) for frame in reviewed_frames}
    if not frames or not reviewed.issubset(frames):
        raise ValueError("Reviewed frame checklist does not match this CSV selection")
    digest = _sha256(source)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    target = source.with_name(source.stem + f".review_{stamp}.json")
    payload = {"schema": "studio_auto_lineage_human_review_v1", "csv_path": str(source),
               "csv_sha256": digest, "frames": sorted(frames), "reviewed_frames": sorted(reviewed),
               "review_status": "human_checked_not_certified" if reviewed == frames else "partly_reviewed",
               "created_at": datetime.now().astimezone().isoformat(),
               "meaning": "Human checklist acknowledgement for this exact CSV hash; not verified GT certification"}
    staged = _stage_bytes(target, (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    try:
        if _sha256(source) != digest:
            raise ValueError("CSV changed during review receipt creation; save and retry")
        _publish_exclusive(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return target
