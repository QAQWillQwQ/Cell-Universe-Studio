"""CSV-first lineage inventory and bounded discovery of matching image data.

Inspect only chosen CSVs and Studio's known image locations. Matching frame
numbers alone is never evidence that two acquisitions are the same dataset.
"""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re

from ..runtime.dataset_settings import RECENT_TIFF_SETTINGS_KEY
from .auto_lineage_io import _check_identities, _identity_evidence, _key, _sha256, _validate_row


@dataclass(frozen=True)
class CsvSelection:
    paths: tuple[Path, ...]
    frames: tuple[int, ...]
    gaps: tuple[int, ...]
    anchor_frame: int
    dataset_name: str
    frames_by_source: dict[Path, tuple[int, ...]]
    identity_evidence: tuple[str, ...]
    image_names: tuple[str, ...]
    image_paths: tuple[Path, ...]
    source_hashes: dict[Path, str]
    scale_zyx: tuple[float, float, float] | None = None
    warnings: tuple[str, ...] = ()
    acquisition_hints: tuple[str, ...] = ()
    anchor_confirmation_required: bool = False
    trusted_prefix_confirmed: bool = False
    tiff_folder: Path | None = None
    review_source_csv: str | None = None


@dataclass(frozen=True)
class TiffMatch:
    volume_paths: tuple[Path, ...]
    source_path: Path
    title: str
    reason: str


def _evidence(path):
    evidence = _identity_evidence(Path(path))
    # Standalone files such as "16_15cells pos1.csv" retain the position even
    # when moved out of their original provider folder. It is not sufficient
    # on its own to choose an image acquisition.
    positions = re.findall(r"(?:^|[^a-z0-9])pos(?:ition)?[_ -]*([0-9]+)(?=$|[^0-9])", str(path).casefold())
    evidence.update("position:" + str(int(value)) for value in positions)
    return evidence


def inspect_csv_selection(paths, *, trusted_through_frame: int | None = None,
                          for_generation: bool = True) -> CsvSelection:
    """Inventory selected GTs before any TIFF or viewer has been opened."""
    from ..editor.initial_state_tool import infer_tiff_frame_number
    selected = tuple(dict.fromkeys(Path(p).expanduser().resolve() for p in paths))
    if not selected:
        raise ValueError("Choose one or more GT CSV files")
    frame_sources, by_source, evidence, images, names = {}, {}, set(), set(), set()
    protected, calibration, hints, declared_names = set(), [], set(), set()
    hashes, lineage_spans, unreviewed_all = {}, [], set()
    dataset_folders, review_sources = set(), set()
    for source in selected:
        if source.suffix.casefold() != ".csv" or not source.is_file():
            raise ValueError(f"GT selection must be an existing CSV: {source}")
        source_bytes = source.read_bytes()
        # Hash precisely the snapshot being inspected, not a later independent
        # read which could silently describe a different trusted prefix.
        hashes[source] = hashlib.sha256(source_bytes).hexdigest()
        reader = csv.DictReader(io.StringIO(source_bytes.decode("utf-8-sig"), newline=""))
        headers = reader.fieldnames or ()
        if not headers or len(set(headers)) != len(headers):
            raise ValueError(f"Empty CSV or duplicate headers: {source.name}")
        from ..algorithms.detection_csv import verified_detection_csv
        detector = verified_detection_csv(source, headers, csv_digest=hashes[source])
        if detector:
            from ..editor.frame_information import frame_dataset_name
            raw = detector.raw
            label = frame_dataset_name(None, raw)
            declared_names.add(raw.parent.parent.name if label.isdecimal() else label)
            dataset_folders.add(raw.parent)
            evidence.update(_evidence(raw))
            images.add(raw)
        source_declared = set()
        source_frames, linked_frames, unreviewed_frames, track_metadata = set(), set(), set(), {}
        has_relationship_metadata = False
        image_frames = {}
        normalized_headers = {key: _key(key) for key in headers}
        for index, row in enumerate(reader):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row in {source.name}, row {index + 2}")
            columns = _validate_row(row, source, index, require_shape=for_generation)
            values = {normalized_headers[key]: value.strip() for key, value in row.items()}
            image = row.get(columns.get("file", ""), "").strip().replace("\\", "/")
            if image and image not in image_frames:
                image_frames[image] = infer_tiff_frame_number(Path(image))
                names.add(Path(image).name.casefold())
                evidence.update(_evidence(image))
                if Path(image).is_absolute():
                    images.add(Path(image))
                elif (source.parent / image).is_file():
                    images.add((source.parent / image).resolve())
            frame_from_image = image_frames.get(image)
            frame = frame_from_image
            if "frame" in columns:
                number = float(row[columns["frame"]])
                if not math.isfinite(number) or number < 0 or not number.is_integer():
                    raise ValueError(f"Invalid frame in {source.name}, row {index + 2}")
                frame = int(number)
                if frame_from_image is not None and frame_from_image != frame:
                    raise ValueError(f"File and frame disagree in {source.name}, row {index + 2}")
            if detector:
                raw_frame = infer_tiff_frame_number(detector.raw)
                if ((image and Path(image).name != detector.raw.name) or
                        (frame is not None and raw_frame is not None and frame != raw_frame)):
                    raise ValueError(f"Detector row {index + 2} disagrees with the TIFF recorded by its receipt.")
                frame = raw_frame if frame is None else frame
            if frame is None:
                # A leading frame token is unambiguous; dates and cell counts
                # elsewhere in a filename must never become frame numbers.
                match = re.match(r"^(?:Initial[_ -]*)?(\d+)(?:[_ .-]|$)", source.stem, re.I)
                frame = int(match[1]) if match else None
            if frame is None:
                raise ValueError(f"No frame number in {source.name}, row {index + 2}; add a frame or TIFF filename column")
            source_frames.add(frame)
            review_sources.add(values.get("reviewsourcecsv", ""))
            if values.get("datasettifffolder"):
                dataset_folders.add(Path(values["datasettifffolder"]))
            dataset_keys = ("datasetname",) if values.get("datasetname") else ("dataset", "datasetid", "acquisitionid")
            for key in dataset_keys:
                if values.get(key):
                    source_declared.add(values[key])
                if values.get(key) and values[key] not in declared_names:
                    declared_names.add(values[key])
                    evidence.add("declared:" + _key(values[key]))
                    evidence.update(_evidence(values[key]))
            # These are explicit acquisition names written by existing Studio
            # detection receipts, not free-form biological cell labels.
            for hint in re.findall(r"(?:source=|[/\\])((?:CleanData[_ -]*pos\d+|SPIMA_original|original_data))(?:__|[/\\])", values.get("notes", ""), re.I):
                hints.add(_key(hint))
            manual = values.get("manuallineagelinked", "").casefold() in {"1", "true", "yes"}
            review = values.get("autolineagereviewstatus", "").casefold()
            unreviewed = review == "not_reviewed" or (
                values.get("autolineagestatus", "").casefold() == "needs_review"
                and review != "human_checked")
            if unreviewed:
                unreviewed_frames.add(frame)
            node = next((values[key] for key in ("nodeid", "trackid", "cellid", "id") if values.get(key)), "")
            parent = next((values[key] for key in ("parentid", "parenttrackid", "trackparentid", "motherid", "parentname", "predecessor", "parent") if values.get(key)), "")
            parent = parent if parent.casefold() not in {"", "-1", "none", "null", "nan", "no_parent", "noparent"} and parent != node else ""
            has_relationship_metadata = has_relationship_metadata or manual or bool(parent)
            if (manual or parent) and not unreviewed:
                linked_frames.add(frame)
            if node and not unreviewed:
                root = next((values[key] for key in ("lineageroot", "rootid", "founderid", "familyid", "lineageid") if values.get(key)), "")
                track_metadata.setdefault(frame, {})[node] = (root, values.get("lineagecolor", ""), values.get("manuallineagelinked", ""))
            try:
                scale = tuple(float(values["voxelsize" + axis]) for axis in "zyx")
                if all(math.isfinite(value) and value > 0 for value in scale):
                    calibration.append(scale)
            except (KeyError, ValueError):
                pass
        if not source_frames:
            raise ValueError(f"Empty CSV or duplicate headers: {source.name}")
        if not source_declared and detector is None:
            from ..runtime.csv_dataset import run_dataset_binding
            binding = run_dataset_binding(source)
            if binding:
                dataset, folder = binding
                declared_names.add(dataset)
                evidence.update(_evidence(dataset))
                evidence.add("declared:" + _key(dataset))
                dataset_folders.add(folder)
            else:
                evidence.update(_evidence(source))
        if len({value.casefold() for value in declared_names}) > 1:
            raise ValueError("The selected cell records declare different dataset identities.")
        if len(dataset_folders) > 1:
            raise ValueError("Selected CSVs reference more than one TIFF acquisition.")
        _check_identities(evidence)
        overlap = source_frames.intersection(frame_sources)
        if overlap:
            raise ValueError("Overlapping CSV versions for frame(s) " + ", ".join(map(str, sorted(overlap))) + "; choose exactly one source per frame")
        by_source[source] = tuple(sorted(source_frames))
        if has_relationship_metadata and len(source_frames) > 1:
            lineage_spans.append(by_source[source])
        unreviewed_all.update(unreviewed_frames)
        frame_sources.update({frame: source for frame in source_frames})
        for before, after in zip(by_source[source], by_source[source][1:]):
            if after != before + 1:
                continue
            previous, current = track_metadata.get(before, {}), track_metadata.get(after, {})
            for node in previous.keys() & current.keys():
                old_root, old_color, old_manual = previous[node]
                root, color, manual = current[node]
                if old_manual or manual:
                    # The explicit flag is authoritative, including "0".
                    continue
                if root and root == old_root and (not color or color == old_color):
                    linked_frames.update((before, after))
                elif for_generation:
                    raise ValueError(f"Repeated cell ID {node!r} in {source.name} has no consistent lineage root. Confirm its existing links before generating.")
        # A predicted relationship is useful for display and review, but cannot
        # silently lock the frame as a trusted input for another inference run.
        protected.update(linked_frames - unreviewed_frames)
    frames = tuple(sorted(frame_sources))
    gaps = tuple(frame for frame in range(frames[0], frames[-1] + 1) if frame not in frame_sources)
    standalone_frames = {span[0] for span in by_source.values() if len(span) == 1}
    anchor = frames[0]
    # A standalone segmentation CSV may retain a parent field from the model
    # used to create it. It cannot establish a checked temporal prefix alone.
    while anchor + 1 in protected and anchor + 1 not in standalone_frames:
        anchor += 1
    later_links = any(frame > anchor for frame in protected)
    prefix_spans = [span for span in lineage_spans if span[0] == frames[0]
                    and span == tuple(range(span[0], span[-1] + 1))]
    suggested = max((span[-1] for span in prefix_spans), default=anchor)
    stale_prefix = any(frame <= suggested for frame in unreviewed_all) and suggested > frames[0]
    confirm_anchor = bool(prefix_spans and (later_links or stale_prefix))
    confirmed = trusted_through_frame is not None
    if confirmed:
        if (isinstance(trusted_through_frame, bool) or not isinstance(trusted_through_frame, int)
                or trusted_through_frame not in frames or gaps):
            raise ValueError("Confirm an existing frame in a continuous CSV selection as the trusted prefix")
        anchor = trusted_through_frame
        confirm_anchor = False
    elif confirm_anchor:
        # A human may have reviewed an earlier generated CSV without clearing
        # its old flags. Offer a concrete prefix choice, never infer approval
        # from manualLineageLinked=1: older generated files used that flag too.
        anchor = suggested
    elif later_links and not gaps and for_generation:
        raise ValueError("Existing lineage appears after unlinked frames. Select a continuous trusted prefix, followed by unlinked GT frames.")
    position = next((item.split(":")[1] for item in evidence if item.startswith("position:")), "")
    if declared_names:
        label = sorted(declared_names)[0]
    elif position:
        label = "Pos" + position
    else:
        reference = next((item.split(":", 1)[1] for item in sorted(evidence) if item.startswith("reference:")), "")
        provider = next((item.split(":", 1)[1] for item in sorted(evidence) if item.startswith("provider:")), "")
        label = reference or provider or "Dataset"
    warnings = []
    if confirm_anchor and for_generation:
        warnings.append("Review markers or later links conflict with the selected lineage. Confirm the checked prefix before generating; all later connections will be inferred again.")
    scales = Counter(calibration)
    scale = scales.most_common(1)[0][0] if scales else None
    if len(scales) > 1:
        warnings.append("CSV voxel sizes vary; each row keeps its saved geometry and calibration.")
    ordered = tuple(sorted(selected, key=lambda path: (by_source[path][0], path.name)))
    return CsvSelection(ordered, frames, gaps, anchor, label, by_source, tuple(sorted(evidence)),
                        tuple(sorted(names)), tuple(sorted(images)), hashes, scale, tuple(warnings), tuple(sorted(hints)),
                        confirm_anchor, confirmed, next(iter(dataset_folders), None),
                        (review_sources.pop() or None) if len(review_sources) == 1 else None)


def assert_selection_unchanged(selection: CsvSelection) -> None:
    """Reject stale frame, identity or trusted-prefix analysis before building."""
    for path, expected in selection.source_hashes.items():
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"GT CSV changed after selection; choose the files again before generating: {path.name}")


def _compatible(left, right):
    for category in ("reference", "position", "provider", "sequence", "declared"):
        a = {value for value in left if value.startswith(category + ":")}
        b = {value for value in right if value.startswith(category + ":")}
        if a and b and a != b:
            return False
    return True


def resolve_tiffs(selection: CsvSelection, settings, known_editors=(), *, check_cancelled=None, report=None) -> tuple[TiffMatch, ...]:
    """Return all strongest matches; callers must ask when more than one remains.

    No image pixels are read. Search stays within existing gallery roots, recent
    folders, explicit source image paths and currently open workspaces.
    """
    if report is not None:
        report("Preparing the dataset catalog")
    from ..datasets.dataset_gallery import DATASET_SETTINGS_KEY, DatasetRecord, default_dataset_records, dataset_sequence_records
    from ..datasets.dataset_ground_truth import direct_tiff_files
    from ..editor.initial_state_tool import natural_tiff_sort_key
    candidates = {}

    def add(folder, title="", volumes=None, associated=False):
        if check_cancelled is not None:
            check_cancelled()
        source = Path(folder).expanduser()
        if report is not None:
            report("Listing TIFF frames in the image folder", source)
        if source.is_file():
            source = source.parent
        source = source.resolve()
        files = tuple(sorted((Path(p).expanduser().resolve() for p in (volumes or direct_tiff_files(source))
                              if Path(p).is_file()), key=natural_tiff_sort_key))
        if not files:
            return
        key = tuple(files)
        previous = candidates.get(key)
        candidates[key] = (source, title or source.name, associated or bool(previous and previous[2]))

    # A Studio CSV records its acquisition directory. Older checkpoints carry
    # the same binding in their enclosing run's original launch manifest.
    bound = selection.tiff_folder
    if bound is not None:
        if bound.is_absolute() and bound.is_dir():
            add(bound, selection.dataset_name, associated=True)
            direct = _rank_tiff_matches(selection, candidates)
            if direct:
                return direct
        # An unavailable or inconsistent explicit binding requires choosing
        # the relocated folder. Same-named images on another drive can differ.
        return ()

    # Existing absolute image references have the strongest identity evidence.
    folders = set()
    for image in selection.image_paths:
        if check_cancelled is not None:
            check_cancelled()
        if report is not None:
            report("Checking image paths recorded in the CSV", image)
        if image.is_file():
            folders.add(image.parent)
    for folder in sorted(folders):
        add(folder, associated=True)
    for editor in known_editors:
        if editor is None:
            continue
        volumes = tuple(getattr(editor, "volume_paths", ()) or ())
        source = getattr(editor, "volume_source_path", None)
        if volumes:
            associated = bool(set(selection.paths).intersection(Path(p).resolve() for p in getattr(editor, "_gallery_csv_sources", ())))
            add(source or volumes[0].parent, volumes=volumes, associated=associated)
    # Associations (CSV image paths, saved workspace) outweigh every catalog
    # score. Check all of them for ties before touching unrelated drives.
    explicit = {files: entry for files, entry in candidates.items() if entry[2]}
    if explicit:
        matches = _rank_tiff_matches(selection, explicit)
        if matches:
            return matches
    raw = str(settings.value(DATASET_SETTINGS_KEY, "") or "") if settings is not None else ""
    records = {record.dataset_id: record for record in default_dataset_records()}
    try:
        for value in json.loads(raw or "[]"):
            record = DatasetRecord(**value)
            records[record.dataset_id] = record
    except (TypeError, ValueError):
        pass
    for record in records.values():
        if check_cancelled is not None:
            check_cancelled()
        if report is not None:
            report("Searching a saved dataset for matching TIFF frames", record.source_root or record.tiff_path)
        try:
            for sequence in dataset_sequence_records(record):
                add(sequence.tiff_path, sequence.title)
        except (OSError, ValueError):
            continue
    recent = str(settings.value(RECENT_TIFF_SETTINGS_KEY, "") or "") if settings is not None else ""
    try:
        for entry in json.loads(recent or "[]"):
            if entry.get("path"):
                add(entry["path"])
    except (TypeError, ValueError):
        pass
    return _rank_tiff_matches(selection, candidates)


def _rank_tiff_matches(selection, candidates):
    from ..editor.initial_state_tool import infer_tiff_frame_number
    selection_evidence = set(selection.identity_evidence)
    from ..annotations.ground_truth_library import REFERENCE_DATASETS
    for reference in REFERENCE_DATASETS:
        if "reference:" + reference.key in selection_evidence and reference.sequence:
            selection_evidence.add("sequence:" + reference.sequence)
    matches = []
    for files, (source, title, associated) in candidates.items():
        evidence = _evidence(source / "image.tif")
        if not _compatible(selection_evidence, evidence):
            continue
        numbers = {infer_tiff_frame_number(path) for path in files}
        if not set(selection.frames).issubset(numbers):
            continue
        overlap = selection_evidence & evidence
        reference = any(value.startswith("reference:") for value in overlap)
        provider = any(value.startswith("provider:") for value in overlap)
        sequence = any(value.startswith("sequence:") for value in overlap)
        position = any(value.startswith("position:") for value in overlap)
        declared = {value.split(":", 1)[1] for value in selection_evidence if value.startswith("declared:")}
        declared_match = bool(declared.intersection(_key(part) for part in source.parts))
        exact_images = bool(selection.image_names) and set(selection.image_names).issubset({path.name.casefold() for path in files})
        specific = any(hint in _key(source.name) for hint in selection.acquisition_hints)
        # Exact generic t001.tif names occur across many acquisitions. Only
        # accept them in combination with dataset identity, never by numbers.
        if not (associated or reference or (provider and sequence) or declared_match or (specific and position)):
            continue
        score = (1000 if associated else 0) + (300 if specific else 0) + (100 if reference or declared_match else 0) + (40 if provider else 0) + (20 if position else 0) + (10 if exact_images else 0)
        reason = "CSV image paths" if associated else "Dataset identity and acquisition name" if specific else "Saved dataset identity"
        matches.append((score, TiffMatch(files, source, title, reason)))
    if not matches:
        return ()
    best = max(score for score, _ in matches)
    return tuple(match for score, match in sorted(matches, key=lambda item: str(item[1].source_path)) if score == best)
