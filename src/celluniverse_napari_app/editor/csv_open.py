"""CSV-first visualization using the existing TIFF and annotation import paths.

Only known Studio locations and explicit image references are searched. Multiple
acquisitions with the same frame names require a concrete user choice.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

RECENT_CSV_SETTINGS_KEY = "initial_state/recent_gt_csv_sources"
RECENT_CSV_LIMIT = 12


def csv_inputs_from_mime(mime, *, check_files=True):
    candidates = []
    if mime.hasUrls():
        candidates.extend(url.toLocalFile() for url in mime.urls() if url.isLocalFile())
    if not mime.hasUrls() and mime.hasText():
        candidates.extend(line.strip().strip("'\"") for line in mime.text().splitlines())
    result = []
    for candidate in candidates:
        path = Path(candidate).expanduser() if candidate else None
        if path is not None and path.suffix.casefold() == ".csv" and (not check_files or path.is_file()):
            if check_files:
                path = path.resolve()
            if path not in result:
                result.append(path)
    return result


def recent_csv_entries(settings):
    try:
        raw = json.loads(str(settings.value(RECENT_CSV_SETTINGS_KEY, "") or "[]"))
    except (TypeError, ValueError):
        raw = []
    entries, seen = [], set()
    for item in raw if isinstance(raw, list) else ():
        if not isinstance(item, dict) or not str(item.get("path", "")).strip():
            continue
        try:
            path = str(Path(str(item["path"])).expanduser().resolve(strict=False))
            if Path(path).suffix.casefold() != ".csv" or path in seen:
                continue
            entry = dict(path=path, kind="csv", tiff_source=str(item.get("tiff_source", "")),
                         index=max(0, int(item.get("index", 0))), frame=int(item.get("frame", 0)),
                         count=max(1, int(item.get("count", 1))))
        except (ValueError, TypeError, OSError):
            continue
        seen.add(path)
        entries.append(entry)
    return entries[:RECENT_CSV_LIMIT]


def remember_csv_annotation(editor, source):
    """Remember successful imports only; no user CSV or TIFF is written."""
    if not getattr(editor, "volume_paths", None):
        return
    path = str(Path(source).expanduser().resolve(strict=False))
    source_path = getattr(editor, "volume_source_path", None) or Path(editor.volume_paths[0]).parent
    index = min(max(0, int(editor.current_volume_index)), len(editor.volume_paths)-1)
    from .initial_state_tool import infer_tiff_frame_number
    frame = infer_tiff_frame_number(Path(editor.volume_paths[index]))
    entry = dict(path=path, kind="csv", tiff_source=str(Path(source_path).resolve(strict=False)),
                 index=index, frame=index if frame is None else frame, count=len(editor.volume_paths))
    entries = [item for item in recent_csv_entries(editor.settings) if item["path"] != path]
    editor.settings.setValue(RECENT_CSV_SETTINGS_KEY, json.dumps([entry, *entries][:RECENT_CSV_LIMIT], ensure_ascii=False))
    editor.settings.sync()
    editor._recent_tiff_panel_signature = None


def _manual_tiff_match(selection, folder):
    from ..datasets.dataset_ground_truth import direct_tiff_files
    from ..tracking.lineage_selection import TiffMatch, _evidence, _compatible
    from .initial_state_tool import infer_tiff_frame_number, natural_tiff_sort_key
    folder = Path(folder).expanduser().resolve()
    files = tuple(sorted(direct_tiff_files(folder), key=natural_tiff_sort_key))
    if not files:
        raise ValueError("The chosen folder contains no TIFF frames.")
    if not _compatible(set(selection.identity_evidence), _evidence(folder / "image.tif")):
        raise ValueError("The chosen TIFF folder belongs to a different dataset than this CSV.")
    if not set(selection.frames).issubset({infer_tiff_frame_number(path) for path in files}):
        raise ValueError("The chosen TIFF sequence does not contain every frame used by this CSV.")
    return TiffMatch(files, folder, folder.name, "Explicitly selected TIFF sequence")


def resolve_csv_dataset(editor, source):
    """Return inspected CSV and all strongest TIFF matches without GUI mutation."""
    from ..tracking.lineage_selection import inspect_csv_selection, resolve_tiffs
    selection = inspect_csv_selection([source], for_generation=False)
    known = [editor]
    # A successful previous open is explicit evidence for generic or moved CSV
    # names. It is still rejected by the resolver if dataset identities conflict.
    previous = next((entry for entry in recent_csv_entries(editor.settings)
                     if entry["path"] == str(selection.paths[0])), None)
    if previous and previous["tiff_source"]:
        candidate = Path(previous["tiff_source"])
        if candidate.exists():
            from ..datasets.dataset_ground_truth import direct_tiff_files
            files = direct_tiff_files(candidate if candidate.is_dir() else candidate.parent)
            known.append(SimpleNamespace(volume_paths=files, volume_source_path=candidate,
                                         _gallery_csv_sources=(selection.paths[0],)))
    return selection, resolve_tiffs(selection, editor.settings, known_editors=known)


def _choose_match(editor, selection, matches):
    from PyQt5 import QtWidgets
    if len(matches) == 1:
        return matches[0]
    if matches:
        labels = [f"{match.title} — {match.source_path}" for match in matches]
        label, accepted = QtWidgets.QInputDialog.getItem(editor, "Choose dataset for GT CSV",
            "Several TIFF acquisitions match. Choose the acquisition to visualize:", labels, 0, False)
        return matches[labels.index(label)] if accepted and label in labels else None
    from ..runtime.file_dialog_history import choose_directory
    folder = choose_directory(editor, "Locate TIFF sequence for GT CSV", "csv_tiff_sequence", selection.paths[0].parent)
    return _manual_tiff_match(selection, folder) if folder else None


def _prepare_while_visible(function):
    """Keep Qt painting the modal loader while storage work runs off thread."""
    from concurrent.futures import ThreadPoolExecutor
    from PyQt5 import QtCore

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="csv-open") as executor:
        future = executor.submit(function)
        loop = QtCore.QEventLoop()
        timer = QtCore.QTimer()
        timer.timeout.connect(lambda: loop.quit() if future.done() else None)
        timer.start(20)
        if not future.done():
            loop.exec_()
        timer.stop()
        return future.result()


def open_csv_annotation(editor, source, *, choose_match=None, progress=lambda message: None, background=False):
    """Resolve first, validate before replacement, then reuse normal GT loading.

    Existing unsaved edits keep the editor's normal replacement confirmation.
    The chooser can be injected by tests; None means cancel without mutation.
    """
    from ..tracking.lineage_selection import assert_selection_unchanged
    from .initial_state_tool import result_cells_from_csv_for_sequence, infer_tiff_frame_number
    path = Path(source).expanduser().resolve()
    if path in getattr(editor, "_gallery_csv_sources", {}) and getattr(editor, "volume_paths", ()):
        # Reopening this source must not discard in-memory edits of that source.
        remember_csv_annotation(editor, path)
        return True
    progress("Finding the TIFF sequence for this CSV…")
    if background:
        from ..runtime.assisted_csv_start import SettingsSnapshot
        snapshot = SimpleNamespace(
            settings=SettingsSnapshot({key: editor.settings.value(key) for key in editor.settings.allKeys()}),
            volume_paths=tuple(editor.volume_paths or ()),
            volume_source_path=editor.volume_source_path,
            _gallery_csv_sources=tuple(editor._gallery_csv_sources),
        )
        selection, matches = _prepare_while_visible(lambda: resolve_csv_dataset(snapshot, path))
    else:
        selection, matches = resolve_csv_dataset(editor, path)
    match = (choose_match or _choose_match)(editor, selection, matches)
    if match is None:
        return False
    # This parse validates the schema and frame mapping only. Its cells are
    # discarded: the normal importer reparses after the target TIFF has set
    # its own calibration, so the previous dataset's Z scale cannot leak in.
    progress("Validating annotation records…")
    def validate():
        result_cells_from_csv_for_sequence(path, list(match.volume_paths), 1.0)
        assert_selection_unchanged(selection)
    if background:
        _prepare_while_visible(validate)
    else:
        validate()
    previous = next((entry for entry in recent_csv_entries(editor.settings) if entry["path"] == str(path)), None)
    progress("Loading TIFF data…")
    if not editor.load_tiff_paths(list(match.volume_paths), source_path=match.source_path,
                                  reset_voxel_calibration=True, background_io=background):
        return False
    progress("Building cell ellipsoids and lineage display…")
    added_count = editor.load_gallery_result_cells_csv(path)
    if not added_count:
        return False
    targets = {infer_tiff_frame_number(image): index for index, image in enumerate(editor.volume_paths)}
    frame = previous["frame"] if previous and previous["frame"] in selection.frames else selection.frames[0]
    target = targets.get(frame)
    if target is not None and target != editor.current_volume_index:
        editor.set_sequence_index(target)
    remember_csv_annotation(editor, path)
    return True


def open_csv_with_error_dialog(editor, source, *, progress=lambda message: None):
    from PyQt5 import QtWidgets
    try:
        return open_csv_annotation(editor, source, progress=progress, background=True)
    except (ValueError, OSError, RuntimeError) as exc:
        QtWidgets.QMessageBox.warning(editor, "Could not open GT CSV", str(exc))
        return False
