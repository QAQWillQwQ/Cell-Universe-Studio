"""CSV-first visualization using the existing TIFF and annotation import paths.

Only known Studio locations and explicit image references are searched. Multiple
acquisitions with the same frame names require a concrete user choice.
"""
from __future__ import annotations

from concurrent.futures import CancelledError, Future
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from ..runtime.dataset_settings import RECENT_CSV_SETTINGS_KEY, csv_source_settings

RECENT_CSV_LIMIT = 12


# A stalled filesystem call may return after the user leaves. Limit such
# readers, and give them only snapshots so late results cannot edit the UI.
_LOOKUP_SECONDS = 8
_lookup_slots = threading.BoundedSemaphore(2)


class _LookupExpired(TimeoutError):
    pass


class _LoadStatus:
    """Workers publish one immutable stage; only the GUI timer updates the dialog."""

    def __init__(self, progress, stage, path=None):
        self.progress = progress
        self.started = time.monotonic()
        self.last_refresh = -1.0
        self.last_stage = None
        self.stage(stage, path)

    def stage(self, action, path=None):
        self.current = (action, Path(path) if path is not None else None)

    def message(self):
        action, path = self.current
        lines = [action]
        if path is not None:
            location = "/".join(path.parts[-2:])
            if path.parts[:2] == ("/", "Volumes") and len(path.parts) > 2:
                location = f"Volume {path.parts[2]} · {location}"
            lines.append(location)
        lines.append(f"Elapsed: {int(time.monotonic() - self.started)} s")
        return "\n".join(lines)

    def refresh(self):
        now = time.monotonic()
        interval = 1 if self.current == self.last_stage else .25
        if now - self.last_refresh >= interval:
            self.last_refresh = now
            self.last_stage = self.current
            self.progress(self.message())


def _bounded_lookup(read, dialog, status=None):
    from PyQt5 import QtCore

    if not _lookup_slots.acquire(blocking=False):
        raise OSError("Previous disk reads are still pending. Check that the dataset drive is responding.")
    result = Future()
    stopped = threading.Event()

    def check():
        if stopped.is_set():
            raise CancelledError()

    def run():
        try:
            result.set_result(read(check))
        except BaseException as exc:
            result.set_exception(exc)
        finally:
            _lookup_slots.release()

    loop = QtCore.QEventLoop()
    poll = QtCore.QTimer()
    poll.timeout.connect(lambda: loop.quit() if result.done() else None)
    if status is not None:
        poll.timeout.connect(status.refresh)
        status.refresh()
    deadline = QtCore.QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    cancelled = False

    def cancel():
        nonlocal cancelled
        cancelled = True
        loop.quit()

    if dialog is not None:
        dialog.setCancelButtonText("Cancel")
        dialog.canceled.connect(cancel)
    try:
        worker = threading.Thread(target=run, name="csv-tiff-discovery", daemon=True)
        try:
            worker.start()
        except RuntimeError:
            _lookup_slots.release()
            raise
        poll.start(20)
        deadline.start(int(_LOOKUP_SECONDS * 1000))
        if not result.done():
            loop.exec_()
        if cancelled:
            raise CancelledError()
        if not result.done():
            detail = status.message() if status is not None else "Checking the dataset location"
            raise _LookupExpired(f"This step exceeded the {_LOOKUP_SECONDS:g} s limit.\n{detail}")
        return result.result()
    finally:
        stopped.set()
        poll.stop()
        deadline.stop()
        if status is not None:
            status.progress = None  # A late disk read must not retain the dialog.
        if dialog is not None:
            dialog.canceled.disconnect(cancel)
            dialog.setCancelButton(None)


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
    bound = selection.tiff_folder
    if bound is not None and bound.is_dir() and bound.resolve() != folder:
        raise ValueError(f"This CSV belongs to a different TIFF acquisition: {bound}")
    files = tuple(sorted(direct_tiff_files(folder), key=natural_tiff_sort_key))
    if not files:
        raise ValueError("The chosen folder contains no TIFF frames.")
    if not _compatible(set(selection.identity_evidence), _evidence(folder / "image.tif")):
        raise ValueError("The chosen TIFF folder belongs to a different dataset than this CSV.")
    if not set(selection.frames).issubset({infer_tiff_frame_number(path) for path in files}):
        raise ValueError("The chosen TIFF sequence does not contain every frame used by this CSV.")
    return TiffMatch(files, folder, folder.name, "Explicitly selected TIFF sequence")


def resolve_csv_dataset(editor, source, *, inspected=None, check_cancelled=None, report=None):
    """Return inspected CSV and all strongest TIFF matches without GUI mutation."""
    from ..tracking.lineage_selection import inspect_csv_selection, resolve_tiffs
    if report is not None:
        report("Reading frame numbers and image references from the CSV", source)
    selection = inspect_csv_selection([source], for_generation=False)
    if inspected is not None:
        inspected.set_result(selection)
    if check_cancelled is not None:
        check_cancelled()
    if report is not None:
        report("Preparing TIFF lookup and checking saved locations")
    known = [editor]
    # A successful previous open is explicit evidence for generic or moved CSV
    # names. It is still rejected by the resolver if dataset identities conflict.
    previous = next((entry for entry in recent_csv_entries(editor.settings)
                     if entry["path"] == str(selection.paths[0])), None)
    if previous and previous["tiff_source"]:
        candidate = Path(previous["tiff_source"])
        if report is not None:
            report("Checking the saved TIFF folder", candidate)
        if candidate.exists():
            from ..datasets.dataset_ground_truth import direct_tiff_files
            files = direct_tiff_files(candidate if candidate.is_dir() else candidate.parent)
            known.append(SimpleNamespace(volume_paths=files, volume_source_path=candidate,
                                         _gallery_csv_sources=(selection.paths[0],)))
    return selection, resolve_tiffs(selection, editor.settings, known_editors=known, check_cancelled=check_cancelled, report=report)


def _choose_match(editor, selection, matches, *, dialog=None, slow=False, background=False, progress=None):
    from PyQt5 import QtWidgets
    parent = dialog if dialog is not None else editor
    if len(matches) == 1:
        return matches[0]
    if matches:
        labels = [f"{match.title} — {match.source_path}" for match in matches]
        label, accepted = QtWidgets.QInputDialog.getItem(parent, "Choose dataset for GT CSV",
            "Several TIFF acquisitions match. Choose the acquisition to visualize:", labels, 0, False)
        return matches[labels.index(label)] if accepted and label in labels else None
    from ..runtime.file_dialog_history import choose_directory
    title = "TIFF search timed out — choose a folder or cancel" if slow else "Locate TIFF sequence for GT CSV"
    if selection.tiff_folder is not None:
        title = f"Locate the matching TIFF folder for {selection.dataset_name}"
    folder = choose_directory(parent, title, "csv_tiff_sequence", selection.paths[0].parent)
    if not folder:
        return None
    if background:
        status = _LoadStatus(progress, "Checking frame numbers in the selected TIFF folder", folder)
        return _bounded_lookup(lambda check: _manual_tiff_match(selection, folder), dialog, status)
    return _manual_tiff_match(selection, folder)


def _prepare_while_visible(function, status=None):
    """Keep Qt painting the modal loader while storage work runs off thread."""
    from concurrent.futures import ThreadPoolExecutor
    from PyQt5 import QtCore

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="csv-open") as executor:
        future = executor.submit(function)
        loop = QtCore.QEventLoop()
        timer = QtCore.QTimer()
        timer.timeout.connect(lambda: loop.quit() if future.done() else None)
        if status is not None:
            timer.timeout.connect(status.refresh)
            status.refresh()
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
    path = Path(source).expanduser().absolute()
    if path in getattr(editor, "_gallery_csv_sources", {}) and getattr(editor, "volume_paths", ()):
        # Reopening this source must not discard in-memory edits of that source.
        remember_csv_annotation(editor, path)
        return True
    progress("Preparing CSV and TIFF lookup…")
    if background:
        snapshot = SimpleNamespace(
            settings=csv_source_settings(editor.settings),
            volume_paths=tuple(editor.volume_paths or ()),
            volume_source_path=editor.volume_source_path,
            _gallery_csv_sources=tuple(editor._gallery_csv_sources),
        )
        from PyQt5 import QtWidgets
        dialog = QtWidgets.QApplication.activeModalWidget()
        if not isinstance(dialog, QtWidgets.QProgressDialog):
            dialog = None
        inspected = Future()
        slow = False
        status = _LoadStatus(progress, "Preparing CSV lookup", path)
        try:
            selection, matches = _bounded_lookup(
                lambda check: resolve_csv_dataset(snapshot, path, inspected=inspected, check_cancelled=check,
                                                  report=status.stage), dialog, status
            )
        except _LookupExpired as exc:
            if not inspected.done():
                raise _LookupExpired(f"{exc}\nReopen the CSV when its location is accessible.") from exc
            selection, matches = inspected.result(), ()
            slow = True
            progress(f"{exc}\nChoose the TIFF folder or cancel.")
        except CancelledError:
            return False
    else:
        dialog, slow = None, False
        selection, matches = resolve_csv_dataset(editor, path)
    path = selection.paths[0]
    if path in getattr(editor, "_gallery_csv_sources", {}) and getattr(editor, "volume_paths", ()):
        remember_csv_annotation(editor, path)
        return True
    try:
        match = (choose_match(editor, selection, matches) if choose_match else
                 _choose_match(editor, selection, matches, dialog=dialog, slow=slow, background=background, progress=progress))
    except CancelledError:
        return False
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
        _prepare_while_visible(validate, _LoadStatus(progress, "Validating CSV annotations against TIFF frames", path))
    else:
        validate()
    previous = next((entry for entry in recent_csv_entries(editor.settings) if entry["path"] == str(path)), None)
    progress("Loading TIFF data…")
    if not editor.load_tiff_paths(list(match.volume_paths), source_path=match.source_path,
                                  reset_voxel_calibration=True, background_io=background,
                                  load_progress=progress if background else None):
        return False
    progress("Building cell ellipsoids and lineage display…")
    added_count = editor.load_gallery_result_cells_csv(path)
    if not added_count:
        raise ValueError(f"Studio could not display any annotation records from {path.name} "
                         f"on the TIFF frames in {match.source_path}.")
    targets = {infer_tiff_frame_number(image): index for index, image in enumerate(editor.volume_paths)}
    from ..runtime.csv_dataset import managed_csv
    default_frame = selection.frames[-1] if managed_csv(path) else selection.frames[0]
    frame = previous["frame"] if previous and previous["frame"] in selection.frames else default_frame
    target = targets.get(frame)
    if target is not None and target != editor.current_volume_index:
        editor.set_sequence_index(target)
    remember_csv_annotation(editor, path)
    return True


def open_csv_with_error_dialog(editor, source, *, progress=None):
    from PyQt5 import QtWidgets
    def load(target):
        if progress is None:
            from ..ui.loading_indicators import page_loading
            with page_loading(target, "Opening GT CSV…") as dialog:
                return open_csv_annotation(target, source, progress=dialog.setLabelText, background=True)
        return open_csv_annotation(target, source, progress=progress, background=True)

    try:
        return editor._open_dataset_source(source, load, annotation=True)
    except (ValueError, OSError, RuntimeError) as exc:
        QtWidgets.QMessageBox.warning(editor, "Could not open GT CSV", str(exc))
        return False
