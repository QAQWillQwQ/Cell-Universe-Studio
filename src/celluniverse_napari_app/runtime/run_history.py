"""Discover Studio runs from their on-disk manifests and manage their outputs."""
from __future__ import annotations

from .run_layout import RUN_NAMES, SETUP_NAME, readable_layout, run_path
import errno
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from PyQt5 import QtCore

from .assisted_run_controller import EXPERIMENTS, built_in_output_root, default_output_root
from .output_storage import output_root

INPUT = "studio_session_input.json"
KEY = "algorithm_monitor/history/"
OWNED_NAMES = {
    INPUT, "session.json", "status.json", "ledger.json", "session.lock", "request.json",
    "pause_requested.json", "engine_dispatch.yaml", "studio_engine_binding.json",
    "studio_worker.log", "engine", "accepted", "transitions", "reviews", "interrupted",
    "editor_drafts", "view_settings", "history_sources", "timing", "engine_unused_delivery", ".DS_Store",
}
DIRECTORIES = {"engine", "accepted", "transitions", "reviews", "interrupted", "editor_drafts",
               "view_settings", "history_sources", "timing", "engine_unused_delivery"}


def _object(path):
    if path.is_symlink():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return value if isinstance(value, dict) else {}


def _absolute(value):
    if isinstance(value, str) and value and Path(value).is_absolute():
        return Path(value)
    return None


def _number(value):
    return value if type(value) is int else None


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def _exclusive(path):
    """Coordinate with preparation, frame workers and approval, including other Studio windows."""
    if path.is_symlink():
        raise ValueError(f"Refusing a linked session lock or manifest: {path}")
    with path.open("rb") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise ValueError("This run is in use. Pause it before deleting its outputs.") from None
            raise
        if not os.path.samestat(os.fstat(handle.fileno()), path.stat()):
            raise ValueError("This run's manifest changed. Refresh history and try again.")
        yield


def _in_use(path):
    try:
        with _exclusive(path):
            return False
    except (ValueError, OSError):
        return True


@dataclass(frozen=True)
class RunRecord:
    path: Path
    dataset: str
    start: int | None
    end: int | None
    accepted: int | None
    state: str
    created: float
    source: Path | None
    identity: tuple = ()
    start_kind: str = ""
    parent_run: Path | None = None
    manual_reviews: tuple[int, ...] = ()


@dataclass(frozen=True)
class RunFile:
    label: str
    path: Path


def _remembered_origin(record, info):
    # Legacy runs relied on an editor receipt stored with the predecessor.
    if (record.start_kind == "Starting CSV" and record.source and not record.source.exists()
            and str(record.source) == info.get("reviewed_csv")
            and info.get("start_kind") in {"Manual correction", "Continued checkpoint"}):
        return replace(record, start_kind=info["start_kind"], parent_run=_absolute(info.get("parent_run")))
    return record


def _run_origin(config):
    source = _absolute(config.get("reviewed_csv"))
    origin = config.get("studio_start_origin")
    if isinstance(origin, dict) and origin.get("kind") == "manual_correction" and source:
        return "Manual correction", _absolute(origin.get("parent_run"))
    predecessor = _absolute(config.get("resume_from_session"))
    if predecessor:
        return "Continued checkpoint", predecessor
    if not source:
        return "Algorithm initialization", None
    # Old runs recorded the exact input but did not label their restart method.
    # The editor's origin receipt identifies the private review workspace.
    parent = source.parent
    if (parent.parent.parent.name in {"editor_drafts", RUN_NAMES["editor_drafts"]}
            and source.name != "candidate_copy.csv" and not source.name.startswith("working_")
            and _object(parent / "origin.json").get("state") == "editable_copy_not_accepted"):
        return "Manual correction", parent.parent.parent.parent
    if parent.name in {"accepted", RUN_NAMES["accepted"]} and _object(run_path(parent.parent, INPUT)):
        return "Continued checkpoint", parent.parent
    return "Starting CSV", None


def _record(path):
    if path.is_symlink():
        return None
    marker = run_path(path, INPUT)
    config = _object(marker)
    session = _object(run_path(path, 'session.json'))
    if config.get("schema") != "cell_universe_assisted_v1":
        # Older prepared runs may have the frozen configuration only. They can
        # be inspected even when the original launch manifest is unavailable.
        if (marker.exists() or session.get("schema") != "cell_universe_assisted_session_v1"
                or not _object(run_path(path, 'studio_engine_binding.json'))):
            return None
        config = session.get("config") or {}
        if not isinstance(config, dict) or config.get("schema") != "cell_universe_assisted_v1":
            return None
        marker = run_path(path, 'session.json')
    status = _object(run_path(path, 'status.json'))
    try:
        info = marker.stat()
    except OSError:
        return None
    state = status.get("state", status.get("status"))
    if not state:
        state = "preparing" if _in_use(marker) else "preparation incomplete"
    elif state in {"running", "waiting", "preparing"} and run_path(path, 'session.lock').is_file():
        if not _in_use(run_path(path, 'session.lock')):
            state = "interrupted"
    kind, predecessor = _run_origin(config)
    revisions = _object(run_path(path, 'ledger.json')).get("revisions") or ()
    reviewed = tuple(sorted({rev["frame"] for rev in revisions if isinstance(rev, dict)
                            and rev.get("method") == "human" and type(rev.get("frame")) is int}))
    return RunRecord(path, str(config.get("dataset") or ""), _number(config.get("start")),
                     _number(config.get("end")), _number(status.get("accepted_frame")), str(state),
                     (session["created_unix"] if type(session.get("created_unix")) in (float, int)
                      else getattr(info, "st_birthtime", info.st_mtime)),
                     _absolute(config.get("reviewed_csv")),
                     (info.st_dev, info.st_ino, session.get("run_id")), kind, predecessor, reviewed)


def _legacy_runs(experiments):
    """Search the layouts used by early Studio launches without walking frame outputs."""
    pending = [(experiments, 0)]
    while pending:
        folder, depth = pending.pop()
        try:
            with os.scandir(folder) as contents:
                entries = list(contents)
            if any(e.name in {INPUT, SETUP_NAME} for e in entries):
                yield folder
                continue
            if depth == 3:
                continue
            for entry in entries:
                name = entry.name.lower()
                if (entry.name.startswith(".") or name in {"cpp_tmp", "cpp_output", "build", "engine", "raw",
                        "data", "tiff", "tiffs", "input", "inputs", "spima", "spimb", "studio_assisted_runs"}
                        or not entry.is_dir(follow_symlinks=False)):
                    continue
                if depth == 0:
                    if not (name.startswith("goal_") or any(tag in name for tag in
                            ("monitor", "pipeline", "continuation", "dataset_start", "startup_retry"))):
                        continue
                elif depth == 2 and not (folder.name.lower() in {"sessions", "runs", "studio_assisted_runs"}
                        or "monitor" in folder.name.lower() or name.startswith(("session_", "run"))):
                    continue
                pending.append((Path(entry.path), depth + 1))
        except OSError:
            continue


class RunHistory:
    def __init__(self, settings=None, roots=None):
        settings = settings if settings is not None else QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        # A QRunnable may read history while another window records a new run.
        # Use independent QSettings instances and one key per run so writes merge.
        self._options = (settings.format(), settings.scope(), settings.organizationName(), settings.applicationName())
        self._filename = settings.fileName()
        self._roots = None if roots is None else tuple(map(Path, roots))

    def _settings(self):
        fmt, scope, org, app = self._options
        if org:
            return QtCore.QSettings(fmt, scope, org, app)
        return QtCore.QSettings(self._filename, fmt)

    def _key(self, path):
        return KEY + hashlib.sha256(os.fsencode(path)).hexdigest()

    def remember(self, path):
        path = Path(path).expanduser().absolute()
        record = _record(path)
        if record is None:
            return
        settings = self._settings()
        key = self._key(path)
        try:
            previous = json.loads(str(settings.value(key, "{}")))
        except (TypeError, ValueError):
            previous = {}
        if isinstance(previous, dict):
            record = _remembered_origin(record, previous)
        cfg = _object(run_path(path, INPUT)) or _object(run_path(path, 'session.json')).get("config", {})
        entry = {k: cfg.get(k) for k in ("dataset", "start", "end", "reviewed_csv", "input_dir",
                                          "engine_yaml", "resume_from_session", "delivery_csv")}
        entry["path"] = str(path)
        entry["start_kind"] = record.start_kind
        entry["parent_run"] = str(record.parent_run) if record.parent_run else None
        settings.setValue(key, json.dumps(entry, ensure_ascii=False))
        settings.sync()

    def _saved(self):
        settings = self._settings()
        settings.sync()
        settings.beginGroup(KEY.rstrip("/"))
        entries = {}
        for key in settings.childKeys():
            try:
                item = json.loads(str(settings.value(key)))
                path = _absolute(item["path"])
            except (TypeError, ValueError, KeyError):
                continue
            if path:
                entries[path] = item
        return entries

    def matching_acquisition(self, tiff):
        """Find a prepared run that recorded this exact image in this folder."""
        from ..datasets.voxel_calibration import parse_voxel_ratio

        tiff = Path(tiff).resolve()
        settings = self._settings()
        roots = self._roots if self._roots is not None else (
            Path(default_output_root(settings)), Path(built_in_output_root(settings)))
        paths = {p for p, entry in self._saved().items() if entry.get("input_dir") == str(tiff.parent)}
        for root in set(roots):
            paths.update(root.glob("session_*"))
        digest = None
        for path in sorted(paths, key=lambda p: p.name, reverse=True):
            cfg = _object(run_path(path, INPUT))
            if cfg.get("input_dir") != str(tiff.parent):
                continue
            plan = _object(run_path(path, "engine") / "plan.json")
            for job in plan.get("jobs", []):
                image = next((row for row in job.get("raw_images", []) if row.get("path") == str(tiff)), None)
                if not image or tiff.stat().st_size != image.get("bytes"):
                    continue
                if digest is None:
                    digest = _digest(tiff)
                if image.get("sha256") != digest:
                    continue
                ratio = None
                if plan.get("voxel_calibration_source") == "relative":
                    ratio = parse_voxel_ratio(":".join(map(str, plan["voxel_ratio_xyz"])))
                return path, ratio
        return None, None

    def runs(self):
        saved = self._saved()
        found = {}
        settings = self._settings()
        roots = self._roots
        if roots is None:
            roots = (Path(built_in_output_root(settings)), Path(default_output_root(settings)),
                     EXPERIMENTS / "studio_assisted_runs", EXPERIMENTS, output_root(settings) / "Runs")
        paths = set(saved)
        for root in set(roots):
            try:
                paths.update(root.iterdir())
            except OSError:
                continue
        if self._roots is None or EXPERIMENTS in self._roots:
            paths.update(_legacy_runs(EXPERIMENTS))
        for path in paths:
            record = _record(path)
            if record:
                found[path] = _remembered_origin(record, saved.get(path, {}))
            elif path in saved and not path.exists():
                info = saved[path]
                found[path] = RunRecord(path, str(info.get("dataset") or ""), _number(info.get("start")),
                                        _number(info.get("end")), None, "unavailable", 0.,
                                        _absolute(info.get("reviewed_csv")), start_kind=info.get("start_kind") or "",
                                        parent_run=_absolute(info.get("parent_run")))
        return sorted(found.values(), key=lambda r: (r.created, str(r.path)), reverse=True)

    def files(self, run):
        path = run.path
        status = _object(run_path(path, 'status.json'))
        ledger = _object(run_path(path, 'ledger.json'))
        result = {}

        def add(label, file):
            if file is not None and file.is_file() and not file.is_symlink():
                result.setdefault(file, RunFile(label, file))

        delivered = _absolute(status.get("delivered_csv"))
        add("Final CSV", delivered)
        add("Latest accepted CSV", _absolute(ledger.get("accepted_csv")))
        drafts = run_path(path, 'editor_drafts')
        if drafts.is_dir() and not drafts.is_symlink():
            def working_copy(f):
                return f.name == "candidate_copy.csv" or f.name.startswith("working_")

            draft_files = sorted(drafts.glob("*/*/*.csv"), reverse=True)
            for f in sorted(draft_files, key=working_copy):
                if not f.name.startswith("._") and f.resolve().is_relative_to(drafts.resolve()):
                    label = "Draft copy" if working_copy(f) else "Saved correction"
                    add(label, f)
        for f in sorted(run_path(path, 'accepted').glob("*.csv"), reverse=True):
            if not f.name.startswith("._"):
                add("Accepted CSV", f)
        request = _object(run_path(path, 'request.json'))
        add("Review candidate", _absolute(request.get("draft_csv")))
        for revision in ledger.get("revisions", []):
            if revision.get("method") == "human":
                source = _absolute(revision.get("edited_csv"))
                add("Reviewed CSV", self._source_file(path, source, revision.get("edited_csv_sha256")))
        config = _object(run_path(path, INPUT))
        add("Starting CSV", self._source_file(path, run.source, config.get("reviewed_csv_sha256")))
        add("Run log", run_path(path, 'studio_worker.log'))
        return list(result.values())

    def deletion_outputs(self, run):
        """External files proven to be a delivery of this run, still byte for byte intact."""
        path = run.path
        config = _object(run_path(path, INPUT))
        status = _object(run_path(path, 'status.json'))
        target = _absolute(status.get("delivered_csv"))
        if not target or target != _absolute(config.get("delivery_csv")) or target.is_relative_to(path):
            return ()
        receipt = target.with_suffix(".assisted.json")
        if target.is_symlink() or not target.is_file() or receipt.is_symlink():
            return ()
        receipt_data = _object(receipt)
        digest = status.get("csv_sha256")
        if (not digest or receipt_data.get("session_dir") != str(path)
                or receipt_data.get("csv_sha256") != digest or _digest(target) != digest):
            return ()
        return target, receipt

    def delete(self, run, *, active=(), expected_outputs=None):
        path = run.path
        if not run.identity or path.is_symlink() or path.parent == path or path == Path.home():
            raise ValueError("Select an available Studio run folder.")
        if path.resolve() in {Path(p).resolve() for p in active if p}:
            raise ValueError("This run is in use. Pause it and close its review first.")
        with ExitStack() as locks:
            if not run_path(path, INPUT).is_file():
                raise ValueError("The original Studio launch manifest is missing. Open the folder to inspect its files.")
            locks.enter_context(_exclusive(run_path(path, INPUT)))
            if run_path(path, 'session.lock').exists():
                locks.enter_context(_exclusive(run_path(path, 'session.lock')))
            marker = _object(run_path(path, INPUT))
            if (marker.get("schema") != "cell_universe_assisted_v1" or not marker.get("dataset")
                    or not _absolute(marker.get("input_dir")) or _absolute(marker.get("output_root")) != path):
                raise ValueError("The run manifest belongs to a different folder.")
            info = run_path(path, INPUT).stat()
            if (info.st_dev, info.st_ino, _object(run_path(path, 'session.json')).get("run_id")) != run.identity:
                raise ValueError("The selected run changed. Refresh history and select it again.")
            extra = self.deletion_outputs(run)
            if expected_outputs is not None and tuple(expected_outputs) != extra:
                raise ValueError("The external delivery changed. Refresh history before deleting this run.")
            names = RUN_NAMES if readable_layout(path) else {}
            allowed = {names.get(key, key) for key in OWNED_NAMES}
            directories = {names.get(key, key) for key in DIRECTORIES}
            target = _absolute(marker.get("delivery_csv"))
            if target and target.parent == path and target.suffix.lower() == ".csv":
                allowed.update((target.name, target.with_suffix(".assisted.json").name))
            children = list(path.iterdir())
            unknown = [p.name for p in children if p.name.removeprefix("._") not in allowed
                       or (p.is_dir() and not p.is_symlink() and p.name not in directories)]
            if unknown:
                raise ValueError("Move unrecognized files out of this folder before deleting it: " + ", ".join(sorted(unknown)[:5]))
            self._protect_inputs(path, extra)
            if self.deletion_outputs(run) != extra:
                raise ValueError("The external delivery changed. Refresh history before deleting this run.")
            # Keep the marker and delivery receipts until last so an interrupted
            # or unsuccessful removal can be inspected and retried from history.
            keep = {names.get(key, key) for key in ("session.json", "status.json", INPUT, "session.lock")}
            for child in children:
                if child.name in keep:
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            for file in extra:
                file.unlink()
            for name in ("status.json", "session.json"):
                (path / names.get(name, name)).unlink(missing_ok=True)
            # Windows cannot unlink an open lock file. At this point all run
            # data, including the session required to start a worker, is gone.
            if os.name == "nt":
                locks.close()
            for name in ("session.lock", INPUT):
                (path / names.get(name, name)).unlink(missing_ok=True)
            path.rmdir()
        settings = self._settings()
        settings.remove(self._key(path))
        settings.sync()

    @staticmethod
    def _source_file(root, source, digest):
        if source and source.is_file():
            return source
        if source and digest and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            saved = run_path(root, 'history_sources') / digest / source.name
            if saved.is_file() and saved.resolve().is_relative_to(root.resolve()):
                return saved
        return None

    def _protect_inputs(self, path, extra):
        saved = self._saved()
        root = path.resolve()
        extra = {p.resolve() for p in extra}
        records = {r.path for r in self.runs()} | {path}
        copies = []
        for other in records:
            if other != path and (other.resolve().is_relative_to(root) or root.is_relative_to(other.resolve())):
                raise ValueError(f"This folder overlaps another run: {other}")
            config = (_object(run_path(other, INPUT)) or _object(run_path(other, 'session.json')).get("config")
                      or saved.get(other, {}))
            keys = ["input_dir", "engine_yaml"]
            if other != path:
                keys.append("delivery_csv")
            for key in keys:
                source = _absolute(config.get(key))
                if source and (source.resolve().is_relative_to(root) or source.resolve() in extra):
                    raise ValueError(f"{other.name} uses this file or folder ({key}): {source}")
            source = _absolute(config.get("reviewed_csv"))
            predecessor = _absolute(config.get("resume_from_session"))
            needs_seed = source and (source.resolve().is_relative_to(root) or source.resolve() in extra)
            if needs_seed or (predecessor and predecessor.resolve() == root):
                frozen = _object(run_path(other, 'session.json')).get("config") or {}
                initial = _absolute(frozen.get("initial_accepted_csv"))
                if (other == path or not initial or not initial.resolve().is_relative_to(other.resolve())
                        or not initial.is_file() or _digest(initial) != frozen.get("initial_accepted_sha256")
                        or not source):
                    raise ValueError(f"{other.name} still needs its starting data in this run.")
                if needs_seed:
                    copies.append((other, source, frozen.get("reviewed_csv_sha256")))
            for revision in _object(run_path(other, 'ledger.json')).get("revisions", []):
                if revision.get("method") != "human":
                    continue
                csv = _absolute(revision.get("edited_csv"))
                if csv and other != path and (csv.resolve().is_relative_to(root) or csv.resolve() in extra):
                    copies.append((other, csv, revision.get("edited_csv_sha256")))
        for other, source, digest in copies:
            self._preserve_input(other, source, digest)
            self.remember(other)

    @staticmethod
    def _preserve_input(other, source, digest):
        # Preparation snapshots the computational prefix. Preserve the original
        # user-confirmed CSV as well, so the dependent run retains its source.
        if not digest or not source.is_file() or source.is_symlink() or _digest(source) != digest:
            raise ValueError(f"Cannot verify the original reviewed CSV needed by {other.name}: {source}")
        target = run_path(other, 'history_sources') / digest / source.name
        if target.resolve() != other.resolve() / run_path(other, "history_sources").name / digest / source.name:
            raise ValueError(f"Linked history folder in {other.name}")
        if target.exists():
            if not target.is_file() or _digest(target) != digest:
                raise ValueError(f"The preserved input changed in {other.name}: {target}")
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            shutil.copyfile(source, tmp)
            if _digest(tmp) != digest:
                raise ValueError(f"Could not preserve the original reviewed CSV in {other.name}.")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
