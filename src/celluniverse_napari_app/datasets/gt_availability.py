"""Background GT inventory. Frame changes only query an in-memory dictionary."""
import csv
import math
import re
from pathlib import Path
from qtpy import QtCore
from ..annotations.annotation_paths import dataset_directory, directories, human_score, position, words
from ..annotations import ground_truth_library
from ..annotations.annotation_status import annotation_status


_EXCLUDED_FOLDERS = {'auto', 'algorithm', 'algorithms', 'output', 'outputs', 'backup',
                     'backups', 'history', 'recovery', 'diagnostic', 'diagnostics',
                     'report', 'reports'}
_ANNOTATION_FOLDERS = {'initial', 'initials', 'annotation', 'annotations', 'anotation',
                       'gt', 'ground', 'truth', 'unfinished', 'incomplete', 'draft', 'drafts'}
_EMPTY_FRAME_NAME = re.compile(r'^[^\w]*(?:initial[_ -]*)?(\d+)_0cells(?![a-z0-9])', re.I)


def review_status(path):
    """Classify review markers without disk access during frame changes."""
    candidate = Path(path)
    try:
        relative = candidate.relative_to(ground_truth_library.reference_root())
    except ValueError:
        # macOS may expose one resource through Resources and Frameworks
        # aliases. Treat the reference namespace as the status boundary using
        # lexical components only; resolving symlinks would do frame-time I/O.
        parts = candidate.parts
        namespace = next((index for index in range(len(parts) - 1)
                          if parts[index].casefold() == 'resources'
                          and parts[index + 1].casefold() == 'ground_truth'), None)
        relative = Path(*parts[namespace + 2:]) if namespace is not None else candidate
    return annotation_status(relative)


def is_unfinished(path):
    return review_status(path) == 'unfinished'


def is_candidate(path):
    return review_status(path) == 'candidate'


def _excluded(folder):
    return folder.name.startswith('.') or bool(words(folder.name) & _EXCLUDED_FOLDERS)


def _scan_folders(root):
    """Visit one ordinary child level, plus two known annotation sublevels.

    This reaches Pos/Human/Unfinished and initial_files/verified_starts without
    recursively walking arbitrary image folders, algorithm runs or archives.
    """
    root = Path(root)
    if _excluded(root):
        return
    yield root
    for child in directories(root):
        if _excluded(child):
            continue
        yield child
        if not (human_score(child) or words(child.name) & _ANNOTATION_FOLDERS):
            continue
        for nested in directories(child):
            if _excluded(nested):
                continue
            yield nested
            if human_score(nested) or words(nested.name) & _ANNOTATION_FOLDERS:
                yield from (folder for folder in directories(nested) if not _excluded(folder))


def search_roots(source, config_root, output_dir):
    dataset = dataset_directory(source)
    roots = set()
    if 'initials' not in words(Path(output_dir).name):
        roots.add(Path(output_dir))
    if dataset.is_dir():
        roots.add(dataset)
    context = set().union(*(words(p.name) for p in list(dataset.parents)[:3]))
    context -= {'users', 'volumes', 'data', 'datasets', 'config', 'cell', 'universe', 'celluniverse'}
    for provider in (directories(Path(config_root)) if config_root is not None else []):
        shared = {w for w in words(provider.name) & context if len(w) >= 3 and not w.isdigit()}
        if not shared:
            continue
        for candidate in directories(provider):
            if position(dataset.name) is not None and position(candidate.name) == position(dataset.name):
                roots.add(candidate)
    return tuple(sorted(roots))


def scan(roots, cache=None):
    cache = dict(cache or {})
    files = set()
    folders = set()
    for root in roots:
        for folder in _scan_folders(root):
            folders.add(folder)
            try:
                # File suffixes are case insensitive on Windows and many Macs;
                # use the same inventory semantics on case sensitive volumes.
                files.update(p for p in folder.iterdir()
                             if p.suffix.casefold() == '.csv' and not p.name.startswith('.') and p.is_file())
            except OSError:
                pass
    result, fresh, errors = {}, {}, []
    for path in sorted(files):
        try:
            stat = path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
            cached = cache.get(path)
            if cached and cached[0] == signature:
                frames = cached[1]
            else:
                frames = set()
                with path.open(newline='', encoding='utf-8-sig') as handle:
                    reader = csv.DictReader(handle)
                    from ..editor.initial_state_tool import resolve_csv_columns, infer_tiff_frame_number
                    columns = resolve_csv_columns(reader.fieldnames)
                    if not {'x', 'y', 'z'} <= columns.keys():
                        fresh[path] = (signature, frozenset())
                        continue
                    valid_cells = 0
                    data_rows = 0
                    for row in reader:
                        data_rows += 1
                        try:
                            if not all(math.isfinite(float(row.get(columns[axis], ''))) for axis in 'xyz'):
                                continue
                        except (TypeError, ValueError):
                            continue
                        valid_cells += 1
                        filename = row.get(columns.get('file', ''), '') or ''
                        frame = infer_tiff_frame_number(Path(filename)) if filename else None
                        if frame is not None:
                            frames.add(frame)
                        else:
                            value = row.get(columns.get('frame', ''), '')
                            if str(value).isdigit():
                                frames.add(int(value))
                # Filename is a fallback only; never infer every intermediate
                # frame in f1~15 when the CSV has gaps.
                if not frames and valid_cells:
                    match = re.match(r'^[^\w]*(?:initial[_ -]*)?(\d+)(?:[_ .]|$)', path.stem, re.I)
                    if match and stat.st_size > 0:
                        frames.add(int(match[1]))
                elif not frames and not data_rows:
                    # Deleting the last cell is a legitimate saved annotation.
                    # The normal single-frame writer declares this with the
                    # leading frame number and _0cells. A plain header-only
                    # placeholder, an invalid data row, or a multi-frame range
                    # does not prove that any frame was intentionally reviewed.
                    match = _EMPTY_FRAME_NAME.match(path.stem)
                    if match:
                        frames.add(int(match[1]))
                frames = frozenset(frames)
            fresh[path] = (signature, frames)
            for frame in frames:
                result.setdefault(frame, []).append(path)
        except (OSError, UnicodeError, csv.Error) as exc:
            errors.append(f'{path.name}: {exc}')
    return result, fresh, folders, errors


class _Signals(QtCore.QObject):
    done = QtCore.Signal(int, object)


class _Scan(QtCore.QRunnable):
    def __init__(self, generation, roots, cache):
        super().__init__()
        self.generation, self.roots, self.cache = generation, roots, cache
        self.signals = _Signals()

    def run(self):
        try:
            result = scan(self.roots, self.cache)
        except Exception as exc:
            # An error in a background QRunnable must reach the UI, not escape
            # through Qt's thread boundary and abort the application.
            result = ({}, {}, set(self.roots), [f'GT scan failed: {exc}'])
        try:
            self.signals.done.emit(self.generation, result)
        except RuntimeError:
            # Closing an editor can destroy its QObject signal owners while
            # this read-only worker finishes. No UI remains to receive it;
            # never let that normal lifecycle race escape a Qt thread.
            pass


class GTInventory(QtCore.QObject):
    changed = QtCore.Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.generation = 0
        self.frames, self.cache, self.roots = {}, {}, ()
        self.errors = []
        self.pending = False
        self.jobs = {}
        self.watcher = QtCore.QFileSystemWatcher(self)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(400)
        self.timer.timeout.connect(self.refresh)
        self.watcher.directoryChanged.connect(lambda _: self.timer.start())
        self.watcher.fileChanged.connect(lambda _: self.timer.start())

    def configure(self, roots):
        self.generation += 1
        self.roots = roots
        self.frames = {}
        self.errors = []
        self.pending = True
        self.changed.emit()
        self.refresh()

    def refresh(self):
        self.generation += 1
        job = _Scan(self.generation, self.roots, self.cache)
        self.jobs[self.generation] = job
        job.signals.done.connect(self.accept)
        QtCore.QThreadPool.globalInstance().start(job)

    @QtCore.Slot(int, object)
    def accept(self, generation, result):
        self.jobs.pop(generation, None)
        if generation != self.generation:
            return
        self.frames, self.cache, folders, errors = result
        self.errors = errors
        self.pending = False
        watched = self.watcher.directories() + self.watcher.files()
        if watched:
            self.watcher.removePaths(watched)
        existing = [str(p) for p in folders if p.is_dir()] + [str(p) for p in self.cache if p.is_file()]
        if existing:
            self.watcher.addPaths(existing)
        self.changed.emit()

    def files(self, frame):
        return self.frames.get(frame, ())

    def finished_files(self, frame):
        return tuple(path for path in self.files(frame) if review_status(path) == 'reference')

    def unfinished_files(self, frame):
        return tuple(path for path in self.files(frame) if is_unfinished(path))

    def candidate_files(self, frame):
        return tuple(path for path in self.files(frame) if is_candidate(path))
