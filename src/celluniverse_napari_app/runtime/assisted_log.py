"""Read small increments of session and frame logs away from the Qt event loop."""
from __future__ import annotations

from .run_layout import run_path
import codecs
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG

from PyQt5 import QtCore

READ_SIZE = 24 * 1024


@dataclass
class _Cursor:
    offset: int = 0
    identity: tuple[int, int] | None = None
    partial: bytes = b""


class RunLogReader:
    def __init__(self, session: Path, *, recent: bool):
        self.session = session
        self.recent = recent
        self.supervisor = run_path(session, 'studio_worker.log')
        self.cursors = {self.supervisor: _Cursor()}

    def read(self, worker: Path | None, terminal: bool):
        # A new frame can start before the final bytes of the previous frame
        # have been delivered. Retire its cursor only once it reaches EOF.
        if worker is not None:
            if worker.parent.parent != run_path(self.session, 'transitions') or worker.name != 'worker.log':
                worker = None
            else:
                self.cursors.setdefault(worker, _Cursor())
        messages = []
        backlog = False
        for path, cursor in list(self.cursors.items()):
            retired = path != self.supervisor and path != worker
            try:
                info = path.stat()
                if not S_ISREG(info.st_mode):
                    continue
                skipped = 0
                identity = (info.st_dev, info.st_ino)
                if cursor.identity != identity or info.st_size < cursor.offset:
                    cursor.offset = max(0, info.st_size - READ_SIZE) if self.recent and cursor.identity is None else 0
                    skipped = cursor.offset
                    cursor.partial = b''
                    cursor.identity = identity
                with path.open('rb') as handle:
                    handle.seek(cursor.offset)
                    chunk = handle.read(READ_SIZE)
                    cursor.offset = handle.tell()
            except OSError:
                if retired:
                    del self.cursors[path]
                continue
            if skipped:
                messages.append(f'[{path.parent.name}/{path.name}] Showing recent output')
                # The initial seek may land inside a UTF-8 sequence or JSON record.
                if b'\n' in chunk:
                    chunk = chunk.partition(b'\n')[2]
            remaining = cursor.offset < info.st_size
            backlog |= remaining
            complete, _, cursor.partial = (cursor.partial + chunk).rpartition(b'\n')
            # A damaged log may never emit a newline. Bound the per-file carry.
            if cursor.partial and ((terminal or retired) and not remaining or len(cursor.partial) >= READ_SIZE):
                final = (terminal or retired) and not remaining
                _, consumed = codecs.utf_8_decode(cursor.partial, 'replace', final)
                complete += (b'\n' if complete else b'') + cursor.partial[:consumed]
                cursor.partial = cursor.partial[consumed:]
            if complete:
                source = 'Session' if path == self.supervisor else path.parent.name
                messages.append(f'[{source}] ' + complete.decode('utf-8', errors='replace').rstrip('\r'))
            if retired and not remaining:
                del self.cursors[path]
        self.recent = False
        return '\n'.join(messages), backlog


class _Result(QtCore.QObject):
    ready = QtCore.pyqtSignal(object, str, bool)


class _ReadTask(QtCore.QRunnable):
    def __init__(self, reader, worker, terminal):
        super().__init__()
        self.reader, self.worker, self.terminal = reader, worker, terminal
        self.result = _Result()

    def run(self):
        text, more = self.reader.read(self.worker, self.terminal)
        self.result.ready.emit(self.reader, text, more)


class AssistedLogTail(QtCore.QObject):
    text_ready = QtCore.pyqtSignal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.reader = None
        self.task = None
        self.worker = None
        self.terminal = False
        self.pending = False
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._read)

    def reset(self, session, *, recent=False):
        self.timer.stop()
        self.reader = RunLogReader(session, recent=recent) if session is not None else None
        self.worker = None
        self.terminal = self.pending = False

    def poll(self, status):
        worker = status.get('worker_log')
        self.worker = Path(worker) if worker else None
        self.terminal = status.get('state') in {'failed', 'completed', 'paused', 'needs_review', 'error'}
        self.pending = True
        if self.task is None and not self.timer.isActive():
            self._read()

    def _read(self):
        if self.reader is None or self.task is not None:
            return
        self.pending = False
        self.task = _ReadTask(self.reader, self.worker, self.terminal)
        self.task.result.ready.connect(self._done, QtCore.Qt.QueuedConnection)
        QtCore.QThreadPool.globalInstance().start(self.task)

    def _done(self, reader, text, more):
        self.task = None
        if reader is self.reader and text:
            self.text_ready.emit(text)
        if self.pending or (reader is self.reader and more):
            self.timer.start(40)
