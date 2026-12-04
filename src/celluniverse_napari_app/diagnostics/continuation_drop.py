"""CSV drops reach Sync View even when an embedded canvas handles file drops."""
from pathlib import Path
from PyQt5 import QtCore, QtWidgets


class ContinuationDrop(QtCore.QObject):
    dropped = QtCore.pyqtSignal(str)
    rejected = QtCore.pyqtSignal(str)

    def __init__(self, region, parent):
        super().__init__(parent)
        self.region = region
        region.setAcceptDrops(True)
        region.setToolTip('Drop one saved lineage CSV here to preview and continue automatically.')
        QtWidgets.QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() not in (QtCore.QEvent.DragEnter, QtCore.QEvent.DragMove, QtCore.QEvent.Drop):
            return False
        if not isinstance(watched, QtWidgets.QWidget) or not (watched is self.region or self.region.isAncestorOf(watched)):
            return False
        mime = event.mimeData()
        if not mime.hasUrls():
            return False
        urls = mime.urls()
        if not any(url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == '.csv' for url in urls):
            return False
        event.setDropAction(QtCore.Qt.CopyAction)
        event.accept()
        if event.type() == QtCore.QEvent.Drop:
            if len(urls) != 1 or not urls[0].isLocalFile():
                self.rejected.emit('Drop exactly one continuation CSV at a time.')
            else:
                self.dropped.emit(urls[0].toLocalFile())
        return True


class _Signals(QtCore.QObject):
    progress = QtCore.pyqtSignal(str)
    ready = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)


class ContinuationTask(QtCore.QRunnable):
    def __init__(self, source, settings, engine_yaml, mode, folder=None, selection=None):
        super().__init__()
        self.args = source, settings, engine_yaml
        self.signals = _Signals()
        self.kwargs = dict(mode=mode, folder=folder, selection=selection, progress=self.signals.progress.emit)

    def run(self):
        try:
            from ..runtime.assisted_csv_start import resolve_continuation
            self.signals.ready.emit(resolve_continuation(*self.args, **self.kwargs))
        except Exception as exc:
            self.signals.failed.emit(str(exc))
