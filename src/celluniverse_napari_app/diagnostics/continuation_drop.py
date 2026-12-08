"""Route dataset and CSV drops from synchronized canvases to Algorithm Monitor."""
from pathlib import Path
from PyQt5 import QtCore, QtWidgets
from ..ui.loading_indicators import OrbProgressDialog


class CsvImportProgress(OrbProgressDialog):
    """One modeless progress window from a deliberate drop to the first preview."""
    def __init__(self, source, owner):
        super().__init__("", "Hide", 0, 0, owner)
        self.setWindowTitle("Opening saved CSV")
        self.setWindowModality(QtCore.Qt.NonModal)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating)
        self.setAutoReset(False)
        self.setAutoClose(False)
        self.source_name = Path(source).name
        self.stage = ""
        self.dismissed = False
        self.preview_requested = False
        self.elapsed = QtCore.QElapsedTimer()
        self.elapsed.start()
        self.clock = QtCore.QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self._refresh_text)
        self.canceled.connect(self._dismiss)

    def _dismiss(self):
        self.dismissed = True
        self.clock.stop()

    def _refresh_text(self):
        minutes, seconds = divmod(max(0, self.elapsed.elapsed()) // 1000, 60)
        self.setLabelText(f"{self.source_name}\n{self.stage}\nElapsed {minutes}:{seconds:02d}")

    def set_stage(self, message):
        self.stage = str(message)
        self._refresh_text()
        if self.isVisible():
            self.repaint()

    def present(self, owner):
        if self.dismissed:
            return
        # Link native windows so macOS presents progress in the same desktop
        # Space. The monitor still owns the dialog when full screen closes.
        self.winId()
        handle = self.windowHandle()
        if self.isVisible() and handle.transientParent() == owner.windowHandle():
            return
        handle.setTransientParent(owner.windowHandle())
        self._refresh_text()
        self.adjustSize()
        center = owner.frameGeometry().center()
        screen = owner.screen().availableGeometry()
        x = max(screen.left(), min(center.x() - self.width() // 2, screen.right() - self.width() + 1))
        y = max(screen.top(), min(center.y() - self.height() // 2, screen.bottom() - self.height() + 1))
        self.move(x, y)
        self.show()
        handle.setTransientParent(owner.windowHandle())
        self.raise_()
        self.clock.start()

    def hideEvent(self, event):
        super().hideEvent(event)
        if hasattr(self, 'clock'):
            self.clock.stop()


class ContinuationDrop(QtCore.QObject):
    dropped = QtCore.pyqtSignal(str)
    rejected = QtCore.pyqtSignal(str)

    def __init__(self, region, parent, *, datasets_only=False):
        super().__init__(parent)
        self.region = region
        self.suffixes = {'.tif', '.tiff'} if datasets_only else {'.tif', '.tiff', '.csv'}
        self.accepted_inputs = 'TIFF or acquisition folder' if datasets_only else 'lineage CSV, TIFF, or acquisition folder'
        region.setAcceptDrops(True)
        region.setAccessibleDescription(f'Drop one {self.accepted_inputs} here to configure a run.')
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
        local = [Path(url.toLocalFile()) for url in urls if url.isLocalFile()]
        if not any(path.suffix.lower() in self.suffixes or path.is_dir() for path in local):
            return False
        event.setDropAction(QtCore.Qt.CopyAction)
        event.accept()
        if event.type() == QtCore.QEvent.Drop:
            if len(urls) != 1 or not urls[0].isLocalFile():
                self.rejected.emit(f'Drop one {self.accepted_inputs} at a time.')
            else:
                self.dropped.emit(urls[0].toLocalFile())
        return True


class _Signals(QtCore.QObject):
    progress = QtCore.pyqtSignal(str)
    ready = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)


class ContinuationTask(QtCore.QRunnable):
    def __init__(self, source, settings, engine_yaml, mode, folder=None, selection=None, *, output_parent=None):
        super().__init__()
        self.args = source, settings, engine_yaml
        self.signals = _Signals()
        self.kwargs = dict(mode=mode, folder=folder, selection=selection, output_parent=output_parent,
                           progress=self.signals.progress.emit)

    def run(self):
        try:
            from ..runtime.assisted_csv_start import resolve_continuation, resolve_monitor_dataset
            source, _, engine_yaml = self.args
            if Path(source).suffix.lower() == '.csv' and not Path(source).is_dir():
                result = resolve_continuation(*self.args, **self.kwargs)
            else:
                result = (None, (), resolve_monitor_dataset(source, engine_yaml))
            self.signals.ready.emit(result)
        except Exception as exc:
            self.signals.failed.emit(str(exc))
