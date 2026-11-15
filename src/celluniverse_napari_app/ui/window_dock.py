"""A native Dock activation proxy; scientific state never leaves the owner."""
import os
import sys
from pathlib import Path
from qtpy import QtCore, QtWidgets
from PyQt5 import sip
from ..runtime.runtime_diagnostics import record_event
from .._locations import RESOURCE_ROOT

WINDOW_ICONS = {
    "point.3.connected.trianglepath.dotted": "LineageWindow.png",
    "rectangle.split.2x1": "SyncView.png",
}


class WindowDock(QtCore.QObject):
    def __init__(self, window, title, symbol):
        super().__init__(window)
        self.window = window
        self.title, self.symbol = title, symbol
        self._activation_buffer = b""
        self.process = QtCore.QProcess(self)
        self.process.readyReadStandardOutput.connect(self.activate)
        self.process.readyReadStandardError.connect(self.read_diagnostics)
        self.process.started.connect(self.process_started)
        self.process.finished.connect(self.process_finished)
        self.process.errorOccurred.connect(self.process_error)
        window.installEventFilter(self)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.stop)

    def process_alive(self):
        return not isinstance(self.process, QtCore.QObject) or not sip.isdeleted(self.process)

    @QtCore.Slot()
    def process_started(self):
        if self.process_alive():
            record_event('dock_proxy_started', title=self.title, pid=self.process.processId())

    def process_finished(self, code, status):
        record_event('dock_proxy_finished', title=self.title, exit_code=code, exit_status=int(status))

    def process_error(self, error):
        detail = self.process.errorString() if self.process_alive() else 'Process already destroyed'
        record_event('dock_proxy_error', title=self.title, error=int(error), detail=detail)

    def eventFilter(self, watched, event):
        if sip.isdeleted(self.window):
            return False
        if event.type() == QtCore.QEvent.Show:
            self.start()
        elif event.type() == QtCore.QEvent.Hide and not self.window.isMinimized():
            # Accepted close hides the window before WA_DeleteOnClose destroys
            # its children. Finish the helper now, not in a deferred callback.
            self.stop()
        elif event.type() == QtCore.QEvent.Close:
            # Run after closeEvent, which may reject closing unsaved work.
            QtCore.QTimer.singleShot(0, self.stop_if_closed)
        return False

    def start(self):
        if not self.process_alive():
            return
        if sys.platform != 'darwin' or QtWidgets.QApplication.platformName() == 'offscreen':
            return
        if self.process.state() != QtCore.QProcess.NotRunning:
            return
        contents = os.environ.get('CELL_GENESIS_APP_CONTENTS')
        if not contents:
            return
        executable = Path(contents) / 'Frameworks/CellUniverseWindowDock'
        if executable.is_file():
            args = [self.title, self.symbol]
            icon = RESOURCE_ROOT / "window_dock" / WINDOW_ICONS.get(self.symbol, "")
            if icon.is_file():
                args.append(str(icon))
            self._activation_buffer = b""
            self.process.start(str(executable), args)

    def read_diagnostics(self):
        if not self.process_alive():
            return
        detail = bytes(self.process.readAllStandardError()).decode('utf-8', errors='replace')
        record_event('dock_proxy_native', title=self.title, detail=detail)

    def activate(self):
        if not self.process_alive():
            return
        self._activation_buffer += bytes(self.process.readAllStandardOutput())
        *lines, self._activation_buffer = self._activation_buffer.split(b"\n")
        if b'activate' not in lines or sip.isdeleted(self.window) or not self.window.isVisible():
            return
        if self.window.isMinimized():
            self.window.setWindowState(self.window.windowState() & ~QtCore.Qt.WindowMinimized)
        self.window.raise_()
        self.window.activateWindow()

    def stop_if_closed(self):
        if sip.isdeleted(self.window):
            self.stop()
            return
        record_event('dock_proxy_close_checked', title=self.title, visible=self.window.isVisible(), minimized=self.window.isMinimized())
        if not self.window.isVisible():
            self.stop()

    def stop(self):
        if not self.process_alive():
            return
        if self.process.state() == QtCore.QProcess.NotRunning:
            return
        record_event('dock_proxy_stop_requested', title=self.title, pid=self.process.processId())
        self.process.closeWriteChannel()
        if not self.process.waitForFinished(1500):
            record_event('dock_proxy_stop_timeout', title=self.title)
            self.process.terminate()  # Only this stateless helper, never Studio.
            self.process.waitForFinished(500)
