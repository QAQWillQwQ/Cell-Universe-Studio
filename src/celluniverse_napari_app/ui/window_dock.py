"""A native Dock activation proxy; scientific state never leaves the owner."""
import os
import sys
from pathlib import Path
from qtpy import QtCore, QtWidgets


class WindowDock(QtCore.QObject):
    def __init__(self, window, title, symbol):
        super().__init__(window)
        self.window = window
        self.title, self.symbol = title, symbol
        self.process = QtCore.QProcess(self)
        self.process.readyReadStandardOutput.connect(self.activate)
        window.installEventFilter(self)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.stop)

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Show:
            self.start()
        elif event.type() == QtCore.QEvent.Close:
            # Run after closeEvent, which may reject closing unsaved work.
            QtCore.QTimer.singleShot(0, self.stop_if_closed)
        return False

    def start(self):
        if sys.platform != 'darwin' or QtWidgets.QApplication.platformName() == 'offscreen':
            return
        if self.process.state() != QtCore.QProcess.NotRunning:
            return
        contents = os.environ.get('CELL_GENESIS_APP_CONTENTS')
        if not contents:
            return
        executable = Path(contents) / 'Frameworks/CellUniverseWindowDock'
        if executable.is_file():
            self.process.start(str(executable), [self.title, self.symbol])

    def activate(self):
        lines = bytes(self.process.readAllStandardOutput()).splitlines()
        if b'activate' not in lines or not self.window.isVisible():
            return
        if self.window.isMinimized():
            self.window.setWindowState(self.window.windowState() & ~QtCore.Qt.WindowMinimized)
        self.window.raise_()
        self.window.activateWindow()

    def stop_if_closed(self):
        if not self.window.isVisible():
            self.stop()

    def stop(self):
        self.process.closeWriteChannel()
        if not self.process.waitForFinished(500):
            self.process.terminate()  # Only this stateless helper, never Studio.
            self.process.waitForFinished(500)
