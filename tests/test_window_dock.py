import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest
from unittest.mock import Mock
from qtpy import QtCore, QtWidgets
from celluniverse_napari_app.ui.window_dock import WindowDock


@pytest.fixture(scope='session', autouse=True)
def dock_application():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def test_activation_restores_only_its_window():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = QtWidgets.QWidget()
    dock = WindowDock(window, 'Tree', 'tree')
    dock.process = Mock()
    dock.process.readAllStandardOutput.return_value = b'activate\n'
    window.showMinimized()
    dock.activate()
    assert not window.isMinimized()
    window.hide()
    dock.activate()
    assert not window.isVisible()
    window.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_close_cleanup_does_not_touch_visible_or_other_windows():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = QtWidgets.QWidget()
    dock = WindowDock(window, 'Sync', 'sync')
    dock.process = Mock()
    dock.process.waitForFinished.return_value = True
    window.show()
    dock.stop_if_closed()
    dock.process.closeWriteChannel.assert_not_called()
    window.hide()
    dock.process.state.return_value = QtCore.QProcess.NotRunning
    dock.stop_if_closed()
    dock.process.closeWriteChannel.assert_called_once()
    dock.process.terminate.assert_not_called()
    window.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_rejected_close_keeps_proxy_and_finished_proxy_needs_no_stop():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    class UnsavedWindow(QtWidgets.QWidget):
        def closeEvent(self, event):
            event.ignore()
    window = UnsavedWindow()
    dock = WindowDock(window, 'Tree', 'tree')
    dock.process = Mock()
    window.show()
    window.close()
    app.processEvents()
    assert window.isVisible()
    dock.process.closeWriteChannel.assert_not_called()
    dock.process.state.return_value = QtCore.QProcess.NotRunning
    dock.stop()
    dock.process.closeWriteChannel.assert_not_called()
    window.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_callbacks_after_process_destruction_are_safe():
    from PyQt5 import sip
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = QtWidgets.QWidget()
    dock = WindowDock(window, 'Tree', 'tree')
    sip.delete(dock.process)
    dock.process_error(QtCore.QProcess.Crashed)
    dock.stop()
    dock.activate()
    dock.read_diagnostics()
    sip.delete(window)
