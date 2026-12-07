"""Native decoration follows Qt hosts without forcing replacement NSViews."""
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.ui.native_glass import _track_native_host


def test_material_hides_and_moves_after_qt_host_changes():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    host = QtWidgets.QWidget()
    bridge = SimpleNamespace(CGSRemoveGlass=Mock(), CGSSynchronizeGlass=Mock(return_value=1))
    _track_native_host(host, bridge, 4096)
    try:
        with patch.object(host, "winId", side_effect=AssertionError("must not create a native view")):
            for kind in (QtCore.QEvent.Hide, QtCore.QEvent.Move, QtCore.QEvent.Resize):
                QtWidgets.QApplication.sendEvent(host, QtCore.QEvent(kind))
            app.processEvents()
        bridge.CGSSynchronizeGlass.assert_called_once()
        assert bridge.CGSSynchronizeGlass.call_args.args[0].value == 4096
    finally:
        host._native_glass_lifetime.detach()
        host.deleteLater()


def test_reparent_removes_material_while_old_host_is_alive():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    host = QtWidgets.QWidget()
    bridge = SimpleNamespace(CGSRemoveGlass=Mock(), CGSSynchronizeGlass=Mock(return_value=1))
    _track_native_host(host, bridge, 4096)
    try:
        QtWidgets.QApplication.sendEvent(host, QtCore.QEvent(QtCore.QEvent.Hide))
        QtWidgets.QApplication.sendEvent(host, QtCore.QEvent(QtCore.QEvent.ParentAboutToChange))
        app.processEvents()
        bridge.CGSRemoveGlass.assert_called_once()
        assert bridge.CGSRemoveGlass.call_args.args[0].value == 4096
        bridge.CGSSynchronizeGlass.assert_not_called()
        assert not host._native_glass_lifetime.detach()
    finally:
        host.deleteLater()


def test_surface_destruction_cancels_queued_native_work():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    host = QtWidgets.QWidget()
    bridge = SimpleNamespace(CGSRemoveGlass=Mock(), CGSSynchronizeGlass=Mock(return_value=1))
    _track_native_host(host, bridge, 4096)
    try:
        QtWidgets.QApplication.sendEvent(host, QtCore.QEvent(QtCore.QEvent.Resize))
        QtWidgets.QApplication.sendEvent(host, QtGui.QPlatformSurfaceEvent(
            QtGui.QPlatformSurfaceEvent.SurfaceAboutToBeDestroyed))
        app.processEvents()
        bridge.CGSRemoveGlass.assert_called_once()
        bridge.CGSSynchronizeGlass.assert_not_called()
    finally:
        host.deleteLater()


def test_surface_teardown_with_untyped_event_cancels_native_work():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    host = QtWidgets.QWidget()
    bridge = SimpleNamespace(CGSRemoveGlass=Mock(), CGSSynchronizeGlass=Mock(return_value=1))
    _track_native_host(host, bridge, 4096)
    try:
        tracker = host._native_glass_lifetime
        tracker.eventFilter(host, QtCore.QEvent(QtCore.QEvent.Resize))
        tracker.eventFilter(host, QtCore.QEvent(QtCore.QEvent.PlatformSurface))
        app.processEvents()
        bridge.CGSRemoveGlass.assert_called_once()
        bridge.CGSSynchronizeGlass.assert_not_called()
    finally:
        host.deleteLater()
