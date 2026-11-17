"""Frame arrow recognition and window scope, without requiring a GPU."""
from unittest.mock import patch

import pytest
from qtpy import QtCore, QtGui, QtTest, QtWidgets
from celluniverse_napari_app.ui.frame_navigation_keys import frame_key_delta, owns_frame_key_target


class Workspace(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.steps = []

    def step(self, delta, *, source):
        self.steps.append((delta, source))


@pytest.fixture(scope='session')
def key_application():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture
def workspace(key_application):
    app = key_application
    owner = Workspace()
    owner.show()
    app.processEvents()
    yield app, owner
    owner.close()
    owner.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_window_ownership_includes_controls_and_native_child_but_not_dialog(workspace):
    app, owner = workspace
    panel = QtWidgets.QWidget(owner)
    button = QtWidgets.QPushButton('Link cells', panel)
    dialog = QtWidgets.QDialog(owner)
    child = QtGui.QWindow(owner.windowHandle())
    try:
        for target in (owner, button, owner.windowHandle(), child):
            assert owns_frame_key_target(panel, target)
        assert not owns_frame_key_target(panel, dialog)
    finally:
        child.destroy()
        dialog.deleteLater()


def test_initializer_frame_arrows_from_outer_toolbar_and_native_window(workspace, tmp_path):
    from pathlib import Path
    from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
    app, shell = workspace
    layout = QtWidgets.QVBoxLayout(shell)
    button = QtWidgets.QPushButton('Link cells', shell)
    layout.addWidget(button)
    # Construct in the real stacked-page shape, never reparent a live canvas.
    editor = InitialStateBuilder(parent=shell, settings=QtCore.QSettings(str(tmp_path / 'ui.ini'), QtCore.QSettings.IniFormat))
    editor._close_approved = True
    editor._recovery_prompt_handled = True
    editor.volume_paths = [Path('f1.tif'), Path('f2.tif')]
    layout.addWidget(editor)
    editor.show()
    app.processEvents()
    native = QtGui.QWindow(shell.windowHandle())
    try:
        with patch.object(editor, 'step_sequence_forward') as forward:
            for modifier in (QtCore.Qt.NoModifier, QtCore.Qt.KeypadModifier):
                for target in (button, shell.windowHandle(), native):
                    QtTest.QTest.keyClick(target, QtCore.Qt.Key_Right, modifier)
            assert forward.call_count == 6
            editor.hide()
            QtTest.QTest.keyClick(button, QtCore.Qt.Key_Right)
            assert forward.call_count == 6
    finally:
        native.destroy()
        editor.close()
        editor.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.mark.parametrize('key,delta', [(QtCore.Qt.Key_Left, -1), (QtCore.Qt.Key_Up, -1),
                                      (QtCore.Qt.Key_Right, 1), (QtCore.Qt.Key_Down, 1)])
def test_arrow_region_flag_is_not_a_user_modifier(key, delta):
    for kind in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress):
        for modifier in (QtCore.Qt.NoModifier, QtCore.Qt.KeypadModifier):
            event = QtGui.QKeyEvent(kind, key, modifier, '', True)
            assert frame_key_delta(event) == delta
        assert frame_key_delta(QtGui.QKeyEvent(kind, key, QtCore.Qt.ControlModifier)) is None
    assert frame_key_delta(QtGui.QKeyEvent(QtCore.QEvent.KeyRelease, key, QtCore.Qt.NoModifier)) is None
