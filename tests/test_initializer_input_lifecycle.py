"""Application input stops only after a real editor close is accepted."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
os.environ.setdefault('CELL_GENESIS_DISABLE_GLASS', '1')

from qtpy import QtCore, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder


def test_partial_qobject_wrapper_never_enters_editing_callbacks():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    partial = QtWidgets.QWidget()
    # A collected/constructing wrapper has no editor fields, but Qt can still
    # deliver destruction events through its installed application filter.
    assert not InitialStateBuilder.eventFilter(partial, partial, QtCore.QEvent(QtCore.QEvent.User))
    partial.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_cancelled_close_keeps_input_then_accepted_close_uninstalls_it():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory(dir=os.environ.get('CELL_GENESIS_TEST_ROOT')) as folder:
        settings = QtCore.QSettings(str(Path(folder) / 'ui.ini'), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings)
        editor._recovery_prompt_handled = True
        target = QtWidgets.QWidget()
        editor.show()
        app.processEvents()
        try:
            with patch.object(editor, 'prepare_for_application_close', return_value=False), \
                    patch.object(editor._axis_handle_drag, 'observe_event') as observe:
                assert not editor.close()
                observe.reset_mock()
                app.sendEvent(target, QtCore.QEvent(QtCore.QEvent.User))
                observe.assert_called_once()
                assert editor.isVisible()
            editor._close_approved = True
            with patch.object(editor._axis_handle_drag, 'observe_event') as observe:
                assert editor.close()
                observe.reset_mock()
                app.sendEvent(target, QtCore.QEvent(QtCore.QEvent.User))
                observe.assert_not_called()
        finally:
            editor._close_approved = True
            editor.close()
            editor.deleteLater()
            target.deleteLater()
            app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_main_window_stays_open_when_editor_refuses_actual_close():
    from celluniverse_napari_app.app.local_app import CellUniverseLocalApp

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = CellUniverseLocalApp()
    window.show()
    app.processEvents()
    editor = window._existing_initializer()
    try:
        with patch.object(editor, 'prepare_for_application_close', return_value=True), \
                patch.object(editor, 'close', return_value=False), \
                patch.object(window._page_glass, 'remove_all') as remove_glass:
            assert not window.close()
            assert window.isVisible()
            assert not editor._close_approved
            assert editor._editor_event_filters_active
            remove_glass.assert_not_called()
    finally:
        editor._close_approved = True
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
