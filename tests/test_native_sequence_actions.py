"""Transport and annotation keep Qt input with real native decoration."""
import json
import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtTest, QtWidgets
import pytest
from celluniverse_napari_app.ui import native_glass
from celluniverse_napari_app.ui.annotation_available import PreviousAnnotationButton
from celluniverse_napari_app.ui.sequence_controls import SequencePlayButton, SequenceStepButton


@pytest.fixture(scope="session")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def bridge_context():
    bridge = SimpleNamespace(
        CGSCreateGlassRegion=Mock(side_effect=range(2001, 2101)),
        CGSUpdateGlassRegion=Mock(return_value=2), CGSRemoveGlassRegion=Mock())
    stack = ExitStack()
    stack.enter_context(patch.object(native_glass, "_has_cocoa_window", return_value=True))
    enabled = stack.enter_context(patch.object(native_glass, "glass_effects_enabled", return_value=True))
    stack.enter_context(patch.object(native_glass, "_load_bridge", return_value=bridge))
    return stack, bridge, enabled


def test_native_transport_reuses_material_and_preserves_actions(app):
    window = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(window)
    buttons = [SequenceStepButton(-1), SequencePlayButton(), SequenceStepButton(1)]
    for button in buttons:
        layout.addWidget(button)
    window.show()
    stack, bridge, enabled = bridge_context()
    try:
        with stack:
            for button, symbol in zip(buttons, ("backward.end.fill", "play.fill", "forward.end.fill")):
                with patch.object(button, "winId", side_effect=AssertionError("native child")):
                    button.grab()
                assert button._material.active
                assert button._material._state["symbol"] == symbol
                assert not button.testAttribute(QtCore.Qt.WA_NativeWindow)
                clicks = QtTest.QSignalSpy(button.clicked)
                QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
                assert len(clicks) == 1
                assert button.height() <= 38
            play = buttons[1]
            handle = play._material._handle
            play.set_playback_state("pause")
            play.grab()
            assert play._material._state["symbol"] == "pause.fill"
            assert play._material._handle == handle
            play.setDisabled(True)
            play.grab()
            assert not json.loads(play._material._last_payload[-1])["enabled"]
            enabled.return_value = False
            for button in buttons:
                assert not button.grab().isNull()
                assert not button._material.active
    finally:
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert bridge.CGSRemoveGlassRegion.call_count == 3


def test_annotation_material_hover_and_upward_menu(app):
    window = QtWidgets.QWidget()
    window.setGeometry(50, 50, 700, 500)
    button = PreviousAnnotationButton(window)
    button.setText("Previous Annotation Available · 12")
    button.resize(button.sizeHint())
    button.move(350, 400)
    menu = QtWidgets.QMenu(button)
    menu.addAction("Import previous annotations")
    window.show()
    stack, _, enabled = bridge_context()
    try:
        with stack:
            button.grab()
            assert button._material._state["text"] == button.text()
            assert button._material._state["symbol"] == "chevron.up"
            assert button._material.role == "annotation_available"
            with patch.object(button, "underMouse", return_value=True):
                button.grab()
            assert json.loads(button._material._last_payload[-1])["hovered"]
            clicked = QtTest.QSignalSpy(button.clicked)
            QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
            assert len(clicked) == 1
            with patch.object(menu, "popup") as popup:
                button.popup_above(menu)
            position = popup.call_args.args[0]
            anchor = button.mapToGlobal(QtCore.QPoint(button.width(), 0))
            assert position.y() + menu.sizeHint().height() < anchor.y()
            assert position.x() + menu.sizeHint().width() <= anchor.x()
            enabled.return_value = False
            assert not button.grab().isNull()
            assert not button._material.active
    finally:
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
