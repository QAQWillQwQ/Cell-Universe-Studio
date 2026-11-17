"""Compact review chrome keeps canvas space and existing editing actions.

The real napari models run without GL here. Native AppKit material appearance
is verified separately on macOS; these checks cover Qt geometry and input.
"""
from unittest.mock import patch

import pytest
from qtpy import QtCore, QtGui, QtTest, QtWidgets

import test_synced_workspace_parity as fixtures


@pytest.fixture
def review_case():
    fixtures.SyncedWorkspaceParityTests.setUpClass()
    case = fixtures.SyncedWorkspaceParityTests()
    case.setUp()
    try:
        yield case
    finally:
        case.tearDown()


def open_review(case, count):
    case.window = fixtures.SynchronizedReviewWindow(case.owner, count)
    case.owner._synced_review_window = case.window
    case.window.show()
    case.window.activateWindow()
    case.app.processEvents()
    return case.window


@pytest.mark.parametrize("count", (2, 4))
def test_review_chrome_overlays_full_canvas_and_stays_compact(review_case, count):
    case = review_case
    window = open_review(case, count)
    assert window.toolbar_widget.objectName() == "syncReviewToolbar"
    assert window.navigation_widget.objectName() == "syncReviewNavigation"
    assert window.toolbar_widget.parentWidget() is window
    assert window.navigation_widget.parentWidget() is window
    assert window.toolbar_widget._material.role == "sync_toolbar"
    assert window.link_button._material.role == "sync_button"
    for size in ((1300, 800), (800, 600)):
        window.resize(*size)
        case.app.processEvents()
        grid = window.grid.geometry()
        toolbar = window.toolbar_widget.geometry()
        navigation = window.navigation_widget.geometry()
        # Toolbars share the canvas area instead of reserving black header
        # and footer rows. This is needed for within-window native blur.
        assert grid.top() <= toolbar.top()
        assert grid.bottom() >= navigation.bottom()
        assert grid.intersects(toolbar)
        assert grid.intersects(navigation)
        assert window.rect().contains(toolbar)
        assert window.rect().contains(navigation)
        assert toolbar.height() <= 120
        assert navigation.height() <= 90
        assert toolbar.bottom() < navigation.top()
        for button in window.toolbar_widget.findChildren(QtWidgets.QPushButton):
            if button.isVisible():
                origin = button.mapTo(window.toolbar_widget, QtCore.QPoint())
                assert window.toolbar_widget.rect().contains(QtCore.QRect(origin, button.size()))
        for panel in (window.toolbar_widget, window.navigation_widget):
            for label in panel.findChildren(QtWidgets.QLabel):
                if label.isVisible():
                    assert not label.wordWrap()
                    assert len(label.text()) <= 100, label.text()
        for pane in window.panes:
            assert pane.header_widget.parentWidget() is pane
            assert pane.header_widget.geometry().intersects(pane.viewer_widget.geometry())
            assert pane.viewer_widget.geometry().top() < pane.header_widget.geometry().bottom()


def test_glass_toolbar_keeps_division_picks_and_frame_arrows(review_case):
    case = review_case
    frames = case._prepare_linkable_geometry()
    window = open_review(case, 2)
    window.annotation_mode.setChecked(False)
    buttons = {button.text(): button
               for button in window.toolbar_widget.findChildren(QtWidgets.QPushButton)}
    assert {"Link", "Clear", "Undo", "Earlier", "Detach", "Save", "Editor"} <= buttons.keys()
    for frame, index in ((1, 0), (1, 1), (0, 0)):
        window.select_cell(frame, index)
    expected = [(0, 0), (1, 0), (1, 1)]
    assert window.selected_objects() == expected
    assert window.link_button.isEnabled()
    assert len(window.status.text()) <= 100
    buttons["Undo"].click()
    assert set(window.selected_objects()) == {(1, 0), (1, 1)}
    window.select_cell(0, 0)
    buttons["Clear"].click()
    assert window.selected_objects() == []
    for frame, index in expected:
        window.select_cell(frame, index)
    window.link_button.click()
    assert window.selected_objects() == []
    assert {cell.source_parent_id for cell in frames[1]} == {frames[0][0].source_node_id}
    assert len(window.status.text()) <= 100

    # Reparenting controls into floating panels must not send arrows to the
    # slider or an individual pane's frame selector.
    native_child = QtGui.QWindow(window.windowHandle())
    try:
        pane = window.panes[-1]
        case.app.installEventFilter(pane.editor)
        targets = (buttons["Clear"], window.shell_width_slider,
                   window.frame_input, pane.viewer_widget, native_child)
        with patch.object(pane.editor, "step_sequence_forward") as individual_step:
            for target in targets:
                if isinstance(target, QtWidgets.QWidget):
                    target.setFocus()
                for forward, backward in ((QtCore.Qt.Key_Right, QtCore.Qt.Key_Left),
                                          (QtCore.Qt.Key_Down, QtCore.Qt.Key_Up)):
                    before = window.timeline.value()
                    QtTest.QTest.keyClick(target, forward)
                    assert window.timeline.value() == before + 1
                    QtTest.QTest.keyClick(target, backward)
                    assert window.timeline.value() == before
            individual_step.assert_not_called()
    finally:
        native_child.destroy()
