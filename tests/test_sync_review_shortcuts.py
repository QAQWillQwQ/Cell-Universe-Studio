"""Window commands work after toolbar, pane and native canvas focus changes."""
import copy
import time
from unittest.mock import patch

import pytest
from qtpy import QtCore, QtGui, QtTest, QtWidgets

import test_synced_workspace_parity as fixtures


@pytest.fixture
def review():
    fixtures.SyncedWorkspaceParityTests.setUpClass()
    case = fixtures.SyncedWorkspaceParityTests()
    case.setUp()
    case._prepare_linkable_geometry()
    case.window = fixtures.SynchronizedReviewWindow(case.owner, 2)
    case.owner._synced_review_window = case.window
    case.window.show()
    case.window.activateWindow()
    case.app.processEvents()
    try:
        yield case, case.window
    finally:
        case.tearDown()


def press(target, key, modifiers=QtCore.Qt.NoModifier):
    if isinstance(target, QtWidgets.QWidget):
        target.setFocus()
    QtTest.QTest.keyClick(target, key, modifiers)


def test_commands_route_once_from_controls_panes_and_native_window(review):
    case, window = review
    pane = window.panes[-1]
    # Reinstall last, matching focus changes that make pane filters run first.
    case.app.installEventFilter(pane.editor)
    native = QtGui.QWindow(window.windowHandle())
    try:
        with patch.object(window, "link_selected") as link, \
                patch.object(window, "undo_link") as undo, \
                patch.object(window, "label_selected") as label, \
                patch.object(window, "selected_objects", return_value=[(0, 0)]):
            for target in (window.link_button, window.shell_width_slider,
                           pane.viewer_widget, native):
                link.reset_mock()
                undo.reset_mock()
                label.reset_mock()
                press(target, QtCore.Qt.Key_L)
                link.assert_called_once_with()
                for modifier in (QtCore.Qt.ControlModifier, QtCore.Qt.MetaModifier):
                    undo.reset_mock()
                    press(target, QtCore.Qt.Key_Z, modifier)
                    undo.assert_called_once_with()
                for key, modifier in ((QtCore.Qt.Key_Question, QtCore.Qt.ShiftModifier),
                                      (QtCore.Qt.Key_Slash, QtCore.Qt.ShiftModifier),
                                      (QtCore.Qt.Key_Question, QtCore.Qt.NoModifier)):
                    label.reset_mock()
                    press(target, key, modifier)
                    label.assert_called_once_with("Abnormal Spheroid")
            for kind in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress):
                event = QtGui.QKeyEvent(kind, QtCore.Qt.Key_L, QtCore.Qt.NoModifier,
                                       "l", kind == QtCore.QEvent.KeyPress)
                link.reset_mock()
                assert window._handle_review_shortcut(window.link_button, event)
                link.assert_not_called()
    finally:
        native.destroy()


def test_question_labels_pending_picks_then_link_and_undo_keep_order(review):
    case, window = review
    picks = [(0, 0), (1, 0), (1, 1)]
    for frame, index in picks:
        window.select_cell(frame, index)
    press(window.panes[1].viewer_widget, QtCore.Qt.Key_Slash, QtCore.Qt.ShiftModifier)
    assert window.selected_objects() == picks
    assert window.link_button.isEnabled()
    assert all("Abnormal Spheroid" in window.review_cells[f][i].cell_labels for f, i in picks)
    snapshots = len(case.owner._lineage_repair_undo_stack)
    press(window.link_button, QtCore.Qt.Key_Question, QtCore.Qt.ShiftModifier)
    assert len(case.owner._lineage_repair_undo_stack) == snapshots  # add, never toggle

    press(window.link_button, QtCore.Qt.Key_L)
    assert window.selected_objects() == []
    # Abnormal objects link observations across frames in their own graph.
    source_id = window.review_cells[0][0].abnormal_observation_id
    assert source_id
    assert all(cell.abnormal_sources == (source_id,) for cell in window.review_cells[1])
    assert all(not cell.source_parent_id for cell in window.review_cells[1])
    press(window.panes[0].viewer_widget, QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
    assert all(not cell.abnormal_sources for cell in window.review_cells[1])
    assert all("Abnormal Spheroid" in window.review_cells[f][i].cell_labels for f, i in picks)
    press(window.link_button, QtCore.Qt.Key_Z, QtCore.Qt.MetaModifier)
    assert all("Abnormal Spheroid" not in window.review_cells[f][i].cell_labels for f, i in picks)


def test_undo_new_pick_then_latest_geometry_then_older_label_across_panes(review):
    case, window = review
    window.select_cell(0, 0)
    press(window.link_button, QtCore.Qt.Key_Question, QtCore.Qt.ShiftModifier)
    window.clear_selection()
    editor = window.panes[1].editor
    editor.focus_review_cell_for_edit(0)
    original_x = editor.cells[0].x
    editor._push_geometry_undo()
    editor.cells[0].x += 3
    editor._mark_initializer_dirty(immediate=True)
    window.refresh_cells()
    window.select_cell(0, 0)

    # Focus on the other frame must not make its local stack choose the undo.
    target = window.panes[0].viewer_widget
    press(target, QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
    assert window.selected_objects() == []
    assert window.review_cells[1][0].x == original_x + 3
    press(target, QtCore.Qt.Key_Z, QtCore.Qt.MetaModifier)
    assert window.review_cells[1][0].x == original_x
    assert "Abnormal Spheroid" in window.review_cells[0][0].cell_labels
    press(window.link_button, QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
    assert "Abnormal Spheroid" not in window.review_cells[0][0].cell_labels


def test_typing_dialogs_popups_and_modified_keys_keep_their_own_commands(review):
    case, window = review
    entry = QtWidgets.QLineEdit(window.panes[0].editor)
    entry.show()
    entry.setFocus()
    case.app.processEvents()
    with patch.object(window, "link_selected") as link, \
            patch.object(window, "undo_link") as undo, \
            patch.object(window, "label_selected") as label:
        press(entry, QtCore.Qt.Key_L)
        assert entry.text() == "l"
        event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Question,
                               QtCore.Qt.ShiftModifier, "?")
        assert not window._handle_review_shortcut(entry, event)
        entry.insert("name")
        assert entry.isUndoAvailable()
        for modifier in (QtCore.Qt.ControlModifier, QtCore.Qt.MetaModifier):
            event = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, QtCore.Qt.Key_Z, modifier)
            assert not window._handle_review_shortcut(entry, event)
        link.assert_not_called()
        undo.assert_not_called()
        label.assert_not_called()
        window.link_button.setFocus()
        case.app.processEvents()
        for accessor in ("activeModalWidget", "activePopupWidget"):
            with patch.object(QtWidgets.QApplication, accessor, return_value=entry):
                for key in (QtCore.Qt.Key_L, QtCore.Qt.Key_Question):
                    event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, QtCore.Qt.NoModifier)
                    assert not window._handle_review_shortcut(window.link_button, event)
        for key, modifiers in ((QtCore.Qt.Key_L, QtCore.Qt.ControlModifier),
                               (QtCore.Qt.Key_Question, QtCore.Qt.AltModifier),
                               (QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier | QtCore.Qt.ShiftModifier)):
            event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, modifiers)
            assert not window._handle_review_shortcut(window.link_button, event)
        other = QtWidgets.QWidget()
        event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_L, QtCore.Qt.NoModifier)
        assert not window._handle_review_shortcut(other, event)
        other.deleteLater()
        link.assert_not_called()
        undo.assert_not_called()
        label.assert_not_called()


def test_undo_active_axis_drag_cancels_only_that_gesture(review):
    case, window = review
    window.select_cell(0, 0)
    press(window.link_button, QtCore.Qt.Key_Question, QtCore.Qt.ShiftModifier)
    window.clear_selection()
    editor = window.panes[1].editor
    editor.focus_review_cell_for_edit(0)
    drag = editor._axis_handle_drag
    original_a = editor.selected_cell.a
    points = case._review_projection(editor)
    with patch.object(drag, "project_controls", return_value=points), \
            patch.object(editor, "_camera_rotation_axes",
                         return_value=(fixtures.np.asarray([1., 0., 0.]),
                                       fixtures.np.asarray([0., -1., 0.]))):
        assert drag.begin(1, points[1])
        assert drag.update(points[1] + (points[1] - points[0]) * .25, forced="resize")
        assert editor.selected_cell.a > original_a
        assert drag.state is not None
        event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
        assert window._handle_review_shortcut(window.link_button, event)
    assert drag.state is None
    assert window.review_cells[1][0].a == original_a
    assert not case.owner._working_undo_stack
    assert "Abnormal Spheroid" in window.review_cells[0][0].cell_labels


def test_undo_latest_working_batch_before_older_review_edit(review):
    case, window = review
    window.select_cell(0, 0)
    press(window.link_button, QtCore.Qt.Key_Question, QtCore.Qt.ShiftModifier)
    window.clear_selection()
    previous = copy.deepcopy(case.owner._working_cells_by_index[1])
    case.owner._working_undo_stack.append({"batch": {1: previous}, "time": time.monotonic_ns()})
    case.owner._working_cells_by_index[1][0].x += 5
    window.refresh_cells()
    press(window.panes[0].viewer_widget, QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
    assert window.review_cells[1][0].x == previous[0].x
    assert not case.owner._working_undo_stack
    assert "Abnormal Spheroid" in window.review_cells[0][0].cell_labels
