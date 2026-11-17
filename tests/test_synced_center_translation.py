"""Center clicks keep lineage picks; real native drags translate one ellipsoid."""
from contextlib import ExitStack
import json
from unittest.mock import patch

import test_synced_workspace_parity as fixtures
import numpy as np
import pytest
from napari.utils.interactions import (
    mouse_move_callbacks, mouse_press_callbacks, mouse_release_callbacks,
)


FIELDS = ("x", "y", "z", "a", "b", "c", "theta_x", "theta_y", "theta_z")
CONTROLS = "selected 3D center and XYZ handles"


def geometry(cell):
    return tuple(getattr(cell, field) for field in FIELDS)


@pytest.fixture(params=("working", "annotations"))
def workspace(request):
    # Reuse the fixture, not its TestCase subclass: these tests must not silently
    # rerun every unrelated parity test. TMPDIR controls all temporary outputs.
    fixtures.SyncedWorkspaceParityTests.setUpClass()
    case = fixtures.SyncedWorkspaceParityTests()
    case.setUp()
    try:
        # Keep both distant daughters inside the decoded volume. Translation
        # must still respect the production boundary clamp.
        store = case.owner._sequence_store
        store.shape = (32, 64, 80)
        store.arrays = [np.full(store.shape, index + 1, dtype=store.dtype) for index in range(5)]
        case.owner._sequence_shape = store.shape
        case.owner.volume = store.peek(0)
        case.source = request.param
        case.original_csv = None
        if case.source == "working":
            frames = case._prepare_linkable_geometry()
            for frame in range(1, 5):
                for index, cell in enumerate(frames[frame]):
                    cell.x, cell.y, cell.z = 20. + index * 30., 20., 16.
        else:
            case.source_csv = case.root / "gt.csv"
            case.source_csv.write_text(
                "file,name,x,y,z,aRadius,bRadius,cRadius,manualLineageLinked\n"
                "t001.tif,mother,6,5,3,4,3,2,0\n"
                "t002.tif,daughter0,20,20,16,8,6,4,0\n"
                "t002.tif,daughter1,50,20,16,8,6,4,0\n", encoding="utf-8")
            case.original_csv = case.source_csv.read_bytes()
            with patch.object(case.owner, "_warm_gallery_playback_cache"):
                case.owner.load_gallery_result_cells_csv(case.source_csv)
            from celluniverse_napari_app.tracking.manual_lineage import initialize_roots
            initialize_roots(case.owner._sequence_editable_cells_by_index)
            for cell in case.owner._sequence_editable_cells_by_index[1]:
                cell.theta_x, cell.theta_y, cell.theta_z = .3, .4, .7
        case.window = fixtures.SynchronizedReviewWindow(case.owner, 2)
        case.owner._synced_review_window = case.window
        case.window.annotation_mode.setChecked(False)
        with ExitStack() as patches:
            def unexpected_dialog(dialog):
                raise AssertionError(f"Unexpected modal dialog: {dialog.windowTitle()}: {dialog.text()}")
            patches.enter_context(patch.object(fixtures.QtWidgets.QMessageBox, "exec_", unexpected_dialog))
            for pane in case.window.panes:
                patches.enter_context(patch.object(
                    pane.editor._axis_handle_drag, "project_controls",
                    side_effect=lambda e=pane.editor: case._review_projection(e)))
            yield case
    finally:
        case.tearDown()


def pick_family(case):
    left, right = case.window.panes
    case._review_click(right, 0)
    case._review_click(right, 1)
    assert len(case.window.selected_objects()) == 2
    assert not case.window.link_button.isEnabled()
    case._review_click(left, 0)
    assert case.window.selected_objects() == [(0, 0), (1, 0), (1, 1)]
    assert case.window.link_button.isEnabled()
    assert right.selection_badge.text() == "2 daughters selected"
    return right


def begin_center(case, pane, index):
    cell = pane.cells[index]
    world = np.asarray((cell.z, cell.y, cell.x)) * pane.editor._layer_scale()
    screen = world[[2, 1]] * 20
    press = case._review_pointer("mouse_press", world, pos=screen)
    mouse_press_callbacks(pane.viewer, press)
    layer = pane.viewer.layers.selection.active
    assert layer is pane.viewer.layers[CONTROLS]
    assert layer.selected_data == {0}
    assert pane.editor.selected_index == index
    mouse_press_callbacks(layer, press)
    assert pane.editor._dragging_control_point == 0
    return layer, world, screen


def release_center(case, pane, layer, world, screen):
    release = case._review_pointer("mouse_release", world, pos=screen)
    mouse_release_callbacks(layer, release)
    mouse_release_callbacks(pane.viewer, release)
    assert pane.editor._dragging_control_point is None
    assert not layer._mouse_drag_gen
    assert not layer._persisted_mouse_event
    assert layer._drag_start is None
    np.testing.assert_allclose(layer.data, pane.editor._selected_control_points()[0], atol=1.e-5)


def undo_stack(case):
    return (case.owner._lineage_repair_undo_stack if case.source == "annotations"
            else case.owner._working_undo_stack)


def test_center_clicks_and_pointer_jitter_create_no_edit_or_undo(workspace):
    case = workspace
    with patch.object(case.owner, "_mark_initializer_dirty", wraps=case.owner._mark_initializer_dirty) as dirty:
        right = pick_family(case)
        pending = case.window.selected_objects()
        original = [geometry(cell) for cell in right.cells]
        assert not undo_stack(case)
        for screen_delta in ((0., 0.), (1., 1.)):
            layer, world, screen = begin_center(case, right, 1)
            moved_world = world + np.asarray((0., .02, .02)) * layer.scale
            if screen_delta != (0., 0.):
                mouse_move_callbacks(layer, case._review_pointer(
                    "mouse_move", moved_world, pos=screen + screen_delta, dragging=True))
                right.editor._flush_pending_drag_feedback()
            release_center(case, right, layer, moved_world, screen + screen_delta)
            assert [geometry(cell) for cell in right.cells] == original
            assert case.window.selected_objects() == pending
            assert not undo_stack(case)
        dirty.assert_not_called()


@pytest.mark.parametrize("index", (0, 1))
def test_center_drag_keeps_shape_picks_shared_geometry_recovery_and_one_undo(workspace, index):
    case = workspace
    right = pick_family(case)
    editor = right.editor
    pending = case.window.selected_objects()
    original = geometry(right.cells[index])
    neighbor = geometry(right.cells[1 - index])
    # Index 0 is not the current editing focus: the first press on that center
    # must both reveal its controls and begin translation in the same gesture.
    with patch.object(editor, "_sync_napari_volume", wraps=editor._sync_napari_volume) as volume_sync:
        layer, world, screen = begin_center(case, right, index)
        assert not undo_stack(case)
        delta = np.asarray((0., 3., 4.))
        for fraction in (.5, 1.):
            moved_world = world + delta * fraction * layer.scale
            moved_screen = screen + np.asarray((80., 60.)) * fraction
            mouse_move_callbacks(layer, case._review_pointer(
                "mouse_move", moved_world, pos=moved_screen, dragging=True))
            editor._flush_pending_drag_feedback()
            assert len(undo_stack(case)) == 1
            np.testing.assert_allclose(geometry(editor.selected_cell)[:3],
                                       np.asarray(original[:3]) + delta[::-1] * fraction, atol=1.e-5)
            assert geometry(editor.selected_cell)[3:] == original[3:]
            assert geometry(right.cells[1 - index]) == neighbor
            assert case.window.selected_objects() == pending
            with patch.object(case.window, "_refresh_pane", wraps=case.window._refresh_pane) as refresh:
                case.window.queue_shared_refresh()
                case.app.processEvents()
                refresh.assert_not_called()
            assert editor._dragging_control_point == 0
        release_center(case, right, layer, moved_world, moved_screen)
        assert len(undo_stack(case)) == 1
        volume_sync.assert_not_called()
    case.window._shared_refresh_timer.stop()
    case.window.refresh_cells()
    assert editor.selected_index == index
    assert case.window.selected_objects() == pending
    assert right.selection_badge.text() == "2 daughters selected"
    assert right._selection_layer.visible
    assert case.window.link_button.isEnabled()
    cells_by_frame = (case.owner._sequence_editable_cells_by_index if case.source == "annotations"
                      else case.owner._working_cells_by_index)
    assert editor.selected_cell is cells_by_frame[1][index]
    assert case.owner._flush_initializer_recovery_draft(force=True)
    recovered = json.loads(case.owner._initializer_recovery_path().read_text())
    key = "sequence_cells_by_index" if case.source == "annotations" else "working_cells_by_index"
    saved = recovered[key]["1"][index]
    np.testing.assert_allclose([saved[field] for field in FIELDS], geometry(editor.selected_cell))
    if case.original_csv is not None:
        assert case.source_csv.read_bytes() == case.original_csv
    case.window.undo_link()
    case.window._shared_refresh_timer.stop()
    case.window.refresh_cells()
    np.testing.assert_allclose(geometry(editor.cells[index]), original)
    assert geometry(editor.cells[1 - index]) == neighbor
    assert case.window.selected_objects() == pending
    assert not undo_stack(case)


def test_removal_and_shift_pan_do_not_start_center_translation(workspace):
    case = workspace
    right = pick_family(case)
    original = [geometry(cell) for cell in right.cells]
    with patch.object(case.owner, "_mark_initializer_dirty", wraps=case.owner._mark_initializer_dirty) as dirty:
        for modifier in ("Control", "Meta"):
            case._review_click(right, 1, modifiers=(modifier,))
            assert case.window.selected_objects() == [(0, 0), (1, 0)]
            assert right.editor._dragging_control_point is None
            case._review_click(right, 1)
        pending = case.window.selected_objects()
        case._review_click(right, 1, modifiers=("Shift",))
        assert right.viewer.layers.selection.active is right.image
        assert right.editor._dragging_control_point is None
        assert case.window.selected_objects() == pending
        assert [geometry(cell) for cell in right.cells] == original
        assert not undo_stack(case)
        dirty.assert_not_called()


def test_center_drag_then_division_keeps_changed_geometry_in_saved_csv(workspace):
    case = workspace
    right = pick_family(case)
    before = geometry(right.cells[1])
    layer, world, screen = begin_center(case, right, 1)
    delta = np.asarray((0., 3., 4.))
    moved_world, moved_screen = world + delta * layer.scale, screen + (80., 60.)
    mouse_move_callbacks(layer, case._review_pointer(
        "mouse_move", moved_world, pos=moved_screen, dragging=True))
    # Release before a feedback timer tick: the final sample must still save.
    release_center(case, right, layer, moved_world, moved_screen)
    expected = np.asarray(before)
    expected[:3] += delta[::-1]
    case.window.link_button.click()
    frames = (case.owner._sequence_editable_cells_by_index if case.source == "annotations"
              else case.owner._working_cells_by_index)
    assert {cell.source_parent_id for cell in frames[1]} == {frames[0][0].source_node_id}
    np.testing.assert_allclose(geometry(frames[1][1]), expected, atol=1.e-5)
    assert not case.window.selected_objects()
    if case.original_csv is not None:
        from celluniverse_napari_app.editor.initial_state_tool import result_cells_from_csv_for_sequence
        changed = [cell for cells in case.owner._modified_gallery_cells_by_index().values() for cell in cells]
        case.owner._overwrite_multi_frame_source(changed)
        loaded = result_cells_from_csv_for_sequence(case.source_csv, case.owner.volume_paths,
                                                    case.owner.z_display_scale())
        mother = next(cell for frame, cell in loaded if frame == 0)
        daughters = [cell for frame, cell in loaded if frame == 1]
        assert len(daughters) == 2
        moved = max(daughters, key=lambda cell: cell.x)
        np.testing.assert_allclose(geometry(moved), expected, atol=1.e-5)
        assert {cell.source_parent_id for cell in daughters} == {mother.source_node_id}


@pytest.mark.parametrize("interruption", ("hover", "deactivate", "outside_release"))
def test_lost_center_release_stops_native_mover_and_keeps_last_accepted_position(workspace, interruption):
    from qtpy import QtCore, QtGui, QtWidgets
    case = workspace
    right = pick_family(case)
    editor = right.editor
    pending = case.window.selected_objects()
    layer, world, screen = begin_center(case, right, 1)
    moved_world = world + np.asarray((0., 3., 4.)) * layer.scale
    moved_screen = screen + (80., 60.)
    mouse_move_callbacks(layer, case._review_pointer(
        "mouse_move", moved_world, pos=moved_screen, dragging=True))
    editor._flush_pending_drag_feedback()
    accepted = geometry(editor.selected_cell)
    assert len(undo_stack(case)) == 1
    # The next hover has a deliberately far-away position. A suspended native
    # mover must be stopped before it can consume this non-dragging sample.
    hover = case._review_pointer("mouse_move", moved_world + (0., 10., 10.),
                                pos=moved_screen + (200., 200.), dragging=False)
    if interruption == "deactivate":
        editor.eventFilter(editor, QtCore.QEvent(QtCore.QEvent.ApplicationDeactivate))
    elif interruption == "outside_release":
        outside = QtWidgets.QWidget()
        try:
            release = QtGui.QMouseEvent(QtCore.QEvent.MouseButtonRelease, QtCore.QPointF(100., 100.),
                                       QtCore.Qt.LeftButton, QtCore.Qt.NoButton, QtCore.Qt.NoModifier)
            editor.eventFilter(outside, release)
        finally:
            outside.deleteLater()
    mouse_move_callbacks(layer, hover)
    assert geometry(editor.selected_cell) == accepted
    assert editor._dragging_control_point is None
    assert not layer._mouse_drag_gen
    assert not layer._persisted_mouse_event
    assert layer._drag_start is None
    assert case.window.selected_objects() == pending
    assert len(undo_stack(case)) == 1
    np.testing.assert_allclose(layer.data, editor._selected_control_points()[0], atol=1.e-5)
