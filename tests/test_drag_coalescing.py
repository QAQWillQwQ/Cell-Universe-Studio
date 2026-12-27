"""Pointer bursts keep the last geometry without uploading every intermediate mesh."""
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
from qtpy.QtTest import QTest

import test_axis_handle_drag as fixtures


@pytest.fixture
def drag():
    fixtures.AxisHandleDragTests.setUpClass()
    case = fixtures.AxisHandleDragTests()
    case.setUp()
    try:
        yield case
    finally:
        case.tearDown()


def wait_for_feedback(editor):
    QTest.qWait(editor._rotation_drag_refresh_timer.interval() * 2 + 20)


def saved_buffers(editor):
    result = {}
    for layer in editor.napari_viewer.layers:
        if layer.name in ('selected ellipsoid rings', 'selected XYZ axes',
                          'selected 3D center and XYZ handles'):
            continue
        arrays = layer.data if isinstance(layer.data, tuple) else (layer.data,)
        result[layer.name] = (layer, tuple((array, np.array(array, copy=True)) for array in arrays))
    return result


def assert_buffers_untouched(editor, before):
    for name, (layer, arrays) in before.items():
        assert editor.napari_viewer.layers[name] is layer
        current = layer.data if isinstance(layer.data, tuple) else (layer.data,)
        for now, (original, values) in zip(current, arrays):
            assert now is original, name
            np.testing.assert_array_equal(now, values, err_msg=name)


def test_geometry_edits_leave_unrelated_markers_alone_and_follow_a_moved_marker(drag):
    e = drag.editor
    marked = deepcopy(e.cells[0])
    marked.name, marked.x, marked.cell_labels = "Other", 94., ("Abnormal Spheroid",)
    e.cells.append(marked)
    e._sync_napari_cells()
    buffers = saved_buffers(e)
    layer = e.napari_viewer.layers['selected 3D center and XYZ handles']
    with patch.object(e, '_sync_center_point_layer', wraps=e._sync_center_point_layer) as centers, \
            patch('celluniverse_napari_app.editor.initial_state_tool.sync_abnormal_markers') as markers:
        e.scale_selected(.5)
        e.nudge_selected(dx=1.)
        e.a_spin.setValue(e.selected_cell.a + 1)
        assert e.selected_cell.a == pytest.approx(13.5)
        np.testing.assert_allclose(layer.data, e._selected_control_points()[0], atol=1e-5)
        centers.assert_not_called()
        markers.assert_not_called()
    assert_buffers_untouched(e, buffers)
    e._select_existing_cell(1)
    e.nudge_selected(dx=1.)
    np.testing.assert_allclose(e.napari_viewer.layers["Abnormal spheroid markers"].data,
                               [[marked.z, marked.y, 95.]])


def test_drag_trace_separates_input_burst_from_refresh_and_release(drag):
    e = drag.editor
    with patch('celluniverse_napari_app.runtime.performance_diagnostics.record_event') as log:
        start, axis, _ = drag.begin()
        for distance in range(14, 22):
            e._axis_handle_drag.update(start + axis * distance)
        e._axis_handle_drag.finish()
    traces = [call.kwargs for call in log.call_args_list if call.args[0] == 'edit_gesture']
    assert len(traces) == 1
    trace = traces[0]
    assert trace['stage'] == 'axis_resize' and trace['final']
    assert trace['samples'] == 8 and trace['feedback_count'] == 1
    assert trace['max_wait_ms'] >= 0 and trace['p95_ms'] > 0
    assert set(trace['stage_max_ms']) >= {'axis_drag_update', 'axis_drag_release',
                                          '_flush_initializer_recovery_draft',
                                          '_sync_selected_ring_layer', '_sync_selected_axis_layer'}
    assert e._edit_timing is None


@pytest.mark.parametrize('mode', ['resize', 'rotate'])
def test_pointer_burst_renders_latest_geometry_once_and_keeps_scene_buffers(drag, mode):
    e = drag.editor
    background = deepcopy(e.cells[0])
    background.name, background.x = 'Background', 95.
    e.cells.append(background)
    e._sync_napari_cells()
    start, axis, sideways = drag.begin()
    direction = axis if mode == 'resize' else sideways
    buffers = saved_buffers(e)
    controls = e.napari_viewer.layers['selected 3D center and XYZ handles']
    old_controls = controls.data.copy()
    rings = e.napari_viewer.layers['selected ellipsoid rings']
    old_vertices = rings.data[0]
    with patch.object(e, '_refresh_cell_rotation_drag', wraps=e._refresh_cell_rotation_drag) as refresh:
        for distance in np.linspace(8., 30., 80):
            e._axis_handle_drag.update(start + direction * distance)
        latest = drag.state()
        refresh.assert_not_called()
        assert e._rotation_drag_refresh_timer.isActive()
        np.testing.assert_array_equal(controls.data, old_controls)
        assert rings.data[0] is old_vertices
        wait_for_feedback(e)
        refresh.assert_called_once_with(finalize=False)
        assert drag.state() == latest
        np.testing.assert_allclose(controls.data, e._selected_control_points()[0], atol=1e-5)
        assert rings.data[0] is not old_vertices
        assert_buffers_untouched(e, buffers)
        e._axis_handle_drag.finish()
        assert refresh.call_count == 2
        assert refresh.call_args.kwargs == {'finalize': True}
        wait_for_feedback(e)
        assert refresh.call_count == 2
        assert_buffers_untouched(e, buffers)


@pytest.mark.parametrize('mode', ['resize', 'rotate'])
def test_release_before_timer_commits_last_pointer_without_a_late_refresh(drag, mode):
    e = drag.editor
    start, axis, sideways = drag.begin()
    direction = axis if mode == 'resize' else sideways
    with patch.object(e, '_refresh_cell_rotation_drag', wraps=e._refresh_cell_rotation_drag) as refresh:
        e._axis_handle_drag.update(start + direction * 25.)
        expected = drag.state()
        refresh.assert_not_called()
        e._axis_handle_drag.finish()
        refresh.assert_called_once_with(finalize=True)
        assert drag.state() == expected
        assert e._axis_handle_drag.state is None
        assert not e._rotation_drag_refresh_timer.isActive()
        assert not e._rotation_drag_refresh_pending
        wait_for_feedback(e)
        assert refresh.call_count == 1
        controls = e.napari_viewer.layers['selected 3D center and XYZ handles']
        np.testing.assert_allclose(controls.data, e._selected_control_points()[0], atol=1e-5)


def test_cancel_before_timer_restores_original_and_cannot_publish_stale_shape(drag):
    e = drag.editor
    original = drag.state()
    start, _axis, sideways = drag.begin()
    with patch.object(e, '_refresh_cell_rotation_drag', wraps=e._refresh_cell_rotation_drag) as refresh:
        e._axis_handle_drag.update(start + sideways * 25.)
        assert drag.state() != original
        e._axis_handle_drag.finish(cancel=True)
        refresh.assert_called_once_with(finalize=True)
        assert drag.state() == original
        assert not e._working_undo_stack
        wait_for_feedback(e)
        assert drag.state() == original
        assert refresh.call_count == 1
        controls = e.napari_viewer.layers['selected 3D center and XYZ handles']
        np.testing.assert_allclose(controls.data, e._selected_control_points()[0], atol=1e-5)


def test_center_translation_keeps_shell_axes_and_controls_together_at_deferred_tick(drag):
    e = drag.editor
    background = deepcopy(e.cells[0])
    background.name, background.x = 'Background', 95.
    e.cells.append(background)
    e._sync_napari_cells()
    buffers = saved_buffers(e)
    controls = e.napari_viewer.layers['selected 3D center and XYZ handles']
    original_controls = controls.data.copy()
    original = drag.state()
    visuals = {name: e.napari_viewer.layers[name].data[0].copy()
               for name in ('selected ellipsoid rings', 'selected XYZ axes')}
    delta = np.asarray([1.25, 2.5, 4.])  # Raw ZYX, with anisotropic physical scale.
    e._start_control_drag(0)
    with patch.object(e, '_sync_live_control_drag', wraps=e._sync_live_control_drag) as refresh:
        for fraction in np.linspace(.05, 1., 20):
            moved = original_controls.copy()
            moved[0] += delta * fraction
            controls.data = moved  # Native Points moves the center before our callback.
            e._queue_live_control_drag(0)
        refresh.assert_not_called()
        assert drag.state() == original
        for name, vertices in visuals.items():
            np.testing.assert_array_equal(e.napari_viewer.layers[name].data[0], vertices)

        QTest.qWait(e._drag_feedback_timer.interval() * 2 + 20)
        refresh.assert_called_once_with(0)
        expected_center = np.asarray(original[:3]) + delta[::-1]
        np.testing.assert_allclose(drag.state()[:3], expected_center, atol=1e-5)
        assert drag.state()[3:] == original[3:]
        np.testing.assert_allclose(controls.data, original_controls + delta, atol=1e-5)
        for name, vertices in visuals.items():
            np.testing.assert_allclose(e.napari_viewer.layers[name].data[0],
                                       vertices + delta, atol=2e-5, err_msg=name)
        assert_buffers_untouched(e, buffers)

        latest = drag.state()
        e._sync_live_control_drag(0, finalize=True)
        assert drag.state() == latest
        assert refresh.call_count == 2
        assert not e._drag_feedback_timer.isActive()
        QTest.qWait(e._drag_feedback_timer.interval() * 2 + 20)
        assert refresh.call_count == 2
        assert drag.state() == latest
        assert_buffers_untouched(e, buffers)
