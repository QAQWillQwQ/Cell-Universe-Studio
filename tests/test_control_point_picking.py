"""Rendered control positions own selection, including native Points drags."""
from unittest.mock import patch
from types import SimpleNamespace

import test_axis_handle_drag as fixtures  # Configure cache paths before Napari imports.
import numpy as np
import pytest
from napari.utils.interactions import (
    mouse_move_callbacks, mouse_press_callbacks, mouse_release_callbacks,
)
from test_3d_edit_performance import mouse_event


@pytest.fixture
def drag():
    fixtures.AxisHandleDragTests.setUpClass()
    case = fixtures.AxisHandleDragTests()
    case.setUp()
    try:
        yield case
    finally:
        case.tearDown()


def controls(case):
    return case.editor.napari_viewer.layers['selected 3D center and XYZ handles']


def event_for(layer, kind, screen, *, point=0, delta=None):
    position = np.asarray(layer.data[point]) * layer.scale
    if delta is not None:
        position = position + delta
    return mouse_event(type=kind, position=tuple(position), pos=np.asarray(screen),
                       is_dragging=kind == 'mouse_move')


def assert_released(editor, layer):
    assert editor._axis_handle_drag.state is None
    assert editor._dragging_control_point is None
    assert not layer._mouse_drag_gen
    assert not layer._persisted_mouse_event
    assert layer._drag_start is None
    np.testing.assert_allclose(layer.data, editor._selected_control_points()[0], atol=1e-5)


@pytest.mark.parametrize("abnormal", [False, True])
def test_visible_center_overrides_foreground_tip_through_gate_and_native_drag(drag, abnormal):
    e, layer = drag.editor, controls(drag)
    if abnormal:
        e.selected_cell.cell_labels = ["Abnormal Spheroid"]
        colors = layer.face_color.copy()
        colors[0, 3] = 0
        layer.face_color = colors
    projected = drag.screen_points()
    projected[4] = projected[0] + [2., 0.]
    before = drag.state()
    world = np.asarray(layer.data[0]) * layer.scale
    raw_delta = np.asarray([0., 3., 4.])
    screen = projected[0]
    e._install_napari_auto_mouse_gate()
    with patch.object(e._axis_handle_drag, 'project_controls', return_value=projected), \
            patch.object(layer, '_get_value_', return_value=4) as native_pick:
        press = event_for(layer, 'mouse_press', screen)
        assert e._axis_handle_drag.pick(screen) == (True, 0)
        assert e._axis_handle_drag.hit(screen) is None  # Qt leaves center translation to Points.
        assert e._control_point_hit_index(press) == 0
        mouse_press_callbacks(e.napari_viewer, press)
        assert e.napari_viewer.layers.selection.active is layer
        assert layer.selected_data == {0}
        mouse_press_callbacks(layer, press)
        assert layer._get_value_ is native_pick
        native_pick.assert_not_called()
        assert layer.selected_data == {0}
        assert e._dragging_control_point == 0
        assert e._axis_handle_drag.state is None

        moved_world = world + raw_delta * layer.scale
        moved_screen = screen + [20., 15.]
        move = mouse_event(type='mouse_move', position=tuple(moved_world),
                           pos=moved_screen, is_dragging=True)
        mouse_move_callbacks(layer, move)
        e._flush_pending_drag_feedback()
        np.testing.assert_allclose(drag.state()[:3], np.asarray(before[:3]) + raw_delta[::-1], atol=1e-5)
        assert drag.state()[3:] == before[3:]
        release = mouse_event(type='mouse_release', position=tuple(moved_world), pos=moved_screen)
        mouse_release_callbacks(layer, release)
        assert layer._get_value_ is native_pick
        assert_released(e, layer)
        assert drag.state()[3:] == before[3:]


def test_every_visible_axis_tip_keeps_its_own_native_selection(drag):
    e, layer = drag.editor, controls(drag)
    before = drag.state()
    for index in range(1, 7):
        screen = drag.screen_points()[index]
        press = event_for(layer, 'mouse_press', screen, point=index)
        with patch.object(layer, '_get_value_', return_value=0) as native_pick:
            assert e._axis_handle_drag.pick(screen) == (True, index)
            assert e._axis_handle_drag.hit(screen) == index
            assert e._control_point_hit_index(press) == index
            mouse_press_callbacks(layer, press)
            assert layer.selected_data == {index}
            assert e._axis_handle_drag.state['index'] == index
            assert layer._get_value_ is native_pick
            native_pick.assert_not_called()
            mouse_release_callbacks(layer, event_for(layer, 'mouse_release', screen, point=index))
            assert_released(e, layer)
            assert drag.state() == before


def test_projected_miss_never_falls_back_to_a_native_ray_hit(drag):
    e, layer = drag.editor, controls(drag)
    screen = np.asarray([9000., 9000.])
    press = event_for(layer, 'mouse_press', screen)
    with patch.object(layer, '_get_value_', return_value=4) as native_pick:
        assert e._axis_handle_drag.pick(screen) == (True, None)
        assert e._control_point_hit_index(press) is None
        e._napari_auto_mouse_gate(e.napari_viewer, press)
        assert e.napari_viewer.layers.selection.active is e._napari_volume_layer()
        assert e._interaction_mode == 'view'
        native_pick.assert_not_called()


def test_hidden_center_cannot_capture_the_click(drag):
    e, layer = drag.editor, controls(drag)
    e.center_visibility_button.setChecked(False)
    e.toggle_cell_centers()
    projected = np.asarray([[250., 250.], [300., 250.], [200., 250.],
                            [250., 300.], [250., 200.], [300., 300.], [200., 200.]])
    with patch.object(e._axis_handle_drag, 'project_controls', return_value=projected), \
            patch.object(layer, '_get_value_', return_value=0) as native_pick:
        assert e._axis_handle_drag.pick(projected[0]) == (True, None)
        assert e._control_point_hit_index(event_for(layer, 'mouse_press', projected[0])) is None
        assert e._axis_handle_drag.pick(projected[1]) == (True, 1)
        native_pick.assert_not_called()


def test_overlapping_control_tie_prefers_center_but_nearer_tip_still_wins(drag):
    e = drag.editor
    projected = drag.screen_points()
    projected[1] = projected[0] + [4., 0.]
    with patch.object(e._axis_handle_drag, 'project_controls', return_value=projected):
        assert e._axis_handle_drag.pick(projected[0]) == (True, 0)
        assert e._axis_handle_drag.pick(projected[0] + [2., 0.]) == (True, 0)
        assert e._axis_handle_drag.pick(projected[1]) == (True, 1)


def test_projection_unavailable_retains_headless_native_picking(drag):
    e, layer = drag.editor, controls(drag)
    with patch.object(e._axis_handle_drag, 'project_controls', side_effect=RuntimeError('No canvas')), \
            patch.object(layer, '_get_value_', return_value=4) as native_pick:
        press = event_for(layer, 'mouse_press', [250., 250.])
        assert e._axis_handle_drag.pick(press.pos) == (False, None)
        assert e._control_point_hit_index(press) == 4
        native_pick.assert_called_once()


def test_native_press_exception_restores_original_picker(drag):
    e, layer = drag.editor, controls(drag)
    press = event_for(layer, 'mouse_press', drag.screen_points()[0])
    with patch.object(layer, '_get_value_', return_value=4) as native_pick, \
            patch.object(layer, '_set_drag_start', side_effect=RuntimeError('Synthetic native press failure')):
        gesture = e._select_control_point_on_press(layer, press)
        with pytest.raises(RuntimeError, match='Synthetic native press failure'):
            next(gesture)
        assert layer._get_value_ is native_pick
        native_pick.assert_not_called()


def test_control_picks_follow_rendered_zoom_without_native_depth_priority(drag):
    e, layer = drag.editor, controls(drag)
    original = drag.screen_points()
    for zoom in (.25, 1., 8.):
        projected = original[0] + (original - original[0]) * zoom
        e.napari_viewer.camera.zoom = zoom
        with patch.object(e._axis_handle_drag, 'project_controls', return_value=projected), \
                patch.object(layer, '_get_value_', return_value=4) as native_pick:
            for index in range(7):
                assert e._axis_handle_drag.pick(projected[index]) == (True, index)
                assert e._control_point_hit_index(
                    event_for(layer, 'mouse_press', projected[index], point=index)) == index
            native_pick.assert_not_called()


def test_real_vispy_projection_divides_perspective_and_keeps_logical_pixels(drag):
    from vispy.visuals.transforms import MatrixTransform

    e, layer = drag.editor, controls(drag)
    # A real projective Vispy transform. The last column varies w by depth;
    # the output translation is already in logical canvas pixels.
    transform = MatrixTransform(matrix=np.asarray([
        [20., 0., 0., 0.], [0., -30., 0., 0.],
        [1., 2., 1., .01], [100., 200., 0., 1.],
    ]))
    node = SimpleNamespace(get_transform=lambda **kwargs: transform)
    viewer = SimpleNamespace(
        layer_to_visual={layer: SimpleNamespace(node=node)},
        canvas=SimpleNamespace(pixel_scale=2., native=SimpleNamespace(devicePixelRatioF=lambda: 2.)),
    )
    with patch.object(e, '_napari_qt_viewer_widget', return_value=viewer):
        projected = e._axis_handle_drag.project_points(layer, np.asarray([[0., 2., 3.], [100., 2., 3.]]))
    np.testing.assert_allclose(projected, [[160., 140.], [130., 170.]], atol=1e-6)


def test_native_hover_and_press_highlight_only_the_visible_control(drag):
    e, layer = drag.editor, controls(drag)
    projected = drag.screen_points()
    projected[4] = projected[0] + [2., 0.]
    geometry = drag.state()
    points = layer.data.copy()
    layer.selected_data = set()
    layer._value = 4
    layer._set_highlight(force=True)
    with patch.object(e._axis_handle_drag, 'project_controls', return_value=projected), \
            patch.object(layer, '_get_value_', return_value=4) as native_pick:
        hover = mouse_event(type='mouse_move', position=tuple(layer.data[0] * layer.scale),
                            pos=projected[0], is_dragging=False)
        mouse_move_callbacks(layer, hover)
        assert layer._value == 0
        assert list(layer._highlight_index) == [0]
        assert layer.selected_data == set()

        mouse_press_callbacks(layer, event_for(layer, 'mouse_press', projected[0]))
        assert layer.selected_data == {0}
        assert layer._value == 0
        assert list(layer._highlight_index) == [0]
        assert layer._get_value_ is native_pick
        native_pick.assert_not_called()
        mouse_release_callbacks(layer, event_for(layer, 'mouse_release', projected[0]))
        assert_released(e, layer)

        empty = mouse_event(type='mouse_move', position=tuple(layer.data[0] * layer.scale),
                            pos=np.asarray([9000., 9000.]), is_dragging=False)
        mouse_move_callbacks(layer, empty)
        assert layer._value is None
        assert layer.selected_data == {0}  # Moving away clears hover, not the selected cell.
        assert list(layer._highlight_index) == [0]
        layer.selected_data = set()
        mouse_move_callbacks(layer, empty)
        assert list(layer._highlight_index) == []
        assert layer._get_value_ is native_pick
        assert drag.state() == geometry
        np.testing.assert_array_equal(layer.data, points)

