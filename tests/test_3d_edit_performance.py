from __future__ import annotations

import inspect
import math
import os
import unittest
from unittest.mock import patch
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.core.geometry import _ring_samples, make_cell_rings
from celluniverse_napari_app.editor.initial_state_tool import (
    DENSE_SCENE_SHELL_BUDGET,
    InitialStateBuilder,
    ManualCell,
    NAPARI_CLIPBOARD_IMAGE_ACTION_ID,
)

try:
    from napari.components import ViewerModel
    from napari.utils._proxies import ReadOnlyWrapper
    from napari.utils.interactions import mouse_move_callbacks, mouse_press_callbacks, mouse_release_callbacks
except Exception:  # pragma: no cover - makes the suite report a clean skip outside the app runtime
    ViewerModel = None


@dataclass
class MouseEvent:
    type: str
    is_dragging: bool = False
    button: int | None = 1
    modifiers: list[str] = field(default_factory=list)
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    view_direction: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    up_direction: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0])
    dims_displayed: list[int] = field(default_factory=lambda: [0, 1, 2])


def mouse_event(**kwargs):
    return ReadOnlyWrapper(MouseEvent(**kwargs), exceptions=("handled",))


def make_cell(index: int) -> ManualCell:
    return ManualCell(
        name=f"M{index:04d}",
        frame=0,
        category="mature",
        x=float(8 + index % 16),
        y=float(8 + (index // 16) % 16),
        z=float(4 + (index // 256) % 8),
        a=4.0,
        b=3.0,
        c=2.0,
    )


class GeometryPerformanceTests(unittest.TestCase):
    def test_ring_samples_are_cached_and_gpu_friendly(self) -> None:
        cell = make_cell(0)
        first_samples = _ring_samples(16, 1)
        second_samples = _ring_samples(16, 1)
        self.assertIs(first_samples, second_samples)
        rings = make_cell_rings(cell, segments=16, rings_per_axis=1)
        self.assertEqual(len(rings), 3)
        self.assertTrue(all(ring.dtype == np.float32 for ring in rings))

    def test_anisotropic_display_rotation_preserves_the_complete_physical_outline(self) -> None:
        cell = make_cell(0)
        scale_zyx = np.asarray([7.0, 1.0, 1.0])
        center_zyx = np.asarray([cell.z, cell.y, cell.x])
        before = make_cell_rings(
            cell,
            segments=24,
            rings_per_axis=2,
            layer_scale_zyx=tuple(scale_zyx),
        )

        cell.theta_x = 0.63
        cell.theta_y = -0.91
        cell.theta_z = 0.37
        after = make_cell_rings(
            cell,
            segments=24,
            rings_per_axis=2,
            layer_scale_zyx=tuple(scale_zyx),
        )

        for outline_before, outline_after in zip(before, after):
            physical_before = (np.asarray(outline_before) - center_zyx) * scale_zyx
            physical_after = (np.asarray(outline_after) - center_zyx) * scale_zyx
            distances_before = np.linalg.norm(
                physical_before[:, None, :] - physical_before[None, :, :],
                axis=2,
            )
            distances_after = np.linalg.norm(
                physical_after[:, None, :] - physical_after[None, :, :],
                axis=2,
            )
            np.testing.assert_allclose(distances_after, distances_before, rtol=2e-5, atol=2e-5)


@unittest.skipIf(ViewerModel is None, "Napari runtime is not available")
class EditLayerPerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_editor(self, cell_count: int) -> InitialStateBuilder:
        editor = InitialStateBuilder()
        # Individual interaction tests deliberately create real manual edits.
        # Cleanup must not open the production unsaved-changes confirmation.
        editor._close_approved = True
        editor.volume = np.zeros((16, 32, 32), dtype=np.uint8)
        editor.volume_path = Path("/tmp/cell_genesis_performance_test.tif")
        editor.cells = [make_cell(index) for index in range(cell_count)]
        editor.selected_index = cell_count // 2
        editor._interaction_mode = "edit"
        editor.napari_viewer = ViewerModel(ndisplay=3)
        editor._sync_napari_volume(force=False)
        editor._sync_napari_cells()
        return editor

    def test_changed_contour_publishes_once_without_repeating_style_events(self):
        from unittest.mock import Mock
        editor = self.make_editor(2)
        paths = [np.asarray([[0., 0., 0.], [0., 1., 0.]], dtype=np.float32)]
        name = "publication test contour"
        colors = [(0., 1., 1., 1.)]
        try:
            editor._replace_contour_layer(name, paths, colors, (1., 1., 1.), opacity=.7)
            layer = editor.napari_viewer.layers[name]
            before = layer.data[0].copy()
            published, style = Mock(), Mock()
            layer.events.set_data.connect(published)
            for event in (layer.events.opacity, layer.events.visible, layer.events.blending):
                event.connect(style)
            editor._replace_contour_layer(name, [paths[0] + 1], colors, (1., 1., 1.), opacity=.7)
            self.assertIs(editor.napari_viewer.layers[name], layer)
            np.testing.assert_allclose(layer.data[0], before + 1, atol=1e-6)
            self.assertEqual(published.call_count, 1)
            style.assert_not_called()
            layer.visible = False
            editor._replace_contour_layer(name, [paths[0] + 1], colors, (1., 1., 1.), opacity=.4)
            self.assertTrue(layer.visible)
            self.assertAlmostEqual(layer.opacity, .4)
        finally:
            editor.close()

    def test_static_layers_exclude_selected_cell_at_1000_cells(self) -> None:
        editor = self.make_editor(1000)
        try:
            self.assertNotIn(editor.selected_index, editor._center_layer_cell_indices)
            self.assertNotIn(editor.selected_cell.name, editor._manual_ring_cell_ids)
            self.assertEqual(len(editor._center_layer_cell_indices), 999)
            self.assertEqual(len(editor._manual_ring_cell_ids), 999 * 3)
        finally:
            editor.close()

    def test_selection_change_rebuilds_only_affected_background_chunk(self) -> None:
        editor = self.make_editor(1000)
        try:
            # Surface geometry and colors are published in one blocked event
            # transaction; compare actual vertex buffers, not Shapes data events.
            before = {name: editor.napari_viewer.layers[name].data[0]
                      for name in editor._background_ring_layer_names()}
            editor._select_existing_cell(editor.selected_index + 1)
            changed_layers = [name for name, data in before.items()
                              if editor.napari_viewer.layers[name].data[0] is not data]
            self.assertEqual(len(changed_layers), 1)

            before = {name: editor.napari_viewer.layers[name].data[0]
                      for name in editor._background_ring_layer_names()}
            editor._select_existing_cell(editor.selected_index + 100)
            changed_layers = [name for name, data in before.items()
                              if editor.napari_viewer.layers[name].data[0] is not data]
            self.assertEqual(len(changed_layers), 2)

            layer_names = [layer.name for layer in editor.napari_viewer.layers]
            highest_background = max(layer_names.index(name) for name in editor._background_ring_layer_names())
            self.assertLess(highest_background, layer_names.index("selected ellipsoid rings"))
            self.assertLess(layer_names.index("selected XYZ axes"), layer_names.index("manual cell centers"))
            self.assertLess(
                layer_names.index("manual cell centers"),
                layer_names.index("selected 3D center and XYZ handles"),
            )
        finally:
            editor.close()

    def test_first_pick_reuses_background_contours_and_repeated_refresh_uploads_nothing(self):
        from celluniverse_napari_app.core import contour_tubes
        editor = self.make_editor(24)
        try:
            editor.clear_cell_selection()
            editor.set_interaction_mode("view")
            # All shells are already visible. A pick only needs its three
            # small XYZ axes; background and selected rings have known sections.
            with patch.object(contour_tubes, "_frames", wraps=contour_tubes._frames) as frames:
                editor._select_cell_from_center_point(0)
            self.assertLessEqual(frames.call_count, 3)
            controls = editor.napari_viewer.layers["selected 3D center and XYZ handles"]
            self.assertEqual(len(controls.data), 7)
            surfaces = [layer for layer in editor.napari_viewer.layers
                        if hasattr(layer, "_studio_contour_geometry")]
            vertices = [layer.data[0] for layer in surfaces]
            writes = []
            for layer in surfaces:
                layer.events.data.connect(lambda event: writes.append(event))
            editor.update_napari_edit_layers()
            editor.set_interaction_mode("view")
            self.assertFalse(writes)
            for layer, original in zip(surfaces, vertices):
                self.assertIs(layer.data[0], original)

            # Actual shape edits must still update the same live selected layer.
            selected = editor.napari_viewer.layers["selected ellipsoid rings"]
            old_vertices = selected.data[0].copy()
            editor.selected_cell.a += 1
            editor._sync_selected_ring_layer(editor._layer_scale())
            self.assertFalse(np.array_equal(selected.data[0], old_vertices))
            self.assertIs(editor.napari_viewer.layers["selected ellipsoid rings"], selected)
        finally:
            editor.close()

    def test_chunk_opacity_and_visibility_do_not_leave_stale_layers(self) -> None:
        editor = self.make_editor(300)
        try:
            self.assertEqual(len(editor._background_ring_layer_names()), 5)
            writes = {"background": 0}
            for layer_name in editor._background_ring_layer_names():
                editor.napari_viewer.layers[layer_name].events.data.connect(
                    lambda event: writes.__setitem__("background", writes["background"] + 1)
                )
            editor.ellipsoid_opacity.setValue(0.4)
            self.assertEqual(writes["background"], 0)
            for layer_name in editor._background_ring_layer_names():
                self.assertAlmostEqual(editor.napari_viewer.layers[layer_name].opacity, 0.4)

            editor.ellipsoid_visibility_button.setChecked(False)
            editor.toggle_ellipsoid_shells()
            hidden_layer_names = editor._background_ring_layer_names()
            self.assertEqual(len(hidden_layer_names), 5)
            self.assertTrue(all(not editor.napari_viewer.layers[name].visible for name in hidden_layer_names))
            editor.ellipsoid_visibility_button.setChecked(True)
            editor.toggle_ellipsoid_shells()
            self.assertEqual(len(editor._background_ring_layer_names()), 5)
            self.assertTrue(
                all(editor.napari_viewer.layers[name].visible for name in editor._background_ring_layer_names())
            )
            self.assertEqual(writes["background"], 0)
            for _ in range(3):
                editor.toggle_overlay_comparison()
            self.assertEqual(writes["background"], 0)
        finally:
            editor.close()

    def test_hiding_shells_removes_editable_control_anchors(self) -> None:
        editor = self.make_editor(10)
        try:
            layer_name = "selected 3D center and XYZ handles"
            self.assertIn(layer_name, editor.napari_viewer.layers)

            editor.selected_shell_when_hidden_button.setChecked(False)
            editor.ellipsoid_visibility_button.setChecked(False)
            editor.toggle_ellipsoid_shells()

            self.assertFalse(editor.napari_viewer.layers[layer_name].visible)
            self.assertFalse(editor.napari_viewer.layers[layer_name].editable)
            self.assertEqual(len(editor.napari_viewer.layers[layer_name].data), 0)
            self.assertEqual(editor._selected_control_points(), ([], [], []))
            self.assertFalse(editor._drag_update_enabled)
            self.assertIsNone(editor._dragging_control_point)
            centers = editor.napari_viewer.layers["manual cell centers"]
            self.assertEqual(len(centers.data), len(editor.cells))
            self.assertTrue(centers.visible)

            editor.center_visibility_button.setChecked(False)
            editor.toggle_cell_centers()
            self.assertFalse(centers.visible)
            editor.center_visibility_button.setChecked(True)
            editor.toggle_cell_centers()
            self.assertTrue(centers.visible)
            self.assertEqual(len(centers.data), len(editor.cells))

            # Later UI refreshes and edit mode switches must not recreate a
            # hidden shell's anchors or make them draggable again.
            editor.update_napari_edit_layers()
            editor.set_interaction_mode("edit")
            self.assertFalse(editor.napari_viewer.layers[layer_name].visible)
            self.assertEqual(len(editor.napari_viewer.layers[layer_name].data), 0)

            editor.ellipsoid_visibility_button.setChecked(True)
            editor.toggle_ellipsoid_shells()
            self.assertIn(layer_name, editor.napari_viewer.layers)
        finally:
            editor.close()

    def test_dense_scene_uses_local_shell_lod_but_keeps_all_centers(self) -> None:
        editor = self.make_editor(2000)
        try:
            self.assertEqual(len(editor._background_ring_subset_indices), DENSE_SCENE_SHELL_BUDGET)
            self.assertIn(editor.selected_index, editor._background_ring_subset_indices)
            self.assertEqual(len(editor._manual_ring_cell_ids), (DENSE_SCENE_SHELL_BUDGET - 1) * 3)
            self.assertEqual(len(editor._center_layer_cell_indices), 1999)
            self.assertEqual(len(editor._background_ring_layer_names()), 4)

            layer_names = tuple(editor._background_ring_layer_names())
            editor.ellipsoid_visibility_button.setChecked(False)
            editor.toggle_ellipsoid_shells()
            self.assertEqual(tuple(editor._background_ring_layer_names()), layer_names)
            self.assertTrue(all(not editor.napari_viewer.layers[name].visible for name in layer_names))
        finally:
            editor.close()

    def test_live_drag_never_writes_static_layers(self) -> None:
        editor = self.make_editor(300)
        try:
            viewer = editor.napari_viewer
            control = viewer.layers["selected 3D center and XYZ handles"]
            centers = viewer.layers["manual cell centers"]
            writes = {"background": 0, "centers": 0}
            for layer_name in editor._background_ring_layer_names():
                viewer.layers[layer_name].events.data.connect(
                    lambda event: writes.__setitem__("background", writes["background"] + 1)
                )
            centers.events.data.connect(lambda event: writes.__setitem__("centers", writes["centers"] + 1))

            start_x = editor.selected_cell.x
            start_radii = (editor.selected_cell.a, editor.selected_cell.b, editor.selected_cell.c)
            editor._start_control_drag(0)
            for offset in range(1, 11):
                moved = np.asarray(control.data, dtype=np.float32).copy()
                moved[0, 2] += 0.1 * offset
                control.data = moved  # simulate Napari's native Points mover
                editor._sync_live_control_drag(0)

            editor._sync_live_control_drag(0, finalize=True)
            self.assertEqual(writes, {"background": 0, "centers": 0})
            self.assertIsNone(editor._dragging_control_point)
            self.assertFalse(editor._drag_feedback_timer.isActive())
            self.assertFalse(editor._background_ring_refresh_timer.isActive())
            self.assertGreater(editor.selected_cell.x, start_x)
            self.assertEqual((editor.selected_cell.a, editor.selected_cell.b, editor.selected_cell.c), start_radii)
        finally:
            editor.close()

    def test_axis_handle_changes_only_its_radius(self) -> None:
        editor = self.make_editor(10)
        try:
            control = editor.napari_viewer.layers["selected 3D center and XYZ handles"]
            before = (editor.selected_cell.a, editor.selected_cell.b, editor.selected_cell.c)
            moved = np.asarray(control.data, dtype=np.float32).copy()
            moved[2, 2] += 2.0
            editor._start_control_drag(2)
            control.data = moved
            editor._sync_live_control_drag(2, finalize=True)
            after = (editor.selected_cell.a, editor.selected_cell.b, editor.selected_cell.c)
            self.assertGreater(after[0], before[0])
            self.assertEqual(after[1:], before[1:])
        finally:
            editor.close()

    def test_native_points_drag_runs_before_custom_generator(self) -> None:
        editor = self.make_editor(10)
        try:
            layer = editor.napari_viewer.layers["selected 3D center and XYZ handles"]
            for mode in ("view", "edit", "view", "edit"):
                editor.set_interaction_mode(mode)
                callbacks = list(layer.mouse_drag_callbacks)
                custom_indices = [
                    index
                    for index, callback in enumerate(callbacks)
                    if getattr(callback, "__self__", None) is editor
                    and getattr(callback, "__func__", None) is InitialStateBuilder._on_control_layer_drag
                ]
                self.assertEqual(len(custom_indices), 1)
                self.assertEqual(custom_indices[0], len(callbacks) - 1)
                if mode == "edit":
                    native_index = next(
                        index for index, callback in enumerate(callbacks)
                        if callback == editor._select_control_point_on_press
                    )
                    self.assertLess(native_index, custom_indices[0])
            self.assertTrue(inspect.isgeneratorfunction(InitialStateBuilder._on_control_layer_drag))
        finally:
            editor.close()

    def test_real_napari_press_move_release_finishes_drag(self) -> None:
        editor = self.make_editor(10)
        try:
            layer = editor.napari_viewer.layers["selected 3D center and XYZ handles"]
            position = tuple(float(value) for value in layer.data[0])
            centers = editor.napari_viewer.layers["manual cell centers"]
            writes = {"background": 0, "centers": 0}
            for layer_name in editor._background_ring_layer_names():
                editor.napari_viewer.layers[layer_name].events.data.connect(
                    lambda event: writes.__setitem__("background", writes["background"] + 1)
                )
            centers.events.data.connect(lambda event: writes.__setitem__("centers", writes["centers"] + 1))

            mouse_press_callbacks(layer, mouse_event(type="mouse_press", position=position))
            self.assertIsNotNone(editor._dragging_control_point)
            mouse_move_callbacks(
                layer,
                mouse_event(type="mouse_move", position=position, is_dragging=True),
            )
            editor._flush_pending_drag_feedback()
            mouse_release_callbacks(layer, mouse_event(type="mouse_release", position=position))

            self.assertIsNone(editor._dragging_control_point)
            self.assertFalse(editor._drag_feedback_timer.isActive())
            self.assertEqual(writes, {"background": 0, "centers": 0})
        finally:
            editor.close()

    def test_empty_3d_drag_returns_to_volume_without_selection_box(self) -> None:
        editor = self.make_editor(10)
        try:
            viewer = editor.napari_viewer
            editor._install_napari_auto_mouse_gate()
            control = viewer.layers["selected 3D center and XYZ handles"]
            control._is_selecting = True
            control._drag_start = np.asarray([1.0, 1.0, 1.0])
            control._drag_box = np.asarray([[1.0, 1.0], [2.0, 2.0]])
            empty_position = (1000.0, 1000.0, 1000.0)
            press = mouse_event(type="mouse_press", position=empty_position)
            panned_center = np.asarray((999.0, 998.0, 997.0))
            viewer.camera.center = panned_center

            mouse_press_callbacks(viewer, press)

            active = viewer.layers.selection.active
            np.testing.assert_allclose(viewer.camera.center, panned_center)
            self.assertIs(active, editor._napari_volume_layer())
            self.assertEqual(editor._interaction_mode, "view")
            self.assertEqual(getattr(control.mode, "value", control.mode), "pan_zoom")
            self.assertFalse(control._is_selecting)
            self.assertIsNone(control._drag_start)
            self.assertIsNone(control._drag_box)

            mouse_press_callbacks(active, press)
            mouse_move_callbacks(
                active,
                mouse_event(type="mouse_move", position=empty_position, is_dragging=True),
            )
            mouse_release_callbacks(active, mouse_event(type="mouse_release", position=empty_position))
            np.testing.assert_allclose(viewer.camera.center, panned_center)
            self.assertFalse(control._is_selecting)
            self.assertIsNone(control._drag_box)
        finally:
            editor.close()

    def test_secondary_mouse_drag_also_returns_camera_ownership(self) -> None:
        editor = self.make_editor(10)
        try:
            viewer = editor.napari_viewer
            editor._install_napari_auto_mouse_gate()
            control = viewer.layers["selected 3D center and XYZ handles"]

            mouse_press_callbacks(
                viewer,
                mouse_event(
                    type="mouse_press",
                    button=2,
                    position=(1000.0, 1000.0, 1000.0),
                ),
            )

            self.assertIs(viewer.layers.selection.active, editor._napari_volume_layer())
            self.assertEqual(editor._interaction_mode, "view")
            self.assertEqual(getattr(control.mode, "value", control.mode), "pan_zoom")
        finally:
            editor.close()

    def test_empty_press_repairs_a_stale_active_points_layer(self) -> None:
        editor = self.make_editor(10)
        try:
            viewer = editor.napari_viewer
            editor._install_napari_auto_mouse_gate()
            control = viewer.layers["selected 3D center and XYZ handles"]
            editor.set_interaction_mode("view")
            control.mode = "select"
            viewer.layers.selection.active = control
            self.assertEqual(editor._interaction_mode, "view")

            mouse_press_callbacks(
                viewer,
                mouse_event(
                    type="mouse_press",
                    position=(1000.0, 1000.0, 1000.0),
                ),
            )

            self.assertIs(viewer.layers.selection.active, editor._napari_volume_layer())
            self.assertEqual(getattr(control.mode, "value", control.mode), "pan_zoom")
            self.assertFalse(control._is_selecting)
            self.assertIsNone(control._drag_box)
        finally:
            editor.close()

    def test_camera_button_forces_volume_rotation_and_clears_selection_box(self) -> None:
        editor = self.make_editor(10)
        try:
            viewer = editor.napari_viewer
            control = viewer.layers["selected 3D center and XYZ handles"]
            centers = viewer.layers["manual cell centers"]
            control._is_selecting = True
            control._drag_start = np.asarray([1.0, 1.0, 1.0])
            control._drag_box = np.asarray([[1.0, 1.0], [2.0, 2.0]])

            editor.workspace_camera_button.click()

            self.assertEqual(editor._interaction_mode, "view")
            self.assertTrue(editor._camera_rotation_forced)
            self.assertTrue(editor.workspace_camera_button.isChecked())
            self.assertIs(viewer.layers.selection.active, editor._napari_volume_layer())
            self.assertEqual(getattr(control.mode, "value", control.mode), "pan_zoom")
            self.assertEqual(getattr(centers.mode, "value", centers.mode), "pan_zoom")
            self.assertFalse(control._is_selecting)
            self.assertIsNone(control._drag_start)
            self.assertIsNone(control._drag_box)
        finally:
            editor.close()

    def test_forced_camera_mode_allows_explicit_handle_picks(self) -> None:
        editor = self.make_editor(10)
        try:
            viewer = editor.napari_viewer
            editor._install_napari_auto_mouse_gate()
            control = viewer.layers["selected 3D center and XYZ handles"]
            world_position = tuple(
                np.asarray(control.data[1], dtype=float) * np.asarray(control.scale, dtype=float)
            )

            editor.workspace_camera_button.click()
            mouse_press_callbacks(
                viewer,
                mouse_event(type="mouse_press", position=world_position),
            )

            self.assertFalse(editor._camera_rotation_forced)
            self.assertEqual(editor._interaction_mode, "edit")
            self.assertIs(viewer.layers.selection.active, control)
            self.assertEqual(getattr(control.mode, "value", control.mode), "select")
            self.assertIsNone(editor._dragging_control_point)
            self.assertFalse(control._is_selecting)
            self.assertIsNone(control._drag_box)
        finally:
            editor.close()

    def test_rotation_mode_rotates_selected_cell_without_moving_camera(self) -> None:
        editor = self.make_editor(10)
        try:
            viewer = editor.napari_viewer
            editor._install_napari_auto_mouse_gate()
            cell = editor.selected_cell
            original_center = (cell.x, cell.y, cell.z)
            original_radii = (cell.a, cell.b, cell.c)
            original_camera_center = np.asarray(viewer.camera.center, dtype=float).copy()
            ring_layer = viewer.layers["selected ellipsoid rings"]
            ring_scale = np.asarray(ring_layer.scale, dtype=float)
            original_rings = [np.asarray(path).copy() for path in ring_layer._studio_contour_paths]

            self.assertTrue(editor.toggle_cell_rotation_mode())
            self.assertTrue(editor._cell_rotation_mode)
            self.assertFalse(editor.rotation_mode_feedback.isHidden())

            mouse_press_callbacks(
                viewer,
                mouse_event(type="mouse_press", pos=np.asarray([20.0, 20.0])),
            )
            self.assertTrue(editor.rotation_mode_feedback.isHidden())
            mouse_move_callbacks(
                viewer,
                mouse_event(type="mouse_move", pos=np.asarray([120.0, 65.0]), is_dragging=True),
            )
            mouse_release_callbacks(
                viewer,
                mouse_event(type="mouse_release", pos=np.asarray([120.0, 65.0])),
            )

            self.assertTrue(any(abs(value) > 1e-4 for value in (cell.theta_x, cell.theta_y, cell.theta_z)))
            self.assertEqual((cell.x, cell.y, cell.z), original_center)
            self.assertEqual((cell.a, cell.b, cell.c), original_radii)
            np.testing.assert_allclose(viewer.camera.center, original_camera_center)
            changed_rings = viewer.layers["selected ellipsoid rings"]._studio_contour_paths
            self.assertTrue(any(not np.allclose(before, after) for before, after in zip(original_rings, changed_rings)))
            for before, after in zip(original_rings, changed_rings):
                physical_before = np.asarray(before) * ring_scale
                physical_after = np.asarray(after) * ring_scale
                distances_before = np.linalg.norm(
                    physical_before[:, None, :] - physical_before[None, :, :],
                    axis=2,
                )
                distances_after = np.linalg.norm(
                    physical_after[:, None, :] - physical_after[None, :, :],
                    axis=2,
                )
                np.testing.assert_allclose(
                    distances_after,
                    distances_before,
                    rtol=2e-5,
                    atol=2e-5,
                )
            self.assertFalse(editor._cell_rotation_drag_active)

            self.assertFalse(editor.toggle_cell_rotation_mode())
            self.assertFalse(editor._cell_rotation_mode)
            self.assertEqual(editor.rotation_mode_feedback.text(), "Rotation Mode Off")
        finally:
            editor.close()

    def test_rotation_mode_uses_the_embedded_canvas_drag_path(self) -> None:
        editor = self.make_editor(10)
        try:
            viewer = editor.napari_viewer
            cell = editor.selected_cell
            original_center = (cell.x, cell.y, cell.z)
            original_radii = (cell.a, cell.b, cell.c)
            original_camera_center = np.asarray(viewer.camera.center, dtype=float).copy()
            canvas = QtWidgets.QWidget()
            editor._napari_rotation_canvas = canvas
            editor._napari_rotation_canvas_bound = True
            self.assertTrue(editor.toggle_cell_rotation_mode())

            press = QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonPress,
                QtCore.QPointF(20.0, 20.0),
                QtCore.Qt.LeftButton,
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoModifier,
            )
            move = QtGui.QMouseEvent(
                QtCore.QEvent.MouseMove,
                QtCore.QPointF(140.0, 75.0),
                QtCore.Qt.NoButton,
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoModifier,
            )
            release = QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonRelease,
                QtCore.QPointF(140.0, 75.0),
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoButton,
                QtCore.Qt.NoModifier,
            )

            self.assertTrue(editor.eventFilter(canvas, press))
            self.assertTrue(editor.eventFilter(canvas, move))
            self.assertTrue(editor.eventFilter(canvas, release))

            self.assertTrue(any(abs(value) > 1e-4 for value in (cell.theta_x, cell.theta_y, cell.theta_z)))
            self.assertEqual((cell.x, cell.y, cell.z), original_center)
            self.assertEqual((cell.a, cell.b, cell.c), original_radii)
            np.testing.assert_allclose(viewer.camera.center, original_camera_center)
            self.assertFalse(editor._cell_rotation_drag_active)
        finally:
            editor.close()

    def test_rotation_axes_ignore_a_prepended_time_dimension(self) -> None:
        axes = InitialStateBuilder._rotation_axes_from_view(
            np.asarray([0.0, 1.0, 0.0, 0.0]),
            np.asarray([0.0, 0.0, 1.0, 0.0]),
        )
        self.assertIsNotNone(axes)
        right_xyz, up_xyz = axes
        self.assertEqual(right_xyz.shape, (3,))
        self.assertEqual(up_xyz.shape, (3,))
        self.assertAlmostEqual(float(np.linalg.norm(right_xyz)), 1.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(up_xyz)), 1.0, places=6)

    def test_r_key_toggles_rotation_mode_and_ignores_auto_repeat(self) -> None:
        editor = self.make_editor(10)
        try:
            press = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_R, QtCore.Qt.NoModifier)
            self.assertTrue(editor._handle_edit_key(press))
            self.assertTrue(editor._cell_rotation_mode)

            repeated = QtGui.QKeyEvent(
                QtCore.QEvent.KeyPress,
                QtCore.Qt.Key_R,
                QtCore.Qt.NoModifier,
                "r",
                True,
                2,
            )
            self.assertTrue(editor._handle_edit_key(repeated))
            self.assertTrue(editor._cell_rotation_mode)

            self.assertTrue(editor._handle_edit_key(press))
            self.assertFalse(editor._cell_rotation_mode)
        finally:
            editor.close()

    def test_ctrl_n_disables_napari_clipboard_image_action(self) -> None:
        editor = self.make_editor(10)
        try:
            host = QtWidgets.QWidget()
            clipboard_action = QtWidgets.QAction(host)
            clipboard_action.setObjectName(NAPARI_CLIPBOARD_IMAGE_ACTION_ID)
            clipboard_action.setShortcut(QtGui.QKeySequence("Ctrl+N"))
            unrelated_action = QtWidgets.QAction(host)
            unrelated_action.setShortcut(QtGui.QKeySequence("Ctrl+O"))
            editor._napari_qt_main_window_widget = lambda: host
            editor._napari_qt_viewer_widget = lambda: None
            editor._embedded_napari_widget = None

            editor._disable_napari_clipboard_image_shortcut()

            self.assertTrue(clipboard_action.shortcut().isEmpty())
            self.assertFalse(unrelated_action.shortcut().isEmpty())
        finally:
            editor.close()

    def test_clipboard_cleanup_removes_only_new_image_layer(self) -> None:
        editor = self.make_editor(10)
        try:
            known_image_ids = editor._napari_image_layer_ids()
            editor.napari_viewer.add_image(np.zeros((4, 4), dtype=np.uint8), name="Image")

            editor._remove_new_clipboard_image_layers(known_image_ids)

            self.assertNotIn("Image", editor.napari_viewer.layers)
            self.assertIn(editor._napari_volume_layer_name, editor.napari_viewer.layers)
        finally:
            editor.close()

    def test_rotation_mode_rejects_control_anchor_resize_or_center_move(self) -> None:
        editor = self.make_editor(10)
        try:
            cell = editor.selected_cell
            original = (cell.x, cell.y, cell.z, cell.a, cell.b, cell.c)
            control = editor.napari_viewer.layers["selected 3D center and XYZ handles"]
            self.assertTrue(editor.toggle_cell_rotation_mode())
            self.assertTrue(
                all(
                    not spin.isEnabled()
                    for spin in (
                        editor.x_spin,
                        editor.y_spin,
                        editor.z_spin,
                        editor.a_spin,
                        editor.b_spin,
                        editor.c_spin,
                    )
                )
            )

            tampered = np.asarray(control.data, dtype=float).copy()
            tampered[0] += np.asarray([4.0, 8.0, 12.0])
            tampered[1] += np.asarray([0.0, 0.0, 20.0])
            control.data = tampered

            self.assertEqual((cell.x, cell.y, cell.z, cell.a, cell.b, cell.c), original)
            expected_points, _colors, _sizes = editor._selected_control_points()
            np.testing.assert_allclose(control.data, np.asarray(expected_points, dtype=np.float32))

            editor.a_spin.setValue(cell.a + 30.0)
            editor.nudge_selected(dx=10.0, dy=10.0, dz=5.0)
            editor.scale_selected(25.0)
            editor.pick_coordinate("xy", cell.x + 50.0, cell.y + 50.0, "press")
            plus = QtGui.QKeyEvent(
                QtCore.QEvent.KeyPress,
                QtCore.Qt.Key_Plus,
                QtCore.Qt.NoModifier,
                "+",
            )
            self.assertTrue(editor._handle_edit_key(plus))
            self.assertEqual((cell.x, cell.y, cell.z, cell.a, cell.b, cell.c), original)

            self.assertFalse(editor.toggle_cell_rotation_mode())
            self.assertTrue(
                all(
                    spin.isEnabled()
                    for spin in (
                        editor.x_spin,
                        editor.y_spin,
                        editor.z_spin,
                        editor.a_spin,
                        editor.b_spin,
                        editor.c_spin,
                    )
                )
            )
        finally:
            editor.close()

    def test_rotated_handles_follow_local_axes_and_resize_local_radius(self) -> None:
        editor = self.make_editor(10)
        try:
            cell = editor.selected_cell
            cell.theta_z = math.pi / 2.0
            points, _colors = editor._selected_handle_points()
            center_zyx = np.asarray([cell.z, cell.y, cell.x])
            x_axis_delta = np.asarray(points[1]) - center_zyx
            self.assertAlmostEqual(abs(float(x_axis_delta[1])), cell.a, places=5)
            self.assertAlmostEqual(float(x_axis_delta[2]), 0.0, places=5)

            control_data = np.asarray([center_zyx] + points)
            control_data[2, 1] += 2.0
            editor._sync_selected_cell_from_control_layer(control_data, 2)
            self.assertAlmostEqual(cell.a, 6.0, places=5)
            self.assertAlmostEqual(cell.b, 3.0, places=5)
            self.assertAlmostEqual(cell.c, 2.0, places=5)
        finally:
            editor.close()

    def test_anisotropic_rotated_handle_keeps_length_and_resizes_only_its_local_axis(self) -> None:
        editor = self.make_editor(10)
        try:
            editor.voxel_x.setValue(1.0)
            editor.voxel_y.setValue(1.0)
            editor.voxel_z.setValue(7.0)
            cell = editor.selected_cell
            cell.theta_y = math.pi / 2.0
            points, _colors = editor._selected_handle_points()
            center_zyx = np.asarray([cell.z, cell.y, cell.x])
            scale_zyx = np.asarray(editor._layer_scale())

            positive_x_handle = np.asarray(points[1])
            physical_delta = (positive_x_handle - center_zyx) * scale_zyx
            self.assertAlmostEqual(float(np.linalg.norm(physical_delta)), cell.a, places=5)

            control_data = np.asarray([center_zyx] + points)
            control_data[2, 0] -= 1.0 / scale_zyx[0]
            editor._sync_selected_cell_from_control_layer(control_data, 2)
            self.assertAlmostEqual(cell.a, 5.0, places=5)
            self.assertAlmostEqual(cell.b, 3.0, places=5)
            self.assertAlmostEqual(cell.c, 2.0, places=5)
        finally:
            editor.close()

    def test_visible_handle_press_keeps_the_control_layer_for_dragging(self) -> None:
        editor = self.make_editor(10)
        try:
            viewer = editor.napari_viewer
            editor._install_napari_auto_mouse_gate()
            control = viewer.layers["selected 3D center and XYZ handles"]
            world_position = tuple(
                np.asarray(control.data[1], dtype=float) * np.asarray(control.scale, dtype=float)
            )
            press = mouse_event(type="mouse_press", position=world_position)

            mouse_press_callbacks(viewer, press)

            self.assertIs(viewer.layers.selection.active, control)
            self.assertEqual(editor._interaction_mode, "edit")
            self.assertEqual(getattr(control.mode, "value", control.mode), "select")
            mouse_press_callbacks(control, press)
            self.assertIsNotNone(editor._dragging_control_point)
            self.assertFalse(control._is_selecting)
            mouse_release_callbacks(control, mouse_event(type="mouse_release", position=world_position))
            self.assertIsNone(editor._dragging_control_point)
        finally:
            editor.close()

    def test_same_tiff_volume_is_not_added_twice(self) -> None:
        editor = self.make_editor(10)
        try:
            layer = editor._napari_volume_layer()
            editor._sync_napari_volume(force=False)
            self.assertIs(editor._napari_volume_layer(), layer)
            image_layers = [candidate for candidate in editor.napari_viewer.layers if candidate.name == "real frame volume"]
            self.assertEqual(len(image_layers), 1)
        finally:
            editor.close()


if __name__ == "__main__":
    unittest.main()
