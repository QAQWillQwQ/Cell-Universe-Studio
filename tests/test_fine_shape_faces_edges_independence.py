"""The triangle cage must survive turning the Faces row off.

Napari draws nothing for a hidden layer, wireframe included, so the old code
that hid FINE_SHAPE_SURFACE_LAYER_NAME from the Faces row also removed every
edge. On screen that is indistinguishable from a 3D model that failed to build.
"""

from __future__ import annotations

import types
import unittest

from celluniverse_napari_app.editor.initial_state_tool import (
    FINE_SHAPE_LAYER_NAME,
    FINE_SHAPE_SURFACE_LAYER_NAME,
    InitialStateBuilder,
)


class Layer:
    def __init__(self) -> None:
        self.visible = True
        self.opacity = 0.5
        self.wireframe = {"visible": True, "color": (1.0, 0.0, 0.0, 1.0)}


class Button:
    def __init__(self, checked: bool) -> None:
        self._checked = checked

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, value: bool) -> None:
        self._checked = value

    def setEnabled(self, value: bool) -> None:
        pass

    def setToolTip(self, value: str) -> None:
        pass


def build(edges_on: bool = True):
    layers = {FINE_SHAPE_SURFACE_LAYER_NAME: Layer(), FINE_SHAPE_LAYER_NAME: Layer()}
    widget = types.SimpleNamespace(
        napari_viewer=types.SimpleNamespace(layers=layers),
        fine_shape_opacity=types.SimpleNamespace(value=lambda: 0.5),
        fine_shape_visibility_button=Button(True),
        segmentation_visibility_button=Button(edges_on),
        _fine_topology_spec=None,
        _segmentation_gt_source=None,
        _mesh_edges_visible=edges_on,
        _mesh_faces_visible=True,
        _slicing_in_2d=lambda: False,
        _sync_compact_display_toggle=lambda *a, **k: None,
        _apply_segmentation_color_to_fine_shape_edges=lambda: None,
        _sync_segmentation_ground_truth_layer=lambda: None,
        _clear_fine_topology_layer=lambda: None,
        _fine_shape_wireframe_rgba=lambda: (1.0, 0.0, 0.0, 1.0),
    )
    for name in (
        "_set_layer_attr_if_changed",
        "_apply_fine_shape_opacity_to_layer",
        "_apply_fine_shape_wireframe_style",
        "toggle_fine_shape_visibility",
        "toggle_segmentation_ground_truth",
    ):
        setattr(widget, name, types.MethodType(getattr(InitialStateBuilder, name), widget))
    return widget, layers


class FacesEdgesIndependenceTest(unittest.TestCase):
    def test_faces_off_with_edges_on_keeps_the_cage(self) -> None:
        widget, layers = build(edges_on=True)
        widget.toggle_fine_shape_visibility()
        surface = layers[FINE_SHAPE_SURFACE_LAYER_NAME]
        self.assertTrue(surface.visible, "the cage must stay on screen for the Edges row")
        self.assertEqual(surface.opacity, 0.0, "faces off must remove only the fill")
        self.assertTrue(surface.wireframe["visible"])

    def test_faces_back_on_restores_the_fill(self) -> None:
        widget, layers = build(edges_on=True)
        widget.toggle_fine_shape_visibility()
        widget.toggle_fine_shape_visibility()
        surface = layers[FINE_SHAPE_SURFACE_LAYER_NAME]
        self.assertTrue(surface.visible)
        self.assertEqual(surface.opacity, 0.5)

    def test_both_rows_off_hides_the_cage(self) -> None:
        widget, layers = build(edges_on=False)
        widget.toggle_fine_shape_visibility()
        self.assertFalse(layers[FINE_SHAPE_SURFACE_LAYER_NAME].visible)

    def test_turning_edges_on_reveals_a_hidden_cage(self) -> None:
        widget, layers = build(edges_on=False)
        widget.toggle_fine_shape_visibility()
        self.assertFalse(layers[FINE_SHAPE_SURFACE_LAYER_NAME].visible)
        widget.segmentation_visibility_button.setChecked(True)
        widget.toggle_segmentation_ground_truth()
        self.assertTrue(layers[FINE_SHAPE_SURFACE_LAYER_NAME].visible)


class SliceStyleCoexistenceTest(unittest.TestCase):
    """2D outlines and the 3D cage must not switch each other off."""

    def build(self, *, ndisplay: int, faces_on: bool, edges_on: bool):
        layers = {FINE_SHAPE_SURFACE_LAYER_NAME: Layer(), FINE_SHAPE_LAYER_NAME: Layer()}
        layers[FINE_SHAPE_LAYER_NAME].contour = 0
        widget = types.SimpleNamespace(
            napari_viewer=types.SimpleNamespace(
                layers=layers, dims=types.SimpleNamespace(ndisplay=ndisplay)
            ),
            fine_shape_opacity=types.SimpleNamespace(value=lambda: 0.5),
            fine_shape_visibility_button=Button(faces_on),
            _mesh_edges_visible=edges_on,
            _mesh_faces_visible=faces_on,
            _fine_shape_contour_width=2,
            _fine_topology_spec=None,
        )
        for name in (
            "_set_layer_attr_if_changed",
            "_apply_fine_shape_opacity_to_layer",
            "_apply_fine_shape_wireframe_style",
            "_sync_fine_shape_slice_style",
        ):
            setattr(widget, name, types.MethodType(getattr(InitialStateBuilder, name), widget))
        widget._fine_shape_wireframe_rgba = lambda: (1.0, 0.0, 0.0, 1.0)
        return widget, layers

    def test_3d_cage_survives_faces_off_when_edges_on(self) -> None:
        widget, layers = self.build(ndisplay=3, faces_on=False, edges_on=True)
        widget._sync_fine_shape_slice_style()
        surface = layers[FINE_SHAPE_SURFACE_LAYER_NAME]
        self.assertTrue(surface.visible)
        self.assertEqual(surface.opacity, 0.0)
        self.assertEqual(layers[FINE_SHAPE_LAYER_NAME].contour, 0)

    def test_2d_traces_the_mask_and_hides_mesh_shards(self) -> None:
        widget, layers = self.build(ndisplay=2, faces_on=False, edges_on=True)
        widget._sync_fine_shape_slice_style()
        self.assertFalse(layers[FINE_SHAPE_SURFACE_LAYER_NAME].visible)
        self.assertEqual(layers[FINE_SHAPE_LAYER_NAME].contour, 2)
        self.assertTrue(layers[FINE_SHAPE_LAYER_NAME].visible)

    def test_both_rows_off_hides_everything_in_3d(self) -> None:
        widget, layers = self.build(ndisplay=3, faces_on=False, edges_on=False)
        widget._sync_fine_shape_slice_style()
        self.assertFalse(layers[FINE_SHAPE_SURFACE_LAYER_NAME].visible)

    def test_faces_on_keeps_the_fill_in_3d(self) -> None:
        widget, layers = self.build(ndisplay=3, faces_on=True, edges_on=True)
        widget._sync_fine_shape_slice_style()
        surface = layers[FINE_SHAPE_SURFACE_LAYER_NAME]
        self.assertTrue(surface.visible)
        self.assertEqual(surface.opacity, 0.5)


if __name__ == "__main__":
    unittest.main()
