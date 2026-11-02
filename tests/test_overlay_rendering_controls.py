from __future__ import annotations

import os
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import (
    FINE_SHAPE_SURFACE_LAYER_NAME,
    InitialStateBuilder,
    ManualCell,
)
from napari.components import Dims


class FakeLayer:
    def __init__(self, name: str, data=None, **kwargs) -> None:
        self.name = name
        self.data = data
        self.visible = True
        self.blending = "translucent"
        self.opacity = 1.0
        self.edge_color = None
        self.edge_width = 1.0
        for key, value in kwargs.items():
            setattr(self, key, value)


class FakeLayers:
    def __init__(self) -> None:
        self._layers: OrderedDict[str, FakeLayer] = OrderedDict()

    def __contains__(self, name: object) -> bool:
        return name in self._layers

    def __getitem__(self, name: str) -> FakeLayer:
        return self._layers[name]

    def __iter__(self):
        return iter(self._layers.values())

    def add(self, layer: FakeLayer) -> None:
        self._layers[layer.name] = layer

    def remove(self, layer: FakeLayer) -> None:
        self._layers.pop(layer.name, None)


class FakeViewer:
    def __init__(self) -> None:
        self.layers = FakeLayers()
        self.dims = Dims(ndim=3, ndisplay=3)

    def add_surface(self, data, **kwargs):
        from napari.layers import Surface
        layer = Surface(data, **kwargs)
        self.layers.add(layer)
        return layer

    def add_shapes(self, data, **kwargs) -> FakeLayer:
        layer = FakeLayer(kwargs.pop("name"), data, **kwargs)
        self.layers.add(layer)
        return layer


class OverlayRenderingControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.settings_dir = tempfile.TemporaryDirectory()
        settings = QtCore.QSettings(
            str(Path(self.settings_dir.name) / "settings.ini"),
            QtCore.QSettings.IniFormat,
        )
        self.editor = InitialStateBuilder(settings=settings)
        self.editor.napari_viewer = FakeViewer()
        self.cell = ManualCell(
            name="cell",
            frame=0,
            category="mature",
            x=12.0,
            y=13.0,
            z=4.0,
            a=5.0,
            b=4.0,
            c=2.0,
        )
        self.editor.cells = [self.cell]
        self.editor.selected_index = 0

    def tearDown(self) -> None:
        self.editor._close_approved = True
        self.editor.close()
        self.settings_dir.cleanup()

    def test_new_and_cached_shape_layers_disable_depth_writes(self) -> None:
        paths = [
            np.asarray(
                ((4.0, 8.0, 8.0), (4.0, 9.0, 8.0), (4.0, 9.0, 9.0)),
                dtype=np.float32,
            )
        ]
        colors = [(0.2, 0.8, 0.3, 1.0)]

        self.editor._replace_shapes_layer(
            "test shell",
            paths,
            colors,
            self.editor._layer_scale(),
            edge_width=0.2,
            opacity=0.15,
        )
        layer = self.editor.napari_viewer.layers["test shell"]
        self.assertEqual(layer.blending, "translucent_no_depth")

        # A cached Shapes layer can carry the old depth-writing mode. Updating
        # existing data must repair it as well as creating the correct mode.
        layer.blending = "translucent"
        self.editor._replace_shapes_layer(
            "test shell",
            paths,
            colors,
            self.editor._layer_scale(),
            edge_width=0.2,
            opacity=0.15,
        )
        self.assertEqual(layer.blending, "translucent_no_depth")

    def test_fast_refresh_paths_cannot_restore_depth_occlusion(self) -> None:
        from napari.components import ViewerModel
        self.editor.napari_viewer = ViewerModel(ndisplay=3)
        scale = self.editor._layer_scale()
        self.editor._sync_background_ring_layer(scale, force=True)
        self.editor._sync_selected_ring_layer(scale)
        self.editor._sync_selected_axis_layer(scale)
        for name in ("selected ellipsoid rings", "selected XYZ axes"):
            self.editor.napari_viewer.layers[name].blending = "translucent"
        self.editor._sync_background_ring_layer(scale, force=False)
        self.editor._sync_selected_ring_layer(scale, update_style=False)
        self.editor._sync_selected_axis_layer(scale)
        for name in ("selected ellipsoid rings", "selected XYZ axes"):
            layer = self.editor.napari_viewer.layers[name]
            self.assertEqual(layer.blending, "translucent_no_depth")
            self.assertEqual(layer._type_string, "surface")
        self.editor.napari_viewer._layer_slicer.shutdown()

    def test_face_fill_leaves_the_wireframe_alone(self) -> None:
        """Used to assert both followed fine_shape_opacity.

        That is the behaviour being removed: it meant a face fill of zero
        also erased the triangle cage, so the model vanished instead of
        showing its skeleton. Edges answer to the Edges row now.
        """

        surface = FakeLayer(
            FINE_SHAPE_SURFACE_LAYER_NAME,
            opacity=1.0,
            wireframe={
                "visible": True,
                "color": np.asarray((1.0, 0.0, 1.0, 1.0)),
                "width": 0.6,
            },
        )
        self.editor.napari_viewer.layers.add(surface)
        self.editor.set_segmentation_gt_opacity(70)

        self.editor.fine_shape_opacity.setValue(0.23)

        self.assertAlmostEqual(float(surface.opacity), 0.23)
        self.assertAlmostEqual(float(surface.wireframe["color"][3]), 0.70, places=3)

    def test_edge_row_drives_the_wireframe_on_a_live_layer(self) -> None:
        surface = FakeLayer(
            FINE_SHAPE_SURFACE_LAYER_NAME,
            opacity=1.0,
            wireframe={
                "visible": True,
                "color": np.asarray((1.0, 0.0, 1.0, 1.0)),
                "width": 0.6,
            },
        )
        self.editor.napari_viewer.layers.add(surface)

        self.editor.set_segmentation_gt_opacity(15)

        self.assertAlmostEqual(float(surface.wireframe["color"][3]), 0.15, places=3)


if __name__ == "__main__":
    unittest.main()


class MeshFaceAndEdgeSeparationTests(unittest.TestCase):
    """Faces and edges are two things to look at, so two controls.

    Both used to read fine_shape_opacity, so pulling the face fill to zero
    erased the triangle cage as well and the model disappeared completely.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_editor(self):
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder

        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        return InitialStateBuilder(settings=settings, workspace_id=root.name)

    def tearDown(self) -> None:
        temp_dir = getattr(self, "temp_dir", None)
        if temp_dir is not None:
            temp_dir.cleanup()

    def test_face_fill_does_not_touch_the_edge_cage(self) -> None:
        editor = self.make_editor()
        try:
            editor.set_segmentation_gt_opacity(25)
            editor.fine_shape_opacity.setValue(0.0)
            self.assertAlmostEqual(
                float(editor._fine_shape_wireframe_rgba()[3]),
                0.25,
                places=3,
                msg="edges must survive a face fill of zero",
            )
        finally:
            editor.deleteLater()

    def test_edge_row_owns_the_edge_alpha_and_colour(self) -> None:
        editor = self.make_editor()
        try:
            editor.fine_shape_opacity.setValue(0.9)
            editor.set_segmentation_gt_opacity(60)
            editor._segmentation_gt_color_hex = "#FF2255"
            rgba = editor._fine_shape_wireframe_rgba()
            self.assertAlmostEqual(float(rgba[3]), 0.60, places=3)
            self.assertAlmostEqual(float(rgba[0]), 1.0, places=2)
            self.assertAlmostEqual(float(rgba[2]), 0.333, places=2)
        finally:
            editor.deleteLater()

    def test_rows_are_named_for_what_they_drive(self) -> None:
        editor = self.make_editor()
        try:
            labels = {
                label.text()
                for label in editor.compact_display_controls.findChildren(
                    QtWidgets.QLabel
                )
            }
            self.assertIn("Faces", labels)
            self.assertIn("Edges", labels)
            self.assertNotIn("Fine Shape", labels)
            self.assertNotIn("Segmentation", labels)
        finally:
            editor.deleteLater()


class EdgesSwitchTests(unittest.TestCase):
    """The Edges switch must work whenever there is an outline to control.

    It used to snap itself back off and return whenever no segmentation
    ground truth was loaded, and the widget was disabled outright, so after a
    detection run the switch looked dead even though the triangle cage was
    right there on screen.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_editor(self, *, with_cage: bool):
        from celluniverse_napari_app.editor.initial_state_tool import (
            FINE_SHAPE_SURFACE_LAYER_NAME,
            InitialStateBuilder,
        )

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="edges")
        editor.napari_viewer = FakeViewer()
        if with_cage:
            editor.napari_viewer.layers.add(
                FakeLayer(
                    FINE_SHAPE_SURFACE_LAYER_NAME,
                    opacity=1.0,
                    wireframe={
                        "visible": True,
                        "color": np.asarray((1.0, 0.0, 1.0, 1.0)),
                        "width": 0.6,
                    },
                )
            )
        self.addCleanup(editor.deleteLater)
        return editor

    def test_switch_is_enabled_once_a_triangle_cage_exists(self) -> None:
        editor = self.make_editor(with_cage=True)
        editor._refresh_edges_row_enabled()
        self.assertTrue(editor.segmentation_visibility_button.isEnabled())

    def test_switch_stays_disabled_with_nothing_to_control(self) -> None:
        editor = self.make_editor(with_cage=False)
        editor._refresh_edges_row_enabled()
        self.assertFalse(editor.segmentation_visibility_button.isEnabled())

    def test_turning_edges_off_clears_the_wireframe(self) -> None:
        from celluniverse_napari_app.editor.initial_state_tool import (
            FINE_SHAPE_SURFACE_LAYER_NAME,
        )

        editor = self.make_editor(with_cage=True)
        editor._refresh_edges_row_enabled()
        editor.set_segmentation_gt_opacity(80)
        surface = editor.napari_viewer.layers[FINE_SHAPE_SURFACE_LAYER_NAME]

        editor.segmentation_visibility_button.setChecked(False)
        editor.toggle_segmentation_ground_truth()

        self.assertFalse(surface.wireframe["visible"])
        self.assertAlmostEqual(float(surface.wireframe["color"][3]), 0.0, places=3)

    def test_turning_edges_back_on_restores_the_wireframe(self) -> None:
        from celluniverse_napari_app.editor.initial_state_tool import (
            FINE_SHAPE_SURFACE_LAYER_NAME,
        )

        editor = self.make_editor(with_cage=True)
        editor._refresh_edges_row_enabled()
        editor.set_segmentation_gt_opacity(80)
        surface = editor.napari_viewer.layers[FINE_SHAPE_SURFACE_LAYER_NAME]

        editor.segmentation_visibility_button.setChecked(False)
        editor.toggle_segmentation_ground_truth()
        editor.segmentation_visibility_button.setChecked(True)
        editor.toggle_segmentation_ground_truth()

        self.assertTrue(surface.wireframe["visible"])
        self.assertAlmostEqual(float(surface.wireframe["color"][3]), 0.80, places=3)

    def test_toggling_without_ground_truth_no_longer_snaps_back_off(self) -> None:
        """The exact regression: no GT loaded, switch refused to stay on."""

        editor = self.make_editor(with_cage=True)
        editor._refresh_edges_row_enabled()
        self.assertIsNone(editor._segmentation_gt_source)

        editor.segmentation_visibility_button.setChecked(True)
        editor.toggle_segmentation_ground_truth()

        self.assertTrue(editor.segmentation_visibility_button.isChecked())
        self.assertTrue(editor._mesh_edges_visible)

    def test_faces_stay_independent_of_the_edges_switch(self) -> None:
        from celluniverse_napari_app.editor.initial_state_tool import (
            FINE_SHAPE_SURFACE_LAYER_NAME,
        )

        editor = self.make_editor(with_cage=True)
        editor._refresh_edges_row_enabled()
        surface = editor.napari_viewer.layers[FINE_SHAPE_SURFACE_LAYER_NAME]
        editor.fine_shape_opacity.setValue(0.65)

        editor.segmentation_visibility_button.setChecked(False)
        editor.toggle_segmentation_ground_truth()

        self.assertAlmostEqual(float(surface.opacity), 0.65)


class FineShapeSliceStyleTests(unittest.TestCase):
    """2D needs a traced boundary, not the shards of a hollow mesh.

    Slicing a triangle surface only keeps the fragments where triangles cross
    the plane, which is scattered debris rather than an outline. The instance
    mask is a Labels layer and Labels can draw a contour, so that is what 2D
    shows instead.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_editor(self, *, ndisplay):
        from celluniverse_napari_app.editor.initial_state_tool import (
            FINE_SHAPE_LAYER_NAME,
            FINE_SHAPE_SURFACE_LAYER_NAME,
            InitialStateBuilder,
        )

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="slice")
        editor.napari_viewer = FakeViewer()
        editor.napari_viewer.dims = Dims(ndim=3, ndisplay=ndisplay)
        editor.napari_viewer.layers.add(FakeLayer(FINE_SHAPE_LAYER_NAME, contour=0))
        editor.napari_viewer.layers.add(FakeLayer(FINE_SHAPE_SURFACE_LAYER_NAME))
        self.addCleanup(editor.deleteLater)
        return editor

    def layers(self, editor):
        from celluniverse_napari_app.editor.initial_state_tool import (
            FINE_SHAPE_LAYER_NAME,
            FINE_SHAPE_SURFACE_LAYER_NAME,
        )

        return (
            editor.napari_viewer.layers[FINE_SHAPE_LAYER_NAME],
            editor.napari_viewer.layers[FINE_SHAPE_SURFACE_LAYER_NAME],
        )

    def test_2d_traces_the_mask_and_hides_the_mesh(self) -> None:
        editor = self.make_editor(ndisplay=2)
        editor.fine_shape_visibility_button.setChecked(True)
        editor._sync_fine_shape_slice_style()
        mask, surface = self.layers(editor)
        self.assertGreater(mask.contour, 0)
        self.assertTrue(mask.visible)
        self.assertFalse(surface.visible)

    def test_2d_shows_the_mask_even_when_the_yaml_hides_it_in_3d(self) -> None:
        """The regression: a surface_show_labels off YAML emptied the slice.

        That rule keeps the mask hidden so the mesh is the only thing drawn,
        which is right in 3D. In 2D the mesh is only shards, so hiding both
        left nothing on screen at all.
        """

        from types import SimpleNamespace

        editor = self.make_editor(ndisplay=2)
        editor.fine_shape_visibility_button.setChecked(True)
        editor._fine_topology_spec = SimpleNamespace(surface_show_labels=False)
        editor._sync_fine_shape_slice_style()
        mask, surface = self.layers(editor)
        self.assertTrue(mask.visible, "2D must keep the traced mask")
        self.assertFalse(surface.visible)

    def test_3d_still_honours_surface_show_labels(self) -> None:
        from types import SimpleNamespace

        editor = self.make_editor(ndisplay=3)
        editor.fine_shape_visibility_button.setChecked(True)
        editor._fine_topology_spec = SimpleNamespace(surface_show_labels=False)
        editor._sync_fine_shape_slice_style()
        mask, surface = self.layers(editor)
        self.assertFalse(mask.visible, "3D lets the mesh be the only visual")
        self.assertTrue(surface.visible)

    def test_faces_off_hides_both_in_2d(self) -> None:
        editor = self.make_editor(ndisplay=2)
        editor.fine_shape_visibility_button.setChecked(False)
        # Edges is a second, independent request for the same outline, so it is
        # switched off here to keep this test about the Faces row alone. The
        # Edges-on case is covered in test_fine_shape_faces_edges_independence.
        editor._mesh_edges_visible = False
        editor._sync_fine_shape_slice_style()
        mask, surface = self.layers(editor)
        self.assertFalse(mask.visible)
        self.assertFalse(surface.visible)

    def test_3d_fills_the_mask_and_brings_the_mesh_back(self) -> None:
        editor = self.make_editor(ndisplay=3)
        editor.fine_shape_visibility_button.setChecked(True)
        editor._sync_fine_shape_slice_style()
        mask, surface = self.layers(editor)
        self.assertEqual(mask.contour, 0)
        self.assertTrue(surface.visible)

    def test_3d_does_not_override_the_faces_switch(self) -> None:
        """Hiding faces is the user's call, the mode switch must not undo it."""

        editor = self.make_editor(ndisplay=3)
        editor.fine_shape_visibility_button.setChecked(False)
        editor._mesh_edges_visible = False
        mask, surface = self.layers(editor)
        surface.visible = False
        editor._sync_fine_shape_slice_style()
        self.assertFalse(surface.visible)

    def test_a_labels_layer_without_contour_is_left_alone(self) -> None:
        """Older Napari has no contour, the switch must still work."""

        from celluniverse_napari_app.editor.initial_state_tool import FINE_SHAPE_LAYER_NAME

        editor = self.make_editor(ndisplay=2)

        class NoContour(FakeLayer):
            @property
            def contour(self):
                raise AttributeError("contour")

            @contour.setter
            def contour(self, value):
                raise AttributeError("contour")

        editor.napari_viewer.layers.add(NoContour(FINE_SHAPE_LAYER_NAME))
        editor._sync_fine_shape_slice_style()
        _mask, surface = self.layers(editor)
        self.assertFalse(surface.visible)


class OutlineControlTests(unittest.TestCase):
    """2D gets its own outline opacity and thickness, and only in 2D."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_editor(self, *, ndisplay=2):
        from celluniverse_napari_app.editor.initial_state_tool import (
            FINE_SHAPE_LAYER_NAME,
            FINE_SHAPE_SURFACE_LAYER_NAME,
            InitialStateBuilder,
        )

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="outline")
        editor.napari_viewer = FakeViewer()
        editor.napari_viewer.dims = Dims(ndim=3, ndisplay=ndisplay)
        editor.napari_viewer.layers.add(FakeLayer(FINE_SHAPE_LAYER_NAME, contour=0))
        editor.napari_viewer.layers.add(FakeLayer(FINE_SHAPE_SURFACE_LAYER_NAME))
        editor.fine_shape_visibility_button.setChecked(True)
        self.addCleanup(editor.deleteLater)
        return editor

    def mask(self, editor):
        from celluniverse_napari_app.editor.initial_state_tool import FINE_SHAPE_LAYER_NAME

        return editor.napari_viewer.layers[FINE_SHAPE_LAYER_NAME]

    def test_outline_defaults_to_one_pixel(self) -> None:
        editor = self.make_editor()
        editor._sync_fine_shape_slice_style()
        self.assertEqual(self.mask(editor).contour, 1)

    def test_width_slider_sets_the_contour(self) -> None:
        editor = self.make_editor()
        editor.set_outline_width(3)
        self.assertEqual(self.mask(editor).contour, 3)
        editor.set_outline_width(0)
        self.assertEqual(self.mask(editor).contour, 1, "width never drops below 1")

    def test_opacity_slider_drives_the_outline(self) -> None:
        editor = self.make_editor()
        editor.set_outline_opacity(40)
        self.assertAlmostEqual(float(self.mask(editor).opacity), 0.40, places=3)
        editor.set_outline_opacity(0)
        self.assertAlmostEqual(float(self.mask(editor).opacity), 0.0, places=3)

    def test_3d_uses_the_faces_opacity_not_the_outline_one(self) -> None:
        editor = self.make_editor(ndisplay=3)
        editor.set_outline_opacity(20)
        editor.fine_shape_opacity.setValue(0.75)
        editor._sync_fine_shape_slice_style()
        self.assertAlmostEqual(float(self.mask(editor).opacity), 0.75, places=3)

    def test_outline_rows_are_hidden_outside_2d(self) -> None:
        editor = self.make_editor(ndisplay=3)
        editor._sync_slice_only_controls()
        self.assertTrue(editor.slice_only_widgets)
        self.assertTrue(all(not w.isVisible() for w in editor.slice_only_widgets))

    def test_outline_rows_exist_for_2d(self) -> None:
        editor = self.make_editor(ndisplay=2)
        self.assertEqual(len(editor.slice_only_widgets), 4)


class DiagnosticButtonStateTests(unittest.TestCase):
    """On and off have to be tellable apart without reading a tooltip."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def render(self, checked: bool):
        from celluniverse_napari_app.editor.initial_state_tool import DiagnosticModeToolButton

        host = QtWidgets.QWidget()
        host.resize(30, 30)
        button = DiagnosticModeToolButton(host)
        button.setFixedSize(30, 30)
        button.setCheckable(True)
        button.setChecked(checked)
        return button.grab().toImage()

    def test_the_two_states_actually_look_different(self) -> None:
        """They used to differ only by ButtonText versus HighlightedText."""

        off, on = self.render(False), self.render(True)
        self.assertEqual(off.size(), on.size())
        total = off.width() * off.height()
        differing = sum(
            1
            for y in range(off.height())
            for x in range(off.width())
            if off.pixel(x, y) != on.pixel(x, y)
        )
        # A colour swap on the glyph alone moved a few percent of the plate.
        self.assertGreater(
            differing / total, 0.35, "on and off still look nearly the same"
        )
