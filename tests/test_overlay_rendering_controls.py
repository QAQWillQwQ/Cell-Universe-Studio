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

from celluniverse_napari_app.initial_state_tool import (
    FINE_SHAPE_SURFACE_LAYER_NAME,
    InitialStateBuilder,
    ManualCell,
)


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
        background = FakeLayer("manual ellipsoid rings")
        selected = FakeLayer("selected ellipsoid rings")
        axes = FakeLayer("selected XYZ axes")
        for layer in (background, selected, axes):
            self.editor.napari_viewer.layers.add(layer)

        self.editor._background_rings_dirty = False
        self.editor._background_selected_cell_id = self.cell.name
        self.editor._background_selected_cell_index = 0
        scale = self.editor._layer_scale()

        self.editor._sync_background_ring_layer(scale, force=False)
        self.editor._sync_selected_ring_layer(scale, update_style=False)
        self.editor._sync_selected_axis_layer(scale)

        self.assertEqual(background.blending, "translucent_no_depth")
        self.assertEqual(selected.blending, "translucent_no_depth")
        self.assertEqual(axes.blending, "translucent_no_depth")

    def test_wireframe_alpha_uses_the_same_fine_shape_opacity(self) -> None:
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

        self.editor.fine_shape_opacity.setValue(0.23)

        self.assertAlmostEqual(float(surface.opacity), 0.23)
        self.assertAlmostEqual(float(surface.wireframe["color"][3]), 0.23)


if __name__ == "__main__":
    unittest.main()
