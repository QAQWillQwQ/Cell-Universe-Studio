import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from unittest.mock import patch
import numpy as np
from celluniverse_napari_app.editor.initial_state_tool import _redirect_napari_appdirs_to_tmp
_redirect_napari_appdirs_to_tmp()
from celluniverse_napari_app.editor.review_image import ReviewImage, ReviewSurface


def test_review_layers_attach_colorbar_once_when_napari_requests_it():
    from napari.components import ViewerModel
    from napari.layers._layer_actions import _toggle_colorbar
    viewer = ViewerModel(ndisplay=3)
    try:
        image = ReviewImage(np.zeros((8, 12, 14), np.uint8))
        surface = ReviewSurface((np.eye(3), np.array([[0, 1, 2]])))
        for layer in (image, surface):
            viewer.add_layer(layer)
            layer.visible = False
            layer.visible = True
            assert "colorbar" not in layer._overlays
            original = layer._pending_colorbar
            viewer.layers.selection.active = layer
            _toggle_colorbar(viewer.layers)
            assert layer.colorbar is original and layer.colorbar.visible
            _toggle_colorbar(viewer.layers)
            assert layer.colorbar is original and not layer.colorbar.visible
    finally:
        viewer._layer_slicer.shutdown()


def test_thumbnail_bounds_do_not_change_volume_or_display_slice():
    data = np.arange(96 * 128 * 160, dtype=np.uint16).reshape(96, 128, 160)
    layer = ReviewImage(data, contrast_limits=(0, 65535))
    from napari.components import ViewerModel
    viewer = ViewerModel(ndisplay=3)
    viewer.add_layer(layer)
    assert layer._type_string == "image"
    original = layer._slice
    from napari.layers import Image
    seen = []
    def inspect(self):
        seen.append(self._slice.thumbnail.raw.shape)
        assert self._slice.image is original.image
        assert self.data is data
    with patch.object(Image, "_update_thumbnail", inspect):
        layer._update_thumbnail()
    assert all(n <= 64 for n in seen[0])
    assert layer._slice is original
    replacement = np.zeros_like(data)
    layer.data = replacement
    assert layer.data is replacement
    assert layer.thumbnail.shape == (32, 32, 4)

    viewer._layer_slicer.shutdown()
