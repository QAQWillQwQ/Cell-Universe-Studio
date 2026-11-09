import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from unittest.mock import patch
import numpy as np
from celluniverse_napari_app.editor.initial_state_tool import _redirect_napari_appdirs_to_tmp
_redirect_napari_appdirs_to_tmp()
from celluniverse_napari_app.editor.review_image import ReviewImage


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
