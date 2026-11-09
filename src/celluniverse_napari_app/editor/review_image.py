"""Bounded layer-list previews; scientific image data stays full resolution."""
from dataclasses import replace
from napari.layers import Image


class ReviewImage(Image):
    @property
    def _type_string(self):
        return "image"

    def _update_thumbnail(self):
        original = self._slice
        raw = original.thumbnail.raw
        # A 32px layer icon must not project an entire microscopy volume on
        # every layer insertion. Sample its preview only, before projection.
        spatial = raw.ndim - int(self.rgb)
        index = tuple(slice(None, None, max(1, (n + 63) // 64))
                      for n in raw.shape[:spatial])
        if self.rgb:
            index += (slice(None),)
        preview = raw[index]
        self._slice = replace(original, thumbnail=replace(original.thumbnail,
                                                        raw=preview, view=preview))
        try:
            super()._update_thumbnail()
        finally:
            self._slice = original
