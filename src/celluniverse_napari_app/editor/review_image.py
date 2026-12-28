"""Lightweight review layers. Scientific image data stays full resolution."""
from dataclasses import replace
from napari.layers import Image, Surface


class _DeferredColorbar:
    """Keep Napari's colorbar model without rendering hidden tick labels.

    Vispy rebuilds every attached overlay on layer visibility changes, even
    when the overlay itself is hidden. Napari inspects properties while adding
    layers, so wait for actual visibility before attaching the original model.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        overlays = getattr(self, "_overlays", {})
        bar = overlays.get("colorbar")
        if bar is not None and not bar.visible:
            self._pending_colorbar = overlays.pop("colorbar")
            bar.events.visible.connect(self._show_colorbar)

    @property
    def colorbar(self):
        bar = getattr(self, "_pending_colorbar", None)
        return bar if bar is not None else super().colorbar

    def _show_colorbar(self, event):
        bar = self._pending_colorbar
        if bar.visible:
            bar.events.visible.disconnect(self._show_colorbar)
            self._overlays["colorbar"] = bar
            self._pending_colorbar = None


class ReviewSurface(_DeferredColorbar, Surface):
    @property
    def _type_string(self):
        return "surface"


class ReviewImage(_DeferredColorbar, Image):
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
