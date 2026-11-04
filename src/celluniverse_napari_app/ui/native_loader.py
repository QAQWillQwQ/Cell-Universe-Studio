"""Shared original orb frames, decoded off-thread and played by Core Animation."""
from __future__ import annotations
import ctypes
from concurrent.futures import ThreadPoolExecutor
import struct
import zipfile
from PyQt5 import QtCore
from .native_glass import NativeGlassRegion, _has_cocoa_window, _load_bridge, glass_effects_enabled


class _Preparation(QtCore.QObject):
    ready = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.started = self.complete = False
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="loader-assets")
        self.error = ""

    def start(self, widget):
        if self.started or not _has_cocoa_window() or not glass_effects_enabled():
            return
        bridge = _load_bridge(widget)
        if bridge is None or not hasattr(bridge, "CGSPrepareLoaderFrames"):
            return
        self.started = True
        bridge.CGSPrepareLoaderFrames.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        bridge.CGSPrepareLoaderFrames.restype = ctypes.c_int
        from .loading_indicators import RESOURCE_ROOT
        archive_path = RESOURCE_ROOT / "orb_frames.zip"
        def prepare():
            try:
                with zipfile.ZipFile(archive_path) as archive:
                    parts = []
                    for index in range(360):
                        data = archive.read(f"frame_{index:03d}.png")
                        parts.extend((struct.pack("<I", len(data)), data))
                payload = b"".join(parts)
                buffer = ctypes.create_string_buffer(payload)
                self.complete = bridge.CGSPrepareLoaderFrames(buffer, len(payload)) == 360
                if not self.complete:
                    self.error = "Native loader frame preparation failed"
            except Exception as exc:
                self.error = str(exc)
            self.ready.emit()
        self.executor.submit(prepare)


_PREPARATION = None


def preparation():
    global _PREPARATION
    if _PREPARATION is None:
        _PREPARATION = _Preparation()
    return _PREPARATION


class NativeLoader(QtCore.QObject):
    def __init__(self, bar):
        super().__init__(bar)
        self.bar = bar
        self.region = NativeGlassRegion(bar, role="loader")
        preparation().ready.connect(self.synchronize)

    @property
    def active(self):
        return self.region.active

    def synchronize(self):
        from .visual_style import fancy_effects_enabled
        from .loading_indicators import _watch
        bar = self.bar
        wanted = fancy_effects_enabled() and bar.isVisible()
        if wanted:
            preparation().start(bar)
        if wanted and preparation().complete:
            fraction = bar.progress_fraction()
            self.region.update(bar.rect(), color="#ff657e", text=(f"{round(fraction*100)}%"
                if fraction is not None and bar.isTextVisible() else ""),
                details=dict(orbSize=bar._orb_size, fraction=-1 if fraction is None else fraction))
        else:
            self.region.hide()
        bar.orb_widget.setVisible(fancy_effects_enabled() and not self.active)
        _watch(bar, wanted and not self.active)
        bar.update()
