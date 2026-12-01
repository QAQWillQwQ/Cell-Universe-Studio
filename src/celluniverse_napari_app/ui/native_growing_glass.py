"""Public SwiftUI glass over a changing glyph Shape, separate from old masks."""
import ctypes
import os
from pathlib import Path

from .native_glass import _has_cocoa_window, _report, glass_effects_enabled


def _load_bridge(widget):
    contents = os.environ.get("CELL_GENESIS_APP_CONTENTS", "")
    name = "libCellGenesisScanGlass.dylib" if widget.property("studioStartupDesign") == "scan" else "libCellGenesisGrowingGlass.dylib"
    path = Path(contents) / "Frameworks" / name
    if not contents or not path.is_file():
        _report(widget, "growing unavailable: native library missing")
        return None
    if getattr(_load_bridge, "_path", None) == path:
        return _load_bridge._library
    try:
        lib = ctypes.CDLL(str(path))
        lib.CGSInstallGrowingGlass.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.CGSInstallGrowingGlass.restype = ctypes.c_int
        lib.CGSUpdateGrowingGlass.argtypes = [ctypes.c_void_p, ctypes.c_double]
        lib.CGSUpdateGrowingGlass.restype = None
        lib.CGSGrowingGlassProgress.argtypes = [ctypes.c_void_p]
        lib.CGSGrowingGlassProgress.restype = ctypes.c_double
        lib.CGSRemoveGrowingGlass.argtypes = [ctypes.c_void_p]
        lib.CGSRemoveGrowingGlass.restype = None
        lib.CGSGrowingGlassInstalled.argtypes = [ctypes.c_void_p]
        lib.CGSGrowingGlassInstalled.restype = ctypes.c_int
        lib.CGSSetGrowingGlassCalibration.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.CGSSetGrowingGlassCalibration.restype = None
        _load_bridge._path, _load_bridge._library = path, lib
        return lib
    except (OSError, AttributeError) as error:
        _report(widget, f"growing unavailable: {error}")
        return None


def install(widget, paths):
    if not _has_cocoa_window() or not glass_effects_enabled():
        return 0
    lib = _load_bridge(widget)
    if lib is None:
        return 0
    try:
        result = int(lib.CGSInstallGrowingGlass(int(widget.winId()), os.fsencode(paths)))
        if result == 2 and int(lib.CGSGrowingGlassInstalled(int(widget.winId()))) == 2:
            widget._growing_glass_library = lib
            _report(widget, "growing result=2 SwiftUI custom Shape glass; desktop appearance needs visual confirmation")
            return 2
        if result == 2:
            lib.CGSRemoveGrowingGlass(int(widget.winId()))
            _report(widget, "growing unavailable: native view attachment failed")
            return 0
        _report(widget, f"growing unavailable: install result={result}")
    except Exception as error:
        _report(widget, f"growing install failed: {error}")
    return 0


def update(widget, progress):
    lib = getattr(widget, "_growing_glass_library", None)
    if lib is not None and _has_cocoa_window():
        lib.CGSUpdateGrowingGlass(int(widget.winId()), max(0., min(1., progress)))


def remove(widget):
    lib = getattr(widget, "_growing_glass_library", None)
    if lib is not None and _has_cocoa_window():
        lib.CGSRemoveGrowingGlass(int(widget.winId()))
        del widget._growing_glass_library


def set_calibration(widget, enabled):
    lib = getattr(widget, "_growing_glass_library", None)
    if lib is not None and _has_cocoa_window():
        lib.CGSSetGrowingGlassCalibration(int(widget.winId()), int(bool(enabled)))


def progress(widget):
    """Last native geometry submitted, or None when the surface is unavailable."""
    lib = getattr(widget, "_growing_glass_library", None)
    if lib is not None and _has_cocoa_window():
        value = float(lib.CGSGrowingGlassProgress(int(widget.winId())))
        return value if 0. <= value <= 1. else None
    return None
