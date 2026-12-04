"""Attach the layered Home artwork to a Cocoa-backed Qt child widget."""
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

from PyQt5 import QtCore

from .._locations import RESOURCE_ROOT
from .native_glass import _has_cocoa_window, _report, glass_effects_enabled
from .navigation import PAGE_APPEARANCE


_OPEN_PAGE = ctypes.CFUNCTYPE(None, ctypes.c_int32)
_GLYPHS = RESOURCE_ROOT / "startup_floating" / "glyphs.js"
PALETTE_CODES = {"original": 0, "violet": 1, "aurora": 2, "cell_gif": 3}


def _library_path():
    name = "libCellGenesisGrowingGlass.dylib"
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / name
    contents = os.environ.get("CELL_GENESIS_APP_CONTENTS")
    return Path(contents) / "Frameworks" / name if contents else None


@lru_cache(maxsize=2)
def _library(path):
    lib = ctypes.CDLL(str(path))
    lib.CGSInstallHomeGlass.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, _OPEN_PAGE]
    lib.CGSInstallHomeGlass.restype = ctypes.c_int32
    lib.CGSHomePalette.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.CGSHomePalette.restype = None
    lib.CGSHomeSetNavigationInset.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.CGSHomeSetNavigationInset.restype = None
    lib.CGSHomeFocus.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.CGSHomeFocus.restype = None
    lib.CGSHomeFocusIndex.argtypes = [ctypes.c_void_p]
    lib.CGSHomeFocusIndex.restype = ctypes.c_int32
    lib.CGSRemoveHomeGlass.argtypes = [ctypes.c_void_p]
    lib.CGSRemoveHomeGlass.restype = None
    return lib


def install(widget, pages, on_open):
    if not _has_cocoa_window() or not glass_effects_enabled():
        return False
    if getattr(widget, "_home_glass", None):
        return True
    path = _library_path()
    if path is None or not path.is_file():
        return False
    names = list(pages)
    payload = [{"name": name, "symbol": PAGE_APPEARANCE[key][0], "accent": PAGE_APPEARANCE[key][1]}
               for key, name in names]

    @_OPEN_PAGE
    def open_page(index):
        # Defer navigation until the native mouseUp / accessibility action has
        # returned. Switching pages may immediately remove this hosting view.
        if 0 <= index < len(names):
            key = names[index][0]
            QtCore.QTimer.singleShot(0, lambda: on_open(key))

    try:
        lib = _library(path)
        handle = int(widget.winId())
        if lib.CGSInstallHomeGlass(handle, json.dumps(payload).encode(), os.fsencode(_GLYPHS), open_page) != 2:
            return False
    except (AttributeError, OSError) as error:
        _report(widget, f"layered Home glass unavailable: {error}")
        return False
    widget._home_glass = (lib, handle, open_page)
    return True


def set_focus_index(widget, index):
    binding = getattr(widget, "_home_glass", None)
    if binding is not None:
        binding[0].CGSHomeFocus(binding[1], int(index))


def set_navigation_inset(widget, height):
    binding = getattr(widget, "_home_glass", None)
    if binding is not None:
        binding[0].CGSHomeSetNavigationInset(binding[1], height)


def focus_index(widget):
    """Read the same focus ring that is currently drawn by the native view."""
    binding = getattr(widget, "_home_glass", None)
    if binding is not None:
        index = int(binding[0].CGSHomeFocusIndex(binding[1]))
        if index >= 0:
            return index
    return None


def remove(widget):
    binding = getattr(widget, "_home_glass", None)
    if binding is not None:
        binding[0].CGSRemoveHomeGlass(binding[1])
        widget._home_glass = None

def set_palette(widget, key):
    binding = getattr(widget, "_home_glass", None)
    if binding is not None:
        binding[0].CGSHomePalette(binding[1], PALETTE_CODES[key])
