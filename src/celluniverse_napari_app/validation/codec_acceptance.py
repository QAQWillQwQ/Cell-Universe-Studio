"""Finite codec checks, independent of Qt, user datasets and algorithm inference."""
from __future__ import annotations

import importlib
from importlib.machinery import EXTENSION_SUFFIXES
import io
import sys


def verify_codecs() -> dict:
    import imagecodecs
    import numpy as np
    import tifffile
    from ..datasets.biohub_data import _decode_chunk_bytes

    array = np.arange(3 * 8 * 9, dtype=np.uint16).reshape(3, 8, 9)
    completed = []
    # Importing tifffile alone does not import any native LZW decoder.
    for compression in (None, "lzw", "deflate", "packbits"):
        stream = io.BytesIO()
        tifffile.imwrite(stream, array, compression=compression, photometric="minisblack")
        stream.seek(0)
        restored = tifffile.imread(stream)
        if restored.dtype != array.dtype or not np.array_equal(restored, array):
            raise RuntimeError(f"TIFF {compression} changed decoded pixels")
        completed.append("tiff_" + (compression or "none"))
    raw = array.tobytes()
    for name, encode in (("zstd", imagecodecs.zstd_encode), ("blosc", imagecodecs.blosc_encode)):
        restored = _decode_chunk_bytes(bytes(encode(raw)), {"codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": name, "configuration": {}},
        ]})
        if restored != raw:
            raise RuntimeError(f"Zarr {name} changed decoded bytes")
        completed.append("zarr_" + name)
    modules = {"imagecodecs": str(imagecodecs.__file__)}
    for function in (imagecodecs.lzw_decode, imagecodecs.zstd_decode, imagecodecs.blosc_decode):
        module = importlib.import_module(function.__module__)
        modules[function.__module__] = str(module.__file__)
    # Recent Cython builds report the public package as function.__module__.
    # Check the native modules actually loaded, not only that Python facade.
    native = {name: str(module.__file__) for name, module in tuple(sys.modules.items())
              if name.startswith("imagecodecs.") and getattr(module, "__file__", "")
              and str(module.__file__).endswith(tuple(EXTENSION_SUFFIXES))}
    if not native:
        raise RuntimeError("No native imagecodecs modules loaded during decode tests")
    modules.update(native)
    return {"passed": True, "backend": "imagecodecs", "version": imagecodecs.__version__,
            "checks": completed, "module_origins": modules}
