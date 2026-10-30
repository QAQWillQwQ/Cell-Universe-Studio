#!/usr/bin/env python3
"""Rebuild the startup's vector pen sequence after editing its routes."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = Path('/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld')
ART = ROOT / 'src/celluniverse_napari_app/resources/startup_growing'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    if not Path('/Volumes/T9').is_mount() or not work.is_relative_to(BUILD_ROOT) or work == BUILD_ROOT:
        parser.error('Choose a build workspace on the mounted T9 build volume.')
    if work.relative_to(BUILD_ROOT).parts[0] in {'Required_Build_Resources', 'Build_History'}:
        parser.error('Use a dedicated temporary build workspace.')
    work.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('native_build', ROOT / 'packaging/macos_native.py')
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    started = time.monotonic()
    bridge = native.build_growing_glass_bridge(ROOT, work)
    receipt = {'compile_seconds': time.monotonic()-started}
    library = ctypes.CDLL(str(bridge))
    library.CGSExportHandwritingFrames.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    library.CGSExportHandwritingFrames.restype = ctypes.c_int
    library.CGSValidateGrowingGlass.argtypes = [ctypes.c_char_p]
    library.CGSValidateGrowingGlass.restype = ctypes.c_int
    library.CGSBenchmarkGrowingGlass.argtypes = [ctypes.c_char_p, ctypes.c_int]
    library.CGSBenchmarkGrowingGlass.restype = ctypes.c_double
    art = work / 'vector_candidate'
    art.mkdir(exist_ok=True)
    for name in ('glyph_paths.json', 'handwriting_strokes.json'):
        shutil.copyfile(ART / name, art / name)
    glyphs = os.fsencode(art / 'glyph_paths.json')
    output = art / 'handwriting_paths.bin'
    started = time.monotonic()
    if library.CGSExportHandwritingFrames(glyphs, os.fsencode(output)) != 2:
        raise RuntimeError('Native pen sequence export failed')
    receipt.update(prepare_seconds=time.monotonic()-started, vector_bytes=output.stat().st_size)
    started = time.monotonic()
    result = library.CGSValidateGrowingGlass(glyphs)
    receipt.update(validation_result=result, test_seconds=time.monotonic()-started)
    if result == 2:
        started = time.monotonic()
        receipt['mean_geometry_ms'] = library.CGSBenchmarkGrowingGlass(glyphs, 960)
        receipt['test_seconds'] += time.monotonic()-started
        shutil.copyfile(output, ART / output.name)
    (work / 'handwriting_build_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2), flush=True)
    if result != 2:
        raise RuntimeError('Native pen sequence validation failed; the shipped cache was not replaced')


if __name__ == '__main__':
    main()
