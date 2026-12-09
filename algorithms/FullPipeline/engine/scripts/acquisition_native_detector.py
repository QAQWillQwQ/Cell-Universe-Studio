#!/usr/bin/env python3
"""Run a pinned native detector on square lateral pixels and return raw-grid geometry."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

import yaml


def verify_native_basis(log, expected):
    """Raw fallback shapes and final fitted shapes must use the same unit."""
    dataset = re.findall(r'^\[CellLumen Dataset\][^\n]*? effective_z_scaling=(\S+)', log, re.M)
    fits = [line for line in log.splitlines() if line.startswith('[CellLumen FinalImageShapeRefine] enabled=1 ')]
    scales = dataset.copy()
    for line in fits:
        match = re.search(r'\boutput_z_scale=(\S+)', line)
        if not match:
            raise ValueError('The native final shape fit did not report its axial scale.')
        scales.append(match[1])
    # Cell Lumen logs floats at six significant digits.
    if not dataset or not all(math.isclose(float(scale), expected, rel_tol=6e-6) for scale in scales):
        raise ValueError(f'Expected native Z scale {expected:g} for seeds and fitted ellipsoids, got {scales}.')


def resample_lateral_grid(source, destination, factors_xy):
    """Keep all original Z planes and align the first lateral voxel centers."""
    import numpy as np
    from scipy.ndimage import affine_transform
    import tifffile

    with tifffile.TiffFile(source) as tif:
        series = tif.series[0]
        nz, ny, nx = series.shape
        factors_yx = np.array(factors_xy[::-1])
        output_yx = tuple(math.ceil((n - 1) * factor) + 1 for n, factor in zip((ny, nx), factors_yx))
        byte_count = nz * math.prod(output_yx) * series.dtype.itemsize
        if byte_count + 65536 * nz > shutil.disk_usage(destination.parent).free:
            raise OSError(f'Not enough free space for the temporary calibrated TIFF ({byte_count:,} bytes).')
        if len(series.pages) == nz and tuple(series.pages[0].shape) == (ny, nx):
            planes = (page.asarray() for page in series.pages)
        else:
            planes = iter(series.asarray())
        inverse = np.diag(1 / factors_yx)
        transformed = (affine_transform(plane, inverse, output_shape=output_yx,
                                        order=1, mode='nearest', prefilter=False) for plane in planes)
        tifffile.imwrite(destination, transformed, shape=(nz, *output_yx), dtype=series.dtype,
                         photometric='minisblack', metadata=None, bigtiff=byte_count > 2**32 - 2**25)
    return [nz, *output_yx]


def restore_acquisition_csv(native_csv, destination, factors_xy):
    """Transform centers and rotated ellipsoids into the source's original lateral pixel grid."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    radius_keys = ('majorRadius', 'bRadius', 'minorRadius')
    angle_keys = ('theta_x', 'theta_y', 'theta_z')
    inverse = np.array([1 / factors_xy[0], 1 / factors_xy[1], 1.0])
    with native_csv.open(encoding='utf-8-sig', newline='') as src, destination.open('w', newline='') as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            for axis, factor in zip(('x', 'y'), factors_xy):
                row[axis] = float(row[axis]) / factor
            radii = np.array([float(row[key]) for key in radius_keys])
            angles = [float(row.get(key) or 0) for key in angle_keys]
            if any(angles):
                axes = inverse[:, None] * Rotation.from_euler('xyz', angles).as_matrix() * radii
                basis, radii, _ = np.linalg.svd(axes)
                if np.linalg.det(basis) < 0:
                    basis[:, -1] *= -1
                row.update(zip(angle_keys, Rotation.from_matrix(basis).as_euler('xyz')))
            else:
                radii *= inverse
            row.update(zip(radius_keys, radii))
            writer.writerow(row)


def run(raw, folder, config, target):
    acquisition = yaml.safe_load(config.read_text())['acquisition_detector']
    factors = acquisition['factors_xyz']
    if len(factors) != 3 or not all(math.isfinite(v) and v >= 1 for v in factors):
        raise ValueError(f'Invalid native grid factors: {factors}')
    binding = acquisition['delegate']
    engine = Path(__file__).resolve().parents[1]
    uri = binding['path']
    if not uri.startswith('celluniverse://'):
        raise ValueError('The calibrated detector needs a pinned local detector.')
    delegate = (engine / uri.removeprefix('celluniverse://')).resolve()
    if not delegate.is_relative_to(engine) or delegate == Path(__file__).resolve():
        raise ValueError('Invalid calibrated detector path.')
    with delegate.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != binding['sha256']:
            raise ValueError('The pinned detector changed.')
    command = [sys.executable, '-B', str(delegate)] if delegate.suffix == '.py' else [str(delegate)]
    with tempfile.TemporaryDirectory(prefix='acquisition-grid-', dir=folder) as temporary:
        work = Path(temporary)
        native_csv = work / 'native-output.csv'
        image = raw
        shape = None
        if factors[:2] != [1., 1.]:
            grid_dir = work / 'TIFF'
            grid_dir.mkdir()
            image = grid_dir / raw.name
            shape = resample_lateral_grid(raw, image, factors[:2])
        with tempfile.TemporaryFile(mode='w+', dir=folder) as stdout:
            child = subprocess.Popen([*command, '--cell-lumen', str(image), str(folder), str(config), str(native_csv)],
                                     stdout=stdout, stderr=subprocess.STDOUT)
            previous = signal.signal(signal.SIGTERM, lambda signum, frame: child.send_signal(signum))
            try:
                code = child.wait()
            finally:
                signal.signal(signal.SIGTERM, previous)
            stdout.seek(0)
            log = stdout.read()
        print(log, end='', flush=True)
        if code:
            return code if code > 0 else 128 - code
        verify_native_basis(log, factors[2])
        pending = work / 'raw-grid-output.csv'
        if image == raw:
            native_csv.replace(pending)
        else:
            restore_acquisition_csv(native_csv, pending, factors[:2])
        pending.replace(target)
        print('[Acquisition geometry] ' + json.dumps(dict(factors_xyz=factors, native_shape_zyx=shape,
                                                          source_offset_xy=[0., 0.], csv_grid='original TIFF')))
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 6 or sys.argv[1] != '--cell-lumen':
        raise SystemExit('Expected --cell-lumen TIFF output_dir config output_csv')
    raise SystemExit(run(*(Path(value).resolve() for value in sys.argv[2:])))
