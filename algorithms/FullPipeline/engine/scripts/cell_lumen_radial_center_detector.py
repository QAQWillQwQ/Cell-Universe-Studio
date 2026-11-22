#!/usr/bin/env python3
"""Experimental native Cell Lumen detector with image-supported center refinement."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import tifffile

from cell_lumen_surface_detector import DIRECTIONS, _DESIGN, _FOLDS, _OCTANTS, radial_profile, write_shapes
from hayes_hierarchy_runtime import read_native_csv
from hayes_native_brightness_retry import dispatch, sha
from hayes_tracking.candidate_contact import separate_candidate_ellipsoids


def _fit(design, weights, use):
    weight = np.sqrt(weights[use])
    coefficients, _, rank, _ = np.linalg.lstsq(design[use] * weight[:, None], weight, rcond=None)
    if rank != design.shape[1]:
        return None
    xx, yy, zz, xy, xz, yz = coefficients[:6]
    quadratic = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if np.linalg.eigvalsh(quadratic)[0] <= 0:
        return None
    linear = coefficients[6:] if len(coefficients) == 9 else np.zeros(3)
    return quadratic, linear


def _radii(model):
    quadratic, linear = model
    a = np.einsum('ij,ij->i', DIRECTIONS @ quadratic, DIRECTIONS)
    b = DIRECTIONS @ linear
    return 2 / (b + np.sqrt(b*b + 4*a))


def supported_center(body, cells, image, spacing, extent):
    root, lengths, weights = radial_profile(body, cells, image, spacing, extent)
    valid = (weights > 0) & (lengths > 0) & np.isfinite(weights) & np.isfinite(lengths)
    centered = _DESIGN * lengths[:, None]**2
    translated = np.column_stack((centered, DIRECTIONS * lengths[:, None]))
    gain = np.zeros(len(weights))
    # Let the two models compete on octants excluded from their fits.
    for fold in (0, 1):
        train = valid & (_FOLDS != fold)
        test = valid & (_FOLDS == fold)
        if train.sum() < translated.shape[1] or not test.any():
            return None
        base, trial = _fit(centered, weights, train), _fit(translated, weights, train)
        if base is None or trial is None:
            return None
        gain[test] = (lengths[test] - _radii(base)[test])**2 - (lengths[test] - _radii(trial)[test])**2
    sectors = []
    for index in range(8):
        mask = valid & (_OCTANTS == index)
        if mask.any():
            sectors.append(np.average(gain[mask], weights=weights[mask]))
    if len(sectors) < 2 or np.mean(sectors) <= np.std(sectors, ddof=1) / np.sqrt(len(sectors)):
        return None
    model = _fit(translated, weights, valid)
    if model is None:
        return None
    quadratic, linear = model
    offset = -0.5 * np.linalg.solve(quadratic, linear)
    if np.linalg.norm(offset) >= 1:
        return None
    center = np.asarray(body['center_xyz']) + (root @ offset) / spacing
    if np.any(center < 0) or np.any(center > np.array(image.shape[::-1]) - 1):
        return None
    return center.tolist()


def refine_centers(cells, image, spacing, extent):
    spacing = np.asarray(spacing, dtype=float)
    if image.ndim != 3 or spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError('Expected a 3D volume with positive finite XYZ spacing')
    if not np.isfinite(extent) or extent <= 1:
        raise ValueError('The radial profile must extend beyond the native shell')
    fitted, changes = [], []
    for cell in cells:
        center = supported_center(cell, cells, image, spacing, extent)
        if center is None:
            fitted.append(cell)
        else:
            fitted.append(dict(cell, center_xyz=center))
            changes.append(dict(id=cell['cell_id'], before=cell['center_xyz'], after=center))
    separated, contacts, deferred = separate_candidate_ellipsoids(fitted)
    return separated, dict(center_changes=changes, separated_pairs=contacts, deferred_coincident_groups=deferred)


def detect(image_path, frame_dir, config, output):
    manifest = json.loads((frame_dir.parent.parent / 'manifest.json').read_text())
    if manifest['resources']['binary']['sha256'] != sha(Path(__file__)):
        raise ValueError('The manifest selected a different center detector')
    for filename, expected in {
        'cell_lumen_surface_detector.py': '73b360034ba87000d1a22370063c483cc59c8f5d221ea5db264eec0c37f2b860',
        'hayes_native_brightness_retry.py': 'd9881b919667a6d85e60af41950b0cc59a4e26e2a33b96e6e19f0b2d1b7c4966',
        'hayes_tracking/candidate_contact.py': '4587c202910067834ad90a9a2aea89768c96a92c462a3d8043df5d2c8de030a6',
    }.items():
        if sha(Path(__file__).parent / filename) != expected:
            raise ValueError(f'Unverified native detection dependency {filename}')
    raw_dir = frame_dir / 'native_before_center'
    raw_dir.mkdir()
    raw_csv = raw_dir / 'cells.csv'
    code = dispatch(image_path, raw_dir, config, raw_csv)
    if code:
        return code
    route = json.loads((raw_dir / 'native_route_receipt.json').read_text())
    attempt = 'default_attempt' if len(route['attempts']) == 2 else 'primary_attempt'
    log = (raw_dir / attempt / 'native.log').read_text()
    f = int(frame_dir.name.removeprefix('f'))
    cells, calibration = read_native_csv(raw_csv, log, f)
    spacing = manifest['coordinate_system']['spacing_xyz']
    extent = manifest['settings']['roi_extent_multiplier']
    fitted, details = refine_centers(cells, tifffile.imread(image_path), spacing, extent)
    with raw_csv.open(newline='') as stream:
        reader = csv.DictReader(stream)
        records, fields = list(reader), reader.fieldnames
    shifted = raw_dir / 'centers.csv'
    with shifted.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row, cell in zip(records, fitted, strict=True):
            row.update(zip('xyz', cell['center_xyz'], strict=True))
            writer.writerow(row)
    partial = output.with_suffix('.center.partial')
    write_shapes(shifted, partial, fitted, calibration)
    parsed, _ = read_native_csv(partial, log, f)
    for expected, actual in zip(fitted, parsed, strict=True):
        if expected['cell_id'] != actual['cell_id'] or expected['center_xyz'] != actual['center_xyz']:
            raise ValueError('Could not reproduce the center from the refined CSV')
        np.testing.assert_allclose(actual['shape_matrix'], expected['shape_matrix'], rtol=1e-8, atol=1e-8)
    details.update(input_sha256=sha(image_path), raw_csv_sha256=sha(raw_csv), refined_csv_sha256=sha(partial),
                   detector_sha256=sha(Path(__file__)), raw_count=len(cells), final_count=len(parsed),
                   spacing_xyz=spacing, roi_extent=extent, gt_reads=0, ml_used=False)
    (frame_dir / 'center_receipt.json').write_text(json.dumps(details, indent=2))
    partial.replace(output)
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 6 or sys.argv[1] != '--cell-lumen':
        raise SystemExit('Run this detector through its calibrated experimental hierarchy profile')
    raise SystemExit(detect(*(Path(arg).resolve() for arg in sys.argv[2:])))
