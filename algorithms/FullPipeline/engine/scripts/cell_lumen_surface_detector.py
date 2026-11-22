#!/usr/bin/env python3
"""Experimental Cell Lumen detector adapter for calibrated hierarchy sequences.

The native detector supplies all centers and initial ellipsoids. Surface fits
only modify shape. Both input CSV and the inference receipt remain beside the
refined CSV so an apparent improvement can be traced to the exact native run.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import tifffile

from hayes_hierarchy_runtime import read_native_csv
from hayes_joint.birth_shape import DIRECTIONS, _sample
from hayes_native_brightness_retry import dispatch, sha
from hayes_tracking.final_contact import separate_final_ellipsoids

_X, _Y, _Z = DIRECTIONS.T
_DESIGN = np.column_stack((_X**2, _Y**2, _Z**2, 2*_X*_Y, 2*_X*_Z, 2*_Y*_Z))
_OCTANTS = (DIRECTIONS > 0) @ np.array([1, 2, 4])
_FOLDS = np.array([int(group).bit_count() % 2 for group in _OCTANTS])
_NATIVE_ADAPTER_SHA256 = 'd9881b919667a6d85e60af41950b0cc59a4e26e2a33b96e6e19f0b2d1b7c4966'


def matrix_power(matrix, power):
    values, axes = np.linalg.eigh(matrix)
    if not np.all(np.isfinite(values)) or np.min(values) <= 0:
        raise ValueError('Surface fit requires a positive definite shape')
    return (axes * values**power) @ axes.T


def radial_profile(body, peers, image, spacing, extent):
    center = np.asarray(body['center_xyz'])
    metric = np.diag(spacing)
    root = matrix_power(metric @ body['shape_matrix'] @ metric, .5)
    rays = DIRECTIONS @ root
    raw_rays = rays / spacing
    radii = np.linalg.norm(rays, axis=1)
    fractions = np.linspace(0, extent, 49)
    r = fractions[None, :, None]
    step = (np.linalg.norm((rays / radii[:, None]) * spacing, axis=1) / radii)[:, None, None]
    inside = center + raw_rays[:, None, :] * np.maximum(0., r-step)
    outside = center + raw_rays[:, None, :] * (r+step)
    limit = np.array(image.shape[::-1]) - 1
    valid = np.all((inside >= 0) & (outside >= 0) & (inside <= limit) & (outside <= limit), axis=2)
    gradient = np.maximum(0., _sample(image, inside) - _sample(image, outside))
    own = np.exp(-.5 * fractions**2)
    total = np.broadcast_to(own, gradient.shape).copy()
    xyz = center + raw_rays[:, None, :] * r
    reach = np.sqrt(np.diag(body['shape_matrix']))
    for peer in peers:
        if peer is body:
            continue
        peer_radius = np.sqrt(np.diag(peer['shape_matrix']))
        if np.any(np.abs(center-peer['center_xyz']) > extent * (reach+peer_radius)):
            continue
        delta = xyz - peer['center_xyz']
        rho = np.einsum('...i,ij,...j->...', delta, np.linalg.inv(peer['shape_matrix']), delta)
        total += np.exp(-.5 * rho)
    weight = valid * gradient * own[None, :] / total
    mass = weight.sum(axis=1)
    location = np.divide(weight @ fractions, mass, out=np.zeros(len(rays)), where=mass > 0)
    spread = np.divide(
        np.sum(weight * (fractions-location[:, None])**2, axis=1), mass,
        out=np.ones(len(rays)), where=mass > 0,
    )
    precision = mass / (spread + (fractions[1]-fractions[0])**2 / 12)
    return root, location, precision


def deformation(coefficients):
    xx, yy, zz, xy, xz, yz = coefficients
    matrix = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    values, axes = np.linalg.eigh(matrix)
    return (axes * np.exp(2 * values)) @ axes.T


def surface_candidate(body, profile, calibration, spacing):
    root, radii, weight = profile
    valid = (radii > 0) & (weight > 0) & np.isfinite(weight)
    if np.count_nonzero(valid) < 2 * _DESIGN.shape[1]:
        return body
    targets = np.zeros(len(radii))
    targets[valid] = np.log(radii[valid] / calibration)
    weight = weight / weight[valid].mean()

    def fit(selection):
        scale = np.sqrt(weight[selection])
        return np.linalg.lstsq(_DESIGN[selection] * scale[:, None],
                               targets[selection] * scale, rcond=None)[0]

    gain = np.zeros(len(radii))
    for fold in (0, 1):
        train = valid & (_FOLDS != fold)
        test = valid & (_FOLDS == fold)
        if np.count_nonzero(train) < _DESIGN.shape[1] or np.linalg.matrix_rank(_DESIGN[train]) != _DESIGN.shape[1]:
            return body
        matrix = deformation(fit(train))
        log_radius = -.5 * np.log(np.einsum(
            'ij,jk,ik->i', DIRECTIONS[test], np.linalg.inv(matrix), DIRECTIONS[test]
        ))
        gain[test] = targets[test]**2 - (targets[test]-log_radius)**2
    sectors = []
    for sector in range(8):
        mask = valid & (_OCTANTS == sector)
        if mask.any():
            sectors.append(np.average(gain[mask], weights=weight[mask]))
    if len(sectors) < 2 or np.mean(sectors) <= np.std(sectors, ddof=1) / np.sqrt(len(sectors)):
        return body
    inv_metric = np.diag(1 / spacing)
    fitted = inv_metric @ root @ deformation(fit(valid)) @ root @ inv_metric
    return dict(body, shape_matrix=fitted.tolist())


def refine_shapes(cells, image, spacing, extent):
    """Fit a single image without lineage or GT. Retain every center and identity."""
    spacing = np.asarray(spacing, dtype=float)
    if image.ndim != 3 or spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError('Expected a 3D TIFF and three positive finite voxel spacings')
    if not np.isfinite(extent) or extent <= 1:
        raise ValueError('The surface measurement must extend beyond the current shell')
    profiles = [radial_profile(cell, cells, image, spacing, extent) for cell in cells]
    ratios = []
    for _, radii, weight in profiles:
        valid = (radii > 0) & (weight > 0)
        ratios.append(float(np.median(radii[valid])) if valid.any() else None)
    output = []
    changed = []
    for i, current in enumerate(cells):
        others = [r for j, r in enumerate(ratios) if i != j and r is not None]
        fitted = surface_candidate(current, profiles[i], np.median(others) if others else 1., spacing)
        if fitted is current:
            output.append(current)
            continue
        # The affine-invariant midpoint gives native and image geometry equal weight.
        H = np.asarray(current['shape_matrix'])
        root, inv_root = matrix_power(H, .5), matrix_power(H, -.5)
        midpoint = root @ matrix_power(inv_root @ fitted['shape_matrix'] @ inv_root, .5) @ root
        output.append(dict(current, shape_matrix=midpoint.tolist()))
        changed.append(current['cell_id'])
    separated, contacts = separate_final_ellipsoids(output)
    return separated, dict(surface_updates=changed, separated_pairs=contacts)


def write_shapes(native_csv, destination, cells, calibration):
    with native_csv.open(newline='') as stream:
        reader = csv.DictReader(stream)
        records, fields = list(reader), reader.fieldnames
    if not fields or len(records) != len(cells):
        raise ValueError('Native CSV row count changed')
    metric = np.diag([1., 1., calibration])
    for record, cell in zip(records, cells):
        if record['name'] != cell['native_name']:
            raise ValueError('A surface fit changed native row identity')
        values, axes = np.linalg.eigh(metric @ cell['shape_matrix'] @ metric)
        order = np.argsort(values)[::-1]
        axes = axes[:, order]
        if np.linalg.det(axes) < 0:
            axes[:, -1] *= -1
        angles = Rotation.from_matrix(axes).as_euler('xyz')
        for key, radius in zip(('majorRadius', 'bRadius', 'minorRadius'), np.sqrt(values[order])):
            record[key] = repr(float(radius))
        for key, angle in zip(('theta_x', 'theta_y', 'theta_z'), angles):
            record[key] = repr(float(angle))
    with destination.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def detect(image_path, frame_dir, config, output):
    # The hierarchy creates this manifest before starting its detector and
    # binds the actual image calibration, ROI settings and detector hash.
    manifest_path = frame_dir.parent.parent / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['resources']['binary']['sha256'] != sha(Path(__file__)):
        raise ValueError('The sequence manifest selected a different detector')
    if sha(Path(__file__).with_name('hayes_native_brightness_retry.py')) != _NATIVE_ADAPTER_SHA256:
        raise ValueError('Native brightness adapter differs from the verified source')
    spacing = manifest['coordinate_system']['spacing_xyz']
    extent = manifest['settings']['roi_extent_multiplier']
    raw_dir = frame_dir / 'native_before_surface'
    raw_dir.mkdir()
    raw_csv = raw_dir / 'cells.csv'
    rc = dispatch(image_path, raw_dir, config, raw_csv)
    if rc:
        return rc
    receipt = json.loads((raw_dir / 'native_route_receipt.json').read_text())
    attempt = 'default_attempt' if len(receipt['attempts']) == 2 else 'primary_attempt'
    log = (raw_dir / attempt / 'native.log').read_text()
    frame = int(frame_dir.name.removeprefix('f'))
    cells, calibration = read_native_csv(raw_csv, log, frame)
    refined, details = refine_shapes(cells, tifffile.imread(image_path), spacing, extent)
    temporary = output.with_suffix('.surface.partial')
    write_shapes(raw_csv, temporary, refined, calibration)
    parsed, _ = read_native_csv(temporary, log, frame)
    for old, new in zip(refined, parsed, strict=True):
        if old['cell_id'] != new['cell_id'] or old['center_xyz'] != new['center_xyz']:
            raise ValueError('Refined CSV changed a native center')
        np.testing.assert_allclose(old['shape_matrix'], new['shape_matrix'], rtol=1e-8, atol=1e-8)
    details.update(input_sha256=sha(image_path), raw_csv_sha256=sha(raw_csv),
                   refined_csv_sha256=sha(temporary), detector_sha256=sha(Path(__file__)),
                   raw_count=len(cells), final_count=len(parsed), spacing_xyz=spacing,
                   roi_extent=extent, gt_reads=0, ml_used=False)
    (frame_dir / 'surface_receipt.json').write_text(json.dumps(details, indent=2))
    temporary.replace(output)
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 6 or sys.argv[1] != '--cell-lumen':
        raise SystemExit('Run this detector through its calibrated experimental hierarchy profile')
    raise SystemExit(detect(*(Path(arg).resolve() for arg in sys.argv[2:])))
