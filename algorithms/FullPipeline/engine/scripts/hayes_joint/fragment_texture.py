"""Image evidence for disconnected observations of a previously identified stationary light.

Both alternatives fit the same held-out raw voxels. An additional foreground
component must compete with fluctuations measured at that location during
the reference track. Scores support provisional labels, never lineage edits.
"""
from collections import defaultdict
from copy import deepcopy
import warnings

import numpy as np
from scipy.ndimage import map_coordinates

from hayes_tracking.contact_refinement import amplitude_fit


def _normalize(values):
    return (values - np.median(values)) / (np.std(values) or 1.)


def _power(matrix, exponent):
    values, axes = np.linalg.eigh(matrix)
    return (axes * values**exponent) @ axes.T


def _normal_reference(frames, family, volumes, spacing, extent, grid):
    axis = np.linspace(-extent, extent, grid)
    zz, yy, xx = np.meshgrid(axis, axis, axis, indexing='ij')
    unit = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    metric = np.diag(spacing)
    samples = defaultdict(list)
    for row in frames:
        members = [c for c in row['cells'] if c['cell_id'] in family]
        if not members:
            continue
        image = volumes.get(row['frame'])
        for c in members:
            root = _power(metric @ c['shape_matrix'] @ metric, .5)
            xyz = c['center_xyz'] + unit @ root / spacing
            inside = np.all((xyz >= 0) & (xyz <= np.array(image.shape[::-1])-1), axis=1)
            values = np.full(len(xyz), np.nan)
            if inside.any():
                sampled = map_coordinates(image, xyz[inside, ::-1].T, order=1, output=np.float64)
                values[inside] = _normalize(sampled)
            samples[c['cell_id']].append(values)
    if not samples:
        return None
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered', RuntimeWarning)
        representatives = [np.nanmedian(track, axis=0) for track in samples.values()]
        return np.nanmedian(representatives, axis=0).reshape(grid, grid, grid)


def _target_voxels(cell, image, spacing, extent, normal):
    center, shape = np.asarray(cell['center_xyz']), np.asarray(cell['shape_matrix'])
    width = np.sqrt(shape.diagonal()) * extent
    lo = np.maximum(0, np.floor(center-width).astype(int))
    hi = np.minimum(image.shape[::-1], 1+np.ceil(center+width).astype(int))
    if np.any(hi <= lo):
        return None
    z, y, x = np.mgrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    metric = np.diag(spacing)
    q = ((xyz-center)*spacing) @ _power(metric @ shape @ metric, -.5)
    selected = np.sum(q*q, axis=1) <= extent**2
    xyz, q = xyz[selected], q[selected]
    grid_xyz = (q + extent) * (len(normal)-1) / (2*extent)
    expected = map_coordinates(normal, grid_xyz[:, ::-1].T, order=1, mode='nearest')
    observed = image[tuple(xyz[:, ::-1].T)].astype(float)
    return xyz, observed, expected


def _heldout_difference(fixed, normal, observed, parity, index, counts):
    errors = []
    for design in (normal[:, None], fixed[:, None], np.column_stack((normal, fixed))):
        residual = np.zeros(len(observed))
        for fold in (0, 1):
            test = parity == fold
            weights, offset = amplitude_fit(design[~test], observed[~test])
            residual[test] = (observed[test] - offset - design[test] @ weights)**2
        errors.append(np.bincount(index, weights=residual)/counts)
    gain = errors[0] - errors[1]
    additional = errors[1] - errors[2]
    denominator = max(errors[1].mean(), np.finfo(float).eps)
    return gain, additional, float(additional.mean()/denominator), float(additional.std(ddof=1)/np.sqrt(len(additional))/denominator)


def _source_trial(target, anchor_frames, volumes, spacing):
    xyz, observed, normal = target
    rows = []
    valid = np.isfinite(normal)
    for f in anchor_frames:
        image = volumes.get(f)
        inside = np.all(xyz < image.shape[::-1], axis=1)
        if not inside.any():
            continue
        row = np.full(len(xyz), np.nan)
        row[inside] = _normalize(image[tuple(xyz[inside, ::-1].T)].astype(float))
        valid &= inside
        rows.append(row)
    if len(rows) < 3 or not valid.any():
        return None
    # The two-voxel block width uses the coarsest physical sampling direction.
    blocks = np.floor(xyz[valid]*spacing/(2*np.max(spacing))).astype(int)
    _, index = np.unique(blocks, axis=0, return_inverse=True)
    index = index.reshape(-1)
    parity = blocks.sum(axis=1) % 2
    counts = np.bincount(index)
    if len(counts) < 2 or np.unique(parity).size < 2:
        return None
    reference = np.array(rows)[:, valid]
    args = (parity, index, counts)
    gain, additional, relative, relative_se = _heldout_difference(
        np.median(reference, axis=0), normal[valid], observed[valid], *args)
    # Predict each known reference frame with the others. A mixed template
    # can also improve the fit to a confirmed stationary source.
    leave_one_out = [
        _heldout_difference(np.median(np.delete(reference, i, axis=0), axis=0),
                            normal[valid], row, *args)[2]
        for i, row in enumerate(reference)
    ]
    gain_se = gain.std(ddof=1)/np.sqrt(len(gain))
    additional_se = additional.std(ddof=1)/np.sqrt(len(additional))
    return dict(fixed_gain=float(gain.mean()), fixed_se=float(gain_se),
                additional_gain=float(additional.mean()), additional_se=float(additional_se),
                relative_additional=relative, relative_se=relative_se, reference_max=max(leave_one_out),
                blocks=len(counts), reference_frames=sorted(anchor_frames))


def _score_observation(key, f, target, references, volumes, spacing):
    if target is None:
        return None
    trials = []
    for anchor, frames in references.items():
        trial = _source_trial(target, sorted(frames), volumes, spacing)
        if trial is not None:
            trials.append(dict(trial, anchor=anchor))
    if not trials:
        return None
    best = max(trials, key=lambda r: r['fixed_gain'] - r['fixed_se'])
    consistent = (best['additional_gain'] <= best['additional_se'] or
                  best['relative_additional'] <= best['reference_max'])
    return dict(frame=f, cell_id=key, accepted=bool(best['fixed_gain'] > best['fixed_se'] and consistent), **best)


def _bracketed_observations(reports, edges):
    spans = defaultdict(dict)
    links = {(edge['from_frame'], edge['from_cell_id']) for edge in edges
             if edge['kind']=='continuation' and edge['from_cell_id']==edge['to_cell_id']
             and edge['to_frame']==edge['from_frame']+1}
    for row in reports:
        spans[row['cell_id'], row['anchor']][row['frame']] = row
    for (key, _), series in spans.items():
        supported = sorted(t for t,r in series.items() if r['accepted'])
        for left, right in zip(supported, supported[1:]):
            if right-left < 2 or any((t,key) not in links for t in range(left,right)):
                continue
            middle = [series.get(t) for t in range(left+1,right)]
            if any(r is None or r['fixed_gain'] <= r['fixed_se'] or
                   r['relative_additional']-r['relative_se'] > r['reference_max'] for r in middle):
                continue
            for r in middle:
                r.update(accepted=True, bracket=[left,right])


def annotate_fixed_fragments(lineage, manifest, volumes, *, corroborate=False):
    result = deepcopy(lineage)
    tracks, sources, fixed, labeled = defaultdict(dict), {}, set(), set()
    family = {edge[k] for edge in result['edges'] if edge['kind']=='division'
              for k in ('from_cell_id', 'to_cell_id')}
    for row in result['frames']:
        for cell in row['cells']:
            key = cell['cell_id']
            tracks[key][row['frame']] = cell
            if 'Abnormal Spheroid' in cell.get('cellLabels', []):
                labeled.add(key)
                if (cell.get('abnormal_review') or {}).get('model') == 'persistent fixed patch':
                    fixed.add(key)
            report = cell.get('abnormal_fragment_review') or {}
            if report.get('proposed_same_source'):
                sources[key] = {item['anchor'] for item in report['candidates']}
    eligible = {}
    for key in sources.keys() - (family | labeled):
        anchors = [a for a in sorted(sources[key] & (fixed-family))
                   if len(tracks[a]) >= 3 and tracks[a].keys().isdisjoint(tracks[key])]
        if anchors:
            eligible[key] = anchors
    if not eligible or not family:
        return result, []
    spacing = np.asarray(manifest['coordinate_system']['spacing_xyz'])
    extent = manifest['settings']['roi_extent_multiplier']
    normal = _normal_reference(result['frames'], family, volumes, spacing, extent, grid=15)
    if normal is None:
        return result, []
    targets, reports = {}, []
    for key in sorted(eligible):
        references = {a: set(tracks[a]) for a in eligible[key]}
        for f, cell in tracks[key].items():
            target = _target_voxels(cell, volumes.get(f), spacing, extent, normal)
            targets[key,f] = target
            row = _score_observation(key, f, target, references, volumes, spacing)
            if row is not None:
                reports.append(row)
    if corroborate:
        # Freeze the first pass. A candidate never supplies its own reference,
        # even indirectly through another newly classified candidate.
        independent = defaultdict(list)
        for r in reports:
            if r['accepted']:
                independent[r['anchor']].append((r['cell_id'], r['frame']))
        updated = []
        for r in reports:
            key, f = r['cell_id'], r['frame']
            references = {a: set(tracks[a]) for a in eligible[key]}
            for a, frames in references.items():
                frames.update(t for other,t in independent[a] if other != key and
                              tracks[other].keys().isdisjoint(tracks[key]))
            if any(len(frames) > len(tracks[a]) for a, frames in references.items()):
                revised = _score_observation(key, f, targets[key,f], references, volumes, spacing)
                if revised is not None:
                    r = revised
            updated.append(r)
        reports = updated
        _bracketed_observations(reports, result['edges'])
    for r in reports:
        if r['accepted']:
            cell = tracks[r['cell_id']][r['frame']]
            cell['cellLabels'] = [*cell.get('cellLabels', []), 'Abnormal Spheroid']
            cell['abnormal_review'] = dict(status='needs_review', model='recurring fixed fluorescence',
                                           anchor=r['anchor'], fixed_gain=r['fixed_gain'],
                                           relative_additional=r['relative_additional'])
            if 'bracket' in r:
                cell['abnormal_review']['bracket'] = r['bracket']
    return result, reports
