"""Offline review of unusual tracked light sources, using verified TIFF volumes.

Artifact proposals preserve all scientific geometry and links. The evidence score
compares a trajectory with other trajectories in this acquisition. It has not
been calibrated as a probability. Missing and short tracks can remain unscored.
"""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
import json

import numpy as np
from scipy.stats import multivariate_t

from hayes_tracking.ellipsoid_contact import body_intersection


FEATURES = ('log_contrast', 'log_volume', 'motion', 'isolation', 'correlation')


def _box(center, extent, shape_zyx):
    lo = np.clip(np.floor(center - extent).astype(int), 0, shape_zyx[::-1])
    hi = np.clip(np.ceil(center + extent).astype(int) + 1, 0, shape_zyx[::-1])
    return tuple(slice(int(a), int(b)) for a, b in zip(lo[::-1], hi[::-1]))


def _photometry(image, cell):
    center = np.asarray(cell['center_xyz'])
    matrix = np.asarray(cell['shape_matrix'])
    radius = 1.75 * np.sqrt(matrix.diagonal())
    box = _box(center, radius, image.shape)
    cut = image[box]
    if not cut.size:
        return None
    zz, yy, xx = np.ogrid[box]
    x, y, z = xx - center[0], yy - center[1], zz - center[2]
    inv = np.linalg.inv(matrix)
    rho = (inv[0, 0]*x*x + inv[1, 1]*y*y + inv[2, 2]*z*z
           + 2*(inv[0, 1]*x*y + inv[0, 2]*x*z + inv[1, 2]*y*z))
    core = cut[rho <= 1]
    shell = cut[(rho > 1) & (rho <= 1.75**2)]
    if not len(core) or not len(shell):
        return None
    contrast = np.quantile(core, .95) - np.median(shell)
    return {'log_contrast': float(np.log1p(max(0, contrast))),
            'log_volume': float(.5 * np.linalg.slogdet(matrix)[1])}


def _correlation(image, previous, center, matrix):
    if previous is None:
        return None
    shape = np.minimum(image.shape, previous.shape)
    box = _box(center, np.sqrt(matrix.diagonal()), shape)
    x = previous[box].astype(float).ravel()
    y = image[box].astype(float).ravel()
    if not len(x):
        return None
    x -= x.mean()
    y -= y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if denominator > 0:
        return float(np.arctanh(np.clip(np.sum(x*y) / denominator, -.999999, .999999)))
    return None


def _frame_rows(frame, image, previous_image, previous_centers, spacing):
    f = frame['frame']
    cells = frame['cells']
    coords = np.array([c['center_xyz'] for c in cells]).reshape(-1, 3) * spacing
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    rows = []
    for i, cell in enumerate(cells):
        row = _photometry(image, cell)
        if row is None:
            continue
        key = cell['cell_id']
        center = np.asarray(cell['center_xyz'])
        matrix = np.asarray(cell['shape_matrix'])
        motion = None
        if key in previous_centers and previous_centers[key][0] == f-1:
            step = np.linalg.norm((center - previous_centers[key][1]) * spacing)
            log_radius = (row['log_volume'] + np.log(np.prod(spacing))) / 3
            motion = float(np.log(np.hypot(step, .5)) - log_radius)
        previous_centers[key] = (f, center)
        row.update(frame=f, cell_id=key, motion=motion,
                   isolation=float(np.log1p(np.min(distances[i]))) if len(cells) > 1 else None,
                   correlation=_correlation(image, previous_image, center, matrix))
        rows.append(row)
    for feature in FEATURES:
        values = [r[feature] for r in rows if r[feature] is not None]
        median = np.median(values) if values else None
        for row in rows:
            row[feature + '_rel'] = float(row[feature] - median) if row[feature] is not None else None
    return rows


def _fixed_boxes(lineage, manifest):
    """Use the common field of view if Z depth changes between raw volumes."""
    records = {r['frame']: r for r in manifest['frames']}
    shapes = [records.get(f['frame'], {}).get('shape_zyx') for f in lineage['frames']]
    if any(shape is None or len(shape) != 3 or min(shape) < 1 for shape in shapes):
        raise ValueError('Artifact review requires a recorded 3D TIFF shape for every frame')
    shape = np.min(shapes, axis=0)
    tracks = defaultdict(list)
    for frame in lineage['frames']:
        for cell in frame['cells']:
            tracks[cell['cell_id']].append(cell)
    boxes = {}
    for key, cells in tracks.items():
        center = np.median([c['center_xyz'] for c in cells], axis=0)
        extent = 1.75 * np.sqrt(np.median([np.diag(c['shape_matrix']) for c in cells], axis=0))
        boxes[key] = _box(center, extent, shape)
    return boxes


def _shares_source(left, right):
    if left['cell_id'] == right['cell_id']:
        return True
    a = set(left.get('source_candidate_ids') or [])
    b = set(right.get('source_candidate_ids') or [])
    if a and b and a.intersection(b):
        return True
    a, b = left.get('geometry_source_id'), right.get('geometry_source_id')
    return a is not None and b is not None and a == b


def _mark_core(mask, box, cell):
    """Mark the existing ellipsoid core, using the same rho <= 1 as photometry."""
    center = np.asarray(cell['center_xyz'])
    matrix = np.asarray(cell['shape_matrix'])
    radius = np.sqrt(matrix.diagonal())
    origin = np.array([s.start for s in box][::-1])
    end = np.array([s.stop for s in box][::-1])
    lo = np.maximum(origin, np.floor(center-radius).astype(int))
    hi = np.minimum(end, np.ceil(center+radius).astype(int)+1)
    if np.any(hi <= lo):
        return
    z, y, x = np.ogrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    x, y, z = x-center[0], y-center[1], z-center[2]
    inv = np.linalg.inv(matrix)
    rho = (inv[0, 0]*x*x + inv[1, 1]*y*y + inv[2, 2]*z*z
           + 2*(inv[0, 1]*x*y + inv[0, 2]*x*z + inv[1, 2]*y*z))
    region = tuple(slice(int(a), int(b)) for a, b in zip((lo-origin)[::-1], (hi-origin)[::-1]))
    mask[region] |= rho <= 1


def _fixed_evidence_masks(lineage, boxes):
    """Keep fixed-window evidence belonging to the target rather than neighbors.

    Independent recorded identities are not proof of distinct biological cells.
    Shared candidate sources are excluded when available, and target core always
    wins if predicted shapes overlap. Only co-observed neighbors supply a mask.
    """
    tracks = defaultdict(list)
    for frame in lineage['frames']:
        for cell in frame['cells']:
            tracks[cell['cell_id']].append((cell, frame['cells']))
    masks, diagnostics = {}, {}
    for key, box in boxes.items():
        shape = tuple(s.stop-s.start for s in box)
        own = np.zeros(shape, dtype=bool)
        neighbor = np.zeros(shape, dtype=bool)
        for cell, others in tracks[key]:
            _mark_core(own, box, cell)
            for other in others:
                if not _shares_source(cell, other):
                    _mark_core(neighbor, box, other)
        # One spatial mask throughout comparison. A changing, zero-filled mask
        # would create artificial motion; preserving own core is conservative.
        keep = (~neighbor | own).ravel()
        masks[key] = keep
        diagnostics[key] = dict(window_voxels=int(keep.size),
                                retained_voxels=int(keep.sum()),
                                removed_neighbor_voxels=int((~keep).sum()),
                                own_core_voxels=int(own.sum()),
                                own_overlap_preserved=int((own & neighbor).sum()))
    return masks, diagnostics


def _measure(lineage, manifest, volume_get, fixed=True, diagnostics=None):
    """Read each frame once through the caller's hash-checked volume loader."""
    tracked = defaultdict(list)
    if not lineage['frames']:
        return tracked, {}
    spacing = np.asarray(manifest['coordinate_system']['spacing_xyz'])
    boxes = _fixed_boxes(lineage, manifest) if fixed else {}
    masks, support = _fixed_evidence_masks(lineage, boxes) if fixed else ({}, {})
    sums, counts = {}, defaultdict(int)
    previous, previous_centers = None, {}
    for frame in lineage['frames']:
        image = volume_get(frame['frame'])
        for row in _frame_rows(frame, image, previous, previous_centers, spacing):
            tracked[row['cell_id']].append(row)
        for key, box in boxes.items():
            vector = image[box].astype(float).ravel()[masks[key]].copy()
            if not len(vector):
                continue
            vector -= vector.mean()
            norm = np.linalg.norm(vector)
            if norm > 0:
                if key not in sums:
                    sums[key] = np.zeros_like(vector)
                sums[key] += vector / norm
                counts[key] += 1
        previous = image
    # Average correlation of all distinct pairs of frames in the fixed 3D box.
    signature = {k: float((np.linalg.norm(v)**2-counts[k]) / (counts[k]*(counts[k]-1)))
                 for k, v in sums.items() if counts[k] >= 2}
    if diagnostics is not None:
        for key, note in support.items():
            diagnostics[key] = dict(note, valid_texture_frames=counts[key],
                                    status='scored' if key in signature else
                                    'insufficient_texture_samples')
    return tracked, signature


def _robust_z(value, others):
    median = np.median(others)
    scale = 1.4826 * np.median(np.abs(np.asarray(others) - median))
    return float((value - median) / scale) if scale > 1e-9 else 0.


def _tail(z):
    # Directional half-Cauchy evidence relative to a Gaussian population.
    return min(100., .5*z*z - np.log1p(z*z) + np.log(2*np.sqrt(2/np.pi))) if z > 0 else -np.inf


def _score(rows, signatures):
    medians = {}
    for key, rr in rows.items():
        values = [[r[a+'_rel'] for r in rr if r[a+'_rel'] is not None] for a in FEATURES]
        if all(values):
            medians[key] = np.array([np.median(v) for v in values])
    if len(medians) < 4:
        return {}
    results = {}
    for key, values in medians.items():
        if key not in signatures:
            continue
        others = np.array([v for k, v in medians.items() if k != key])
        z = np.asarray([_robust_z(v, others[:, i]) for i, v in enumerate(values)])
        bright, size, motion, isolation, correlation = z
        modes = {'fixed atypical intensity': _tail(-motion) + _tail(abs(bright)) - np.log(2),
                 'faint small': _tail(-bright) + _tail(-size),
                 'fixed compact': _tail(-motion) + _tail(-size),
                 'isolated faint': _tail(isolation) + _tail(-bright),
                 'stable texture atypical intensity': _tail(correlation) + _tail(abs(bright)) - np.log(2)}
        name = max(modes, key=modes.get)
        n = len(rows[key])-1
        ntracks = len(medians)
        original = max(-1000., n/(n+1)*modes[name] - np.log(len(modes)*ntracks))
        fisher = lambda s: np.arctanh(np.clip(s, -.999999, .999999))
        other_signatures = [fisher(signatures[k]) for k in medians if k != key and k in signatures]
        if not other_signatures:
            continue
        zs = _robust_z(fisher(signatures[key]), other_signatures)
        static = max(_tail(zs) + _tail(abs(bright)) - np.log(2), _tail(zs) + _tail(-size))
        fixed_score = float(n/(n+1)*static - np.log(7*ntracks))
        other_score = original - np.log(7/5)
        score = float(max(fixed_score, other_score))
        results[key] = dict(relative_model_score=score, robust_z=z.tolist(),
                            mode='persistent fixed patch' if score > other_score else name,
                            proposed_abnormal=score > 0, frames=[r['frame'] for r in rows[key]],
                            static_signature=signatures[key], robust_z_static=float(zs))
    return results


def _flag_shared(lineage, evidence):
    for frame in lineage['frames']:
        candidates = [c for c in frame['cells'] if evidence.get(c['cell_id'], {}).get('proposed_abnormal')]
        for left, right in combinations(candidates, 2):
            delta = np.abs(np.asarray(left['center_xyz']) - right['center_xyz'])
            if np.any(delta > np.sqrt(np.diag(left['shape_matrix'])) + np.sqrt(np.diag(right['shape_matrix']))):
                continue
            if body_intersection(left, right):
                for candidate, other in ((left, right), (right, left)):
                    note = evidence[candidate['cell_id']]
                    if evidence[other['cell_id']]['relative_model_score'] >= note['relative_model_score']:
                        note.setdefault('intersects_stronger_candidate', []).append(
                            dict(frame=frame['frame'], other=other['cell_id']))


def _labels(cell):
    labels = cell.get('cellLabels') or []
    return json.loads(labels) if isinstance(labels, str) else labels


def annotate_artifact_tracks(lineage, manifest, volume_get):
    """Return a review copy of the lineage and its per-track evidence."""
    support = {}
    rows, signature = _measure(lineage, manifest, volume_get, diagnostics=support)
    evidence = _score(rows, signature)
    for key, note in evidence.items():
        note['fixed_window_support'] = support[key]
    _flag_shared(lineage, evidence)
    annotated = deepcopy(lineage)
    for frame in annotated['frames']:
        for cell in frame['cells']:
            note = evidence.get(cell['cell_id'])
            if not note or not note['proposed_abnormal']:
                continue
            if note.get('intersects_stronger_candidate'):
                cell['abnormal_review'] = dict(status='overlap_requires_review',
                                               conflicts=note['intersects_stronger_candidate'])
            else:
                labels = _labels(cell)
                if 'Abnormal Spheroid' not in labels:
                    cell['cellLabels'] = [*labels, 'Abnormal Spheroid']
                else:
                    cell['cellLabels'] = labels
                cell['abnormal_review'] = dict(status='needs_review', model=note['mode'],
                                               relative_evidence=note['relative_model_score'])
    return annotated, evidence


def _fragment_scores(rows, lineage, spacing):
    centers = {(f['frame'], c['cell_id']): np.asarray(c['center_xyz'])*spacing
               for f in lineage['frames'] for c in f['cells']}
    data = {k: np.array([np.r_[centers[r['frame'], k], r['log_contrast_rel'], r['log_volume_rel']]
                         for r in rr]) for k, rr in rows.items()}
    if len(data) < 4:
        return {}
    spans = {k: {r['frame'] for r in rr} for k, rr in rows.items()}
    seeds, reviewed = set(), set()
    for frame in lineage['frames']:
        for cell in frame['cells']:
            if 'Abnormal Spheroid' in _labels(cell):
                seeds.add(cell['cell_id'])
            if cell.get('abnormal_review'):
                reviewed.add(cell['cell_id'])
    floor = np.diag([*(spacing*spacing/12), 1./12, 1./12])
    reports = {}
    for key, obs in data.items():
        allowed = [a for a in sorted(seeds) if a in data and len(data[a]) >= 2
                   and not spans[a].intersection(spans[key])]
        if key in reviewed or key in seeds or not allowed:
            continue
        cohort = np.array([np.median(v, axis=0) for k, v in data.items() if k != key])
        location = np.median(obs, axis=0)
        base = np.cov(cohort.T) + floor
        background = multivariate_t.logpdf(location, loc=np.median(cohort, axis=0),
                                           shape=base, df=len(cohort)-1)
        support = []
        for anchor in allowed:
            z = data[anchor]
            covariance = ((len(z)-1)*np.cov(z.T) + base) / len(z) + floor
            density = multivariate_t.logpdf(location, loc=z.mean(axis=0),
                                            shape=covariance*(1+1/len(z)), df=len(z))
            support.append(dict(anchor=anchor, log_density_ratio=float(density-background)))
        winner = max(support, key=lambda item: item['log_density_ratio'])
        margin = float(winner['log_density_ratio'] - np.log(len(data)*len(allowed)))
        reports[key] = dict(margin=margin, proposed_same_source=margin > 0,
                            frames=sorted(spans[key]), candidates=support)
    return reports


def annotate_fragment_review(lineage, manifest, volume_get):
    """Suggest disconnected observations of a previously flagged source.

    This step records evidence for review only. It never assigns a biological
    relationship, a confirmed artifact category or a new observation.
    """
    rows, _ = _measure(lineage, manifest, volume_get, fixed=False)
    reports = _fragment_scores(rows, lineage, np.asarray(manifest['coordinate_system']['spacing_xyz']))
    annotated = deepcopy(lineage)
    for frame in annotated['frames']:
        for cell in frame['cells']:
            proposal = reports.get(cell['cell_id'])
            if proposal and proposal['proposed_same_source']:
                cell['abnormal_fragment_review'] = dict(status='needs_review', **proposal)
    return annotated, reports
