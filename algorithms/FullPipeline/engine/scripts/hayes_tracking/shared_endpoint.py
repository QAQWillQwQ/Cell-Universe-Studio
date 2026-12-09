"""Recheck an unsupported endpoint from a shared native observation using its TIFF."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from .assignment import containment
from .block_presence import score_block_presence
from .body_presence import score_body_presence
from .ellipsoid_contact import body_intersection


def _shared_source(body, baseline_cells):
    # IDs can change during downstream relinking. Require the exact unique
    # physical observation in the sealed baseline before using its source.
    matches = [c for c in baseline_cells if c['center_xyz'] == body['center_xyz']
               and c['shape_matrix'] == body['shape_matrix']]
    if len(matches) != 1:
        return None
    source = matches[0]
    group = source.get('shared_observation') or {}
    if not group.get('group_id') or len(source.get('source_candidate_ids', [])) != 1:
        return None
    pair = [c for c in baseline_cells if
            (c.get('shared_observation') or {}).get('group_id') == group['group_id']]
    if (len(pair) != 2 or any(c.get('event') != 'continuation' or
            c.get('source_candidate_ids') != source['source_candidate_ids'] for c in pair)):
        return None
    return source


def _unique_peak(image, cell, extent):
    center, shape = np.asarray(cell['center_xyz']), np.asarray(cell['shape_matrix'])
    radii = np.sqrt(np.diag(shape))
    # Search the existing evidence ROI, with the Gaussian's full four-sigma
    # support plus a neighboring voxel so the crop creates no peak at its edge.
    sigma = radii / 2
    padding = extent * radii + np.ceil(4 * sigma) + 1
    lo = np.maximum(np.floor(center - padding).astype(int), 0)
    hi = np.minimum(np.ceil(center + padding).astype(int) + 1, image.shape[::-1])
    crop = image[tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))]
    if not crop.size:
        return None
    smooth = gaussian_filter(crop.astype(float), sigma[::-1])
    neighbors = np.ones((3, 3, 3), dtype=bool)
    neighbors[1, 1, 1] = False
    peaks = np.argwhere(smooth > maximum_filter(smooth, footprint=neighbors, mode='nearest'))[:, ::-1] + lo
    offsets = peaks - center
    squared = np.einsum('ij,ji->i', offsets, np.linalg.solve(shape, offsets.T))
    inside = peaks[squared <= extent**2]
    return inside[0].tolist() if len(inside) == 1 else None


def _supported(image, trial, peers, spacing, extent):
    # Geometry selection saw the same TIFF. Charge the three fitted center
    # coordinates in addition to the two intensity coefficients. Keep all
    # six shape entries fixed. The block fit and CV are conditional diagnostics.
    cv = score_body_presence(image, trial, peers, spacing, extent, background_model='quadratic')
    block = score_block_presence(image, trial, peers, spacing, extent)
    if cv['status'] != 'scored' or block['status'] != 'scored':
        return False, dict(cv_status=cv['status'], block_status=block['status'])
    evidence = (block['twice_log_likelihood_gain'] - 5*np.log(block['blocks'])) / 2
    audit = dict(cv_gain=cv['cv_gain'], block_gain_mean=cv['block_gain_mean'],
                 block_gain_se=cv['block_gain_se'], fitted_center_log_evidence=float(evidence))
    return (cv['cv_gain'] > 0 and cv['block_gain_mean'] > 2 * cv['block_gain_se']
            and evidence > 0), audit


def review_shared_endpoints(tracked, baseline, proposed, volume_get, spacing, extent):
    """Return checked translations; abstain on ambiguous source, peak or ownership."""
    frames = {r['frame']: r['cells'] for r in tracked['frames']}
    native = {r['frame']: r['cells'] for r in baseline['frames']}
    incoming = {(e['to_frame'], e['to_cell_id']): e for e in tracked['edges']}
    outgoing = {(e['from_frame'], e['from_cell_id']) for e in tracked['edges']}
    base_edges = {(e['to_frame'], e['to_cell_id']): e for e in baseline['edges']}
    trials = defaultdict(dict)
    reviews = []
    for f, cid in sorted(proposed):
        edge = incoming.get((f, cid))
        if (not edge or edge['kind'] != 'continuation' or (f, cid) in outgoing
                or (f-1, edge['from_cell_id']) in proposed):
            continue
        cell = next(c for c in frames[f] if c['cell_id'] == cid)
        source = _shared_source(cell, native[f])
        if source is None:
            continue
        edge0 = base_edges.get((f, source['cell_id']))
        if not edge0 or edge0['kind'] != 'continuation':
            continue
        parent = next(c for c in frames[f-1] if c['cell_id'] == edge['from_cell_id'])
        prior = next(c for c in native[f-1] if c['cell_id'] == edge0['from_cell_id'])
        # A previous center may be refined downstream. Require its unchanged
        # tensor and a unique mutually containing prior, independently of IDs.
        matches = [c for c in native[f-1] if max(containment(parent, c)) <= 1.]
        if matches != [prior] or parent['shape_matrix'] != prior['shape_matrix']:
            continue
        peers = [p for p in frames[f] if p is not cell]
        audit = dict(frame=f, cell_id=cid, center_before=cell['center_xyz'],
                     baseline_id=source['cell_id'], baseline_parent_id=prior['cell_id'],
                     shared_group=source['shared_observation']['group_id'],
                     source_candidate_ids=source['source_candidate_ids'])
        reviews.append(audit)
        image = volume_get(f)
        peak = _unique_peak(image, cell, extent)
        if peak is None:
            audit['status'] = 'no_unique_peak'
            continue
        trial = dict(cell, center_xyz=peak)
        audit['peak_xyz'] = peak
        if any(body_intersection(trial, peer) for peer in peers):
            audit['status'] = 'occupied_peak'
            continue
        trials[f][cid] = trial
        audit['status'] = 'proposed'

    shifts = []
    for f, candidates in trials.items():
        collisions = {trial['cell_id'] for a,b in combinations(candidates.values(), 2)
                      if body_intersection(a, b) for trial in (a, b)}
        frame_reviews = [r for r in reviews if r['frame'] == f and r['status'] == 'proposed']
        for row in frame_reviews:
            if row['cell_id'] in collisions:
                row['status'] = 'competing_endpoint'
        candidates = {k: v for k,v in candidates.items() if k not in collisions}
        if not candidates:
            continue
        image = volume_get(f)
        scene = [candidates.get(c['cell_id'], c) for c in frames[f]]
        # Accept a simultaneous scene only if each new pose has support and
        # the recentered neighbors leave the other rejection decisions intact.
        valid = True
        for row in frame_reviews:
            cid = row['cell_id']
            if cid not in candidates:
                continue
            supported, row['evidence'] = _supported(image, candidates[cid],
                [p for p in scene if p['cell_id'] != cid], spacing, extent)
            valid = valid and supported
        for cell in scene:
            if not valid or cell['cell_id'] in candidates:
                continue
            score = score_body_presence(image, cell, [p for p in scene if p is not cell],
                                        spacing, extent, background_model='quadratic')
            rejected = score['status'] in ('scored', 'flat_image') and score['cv_gain'] <= 0
            if rejected != ((f, cell['cell_id']) in proposed):
                valid = False
        for row in frame_reviews:
            if row['cell_id'] not in candidates:
                continue
            row['status'] = 'recentered' if valid else 'scene_evidence_insufficient'
            if valid:
                shifts.append(dict(frame=f, cell_id=row['cell_id'], center_xyz=row['peak_xyz']))
    return dict(shifts=shifts, reviews=reviews, gt_access=False)
