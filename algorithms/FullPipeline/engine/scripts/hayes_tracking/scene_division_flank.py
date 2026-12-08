"""Check whether a putative daughter is the persistent flank of a tracked neighbor."""
from copy import deepcopy

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def _contains(body, point):
    offset = np.asarray(point) - body['center_xyz']
    return float(offset @ np.linalg.solve(body['shape_matrix'], offset)) <= 1.


def _measure(image, bodies, scales, spacing):
    """Measure both ellipsoids on the same voxels; abstain at crop or image edges."""
    centers = np.asarray([b['center_xyz'] for b in bodies])
    radii = np.sqrt([np.diag(b['shape_matrix']) for b in bodies])
    # Allow uphill paths beyond the two bodies. Keep a separate convolution halo.
    lo = np.floor((centers - 3 * radii).min(axis=0)).astype(int)
    hi = np.ceil((centers + 3 * radii).max(axis=0)).astype(int) + 1
    halo = np.ceil(4 * max(scales) / spacing).astype(int) + 1
    size = np.array(image.shape[::-1])
    origin = np.maximum(lo - halo, 0)
    end = np.minimum(hi + halo, size)
    if np.any(end <= origin):
        return None
    region = image[tuple(slice(l, h) for l, h in zip(origin[::-1], end[::-1]))]
    masks = []
    for center, radius, body in zip(centers, radii, bodies):
        if np.any(center - radius < origin + halo) or np.any(center + radius >= end - halo):
            return None
        lower = np.floor(center - radius).astype(int)
        upper = np.ceil(center + radius).astype(int) + 1
        slices = tuple(slice(l, h) for l, h in zip((lower-origin)[::-1], (upper-origin)[::-1]))
        delta = np.stack(np.indices(tuple((upper-lower)[::-1]))[::-1], axis=-1) + (lower-center)
        distance = np.einsum('...i,ij,...j->...', delta, np.linalg.inv(body['shape_matrix']), delta)
        mask = distance <= 1
        if not mask.any():
            return None
        masks.append((slices, mask))
    rows = []
    for scale in scales:
        blurred = gaussian_filter(region.astype(np.float32), (scale / spacing)[::-1])
        local_max = maximum_filter(blurred, size=3) == blurred
        if not np.isfinite(blurred).all():
            return None
        evidence = []
        for (slices, mask), center in zip(masks, centers):
            point = np.rint(center - origin).astype(int)[::-1].copy()
            while True:
                global_xyz = point[::-1] + origin
                if np.any(global_xyz <= origin + halo) or np.any(global_xyz >= end - halo - 1):
                    return None
                block = blurred[tuple(slice(i-1, i+2) for i in point)]
                top = block.max()
                # Tied peaks or directions do not establish a unique basin.
                best = np.argwhere(block == top)
                if len(best) != 1:
                    return None
                step = best[0] - 1
                if not step.any():
                    break
                point += step
            evidence.append(dict(peaks=int(np.count_nonzero(local_max[slices] & mask)),
                                 endpoint_xyz=(point[::-1] + origin).tolist()))
        rows.append(evidence)
    return rows


def persistent_flank(image, previous_image, parent, children, spacing, neighbors=()):
    """Return the surviving child only for an independently owned, persistent flank."""
    if len(children) != 2 or not neighbors:
        return None, {}
    spacing = np.asarray(spacing, dtype=float)
    origins = [i for i, c in enumerate(children) if _contains(parent, c['center_xyz'])
               and _contains(c, parent['center_xyz'])]
    if len(origins) != 1:
        return None, {}
    keep = origins[0]
    weak = 1 - keep
    if _contains(parent, children[weak]['center_xyz']) or _contains(children[keep], children[weak]['center_xyz']):
        return None, {}
    # Smooth at sub-body scales in calibrated units. The smaller body's short
    # semiaxis defines both scales, even for strongly anisotropic acquisitions.
    D = np.diag(spacing)
    short = min(np.sqrt(np.linalg.eigvalsh(D @ c['shape_matrix'] @ D)[0]) for c in children)
    scales = [short / 4, short / 2]
    present = _measure(image, children, scales, spacing)
    def has_one_body(rows, primary):
        return rows is not None and all(row[weak]['peaks'] == 0 and row[keep]['peaks'] == 1
            and _contains(primary, row[keep]['endpoint_xyz']) for row in rows)
    if not has_one_body(present, children[keep]):
        return None, {}
    shift = np.asarray(parent['center_xyz']) - children[keep]['center_xyz']
    projected = [dict(c, center_xyz=np.asarray(c['center_xyz']) + shift) for c in children]
    prior = previous_image() if callable(previous_image) else previous_image
    if prior is None or prior.shape != image.shape:
        return None, {}
    past = _measure(prior, projected, scales, spacing)
    if not has_one_body(past, parent):
        return None, {}
    # The second center must lead exclusively to the same measured neighbor
    # at every scale and date. A genuine new or ambiguous peak stays a division.
    owner_sets = [[i for i, pair in enumerate(neighbors)
                   if _contains(pair[t], row[weak]['endpoint_xyz'])]
                  for t, rows in enumerate((past, present)) for row in rows]
    if any(len(ids) != 1 for ids in owner_sets) or len({tuple(ids) for ids in owner_sets}) != 1:
        return None, {}
    owner = neighbors[owner_sets[0][0]][0]
    return keep, dict(previous=past, current=present, scales_physical=scales,
                      neighbor_id=owner['cell_id'], retained_index=keep)


def review_selected_division_flanks(image, previous_image, parents, candidates, chosen, spacing,
                                     score_option, *, protected_hypotheses=()):
    from hayes_tracking.scene_assignment import feasible_scene
    selected = list(chosen)
    fresh, reviews = [], []
    if previous_image is None or score_option is None:
        return selected, fresh, reviews
    neighbors = [(parents[o['parent_index']], o['cells'][0]) for o in chosen
                 if o.get('kind') in ('continuation', 'merge_correction') and len(o['cells']) == 1
                 and o.get('parent_index') is not None and o.get('source_indices')]
    for i, old in enumerate(chosen):
        if (old.get('kind') != 'division' or old['hypothesis_id'] in protected_hypotheses
                or old.get('shared_observation') or len(old['cells']) != 2):
            continue
        pi, sources = old['parent_index'], old['source_indices']
        keep, evidence = persistent_flank(image, previous_image, parents[pi], old['cells'], spacing, neighbors)
        if keep is None:
            continue
        body = old['cells'][keep]
        cell = dict(cell_id=parents[pi]['cell_id'], center_xyz=deepcopy(body['center_xyz']),
                    shape_matrix=deepcopy(body['shape_matrix']),
                    source_candidate_ids=[candidates[j]['cell_id'] for j in sources])
        terms, domain = score_option(pi, sources, [cell])
        if not terms.get('exact_full_roi') or not np.isfinite(terms['total']):
            continue
        hid = old['hypothesis_id'] + '_persistent_flank'
        replacement = dict(parent_index=pi, source_indices=list(sources), cells=[cell], terms=terms,
                           kind='merge_correction' if len(sources) > 1 else 'continuation',
                           hypothesis_id=hid, persistent_flank=dict(evidence, domain=domain))
        if not feasible_scene([replacement], [pi], sources, selected[:i] + selected[i+1:]):
            continue
        selected[i] = replacement
        fresh.append(replacement)
        reviews.append(dict(evidence, selected_before=old['hypothesis_id'], selected_after=hid, changed=True))
    return selected, fresh, reviews
