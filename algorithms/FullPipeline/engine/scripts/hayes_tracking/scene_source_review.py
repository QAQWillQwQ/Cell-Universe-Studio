"""Review a fitted merger against independent measurements in consecutive TIFFs."""
from itertools import combinations

import numpy as np

from .assignment import selected_conflicts
from .ellipsoid_contact import ellipsoid_contact
from .final_contact import separate_final_ellipsoids
from .scene_component import _support
from .scene_completion import require_completed_scene_evidence
from .scene_source_basins import source_basin_proposal
from .scene_whole_basins import whole_basin_proposal
from .temporal_registration import Patch, cell_radius


def _overlap(a, b):
    delta = np.subtract(a['center_xyz'], b['center_xyz'])
    extent = np.sqrt(np.diag(a['shape_matrix'])) + np.sqrt(np.diag(b['shape_matrix']))
    return np.all(np.abs(delta) < extent) and ellipsoid_contact(a, b)['relation'] == 'intersecting'


def _register_previous(current, previous, body, others, settings, spacing):
    # Patch converts its target to float64. Limit that allocation to the
    # template window plus every translation allowed by the original search.
    spacing = np.asarray(spacing)
    center = np.asarray(body['center_xyz'])
    search = settings['search_radius_multiplier'] * cell_radius(body, spacing) / spacing
    margin = settings['roi_extent_multiplier'] * np.sqrt(np.diag(body['shape_matrix'])) + search + 4
    lo = np.maximum(0, np.floor(center - margin).astype(int))
    hi = np.minimum(current.shape[::-1], np.ceil(center + margin).astype(int) + 1)
    roi = tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))
    def local(c):
        return dict(c, center_xyz=np.subtract(c['center_xyz'], lo).tolist())
    fit = Patch(current[roi], previous[roi], local(body), [local(n) for n in others],
                spacing, settings).fit()
    fit['cell']['center_xyz'] = np.add(fit['cell']['center_xyz'], lo).tolist()
    return fit


def _previous_basins(current, previous, bodies, neighbors, sources, groups, settings, spacing):
    registered = []
    shifts = []
    for i, body in enumerate(bodies):
        others = neighbors + bodies[:i] + bodies[i + 1:]
        fit = _register_previous(current, previous, body, others, settings, spacing)
        if not fit['success']:
            raise RuntimeError(f"Prior image registration failed after {fit['nfev']} evaluations: {fit['message']}")
        if fit['after']['gain'] <= 0:
            return None
        registered.append(fit['cell'])
        shifts.append(np.subtract(fit['cell']['center_xyz'], body['center_xyz']))

    # A compact fitted core can truncate yesterday's contour after motion.
    # Measure both the transported core and its original native source windows.
    # Neither observation is allowed to change the current frame's geometry.
    native_windows = [None] * len(sources)
    for i, group in enumerate(groups):
        for k in group:
            native_windows[k] = dict(sources[k],
                center_xyz=np.add(sources[k]['center_xyz'], shifts[i]).tolist())
    valid = []
    for probes, expected in ((registered, [[i] for i in range(len(bodies))]),
                             (native_windows, groups)):
        prior = source_basin_proposal(previous, probes, spacing)
        if prior is None:
            continue
        by_group = {tuple(sorted(g)): j for j, g in enumerate(prior['source_groups'])}
        if set(by_group) != {tuple(sorted(g)) for g in expected}:
            continue
        order = [by_group[tuple(sorted(g))] for g in expected]
        peaks = [prior['peaks_xyz'][j] for j in order]
        ordered = [prior['bodies'][j] for j in order]
        if not selected_conflicts([dict(cells=ordered)], [0])[0]:
            valid.append((peaks, ordered))
    if not valid or any(peaks != valid[0][0] for peaks, _ in valid):
        return None
    return [ordered for _, ordered in valid]


def _owners(prior, parents, merge_parent, available):
    """Only assign continuing IDs with a unique reciprocal prior-frame match.

    An untracked image component may reappear as a parentless observation.
    A possible competing continuation cannot silently become a new birth.
    """
    distances = np.full((len(parents), len(prior)), np.inf)
    for i, parent in enumerate(parents):
        for j, body in enumerate(prior):
            delta = np.subtract(parent['center_xyz'], body['center_xyz'])
            p, q = np.asarray(parent['shape_matrix']), np.asarray(body['shape_matrix'])
            # A tracked center must be inside the independently remeasured
            # earlier lobe. An inflated parent's envelope alone proves nothing.
            if delta @ np.linalg.solve(q, delta) <= 1:
                distances[i, j] = delta @ np.linalg.solve(p + q, delta)
    owners = []
    for j in range(len(prior)):
        column = distances[:, j]
        if not np.isfinite(column).any():
            owners.append(None)
            continue
        i = int(np.argmin(column))
        if (i not in available or np.isclose(column, column[i], rtol=1e-10, atol=1e-12).sum() != 1
                or np.isclose(distances[i], column[i], rtol=1e-10, atol=1e-12).sum() != 1
                or np.argmin(distances[i]) != j):
            return None
        owners.append(i)
    return owners if merge_parent in owners else None


def _assess(proposal, row, merge, sources, neighbors, image, parents, settings,
            spacing, compare_scenes, previous_image, available):
    hid = merge['hypothesis_id']
    if not proposal:
        row['reason'] = 'Distinct local image peaks unavailable'
        return None
    bodies = [dict(body, cell_id=f'{hid}_lobe_{j}') for j, body in enumerate(proposal['bodies'])]
    if selected_conflicts([dict(cells=bodies)], [0])[0]:
        row['reason'] = 'Refitted bodies contain each other\'s centers'
        return None
    bodies, row['contact_projection'] = separate_final_ellipsoids(bodies)
    # Only new bodies are eligible for contact projection. Other selected
    # observations must keep their entire original extent.
    if any(_overlap(b, n) for b in bodies for n in neighbors):
        row['reason'] = 'Refitted body intersects another selected observation'
        return None
    metric = np.diag(spacing)
    if any(np.linalg.eigvalsh(metric @ b['shape_matrix'] @ metric).min()
           < settings['minimum_axis'] ** 2 for b in bodies):
        row['reason'] = 'Projected lobe below supported physical axis size'
        return None
    row.update(peaks_xyz=proposal['peaks_xyz'], source_groups=proposal['source_groups'],
               proposed_bodies=bodies)
    evidence = compare_scenes(image, {'selected': merge['cells'], 'lobes': bodies},
                              neighbors, spacing, extent=settings['roi_extent_multiplier'],
                              selected_name='selected', required_dominance=('lobes', 'selected'))
    require_completed_scene_evidence(evidence)
    row['image_evidence'] = evidence
    support = _support(evidence, 'lobes', len(bodies))
    row['positive_support'] = support
    if evidence.get('selected_name') != 'lobes' or not support['supported']:
        row['reason'] = 'Six models did not independently support the complete replacement'
        return None
    prior = _previous_basins(image, previous_image(), bodies, neighbors, sources,
                             proposal['source_groups'], settings, spacing)
    if prior is None:
        row['reason'] = 'Distinct prior image components could not be registered and remeasured'
        return None
    pi = merge['parent_index']
    assignments = [_owners(measurement, parents, pi, available) for measurement in prior]
    row['prior_measurements'] = [dict(centers=[b['center_xyz'] for b in measurement], owners=assignment)
                                 for measurement, assignment in zip(prior, assignments)]
    owners = assignments[0]
    if owners is None or any(other != owners for other in assignments):
        row['reason'] = 'Prior image does not resolve component ownership'
        return None
    return bodies, owners


def review_source_basins(image, parents, candidates, chosen, settings, spacing, compare_scenes,
                         score_option, previous_image, protected_hypotheses=()):
    """A multi-source merge can become continuations and unlinked observations.

    Native observations only seed the search. Require the existing six-model
    comparison to favor the refitted scene on identical voxels with all peers.
    Resolve geometry before temporal ownership. Never propose a division.
    """
    audit = dict(schema='persistent_image_basins_v1', gt_access=False, reviews=[],
                 changed=False, changed_count=0)
    if settings.get('merge_source_review') != 'persistent_image_basins':
        raise ValueError('Unknown merge source review policy')
    if previous_image is None or score_option is None:
        raise ValueError('Source review needs the previous TIFF and fixed pose scorer')
    protected = set(protected_hypotheses)
    deaths = {o['parent_index']: o for o in chosen if o['kind'] == 'disappearance'
              and o['hypothesis_id'] not in protected}
    proposals = []
    for merge in chosen:
        indices = merge['source_indices']
        if (merge['kind'] != 'merge_correction' or len(indices) < 2 or len(merge['cells']) != 1
                or merge.get('shared_observation') or merge['hypothesis_id'] in protected):
            continue
        hid = merge['hypothesis_id']
        row = dict(selected_before=hid, source_indices=list(indices), changed=False)
        audit['reviews'].append(row)
        sources = [candidates[i] for i in indices]
        neighbors = [c for o in chosen if o is not merge for c in o['cells']]
        available = {merge['parent_index'], *deaths}
        row['attempts'] = []
        for method in ('native_windows', 'whole_region'):
            proposal = (source_basin_proposal(image, sources, spacing) if method == 'native_windows'
                        else whole_basin_proposal(image, sources, spacing, merge['cells'][0], neighbors=neighbors))
            attempt = dict(method=method)
            row['attempts'].append(attempt)
            accepted = _assess(proposal, attempt, merge, sources, neighbors, image, parents, settings,
                               spacing, compare_scenes, previous_image, available)
            if accepted is not None:
                break
        else:
            row['reason'] = row['attempts'][-1]['reason']
            continue
        bodies, owners = accepted
        row['method'] = method
        replacements = []
        for j, (owner, body, group) in enumerate(zip(owners, bodies, proposal['source_groups'])):
            owned = [indices[k] for k in group]
            if owner is None:
                kind, terms = 'birth', dict(total=float(settings['birth_cost']))
            else:
                kind = 'continuation'
                terms, _ = score_option(owner, owned, [body])
            replacements.append(dict(hypothesis_id=f'{hid}_source_lobe_{j}', kind=kind,
                                     parent_index=owner, source_indices=owned, cells=[body], terms=terms))
        removed = {hid, *(deaths[p]['hypothesis_id'] for p in owners if p in deaths)}
        proposals.append((removed, replacements, row))
        row['owners'] = owners
    # Avoid order-dependent decisions on a shared disappearing parent or on
    # newly refitted solids which intersect across two candidate replacements.
    blocked = set()
    for (i, (left, a, _)), (j, (right, b, _)) in combinations(enumerate(proposals), 2):
        if left & right or any(_overlap(x['cells'][0], y['cells'][0]) for x in a for y in b):
            blocked.update((i, j))
    replacements_by_merge, removed, generated = {}, set(), []
    for i, (old, new, row) in enumerate(proposals):
        if i in blocked:
            row['reason'] = 'Competing restorations'
            continue
        removed.update(old)
        replacements_by_merge[row['selected_before']] = new
        generated.extend(new)
        row.update(changed=True, selected_after=[o['hypothesis_id'] for o in new],
                   reason='Independent image lobes recovered with prior-frame support')
    selected = []
    for option in chosen:
        hid = option['hypothesis_id']
        if hid in replacements_by_merge:
            selected.extend(replacements_by_merge[hid])
        elif hid not in removed:
            selected.append(option)
    audit.update(status='complete', changed=bool(generated), changed_count=len(replacements_by_merge))
    return selected, generated, audit
