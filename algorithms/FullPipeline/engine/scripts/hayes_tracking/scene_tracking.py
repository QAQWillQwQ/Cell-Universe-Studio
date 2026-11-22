"""Development tracking with both directions of nearest candidate coverage.

The versioned hierarchy runtime remains byte-identical for historical presets.
This explicit entry point retains its proposal fitting, solver and trace format,
using the runtime helpers directly. Only candidate coverage differs: in addition
to each detection's closest parent, every parent proposes its closest detection
(including exact ties) even outside the historical radius. The union defines one
fixed ROI before any score is computed. No GT, dataset ID or frame rule is used.

Nearest coverage is not complete matching: a true target can still be nonnearest.
A proposal may still be rejected by image scoring and the global assignment.
"""
import itertools
import numpy as np
from hayes_tracking.run_timing import span


def nearest_candidates(distances):
    values = np.asarray(distances, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError('Expected finite candidate distances')
    return np.flatnonzero(values == values.min()).tolist() if values.size else []


def physical_support_sources(parent, candidates, allowed, radius, spacing):
    """Intersect full candidate bodies with the existing physical search sphere.

    The sphere is expressed in raw coordinates using physical voxel spacing.
    Exact affine contact preserves rotation and anisotropy. Numerical tangency
    is retained and reported, rather than treated as evidence of separation.
    """
    from hayes_tracking.ellipsoid_contact import ellipsoid_contact
    spacing = np.asarray(spacing, dtype=float)
    if (spacing.shape != (3,) or not np.all(np.isfinite(spacing))
            or np.any(spacing <= 0) or not np.isfinite(radius) or radius <= 0):
        raise ValueError('Physical search requires positive finite radius and spacing')
    sphere = dict(center_xyz=parent['center_xyz'],
                  shape_matrix=np.diag((float(radius) / spacing) ** 2).tolist())
    accepted, records = [], []
    for index in allowed:
        contact = ellipsoid_contact(sphere, candidates[index])
        retained = contact['relation'] != 'separated'
        if retained:
            accepted.append(index)
        records.append(dict(source_index=index, retained_for_compound=retained,
                            contact=contact))
    return accepted, records


def nearest_pair_seed_scope(seeds, physical_indices, policy):
    """Separate single-target coverage from evidence for a compound event.

    Nearest supplementation is a correspondence proposal. It does not establish
    that a distant detection and a local detection belong to one division or
    merged observation. Physical support applies to compound source membership,
    not to the existence of a single detected body. Single-source image proposals retain their existing
    evidence path, including a locally generated internal pair.
    """
    if policy not in ('all_sources', 'physical_support'):
        raise ValueError('Unknown nearest_supplement_pair_scope')
    physical = set(physical_indices)
    allowed = []
    excluded = []
    for index, (kind, sources, bodies) in enumerate(seeds):
        compound = kind in ('division', 'merge_correction') and len(sources) > 1
        if policy == 'physical_support' and compound and not set(sources) <= physical:
            excluded.append(dict(seed_index=index, kind=kind, source_indices=list(sources)))
        else:
            allowed.append(index)
    return allowed, excluded


def proposal_coverage(settings):
    """Describe the effective proposal policy in manifests and input stamps."""
    policy = settings.get('nearest_supplement_pair_scope', 'all_sources')
    nearest_pair_seed_scope([], [], policy)
    return dict(
        schema='native_proposal_coverage_v2',
        correspondence='physical radius plus nearest coverage in both directions',
        nearest_supplement_pair_scope=policy,
        compound_sources=('all supplemented sources' if policy == 'all_sources'
                          else 'sources whose full 3D bodies intersect the original physical search sphere'),
        single_source_internal_split='preserved; generated from image evidence',
        forced_ancestry=False,
        limitations='Nearest correspondence does not establish a compound event. Physical support is a proposal scope, not proof of division; single-source internal divisions remain possible and require image review. A true target can still be nonnearest.')


def track_frame(rt, volume, previous, candidates, frame, trace, settings, spacing, next_id):
    pair_policy = settings.get('nearest_supplement_pair_scope', 'all_sources')
    # Validate even an empty frame, before it can produce a success artifact.
    nearest_pair_seed_scope([], [], pair_policy)
    hypotheses = []
    raw_winners = {}
    from hayes_tracking.hierarchy import extra_seeds
    parent_distances = (np.linalg.norm(
        (np.asarray([p['center_xyz'] for p in previous])[:, None, :]
         - np.asarray([c['center_xyz'] for c in candidates])[None, :, :]) * spacing, axis=2)
        if candidates and previous else np.empty((len(previous), len(candidates))))
    for pi, parent in enumerate(previous):
        with span('candidate_preparation', frame=frame, cell_id=parent['cell_id']):
            radius = rt.cell_radius(parent, spacing)
            center = np.asarray(parent['center_xyz'])
            distances = np.asarray([np.linalg.norm((np.asarray(c['center_xyz']) - center) * spacing) for c in candidates])
            allowed = [i for i, d in enumerate(distances) if d <= float(settings['search_radius_multiplier']) * radius]
            original_allowed = list(allowed)
            nearest = (np.flatnonzero(parent_distances[pi] == parent_distances.min(axis=0)).tolist()
                       if candidates else [])
            parent_nearest = nearest_candidates(distances)
            allowed = sorted(set(allowed) | set(nearest) | set(parent_nearest))
            trace.emit(frame=frame, cell_id=parent['cell_id'], kind='bidirectional_nearest_supplement',
                       hypothesis_id='coverage', previous=[parent], proposed=[], accepted=[],
                       cost_before=None, cost_after=None, terms={}, decision='evaluated',
                       reason='Both directions of nearest coverage supplement the physical search; these are proposals, not forced ancestry.',
                       original_indices=original_allowed, added_indices=sorted(set(allowed)-set(original_allowed)),
                       nearest_parent_indices=nearest, nearest_candidate_indices=parent_nearest)
            nearby = [candidates[i] for i in allowed]
            trace.emit(frame=frame, cell_id=parent['cell_id'], kind='candidate_search', hypothesis_id='search',
                       previous=[parent], proposed=[], accepted=[], cost_before=None, cost_after=None, terms={},
                       decision='evaluated', reason='Physical search domain determined before looking at residual costs',
                       search=dict(parent_equivalent_radius=radius, radius_multiplier=float(settings['search_radius_multiplier']),
                                   radius=radius * float(settings['search_radius_multiplier']), metric_spacing_xyz=spacing.tolist(),
                                   candidates=[dict(cell_id=c['cell_id'], distance=float(distances[i]), included=i in allowed) for i, c in enumerate(candidates)]))
            domain = rt.Domain(volume, parent, nearby, settings, spacing)
            seeds = []
            for ci in allowed:
                candidate = candidates[ci]
                # Both candidate geometry and previous body moved to candidate
                # location compete; single-body search is not limited to uniform scale.
                moved = rt.geometry(parent['cell_id'], candidate['center_xyz'], parent['shape_matrix'])
                seeds += [('continuation', [ci], [candidate]), ('continuation', [ci], [moved])]
            # Merge hypothesis consumes multiple independent detector peaks as ONE
            # body. Pair union and one-body moment competitor receive equal pulling.
            for left, right in itertools.combinations(allowed, 2):
                pair = [candidates[left], candidates[right]]
                seeds += [('division', [left, right], pair),
                          ('merge_correction', [left, right], [rt.combine(pair, parent['cell_id'])])]
            # Pure motion may recover detector dropouts, but cannot compete for a
            # real candidate invisibly; it is only proposed when none is in range.
            if not allowed:
                seeds.append(('unobserved_continuation', [], [parent]))
            seeds.extend(extra_seeds(rt, volume, parent, candidates,
                                     allowed, domain, spacing, trace, frame))
            compound_sources, support_contacts = (physical_support_sources(
                parent, candidates, allowed, radius * float(settings['search_radius_multiplier']), spacing)
                if pair_policy == 'physical_support' else (allowed, []))
            retained_seeds, excluded_seeds = nearest_pair_seed_scope(
                seeds, compound_sources, pair_policy)
            trace.emit(frame=frame, cell_id=parent['cell_id'], kind='nearest_pair_scope',
                       hypothesis_id='source_scope', previous=[parent], proposed=[], accepted=[],
                       cost_before=None, cost_after=None, terms={}, decision='evaluated',
                       reason='Nearest coverage remains available to every single-source proposal; compound source relations use the configured evidence scope.',
                       policy=pair_policy, physical_indices=original_allowed,
                       supplemented_indices=sorted(set(allowed)-set(original_allowed)),
                       compound_source_indices=compound_sources,
                       physical_support_contacts=support_contacts,
                       search_radius_physical=radius * float(settings['search_radius_multiplier']),
                       metric_spacing_xyz=spacing.tolist(),
                       retained_seed_count=len(retained_seeds),
                       excluded_seed_count=len(excluded_seeds),
                       excluded_source_combination_count=len({tuple(sorted(x['source_indices']))
                                                              for x in excluded_seeds}),
                       excluded_seeds=excluded_seeds)
        retained_seeds = set(retained_seeds)
        for si, (kind, indices, seed) in enumerate(seeds):
            if si not in retained_seeds:
                continue
            hid = f'f{frame:04}_{parent["cell_id"]}_{si:04}_{kind}'
            fitted, terms = rt.pull(domain, seed, trace, frame, parent, hid, settings)
            if kind == 'unobserved_continuation':
                terms['unobserved_penalty'] = float(settings['unobserved_penalty'])
                terms['total'] += terms['unobserved_penalty']
            hypothesis = dict(parent_index=pi, source_indices=indices, cells=fitted,
                              kind=kind, hypothesis_id=hid, terms=terms)
            hypotheses.append(hypothesis)
        eligible = [h for h in hypotheses if h['parent_index'] == pi]
        if eligible:
            raw_winners[parent['cell_id']] = min(eligible, key=lambda h: h['terms']['residual'])['hypothesis_id']
        rt.progress('tracking', frame, pi + 1, len(previous), f'Evaluated all hypotheses for {parent["cell_id"]}')
    chosen, solver = rt.solve_assignment(previous, candidates, hypotheses,
                                       float(settings['birth_cost']), float(settings['disappearance_cost']))
    chosen_ids = {h['hypothesis_id'] for h in chosen}
    cells, edges = [], []
    for hypothesis in chosen:
        pi = hypothesis['parent_index']
        parent = previous[pi] if pi is not None else None
        kind = hypothesis['kind']
        selected = []
        for child in hypothesis['cells']:
            if parent is not None and len(hypothesis['cells']) == 1:
                cid, parent_id = parent['cell_id'], parent.get('parent_id')
            else:
                cid, next_id = f'cell_{next_id:05}', next_id + 1
                parent_id = parent['cell_id'] if parent else None
            output = rt.geometry(cid, child['center_xyz'], child['shape_matrix'], parent_id=parent_id,
                              source_candidate_ids=[candidates[i]['cell_id'] for i in hypothesis['source_indices']],
                              event=kind, hypothesis_id=hypothesis['hypothesis_id'])
            if hypothesis.get('shared_observation'):
                output['shared_observation'] = hypothesis['shared_observation']
                output['source_candidate_ids'] = [candidates[i]['cell_id']
                    for i in hypothesis['shared_observation']['source_indices']]
            selected.append(output)
            cells.append(output)
            if parent is not None:
                edges.append(dict(from_frame=frame - 1, from_cell_id=parent['cell_id'],
                                  to_frame=frame, to_cell_id=cid, kind='division' if len(hypothesis['cells']) == 2 else 'continuation'))
        trace.emit(frame=frame, cell_id=parent['cell_id'] if parent else selected[0]['cell_id'],
                   kind='decision' if parent else 'birth', hypothesis_id=hypothesis['hypothesis_id'],
                   previous=[parent] if parent else [], proposed=hypothesis['cells'], accepted=selected,
                   cost_before=None, cost_after=hypothesis['terms']['total'], terms=hypothesis['terms'],
                   decision='accepted', reason=f'Global assignment chose {kind}; candidate ownership jointly enforced',
                   decision_kind=kind, global_assignment=solver,
                   shared_observation=hypothesis.get('shared_observation'),
                   source_candidate_ids=[candidates[i]['cell_id'] for i in hypothesis['source_indices']],
                   raw_residual_winner=raw_winners.get(parent['cell_id']) if parent else None)
    rejected_options = list(hypotheses)
    rejected_options += [dict(parent_index=pi, source_indices=[], cells=[], kind='disappearance',
                             hypothesis_id=f'{p["cell_id"]}_disappearance', terms=dict(total=float(settings['disappearance_cost'])))
                         for pi, p in enumerate(previous)]
    rejected_options += [dict(parent_index=None, source_indices=[ci], cells=[c], kind='birth',
                             hypothesis_id=f'{c["cell_id"]}_birth', terms=dict(total=float(settings['birth_cost'])))
                         for ci, c in enumerate(candidates)]
    for hypothesis in rejected_options:
        if hypothesis['hypothesis_id'] not in chosen_ids:
            parent = previous[hypothesis['parent_index']] if hypothesis['parent_index'] is not None else None
            trace.emit(frame=frame, cell_id=parent['cell_id'] if parent else hypothesis['cells'][0]['cell_id'], kind='decision', hypothesis_id=hypothesis['hypothesis_id'],
                       previous=[parent] if parent else [], proposed=hypothesis['cells'], accepted=[], cost_before=None,
                       cost_after=hypothesis['terms']['total'], terms=hypothesis['terms'], decision='rejected',
                       reason='Not selected by global assignment; local improvement alone does not establish lineage',
                       decision_kind=hypothesis['kind'])
    return cells, edges, next_id, dict(frame=frame, solver=solver, raw_residual_winners=raw_winners,
                                      chosen_hypotheses=sorted(chosen_ids), evaluated_hypotheses=len(hypotheses))
