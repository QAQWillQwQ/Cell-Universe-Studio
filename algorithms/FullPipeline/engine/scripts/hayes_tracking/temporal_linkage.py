"""Recursive assignment using predictive motion and real 3D texture evidence.

Body geometry is fixed by the preceding temporal pass. Every daughter pair is
eligible; there is no distance or angle gate and no preference for a longer
axis alone. Event counts and daughter spread use past predictions, which can
be wrong. The current model assumes Gaussian daughter separation and Student t
motion. These assumptions need validation beyond the development sequence.
"""

from copy import deepcopy
from itertools import combinations
import time
import numpy as np
from .assignment import solve_options, selected_conflicts
from .temporal_evidence import (
    geometry_id,
    calibrate_appearance,
    appearance_cost,
    motion_posterior,
    motion_cost,
)


def body_covariance(cell, spacing_matrix):
    return spacing_matrix @ np.asarray(cell['shape_matrix']) @ spacing_matrix / 5


def event_parameters(frames, edges, spacing_matrix):
    counts = np.ones(3)
    births, exposure, spread = 1.0, 1, []
    for old, new in zip(frames[:-1], frames[1:]):
        parents = {c['cell_id']: c for c in old['cells']}
        children = {c['cell_id']: c for c in new['cells']}
        outgoing = {p: [] for p in parents}
        incoming = set()
        for edge in edges:
            if edge['to_frame'] == new['frame']:
                if edge['from_frame'] != old['frame']:
                    raise ValueError('Expected consecutive frame edges')
                outgoing[edge['from_cell_id']].append(edge['to_cell_id'])
                incoming.add(edge['to_cell_id'])
        births += len(set(children) - incoming)
        exposure += 1
        for pid, kids in outgoing.items():
            if len(kids) > 2:
                raise ValueError('More than two daughters for one parent')
            counts[len(kids)] += 1
            if len(kids) == 2:
                delta = (
                    spacing_matrix
                    @ (
                        np.asarray(children[kids[0]]['center_xyz'])
                        - children[kids[1]]['center_xyz']
                    )
                    / 2
                )
                spread.append(
                    float(
                        delta
                        @ np.linalg.solve(
                            body_covariance(parents[pid], spacing_matrix), delta
                        )
                    )
                    / 3
                )
    return dict(
        event_probabilities=(counts / counts.sum()).tolist(),
        birth_rate=births / exposure,
        division_scale=float(np.mean(spread)) if spread else 1.0,
        previous_divisions=len(spread),
    )


def gaussian_cost(delta, covariance):
    sign, determinant = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError('Daughter covariance must be positive definite')
    return 0.5 * (
        float(delta @ np.linalg.solve(covariance, delta))
        + determinant
        + 3 * np.log(2 * np.pi)
    )


def predictive_separation(delta, parent_covariance, quantization, model):
    """Marginalize uncertain daughter spread and maternal orientation.

    The scalar variance has one isotropic prior observation in parent body
    units. Each measured daughter pair contributes three spatial coordinates.
    Give equal prior weight to preserved orientation and unknown orientation.
    This is a model assumption, not a calibrated division probability.
    """
    n = model['previous_divisions']
    scale = (1 + n * model['division_scale']) / (1 + n)
    df = 3 * (1 + n)
    aligned = parent_covariance * scale
    spherical = np.eye(3) * (np.trace(aligned) / 3)
    costs = [motion_cost(delta, {'df': df, 'scale': cov + quantization})
             for cov in (aligned, spherical)]
    return float(np.log(2.) - np.logaddexp(-costs[0], -costs[1]))


def choose(parents, children, frames, edges, spacing_matrix, volume, affinities, frame,
           division_model='empirical_gaussian', continuation_support=None, reference_events=None):
    if division_model not in ('empirical_gaussian', 'predictive_separation'):
        raise ValueError(f'Unknown division model: {division_model}')
    model = event_parameters(frames, edges, spacing_matrix)
    motion = motion_posterior(frames, edges, spacing_matrix)
    model['motion_predictive'] = motion
    current = affinities[frame]
    appearance = calibrate_appearance(frames, edges, affinities, current)
    model['appearance_predictive'] = appearance
    drift = np.asarray(motion['location'])
    event = np.asarray(model['event_probabilities'])
    centers = [spacing_matrix @ np.asarray(c['center_xyz']) for c in children]
    # All explanations use the same bodies. Replacing a costly pair by one
    # continuation plus an independent origin preserves exactly the occupied
    # geometry and every ownership constraint. Discard only strictly worse
    # explanations, keeping numerical ties. This does not apply to shape fitting.
    birth_cost = float(np.log(volume) - np.log(model['birth_rate']))
    children_in_affinity = [current['children'].index(geometry_id(c)) for c in children]
    required = {(e['parent_index'], tuple(e['source_indices']), e['kind']) for e in (reference_events or [])}
    removed = 0
    options = []
    for pi, parent in enumerate(parents):
        mu = spacing_matrix @ np.asarray(parent['center_xyz']) + drift
        parent_cov = body_covariance(parent, spacing_matrix)
        quantization = spacing_matrix @ spacing_matrix / 12
        covariance = parent_cov * model['division_scale'] + quantization
        disappearance = dict(total=float(-np.log(event[0])))
        if continuation_support:
            weight = continuation_support.get(geometry_id(parent), 0.)
            if weight:
                disappearance['observed_continuation'] = float(np.log1p(weight))
                disappearance['total'] += disappearance['observed_continuation']
        options.append(
            dict(
                parent_index=pi,
                source_indices=[],
                cells=[],
                kind='disappearance',
                hypothesis_id=f'{pi}_death',
                terms=disappearance,
            )
        )
        parent_index = current['parents'].index(geometry_id(parent))
        appearances = [appearance_cost(current['values'][parent_index][j], appearance)
                       for j in children_in_affinity]
        single_costs = []
        for ci, child in enumerate(children):
            cost = -np.log(event[1]) + motion_cost(centers[ci] - mu, motion)
            cost += appearances[ci]
            single_costs.append(cost)
            if cost > disappearance['total'] + birth_cost + 1e-9 and (pi, (ci,), 'continuation') not in required:
                removed += 1
                continue
            options.append(
                dict(
                    parent_index=pi,
                    source_indices=[ci],
                    cells=[child],
                    kind='continuation',
                    hypothesis_id=f'{pi}_{ci}_continue',
                    terms=dict(total=float(cost), appearance_predictive=appearances[ci]),
                )
            )
        for ai, bi in combinations(range(len(children)), 2):
            a, b = centers[ai], centers[bi]
            half_separation = (a - b) / 2
            separation = (predictive_separation(half_separation, parent_cov, quantization, model)
                          if division_model == 'predictive_separation'
                          else gaussian_cost(half_separation, covariance))
            cost = (
                -np.log(event[2])
                + motion_cost((a + b) / 2 - mu, motion)
                + separation
                + 2 * np.log(2)
            )
            appearance_pair = appearances[ai] + appearances[bi]
            cost += appearance_pair
            alternative = min(disappearance['total'] + 2 * birth_cost,
                              single_costs[ai] + birth_cost, single_costs[bi] + birth_cost)
            if cost > alternative + 1e-9 and (pi, (ai, bi), 'division') not in required:
                removed += 1
                continue
            options.append(
                dict(
                    parent_index=pi,
                    source_indices=[ai, bi],
                    cells=[children[ai], children[bi]],
                    kind='division',
                    hypothesis_id=f'{pi}_{ai}_{bi}_divide',
                    terms=dict(total=float(cost), appearance_predictive=appearance_pair),
                )
            )
    for ci, child in enumerate(children):
        options.append(
            dict(
                parent_index=None,
                source_indices=[ci],
                cells=[child],
                kind='birth',
                hypothesis_id=f'birth_{ci}',
                terms=dict(total=birth_cost),
            )
        )
    reference_audit = []
    if required:
        by_parent = {pi: (indices, kind) for pi, indices, kind in required}
        owners = {ci: pi for pi, indices, _ in required for ci in indices}
        if len(by_parent) != len(required) or len(owners) != sum(len(ids) for _, ids, _ in required):
            raise ValueError('Topology needs review: reference events do not have unique ownership')
        allowed = []
        for option in options:
            pi, ids, kind = option['parent_index'], tuple(option['source_indices']), option['kind']
            conflict = ((pi in by_parent and (ids, kind) != by_parent[pi])
                        or any(ci in owners and owners[ci] != pi for ci in ids))
            if not conflict:
                allowed.append(option)
        for event in reference_events:
            signature = (event['parent_index'], tuple(event['source_indices']), event['kind'])
            preserved = next((o for o in allowed if (o['parent_index'], tuple(o['source_indices']), o['kind']) == signature), None)
            if preserved is None:
                raise ValueError('Topology needs review: reference event has no feasible option')
            alternatives = sorted((o for o in options if o['parent_index'] == event['parent_index']),
                                  key=lambda o: o['terms']['total'])[:3]
            reference_audit.append(dict(event=event, retained_cost=preserved['terms']['total'],
                                        statistical_alternatives=[dict(hypothesis_id=o['hypothesis_id'],
                                            kind=o['kind'], source_indices=o['source_indices'], terms=o['terms']) for o in alternatives],
                                        reason='Unchanged observed event retained; fixed geometry statistics supply no contrary topology evidence'))
        options = allowed
    chosen, solver = solve_options(parents, children, options)
    solver['reference_events'] = reference_audit
    solver['dominated_fixed_geometry_options'] = removed
    return chosen, solver, model


def reference_after_body_merges(geometry, reference, reports):
    """Carry unchanged event components through actual geometry merge evidence.

    repair_geometry returns bodies and accepted or rejected image comparisons.
    Only accepted comparisons release topology touching their original bodies.
    A division is released as a complete event, never as one daughter edge.
    This is not a fabricated permission flag: receipts must carry the observed
    source set and finite image saddle and registration uncertainty values.
    """
    result = deepcopy(geometry)
    old = {(r['frame'], c['cell_id']) for r in reference['frames'] for c in r['cells']}
    new = {(r['frame'], c['cell_id']) for r in geometry['frames'] for c in r['cells']}
    if new - old:
        raise ValueError('Topology needs review: unrecorded replacement body in geometry stage')
    affected, accepted = set(), []
    for report in reports:
        if report.get('merge') is not True:
            continue
        ids = report.get('source_ids', [])
        if len(ids) < 2 or len(set(ids)) != len(ids) or not all(
            np.isfinite(report.get(k, np.nan)) for k in ('saddle', 'registration_uncertainty')):
            raise ValueError('Topology needs review: incomplete geometry merge evidence')
        members = {(report['frame'], cid) for cid in ids}
        if not members <= old:
            raise ValueError('Topology needs review: merge source is absent from reference')
        affected.update(members)
        accepted.append(deepcopy(report))
    if not (old - new) <= affected:
        raise ValueError('Topology needs review: removed body has no accepted image comparison')
    groups = {}
    for edge in reference['edges']:
        groups.setdefault((edge['from_frame'], edge['from_cell_id']), []).append(edge)
    kept, released = [], []
    for group in groups.values():
        endpoints = {(e['from_frame'], e['from_cell_id']) for e in group}
        endpoints.update((e['to_frame'], e['to_cell_id']) for e in group)
        (released if endpoints & affected else kept).extend(deepcopy(group))
    if any((e['from_frame'], e['from_cell_id']) not in new or
           (e['to_frame'], e['to_cell_id']) not in new for e in kept):
        raise ValueError('Topology needs review: stale geometry reference edge')
    result['edges'] = kept
    result['reference_policy'] = 'incremental'
    result['topology_evidence'] = dict(source='joint_geometry_image_comparisons',
                                      accepted=accepted, released_reference_edges=released)
    return result


def reference_events_for_frame(lineage, frame, parents, children):
    """Bind upstream topology to the exact bodies passed to fixed geometry linking.

    A stage that changes body count or event topology must first produce updated
    edges from its own image evidence. Missing endpoints, ambiguous provenance,
    incomplete divisions and overlapping bodies are review errors. This helper
    never guesses a replacement or repairs a stale edge by nearest distance.
    """
    def indexed(cells, key, label):
        result = {}
        for i, cell in enumerate(cells):
            identity = key(cell)
            if identity in result:
                raise ValueError(f'Topology needs review: ambiguous {label} {identity}')
            result[identity] = i
        return result
    if 'edges' not in lineage:
        raise ValueError('Topology needs review: geometry stage omitted reference edges')
    previous = next(r['cells'] for r in lineage['frames'] if r['frame'] == frame - 1)
    current = next(r['cells'] for r in lineage['frames'] if r['frame'] == frame)
    old_ids = indexed(previous, lambda c: c['cell_id'], 'reference parent')
    new_ids = indexed(current, lambda c: c['cell_id'], 'reference child')
    parent_map = indexed(parents, geometry_id, 'parent geometry provenance')
    child_map = indexed(children, geometry_id, 'child geometry provenance')
    if set(parent_map) != set(old_ids) or set(child_map) != set(new_ids):
        raise ValueError('Topology needs review: reference bodies were removed or replaced')
    for source, mapping, actual in [(previous, parent_map, parents), (current, child_map, children)]:
        for cell in source:
            target = actual[mapping[cell['cell_id']]]
            if any(not np.array_equal(np.asarray(cell[k]), np.asarray(target[k]))
                   for k in ('center_xyz', 'shape_matrix')):
                raise ValueError('Topology needs review: reference geometry changed without updated evidence')
    groups, incoming = {}, set()
    for edge in lineage['edges']:
        if edge['to_frame'] != frame:
            continue
        pid, cid = edge['from_cell_id'], edge['to_cell_id']
        if edge['from_frame'] != frame - 1 or pid not in old_ids or cid not in new_ids:
            raise ValueError('Topology needs review: stale or nonconsecutive reference edge')
        if cid in incoming:
            raise ValueError('Topology needs review: a body has more than one incoming reference edge')
        incoming.add(cid)
        groups.setdefault(pid, []).append(edge)
    events = []
    for pid, group in sorted(groups.items()):
        kinds = {e['kind'] for e in group}
        if kinds == {'continuation'} and len(group) == 1:
            kind = 'continuation'
        elif kinds == {'division'} and len(group) == 2:
            kind = 'division'
        else:
            raise ValueError('Topology needs review: incomplete or invalid reference event')
        kids = [e['to_cell_id'] for e in group]
        events.append(dict(parent_index=parent_map[pid], source_indices=sorted(child_map[k] for k in kids),
                           kind=kind, reference_parent_id=pid, reference_child_ids=sorted(kids)))
    internal, _, _ = selected_conflicts([dict(cells=children)], [0])
    if internal:
        raise ValueError('Topology needs review: reference bodies are not geometrically feasible')
    return events


def link_sequence(lineage, manifest, affinities, on_frame=None, *, division_model='empirical_gaussian', continuation_evidence=None, reference_policy='legacy'):
    """Relink all frames, preserving geometry provenance for appearance lookup."""
    if reference_policy not in ('legacy', 'incremental'):
        raise ValueError('Unknown temporal reference policy')
    S = np.diag(manifest['coordinate_system']['spacing_xyz'])
    frames = [deepcopy(lineage['frames'][0])]
    if reference_policy == 'incremental':
        for cell in frames[0]['cells']:
            cell['geometry_source_id'] = cell['cell_id']
    edges, decisions = [], []
    serial = 1 + max(int(c['cell_id'].split('_')[-1]) for c in frames[0]['cells'])
    for record in lineage['frames'][1:]:
        started = time.monotonic()
        f = record['frame']
        parents = frames[-1]['cells']
        if f != frames[-1]['frame'] + 1:
            raise ValueError('Temporal linkage requires consecutive frames')
        children = [
            dict(
                center_xyz=c['center_xyz'],
                shape_matrix=c['shape_matrix'],
                geometry_source_id=c['cell_id'],
            )
            for c in record['cells']
        ]
        volume = float(
            np.prod(next(r['shape_zyx'] for r in manifest['frames'] if r['frame'] == f))
            * np.linalg.det(S)
        )
        support = {'continuation_support': continuation_evidence.get(f)} if continuation_evidence else {}
        reference = reference_events_for_frame(lineage, f, parents, children) if reference_policy == 'incremental' else None
        chosen, solver, model = choose(
            parents, children, frames, edges, S, volume, affinities, f, division_model,
            reference_events=reference, **support,
        )
        current = []
        for option in chosen:
            parent = (
                parents[option['parent_index']]
                if option['parent_index'] is not None
                else None
            )
            for ci in option['source_indices']:
                if option['kind'] == 'continuation':
                    cid, parent_id = parent['cell_id'], parent.get('parent_id')
                else:
                    cid = f'cell_{serial:05}'
                    serial += 1
                    parent_id = parent['cell_id'] if parent else None
                current.append(
                    dict(
                        children[ci],
                        cell_id=cid,
                        parent_id=parent_id,
                        event=option['kind'],
                        hypothesis_id=option['hypothesis_id'],
                    )
                )
                if parent:
                    edges.append(
                        dict(
                            from_frame=f - 1,
                            from_cell_id=parent['cell_id'],
                            to_frame=f,
                            to_cell_id=cid,
                            kind=option['kind'],
                        )
                    )
        if len(current) != len(children) or len({c['cell_id'] for c in current}) != len(
            current
        ):
            raise RuntimeError('Assignment did not preserve unique body ownership')
        internal, _, _ = selected_conflicts([dict(cells=current)], [0])
        if internal:
            raise RuntimeError('Assignment contains center containment conflicts')
        frames.append(dict(frame=f, cells=current))
        decisions.append(
            dict(
                frame=f,
                model=model,
                chosen=chosen,
                solver=solver,
                elapsed_seconds=time.monotonic() - started,
            )
        )
        if on_frame:
            on_frame(f, frames, edges, decisions)
    return dict(
        schema='hayes_temporal_lineage_v1',
        coordinate_system=manifest['coordinate_system'],
        frames=frames,
        edges=edges,
        decisions=decisions,
        gt_access=False,
        reference_policy=reference_policy,
        topology_evidence=deepcopy(lineage.get('topology_evidence')),
        geometry_mode='Fixed by preceding temporal pass',
        replay_available=False,
    )
