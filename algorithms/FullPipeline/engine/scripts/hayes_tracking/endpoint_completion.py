"""Experimental completion of adjacent track ends, with fixed geometry.

This is not enabled by a stable preset. Original links are retained, including
any wrong ones. A motion mixture helps avoid censoring unusual displacements,
but can also connect already spurious detections. It does not classify objects.
No GT is read. Appearance descriptors must be supplied for the exact bodies;
the runtime caller is responsible for verifying their input hashes.
"""
from copy import deepcopy

import numpy as np
from scipy.optimize import linear_sum_assignment

from .temporal_evidence import (
    appearance_cost, calibrate_appearance, geometry_id,
    motion_cost, motion_posterior,
)
from .temporal_linkage import event_parameters


def mixed_motion_posterior(frames, edges, spacing_matrix):
    """Keep one initial prior pseudo-observation alongside selected-link fit.

    The 1/(n+1) mixture weight is a robustness assumption, not an exact
    Dirichlet process posterior or a calibrated biological probability.
    """
    model = deepcopy(motion_posterior(frames, edges, spacing_matrix))
    model['initial_component'] = motion_posterior(frames[:1], [], spacing_matrix)
    model['initial_weight'] = 1. / (1 + model['count'])
    return model


def mixed_motion_cost(delta, model):
    """Negative log of a mixture of normalized displacement densities."""
    initial = motion_cost(np.asarray(delta) + model['location'], model['initial_component'])
    weight = model['initial_weight']
    if weight == 1:
        return initial
    return float(-np.logaddexp(np.log1p(-weight) - motion_cost(delta, model),
                              np.log(weight) - initial))


def select_connections(cost_differences):
    """Choose unique endpoint pairs; zero-cost dummy assignments stay unlinked."""
    values = np.asarray(cost_differences, dtype=float)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError('Endpoint costs must be a finite matrix')
    n, m = values.shape
    matrix = np.zeros((n + m, n + m))
    matrix[:n, :m] = values
    rows, columns = linear_sum_assignment(matrix)
    return [(int(i), int(j)) for i, j in zip(rows, columns)
            if i < n and j < m and values[i, j] < 0]


def validate_graph(payload):
    frames = [f['frame'] for f in payload['frames']]
    if not frames or frames != list(range(frames[0], frames[-1] + 1)):
        raise ValueError('Endpoint completion needs consecutive frames')
    keys = [(f['frame'], c['cell_id']) for f in payload['frames'] for c in f['cells']]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate observation identity')
    observations, incoming, outgoing = set(keys), set(), {}
    for edge in payload['edges']:
        a = edge['from_frame'], edge['from_cell_id']
        b = edge['to_frame'], edge['to_cell_id']
        if a not in observations or b not in observations or b[0] != a[0] + 1 or b in incoming:
            raise ValueError('Invalid or conflicting lineage edge')
        incoming.add(b)
        outgoing.setdefault(a, []).append(edge['kind'])
    for kinds in outgoing.values():
        if kinds not in (['continuation'], ['division'], ['division', 'division']):
            raise ValueError('A parent must continue once or have up to two division edges')


def reidentify(payload):
    """Rebuild contiguous IDs and retain observation provenance after stitching."""
    validate_graph(payload)
    incoming = {(e['to_frame'], e['to_cell_id']): e for e in payload['edges']}
    mapping, serial = {}, 1
    for frame in payload['frames']:
        for cell in frame['cells']:
            key = frame['frame'], cell['cell_id']
            edge = incoming.get(key)
            parent = mapping[(edge['from_frame'], edge['from_cell_id'])] if edge else None
            if edge and edge['kind'] == 'continuation':
                cid, pid = parent
            else:
                cid, pid = f'cell_{serial:05d}', parent[0] if parent else None
                serial += 1
            mapping[key] = cid, pid
            cell['endpoint_source_id'] = key[1]
            cell['cell_id'], cell['parent_id'] = cid, pid
            cell['event'] = edge['kind'] if edge else (
                'initialization' if frame['frame'] == payload['frames'][0]['frame'] else 'birth')
    for edge in payload['edges']:
        edge['from_cell_id'] = mapping[edge['from_frame'], edge['from_cell_id']][0]
        edge['to_cell_id'] = mapping[edge['to_frame'], edge['to_cell_id']][0]
    validate_graph(payload)


def propose_connections(data, manifest, affinities, continuation_evidence=None):
    """Compare continuation with absence and birth using past predictions only.

    No existing division is reopened. New proposals are not fed back into the
    calibration history in this isolated completion pass. Geometry IDs in the
    input must refer to the supplied exact-body appearance descriptors.
    Continuation evidence uses tracked cell IDs from continuation_support;
    these are distinct from IDs identifying cached appearance geometry.
    """
    validate_graph(data)
    if data['coordinate_system'] != manifest['coordinate_system']:
        raise ValueError('Coordinate system mismatch')
    S = np.diag(manifest['coordinate_system']['spacing_xyz'])
    evidence = continuation_evidence or {}
    records = {r['frame']: r for r in manifest['frames']}
    added, audits = [], []
    for index, (old, new) in enumerate(zip(data['frames'][:-1], data['frames'][1:]), start=1):
        f = new['frame']
        edges = [e for e in data['edges'] if e['to_frame'] == f]
        outgoing = {e['from_cell_id'] for e in edges}
        incoming = {e['to_cell_id'] for e in edges}
        ends = [c for c in old['cells'] if c['cell_id'] not in outgoing]
        starts = [c for c in new['cells'] if c['cell_id'] not in incoming]
        if not ends or not starts:
            continue
        history = data['frames'][:index]
        past = [e for e in data['edges'] if e['to_frame'] < f]
        motion = mixed_motion_posterior(history, past, S)
        events = event_parameters(history, past, S)
        current = affinities[f]
        if (set(current['parents']) != {geometry_id(c) for c in old['cells']}
                or set(current['children']) != {geometry_id(c) for c in new['cells']}):
            raise ValueError('Appearance descriptors do not cover the exact observations')
        appearance = calibrate_appearance(history, past, affinities, current)
        volume = float(np.prod(records[f]['shape_zyx']) * np.linalg.det(S))
        birth = float(np.log(volume) - np.log(events['birth_rate']))
        pindex = {c: i for i, c in enumerate(current['parents'])}
        cindex = {c: i for i, c in enumerate(current['children'])}
        costs = np.empty((len(ends), len(starts)))
        candidates = []
        for pi, parent in enumerate(ends):
            death = -np.log(events['event_probabilities'][0]) + np.log1p(
                evidence.get(f, {}).get(parent['cell_id'], 0))
            for ci, child in enumerate(starts):
                delta = S @ np.subtract(child['center_xyz'], parent['center_xyz']) - motion['location']
                mc = mixed_motion_cost(delta, motion)
                ac = appearance_cost(current['values'][pindex[geometry_id(parent)]][cindex[geometry_id(child)]], appearance)
                cost = float(-np.log(events['event_probabilities'][1]) + mc + ac)
                costs[pi, ci] = cost - death - birth
                candidates.append(dict(parent=parent['cell_id'], child=child['cell_id'],
                    motion=mc, appearance=ac, continuation=cost,
                    absence_and_birth=float(death + birth), benefit=float(-costs[pi, ci])))
        selected = [dict(from_frame=f-1, from_cell_id=ends[i]['cell_id'], to_frame=f,
                         to_cell_id=starts[j]['cell_id'], kind='continuation')
                    for i, j in select_connections(costs)]
        added.extend(selected)
        audits.append(dict(frame=f, motion=motion, events=events, appearance=appearance,
                           candidates=candidates, selected=selected))
    result = deepcopy(data)
    result['edges'].extend(deepcopy(added))
    validate_graph(result)
    return added, audits
