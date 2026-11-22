"""Conditional whole-region evidence for moving a predicted division earlier.

The geometry already saw target voxels. Block validation only holds out the
amplitude fit; it is not independent validation of registration. The effective
block MDL penalty is an approximation, not a calibrated division probability.
No GT, absolute brightness gate, or frame-specific division rule is used.
"""

from copy import deepcopy
from itertools import product
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import nnls
from .assignment import selected_conflicts


def propose_pairs(frame, lineage, registrations):
    """Select feasible registered pairs from baseline future division families.

    Registration modes compete by normalized residual. The feasibility test is
    center containment, not a proof that two full surfaces do not intersect.
    No timing decision is made here.
    """
    current = next(r['cells'] for r in lineage['frames'] if r['frame'] == frame)
    families, modes = {}, {}
    for edge in lineage['edges']:
        if (
            edge['from_frame'] == frame
            and edge['to_frame'] == frame + 1
            and edge['kind'] == 'division'
        ):
            families.setdefault(edge['from_cell_id'], []).append(edge['to_cell_id'])
    for mode, rows in registrations.items():
        for row in rows:
            if row['success']:
                modes.setdefault(row['future_id'], []).append(dict(mode=mode, **row))
    result = []
    for parent, children in sorted(families.items()):
        if len(children) != 2:
            raise ValueError('A division must have exactly two daughters')
        others = [c for c in current if c['cell_id'] != parent]
        trials = []
        for left, right in product(
            modes.get(children[0], []), modes.get(children[1], [])
        ):
            cells = [left['cell'], right['cell']]
            options = [dict(cells=cells)] + [dict(cells=[c]) for c in others]
            _, _, conflicts = selected_conflicts(options, list(range(len(options))))
            related = [
                c for c in conflicts if c['left_option'] == 0 or c['right_option'] == 0
            ]
            trials.append(
                dict(
                    cells=cells,
                    child_ids=children,
                    modes=[left['mode'], right['mode']],
                    cost=float(
                        (
                            left['after']['normalized_mse']
                            + right['after']['normalized_mse']
                        )
                        / 2
                    ),
                    gains=[left['after']['gain'], right['after']['gain']],
                    child_costs=[
                        left['after']['normalized_mse'],
                        right['after']['normalized_mse'],
                    ],
                    compatible=not related,
                    conflicts=related,
                )
            )
        valid = [r for r in trials if r['compatible']]
        result.append(
            dict(
                parent=parent,
                children=children,
                trials=trials,
                proposal=min(valid, key=lambda r: r['cost']) if valid else None,
            )
        )
    return result


def compare_family(frame, family, frames, volumes, spacing):
    """Compare both future bodies with each body alone and two mother models."""
    key = dict(frame=frame, parent=family['parent'])
    if frame - 1 not in frames:
        return dict(key, unsupported='No preceding frame')
    previous = next(
        (c for c in frames[frame - 1] if c['cell_id'] == family['parent']), None
    )
    if previous is None:
        return dict(key, unsupported='No same mother identity in preceding frame')
    parent = next(c for c in frames[frame] if c['cell_id'] == family['parent'])
    pair = family['proposal']
    cells = [parent] + pair['cells']
    lo = np.maximum(
        np.floor(
            np.min(
                [
                    np.array(c['center_xyz'])
                    - 1.5 * np.sqrt(np.diag(c['shape_matrix']))
                    for c in cells
                ],
                axis=0,
            )
        )
        - 2,
        0,
    ).astype(int)
    hi = np.minimum(
        np.ceil(
            np.max(
                [
                    np.array(c['center_xyz'])
                    + 1.5 * np.sqrt(np.diag(c['shape_matrix']))
                    for c in cells
                ],
                axis=0,
            )
        )
        + 3,
        volumes[frame].shape[::-1],
    ).astype(int)
    z, y, x = np.mgrid[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]]
    xyz = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    target = volumes[frame][z, y, x].ravel().astype(float)
    scale = max(float(np.std(target)), np.finfo(float).eps)
    target = (target - np.median(target)) / scale
    cols = [window(xyz, c) for c in frames[frame] if c['cell_id'] != family['parent']]
    nuisance = np.column_stack(cols) if cols else np.empty((len(xyz), 0))
    nuisance = nuisance[:, nuisance.max(0) > np.finfo(float).eps]
    daughters = []
    for cid, cell in zip(family['children'], pair['cells']):
        source = next(c for c in frames[frame + 1] if c['cell_id'] == cid)
        daughters.append(
            texture(
                volumes[frame + 1],
                source,
                cell,
                xyz,
                [c for c in frames[frame + 1] if c['cell_id'] != cid],
            )
            / scale
        )
    scores = {
        'pair': score(np.column_stack([nuisance, *daughters]), target, xyz, spacing)
    }
    for j, col in enumerate(daughters):
        scores[f'single_future_{j}'] = score(
            np.column_stack([nuisance, col]), target, xyz, spacing
        )
    for label, deform in [('mother_translation', False), ('mother_affine', True)]:
        col = (
            texture(
                volumes[frame - 1],
                previous,
                parent,
                xyz,
                [c for c in frames[frame - 1] if c['cell_id'] != previous['cell_id']],
                deform,
            )
            / scale
        )
        scores[label] = score(np.column_stack([nuisance, col]), target, xyz, spacing)
    return dict(
        key,
        scores=scores,
        preferred=min(scores, key=lambda k: scores[k]['cv_nll']),
        roi=dict(lo=lo.tolist(), hi=hi.tolist(), voxels=len(xyz)),
        cells=pair['cells'],
        children=family['children'],
    )


def review_timing_case(case, frames, image_loader, spacing, *, extent=1.5):
    """Check event timing with the current mother as a spatial competitor.

    Future daughter texture may explain a mother's internal bright lobes. That
    alone cannot establish two independent bodies one frame earlier. This
    second comparison uses the same current voxels, neighbors and six declared
    spatial models for the retained mother and the proposed daughter pair.
    It is conditional model evidence, not independent registration validation.
    """
    from .scene_evidence import compare_scenes
    if 'scores' not in case or not evidence(case['scores'])['block_mdl_prefers_pair']:
        return dict(case, common_scene_evidence=dict(status='not_requested',
            reason='No supported timing change from the preceding texture comparison'))
    mothers=[c for c in frames[case['frame']] if c['cell_id']==case['parent']]
    if len(mothers)!=1:
        raise ValueError('Timing review requires one identifiable current mother')
    review=compare_scenes(image_loader(case['frame']),
        {'selected':mothers,'pair':case['cells']},
        [c for c in frames[case['frame']] if c['cell_id']!=case['parent']],
        spacing,extent=extent,selected_name='selected')
    return dict(case,common_scene_evidence=review)


def _timing_scene_acceptance(case):
    from .scene_evidence import MODELS
    review=case.get('common_scene_evidence')
    if not isinstance(review,dict):
        raise ValueError('A timing change lacks its required current-body scene review')
    models=review.get('model_reports',[])
    fatal={'resource_limit','fit_failed','invalid_input'}
    if review.get('status') in fatal or any(m.get('status') in fatal for m in models):
        raise RuntimeError('Timing scene review did not finish; event changes cannot be certified')
    complete=(len(models)==len(MODELS)
        and {(m.get('background'),m.get('template')) for m in models}==set(MODELS)
        and all(m.get('status')=='scored' for m in models))
    return bool(complete and review.get('status')=='selected'
                and review.get('selected_name')=='pair')


def retime(lineage, cases, *, require_scene_evidence=False):
    """Apply supported timing changes, keeping explicit rejection evidence.

    Earlier accepted changes may conflict with a later proposal. Such proposals
    are rejected explicitly rather than silently forcing overlapping bodies.
    """
    payload = deepcopy(lineage)
    decisions, accepted = [], []
    for case in cases:
        if 'scores' not in case:
            decisions.append(dict(case))
            continue
        decision = dict(
            frame=case['frame'],
            parent=case['parent'],
            children=case['children'],
            cells=case['cells'],
            **evidence(case['scores']),
        )
        decisions.append(decision)
        if not decision['block_mdl_prefers_pair']:
            decision['applied'] = False
            decision['reason'] = (
                'Single body evidence with complexity penalty preferred'
            )
            continue
        if require_scene_evidence:
            accept=_timing_scene_acceptance(case)
            decision['common_scene_evidence']=deepcopy(case['common_scene_evidence'])
            if not accept:
                decision.update(applied=False,
                    reason='Future texture improvement does not have complete six-model spatial support against the current mother; original event timing retained')
                continue
        f, parent = case['frame'], case['parent']
        now = next(r for r in payload['frames'] if r['frame'] == f)
        future = next(r for r in payload['frames'] if r['frame'] == f + 1)
        incoming = [
            e
            for e in payload['edges']
            if e['to_frame'] == f and e['to_cell_id'] == parent
        ]
        outgoing = [
            e
            for e in payload['edges']
            if e['from_frame'] == f and e['from_cell_id'] == parent
        ]
        valid = (
            len(incoming) == 1
            and incoming[0]['kind'] == 'continuation'
            and incoming[0]['from_cell_id'] == parent
            and len(outgoing) == 2
            and all(e['kind'] == 'division' for e in outgoing)
            and {e['to_cell_id'] for e in outgoing} == set(case['children'])
        )
        if not valid:
            decision.update(
                applied=False,
                reason='Baseline event changed or lacks a valid continuation',
            )
            continue
        old = [c for c in now['cells'] if c['cell_id'] != parent]
        new = []
        for cid, geometry in zip(case['children'], case['cells']):
            cell = deepcopy(next(c for c in future['cells'] if c['cell_id'] == cid))
            cell.update(
                geometry,
                event='division',
                hypothesis_id='temporal_event_block_mdl_' + parent,
            )
            new.append(cell)
        options = [dict(cells=new)] + [dict(cells=[c]) for c in old]
        _, _, conflicts = selected_conflicts(options, list(range(len(options))))
        if any(
            c['left_option'] == 0 or c['right_option'] == 0 for c in conflicts
        ) or set(case['children']) & {c['cell_id'] for c in old}:
            decision.update(
                applied=False,
                reason='Conflicting body ownership after earlier decisions',
            )
            continue
        now['cells'] = old + new
        payload['edges'] = [e for e in payload['edges'] if e not in incoming + outgoing]
        for cid in case['children']:
            payload['edges'].extend(
                [
                    dict(
                        from_frame=f - 1,
                        from_cell_id=parent,
                        to_frame=f,
                        to_cell_id=cid,
                        kind='division',
                    ),
                    dict(
                        from_frame=f,
                        from_cell_id=cid,
                        to_frame=f + 1,
                        to_cell_id=cid,
                        kind='continuation',
                    ),
                ]
            )
            next(c for c in future['cells'] if c['cell_id'] == cid)[
                'event'
            ] = 'continuation'
        decision.update(
            applied=True, reason='Pair evidence exceeds block complexity penalty'
        )
        accepted.append(dict(frame=f, parent=parent, children=case['children']))
    payload.pop('decisions', None)
    payload['temporal_timing'] = dict(
        accepted=accepted, gt_access=False, replay_available=False,
        requires_current_body_scene_review=bool(require_scene_evidence)
    )
    return payload, decisions


def window(x, c):
    d = x - c['center_xyz']
    return np.exp(
        -0.5 * np.einsum('ni,ij,nj->n', d, np.linalg.inv(c['shape_matrix']), d)
    )


def texture(volume, source, dest, xyz, neighbors, deform=False):
    delta = xyz - dest['center_xyz']
    if deform:
        # SPD square roots give a deterministic affine map; no eigenvector signs.
        def sqrt(m, inverse=False):
            v, V = np.linalg.eigh(m)
            return (V * (1 / np.sqrt(v) if inverse else np.sqrt(v))) @ V.T

        delta = (
            delta @ (sqrt(source['shape_matrix']) @ sqrt(dest['shape_matrix'], True)).T
        )
    coords = delta + source['center_xyz']
    own = window(coords, source)
    other = sum((window(coords, c) for c in neighbors), np.zeros(len(xyz)))
    w = own * own / np.maximum(own + other, np.finfo(float).tiny)
    values = map_coordinates(
        volume.astype(float),
        coords[:, ::-1].T,
        order=1,
        mode='nearest',
        prefilter=False,
    )
    # Source patch background, not a cell acceptance threshold.
    c = np.array(source['center_xyz'])
    e = 1.5 * np.sqrt(np.diag(source['shape_matrix']))
    lo = np.maximum(np.floor(c - e) - 2, 0).astype(int)
    hi = np.minimum(np.ceil(c + e) + 3, volume.shape[::-1]).astype(int)
    bg = float(np.median(volume[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]]))
    return np.maximum(values - bg, 0) * w


def score(X, y, xyz, spacing):
    blocks = np.floor(xyz * spacing / (2 * spacing.max())).astype(int)
    parity = blocks.sum(1) % 2
    rows = []
    for p in [0, 1]:
        a = parity == p
        b = ~a
        xm = X[a].mean(0)
        ym = y[a].mean()
        weights = nnls(X[a] - xm, y[a] - ym, maxiter=10000)[0]
        offset = ym - xm @ weights
        train = X[a] @ weights + offset - y[a]
        test = X[b] @ weights + offset - y[b]
        var = max(float(np.mean(train**2)), np.finfo(float).eps)
        block_ids, indices, counts = np.unique(
            blocks[b], axis=0, return_inverse=True, return_counts=True
        )
        voxel_nll = 0.5 * (np.log(2 * np.pi * var) + test**2 / var)
        sums = np.bincount(indices.ravel(), weights=voxel_nll, minlength=len(counts))
        rows.append(
            dict(
                test_nll=float(0.5 * np.mean(np.log(2 * np.pi * var) + test**2 / var)),
                test_mse=float(np.mean(test**2)),
                blocks=[
                    dict(
                        id=key.tolist(),
                        weight=float(0.5 * count / len(test)),
                        nll=float(total / count),
                    )
                    for key, count, total in zip(block_ids, counts, sums)
                ],
                training_variance=var,
                weights=weights.tolist(),
                offset=float(offset),
                train_voxels=int(a.sum()),
                test_voxels=int(b.sum()),
            )
        )
    return dict(
        cv_nll=float(np.mean([r['test_nll'] for r in rows])),
        cv_mse=float(np.mean([r['test_mse'] for r in rows])),
        folds=rows,
    )


def evidence(scores):
    single = min((k for k in scores if k != 'pair'), key=lambda k: scores[k]['cv_nll'])
    a = scores[single]
    b = scores['pair']
    left = {tuple(x['id']): x for f in a['folds'] for x in f['blocks']}
    right = {tuple(x['id']): x for f in b['folds'] for x in f['blocks']}
    assert left.keys() == right.keys()
    keys = sorted(left)
    w = np.array([left[k]['weight'] for k in keys])
    d = np.array([left[k]['nll'] - right[k]['nll'] for k in keys])
    assert np.allclose(w, [right[k]['weight'] for k in keys])
    assert np.isclose(w.sum(), 1)
    delta = float(w @ d)
    assert np.isclose(delta, a['cv_nll'] - b['cv_nll'])
    se = float(np.sqrt(np.sum(w * w * (d - delta) ** 2) / (1 - np.sum(w * w))))
    return dict(
        single_model=single,
        pair_improvement=delta,
        paired_block_standard_error=se,
        spatial_blocks=len(keys),
        effective_blocks=float(1 / (w @ w)),
        plain_prefers_pair=delta > 0,
        one_se_prefers_pair=delta > se,
        block_complexity_penalty=float(0.5 * np.log(1 / (w @ w)) / (1 / (w @ w))),
        block_mdl_prefers_pair=bool(delta > 0.5 * np.log(1 / (w @ w)) / (1 / (w @ w))),
    )
