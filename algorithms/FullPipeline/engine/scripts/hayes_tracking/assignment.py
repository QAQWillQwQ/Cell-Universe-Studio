"""Joint assignment with exact center containment exclusions.

No GT. Ellipsoid centers and tensors use the same coordinate frame. This is a
user-requested geometric exclusion, not proof that biological cells cannot
overlap in projection or that approximate ellipsoids have exact boundaries.
"""
import time
import hashlib
import json
import math
import os
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack


def containment(a, b):
    """Squared ellipsoid distance of a's center in b, plus reverse."""
    delta = np.asarray(a['center_xyz'], dtype=float) - np.asarray(b['center_xyz'], dtype=float)
    qa = float(delta @ np.linalg.solve(np.asarray(a['shape_matrix'], dtype=float), delta))
    qb = float(delta @ np.linalg.solve(np.asarray(b['shape_matrix'], dtype=float), delta))
    return qa, qb


def body_conflict(a, b):
    qa, qb = containment(a, b)
    return qa <= 1. or qb <= 1.


def selected_conflicts(options, chosen):
    internal, external = set(), set()
    details = []
    for k, i in enumerate(chosen):
        bodies = options[i]['cells']
        for a in range(len(bodies)):
            for b in range(a + 1, len(bodies)):
                qa, qb = containment(bodies[a], bodies[b])
                if min(qa, qb) <= 1.:
                    internal.add(i)
                    details.append(dict(left_option=i, right_option=i, left_body=a, right_body=b,
                                        squared_distances=[qa, qb], internal=True))
        for j in chosen[k + 1:]:
            for a, left in enumerate(bodies):
                for b, right in enumerate(options[j]['cells']):
                    qa, qb = containment(left, right)
                    if min(qa, qb) <= 1.:
                        external.add((min(i,j), max(i,j)))
                        details.append(dict(left_option=i, right_option=j, left_body=a, right_body=b,
                                            squared_distances=[qa, qb], internal=False))
    return internal, external, details


def shared_constraints(parents, candidates, options):
    """Couple every member of a shared observation and consume its token once.

    Geometry variants may compete within a group. A group with proposals for
    only some declared members is unavailable, never a singleton observation.
    No lineage or image support is inferred by these bookkeeping constraints.
    """
    groups = {}
    for index, option in enumerate(options):
        shared = option.get('shared_observation')
        if shared is None:
            continue
        if not isinstance(shared, dict):raise ValueError('Invalid shared observation')
        group = shared.get('group_id'); members = shared.get('parent_indices'); sources = shared.get('source_indices')
        if (not isinstance(group, str) or not group or not isinstance(members, list) or len(members) != 2
                or any(type(p) is not int or not 0 <= p < len(parents) for p in members)
                or len(set(members)) != len(members) or not isinstance(sources, list) or len(sources) != 1
                or any(type(c) is not int or not 0 <= c < len(candidates) for c in sources)):
            raise ValueError('Shared observations require two distinct parents and one real source')
        owned = option.get('source_indices')
        if (type(option.get('parent_index')) is not int or option.get('parent_index') not in members or option.get('kind') not in ('continuation','merge_correction')
                or len(option.get('cells', [])) != 1 or not isinstance(owned, list)
                or any(type(c) is not int for c in owned) or len(set(owned)) != len(owned) or not set(owned) <= set(sources)):
            raise ValueError('Invalid shared observation member option')
        signature = (tuple(sorted(members)), tuple(sources))
        if group in groups and groups[group]['signature'] != signature:
            raise ValueError('Conflicting shared observation group metadata')
        item = groups.setdefault(group, dict(signature=signature, entries=[]))
        item['entries'].append(index)
    rows=[]; cols=[]; values=[]; row=0; audit=[]
    for group, item in sorted(groups.items()):
        members, sources = item['signature']; indices = item['entries']; first=members[0]
        # Equal member selection counts, each already bounded to at most one
        # by the ordinary exact parent coverage constraints.
        for member in members[1:]:
            for index in indices:
                parent=options[index]['parent_index']
                coefficient=int(parent==member)-int(parent==first)
                if coefficient:rows.append(row);cols.append(index);values.append(coefficient)
            row+=1
        # A complete group must itself consume the declared native token once;
        # two empty ledgers plus an unrelated birth cannot satisfy this row.
        for index in indices:
            coefficient=len(options[index]['source_indices'])-len(sources)*int(options[index]['parent_index']==first)
            if coefficient:rows.append(row);cols.append(index);values.append(coefficient)
        row+=1
        audit.append(dict(group_id=group,parent_indices=list(members),source_indices=list(sources),
            available_parent_indices=sorted({options[i]['parent_index'] for i in indices}),
            proposal_count=len(indices),policy='All declared members together or none; group owns its native token exactly once'))
    matrix=coo_matrix((np.asarray(values,dtype=float),(rows,cols)),shape=(row,len(options))).tocsc()
    return matrix,audit


def verify_shared_selection(options, chosen, groups):
    for group in groups:
        selected=[options[i] for i in chosen if (options[i].get('shared_observation') or {}).get('group_id')==group['group_id']]
        if not selected:continue
        if (Counter(o['parent_index'] for o in selected)!=Counter(group['parent_indices'])
                or Counter(c for o in selected for c in o['source_indices'])!=Counter(group['source_indices'])):
            raise RuntimeError('Spatial solver selected an incomplete shared observation group')


def _input_digest(parents, candidates, options, costs):
    """Bind a cut checkpoint to ordered solver inputs without copying all options."""
    digest = hashlib.sha256()
    def add(value):
        encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False,
                             default=lambda a: np.asarray(a).tolist()).encode()
        digest.update(str(len(encoded)).encode() + b':' + encoded)
    add(parents); add(candidates)
    for option, cost in zip(options, costs):
        record=dict(hypothesis_id=option['hypothesis_id'], parent_index=option['parent_index'],
                 source_indices=option['source_indices'], cost=float(cost),
                 cells=[dict(center_xyz=c['center_xyz'], shape_matrix=c['shape_matrix'])
                        for c in option['cells']])
        if option.get('shared_observation') is not None:
            group=option['shared_observation']
            record['shared_observation']=dict(group_id=group['group_id'],
                parent_indices=sorted(group['parent_indices']),source_indices=group['source_indices'],
                constraint_policy='complete_group_with_exact_native_token_v1')
        add(record)
    return digest.hexdigest()


def solve_options(parents, candidates, options, seconds=120., *, checkpoint_path=None,
                  on_progress=None):
    """Find an exact assignment, preserving spatial cuts across timed attempts.

    ``seconds`` is the initial time slice for each MILP call, not an aggregate
    deadline for all lazy conflict rounds. A timed-out incumbent is never
    returned. Its constrained problem is retried with a larger slice; learned
    spatial exclusions remain in force. Only a proven optimal, conflict-free
    solution can finish. There is no finite runtime guarantee for hard MILPs.

    An optional atomic checkpoint saves cuts bound to the exact ordered inputs.
    Resume verifies each saved cut geometrically and solves again, so a saved
    completion flag alone can never substitute for an optimality certificate.
    Cancellation and actual infeasibility/numerical failure still propagate.
    """
    started = time.monotonic()
    if not math.isfinite(float(seconds)) or float(seconds) <= 0:
        raise RuntimeError('Spatial solver initial time slice must be finite and positive')
    n = len(options)
    if not n:
        if parents or candidates:
            raise ValueError('No options for nonempty inputs')
        return [], dict(objective=0., status='empty', iterations=[])
    rows, cols = [], []
    costs = np.asarray([o['cost'] if 'cost' in o else o['terms']['total'] for o in options], dtype=float)
    if not np.all(np.isfinite(costs)):
        raise ValueError('Nonfinite costs')
    ids = [o['hypothesis_id'] for o in options]
    if len(set(ids)) != n:
        raise ValueError('Duplicate hypothesis IDs')
    for j, option in enumerate(options):
        pi = option['parent_index']
        if pi is not None:
            assert 0 <= pi < len(parents)
            rows.append(pi); cols.append(j)
        sources = option['source_indices']
        assert len(sources) == len(set(sources))
        for ci in sources:
            assert 0 <= ci < len(candidates)
            rows.append(len(parents) + ci); cols.append(j)
        for body in option['cells']:
            c = np.asarray(body['center_xyz']); t = np.asarray(body['shape_matrix'])
            assert c.shape == (3,) and t.shape == (3,3)
            assert np.all(np.isfinite(c)) and np.all(np.isfinite(t))
            assert np.allclose(t,t.T) and np.linalg.eigvalsh(t).min() > 0
    count = len(parents) + len(candidates)
    base = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(count,n)).tocsc()
    coupled, shared_groups = shared_constraints(parents,candidates,options)
    base = vstack([base,coupled],format='csc')
    base_bounds = np.r_[np.ones(count),np.zeros(coupled.shape[0])]
    blocked, pairs, iterations, timeouts = set(), set(), [], []
    slice_seconds = float(seconds)
    prior_seconds = 0.
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    fingerprint = _input_digest(parents, candidates, options, costs) if checkpoint else None
    resumed = False
    if checkpoint and checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if (saved.get('schema') != 'spatial_assignment_cuts_v1'
                or saved.get('input_sha256') != fingerprint):
            raise ValueError('Spatial solver checkpoint does not match its ordered inputs')
        blocked = set(saved['blocked']); pairs = {tuple(p) for p in saved['pairs']}
        if any(type(i) is not int or not 0 <= i < n for i in blocked):
            raise ValueError('Invalid checkpoint exclusion index')
        for i in blocked:
            if i not in selected_conflicts(options, [i])[0]:
                raise ValueError('Checkpoint excludes an internally valid option')
        for pair in pairs:
            if (len(pair) != 2 or any(type(i) is not int or not 0 <= i < n for i in pair)
                    or pair[0] >= pair[1] or pair not in selected_conflicts(options, list(pair))[1]):
                raise ValueError('Checkpoint contains an invalid spatial pair exclusion')
        iterations, timeouts = saved['iterations'], saved['timeouts']
        slice_seconds = max(slice_seconds, float(saved['next_slice_seconds']))
        prior_seconds = float(saved['elapsed_seconds'])
        if not math.isfinite(slice_seconds) or slice_seconds <= 0 or not math.isfinite(prior_seconds) or prior_seconds < 0:
            raise ValueError('Invalid spatial checkpoint timing')
        resumed = True

    def elapsed():
        return prior_seconds + time.monotonic() - started

    def save(status, **extra):
        if checkpoint:
            document = dict(schema='spatial_assignment_cuts_v1', input_sha256=fingerprint,
                status=status, blocked=sorted(blocked), pairs=sorted(pairs), iterations=iterations,
                timeouts=timeouts, next_slice_seconds=slice_seconds, elapsed_seconds=elapsed(), **extra)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint.with_name(checkpoint.name + f'.{os.getpid()}.partial')
            with temporary.open('w') as stream:
                json.dump(document, stream, separators=(',', ':'), allow_nan=False)
                stream.flush(); os.fsync(stream.fileno())
            temporary.replace(checkpoint)

    def notify(status, **extra):
        if on_progress:
            on_progress(dict(stage='spatial_assignment', status=status, iterations=len(iterations),
                timeouts=len(timeouts), excluded_internal=len(blocked), excluded_pairs=len(pairs),
                elapsed_seconds=elapsed(), time_slice_seconds=slice_seconds, **extra))

    save('ready'); notify('resumed' if resumed else 'starting')
    while True:
        cr, cc = [], []
        for k, (i,j) in enumerate(sorted(pairs)):
            cr.extend([k,k]); cc.extend([i,j])
        cuts = coo_matrix((np.ones(len(cr)), (cr,cc)), shape=(len(pairs),n)).tocsc()
        matrix = vstack([base,cuts], format='csc')
        lower = np.r_[base_bounds, np.full(len(pairs), -np.inf)]
        upper = np.r_[base_bounds, np.ones(len(pairs))]
        bounds_high = np.ones(n)
        if blocked:
            bounds_high[list(blocked)] = 0.
        result = milp(costs, integrality=np.ones(n), bounds=Bounds(np.zeros(n),bounds_high),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options={'time_limit':slice_seconds,'mip_rel_gap':0.})
        if not result.success or result.x is None:
            if getattr(result, 'status', None) == 1 and 'time limit' in result.message.lower():
                timeouts.append(dict(iterations=len(iterations), elapsed_seconds=elapsed(),
                    slice_seconds=slice_seconds, message=result.message, incumbent_accepted=False))
                # scipy.milp cannot preserve a branch-and-bound tree. Retry with
                # all learned cuts and more uninterrupted solve time instead.
                slice_seconds = min(slice_seconds * 2., 1e9)
                save('time_limit_retry'); notify('time_limit_retry')
                continue
            save('failed', error=result.message); notify('failed', error=result.message)
            raise RuntimeError(f'Spatial assignment failed after {len(iterations)} iterations: {result.message}')
        gap = float(result.mip_gap)
        if not math.isfinite(gap) or gap > 1e-10:
            save('failed', error='Solver returned an unproven nonzero optimality gap')
            raise RuntimeError('Spatial assignment requires a proven zero-gap optimum')
        values = np.asarray(result.x, dtype=float)
        if values.shape != (n,) or not np.all(np.isfinite(values)) or np.any(np.minimum(abs(values), abs(values-1)) > 1e-6):
            raise RuntimeError('Spatial solver returned invalid integer decisions')
        chosen = [int(i) for i in np.flatnonzero(values > .5)]
        if (Counter(options[i]['parent_index'] for i in chosen if options[i]['parent_index'] is not None) != Counter(range(len(parents)))
                or Counter(ci for i in chosen for ci in options[i]['source_indices']) != Counter(range(len(candidates)))):
            raise RuntimeError('Spatial solver violated exact parent or candidate coverage')
        verify_shared_selection(options,chosen,shared_groups)
        internal, external, details = selected_conflicts(options, chosen)
        new_internal, new_external = internal - blocked, external - pairs
        iterations.append(dict(objective=float(result.fun), selected=[ids[i] for i in chosen],
                               conflicts=details, added_internal=len(new_internal), added_external=len(new_external),
                               elapsed_seconds=elapsed()))
        if not internal and not external:
            save('complete', selected=chosen, objective=float(result.fun)); notify('complete')
            return [options[i] for i in chosen], dict(objective=float(result.fun),
                status=result.message, mip_gap=gap, iterations=iterations, timeouts=timeouts,
                seconds=elapsed(), internal_options_excluded=len(blocked),
                pair_constraints_added=len(pairs), every_parent_once=True, every_candidate_once=True,
                shared_group_constraints=coupled.shape[0], shared_observation_groups=shared_groups,
                shared_observations_complete=True,
                selected_centers_outside_other_ellipsoids=True, initial_time_slice_seconds=float(seconds),
                final_time_slice_seconds=slice_seconds, resumed_from_checkpoint=resumed,
                checkpoint_path=str(checkpoint) if checkpoint else None,
                budget_policy='Adaptive solve slices; retain cuts; never accept a timed-out incumbent; no aggregate deadline',
                geometric_rule='Either center lies inside or on the other ellipsoid: exclude coexistence; internal two-body conflict excludes entire option.')
        if not new_internal and not new_external:
            raise RuntimeError('Previously excluded conflicts selected again')
        blocked.update(new_internal); pairs.update(new_external)
        save('cuts_added'); notify('cuts_added')


def solve_assignment(parents, candidates, hypotheses, birth_cost, disappearance_cost, seconds=120., *,
                     checkpoint_path=None, on_progress=None):
    """Drop-in runtime entry point; original implicit options preserved."""
    options=list(hypotheses)
    options.extend(dict(parent_index=i, source_indices=[], cells=[], kind='disappearance',
                        hypothesis_id=f'{p["cell_id"]}_disappearance', terms=dict(total=disappearance_cost))
                   for i,p in enumerate(parents))
    options.extend(dict(parent_index=None, source_indices=[i], cells=[c], kind='birth',
                        hypothesis_id=f'{c["cell_id"]}_birth', terms=dict(total=birth_cost))
                   for i,c in enumerate(candidates))
    chosen, report=solve_options(parents,candidates,options,seconds,
                                 checkpoint_path=checkpoint_path, on_progress=on_progress)
    chosen_ids={o['hypothesis_id'] for o in chosen}
    report.update(options=len(options),constraints=len(parents)+len(candidates)+report.get('shared_group_constraints',0),
                  alternatives=[dict(hypothesis_id=o['hypothesis_id'],parent_index=o['parent_index'],
                                     source_indices=o['source_indices'],kind=o['kind'],
                                     cost=float(o['cost'] if 'cost' in o else o['terms']['total']),
                                     selected=o['hypothesis_id'] in chosen_ids) for o in options])
    return chosen,report
