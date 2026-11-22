"""Global configuration selection with true solid ellipsoid exclusions.

Experimental entry point. Geometry is fixed while this solver runs. If no
jointly feasible combination exists, callers must refit or expand the proposal
region; the solver never removes individual bodies from a selected
configuration or relaxes contact checks silently. Competing configurations
can have different counts, so this solver alone does not guarantee recall.
"""
import time
from itertools import combinations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack
from .ellipsoid_contact import ellipsoid_contact


class ContactInfeasibleError(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def solve_contact_graph(nparents, variants, regions, events, seconds=120.):
    """Same assignment equalities as solve_graph, plus lazy solid contact cuts.

    ``variants`` contains option-specific fitted bodies. Configurations use
    indices into it. One configuration per region, one event per parent and
    one incoming event per selected body remain mandatory. No candidate cap.
    """
    started = time.monotonic()
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('A positive solver time budget is required')
    for body in variants:
        ellipsoid_contact(body, body)
    configs = [dict(c, region=ri) for ri, reg in enumerate(regions) for c in reg['options']]
    if not regions or any(not reg['options'] for reg in regions):
        raise ValueError('Every region must provide at least one configuration')
    nz, ne, nr, nv = len(configs), len(events), len(regions), len(variants)
    objective, offset = [], 0.
    for reg in regions:
        base = min(c['energy'] for c in reg['options']); offset += base
        objective.extend(c['energy'] - base for c in reg['options'])
    objective.extend(e['cost'] for e in events)
    if not np.all(np.isfinite(objective)):
        raise ValueError('Nonfinite selection costs')
    rr, cc, data = [], [], []
    def add(row, col, value):
        rr.append(row); cc.append(col); data.append(value)
    for zi, config in enumerate(configs):
        ids = config['variants']
        if len(ids) != len(set(ids)) or any(i < 0 or i >= nv for i in ids):
            raise ValueError('Invalid configuration body indices')
        add(config['region'], zi, 1.)
        for vi in ids: add(nr + nparents + vi, zi, -1.)
    for ei, event in enumerate(events):
        pi = event['parent_index']
        kind = event['kind']
        expected_size = {'birth': 1, 'disappearance': 0, 'continuation': 1, 'division': 2}
        if (kind not in expected_size or len(event['variants']) != expected_size[kind]
                or (pi is None) != (kind == 'birth')):
            raise ValueError('Event must represent one birth, disappearance, continuation or paired division')
        if pi is not None:
            if not 0 <= pi < nparents: raise ValueError('Invalid parent index')
            add(nr + pi, nz + ei, 1.)
        ids = event['variants']
        if len(ids) != len(set(ids)) or any(i < 0 or i >= nv for i in ids):
            raise ValueError('Invalid event body indices')
        for vi in ids: add(nr + nparents + vi, nz + ei, 1.)
    A = coo_matrix((data, (rr, cc)), shape=(nr+nparents+nv, nz+ne)).tocsc()
    target = np.r_[np.ones(nr+nparents), np.zeros(nv)]
    excluded, pair_cuts, cache, rounds, evidence = set(), set(), {}, [], []
    def conflict(a, b):
        key = tuple(sorted((a, b)))
        if key not in cache: cache[key] = ellipsoid_contact(variants[a], variants[b])
        return cache[key]
    while True:
        remaining = seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise ContactInfeasibleError('Contact assignment deadline exceeded', dict(rounds=rounds, conflicts=evidence))
        cr, cs = [], []
        for row, (a, b) in enumerate(sorted(pair_cuts)):
            cr.extend((row,row)); cs.extend((a,b))
        cuts = coo_matrix((np.ones(len(cr)), (cr,cs)), shape=(len(pair_cuts),nz+ne)).tocsc()
        upper_bounds = np.ones(nz+ne)
        if excluded: upper_bounds[list(excluded)] = 0.
        result = milp(np.asarray(objective), integrality=np.ones(nz+ne),
                      bounds=Bounds(np.zeros(nz+ne),upper_bounds),
                      constraints=LinearConstraint(vstack([A,cuts],format='csc'),
                          np.r_[target,np.full(len(pair_cuts),-np.inf)], np.r_[target,np.ones(len(pair_cuts))]),
                      options=dict(time_limit=remaining,mip_rel_gap=0.))
        if not result.success or result.x is None:
            raise ContactInfeasibleError('No certified contact assignment: '+str(result.message),
                                         dict(rounds=rounds,conflicts=evidence,solver_status=int(result.status)))
        selected = np.flatnonzero(result.x[:nz]>.5).tolist()
        new_internal, new_pairs, this_round, unresolved = set(), set(), [], []
        for zi in selected:
            for a,b in combinations(configs[zi]['variants'],2):
                contact=conflict(a,b)
                if contact['relation']=='intersecting':
                    new_internal.add(zi)
                    this_round.append(dict(configs=[zi],regions=[configs[zi]['region']],variants=[a,b],contact=contact))
                elif contact['relation']=='contact_within_numerical_tolerance':
                    unresolved.append(dict(variants=[a,b],contact=contact))
        for zi,zj in combinations(selected,2):
            for a in configs[zi]['variants']:
                for b in configs[zj]['variants']:
                    contact=conflict(a,b)
                    if contact['relation']=='intersecting':
                        new_pairs.add(tuple(sorted((zi,zj))))
                        this_round.append(dict(configs=[zi,zj],regions=[configs[zi]['region'],configs[zj]['region']],variants=[a,b],contact=contact))
                    elif contact['relation']=='contact_within_numerical_tolerance':
                        unresolved.append(dict(variants=[a,b],contact=contact))
        evidence.extend(this_round)
        rounds.append(dict(objective=float(result.fun+offset),selected_configurations=selected,conflicts=len(this_round)))
        if not this_round:
            x=np.rint(result.x)
            assert np.max(np.abs(A@x-target))<1e-8
            if time.monotonic()-started > seconds:
                raise ContactInfeasibleError('Contact verification exceeded deadline',dict(rounds=rounds,conflicts=evidence))
            return ([configs[i] for i in selected], [e for e,v in zip(events,result.x[nz:]) if v>.5],
                    dict(status=result.message,objective=float(result.fun+offset),gap=float(result.mip_gap),
                         no_resolved_solid_intersections=True,contact_tolerance=1e-10,
                         contacts_within_numerical_tolerance=unresolved,
                         contact_scope='Numerical solid contact test; not an exact arithmetic certificate',
                         rounds=rounds,conflicts=evidence,excluded_configurations=len(excluded),
                         configuration_pair_cuts=len(pair_cuts),seconds=time.monotonic()-started))
        if not (new_internal-excluded or new_pairs-pair_cuts):
            raise RuntimeError('Previously excluded intersection selected again')
        excluded.update(new_internal); pair_cuts.update(new_pairs)
