"""Experimental discrete configuration selection, not a stable preset.

Geometry proposals cover candidate-center tokens, which are not ground-truth
cells. Local configurations are exact covers subject to center containment.
Normalized per-event choice probabilities avoid comparing spatial densities of
different dimensions, but remain conditional on the supplied candidate set.

The discrete linking control alone regresses lineage on Pos1. The verified
hybrid keeps its selected geometry and then uses temporal_linkage.link_sequence
with fixed body counts. Image factors are supplied by the caller and must
compare the same observations; no image likelihood calibration is implied.
There is no GT access, neural training, candidate cap or frame-specific rule.
"""
from itertools import combinations
from collections import Counter
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from .assignment import body_conflict
from .temporal_evidence import motion_posterior, motion_cost, calibrate_appearance, appearance_cost
from .temporal_linkage import event_parameters, body_covariance, gaussian_cost

def proposal_partition(libraries):
    """Partition a common set of proposal centers within each library. A body can cover several tokens; tokens do not assert cell existence."""
    tokens = [c['center_xyz'] for cells in libraries for c in cells]
    xyz = np.asarray(tokens)
    variants = []
    for li, cells in enumerate(libraries):
        distances = []
        for c in cells:
            d = xyz - np.asarray(c['center_xyz'])
            distances.append(np.einsum('ni,ij,nj->n', d, np.linalg.inv(c['shape_matrix']), d))
        owners = np.argmin(distances, axis=0)
        for ci, c in enumerate(cells):
            owned = np.flatnonzero(owners == ci).tolist()
            if not owned:
                raise ValueError('Proposal has no support token; duplicate center in one library')
            variants.append(dict(center_xyz=c['center_xyz'], shape_matrix=c['shape_matrix'], geometry_source_id=f'L{li}_{ci}', library=li, library_index=ci, support_tokens=owned))
        assert Counter((k for c in variants if c['library'] == li for k in c['support_tokens'])) == Counter(range(len(tokens)))
    return (tokens, variants)

def local_components(variants):
    """Join shared support and incompatible center geometry before enumeration."""
    edges = {i: set() for i in range(len(variants))}
    for i, j in combinations(range(len(variants)), 2):
        if set(variants[i]['support_tokens']) & set(variants[j]['support_tokens']) or body_conflict(variants[i], variants[j]):
            edges[i].add(j)
            edges[j].add(i)
    unseen = set(edges)
    groups = []
    while unseen:
        todo = [min(unseen)]
        group = set()
        while todo:
            i = todo.pop()
            if i in group:
                continue
            group.add(i)
            todo.extend(edges[i] - group)
        unseen -= group
        groups.append(sorted(group))
    return groups

def covers(indices, variants):
    """Enumerate every feasible exact cover, without a candidate count cap."""
    tokens = set((t for i in indices for t in variants[i]['support_tokens']))
    owners = {t: [i for i in indices if t in variants[i]['support_tokens']] for t in tokens}
    result = []

    def visit(remaining, chosen):
        if not remaining:
            result.append(tuple(sorted(chosen)))
            return
        t = min(remaining, key=lambda t: (len(owners[t]), t))
        for i in owners[t]:
            own = set(variants[i]['support_tokens'])
            if not own <= remaining or any((body_conflict(variants[i], variants[j]) for j in chosen)):
                continue
            visit(remaining - own, chosen + [i])
    visit(tokens, [])
    assert len(set(result)) == len(result)
    if not result:
        raise ValueError('No physically feasible full cover')
    return result

def normalize_costs(costs, probability):
    """Return dimensionless costs whose probabilities sum to the event prior. Common log-density offsets, including coordinate-unit changes, cancel."""
    a = np.asarray(costs, float)
    if not len(a):
        return []
    return (a + logsumexp(-a) - np.log(probability)).tolist()

def build_events(parents, variants, frames, edges, S, current, history):
    """Build conditional discrete continuation and division options from prior selected history. Birth variables have independent Bernoulli prior p = rate / (variant_count + rate); constants for inactive births cancel. The candidate-set dependence is an explicit limitation."""
    model = event_parameters(frames, edges, S)
    motion = motion_posterior(frames, edges, S)
    appearance = calibrate_appearance(frames, edges, history, current)
    model.update(motion_predictive=motion, appearance_predictive=appearance)
    event = model['event_probabilities']
    centers = [S @ np.asarray(c['center_xyz']) for c in variants]
    drift = np.asarray(motion['location'])
    pairs = [(a, b) for a, b in combinations(range(len(variants)), 2) if not set(variants[a]['support_tokens']) & set(variants[b]['support_tokens']) and (not body_conflict(variants[a], variants[b]))]
    options = []
    for pi, p in enumerate(parents):
        mu = S @ np.asarray(p['center_xyz']) + drift
        cov = body_covariance(p, S) * model['division_scale'] + S @ S / 12
        ac = [appearance_cost(a, appearance) for a in current['values'][pi]]
        masses = np.asarray(event, float)
        masses = masses / masses[:2].sum() if not pairs else masses
        options.append(dict(parent_index=pi, variants=[], kind='disappearance', cost=float(-np.log(masses[0]))))
        singles = [motion_cost(c - mu, motion) + a for c, a in zip(centers, ac)]
        for ci, cost in enumerate(normalize_costs(singles, masses[1])):
            options.append(dict(parent_index=pi, variants=[ci], kind='continuation', cost=cost))
        pair_costs = [motion_cost((centers[a] + centers[b]) / 2 - mu, motion) + gaussian_cost((centers[a] - centers[b]) / 2, cov) + ac[a] + ac[b] for a, b in pairs]
        for pair, cost in zip(pairs, normalize_costs(pair_costs, masses[2])):
            options.append(dict(parent_index=pi, variants=list(pair), kind='division', cost=cost))
    birth = float(np.log(len(variants) / model['birth_rate']))
    for ci in range(len(variants)):
        options.append(dict(parent_index=None, variants=[ci], kind='birth', cost=birth))
    model['prior_definition'] = 'Per parent: event prior times normalized finite target choice. Independent Bernoulli births with p=rate/(variant_count+rate). No position-density values compared across counts.'
    return (options, model)

def solve_graph(nparents, nvariants, regions, events):
    """Jointly select one configuration per region and one event per parent. Each selected body has exactly one incoming event. Require a certified optimum; never silently fall back after a timeout."""
    configs = [dict(region=ri, **c) for ri, r in enumerate(regions) for c in r['options']]
    nz = len(configs)
    ne = len(events)
    objective = []
    offset = 0.0
    for ri, r in enumerate(regions):
        base = min((c['energy'] for c in r['options']))
        offset += base
        objective.extend((c['energy'] - base for c in r['options']))
    objective.extend((e['cost'] for e in events))
    rr = []
    cc = []
    dd = []
    nr = len(regions)
    nrows = nr + nparents + nvariants

    def add(row, col, value):
        rr.append(row)
        cc.append(col)
        dd.append(value)
    for zi, c in enumerate(configs):
        add(c['region'], zi, 1.0)
        for vi in c['variants']:
            add(nr + nparents + vi, zi, -1.0)
    for ei, e in enumerate(events):
        if e['parent_index'] is not None:
            add(nr + e['parent_index'], nz + ei, 1.0)
        for vi in e['variants']:
            add(nr + nparents + vi, nz + ei, 1.0)
    A = coo_matrix((dd, (rr, cc)), shape=(nrows, nz + ne)).tocsc()
    target = np.r_[np.ones(nr + nparents), np.zeros(nvariants)]
    res = milp(np.asarray(objective), integrality=np.ones(nz + ne), bounds=Bounds(0, 1), constraints=LinearConstraint(A, target, target), options=dict(time_limit=120, mip_rel_gap=0))
    if not res.success:
        raise RuntimeError(f'Joint solver did not certify optimum: {res.message}')
    x = np.rint(res.x)
    assert np.max(np.abs(A @ x - target)) < 1e-08
    selected_configs = [c for c, z in zip(configs, x[:nz]) if z]
    selected_events = [e for e, z in zip(events, x[nz:]) if z]
    return (selected_configs, selected_events, dict(status=res.message, objective=float(res.fun + offset), shifted_objective=float(res.fun), gap=float(res.mip_gap), variables=nz + ne, constraints=nrows))
