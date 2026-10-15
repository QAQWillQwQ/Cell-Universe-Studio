"""Image-only selection decoding. No annotation, training path or IO dependencies."""
import numpy as np

def full_fg_groups(foreground, affinity, endpoints):
    # Identical signed union order/barriers as frozen60; only active mask differs.
    active = foreground > 0
    parent = np.arange(len(active))
    members = {int(i): {int(i)} for i in np.flatnonzero(active)}
    barriers = {i: set() for i in members}
    pair_active = active[endpoints[:, 0]] & active[endpoints[:, 1]]
    negative = np.flatnonzero(pair_active & (affinity <= 0))
    positive = np.flatnonzero(pair_active & (affinity > 0))
    for index in negative:
        i, j = map(int, endpoints[index])
        barriers[i].add(j)
        barriers[j].add(i)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    veto = 0
    for index in positive[np.argsort(-affinity[positive], kind='stable')]:
        i, j = map(int, endpoints[index])
        a, b = root(i), root(j)
        if a == b:
            continue
        if barriers[a] & members[b] or barriers[b] & members[a]:
            veto += 1
            continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        parent[b] = a
        members[a] |= members.pop(b)
        barriers[a] = (barriers[a] | barriers.pop(b)) - members[a]
    groups = sorted([sorted(g) for g in members.values()], key=lambda x: x[0])
    assert sorted(i for g in groups for i in g) == np.flatnonzero(active).tolist()
    return groups, dict(retained_candidates=int(active.sum()), positive_edges=len(positive), negative_edges=len(negative), vetoed_unions=veto)



def decode(nodes, selection, affinity, ownership, endpoints, baseline):
    selection=np.asarray(selection);affinity=np.asarray(affinity);ownership=np.asarray(ownership)
    endpoints=np.asarray(endpoints,dtype=np.int64).reshape(-1,2)
    if selection.shape!=(len(nodes),) or affinity.shape!=(len(endpoints),) or ownership.shape!=affinity.shape:
        raise ValueError('Score dimensions differ from candidates/edges')
    if not all(np.isfinite(v).all() for v in [selection,affinity,ownership]):
        raise ValueError('Nonfinite model scores')
    if len(endpoints) and (endpoints.min()<0 or endpoints.max()>=len(nodes)):
        raise ValueError('Invalid edge endpoint')
    ids=[int(n['candidate_id']) for n in nodes]
    if len(set(ids))!=len(ids) or any(i<0 for i in ids):raise ValueError('Invalid candidate IDs')
    points=np.array([[float(n[k]) for k in ('x','y','z')] for n in nodes])
    if not np.isfinite(points).all():raise ValueError('Invalid candidate coordinates')
    bindings=[]
    for n,p in zip(nodes,points):
        original=int(n['is_original']);row=int(n['original_row_1based'])
        if original not in (0,1) or bool(row>0)!=bool(original):raise ValueError('Invalid source binding')
        if original:
            if row>len(baseline):raise ValueError('Original row outside baseline')
            expected=[float(format(float(baseline[row-1][k]),'.9g')) for k in ('x','y','z')]
            if list(p)!=expected:raise ValueError('Original center differs from baseline')
        bindings.append(row if original else 0)
    if sorted(i for i in bindings if i)!=list(range(1,len(baseline)+1)):
        raise ValueError('Every baseline row must bind exactly once')
    groups,stats=full_fg_groups(selection,np.minimum(affinity,ownership),endpoints)
    if not groups:raise ValueError('No selected nuclei')
    output=[];kept=set()
    for j,g in enumerate(groups,1):
        rep=max(g,key=lambda i:(float(selection[i]),-ids[i]));center=points[g].mean(0)
        originals=sorted(bindings[i] for i in g if bindings[i]);kept.update(originals)
        output.append(dict(output_row=j,kind='selected_group',name=f'selected_candidate_{ids[rep]}',
            candidate_ids=[ids[i] for i in g],candidate_centers=points[g].tolist(),
            candidate_original_rows=[bindings[i] for i in g],original_rows=originals,
            x=float(center[0]),y=float(center[1]),z=float(center[2]),representative_candidate_id=ids[rep]))
    rejected=[dict(original_row=row,candidate_id=ids[i],selection_logit=float(selection[i]),reason='selection_nonpositive')
        for i,row in enumerate(bindings) if row and row not in kept]
    if any(r['selection_logit']>0 for r in rejected):raise ValueError('Positive original rejected')
    return output,rejected,stats
