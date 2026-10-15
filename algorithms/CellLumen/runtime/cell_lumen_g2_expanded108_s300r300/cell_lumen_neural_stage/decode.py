"""Fixed signed-affinity decoder over learned foreground/residual nodes."""
import numpy as np

def groups_from_graph(foreground,residual,affinity,endpoints):
    active=(foreground>0)&(residual>0);parent=np.arange(len(active))
    members={int(i):{int(i)} for i in np.flatnonzero(active)};barriers={i:set() for i in members}
    pair_active=active[endpoints[:,0]]&active[endpoints[:,1]]
    negative=np.flatnonzero(pair_active&(affinity<=0));positive=np.flatnonzero(pair_active&(affinity>0))
    for index in negative:
        i,j=map(int,endpoints[index]);barriers[i].add(j);barriers[j].add(i)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=int(parent[i])
        return i
    veto=0
    for index in positive[np.argsort(-affinity[positive],kind='stable')]:
        i,j=map(int,endpoints[index]);a=root(i);b=root(j)
        if a==b:continue
        if barriers[a]&members[b] or barriers[b]&members[a]:veto+=1;continue
        if len(members[a])<len(members[b]):a,b=b,a
        parent[b]=a;members[a]|=members.pop(b);barriers[a]=(barriers[a]|barriers.pop(b))-members[a]
    groups=sorted([sorted(g) for g in members.values()],key=lambda x:x[0])
    assert sorted(i for g in groups for i in g)==np.flatnonzero(active).tolist()
    return groups,dict(retained_candidates=int(active.sum()),positive_edges=len(positive),negative_edges=len(negative),vetoed_unions=veto)

def representatives(groups,quality,candidate_ids):
    return [max(g,key=lambda i:(float(quality[i]),-int(candidate_ids[i]))) for g in groups]
