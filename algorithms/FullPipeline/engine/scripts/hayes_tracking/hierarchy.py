"""Additional native ownership alternatives from whole 3D watershed hierarchy.
This is a structured proposal family, not exhaustive connected subset search.
All saddle levels are offered; there is no accepted valley-depth threshold.
"""
import itertools
import numpy as np
from .regions import regions
from .proposals import extra_seeds as original_extra

def union_groups(graph,groups):
    roots={n['id']:n['id'] for n in graph['regions']}
    members={k:{k} for k in roots}
    owned={k:set(groups.get(k,[])) for k in roots}
    seen={tuple(sorted(s)) for s in owned.values()}
    def find(i):
        while roots[i]!=i:
            roots[i]=roots[roots[i]];i=roots[i]
        return i
    result=[]
    edges=sorted(graph['edges'],key=lambda e:-e['saddle'])
    for level,at_level in itertools.groupby(edges,key=lambda e:e['saddle']):
        touched=set()
        for edge in at_level:
            a,b=find(edge['left']),find(edge['right'])
            if a==b:continue
            if a>b:a,b=b,a
            roots[b]=a;members[a]|=members.pop(b);owned[a]|=owned.pop(b)
            touched.add(a)
        # Process tied interfaces together, so iteration order cannot create fake stages.
        for a in sorted({find(x) for x in touched}):
            sources=tuple(sorted(owned[a]))
            if len(sources)<=2 or sources in seen:continue
            seen.add(sources)
            result.append(dict(regions=sorted(members[a]),sources=list(sources),saddle=float(level)))
    return result

def extra_seeds(rt,volume,parent,candidates,allowed,domain,spacing,trace,frame):
    original=original_extra(rt,volume,parent,candidates,allowed,domain,spacing,trace,frame)
    lo,hi=domain.lo,domain.hi
    raw=volume[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]]
    graph,labels=regions(raw,rt.cell_radius(parent,spacing)*.25,spacing)
    groups={}
    for ci in allowed:
        point=np.rint(np.asarray(candidates[ci]['center_xyz'])-lo).astype(int)
        if np.all(point>=0) and np.all(point<np.asarray(raw.shape[::-1])):
            basin=int(labels[tuple(point[::-1])])
            if basin:groups.setdefault(basin,[]).append(ci)
    unions=union_groups(graph,groups)
    additional=[]
    for group in unions:
        indices=group['sources']
        moment=rt.combine([candidates[i] for i in indices],parent['cell_id'])
        moved=rt.geometry(parent['cell_id'],moment['center_xyz'],parent['shape_matrix'])
        additional.extend([('merge_correction',indices,[moment]),('merge_correction',indices,[moved])])
    trace.emit(frame=frame,cell_id=parent['cell_id'],kind='volume_hierarchy_proposals',
        hypothesis_id='basin_merge_hierarchy',previous=[parent],proposed=[],accepted=[],
        cost_before=None,cost_after=None,terms={},decision='evaluated',
        reason='Supplement single and pair basin proposals with larger connected watershed unions at every measured saddle level.',
        groups=unions,additional_seeds=len(additional),candidate_cap=None,
        limitations='Watershed includes background; hierarchy is a proposal family, not a biological merge decision or exhaustive connected subset search.')
    return original+additional
