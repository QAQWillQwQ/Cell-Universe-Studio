"""Competing one body and two body seeds, without consulting annotations.

Adjacent watershed regions offer a pair and a merged alternative. Each single
basin also offers moment geometry and a moved parent tensor, claiming all
available native centers inside that basin. Proposal order is intentionally
preserved for reproducible hypothesis IDs and optimization ties.

Nearest ellipsoid ownership, ROI size, smoothing and equal initial daughter
volume are modeling approximations. Neither a basin nor its pair proves cell
identity. The runtime must score and globally assign these proposals.
"""
import numpy as np
from .regions import regions


def pair_seeds(rt, volume, parent, candidates, allowed, domain, spacing, trace, frame):
    radius = rt.cell_radius(parent, spacing)
    lo, hi = domain.lo, domain.hi
    raw = volume[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    graph, labels = regions(raw, radius*.25, spacing)
    if not graph['regions'] or not candidates or not allowed: return []
    points = np.array([n['peak_local_xyz'] for n in graph['regions']], dtype=float)+lo
    distances = []
    for c in candidates:
        delta = points-np.asarray(c['center_xyz'])
        distances.append(np.einsum('ni,ij,nj->n',delta,np.linalg.inv(c['shape_matrix']),delta))
    owners = np.argmin(np.asarray(distances),axis=0)
    nodes = {n['id']:(point,int(owner)) for n,point,owner in zip(graph['regions'],points,owners)}
    # A large native ellipsoid can be nearest to BOTH peaks. Do not leave a
    # second native detection unused when its center lies in these same basins.
    # This records geometric region ownership, not a GT-based correction.
    basin_native = {}
    for ci in allowed:
        local = np.rint(np.asarray(candidates[ci]['center_xyz'])-lo).astype(int)
        if np.all(local >= 0) and np.all(local < np.asarray(raw.shape[::-1])):
            basin = int(labels[tuple(local[::-1])])
            if basin: basin_native.setdefault(basin,set()).add(ci)
    # Equal-volume daughters are initial proposals only. They are not accepted
    # by construction. Original seeds and a merged one-body alternative remain.
    tensor = np.asarray(parent['shape_matrix'])*(.5**(2./3.))
    extra = []; recorded = []
    for edge in graph['edges']:
        left, li = nodes[edge['left']]; right, ri = nodes[edge['right']]
        if li not in allowed or ri not in allowed: continue
        indices = sorted({li,ri} | basin_native.get(edge['left'],set()) | basin_native.get(edge['right'],set()))
        pair = [rt.geometry(f'region_{frame}_{parent["cell_id"]}_{edge["left"]}',left,tensor),
                rt.geometry(f'region_{frame}_{parent["cell_id"]}_{edge["right"]}',right,tensor)]
        extra.extend([('division',indices,pair),('merge_correction',indices,[rt.combine(pair,parent['cell_id'])])])
        recorded.append(dict(region_ids=[edge['left'],edge['right']], peak_xyz=[left.tolist(),right.tolist()],
            source_candidate_ids=[candidates[i]['cell_id'] for i in indices], interface=edge))
    trace.emit(frame=frame,cell_id=parent['cell_id'],kind='volume_pair_proposals',hypothesis_id='image_regions',
        previous=[parent],proposed=[],accepted=[],cost_before=None,cost_after=None,terms={},decision='evaluated',
        reason='Whole 3D watershed adjacency proposes two-body and one-body competitors, no valley acceptance gate.',
        roi=domain.description, region_count=len(nodes), pair_count=len(recorded), pairs=recorded,
        smoothing_sigma_physical=radius*.25, candidate_cap=None,
        ownership='Nearest native ellipsoid owners plus every available native center inside either 3D basin; both nearest owners must be available to this parent.',
        shape_initialization='Previous parent tensor scaled for two equal-volume daughters; perturbation may change it.')
    return extra


def extra_seeds(rt, volume, parent, candidates, allowed, domain, spacing, trace, frame):
    extra = pair_seeds(rt,volume,parent,candidates,allowed,domain,spacing,trace,frame)
    lo,hi=domain.lo,domain.hi
    raw=volume[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]]
    graph,labels=regions(raw,rt.cell_radius(parent,spacing)*.25,spacing)
    nodes={n['id']:n for n in graph['regions']}; groups={}
    for ci in allowed:
        point=np.rint(np.asarray(candidates[ci]['center_xyz'])-lo).astype(int)
        if np.all(point>=0) and np.all(point<np.array(raw.shape[::-1])):
            label=int(labels[tuple(point[::-1])])
            if label: groups.setdefault(label,[]).append(ci)
    recorded=[]
    for label,indices in sorted(groups.items()):
        peak=np.asarray(nodes[label]['peak_local_xyz'])+lo
        moment=rt.combine([candidates[i] for i in indices],parent['cell_id'])
        moved=rt.geometry(parent['cell_id'],peak,parent['shape_matrix'])
        kind='merge_correction' if len(indices)>1 else 'continuation'
        extra.extend([(kind,indices,[moment]),(kind,indices,[moved])])
        recorded.append(dict(region_id=label,peak_xyz=peak.tolist(),
            source_candidate_ids=[candidates[i]['cell_id'] for i in indices]))
    trace.emit(frame=frame,cell_id=parent['cell_id'],kind='volume_single_region_proposals',
        hypothesis_id='single_regions',previous=[parent],proposed=[],accepted=[],
        cost_before=None,cost_after=None,terms={},decision='evaluated',
        reason='Single 3D basin can explain every native detection inside it as one body; no count cap or forced acceptance.',
        roi=domain.description,groups=recorded,
        limitations='Watershed partitions include background and depend on ROI and smoothing. This is candidate generation, not a validated biological identity rule.')
    return extra
