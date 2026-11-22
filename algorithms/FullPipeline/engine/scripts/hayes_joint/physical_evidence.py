"""Evaluate timing hypotheses on feasible solids and resolve transient duplicate observations.

Image inputs are raw ZYX volumes. All cell geometry is raw voxel XYZ. These
functions only return geometry proposals; callers must redo lineage assignment.
No reference labels or dataset-specific acceptance settings are inputs.
"""
from copy import deepcopy
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.optimize import linear_sum_assignment

from hayes_tracking.ellipsoid_contact import ellipsoid_contact
from hayes_tracking.final_contact import _contract
from hayes_tracking.temporal_timing import texture, window
from hayes_tracking.contact_refinement import amplitude_fit


def _feasible_pair(pair, outside):
    """Contract only the component that crosses the separating support plane."""
    result = list(pair)
    for i, other in [(0, 1)] + [(i, body) for i in (0, 1) for body in outside]:
        moving = isinstance(other, int)
        a, b = result[i], result[other] if moving else other
        contact = ellipsoid_contact(a, b)
        if contact['relation'] != 'intersecting':
            continue
        if contact['normal_xyz'] is None:
            return None
        normal = np.array(contact['normal_xyz'])
        delta = np.subtract(b['center_xyz'], a['center_xyz'])
        B = np.asarray(b['shape_matrix'])
        dist, rb = delta @ normal, np.sqrt(normal @ B @ normal)
        if not moving and dist <= rb:
            normal = np.linalg.solve(B, delta)
            normal /= np.linalg.norm(normal)
            dist, rb = delta @ normal, np.sqrt(normal @ B @ normal)
        ra = np.sqrt(normal @ np.asarray(a['shape_matrix']) @ normal)
        ratio = dist / (ra + rb) if moving else (dist - rb) / ra
        if ratio <= 0:
            return None
        result[i] = _contract(a, normal, min(1., ratio))
        if moving:
            result[other] = _contract(b, normal, min(1., ratio))
    return result


def _block_score(design, target, xyz, spacing):
    """Same two held-out spatial folds as temporal_timing.score, accumulating each block once."""
    blocks = np.floor(xyz*spacing/(2*np.max(spacing))).astype(int)
    parity = blocks.sum(axis=1)%2
    folds = []
    for fold in (0,1):
        train = parity == fold
        test = ~train
        coef, offset = amplitude_fit(design[train],target[train])
        residual = design@coef+offset-target
        variance = max(float(np.mean(residual[train]**2)),np.finfo(float).eps)
        losses = .5*(np.log(2*np.pi*variance)+residual[test]**2/variance)
        keys,indices,counts = np.unique(blocks[test],axis=0,return_inverse=True,return_counts=True)
        sums = np.bincount(indices.ravel(),weights=losses)
        heldout_count = int(test.sum())
        summaries = [dict(id=key.tolist(),weight=float(.5*count/heldout_count),nll=float(total/count))
                     for key,count,total in zip(keys,counts,sums)]
        folds.append(dict(test_nll=float(losses.mean()),test_mse=float(np.mean(residual[test]**2)),
                          blocks=summaries,training_variance=variance,weights=coef.tolist(),offset=float(offset),
                          train_voxels=int(train.sum()),test_voxels=int(test.sum())))
    return dict(cv_nll=float(np.mean([f['test_nll'] for f in folds])),
                cv_mse=float(np.mean([f['test_mse'] for f in folds])),folds=folds)


def feasible_timing_case(case, frames, image, spacing):
    """Re-evaluate both daughters on the original held-out voxel blocks.

    The single-body competitors, region, folds and complexity penalty come
    from the existing timing comparison. Its original proposal geometry has
    seen the image; only the fitted amplitudes were held out across blocks.
    """
    if 'scores' not in case:
        return case
    f = case['frame']
    neighbors = [c for c in frames[f] if c['cell_id'] != case['parent']]
    repaired = _feasible_pair(case['cells'], neighbors)
    if repaired is None:
        return dict(frame=f, parent=case['parent'], unsupported='No positive daughter support at these centers')
    if all(np.array_equal(c['shape_matrix'], q['shape_matrix']) for c,q in zip(case['cells'],repaired)):
        return case
    lo, hi = case['roi']['lo'], case['roi']['hi']
    z,y,x = np.mgrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    xyz = np.column_stack((x.ravel(),y.ravel(),z.ravel()))
    target = image(f)[z,y,x].ravel().astype(float)
    sd = max(target.std(), np.finfo(float).eps)
    target = (target - np.median(target)) / sd
    cols = [window(xyz,c) for c in neighbors]
    cols = [c for c in cols if c.max() > np.finfo(float).eps]
    future = image(f+1)
    for cid, dest in zip(case['children'], repaired):
        source = next(c for c in frames[f+1] if c['cell_id']==cid)
        others = [c for c in frames[f+1] if c['cell_id']!=cid]
        cols.append(texture(future,source,dest,xyz,others,deform=True)/sd)
    scores = dict(case['scores'], pair=_block_score(np.column_stack(cols),target,xyz,spacing))
    return dict(case, cells=repaired, scores=scores, preferred=min(scores,key=lambda k:scores[k]['cv_nll']))


def _rho(center, cell, tensor=None):
    delta = np.subtract(center,cell['center_xyz'])
    tensor = cell['shape_matrix'] if tensor is None else tensor
    return np.sqrt(delta @ np.linalg.solve(tensor,delta))


def _project(future, registrations, spacing):
    fitted = [min(rows,key=lambda e:e['after']['normalized_mse']) for rows in zip(registrations['full_local'],registrations['full_coarse'])]
    projected = []
    for cell in future:
        # A corrected future body can have a different identity from the frozen hierarchy.
        nearest = min(fitted,key=lambda e:np.linalg.norm((np.subtract(e['cell']['center_xyz'],e['shift_xyz'])-cell['center_xyz'])*spacing))
        projected.append(dict(cell,center_xyz=(np.asarray(cell['center_xyz'])+nearest['shift_xyz']).tolist(),fit_mse=nearest['after']['normalized_mse']))
    return projected


def _groups(current, projected, account_voxel_quantization):
    distances = np.array([[_rho(c['center_xyz'],q) for q in projected] for c in current])
    # This Minkowski outer bound includes every intersecting pair; overlap
    # alone never decides occupancy. Each future can first claim a distinct body.
    # An observation occupies a sampled voxel. A uniform raw voxel has
    # covariance I/12; for a uniform ellipsoid, Q=5*covariance. This expands
    # only the candidate bound, not any fitted or exported geometry.
    uncertainty = (5./6.)*np.eye(3) if account_voxel_quantization else 0.
    contacts = np.array([[_rho(c['center_xyz'],q,2*(np.asarray(q['shape_matrix'])+c['shape_matrix']+uncertainty)) for q in projected] for c in current])
    owners = distances.argmin(axis=1)
    feasible = np.where(contacts <= 1, contacts, np.inf)
    # Dummy cost > any feasible edge, ordered by maximum feasible cardinality first.
    rows, cols = linear_sum_assignment(np.column_stack((feasible,np.full((len(current),len(current)),len(current)+1.))))
    for i,j in zip(rows,cols):
        if j < len(projected):
            owners[i] = j
    for j, child in enumerate(projected):
        ids = np.flatnonzero((owners==j)&(contacts[:,j]<=1))
        if len(ids)>1:
            yield child,[current[i] for i in ids]


def _local_patch(image, centers, widths):
    lo = np.maximum(np.floor(np.min(centers-2*widths,axis=0)).astype(int),0)
    hi = np.minimum(np.ceil(np.max(centers+2*widths,axis=0)).astype(int)+1,image.shape[::-1])
    return image[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]].astype(float),lo


def _bottleneck(volume, peaks):
    """Highest superlevel set that connects all seeds through a 26-neighbor path."""
    weakest = min(volume[p] for p in peaks)
    levels = np.unique(volume[volume<=weakest])
    low, high = 0, len(levels)
    while low+1 < high:
        mid = (low+high)//2
        components,_ = label(volume>=levels[mid],structure=np.ones((3,3,3),dtype=bool))
        seed = components[peaks[0]]
        if seed and all(components[p]==seed for p in peaks[1:]):
            low = mid
        else:
            high = mid
    return float(levels[low])


def _saddle(image, group, spacing):
    centers = np.array([c['center_xyz'] for c in group])
    tensors = np.array([c['shape_matrix'] for c in group])
    region,lo = _local_patch(image,centers,np.sqrt(tensors.diagonal(axis1=1,axis2=2)))
    radius = np.median((np.linalg.det(tensors)*np.prod(spacing)**2)**(1/6))
    # Radius of gyration of a uniform solid is R/sqrt(5) per coordinate.
    smooth = gaussian_filter(region,(radius/(np.sqrt(5)*spacing))[::-1])
    peaks = []
    for center in centers:
        peak = tuple(np.clip(np.rint(center-lo).astype(int)[::-1],0,np.array(smooth.shape)-1))
        while True:
            start = np.maximum(np.asarray(peak)-1,0)
            stop = np.minimum(np.asarray(peak)+2,smooth.shape)
            cube = smooth[tuple(slice(i,j) for i,j in zip(start,stop))]
            neighbor = tuple(start+np.unravel_index(cube.argmax(),cube.shape))
            if smooth[neighbor]<=smooth[peak]:
                break
            peak = neighbor
        peaks.append(peak)
    minimum = min(smooth[p] for p in peaks)
    saddle = _bottleneck(smooth,peaks)
    bg = np.quantile(smooth,.2)
    return float(np.clip((minimum-saddle)/max(minimum-bg,np.finfo(float).eps),0,1))


def _owned_center(image, group, current):
    tensors = np.array([c['shape_matrix'] for c in group])
    locations = np.array([c['center_xyz'] for c in group])
    weights = np.sqrt(np.linalg.det(tensors))
    weights /= weights.sum()
    center = weights @ locations
    offsets = locations-center
    tensor = np.sum(weights[:,None,None]*(tensors+5*offsets[:,:,None]*offsets[:,None,:]),axis=0)
    region,lo = _local_patch(image,center[None,:],np.sqrt(np.diag(tensor))[None,:])
    z,y,x = np.indices(region.shape)
    xyz = np.column_stack([x.ravel(),y.ravel(),z.ravel()])+lo
    own = window(xyz,dict(center_xyz=center,shape_matrix=tensor))
    members = {c['cell_id'] for c in group}
    other = sum((window(xyz,c) for c in current if c['cell_id'] not in members),np.zeros(len(xyz)))
    weight = np.maximum(region.ravel()-np.median(region),0)*own**2/np.maximum(own+other,np.finfo(float).tiny)
    return (np.average(xyz,axis=0,weights=weight) if weight.sum()>0 else center).tolist()


def repair_geometry(lineage, manifest, registration_loader, image_loader, *, account_voxel_quantization=True):
    """Return a geometry-only proposal and evidence. Relinking is required.

    registration_loader(frame) supplies 'full_local' and 'full_coarse' from
    the temporal pass. image_loader(frame) supplies the current raw TIFF.
    Distinct observed outgoing branches protect transiently adjacent real cells.
    Independent incoming continuations protect bodies whose current or earlier
    images contain distinct 3D basins along the same unbroken continuation
    histories. Historical geometry comes from the immutable input sequence.
    Reviewed initialization is fixed only in the first frame; its distinct
    identities remain evidence against later fusion along independent links.
    Later geometry is not frozen. This is evidence
    at the existing smoothing scale, not a calibrated merge probability.
    """
    incoming = {(e['to_frame'], e['to_cell_id']):
                (e['from_frame'], e['from_cell_id'], e['kind'])
                for e in lineage['edges']}
    original_bodies = {(int(f['frame']), c['cell_id']): c
                       for f in lineage['frames'] for c in f['cells']}
    frames = deepcopy(lineage['frames'])
    spacing = np.asarray(manifest['coordinate_system']['spacing_xyz'])
    events, aliases = [], {}
    history_saddle_cache = {}
    for i in reversed(range(len(frames)-1)):
        current = frames[i]['cells']
        future = frames[i+1]['cells']
        if not current or not future:
            aliases = {}
            continue
        f = frames[i]['frame']
        future_ids = {c['cell_id'] for c in future}
        destinations = {}
        for edge in lineage['edges']:
            if edge['from_frame'] == f:
                target = aliases.get(edge['to_cell_id'],edge['to_cell_id'])
                if target in future_ids:
                    destinations.setdefault(edge['from_cell_id'],set()).add(target)
        projected = _project(future,registration_loader(f),spacing)
        aliases = {}
        image = None
        for child, group in _groups(current,projected,account_voxel_quantization):
            branches = [destinations.get(c['cell_id'],set()) for c in group]
            if all(branches) and any(a.isdisjoint(b) for a,b in combinations(branches,2)):
                continue
            if image is None:
                image = image_loader(f)
            saddle = _saddle(image,group,spacing)
            uncertainty = float(np.sqrt(child['fit_mse']))
            # This comparative intensity scale is a model assumption, not a
            # calibrated split probability or a threshold learned from GT.
            predecessors = [incoming.get((f, c['cell_id'])) for c in group]
            independently_continued = (
                all(p is not None and p[2] == 'continuation' for p in predecessors)
                and len({(p[0], p[1]) for p in predecessors}) == len(group))
            # A future merged detection and uncertain registration must not
            # erase two independently continued, currently separated basins.
            # Same-basin observations remain eligible for duplicate repair;
            # a missing predecessor or a shared division is not protection.
            history = []
            reviewed_identity_history = False
            previous_keys = [(f, c['cell_id']) for c in group]
            # Trace the same independently continued identities into the
            # unmodified input sequence. A current blurred valley cannot undo
            # earlier observed separation of these same bodies. One scale is
            # deliberately retained here; scale probes remain diagnostic.
            if independently_continued and saddle <= 0.:
                while True:
                    previous = [incoming.get(key) for key in previous_keys]
                    if (any(p is None or p[2] != 'continuation' for p in previous)
                            or len({(p[0], p[1]) for p in previous}) != len(group)
                            or len({p[0] for p in previous}) != 1
                            or any(p[0] >= key[0] for p, key in zip(previous, previous_keys))):
                        break
                    previous_keys = [(p[0], p[1]) for p in previous]
                    if any(key not in original_bodies for key in previous_keys):
                        break
                    pf = previous_keys[0][0]
                    cache_key = tuple(sorted(previous_keys))
                    if cache_key not in history_saddle_cache:
                        history_saddle_cache[cache_key] = _saddle(image_loader(pf),
                            [original_bodies[key] for key in previous_keys], spacing)
                    historical_saddle = history_saddle_cache[cache_key]
                    historical_cells = [original_bodies[key] for key in previous_keys]
                    distinct_geometry = len({(tuple(c['center_xyz']), tuple(np.asarray(c['shape_matrix']).ravel()))
                                             for c in historical_cells}) == len(group)
                    reviewed_identity_history = (pf == lineage['frames'][0]['frame']
                        and distinct_geometry
                        and all(c.get('initialization') == 'human_reviewed_boundary' for c in historical_cells))
                    history.append(dict(frame=pf, source_ids=[k[1] for k in previous_keys],
                                        saddle=historical_saddle, reviewed_independent_boundary=reviewed_identity_history))
                    if historical_saddle > 0. or reviewed_identity_history:
                        break
            historical_separation = any(e['saddle'] > 0. for e in history)
            protected_basins = independently_continued and (saddle > 0. or historical_separation)
            protected = protected_basins or (independently_continued and reviewed_identity_history)
            reviewed_boundary = (i == 0 and all(c.get('initialization') == 'human_reviewed_boundary' for c in group))
            accept = saddle <= uncertainty and not protected and not reviewed_boundary
            members = [c['cell_id'] for c in group]
            events.append(dict(frame=f,source_ids=members,future_id=child['cell_id'],saddle=saddle,registration_uncertainty=uncertainty,
                               independent_predecessors=bool(independently_continued),
                               protected_observed_basins=bool(protected_basins), historical_basin_evidence=history,
                               protected_reviewed_identity_history=bool(independently_continued and reviewed_identity_history),
                               protected_reviewed_boundary=reviewed_boundary, merge=bool(accept)))
            if accept:
                keep = min(group,key=lambda c:_rho(c['center_xyz'],child))
                keep.update(center_xyz=_owned_center(image,group,current),shape_matrix=child['shape_matrix'])
                aliases.update({cid:keep['cell_id'] for cid in members})
        current[:] = [c for c in current if aliases.get(c['cell_id'],c['cell_id'])==c['cell_id']]
    return dict(coordinate_system=lineage['coordinate_system'],frames=frames,gt_access=False),events
