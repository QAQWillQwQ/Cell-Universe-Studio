"""Shared-support scene review, without GT or biological identity inference.

Geometry is fixed for each caller-supplied plan, but is not privileged by name,
body count or input order. Previously optimized geometry has already seen this
image. The paired two-standard-error gate and block BIC are declared heuristics,
not a calibrated probability. Correlated blocks and imperfect fluorescence
models limit all results. Unresolved cases require review, never a forced split.
"""
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.optimize import nnls
from hayes_tracking.run_timing import span

MODELS = tuple((b, t) for b in ('constant', 'affine', 'quadratic') for t in ('mask', 'smooth'))
DEFAULT_MEMORY_BUDGET_BYTES = 512 * 1024**2
HEURISTIC = ('Consensus across six declared fluorescence models; paired block mean exceeds two naive block standard errors, '
             'voxel validation error decreases, and BIC including nine geometry parameters per body improves. '
             'This is not a probability or a biological identity certificate. Geometry was not independently held out.')


def _geometry_key(c):
    # Signed zero has identical geometry and must not create a false identity
    # disagreement merely because an off-diagonal entry was serialized as -0.
    return tuple(float(v if v != 0 else 0.).hex() for v in np.r_[np.asarray(c['center_xyz'],float),np.asarray(c['shape_matrix'],float).ravel()])


def geometry_key(cells):
    """Exact geometry equality, independent of IDs and body list order."""
    return tuple(sorted(_geometry_key(c) for c in cells))


def _validate(image, plans, neighbors, spacing, extent):
    image=np.asarray(image);spacing=np.asarray(spacing,float)
    if image.ndim!=3 or min(image.shape)==0 or not np.issubdtype(image.dtype,np.number) or np.iscomplexobj(image):
        raise ValueError('Expected nonempty real numeric ZYX image')
    if spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0):
        raise ValueError('Expected three finite positive XYZ spacings')
    if not np.isfinite(extent) or extent<=0:raise ValueError('Extent must be finite and positive')
    if not isinstance(plans,dict) or not plans or any(not isinstance(n,str) or not n for n in plans):
        raise ValueError('Plans must be a nonempty dictionary with nonempty string names')
    plans={n:list(v) for n,v in plans.items()};neighbors=list(neighbors)
    bodies=[c for cs in plans.values() for c in cs]
    if not bodies:raise ValueError('At least one scene body is needed to define shared support')
    for c in bodies+neighbors:
        center=np.asarray(c['center_xyz'],float);shape=np.asarray(c['shape_matrix'],float)
        if center.shape!=(3,) or shape.shape!=(3,3) or not np.isfinite(center).all() or not np.isfinite(shape).all():
            raise ValueError('Bodies need finite XYZ centers and 3 by 3 shape matrices')
        if not np.allclose(shape,shape.T,rtol=1e-10,atol=1e-12) or np.linalg.eigvalsh(shape).min()<=0:
            raise ValueError('Shape matrices must be symmetric positive definite')
    return image,plans,neighbors,spacing


def _columns(xyz,cell,template):
    delta=xyz-np.asarray(cell['center_xyz'],float)
    r=np.einsum('ij,ij->i',delta,np.linalg.solve(np.asarray(cell['shape_matrix'],float),delta.T).T)
    if template=='mask':return (r<=1).astype(float)[:,None]
    return np.column_stack((np.maximum(1-r,0),np.exp(-2*r)*(r<=4)))


def _fit(bg,positive,y):
    basis,singular,_=np.linalg.svd(bg,full_matrices=False)
    rank=int(np.sum(singular>np.finfo(float).eps*max(bg.shape)*singular[0]))
    q=basis[:,:rank];ry=y-q@(q.T@y)
    weights=np.zeros(positive.shape[1])
    if positive.shape[1]:
        rx=positive-q@(q.T@positive);norms=np.linalg.norm(rx,axis=0)
        valid=norms>np.finfo(float).eps*max(len(y),1)
        if valid.any():weights[valid]=nnls(rx[:,valid]/norms[valid],ry,maxiter=10000)[0]/norms[valid]
    off=np.linalg.lstsq(bg,y-positive@weights,rcond=None)[0]
    return off,weights


def _fit_compressed(bg,positive,y,original_rows):
    basis,singular,_=np.linalg.svd(bg,full_matrices=False)
    rank=int(np.sum(singular>np.finfo(float).eps*max(original_rows,bg.shape[1])*singular[0]))
    q=basis[:,:rank];ry=y-q@(q.T@y)
    weights=np.zeros(positive.shape[1])
    if positive.shape[1]:
        rx=positive-q@(q.T@positive);norms=np.linalg.norm(rx,axis=0)
        valid=norms>np.finfo(float).eps*max(original_rows,1)
        if valid.any():weights[valid]=nnls(rx[:,valid]/norms[valid],ry,maxiter=10000)[0]/norms[valid]
    # NumPy's rcond=None uses eps * max(original bg.shape), not compressed rows.
    rcond=np.finfo(float).eps*max(original_rows,bg.shape[1])
    off=np.linalg.lstsq(bg,y-positive@weights,rcond=rcond)[0]
    return off,weights


def _stream_memory_estimate(chunk,blocks,columns,scenes):
    # Chunk coordinates, targets, design and QR work/copies; persistent block
    # aggregates and per-scene error sums; two QRs, fit work and small matrices.
    value=8*(chunk*(40+8*columns)+blocks*(3*columns+2*scenes+12)+12*columns*columns)
    return (5*value+3)//4


def _score_scenes_chunked(image,plans,neighbors,spacing,*,extent=2.,background='quadratic',template='smooth',
                 memory_budget_bytes=DEFAULT_MEMORY_BUDGET_BYTES, chunk_voxels=8192):
    try:
        if (background,template) not in MODELS:raise ValueError('Unsupported background or body template')
        if isinstance(memory_budget_bytes,(bool,np.bool_)) or not isinstance(memory_budget_bytes,(int,np.integer)) or memory_budget_bytes<=0:
            raise ValueError('Memory budget must be a positive integer number of bytes')
        if isinstance(chunk_voxels,(bool,np.bool_)) or not isinstance(chunk_voxels,(int,np.integer)) or chunk_voxels<=0:
            raise ValueError('Chunk size must be a positive integer number of voxels')
        image,plans,neighbors,spacing=_validate(image,plans,neighbors,spacing,extent)
        plans={n:sorted(cs,key=_geometry_key) for n,cs in sorted(plans.items())}
        neighbors=sorted(neighbors,key=_geometry_key)
        bodies=[c for cs in plans.values() for c in cs]
        widths=[extent*np.sqrt(np.diag(c['shape_matrix'])) for c in bodies]
        lower=np.min([np.asarray(c['center_xyz'])-w for c,w in zip(bodies,widths)],axis=0)
        upper=np.max([np.asarray(c['center_xyz'])+w for c,w in zip(bodies,widths)],axis=0)
        if not np.isfinite(widths).all() or not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError('Geometry and extent exceed finite ROI coordinates')
        bounds=np.asarray(image.shape[::-1]);lo=np.floor(np.clip(lower,0,bounds)).astype(int)
        hi=np.clip(np.ceil(np.clip(upper,-1,bounds))+1,0,bounds).astype(int)
        common=dict(background=background,template=template,extent=float(extent),roi_lo=lo.tolist(),roi_hi=hi.tolist(),
                    memory_budget_bytes=int(memory_budget_bytes),implementation='all_voxel_chunked_shared_QR_v1')
        if np.any(hi<=lo):return dict(status='outside_image',**common)
        relative_spacing=spacing/max(spacing)
        blo=np.floor(lo*relative_spacing/2).astype(np.int64)
        bhi=np.floor((hi-1)*relative_spacing/2).astype(np.int64)
        bshape=bhi-blo+1;n=int(np.prod(bshape,dtype=object));size=hi-lo;voxels=int(np.prod(size,dtype=object))
        possible=[]
        for cell in neighbors:
            width=(2 if template=='smooth' else 1)*np.sqrt(np.diag(cell['shape_matrix']))
            if not (np.any(np.asarray(cell['center_xyz'])+width<lo) or np.any(np.asarray(cell['center_xyz'])-width>hi)):
                possible.append(cell)
        unique={_geometry_key(c):c for c in possible+bodies}
        keys=sorted(unique);cells=[unique[k] for k in keys];key_index={key:i for i,key in enumerate(keys)}
        perbody=2 if template=='smooth' else 1;bgcols={'constant':1,'affine':4,'quadratic':10}[background]
        columns=bgcols+perbody*len(cells)+1
        chunk=min(int(chunk_voxels),voxels)
        estimate=_stream_memory_estimate(chunk,n,columns,len(plans))
        common.update(estimated_peak_bytes=estimate,chunk_voxels=chunk,
            memory_estimate_scope='Additional scorer arrays: chunk design and QR work, full block aggregates, block errors, fit work; 25 percent allowance; caller image excluded')
        if estimate>memory_budget_bytes:
            return dict(status='resource_limit',reason='Estimated chunk and block working memory exceeds configured budget',
                        voxels=voxels,block_upper_bound=n,neighbor_upper_bound=len(possible),**common)
        def chunks():
            for begin in range(0,voxels,chunk):
                ids=np.arange(begin,min(begin+chunk,voxels),dtype=np.int64)
                x=ids%size[0]+lo[0];y=(ids//size[0])%size[1]+lo[1];z=ids//(size[0]*size[1])+lo[2]
                yield np.column_stack((x,y,z)),image[z,y,x].astype(float)
        total=0.;mean=0.;M2=0.;raw_scale=1.
        for xyz,raw in chunks():
            if not np.isfinite(raw).all():raise ValueError('Nonfinite image samples in shared support')
            count=len(raw);part_mean=float(raw.mean());delta=part_mean-mean;new=total+count
            M2+=float(np.sum((raw-part_mean)**2))+delta*delta*total*count/new
            mean+=delta*count/new;total=new;raw_scale=max(raw_scale,float(np.max(np.abs(raw))))
        sd=float(np.sqrt(M2/total))
        if not np.isfinite(mean) or not np.isfinite(sd) or not np.isfinite(sd*sd):
            return dict(status='fit_failed',reason='Finite image values exceed supported variance range',**common)
        if sd<=np.finfo(float).eps*raw_scale*16:return dict(status='flat_image',voxels=voxels,**common)
        side=2*float(max(spacing)) if max(spacing)<=np.finfo(float).max/2 else None
        common.update(voxels=voxels,blocks=n,block_side_physical=side,block_side_relative_to_max_spacing=2.)
        # Encoded block indices increase in X, then Y, then Z dictionary order.
        bid=np.arange(n,dtype=np.int64)
        bz=bid%bshape[2]+blo[2];by=(bid//bshape[2])%bshape[1]+blo[1];bx=bid//(bshape[2]*bshape[1])+blo[0]
        block_folds=(bx+by+bz)%2
        if n<4 or len(np.unique(block_folds))!=2:
            return dict(status='insufficient_blocks',reason='Missing validation partition',**common)
        center=(lo+hi-1)/2;radius=np.maximum((hi-lo)/2,1.)
        def design(xyz,raw):
            x,y,z=((xyz-center)/radius).T;bg=np.ones((len(xyz),1))
            if background in ('affine','quadratic'):bg=np.column_stack((bg,x,y,z))
            if background=='quadratic':bg=np.column_stack((bg,x*x,x*y,x*z,y*y,y*z,z*z))
            cols=[_columns(xyz,c,template) for c in cells]
            D=np.column_stack([bg]+cols+[((raw-mean)/sd)[:,None]])
            block=np.floor(xyz*relative_spacing/2).astype(np.int64)
            local=block-blo;index=(local[:,0]*bshape[1]+local[:,1])*bshape[2]+local[:,2]
            return D,index,block.sum(axis=1)%2
        sums=np.zeros((n,columns));counts=np.zeros(n,dtype=np.int64)
        QR=[None,None];training_rows=[0,0];supported=np.zeros(len(cells),dtype=bool)
        for xyz,raw in chunks():
            D,index,folds=design(xyz,raw)
            supported|=np.any(D[:,bgcols:-1].reshape(len(raw),len(cells),perbody)!=0,axis=(0,2))
            counts+=np.bincount(index,minlength=n)
            for j in range(columns):sums[:,j]+=np.bincount(index,weights=D[:,j],minlength=n)
            for fold in (0,1):
                selected=D[folds==fold];training_rows[fold]+=len(selected)
                if len(selected):
                    stack=selected if QR[fold] is None else np.vstack((QR[fold],selected))
                    QR[fold]=np.linalg.qr(stack,mode='r')
        assert np.all(counts>0) and int(counts.sum())==voxels
        block_design=sums/counts[:,None]
        def cell_columns(cs):
            return [bgcols+perbody*key_index[_geometry_key(c)]+j for c in cs for j in range(perbody)]
        kept=[c for c in possible if supported[key_index[_geometry_key(c)]]]
        if not any(supported[key_index[_geometry_key(c)]] for c in bodies):
            return dict(status='outside_image',reason='No scene body has support in image',**common)
        neighbor_cols=cell_columns(kept);fits={};results={};indices={}
        for name,cs in plans.items():
            positive=neighbor_cols+cell_columns(cs);indices[name]=positive
            bgblock=block_design[:,:bgcols];bf=block_design[:,positive];yblock=block_design[:,-1]
            rank=int(np.linalg.matrix_rank(np.column_stack((bgblock,bf))))
            if n<=rank+1 or any(int(np.sum(block_folds==f))<=rank+1 for f in (0,1)):
                return dict(status='insufficient_blocks',reason='Too few physical blocks relative to fitted basis',failed_scene=name,rank=rank,**common)
            fits[name]=[]
            for test in (0,1):
                R=QR[1-test]
                off,coef=_fit_compressed(R[:,:bgcols],R[:,positive],R[:,-1],training_rows[1-test])
                fits[name].append((off,coef))
            off,coef=_fit(bgblock,bf,yblock);resid=yblock-bgblock@off-bf@coef;rss=float(resid@resid)
            k=bgcols+perbody*(len(kept)+len(cs));base=n*np.log(max(rss/n,np.finfo(float).eps))
            results[name]=dict(body_count=len(cs),block_rss=rss,conditional_bic=float(base+k*np.log(n)),
                selected_geometry_bic=float(base+(k+9*len(cs))*np.log(n)),
                target_weights=coef[-perbody*len(cs):].tolist() if cs else [],
                cv_fits=[dict(background=o.tolist(),body_weights=c.tolist()) for o,c in fits[name]])
        error_blocks={name:np.zeros(n) for name in plans};error_totals={name:0. for name in plans}
        for xyz,raw in chunks():
            D,index,folds=design(xyz,raw)
            for name in plans:
                error=np.empty(len(raw));positive=indices[name]
                for fold in (0,1):
                    use=folds==fold;off,coef=fits[name][fold]
                    error[use]=(D[use,-1]-D[use,:bgcols]@off-D[use][:,positive]@coef)**2
                error_totals[name]+=float(error.sum())
                error_blocks[name]+=np.bincount(index,weights=error,minlength=n)
        for name in plans:
            mse=error_totals[name]/voxels
            results[name].update(cv_normalized_mse=float(mse),cv_mse=float(mse*sd**2))
        comparisons=[]
        for left,right in combinations(sorted(plans),2):
            bd=(error_blocks[left]-error_blocks[right])/counts
            comparisons.append(dict(left=left,right=right,
                cv_normalized_mse_delta=float((error_totals[left]-error_totals[right])/voxels),
                equal_block_mean_delta=float(bd.mean()),equal_block_naive_se=float(bd.std(ddof=1)/np.sqrt(n)),
                conditional_bic_delta=results[left]['conditional_bic']-results[right]['conditional_bic'],
                selected_geometry_bic_delta=results[left]['selected_geometry_bic']-results[right]['selected_geometry_bic']))
        scalars=[v for r in results.values() for k,v in r.items() if isinstance(v,(int,float))]
        scalars += [v for r in comparisons for v in r.values() if isinstance(v,(int,float))]
        if not np.isfinite(scalars).all():return dict(status='fit_failed',reason='Nonfinite fit result',**common)
        return dict(status='scored',neighbor_ids=[str(c.get('cell_id','')) for c in kept],plans=results,
                    comparisons=comparisons,training_voxels_by_fold=training_rows,unique_body_bases=len(cells),**common)
    except (ValueError,TypeError,KeyError,IndexError,OverflowError) as exc:
        return dict(status='invalid_input',reason=str(exc),background=background,template=template)
    except (RuntimeError,np.linalg.LinAlgError) as exc:
        return dict(status='fit_failed',reason=str(exc),background=background,template=template)


def score_scenes(image, plans, neighbors, spacing, *, extent=2., background='quadratic', template='smooth',
                 memory_budget_bytes=DEFAULT_MEMORY_BUDGET_BYTES):
    """Score every ROI voxel with bounded chunk arrays and the original models.

    Both validation folds accumulate QR of a common body design. Each scene
    uses its own columns and nonnegative amplitudes. Spatial block means and
    validation errors remain complete; no voxel or proposal is sampled away.
    The original training count controls numerical rank and norm cutoffs.
    Working-array estimates are checked before chunk or block allocation.
    """
    return _score_scenes_chunked(image, plans, neighbors, spacing, extent=extent,
        background=background, template=template, memory_budget_bytes=memory_budget_bytes)


def _direction(report,winner,other):
    for pair in report['comparisons']:
        if {pair['left'],pair['right']}=={winner,other}:
            sign=1 if pair['left']==other else -1
            mean=sign*pair['equal_block_mean_delta'];se=pair['equal_block_naive_se']
            cv=sign*pair['cv_normalized_mse_delta'];bic=sign*pair['selected_geometry_bic_delta']
            return {'winner':winner,'other':other,'paired_improvement':mean,'paired_naive_se':se,
                    'cv_improvement':cv,'selected_bic_improvement':bic,
                    'passes':bool(mean>2*se and cv>0 and bic>0)}
    raise ValueError('Missing comparison')


def compare_scenes(image, plans, neighbors, spacing, *, extent=2., selected_name=None, motion_priors=None,
                   memory_budget_bytes=DEFAULT_MEMORY_BUDGET_BYTES, required_dominance=None):
    """Require six-model dominance, pooling exactly identical geometry.

    Returns selected only with a unique robust geometric winner and a unique
    identity plan. Exact geometric ties use caller-supplied motion_priors only;
    absent or equal priors leave needs_review. No biological identity is inferred
    from brightness. selected_name identifies the caller's current scene, so
    changed is useful even when no modification is justified.
    """
    try:
        image,plans,neighbors,spacing=_validate(image,plans,neighbors,spacing,extent)
        if selected_name is not None and selected_name not in plans:raise ValueError('Selected scene not found')
        if motion_priors is not None:
            if set(motion_priors)!=set(plans) or not all(np.isfinite(float(v)) for v in motion_priors.values()):
                raise ValueError('Motion priors must give one finite value for every scene')
        grouped=defaultdict(list)
        for name,cells in plans.items():grouped[geometry_key(cells)].append(name)
        groups=[sorted(names) for _,names in sorted(grouped.items())]
        representatives={names[0]:plans[names[0]] for names in groups}
        groupmap={names[0]:names for names in groups}
        required = None
        if required_dominance is not None:
            if (not isinstance(required_dominance, (list, tuple)) or len(required_dominance) != 2
                    or any(name not in plans for name in required_dominance)):
                raise ValueError('Required dominance must name two existing scenes')
            required = tuple(next(g[0] for g in groups if name in g) for name in required_dominance)
            if required[0] == required[1]:
                raise ValueError('Required dominance needs distinct geometries')
    except (ValueError,TypeError,KeyError,IndexError,OverflowError) as exc:
        return {'status':'invalid_input','reason':str(exc),'selected_name':selected_name,'changed':False}
    reports=[]
    for background,template in MODELS:
        with span('scene_model', background=background, template=template):
            r=score_scenes(image,representatives,neighbors,spacing,extent=extent,background=background,template=template,
                           memory_budget_bytes=memory_budget_bytes)
        reports.append(r)
        if r['status']!='scored':
            return {'status':r['status'],'reason':r.get('reason',r['status']),'selected_name':selected_name,'changed':False,
                    'geometry_groups':groups,'model_reports':reports,'heuristic':HEURISTIC,
                    'memory_budget_bytes':r.get('memory_budget_bytes'),
                    'estimated_peak_bytes':r.get('estimated_peak_bytes')}
        if required is not None:
            counterexample = _direction(r, *required)
            if not counterexample['passes']:
                return dict(status='ruled_out', selected_name=selected_name, changed=False,
                    geometry_groups=groups, model_reports=reports, heuristic=HEURISTIC,
                    required_dominance=list(required_dominance), representative_dominance=list(required),
                    rejection_proof=dict(background=background, template=template, **counterexample),
                    omitted_models=[dict(background=b, template=t) for b,t in MODELS[len(reports):]],
                    reason='A completed model disproves required all-model dominance. Remaining models cannot make this candidate eligible; no alternative winner is inferred.')
    dominance={name:[] for name in representatives};winners=[]
    for name in representatives:
        for r in reports:
            for other in representatives:
                if name!=other:dominance[name].append(dict(background=r['background'],template=r['template'],**_direction(r,name,other)))
        if all(d['passes'] for d in dominance[name]):winners.append(name)
    result={'status':'needs_review','selected_name':selected_name,'changed':False,'geometry_groups':groups,
            'model_reports':reports,'dominance':dominance,'heuristic':HEURISTIC,'reasons':[]}
    if len(winners)!=1:
        result['reasons']=['No unique scene dominates all alternatives across six models']
        return result
    best=winners[0];ids=groupmap[best];result['geometry_winner']=ids
    if len(ids)==1:chosen=ids[0]
    elif motion_priors is not None:
        minimum=min(float(motion_priors[n]) for n in ids);bestids=[n for n in ids if float(motion_priors[n])==minimum]
        if len(bestids)!=1:
            result['reasons']=['Identical geometry has tied motion priors; identity remains ambiguous'];return result
        chosen=bestids[0];result['identity_resolution']='Unique lowest caller-supplied motion prior among identical geometries'
    else:
        result['reasons']=['Identical geometry has multiple identity plans without motion priors'];return result
    result.update(status='selected',selected_name=chosen,changed=selected_name is not None and chosen!=selected_name)
    return result


def validate_dominance_rejection(result):
    """Verify the saved counterexample to an all-model requirement.

    This certifies rejection only. It neither selects the other geometry nor
    substitutes for the six completed fits required when accepting a division.
    """
    if result.get('status') != 'ruled_out' or result.get('changed') is not False:
        raise ValueError('Expected an unchanged, logically rejected comparison')
    reports = result.get('model_reports')
    if not isinstance(reports, list) or not 1 <= len(reports) <= len(MODELS):
        raise ValueError('Missing completed rejection models')
    if [(r.get('background'), r.get('template')) for r in reports] != list(MODELS[:len(reports)]):
        raise ValueError('Rejection models are not an ordered prefix')
    if any(r.get('status') != 'scored' for r in reports):
        raise ValueError('A failed computation is not a dominance counterexample')
    omitted = [dict(background=b, template=t) for b,t in MODELS[len(reports):]]
    if result.get('omitted_models') != omitted:
        raise ValueError('Omitted model ledger mismatch')
    names = result.get('required_dominance')
    groups = result.get('geometry_groups', [])
    if not isinstance(names, (list, tuple)) or len(names) != 2:
        raise ValueError('Missing two required scene names')
    representatives = []
    for name in names:
        memberships = [g for g in groups if isinstance(g, list) and name in g]
        if len(memberships) != 1 or not memberships[0]:
            raise ValueError('Ambiguous required scene representative')
        representatives.append(memberships[0][0])
    if len(set(representatives)) != 2 or result.get('representative_dominance') != representatives:
        raise ValueError('Invalid required geometry pair')
    for index, report in enumerate(reports):
        proof = _direction(report, *representatives)
        fields = ('paired_improvement','paired_naive_se','cv_improvement','selected_bic_improvement')
        if not all(np.isfinite(float(proof[k])) for k in fields) or proof['paired_naive_se'] < 0:
            raise ValueError('Nonfinite or invalid counterexample values')
        if index < len(reports)-1 and not proof['passes']:
            raise ValueError('Rejection must stop at its first counterexample')
    if proof['passes']:
        raise ValueError('Saved comparison does not disprove required dominance')
    expected = dict(background=reports[-1]['background'], template=reports[-1]['template'], **proof)
    if result.get('rejection_proof') != expected:
        raise ValueError('Saved rejection proof differs from recorded model comparison')
    return True
