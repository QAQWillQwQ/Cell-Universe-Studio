"""Fixed experimental block likelihood comparison; no biological classifier.

Independent Gaussian block means, free quadratic illumination, nonnegative
neighbor/target amplitudes. BIC is an asymptotic evidence approximation, not
calibrated probability. Physical block size is the existing two coarse voxels.
We report two declared parameter budgets: conditional fixed shape (2) and a
body selected on this same image (2 amplitudes + 3 centers + 6 shape entries).
No data-specific parameter selection is allowed.
"""
import numpy as np
from hayes_tracking.body_presence import body_columns, fit_components, _validate_cell

def score_block_presence(image, cell, others, spacing, extent):
    image=np.asarray(image);spacing=np.asarray(spacing,float)
    if (image.ndim != 3 or min(image.shape) == 0 or spacing.shape != (3,)
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or not np.isfinite(extent) or extent <= 0):
        raise ValueError('Expected nonempty ZYX image, positive XYZ spacing and ROI extent')
    others = list(others)
    if any(other['cell_id'] == cell['cell_id'] for other in others):
        raise ValueError('Target must not also appear among neighboring bodies')
    for body in [cell,*others]:_validate_cell(body)
    center=np.asarray(cell['center_xyz']);radius=np.sqrt(np.diag(cell['shape_matrix']))*extent
    lo=np.maximum(0,np.floor(center-radius).astype(int));hi=np.minimum(image.shape[::-1],np.ceil(center+radius).astype(int)+1)
    if np.any(hi<=lo):return dict(status='outside_image')
    z,y,x=np.mgrid[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]]
    xyz=np.column_stack((x.ravel(),y.ravel(),z.ravel()));target=image[z,y,x].ravel().astype(float)
    if not np.isfinite(target).all():raise ValueError('Nonfinite raw image')
    block=np.floor(xyz*spacing/(2*max(spacing))).astype(int)
    _,idx,counts=np.unique(block,axis=0,return_inverse=True,return_counts=True)
    n=len(counts)
    def aggregate(a):
        a=np.asarray(a)
        if a.ndim==1:return np.bincount(idx,weights=a,minlength=n)/counts
        if not a.shape[1]:return np.empty((n,0))
        return np.column_stack([aggregate(col) for col in a.T])
    sd=target.std();mean=target.mean()
    if sd<=np.finfo(float).eps:return dict(status='flat_image',conditional_log_evidence=0.,selected_log_evidence=0.)
    target=(target-mean)/sd
    bx,by,bz=((xyz-center)/np.maximum(radius,1)).T
    back=np.column_stack((np.ones(len(xyz)),bx,by,bz,bx*bx,bx*by,bx*bz,by*by,by*bz,bz*bz))
    columns=[];ids=[]
    for other in others:
        width=2*np.sqrt(np.diag(other['shape_matrix']))
        if np.any(np.asarray(other['center_xyz'])+width<lo) or np.any(np.asarray(other['center_xyz'])-width>hi):continue
        col=body_columns(xyz,other)
        if np.any(col):columns.extend(col.T);ids.append(other['cell_id'])
    null=np.column_stack(columns) if columns else np.empty((len(xyz),0))
    full=np.column_stack((null,body_columns(xyz,cell)))
    bg=aggregate(back);yy=aggregate(target)
    x0=aggregate(null);x1=aggregate(full)
    if n<=np.linalg.matrix_rank(np.column_stack((bg,x1)))+1:return dict(status='insufficient_blocks')
    rss=[];fitted=[]
    for xx in (x0,x1):
        off,coef=fit_components(bg,xx,yy)
        err=yy-bg@off-xx@coef
        rss.append(float(err@err));fitted.append(dict(background=off.tolist(),amplitude=coef.tolist()))
    floor=np.finfo(float).eps*max(float(yy@yy),1.)
    gain=n*np.log(max(rss[0],floor)/max(rss[1],floor))
    return dict(status='scored',roi_lo=lo.tolist(),roi_hi=hi.tolist(),blocks=n,voxels=len(xyz),neighbors=ids,
      null_rss=rss[0]*sd**2,body_rss=rss[1]*sd**2,twice_log_likelihood_gain=float(gain),
      conditional_log_evidence=float((gain-2*np.log(n))/2),selected_log_evidence=float((gain-11*np.log(n))/2),
      fitted=fitted,raw_mean=float(mean),raw_std=float(sd))
