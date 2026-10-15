"""Continuous image-derived tube descriptors; quadrature is numerical resolution."""
import warnings
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.fft import dct
from common import raw_points

AXIAL=np.linspace(-.5,1.5,41)
RADIAL=np.array([0.,.25,.5,1.])
ANGLES=np.arange(16)*2*np.pi/16
COEFFICIENTS=9
PROFILE_NAMES=[f'f_tube_r{r}_{s}_dct{k}' for r in range(4) for s in ('mean','q10','q90') for k in range(COEFFICIENTS)]
PROFILE_NAMES += [f'f_tube_r{r}_{s}' for r in range(4) for s in ('inner_min','inner_max','middle','endpoint_mean','endpoint_difference','inner_q10_min','inner_q90_max','outside_mean','outside_max')]

def vectorized_nanquantiles(values,quantiles=(.1,.9)):
    """NumPy's linear nanquantile definition, vectorized over short last axes."""
    finite=np.isfinite(values);count=finite.sum(axis=-1)
    ordered=np.sort(np.where(finite,values,np.inf),axis=-1)
    outputs=[]
    for q in quantiles:
        index=q*np.maximum(count-1,0);left=np.floor(index).astype(np.int64);right=np.ceil(index).astype(np.int64)
        a=np.take_along_axis(ordered,left[...,None],axis=-1)[...,0]
        b=np.take_along_axis(ordered,right[...,None],axis=-1)[...,0]
        a=np.where(count>0,a,0.);b=np.where(count>0,b,0.);fraction=index-left
        outputs.append(np.where(count>0,a+(b-a)*fraction,np.nan))
    return outputs

def profiles(volume,p,q,radius,background,noise):
    """Vectorized symmetric descriptors, shape(B,144), physical xyz coordinates."""
    p=np.asarray(p,np.float64);q=np.asarray(q,np.float64)
    radius=np.asarray(radius);background=np.asarray(background);noise=np.asarray(noise)
    delta=q-p;length=np.linalg.norm(delta,axis=1);assert np.all(length>0) and np.all(noise>0) and np.all(radius>0)
    axis=delta/length[:,None];ref=np.eye(3)[np.argmin(np.abs(axis),axis=1)]
    u=np.cross(axis,ref);u/=np.linalg.norm(u,axis=1)[:,None];v=np.cross(axis,u)
    circle=np.cos(ANGLES)[None,:,None]*u[:,None,:]+np.sin(ANGLES)[None,:,None]*v[:,None,:]
    center=p[:,None,:]+AXIAL[None,:,None]*delta[:,None,:]
    loc=center[:,None,:,None,:]+(radius[:,None,None,None,None]*RADIAL[None,:,None,None,None]*circle[:,None,None,:,:])
    coords=raw_points(loc)[...,::-1].reshape(-1,3).T
    sampled=map_coordinates(volume,coords,order=1,mode='constant',cval=np.nan,output=np.float32).reshape(len(p),4,41,16)
    snr=(sampled-background[:,None,None,None])/noise[:,None,None,None]
    outside=np.mean(~np.isfinite(snr),axis=3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        mean=np.nanmean(np.arcsinh(snr),axis=3)
        q10,q90=vectorized_nanquantiles(snr);q10=np.arcsinh(q10);q90=np.arcsinh(q90)
    stacks=np.nan_to_num(np.stack([mean,q10,q90],axis=3),nan=0.,posinf=0.,neginf=0.)
    coeff=dct(stacks,type=2,norm='ortho',axis=2)[:,:,:COEFFICIENTS,:]
    # Reversing endpoints reverses axial samples. Odd DCT coefficients change sign.
    coeff[:,:,1::2,:]=np.abs(coeff[:,:,1::2,:])
    coeff=coeff.transpose(0,1,3,2).reshape(len(p),-1)
    mean=stacks[:,:,:,0];q10=stacks[:,:,:,1];q90=stacks[:,:,:,2]
    inner=(AXIAL>=0)&(AXIAL<=1);left=int(np.argmin(abs(AXIAL)));right=int(np.argmin(abs(AXIAL-1)));mid=int(np.argmin(abs(AXIAL-.5)))
    extra=np.stack([mean[:,:,inner].min(2),mean[:,:,inner].max(2),mean[:,:,mid],
        (mean[:,:,left]+mean[:,:,right])/2,np.abs(mean[:,:,left]-mean[:,:,right]),
        q10[:,:,inner].min(2),q90[:,:,inner].max(2),outside.mean(2),outside.max(2)],axis=2).reshape(len(p),-1)
    out=np.concatenate([coeff,extra],axis=1).astype(np.float32)
    assert out.shape==(len(p),len(PROFILE_NAMES)) and np.isfinite(out).all()
    return out
