"""Image support fallback using the inherited connected-support equations.

Called only after the unchanged legacy fitter fails. The caller derives aperture
extent from image geometry. A fragmented baseline is not used as an upper size
limit. Final output must additionally pass the prediction-center exclusion gate.
No image loading, model invocation, annotation access, or global mutation.
"""
import numpy as np
from scipy import ndimage
from cell_lumen_neural_stage.shape_fit import (
    geometry, percentile, union_rho, owner, moment, stable_run, full_basis,
    euler, rotation, NEIGHBORS, EPS, SHAPE_FIELDS,
)

def fit_expanded_support(volume,baseline,final,group,seeds,config):
    row=final[group['final_row_1based']-1];anchor,_,prior=geometry(row,config['z_scale'])
    sources=[geometry(baseline[i-1],config['z_scale']) for i in group['original_rows']]
    log=dict(**group,status='fallback',reason='no_valid_stable_support',attempts=[])
    step=np.array([1.,1.,config['z_scale']]);image_hi=(np.asarray(volume.shape)[::-1]-1)*step
    for attempt in range(config['max_retries']+1):
        scale=config['mask_scale']*config['expansion']**attempt
        bounds=[np.sqrt(np.sum((rot*radii)**2,axis=1))*scale for _,radii,rot in sources]
        lower=np.min([g[0]-b for g,b in zip(sources,bounds)],axis=0);upper=np.max([g[0]+b for g,b in zip(sources,bounds)],axis=0)
        lo=np.maximum(0,np.floor(lower/step).astype(int));hi=np.minimum(np.asarray(volume.shape)[::-1]-1,np.ceil(upper/step).astype(int))
        info=dict(attempt=attempt,aperture_scale=scale,levels=[]);log['attempts'].append(info)
        if np.any(hi<lo):info['reason']='aperture_outside_image';continue
        zz,yy,xx=np.meshgrid(np.arange(lo[2],hi[2]+1),np.arange(lo[1],hi[1]+1),np.arange(lo[0],hi[0]+1),indexing='ij')
        pts=np.column_stack([xx.ravel(),yy.ravel(),zz.ravel()*config['z_scale']]);grid_shape=xx.shape
        values=np.asarray(volume[lo[2]:hi[2]+1,lo[1]:hi[1]+1,lo[0]:hi[0]+1],float).ravel()
        rho=union_rho(pts,sources,scale);owned=owner(pts,seeds)==group['final_row_1based']
        valid=(rho<=1)&owned&np.isfinite(values);shell=values[valid&(rho>=config['shell_inner'])]
        info.update(aperture_voxels=int(np.sum(rho<=1)),owned_finite_voxels=int(valid.sum()),shell_voxels=len(shell))
        if valid.sum()<config['min_voxels']:info['reason']='too_few_owned_voxels';continue
        if len(shell)<16:info['reason']='too_few_shell_voxels';continue
        background=percentile(shell,.5);noise=max(1.4826*percentile(np.abs(shell-background),.5),(percentile(shell,.75)-percentile(shell,.25))/1.349)
        info.update(background=background,noise=noise)
        if not np.isfinite(noise) or noise<=1e-7:info['reason']='zero_or_invalid_shell_noise';continue
        source_seeds=[]
        for center,radii,rot in sources:
            dist=np.sum((pts-center)**2,axis=1)
            eligible=np.flatnonzero(valid&(dist<=(config['seed_ratio']*scale*max(radii))**2))
            if not len(eligible):break
            order=np.lexsort((eligible,dist[eligible],-values[eligible]));source_seeds.append(int(eligible[order[0]]))
        if len(source_seeds)!=len(sources):info['reason']='source_seed_missing';continue
        info['source_seed_xyz']=[pts[i].tolist() for i in source_seeds]
        primary=min(source_seeds,key=lambda i:(-values[i],float(np.sum((pts[i]-anchor)**2)),i))
        seed_snr=(values[primary]-background)/noise
        reference_radius=float(np.max(np.linalg.norm(pts[valid]-anchor,axis=1)))
        # Record the unexpanded union scale for diagnostics only.
        # A fragmented baseline does not bound the accepted support extent.
        reference_mask=valid&(union_rho(pts,sources,1.)<=1)
        if not reference_mask.any():info['reason']='empty_reference_union';continue
        reference_values=moment(pts[reference_mask],anchor,config['z_scale'])['values']
        reference_axes=config['sigma']*np.sqrt(reference_values)
        cropped=np.any(((pts<=0)&(lower<0))|((pts>=image_hi)&(upper>image_hi)),axis=1)
        boundary=(rho>=1.-config['boundary_margin'])|cropped
        levels=[];first_boundary=None
        for level,multiplier in enumerate(np.linspace(config['noise_max'],config['noise_min'],config['steps'])):
            entry=dict(level=level,multiplier=float(multiplier),threshold=float(background+multiplier*noise),valid=False)
            info['levels'].append(entry)
            above=(valid&(values>=entry['threshold'])).reshape(grid_shape)
            labels,_=ndimage.label(above,NEIGHBORS);flat=labels.ravel();label=int(flat[primary]);counts=np.bincount(flat)
            if not label:entry['reason']='primary_seed_below_threshold';levels.append(entry);continue
            if any(flat[i]!=label for i in source_seeds):entry['reason']='source_seeds_disconnected_or_below_threshold';levels.append(entry);continue
            component=flat==label;n=int(component.sum());entry['voxels']=n
            if n<config['min_voxels']:entry['reason']='component_too_small';levels.append(entry);continue
            fraction=n/max(1,int(max(counts[1:])));entry['largest_component_fraction']=fraction
            if fraction+EPS<config['largest_fraction']:entry['reason']='not_dominant_component';levels.append(entry);continue
            boundary_fraction=float(boundary[component].mean());entry['boundary_fraction']=boundary_fraction
            if boundary_fraction>config['boundary_fraction']+EPS:
                entry['reason']='aperture_or_image_boundary';first_boundary=level if first_boundary is None else first_boundary;levels.append(entry);continue
            m=moment(pts[component],anchor,config['z_scale']);shift=float(np.linalg.norm(m['center']-anchor));entry['centroid_shift']=shift
            if shift>config['centroid_ratio']*reference_radius+EPS:entry['reason']='centroid_shift';levels.append(entry);continue
            entry['valid']=True;entry['reason']='valid';entry['support_center']=m['center'].tolist()
            internal=dict(entry,moment=m,world_radii=config['sigma']*np.sqrt(np.diag(m['matrix'])),
                principal_radii=config['sigma']*np.sqrt(m['values']),component=component)
            levels.append(internal)
        run=stable_run(levels,config['stable_axis_change']);info['stable_run']=list(run) if run else None
        if run is None or run[1]-run[0]+1<config['min_stable_levels']:info['reason']='no_long_enough_stable_run';continue
        if first_boundary==run[1]+1 and attempt<config['max_retries']:info['reason']='stable_run_meets_boundary_expand';continue
        chosen=(run[0]+run[1])//2
        if config['relative_seed_contrast']:
            target=float(np.clip(config['relative_seed_fraction']*seed_snr,config['noise_min'],config['noise_max']))
            chosen=min(range(run[0],run[1]+1),key=lambda i:abs(levels[i]['multiplier']-target));info['target_noise_multiplier']=target
        info['selected_level']=chosen
        basis,pca=full_basis(levels,chosen,run,config,prior);info['pca']=pca
        if basis is None:info['reason']=pca['reason'];log['reason']=pca['reason'];break
        selected=levels[chosen];axes=config['sigma']*np.sqrt(selected['moment']['values']);ratio=axes/reference_axes
        info['reference_union_radii']=reference_axes.tolist();info['fitted_to_reference_ratio']=ratio.tolist()
        # A rejected legacy fragment is not an independent bound on nucleus extent.
        # Keep its ratio as evidence; stable connected owned support decides shape.
        info['legacy_fragment_scale_veto_would_reject']=bool(np.any(ratio<config['radius_min_ratio']) or np.any(ratio>config['radius_max_ratio']))
        angles=euler(basis)
        assert np.allclose(rotation(angles)@np.diag(axes**2)@rotation(angles).T,selected['moment']['matrix']*config['sigma']**2,atol=EPS,rtol=EPS)
        updated=dict(row)
        for field,value in zip(SHAPE_FIELDS,[*axes,*angles]):updated[field]=format(float(value),'.15g')
        support=pts[selected['component']]
        log.update(status='fitted',reason='stable_connected_group_support_SPD_plateau',selected_attempt=attempt,
            selected_level=chosen,support_voxels=len(support),support_center=selected['moment']['center'].tolist(),
            fixed_anchor=anchor.tolist(),moment_about_anchor=selected['moment']['matrix'].tolist(),
            radii=axes.tolist(),euler=angles.tolist(),source_seeds_same_component=True,
            support_unique_voxels=True,only_shape_fields_changed=True)
        return updated,log
    if log['reason']=='no_valid_stable_support' and log['attempts']:log['reason']=log['attempts'][-1].get('reason',log['reason'])
    return dict(row),log

