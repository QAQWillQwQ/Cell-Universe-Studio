"""Experimental SPD tensor plateau for merged CellLumen support; no GT or IO.

All geometry uses output voxel spacing, never detector-internal Z scaling.
No center/count/group/name changes. Unsupported fits return the original row.
"""
import csv
import io
import math
import numpy as np
from scipy import ndimage

SHAPE_FIELDS=('majorRadius','bRadius','minorRadius','theta_x','theta_y','theta_z')
RADIUS_FIELDS=SHAPE_FIELDS[:3]
ANGLE_FIELDS=SHAPE_FIELDS[3:]
# Numerical safeguards and robust-normal constants below are inherited from
# CellLumen.cpp; they are not new biological thresholds.
EPS=1e-6
NEIGHBORS=ndimage.generate_binary_structure(3,1)

def rotation(angles):
    x,y,z=map(float,angles);cx,sx=math.cos(x),math.sin(x);cy,sy=math.cos(y),math.sin(y);cz,sz=math.cos(z),math.sin(z)
    return np.array([[cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],
        [sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],[-sy,cy*sx,cy*cx]])

def euler(matrix):
    y=math.asin(float(np.clip(-matrix[2,0],-1,1)))
    if abs(math.cos(y))>EPS:x=math.atan2(matrix[2,1],matrix[2,2]);z=math.atan2(matrix[1,0],matrix[0,0])
    else:x=math.atan2(-matrix[1,2],matrix[1,1]);z=0.
    return np.array([x,y,z])

def geometry(row,z_scale):
    center=np.array([float(row['x']),float(row['y']),float(row['z'])*z_scale])
    radii=np.array([float(row[k]) for k in RADIUS_FIELDS]);rot=rotation([row[k] for k in ANGLE_FIELDS])
    assert np.isfinite(center).all() and np.isfinite(radii).all() and (radii>0).all() and np.isfinite(rot).all()
    return center,radii,rot

def percentile(values,q):
    values=np.asarray(values);assert values.size
    index=int(math.floor(q*(values.size-1)))
    return float(np.partition(values,index)[index])

def moment(points,anchor,z_scale):
    points=np.asarray(points,float);assert points.ndim==2 and points.shape[1]==3 and len(points)
    mu=points.mean(0);delta=points-anchor
    box=np.diag([1.,1.,z_scale*z_scale])/12.
    fixed=delta.T@delta/len(points)+box
    centered=(points-mu).T@(points-mu)/len(points)+box
    values,basis=np.linalg.eigh(fixed);order=np.argsort(-values,kind='stable');values=values[order];basis=basis[:,order]
    assert np.isfinite(fixed).all() and (values>0).all()
    return dict(center=mu,matrix=fixed,centered=centered,values=values,basis=basis)

def union_rho(points,source_geometry,scale):
    rho=np.full(len(points),np.inf)
    for center,radii,rot in source_geometry:
        local=(points-center)@rot
        rho=np.minimum(rho,np.sqrt(np.sum((local/(radii*scale))**2,axis=1)))
    return rho

def owner(points,seeds):
    """One global object assignment; exact ties use final row then source ID.

    All original seeds and rescue seeds participate for every group. No
    group-specific neighbor truncation and no tolerance-induced double owner.
    """
    seeds=sorted(seeds,key=lambda s:(s['final_row_1based'],s['source_id']))
    best=np.full(len(points),np.inf);assignment=np.full(len(points),-1,int)
    for seed in seeds:
        distance=np.sum((points-np.asarray(seed['center']))**2,axis=1)
        take=distance<best
        best[take]=distance[take];assignment[take]=seed['final_row_1based']
    return assignment

def validate_mapping(baseline,final,mapping,decisions,z_scale):
    assert baseline and final
    assert len({r['name'] for r in final})==len(final)
    for r in baseline+final:geometry(r,z_scale)
    mapped=mapping['originals'];assert len(mapped)==len(baseline)
    assert {m['original_row_1based'] for m in mapped}==set(range(1,len(baseline)+1))
    byrow={m['original_row_1based']:m for m in mapped};seeds=[]
    for i,row in enumerate(baseline,1):
        m=byrow[i];j=m['output_row_1based'];a=m['saved_original_row_1based']
        assert 1<=j<=len(final) and 1<=a<=len(baseline) and final[j-1]==baseline[a-1]
        assert m['original_name']==row['name'] and m['saved_name']==final[j-1]['name']
        seeds.append(dict(center=geometry(row,z_scale)[0],final_row_1based=j,source_id=i))
    represented={s['final_row_1based'] for s in seeds}
    rescues=mapping['rescues'];assert {r['output_row_1based'] for r in rescues}==set(range(1,len(final)+1))-represented
    for r in rescues:
        j=r['output_row_1based'];assert final[j-1]['name']==r['name']
        seeds.append(dict(center=geometry(final[j-1],z_scale)[0],final_row_1based=j,source_id=len(baseline)+j))
    assert {s['final_row_1based'] for s in seeds}==set(range(1,len(final)+1))
    groups=[];seen=set();claimed=set()
    for decision in decisions:
        members=decision['original_rows'];assert len(members)>=2 and len(set(members))==len(members)
        assert not seen.intersection(members);seen.update(members)
        if not decision['accepted']:continue
        anchor=decision['hypothetical_kept_original_row'];assert anchor in members
        j=byrow[anchor]['output_row_1based'];assert j not in claimed;claimed.add(j)
        assert {m['original_row_1based'] for m in mapped if m['output_row_1based']==j}==set(members)
        assert all(byrow[i]['saved_original_row_1based']==anchor for i in members)
        assert final[j-1]==baseline[anchor-1]
        groups.append(dict(group_index=decision['group_index'],original_rows=sorted(members),anchor_original_row=anchor,final_row_1based=j))
    assert {j for j in represented if sum(m['output_row_1based']==j for m in mapped)>1}==claimed
    return groups,seeds

def tensor_change(previous,current):
    """Maximum symmetric relative directional semiaxis change of two SPDs.

    Generalized eigenvalues are squared relative semiaxes. Whitening is only
    a coordinate transform; no diagonal regularization or eigenvalue clipping.
    """
    previous=np.asarray(previous,float);current=np.asarray(current,float)
    assert previous.shape==current.shape==(3,3)
    assert np.isfinite(previous).all() and np.isfinite(current).all()
    assert np.allclose(previous,previous.T) and np.allclose(current,current.T)
    values,basis=np.linalg.eigh(previous);assert (values>0).all()
    assert (np.linalg.eigvalsh(current)>0).all()
    inverse_sqrt=(basis*(1./np.sqrt(values)))@basis.T
    relative=inverse_sqrt@current@inverse_sqrt
    relative=(relative+relative.T)*.5 # Floating point roundoff only.
    ratios=np.linalg.eigvalsh(relative);assert (ratios>0).all() and np.isfinite(ratios).all()
    semiaxis_ratios=np.sqrt(ratios)
    return float(np.max(np.abs(semiaxis_ratios-1)/np.maximum(semiaxis_ratios,1)))

def pair_change(a,b):
    shape=tensor_change(a['moment']['matrix'],b['moment']['matrix'])
    # Principal radii give a rotation-invariant normalization and never a
    # larger denominator than v1 mean world radii (concavity of sqrt).
    mean_radius=float(np.mean([a['principal_radii'],b['principal_radii']]))
    assert np.isfinite(mean_radius) and mean_radius>0
    shift=float(np.linalg.norm(a['moment']['center']-b['moment']['center'])/mean_radius)
    return dict(shape_change=shape,centroid_change=shift,change=max(shape,shift))

def stable_run(levels,limit):
    """Longest contiguous plateau: every pair passes; invalid levels split.

    Pairwise checking excludes slow cumulative growth/rotation/translation
    whose adjacent steps all pass. Equal lengths retain the earlier plateau.
    """
    best=None
    for start in range(len(levels)):
        if not levels[start]['valid']:continue
        for end in range(start+1,len(levels)):
            if not levels[end]['valid']:break
            if any(pair_change(levels[i],levels[end])['change']>limit+EPS for i in range(start,end)):break
            if best is None or end-start>best[1]-best[0]:best=(start,end)
    return best

def full_basis(levels,selected,run,config,prior):
    """Export the selected SPD; eigenvector identity is not a shape gate."""
    chosen=levels[selected]['moment'];vals=chosen['values'];basis=chosen['basis'].copy()
    assert np.isfinite(vals).all() and (vals>0).all()
    assert np.allclose(basis.T@basis,np.eye(3))
    for i in range(3):
        if basis[:,i]@prior[:,i]<0:basis[:,i]*=-1
    if np.linalg.det(basis)<0:basis[:,2]*=-1
    assert np.allclose(basis@np.diag(vals)@basis.T,chosen['matrix'])
    return basis,dict(reason='selected_SPD_eigenbasis_export_no_axis_identity_gate',eigenvalues=vals.tolist())

def fit_group(volume,baseline,final,group,seeds,config):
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
        # Group scale bounds come from the deduplicated unexpanded union, not
        # from the retained fragment's old axes. They only reject; never clamp.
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
        if np.any(ratio<config['radius_min_ratio']) or np.any(ratio>config['radius_max_ratio']):info['reason']='group_union_scale_bounds';log['reason']=info['reason'];break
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

def fit_frame(volume,baseline,final,mapping,decisions,config):
    assert isinstance(volume,np.ndarray) and volume.ndim==3 and min(volume.shape)>0
    groups,seeds=validate_mapping(baseline,final,mapping,decisions,config['z_scale'])
    result=[dict(row) for row in final];diagnostics=[]
    for group in groups:
        updated,diagnostic=fit_group(volume,baseline,final,group,seeds,config)
        result[group['final_row_1based']-1]=updated;diagnostics.append(diagnostic)
    targets={g['final_row_1based'] for g in groups}
    for i,(a,b) in enumerate(zip(final,result),1):
        changed={k for k in a if a[k]!=b[k]}
        assert changed<=set(SHAPE_FIELDS) and (i in targets or not changed)
    assert len(result)==len(final)
    return result,dict(groups=diagnostics,accepted_groups=len(groups),processed_groups=len(diagnostics),
        fitted=sum(d['status']=='fitted' for d in diagnostics),fallback=sum(d['status']=='fallback' for d in diagnostics),
        all_accepted_groups_processed=True,all_name_xyz_count_frozen=True,all_nonmerged_and_rescue_fields_unchanged=True)

def patch_csv(original_bytes,original_rows,new_rows):
    """Preserve header and each untouched record verbatim, including CRLF.

    This experimental exporter accepts the existing one-line Pavac schema.
    It rejects embedded line breaks instead of silently rewriting other rows.
    """
    lines=original_bytes.splitlines(keepends=True);assert len(lines)==len(original_rows)+1
    assert len(new_rows)==len(original_rows)
    header=list(original_rows[0]);assert list(csv.reader([lines[0].decode('utf-8-sig').rstrip('\r\n')]))[0]==header
    out=[lines[0]];changed=[]
    for i,(raw,before,after) in enumerate(zip(lines[1:],original_rows,new_rows),1):
        assert next(csv.DictReader([lines[0].decode('utf-8-sig'),raw.decode()]))==before
        if before==after:out.append(raw);continue
        assert {k for k in before if before[k]!=after[k]}<=set(SHAPE_FIELDS)
        terminator='\r\n' if raw.endswith(b'\r\n') else ('\n' if raw.endswith(b'\n') else '')
        buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=header,lineterminator=terminator);writer.writerow(after)
        out.append(buf.getvalue().encode());changed.append(i)
    result=b''.join(out)
    parsed=list(csv.DictReader(io.StringIO(result.decode('utf-8-sig'),newline='')));assert parsed==new_rows
    return result,changed
