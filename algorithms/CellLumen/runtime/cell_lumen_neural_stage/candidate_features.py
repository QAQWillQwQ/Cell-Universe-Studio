"""GT-independent feature extraction, preserved training feature formulas."""
import csv,math
import numpy as np
from scipy.spatial import cKDTree
FEATURES=['f_is_original','f_is_ledger','f_ledger_sample_distance_over_sigma','f_log_sigma_over_frame_radius','f_dog_snr_asinh','f_prominence_snr_asinh','f_core_snr_asinh','f_seed_snr_asinh','f_core_seed_contrast_ratio','f_background_snr_asinh','f_log_noise_over_frame_noise','f_log1p_persistent_scales','f_log1p_support_per_sigma_volume','f_log1p_span_over_sigma','f_log_pca_aspect','f_support_boundary','f_nearest_original_distance_over_radius','f_log_nearest_original_radius_over_frame_radius','f_log_nearest_original_axis_max_over_min','f_log_nearest_original_axis_middle_over_min','f_log1p_nearest_candidate_distance_over_radius','f_log1p_neighbor_median_distance_over_radius','f_neighbor_distance_cv','f_original_fraction_in_neighbors']
FRAME_FEATURES=['f_log1p_original_count','f_log1p_candidate_count','f_log1p_original_density_radius_cube','f_original_radius_cv','f_log_original_radius_q25_over_median','f_log_original_radius_q75_over_median','f_original_nearest_distance_radius_median','f_original_nearest_distance_radius_cv','f_log_noise_q25_over_median','f_log_noise_q75_over_median','f_core_snr_q25_asinh','f_core_snr_median_asinh','f_core_snr_q75_asinh','f_core_snr_q90_asinh','f_log_sigma_q25_over_frame_radius','f_log_sigma_median_over_frame_radius','f_log_sigma_q75_over_frame_radius','f_log1p_mean_persistent_scales','f_mean_support_boundary']
EDGE_FEATURES=['f_distance_over_mean_original_radius','f_distance_over_mean_sigma','f_absolute_z_fraction','f_absolute_log_sigma_ratio','f_absolute_core_snr_asinh_difference','f_absolute_prominence_snr_asinh_difference','f_absolute_log1p_support_difference','f_same_nearest_original','f_either_original','f_both_original','f_mutual_neighbor','f_distance_over_mean_local_spacing']
def save(path,fields,rows):
    with path.open('w',newline='') as h:
        w=csv.writer(h);w.writerow(fields)
        for row in rows:w.writerow([format(v,'.9g') if isinstance(v,(float,np.floating)) else v for v in row])
def fvalues(rows,key):return np.asarray([float(r[key]) for r in rows])
def cv(a):return float(np.std(a)/max(float(np.mean(a)),np.finfo(float).eps))

def make_features(base,cores,confidence,shape,ledger_z_scale=7):
    lc=np.array([[float(r[k]) for k in ('seed_x','seed_y','seed_z_raw')] for r in cores]);bc=np.array([[float(r[k]) for k in ('x','y','z')] for r in base])
    points=np.unique(np.concatenate((bc,lc)),axis=0);n=len(points);physical=points*[1,1,4];original_physical=bc*[1,1,4]
    baseline_lookup={tuple(x):i for i,x in enumerate(bc)};ledger_lookup={tuple(x):i for i,x in enumerate(lc)}
    bi=np.array([baseline_lookup.get(tuple(x),-1) for x in points]);li=np.array([ledger_lookup.get(tuple(x),-1) for x in points])
    bd,nearest_base=cKDTree(original_physical).query(physical,k=1,workers=1)
    ld,nearest_ledger=cKDTree(lc*[1,1,4]).query(physical,k=1,workers=1)
    sampled_ledger=np.where(li>=0,li,nearest_ledger);ld[li>=0]=0
    axes=np.sort(np.array([[float(r[k]) for k in ('majorRadius','bRadius','minorRadius')] for r in base]),axis=1)
    assert np.all(axes>0)
    br=np.cbrt(axes.prod(axis=1));fr=float(np.median(br));local_radius=br[nearest_base]
    sigma_all=fvalues(cores,'best_sigma_xy');noise_all=fvalues(cores,'local_noise_sigma');support_all=fvalues(cores,'support_voxels');persistence_all=fvalues(cores,'persistent_scale_count')
    assert np.all(sigma_all>0)&np.all(noise_all>0)
    sigma=sigma_all[sampled_ledger];noise=noise_all[sampled_ledger];support=support_all[sampled_ledger]
    core_snr_all=fvalues(confidence,'core_mean_snr_with_exported_noise');seed_snr_all=fvalues(confidence,'seed_intensity_snr_with_exported_noise');core_snr=core_snr_all[sampled_ledger];seed_snr=seed_snr_all[sampled_ledger]
    prominence=fvalues(cores,'dog_prominence')[sampled_ledger]/noise
    k=min(n-1,int(math.ceil(math.log2(n+1))))
    nd,ni=cKDTree(physical).query(physical,k=k+1,workers=1);nd=nd[:,1:];ni=ni[:,1:]
    neighbor_median=np.median(nd,axis=1)
    x=np.column_stack([(bi>=0).astype(float),(li>=0).astype(float),ld/sigma,np.log(sigma/fr),np.arcsinh(fvalues(cores,'dog_response')[sampled_ledger]/noise),np.arcsinh(prominence),np.arcsinh(core_snr),np.arcsinh(seed_snr),core_snr/(1+np.abs(seed_snr)),np.arcsinh(fvalues(cores,'local_background')[sampled_ledger]/noise),np.log(noise/np.median(noise_all)),np.log1p(persistence_all[sampled_ledger]),np.log1p(support*ledger_z_scale/(4*np.pi/3*sigma**3)),np.log1p(fvalues(cores,'support_physical_span')[sampled_ledger]/sigma),np.log(np.maximum(fvalues(cores,'pca_aspect')[sampled_ledger],np.finfo(float).eps)),fvalues(cores,'support_touches_boundary')[sampled_ledger],bd/local_radius,np.log(local_radius/fr),np.log(axes[nearest_base,2]/axes[nearest_base,0]),np.log(axes[nearest_base,1]/axes[nearest_base,0]),np.log1p(nd[:,0]/local_radius),np.log1p(neighbor_median/local_radius),nd.std(axis=1)/nd.mean(axis=1),(bi[ni]>=0).mean(axis=1)])
    assert x.shape==(n,len(FEATURES)) and np.isfinite(x).all(),"raw_frame"
    od,_=cKDTree(original_physical).query(original_physical,k=2,workers=1);on=od[:,1]/br
    context=[math.log1p(len(base)),math.log1p(n),math.log1p(len(base)*fr**3/(np.prod(shape)*4)),cv(br),math.log(np.quantile(br,.25)/fr),math.log(np.quantile(br,.75)/fr),float(np.median(on)),cv(on),math.log(np.quantile(noise_all,.25)/np.median(noise_all)),math.log(np.quantile(noise_all,.75)/np.median(noise_all)),*[float(np.arcsinh(np.quantile(core_snr_all,q))) for q in (.25,.5,.75,.9)],*[math.log(np.quantile(sigma_all,q)/fr) for q in (.25,.5,.75)],math.log1p(float(persistence_all.mean())),float(fvalues(cores,'support_touches_boundary').mean())]
    assert len(context)==len(FRAME_FEATURES) and np.isfinite(context).all()
    neighbors=[set(v.tolist()) for v in ni]
    edges=sorted({(min(i,int(j)),max(i,int(j))) for i in range(n) for j in ni[i]})
    values=[]
    for i,j in edges:
        dist=float(np.linalg.norm(physical[i]-physical[j]))
        values.append([dist/((local_radius[i]+local_radius[j])/2),dist/((sigma[i]+sigma[j])/2),abs(physical[i,2]-physical[j,2])/dist,abs(math.log(sigma[i]/sigma[j])),abs(math.asinh(core_snr[i])-math.asinh(core_snr[j])),abs(math.asinh(prominence[i])-math.asinh(prominence[j])),abs(math.log1p(support[i])-math.log1p(support[j])),int(nearest_base[i]==nearest_base[j]),int(bi[i]>=0 or bi[j]>=0),int(bi[i]>=0 and bi[j]>=0),int(j in neighbors[i] and i in neighbors[j]),dist/((neighbor_median[i]+neighbor_median[j])/2)])
    return points,bi,li,x,np.asarray(context),np.asarray(edges,dtype=int),np.asarray(values),k
