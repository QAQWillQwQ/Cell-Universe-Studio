"""GT-denied all-frame graph/tube extraction. No annotation imports or reads."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,gc,json,math,time
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from common import HERE,LEARN,sha,read_csv,write_csv,dump,install_gt_guard,physical_points,check_stop
from profile_features import profiles,PROFILE_NAMES

EXTRA_NODE_NAMES=['f_min_baseline_ellipsoid_radius','f_nearest_baseline_ellipsoid_radius','f_baseline_gaussian_density']
EDGE_NAMES=['f_distance_over_radius','f_distance_over_sigma','f_z_fraction','f_sigma_log_difference','f_core_snr_difference','f_prominence_difference','f_support_log_difference','f_same_nearest_original','f_either_original','f_both_original','f_mutual_candidate_neighbor','f_distance_over_local_spacing']

def values(rows,key):return np.array([float(r[key]) for r in rows],np.float64)

def frame_inputs(frame,manifest,volume):
    candidates=read_csv(frame['candidate_csv']);cores=read_csv(frame['source_cores']);confidence=read_csv(frame['source_confidence']);base=read_csv(frame['source_original'])
    assert [r['entry_id'] for r in cores]==[r['entry_id'] for r in confidence]
    raw=np.array([[float(r[k]) for k in ('x','y','z')] for r in candidates]);points=physical_points(raw);n=len(points)
    bp=physical_points([[float(r[k]) for k in ('x','y','z')] for r in base]);lp=physical_points([[float(r[k]) for k in ('seed_x','seed_y','seed_z_raw')] for r in cores])
    original=np.array([float(r['f_is_original'])==1 for r in candidates]);ids=np.array([int(r['candidate_id']) for r in candidates],np.int64)
    _,nb=cKDTree(bp).query(points,workers=1);_,nl=cKDTree(lp).query(points,workers=1)
    radii=np.array([[float(r[k]) for k in ('majorRadius','bRadius','minorRadius')] for r in base]);br=np.cbrt(radii.prod(1));assert (radii>0).all()
    rho=[]
    for i,b in enumerate(base):
        rotation=Rotation.from_euler('xyz',[float(b.get(k) or 0) for k in ('theta_x','theta_y','theta_z')]).as_matrix()
        rho.append(np.linalg.norm(((points-bp[i])@rotation)/radii[i],axis=1))
    rho=np.stack(rho,axis=1)
    old_node=np.array([[float(r[k]) for k in manifest['candidate_features']] for r in candidates])
    node=np.column_stack([old_node,rho.min(1),rho[np.arange(n),nb],np.exp(-rho*rho/2).sum(1)]).astype(np.float32)
    sigma=values(cores,'best_sigma_xy')[nl];noise=values(confidence,'local_noise_sigma_exported')[nl];background=values(confidence,'local_background_exported')[nl]
    support=values(cores,'support_voxels')[nl];core_snr=values(confidence,'core_mean_snr_with_exported_noise')[nl];prominence=values(cores,'dog_prominence')[nl]/values(cores,'local_noise_sigma')[nl]
    k=min(n-1,int(math.ceil(math.log2(n+1))));nd,ni=cKDTree(points).query(points,k=k+1,workers=1);nd=nd[:,1:];ni=ni[:,1:];spacing=np.median(nd,axis=1);neighbors=[set(v.tolist()) for v in ni]
    edges={(min(i,int(j)),max(i,int(j))) for i in range(n) for j in ni[i]}
    # Each node has explicit local baseline context, even if baseline is not among raw-peak kNN.
    bk=min(len(base),int(math.ceil(math.log2(len(base)+1))))
    _,nearbase=cKDTree(bp).query(points,k=bk,workers=1);nearbase=np.asarray(nearbase).reshape(n,bk)
    # Source candidate CSV intentionally serializes floats with .9g. Use its
    # explicit provenance rather than exact equality against full-precision CSV.
    original_rows=np.array([int(r['original_row_1based']) for r in candidates],np.int64)
    provenance={int(row):i for i,row in enumerate(original_rows) if row>0}
    assert set(provenance)==set(range(1,len(base)+1))
    base_local=np.array([provenance[i+1] for i in range(len(base))],np.int64)
    for i,local in enumerate(base_local):
        serialized=np.array([float(format(float(base[i][k]),'.9g')) for k in ('x','y','z')])
        assert np.array_equal(raw[local],serialized),'Original candidate differs beyond declared CSV serialization'
    assert original[base_local].all()
    for i in range(n):
        for j in base_local[nearbase[i]]:
            if i!=j:edges.add((min(i,int(j)),max(i,int(j))))
    ep=np.array(sorted(edges),np.int64);a,b=ep.T;dist=np.linalg.norm(points[a]-points[b],axis=1);local_radius=br[nb]
    mutual=np.array([j in neighbors[i] and i in neighbors[j] for i,j in ep])
    edge=np.column_stack([dist/((local_radius[a]+local_radius[b])/2),dist/((sigma[a]+sigma[b])/2),abs(points[a,2]-points[b,2])/dist,
        abs(np.log(sigma[a]/sigma[b])),abs(np.arcsinh(core_snr[a])-np.arcsinh(core_snr[b])),abs(np.arcsinh(prominence[a])-np.arcsinh(prominence[b])),
        abs(np.log1p(support[a])-np.log1p(support[b])),nb[a]==nb[b],original[a]|original[b],original[a]&original[b],mutual,dist/((spacing[a]+spacing[b])/2)])
    profile=[]
    for start in range(0,len(ep),128):
        check_stop()
        if (start//128)%16==0:dump(Path(frame['candidate_csv']).parent/'feature_activity.json',dict(tag=frame['key'],completed_edges=start,total_edges=len(ep),updated_unix=time.time()))
        ai=a[start:start+128];bi=b[start:start+128]
        profile.append(profiles(volume,points[ai],points[bi],np.sqrt(local_radius[ai]*local_radius[bi]),(background[ai]+background[bi])/2,np.sqrt(noise[ai]*noise[bi])))
    edge=np.column_stack([edge,np.concatenate(profile)]).astype(np.float32)
    assert np.isfinite(node).all() and np.isfinite(edge).all()
    return dict(node=node,edge=edge,endpoints=ep,ids=ids,raw=raw,original=original,original_rows=original_rows,base_local=base_local)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default=str(HERE/'inputs_v1'));args=ap.parse_args()
    started=time.monotonic();cv2.setNumThreads(1);blocked,reads=install_gt_guard()
    source=LEARN/'inference_manifest.json';m=json.loads(source.read_text());assert m['target_fields_present'] is False and m['gt_annotations_present'] is False
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);node_names=m['candidate_features']+EXTRA_NODE_NAMES;edge_names=EDGE_NAMES+PROFILE_NAMES
    declaration=dict(status='predeclared',source_input_manifest_sha256=sha(source),schema='residual_image_inputs_v1',
        feature_names=dict(node=node_names,edge=edge_names,frame=m['frame_features']),
        profile='41 axial samples t[-.5,1.5],4 rings r/R=0,.25,.5,1,16 angular samples. Mean asinhSNR, asinh q10/q90; first9 orthonormal DCT coefficients with absolute odd coefficients, plus9 symmetric extrema/endpoint/boundary summaries per ring. These grids and truncation are numerical resolution, no biological thresholds. Raw maximin paths are not computed.',
        normalization='Mean endpoint nearest-ledger background; geometric mean endpoint noise. Tube R is geometric mean nearest baseline equivalent physical radii. All CSV z converted to physical z*4 for geometry and divided by4 for raw voxel sampling.',
        graph='Union of kNN candidates k=ceil(log2(N+1)) and per-candidate k nearest baseline centers k=ceil(log2(B+1)); no biological radius cutoff, no target-conditioned graph.',
        feature_builder_sha256=sha(Path(__file__)),profile_script_sha256=sha(HERE/'profile_features.py'),no_gt_input=True)
    declaration_path=out/'declaration.json'
    if declaration_path.exists():assert json.loads(declaration_path.read_text())==declaration
    else:dump(declaration_path,declaration)
    frames=[]
    for f in m['frames']:
        check_stop()
        dst=out/f['key'];dst.mkdir(exist_ok=True);completion=dst/'completion.json'
        if completion.exists():
            entry=json.loads(completion.read_text());assert entry['declaration_sha256']==sha(declaration_path)
            assert sha(entry['node_csv'])==entry['node_sha256'] and sha(entry['edge_csv'])==entry['edge_sha256'];frames.append(entry);continue
        es=time.monotonic()
        for k in ('candidate_csv','source_original','source_cores','source_confidence'):
            assert sha(f[k])==f[k+'_sha256']
        assert sha(f['raw'])==f['raw_sha256'];ok,slices=cv2.imreadmulti(f['raw'],flags=cv2.IMREAD_UNCHANGED);assert ok
        volume=np.stack(slices);del slices;d=frame_inputs(f,m,volume);del volume;gc.collect()
        node_path=dst/'nodes.csv.gz';edge_path=dst/'edge_inputs.csv.gz'
        write_csv(node_path,['candidate_id','x','y','z','is_original','original_row_1based']+node_names,
            ([int(d['ids'][i]),*d['raw'][i],int(d['original'][i]),int(d['original_rows'][i]),*d['node'][i]] for i in range(len(d['node']))))
        write_csv(edge_path,['left','right']+edge_names,([int(ep[0]),int(ep[1]),*feat] for ep,feat in zip(d['endpoints'],d['edge'])))
        entry=dict(key=f['key'],frame_index=f['frame_index'],node_csv=str(node_path),node_sha256=sha(node_path),edge_csv=str(edge_path),edge_sha256=sha(edge_path),
            node_feature_names=node_names,edge_feature_names=edge_names,frame_features=[f['context_features'][k] for k in m['frame_features']],
            candidates=len(d['node']),edges=len(d['edge']),raw=f['raw'],raw_sha256=f['raw_sha256'],source_original=f['source_original'],source_original_sha256=f['source_original_sha256'],
            source_candidate_csv=f['candidate_csv'],source_candidate_csv_sha256=f['candidate_csv_sha256'],declaration_sha256=sha(declaration_path),elapsed_seconds=time.monotonic()-es)
        dump(completion,entry);frames.append(entry)
        dump(out/'progress.json',dict(completed_frames=len(frames),expected_frames=len(m['frames']),last_key=f['key'],elapsed_seconds=time.monotonic()-started))
        print(f['key'],'candidates',entry['candidates'],'edges',entry['edges'],'seconds',round(entry['elapsed_seconds'],2),flush=True)
    assert not blocked
    dump(out/'manifest.json',dict(status='completed',schema='residual_image_inputs_v1',frames=frames,
        node_dim=len(node_names),edge_dim=len(edge_names),frame_dim=len(m['frame_features']),feature_names=declaration['feature_names'],
        input_manifest_sha256=sha(source),declaration_sha256=sha(declaration_path),gt_annotation_reads=0,gt_paths_blocked=blocked,guarded_reads=len(reads),elapsed_seconds=time.monotonic()-started))
    print('Input extraction complete',len(frames),'frames',flush=True)

if __name__=='__main__':main()
