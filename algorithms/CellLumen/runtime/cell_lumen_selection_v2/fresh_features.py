"""Fresh raw-image candidate features shared with the released pipeline.

No model, annotation or saved feature inputs. This retains the released feature
formulas and units; callers must validate package hashes and install IO guards.
"""
import os, sys, csv, math, subprocess, time
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
# Legacy feature modules use sibling imports. Resolve them from the explicit
# adjacent runtime directory, then restore the caller's import search path.
_shared = Path(__file__).resolve().parent.parent / 'cell_lumen_neural_stage'
sys.path.insert(0, str(_shared))
try:
 from candidate_features import FEATURES, FRAME_FEATURES, EDGE_FEATURES, make_features, save
 from build_inputs import frame_inputs, EXTRA_NODE_NAMES, EDGE_NAMES
 from profile_features import PROFILE_NAMES
 from common import write_csv, sha, dump, read_csv as rows
 from ledger_input import read_ledger_entries
finally:
 sys.path.pop(0)

@lru_cache(None)
def offsets(sigma,zscale):
 radius=max(.75,sigma);xy=max(1,math.ceil(radius));zr=max(0,math.floor(radius/zscale))
 return np.array([(z,y,x) for z in range(-zr,zr+1) for y in range(-xy,xy+1) for x in range(-xy,xy+1) if x*x+y*y+(z*zscale)**2<=radius*radius],dtype=int)

def extract(raw, baseline, ledger_engine, out, raw_sha256, baseline_sha256):
 raw, baseline, ledger_engine, out = map(Path, (raw, baseline, ledger_engine, out))
 if sha(raw) != raw_sha256 or sha(baseline) != baseline_sha256:
  raise ValueError('Raw image or baseline hash mismatch')
 request = dict(raw_sha256=raw_sha256)
 cv2.setNumThreads(1)
 ledger_dir=out/'ledger';ledger_dir.mkdir();argv=[str(ledger_engine),str(raw),str(baseline),'7',str(ledger_dir/'ledger_summary.csv'),'raw_frame']
 t=time.monotonic()
 r=subprocess.run(argv,capture_output=True,text=True,env=os.environ.copy(),timeout=600)
 dump(out/'ledger_console.json',dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
 assert r.returncode==0;ledger_seconds=time.monotonic()-t
 ledger_entries_path,cores=read_ledger_entries(argv[4])
 base=rows(baseline);assert len(base)>=2
 ok,slices=cv2.imreadmulti(str(raw),flags=cv2.IMREAD_UNCHANGED);assert ok;volume=np.stack(slices);del slices;candidate_volume=volume.astype(np.float32);shape=np.array(volume.shape);confidence=[]
 for i,row in enumerate(cores):
  row['entry_id']=str(i);row['seed_id']=f"{request['raw_sha256']}:{row['seed_x']}:{row['seed_y']}:{row['seed_z_raw']}";seed=np.array([int(row[k]) for k in ('seed_z_raw','seed_y','seed_x')]);p=offsets(float(row['best_sigma_xy']),7)+seed;p=p[np.all((p>=0)&(p<shape),axis=1)]
  mean=float(candidate_volume[tuple(p.T)].astype(float).mean());peak=float(candidate_volume[tuple(seed)]);bg=float(row['local_background']);noise=float(row['local_noise_sigma']);assert noise>0
  confidence.append(dict(entry_id=i,core_id=row['seed_id'],seed_intensity=peak,raw_core_mean=mean,raw_core_voxels=len(p),local_background_exported=bg,local_noise_sigma_exported=noise,core_mean_snr_with_exported_noise=(mean-bg)/noise,seed_intensity_snr_with_exported_noise=(peak-bg)/noise))
 del candidate_volume
 fresh=out/'fresh_candidates';fresh.mkdir();corepath=fresh/'cores.csv';confpath=fresh/'consistent_confidence.csv'
 for p,rr in [(corepath,cores),(confpath,confidence)]:
  with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 points,bi,li,x,context,ep,edges,k=make_features(base,cores,confidence,shape.tolist());n=len(points);candidatepath=fresh/'candidates.csv';edgepath=fresh/'edge_inputs.csv'
 save(candidatepath,['candidate_id','frame_index','local_index','x','y','z','ledger_row_1based','original_row_1based']+FEATURES,([i,0,i,*points[i],int(li[i]+1) if li[i]>=0 else -1,int(bi[i]+1) if bi[i]>=0 else -1,*x[i]] for i in range(n)))
 save(edgepath,['edge_id','frame_index','left_candidate_id','right_candidate_id']+EDGE_FEATURES,([i,0,*ep[i],*edges[i]] for i in range(len(edges))))
 context_values=dict(zip(FRAME_FEATURES,context.tolist()));dump(fresh/'frame_features.json',context_values)
 frame=dict(key='raw_frame',frame_index=0,candidate_csv=str(candidatepath),source_cores=str(corepath),source_confidence=str(confpath),source_original=str(baseline),raw=str(raw),context_features=context_values)
 image_manifest=dict(candidate_features=FEATURES,frame_features=FRAME_FEATURES,frames=[frame],gt_annotations_present=False,target_fields_present=False)
 dump(fresh/'inference_manifest.json',image_manifest);t=time.monotonic();data=frame_inputs(frame,image_manifest,volume);del volume;feature_seconds=time.monotonic()-t
 dest=out/'inputs/raw_frame';dest.mkdir(parents=True);node_names=FEATURES+EXTRA_NODE_NAMES;edge_names=EDGE_NAMES+PROFILE_NAMES;assert (len(node_names),len(edge_names),len(FRAME_FEATURES))==(27,156,19)
 nodefile=dest/'nodes.csv.gz';edgefile=dest/'edge_inputs.csv.gz'
 write_csv(nodefile,['candidate_id','x','y','z','is_original','original_row_1based']+node_names,([int(data['ids'][i]),*data['raw'][i],int(data['original'][i]),int(data['original_rows'][i]),*data['node'][i]] for i in range(len(data['node']))))
 write_csv(edgefile,['left','right']+edge_names,([int(e[0]),int(e[1]),*v] for e,v in zip(data['endpoints'],data['edge'])))
 entry=dict(key='raw_frame',frame_index=0,node_csv=str(nodefile),node_sha256=sha(nodefile),edge_csv=str(edgefile),edge_sha256=sha(edgefile),node_feature_names=node_names,edge_feature_names=edge_names,frame_features=[context_values[k] for k in FRAME_FEATURES],candidates=len(data['node']),edges=len(data['edge']),raw=str(raw),raw_sha256=sha(raw),source_original=str(baseline),source_original_sha256=sha(baseline),source_candidate_csv=str(candidatepath),source_candidate_csv_sha256=sha(candidatepath))
 dump(dest/'completion.json',entry);inputs_manifest=dict(status='completed',frames=[entry],feature_names=dict(node=node_names,edge=edge_names,frame=FRAME_FEATURES),node_dim=27,edge_dim=156,frame_dim=19,gt_annotation_reads=0,old_manifest_input=False);dump(out/'inputs/manifest.json',inputs_manifest)
 if sha(raw) != raw_sha256 or sha(baseline) != baseline_sha256:
  raise ValueError('Raw image or baseline changed during extraction')
 return inputs_manifest, dict(ledger_seconds=ledger_seconds, profile_feature_seconds=feature_seconds, raw_shape=shape.tolist())
