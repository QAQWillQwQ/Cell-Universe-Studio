"""Build fresh raw graph features and infer one pinned residual checkpoint."""
import os,sys
if not __debug__:raise RuntimeError('Native neural worker requires Python assertions enabled')
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENCV_FOR_THREADS_NUM'):os.environ[k]='1'
from pathlib import Path
import argparse,codecs,csv,io,json,math,subprocess,time
from functools import lru_cache
import cv2,numpy as np,torch
from scipy.spatial import cKDTree
from audit import HERE,sha,dump,rows,guard
from candidate_features import FEATURES,FRAME_FEATURES,EDGE_FEATURES,make_features,save
from build_inputs import frame_inputs,EXTRA_NODE_NAMES,EDGE_NAMES
from profile_features import PROFILE_NAMES
from common import write_csv,load_inputs,normalize,physical_points
from model import ResidualModel
from decode import groups_from_graph,representatives
codecs.lookup('utf-8-sig')
@lru_cache(None)
def offsets(sigma,zscale):
 radius=max(.75,sigma);xy=max(1,math.ceil(radius));zr=max(0,math.floor(radius/zscale))
 return np.array([(z,y,x) for z in range(-zr,zr+1) for y in range(-xy,xy+1) for x in range(-xy,xy+1) if x*x+y*y+(z*zscale)**2<=radius*radius],dtype=int)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output).resolve();request=json.loads((out/'request.json').read_text());cp=Path(request['components']);pinmanifest=json.loads(cp.read_text());pins=pinmanifest['components'];path=lambda k:Path(pins[k]['path']);raw=Path(request['raw']);baseline=Path(request['baseline']);assert baseline.is_relative_to(out)
 opened,denied,probes=guard([raw,cp,*HERE.glob('*.py'),*[path(k) for k in pins]],out);started=time.monotonic();cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 assert sha(raw)==request['raw_sha256'] and sha(baseline)==request['baseline_sha256']
 marker=json.loads(path('endpoint_marker').read_text());assert marker['epoch']==pinmanifest['epoch'] and marker['checkpoint_sha256']==pins['checkpoint']['sha256']
 for k in pins:assert sha(path(k))==pins[k]['sha256'],k
 ledger_dir=out/'ledger';ledger_dir.mkdir();argv=[str(path('ledger_engine')),str(raw),str(baseline),'7',str(ledger_dir/'ledger_summary.csv'),'raw_frame']
 t=time.monotonic()
 r=subprocess.run(argv,capture_output=True,text=True,env=os.environ.copy(),timeout=600)
 dump(out/'ledger_console.json',dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
 assert r.returncode==0;ledger_seconds=time.monotonic()-t
 from ledger_input import read_ledger_entries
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
 from domain_preflight import preflight
 domain_decision=preflight(pins,entry['frame_features'],FRAME_FEATURES,HERE/'model.py')
 dump(out/'training_domain_decision.json',domain_decision)
 if not domain_decision['controller_allowed']:
  assert not denied and sha(raw)==request['raw_sha256'] and sha(baseline)==request['baseline_sha256']
  dump(out/'worker_report.json',dict(status='abstained',training_domain_decision=domain_decision,model_forward_calls=0,baseline_preserved=True,gt_reads=0,fresh_features=True,python_read_paths=sorted(set(opened)),unexpected_read_denials=denied,elapsed_seconds=time.monotonic()-started))
  print('training support abstention',domain_decision['reason'],flush=True)
  return
 saved=torch.load(path('checkpoint'),map_location='cpu',weights_only=True);assert saved['epoch']==pinmanifest['epoch'];design=saved['design'];norm=json.loads(path('normalizer').read_text())
 assert sha(HERE/'model.py')==design['model_sha256'];assert design['feature_names']==inputs_manifest['feature_names'];assert design['dimensions']=={'node':27,'edge':156,'frame':19}
 from view_binding import validate_checkpoint_design
 binding=json.loads(path('domain_bindings').read_text());protocol=json.loads(path('checkpoint_protocol').read_text())
 validate_checkpoint_design(design,protocol,norm,binding,inputs_manifest['feature_names'])
 # Training-manifest SHA is metadata consistency only: its path is never opened.
 model=ResidualModel(**{k+'_dim':v for k,v in design['dimensions'].items()},width=design['width'],rounds=design['rounds']);model.load_state_dict(saved['state_dict']);model.eval();d=normalize(load_inputs(entry),norm)
 with torch.no_grad():pred={k:v.numpy() for k,v in model(torch.from_numpy(d['node_features']),torch.from_numpy(d['frame_features']),torch.from_numpy(d['edge_features']),torch.from_numpy(d['edge_endpoints'])).items()}
 groups,stats=groups_from_graph(pred['foreground'],pred['residual'],pred['affinity'],d['edge_endpoints']);chosen=representatives(groups,pred['quality'],d['candidate_ids'])
 basebytes=baseline.read_bytes();fields=list(base[0]);basepoints=np.array([[float(r[k]) for k in ('x','y','z')] for r in base]);_,nearest=cKDTree(physical_points(basepoints)).query(physical_points(d['points']),workers=1);centers={tuple(p) for p in basepoints};appended=[];details=[];skipped=[]
 for group,local in zip(groups,chosen):
  point=tuple(d['points'][local]);cid=int(d['candidate_ids'][local]);name=f'{raw.stem}_residual_candidate_{cid:07d}';source_row=int(d['original_row_1based'][local])
  if source_row>0:
   exact=tuple(float(base[source_row-1][key]) for key in ('x','y','z'));assert point==tuple(float(format(v,'.9g')) for v in exact);point=exact
  if point in centers:skipped.append(dict(candidate_id=cid,reason='exact_existing_center'));continue
  centers.add(point);row=dict(base[int(nearest[local])]);row.update(file=raw.name,name=name,x=point[0],y=point[1],z=point[2]);appended.append(row)
  details.append(dict(name=name,representative_candidate_id=cid,members=[int(d['candidate_ids'][i]) for i in group],representative_foreground_logit=float(pred['foreground'][local]),representative_residual_logit=float(pred['residual'][local]),representative_quality=float(pred['quality'][local]),has_original_member=bool(np.any(d['is_original'][group])),borrowed_geometry_baseline_row=int(nearest[local])+1))
 buffer=io.StringIO(newline='');csv.DictWriter(buffer,fieldnames=fields,lineterminator='\n').writerows(appended);final=out/'final/initial.csv';final.write_bytes(basebytes+buffer.getvalue().encode());assert final.read_bytes().startswith(basebytes) and rows(final)[:len(base)]==base
 assert len({r['name'] for r in rows(final)})==len(rows(final))
 write_csv(out/'node_scores.csv.gz',['candidate_id','foreground','residual','quality'],zip(d['candidate_ids'],pred['foreground'],pred['residual'],pred['quality']))
 write_csv(out/'edge_scores.csv.gz',['left','right','affinity','ownership'],([int(e[0]),int(e[1]),float(a),float(o)] for e,a,o in zip(d['edge_endpoints'],pred['affinity'],pred['ownership'])))
 dump(out/'decode.json',dict(groups=details,skipped=skipped,**stats,gt_used=False,candidate_ids='frame-local sorted0..N-1',name_schema='raw stem + residual_candidate_ + local representative ID',geometry='same existing candidate center and nearest original ellipsoid as frozen decoder',baseline_exact_byte_prefix=True))
 assert not denied
 for key in pins:assert sha(path(key))==pins[key]['sha256']
 dump(out/'worker_report.json',dict(status='completed',training_domain_decision=domain_decision,model_forward_calls=1,epoch=saved['epoch'],checkpoint_sha256=sha(path('checkpoint')),normalizer_sha256=sha(path('normalizer')),input_manifest_sha256=sha(out/'inputs/manifest.json'),raw_shape=shape.tolist(),candidates=n,edges=len(data['edge']),dimensions=design['dimensions'],appended=len(appended),baseline_preserved=True,gt_reads=0,old_feature_bank_reads=0,old_prediction_reads=0,old_neural_checkpoint_reads=0,python_read_paths=sorted(set(opened)),unexpected_read_denials=denied,guard_test_denials=probes,ledger_seconds=ledger_seconds,profile_feature_seconds=feature_seconds,elapsed_seconds=time.monotonic()-started,source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
 print('residual worker complete',n,'candidates',len(data['edge']),'edges',len(appended),'appends',flush=True)
if __name__=='__main__':main()
