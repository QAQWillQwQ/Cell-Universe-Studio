"""Post-inference evaluation of all 20 newly added GT frame keys.
Uses sealed native outputs only; GT is never passed to the detector. Keeps the
original 12-frame evidence files unchanged and writes under new_gt_remaining.
"""
from pathlib import Path
import argparse,ast,csv,json,hashlib,math,re
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--study-root',type=Path,required=True)
args=parser.parse_args();OUT=args.study_root.resolve();NEW=OUT/'new_gt_remaining'
# Reuse the exact already-reviewed metric functions, without executing its CLI.
metric_source=ROOT/'C++/scripts/evaluate_g2_recall.py'
module=ast.parse(metric_source.read_text());exec(compile(ast.Module(body=[n for n in module.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),str(metric_source),'exec'))
inventory=json.loads((OUT.parent/'gt_inventory/primary_resolved.json').read_text());bykey={f['key']:f for f in inventory['frames']}
S=np.diag([1,1,4.]);reports=[]
index=NEW/'prediction_index.json'
if not index.exists():index=NEW/'prediction_index.partial.json'
for run in json.loads(index.read_text()):
 assert not run['gt_read'] and not run['cache_reused'] and run['returncode']==0
 predpath=Path(run['prediction_csv']);assert sha(predpath)==run['prediction_sha256']
 entry=bykey[run['key']];assert not entry['in_G2_training_frame_keys'];assert sha(Path(entry['path']))==entry['source_sha256']
 gts=[]
 for a in entry['annotations']:
  if a['is_trash']:continue
  gts.append(dict(row_1based=a['source_row'],frame=a['frame'],node_id=a['original_row'].get('nodeId') or a['original_row']['name'],center_xy4z=(S@np.array(a['xyz_raw'])).tolist(),shape_tensor_xy4z=(S@np.array(a['shape_tensor_raw'])@S).tolist(),explicit_unknown=a['explicit_unknown']))
 known=[g for g in gts if not g['explicit_unknown']];unknown=[g for g in gts if g['explicit_unknown']];pred=list(csv.DictReader(predpath.open()));modes={}
 for mode in ['gt_ellipsoid','fixed18','neighbor']:
  res=evaluate(pred,known,mode);ignored=[]
  for p in res['extra_predictions']:
   center=np.array([float(pred[p['index']][a]) for a in 'xyz'])*[1,1,4]
   if any((center-u['center_xy4z'])@np.linalg.inv(u['shape_tensor_xy4z'])@(center-u['center_xy4z'])<=1+1e-7 for u in unknown):ignored.append(p)
  res['extra_after_unknown_ignore']=res['extra']-len(ignored);res['ignored_unknown']=ignored;modes[mode]=res
 log=(predpath.parent/'console.log').read_text();profileline=next((l for l in log.splitlines() if '[CellLumen Standalone Runtime Profile Selector]' in l),'')
 workdirs=list(predpath.parent.glob('neural_controller/*'));ml={'applied':False,'status':'no_worker','forward_calls':0};base=None;resp=None;work=None
 if workdirs:
  assert len(workdirs)==1;work=workdirs[0];resp=json.loads((work/'response.json').read_text());ml.update(status=resp['status'],response=str(work/'response.json'),reason=resp.get('reason'),forward_calls=resp.get('model_forward_calls',0))
  workerpath=work/'worker_report.json'
  if workerpath.exists():
   worker=json.loads(workerpath.read_text());assert worker['gt_reads']==0;ml.update(applied=True,forward_calls=worker['model_forward_calls'],gt_reads=0,worker_report=str(workerpath));assert resp['physical_z_scale']==4
  if (work/'domain_decision.json').exists():ml['domain_decision']=json.loads((work/'domain_decision.json').read_text())
  if (work/'baseline.csv').exists():base=list(csv.DictReader((work/'baseline.csv').open()))
 # Native fallback output uses the same documented scale4 geometry; no guessed viewer calibration.
 assert 'output_z_scale=4' in log or ml['applied']
 miss=[];baseline_modes=None
 if base:
  baseline_modes={m:evaluate(base,known,m) for m in modes};bc=np.array([[float(b[a]) for a in 'xyz'] for b in base])*[1,1,4]
  for item in modes['neighbor']['unmatched_gt']:
   gt=next(g for g in known if g['row_1based']==item['row_1based']);dist=np.linalg.norm(bc-gt['center_xy4z'],axis=1);pair=next((p for p in baseline_modes['neighbor']['pairs'] if p['gt_row_1based']==gt['row_1based']),None);assigned=pair['pred_index']+1 if pair else None
   rejected=[x for x in resp.get('rejected_originals',[]) if x['original_row']==assigned] if assigned else [];groups=[x for x in resp.get('rows',[]) if assigned in x['original_rows']] if assigned else []
   reason='ML rejected baseline candidate' if rejected else 'ML merged or moved baseline match' if groups else 'Baseline missing one-to-one match' if ml['applied'] else 'ML abstained; native baseline output'
   miss.append(dict(gt=gt,attribution=reason,baseline_one_to_one_row=assigned,rejection=rejected,retained=groups,nearest_baseline=[dict(row=int(i)+1,name=base[i]['name'],distance=float(dist[i]),center_xy4z=bc[i].tolist()) for i in np.argsort(dist)[:3]]))
 else:
  miss=[dict(gt=next(g for g in known if g['row_1based']==x['row_1based']),attribution='Native route; no ML worker') for x in modes['neighbor']['unmatched_gt']]
 reports.append(dict(key=run['key'],pos=run['pos'],frame=run['frame'],variant=run['variant'],raw=run['raw'],raw_sha256=run['raw_sha256'],prediction_csv=str(predpath),prediction_sha256=run['prediction_sha256'],gt_path=entry['path'],gt_sha256=entry['source_sha256'],gt_source_notes=sorted({a['original_row'].get('notes','') for a in entry['annotations']}),training_frame_overlap=False,excluded_unknown=len(unknown),baseline_count=len(base) if base is not None else None,final_count=len(pred),profile_log=profileline,ml=ml,modes=modes,baseline_modes=baseline_modes,misses=miss,fresh_run=True))
existing=json.loads((OUT/'evaluation.json').read_text())['frames'];priornew=[dict(f,key=f"pos1_f{f['frame']:03}",pos=1,fresh_run=False,evidence_reused_from=str(OUT/'evaluation.json')) for f in existing if not f['training_frame_overlap']]
# Primary matches GT source notes: CleanData for Pos1, full SPIMA for Pos6/7.
scopes={}
for label,variant in [('gt_source_primary','clean'),('full_pos1_comparison','full')]:
 ff=[f for f in reports+priornew if (f['pos']==1 and f['variant']==variant) or f['pos']!=1];keys=[f['key'] for f in ff];assert len(set(keys))==len(keys)
 scopes[label]=dict(frame_count=len(ff),frame_keys=sorted(keys),complete20=len(ff)==20,totals={m:{k:sum(f['modes'][m][k] for f in ff) for k in ['gt_count','pred_count','matched','missing','extra','extra_after_unknown_ignore']} for m in ['gt_ellipsoid','fixed18','neighbor']},frames=sorted(ff,key=lambda f:f['key']))
report=dict(new_fresh_run_count=len(reports),expected_fresh_run_count=13,unique_new_frame_count=len({f['key'] for f in reports}),prior_9_frame_results_reused=True,gt_only_after_inference=True,production_changed=False,user_gt_changed=False,metric_source=str(metric_source),metric_source_sha256=sha(metric_source),baseline_geometry_warning='Only baseline center matching is interpreted; native baseline radii have internal scale7.',frames=reports,all20_scopes=scopes)
(NEW/'evaluation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
for f in sorted(reports,key=lambda f:(f['key'],f['variant'])):print(f['key'],f['variant'],f['ml']['status'],f['baseline_count'],f['final_count'],[(m,f['modes'][m]['matched'],f['modes'][m]['missing'],f['modes'][m]['extra_after_unknown_ignore']) for m in ['gt_ellipsoid','fixed18','neighbor']],flush=True)
print('totals',json.dumps({s:{k:v[k] for k in ['frame_count','complete20','totals']} for s,v in scopes.items()}),flush=True)
