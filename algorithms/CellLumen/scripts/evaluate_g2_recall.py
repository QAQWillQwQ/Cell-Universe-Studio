"""Post-inference GT comparison. Not imported by either prediction process."""
from pathlib import Path
import csv,json,hashlib,math,argparse
import numpy as np
from scipy.optimize import linear_sum_assignment
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--study-root',type=Path,required=True)
parser.add_argument('--inventory',type=Path)
args=parser.parse_args()
OUT=args.study_root.resolve()
inventory_path=args.inventory or OUT.parent/'gt_inventory/primary_resolved.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def rot(row):
    x,y,z=[float(row['theta_'+a]) for a in 'xyz'];cx,sx,cy,sy,cz,sz=math.cos(x),math.sin(x),math.cos(y),math.sin(y),math.cos(z),math.sin(z)
    return np.array([[cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],[sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],[-sy,cy*sx,cy*cx]])

def evaluate(pred,gts,mode):
    gc=np.array([r['center_xy4z'] for r in gts]);pc=np.array([[float(r['x']),float(r['y']),4*float(r['z'])] for r in pred])
    dist=np.linalg.norm(pc[:,None]-gc[None],axis=2)
    rho=np.column_stack([np.sqrt(np.einsum('ni,ij,nj->n',pc-g['center_xy4z'],np.linalg.inv(g['shape_tensor_xy4z']),pc-g['center_xy4z'])) for g in gts])
    nn=np.linalg.norm(gc[:,None]-gc[None],axis=2);np.fill_diagonal(nn,np.inf);gates=np.minimum(18,.45*nn.min(1))
    valid={'gt_ellipsoid':rho<=1+1e-7,'fixed18':dist<=18,'neighbor':dist<=gates[None]}[mode]
    pi,gi=linear_sum_assignment(np.where(valid,dist,1e6))
    pairs=[]
    for i,j in zip(pi,gi):
        if not valid[i,j]:continue
        p,g=pred[i],gts[j];pr=np.array([float(p[k]) for k in ['majorRadius','bRadius','minorRadius']]);R=rot(p);pt=R@np.diag(pr**2)@R.T;gtensor=np.array(g['shape_tensor_xy4z'])
        pairs.append(dict(pred_index=int(i),gt_row_1based=g['row_1based'],node_id=g['node_id'],pred_name=p['name'],distance=float(dist[i,j]),ellipsoid_rho=float(rho[i,j]),neighbor_gate=float(gates[j]),volume_ratio=float(np.sqrt(np.linalg.det(pt)/np.linalg.det(gtensor))),pred_center_xy4z=pc[i].tolist(),gt_center_xy4z=gc[j].tolist(),pred_shape_tensor_xy4z=pt.tolist(),gt_shape_tensor_xy4z=gtensor.tolist(),explicit_unknown=g['explicit_unknown']))
    matchedp={x['pred_index'] for x in pairs};matchedg={x['gt_row_1based'] for x in pairs}
    return dict(gt_count=len(gts),pred_count=len(pred),matched=len(pairs),missing=len(gts)-len(pairs),extra=len(pred)-len(pairs),pairs=pairs,unmatched_gt=[{'node_id':g['node_id'],'row_1based':g['row_1based']} for g in gts if g['row_1based'] not in matchedg],extra_predictions=[{'index':i,'name':p['name']} for i,p in enumerate(pred) if i not in matchedp],max_center_distance=max([p['distance'] for p in pairs],default=None),mean_center_distance=float(np.mean([p['distance'] for p in pairs])) if pairs else None)

inventory=json.loads(inventory_path.read_text())
byframe={x['frame']:x for x in inventory['frames'] if x['pos']==1}
S=np.diag([1,1,4.]);frames=[]
for variant,folder in [('full',OUT),('clean',OUT/'clean')]:
 ip=folder/'prediction_index.json'
 if not ip.exists():ip=folder/'prediction_index.partial.json'
 if not ip.exists():continue
 for run in json.loads(ip.read_text()):
  if run['frame'] not in byframe:continue
  assert not run['gt_read'] and not run['cache_reused'] and run['returncode']==0
  path=Path(run['prediction_csv']);assert sha(path)==run['prediction_sha256']
  entry=byframe[run['frame']];assert sha(Path(entry['path']))==entry['source_sha256']
  gts=[]
  for a in entry['annotations']:
   if a['is_trash']:continue
   gts.append(dict(row_1based=a['source_row'],frame=a['frame'],node_id=a['original_row'].get('nodeId') or a['original_row']['name'],center_xy4z=(S@np.array(a['xyz_raw'])).tolist(),shape_tensor_xy4z=(S@np.array(a['shape_tensor_raw'])@S).tolist(),explicit_unknown=a['explicit_unknown']))
  pred=list(csv.DictReader(path.open()));known=[g for g in gts if not g['explicit_unknown']];unknown=[g for g in gts if g['explicit_unknown']]
  modes={}
  for mode in ['gt_ellipsoid','fixed18','neighbor']:
   res=evaluate(pred,known,mode);ignored=[]
   for p in res['extra_predictions']:
    center=np.array([float(pred[p['index']][a]) for a in 'xyz'])*[1,1,4]
    if any((center-u['center_xy4z'])@np.linalg.inv(u['shape_tensor_xy4z'])@(center-u['center_xy4z'])<=1+1e-7 for u in unknown):ignored.append(p)
   res['extra_after_unknown_ignore']=res['extra']-len(ignored);res['ignored_unknown']=ignored;modes[mode]=res
  work=next(path.parent.glob('neural_controller/*/response.json')).parent
  resp=json.loads((work/'response.json').read_text());worker=json.loads((work/'worker_report.json').read_text())
  assert worker['gt_reads']==0 and worker['model_forward_calls']==1
  base=list(csv.DictReader((work/'baseline.csv').open()));bc=np.array([[float(b[a]) for a in 'xyz'] for b in base])*[1,1,4]
  baseline_modes={mode:evaluate(base,known,mode) for mode in modes}
  miss=[]
  for item in modes['neighbor']['unmatched_gt']:
   g=next(x for x in known if x['row_1based']==item['row_1based']);d=np.linalg.norm(bc-g['center_xy4z'],axis=1)
   bp=next((x for x in baseline_modes['neighbor']['pairs'] if x['gt_row_1based']==g['row_1based']),None)
   near=[]
   for i in np.argsort(d)[:3]:
    near.append(dict(row=int(i)+1,name=base[i]['name'],distance=float(d[i]),center_xy4z=bc[i].tolist(),rejected=[x for x in resp['rejected_originals'] if x['original_row']==int(i)+1],retained_groups=[x for x in resp['rows'] if int(i)+1 in x['original_rows']]))
   assigned=bp['pred_index']+1 if bp else None
   rejection=[x for x in resp['rejected_originals'] if x['original_row']==assigned] if assigned else []
   retained=[x for x in resp['rows'] if assigned in x['original_rows']] if assigned else []
   why='ML rejected baseline candidate' if rejection else 'ML merged or moved baseline match' if retained else 'No baseline match under neighbor metric'
   miss.append(dict(gt=g,attribution=why,baseline_one_to_one_row=assigned,rejection=rejection,retained=retained,nearest=near))
  frames.append(dict(variant=variant,frame=run['frame'],gt_path=entry['path'],gt_sha256=entry['source_sha256'],source_mentions_clean=any('CleanData_pos1' in a['original_row'].get('notes','') for a in entry['annotations']),training_frame_overlap=entry['in_G2_training_frame_keys'],raw=run['raw'],raw_sha256=run['raw_sha256'],prediction_csv=str(path),prediction_sha256=run['prediction_sha256'],worker_report=str(work/'worker_report.json'),gt_reads=0,model_forward_calls=1,baseline_count=len(base),final_count=len(pred),excluded_unknown=len(unknown),modes=modes,baseline_modes=baseline_modes,misses=miss))
report=dict(frames=frames,matching='One to one maximum cardinality then minimum sum distance. fixed18 in x,y,4z; neighbor min(18,.45 nearest eligible GT); ellipsoid true full tensor transformed to x,y,4z. Unknown excluded, unmatched predictions inside unknown ellipsoid ignored.',baseline_geometry_warning='Baseline radii use native internal scale7; baseline center matches are valid; ignore baseline geometry volume ratios. Final ML geometry is physical scale4.',gt_used_only_after_inference=True)
(OUT/'evaluation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
for f in sorted(frames,key=lambda x:(x['variant'],x['frame'])):
 print(f['variant'],f['frame'],'base',f['baseline_count'],'final',f['final_count'],'known',f['modes']['neighbor']['gt_count'],[(m,f['modes'][m]['missing'],f['modes'][m]['extra_after_unknown_ignore']) for m in f['modes']],[(x['gt']['node_id'],x['attribution']) for x in f['misses']])
