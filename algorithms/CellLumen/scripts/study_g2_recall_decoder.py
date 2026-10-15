"""Frozen model replay from saved raw image features, no GT or annotation reads.
The optional diagnostic intervention activates baseline anchors without changing
learned affinity or ownership. It is NOT a production change or tuned threshold.
"""
from pathlib import Path
import sys,json,os,hashlib,argparse
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--study-root',type=Path,required=True)
parser.add_argument('--runtime-root',type=Path,default=ROOT/'C++/runtime/cell_lumen_g2_expanded108_s300r300')
args=parser.parse_args()
OUT=args.study_root.resolve()
sys.path.insert(0,str(args.runtime_root.resolve()))
from cell_lumen_neural_stage.common import load_inputs,normalize,read_csv
from cell_lumen_selection_v2.model import SelectionModel
from cell_lumen_selection_v2.decode import decode

torch.set_num_threads(1); torch.set_num_interop_threads(1)
index=[]
for variant,folder in [('full',OUT),('clean',OUT/'clean')]:
 runs=json.loads((folder/'prediction_index.json').read_text())
 for run in runs:
  work=next(Path(run['prediction_csv']).parent.glob('neural_controller/*/response.json')).parent
  resp=json.loads((work/'response.json').read_text())
  if 'rows' not in resp:
   print(variant,run['frame'],'ABSTAINED',resp,flush=True);continue
  request=json.loads((work/'native_request.json').read_text())
  model=SelectionModel(27,19,156)
  cp=Path(request['checkpoint_path']);digest=hashlib.sha256(cp.read_bytes()).hexdigest();assert digest==request['checkpoint_sha256']
  model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['state_dict']);model.eval()
  inputs=json.loads((work/'inputs/manifest.json').read_text());entry=inputs['frames'][0]
  data=normalize(load_inputs(entry),json.loads(Path(request['normalizer_path']).read_text()))
  with torch.no_grad():output=model(*(torch.from_numpy(data[k]) for k in ('node_features','frame_features','edge_features','edge_endpoints')))
  scores={k:v.detach().cpu().numpy() for k,v in output.items()}
  nodes=read_csv(entry['node_csv']);base=read_csv(work/'baseline.csv')
  selected,rejected,stats=decode(nodes,scores['selection'],scores['affinity'],scores['ownership'],data['edge_endpoints'],base)
  resp=json.loads((work/'response.json').read_text())
  assert len(selected)==len(resp['rows']) and rejected==resp['rejected_originals']
  for actual,expected in zip(selected,resp['rows']):
   assert actual['candidate_ids']==expected['candidate_ids']
   assert np.max(np.abs(np.array([actual[k] for k in 'xyz'])-[expected[k] for k in 'xyz']))<1e-8
  anchor=np.array([int(n['is_original'])>0 for n in nodes]);forced=scores['selection'].copy();forced[anchor]=np.maximum(np.abs(forced[anchor]),np.finfo(np.float32).tiny)
  all_active=np.maximum(np.abs(scores['selection']),np.finfo(np.float32).tiny)
  all_groups,_,all_stats=decode(nodes,all_active,scores['affinity'],scores['ownership'],data['edge_endpoints'],base)
  kept,rej,stat=decode(nodes,forced,scores['affinity'],scores['ownership'],data['edge_endpoints'],base)
  assert not rej
  target=OUT/'score_replay'/f'{variant}_pos1_f{run["frame"]:03}';target.mkdir(parents=True,exist_ok=True)
  np.savez_compressed(target/'scores.npz',**scores,endpoints=data['edge_endpoints'])
  (target/'nodes.json').write_text(json.dumps(nodes))
  kept_ids={cid for row in selected for cid in row['candidate_ids']}
  active=np.array([int(n['candidate_id']) in kept_ids for n in nodes]);relation=np.minimum(scores['affinity'],scores['ownership'])
  explained=set()
  for (i,j),score in zip(data['edge_endpoints'],relation):
   if score<=0:continue
   if active[i]:explained.add(int(j))
   if active[j]:explained.add(int(i))
  restore_all=[];restore_unexplained=[];explanations=[]
  for i,n in enumerate(nodes):
   if not anchor[i] or active[i]:continue
   row={'name':'restored_baseline_'+n['original_row_1based'],**{k:float(n[k]) for k in 'xyz'},'candidate_ids':[int(n['candidate_id'])]}
   restore_all.append(row)
   if i not in explained:restore_unexplained.append(row)
   else:explanations.append(dict(candidate_id=int(n['candidate_id']),reason='positive_affinity_and_ownership_to_retained_node'))
  doc=dict(frame=run['frame'],variant=variant,gt_used=False,checkpoint_sha256=digest,replay_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),exact_G2_replay=True,baseline_count=len(base),G2_count=len(selected),retain_all_anchors_count=len(kept),production=selected,retain_all_anchors=kept,all_candidates_grouped=all_groups,all_candidate_stats=all_stats,restore_all_rejected=selected+restore_all,restore_unexplained_rejected=selected+restore_unexplained,explained_rejected=explanations,baseline_only=base,diagnostic_only=True)
  (target/'replay.json').write_text(json.dumps(doc,indent=2)+'\n');index.append(str(target/'replay.json'))
  print(variant,run['frame'],len(base),len(selected),len(kept),flush=True)
(OUT/'score_replay/index.json').write_text(json.dumps(index,indent=2)+'\n')
