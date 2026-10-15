"""GT evaluation only, after every diagnostic decoder output was sealed."""
from pathlib import Path
import json,argparse
import numpy as np
from scipy.optimize import linear_sum_assignment
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--study-root',type=Path,required=True)
args=parser.parse_args()
OUT=args.study_root.resolve()
frames=json.loads((OUT.parent/'gt_inventory/primary_resolved.json').read_text())['frames'];byf={f['frame']:f for f in frames if f['pos']==1}
methods=['production','baseline_only','retain_all_anchors','restore_all_rejected','restore_unexplained_rejected','all_candidates_grouped'];reports=[]
for p in json.loads((OUT/'score_replay/index.json').read_text()):
 j=json.loads(Path(p).read_text())
 if j['frame'] not in byf:continue
 f=byf[j['frame']];known=[x for x in f['annotations'] if not x['is_trash'] and not x['explicit_unknown']]
 gc=np.array([x['xyz_raw'] for x in known])*[1,1,4];nn=np.linalg.norm(gc[:,None]-gc[None],axis=2);np.fill_diagonal(nn,np.inf);gates=np.minimum(18,.45*nn.min(1))
 r=dict(frame=j['frame'],variant=j['variant'],gt=len(known),training_overlap=f['in_G2_training_frame_keys'],methods={})
 for method in methods:
  pc=np.array([[float(x[k]) for k in 'xyz'] for x in j[method]])*[1,1,4];d=np.linalg.norm(pc[:,None]-gc[None],axis=2)
  valid=d<=gates[None];pi,gi=linear_sum_assignment(np.where(valid,d,1e6));pairs=[(i,g) for i,g in zip(pi,gi) if valid[i,g]]
  r['methods'][method]=dict(pred=len(pc),matched=len(pairs),missing=len(gc)-len(pairs),extra=len(pc)-len(pairs),unmatched_gt=[known[g]['original_row']['name'] for g in range(len(gc)) if g not in [x[1] for x in pairs]])
 reports.append(r)
(OUT/'decoder_diagnostic_evaluation.json').write_text(json.dumps(dict(frames=reports,gt_used_only_after_inference=True,metric='neighbor min(18,.45 nearest eligible GT), one-to-one'),indent=2)+'\n')
for r in sorted(reports,key=lambda x:(x['variant'],x['frame'])): print(r['variant'],r['frame'],[(m,r['methods'][m]['missing'],r['methods'][m]['extra']) for m in methods])
