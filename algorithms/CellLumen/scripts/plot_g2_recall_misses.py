"""Post-inference visual diagnosis, GT-centered crops are not inference inputs."""
from pathlib import Path
import json,csv,argparse
import numpy as np,cv2
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study-root',type=Path,required=True);O=parser.parse_args().study_root.resolve()
iv=json.loads((O.parent/'gt_inventory/primary_resolved.json').read_text());gt={f['frame']:f for f in iv['frames'] if f['pos']==1}
ev=json.loads((O/'evaluation.json').read_text());ev={(f['variant'],f['frame']):f for f in ev['frames']}
cases=[(23,'M001'),(27,'M003'),(28,'M004'),(28,'selected_candidate_1292')]
fig,axs=plt.subplots(4,3,figsize=(14,15),constrained_layout=True);meta=[];S=np.diag([1,1,4.])
for row,(frame,name) in enumerate(cases):
 entry=gt[frame];target=next(a for a in entry['annotations'] if a['original_row']['name']==name);c=np.array(target['xyz_raw']);t=S@np.array(target['shape_tensor_raw'])@S
 radius=max(20,min(35,1.7*np.sqrt(np.linalg.eigvalsh(t)[-1])));lo=np.floor(c-np.array([radius,radius,radius/4])).astype(int);hi=np.ceil(c+np.array([radius,radius,radius/4])).astype(int)
 e=ev['clean',frame];ok,slices=cv2.imreadmulti(e['raw'],flags=cv2.IMREAD_UNCHANGED);assert ok;raw=np.stack(slices);lo=np.maximum(lo,0);hi=np.minimum(hi,np.array(raw.shape)[::-1]-1);vol=raw[lo[2]:hi[2]+1,lo[1]:hi[1]+1,lo[0]:hi[0]+1]
 pred=list(csv.DictReader(Path(e['prediction_csv']).open()));pc=np.array([[float(p[k]) for k in 'xyz'] for p in pred])*[1,1,4]
 d=O/'score_replay'/f'clean_pos1_f{frame:03}';ns=json.loads((d/'nodes.json').read_text());scores=np.load(d/'scores.npz');nc=np.array([[float(n[k]) for k in 'xyz'] for n in ns])*[1,1,4];nearest=int(np.argmin(np.linalg.norm(nc-c*[1,1,4],axis=1)))
 p1,p99=np.percentile(vol,[1,99.7]);clims=(p1,p99)
 for col,(axes,projection) in enumerate([((0,1),vol.max(0)),((0,2),vol.max(1)),((1,2),vol.max(2))]):
  a,b=axes;ax=axs[row,col];low=lo*[1,1,4];high=(hi+1)*[1,1,4];ax.imshow(projection,origin='lower',extent=[low[a],high[a],low[b],high[b]],cmap='magma',vmin=p1,vmax=p99,aspect='equal')
  for g in entry['annotations']:
   p=np.array(g['xyz_raw'])*[1,1,4]
   if np.any(p<low) or np.any(p>high):continue
   matrix=S@np.array(g['shape_tensor_raw'])@S;sub=matrix[np.ix_(axes,axes)];vals,basis=np.linalg.eigh(sub);idx=np.argsort(vals)[::-1];vals=vals[idx];basis=basis[:,idx]
   ax.add_patch(Ellipse((p[a],p[b]),2*np.sqrt(vals[0]),2*np.sqrt(vals[1]),angle=np.degrees(np.arctan2(basis[1,0],basis[0,0])),fill=False,edgecolor='#68e5ff',lw=1.2));ax.plot(p[a],p[b],'+',color='#68e5ff',ms=8)
  valid=np.all((pc>=low)&(pc<=high),axis=1);ax.scatter(pc[valid,a],pc[valid,b],s=60,facecolors='none',edgecolors='#ffffff',linewidths=1.7)
  ax.plot(nc[nearest,a],nc[nearest,b],'x',color='#8aff70',ms=8,mew=1.8)
  ax.set_xlim(low[a],high[a]);ax.set_ylim(low[b],high[b]);ax.set_xlabel(['x','y','4z'][a]);ax.set_ylabel(['x','y','4z'][b]);ax.set_title(f'pos1 f{frame}   '+['XY max','XZ max','YZ max'][col],fontsize=11)
  if col==0:ax.text(.02,.02,name,transform=ax.transAxes,color='white',fontsize=9,bbox=dict(facecolor='black',alpha=.5,pad=3))
 meta.append(dict(frame=frame,gt_name=name,raw=e['raw'],roi_xyz=[lo.tolist(),hi.tolist()],nearest_candidate_id=ns[nearest]['candidate_id'],nearest_candidate_selection=float(scores['selection'][nearest])))
fig.suptitle('G2 misses on newly corrected Pos1 GT\nCyan: GT projection + center    White circle: G2 center    Green x: nearest raw candidate\nAll crops selected after inference for diagnosis. Coordinates are x, y, 4z (not micrometers).',fontsize=13)
fig.savefig(O/'g2_miss_projections.png',dpi=160);fig.savefig(O/'g2_miss_projections.pdf');(O/'g2_miss_projection_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
