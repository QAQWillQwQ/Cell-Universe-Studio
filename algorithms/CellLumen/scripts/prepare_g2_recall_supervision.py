"""Prepare disjoint full-instance supervision on immutable image-only G2 graphs.

This is an offline label builder, not inference. GT is never used to generate or
move candidates. Geometry uses the current inventory's full raw-coordinate tensor.
Unique inclusion through rho=1 is foreground, including boundary candidates that
were excluded by a rho=.7 core-only pilot. Actual overlaps and Unknown are ignored.
Outside points become background only with explicit --complete-annotations.
The original G2 already used rho<=1 bags, but permitted overlapping bags and its
selection loss made one witness positive and all other in-bag candidates negative.
These labels support foreground BCE plus per-instance coverage and pair relations.
"""
from pathlib import Path
import argparse,copy,csv,gzip,hashlib,itertools,json,re
import numpy as np

TOL=1e-8  # Floating point inclusion tolerance, not a fitted biological threshold.
SCHEMA='g2_recall_unique_full_instance_v1'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def rows(path):
 opener=gzip.open if str(path).endswith('.gz') else open
 with opener(path,'rt',newline='') as f:return list(csv.DictReader(f))

def dump(path,data):
 Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def preserve_verified_unknown(annotations,reference_path):
 """Preserve prior explicit/identity Unknown only when exact source bytes match.

 Spatial proximity or an unscoped reused cell name cannot establish identity.
 Changed source CSVs therefore need a new review rather than silent propagation.
 """
 annotations=copy.deepcopy(annotations);audit=[]
 if reference_path is None:return annotations,audit
 old=json.loads(reference_path.read_text());lookup={};explicit_identities={}
 for f in annotations['frames']:
  for a in f['annotations']:
   node_id=a['original_row'].get('nodeId')
   if a['explicit_unknown'] and node_id:
    explicit_identities.setdefault((f['source_sha256'],node_id),[]).append(dict(key=f['key'],source_row=a['source_row']))
 for f in old['frames']:
  for a in f['annotations']:
   if a['classification']=='known_unknown':
    reasons=a.get('classification_reasons',[])
    if not reasons or not set(reasons)<={'explicit_unknown_category','same_exact_node_as_explicit_unknown'}:raise ValueError('Unsupported historical Unknown reason')
    lookup[(f['key'],a['source_sha256'],a['source_row'])]=a
 for f in annotations['frames']:
  for a in f['annotations']:
   old=lookup.get((f['key'],f['source_sha256'],a['source_row']))
   if old is None:continue
   if a['original_row'].get('name')!=old['name']:raise ValueError('Matching source hash/row has different identity')
   was_explicit=bool(a['explicit_unknown']);node_id=a['original_row'].get('nodeId')
   supporting_rows=explicit_identities.get((f['source_sha256'],node_id),[])
   if not was_explicit and (not node_id or node_id!=old.get('node_id') or not supporting_rows):raise ValueError('Historical propagation lacks exact within-CSV stable ID with explicit Unknown source')
   a['explicit_unknown']=True
   if not was_explicit:a['supervision_unknown_provenance']='same source SHA256 and exact stable nodeId as explicitly Unknown row; previously verified historical classification'
   audit.append(dict(key=f['key'],source_sha256=f['source_sha256'],source_row=a['source_row'],name=old['name'],node_id=node_id,already_explicit=was_explicit,reasons=old['classification_reasons'],explicit_supporting_rows=supporting_rows))
 return annotations,audit

def radial(points,annotations):
 values=[];deltas=[]
 corners=np.array(list(itertools.product((-.5,.5),repeat=3)),dtype=float)
 for a in annotations:
  center=np.array(a['xyz_raw'],dtype=float);tensor=np.array(a['shape_tensor_raw'],dtype=float)
  if center.shape!=(3,) or tensor.shape!=(3,3) or not np.isfinite(center).all() or not np.isfinite(tensor).all():raise ValueError('Invalid GT geometry')
  if not np.allclose(tensor,tensor.T,atol=1e-8) or np.linalg.eigvalsh(tensor).min()<=0:raise ValueError('GT tensor must be SPD')
  inverse=np.linalg.inv(tensor);delta=points-center
  values.append(np.sqrt(np.maximum(0,np.einsum('ni,ij,nj->n',delta,inverse,delta))))
  deltas.append(float(np.sqrt(np.einsum('ni,ij,nj->n',corners,inverse,corners)).max()))
 return np.stack(values,axis=1) if values else np.empty((len(points),0)),np.array(deltas)

def assign(points,annotations,valid=None,complete=False):
 """Owner=-1 ignored, 0 safe background, positive values are one-based GT IDs."""
 points=np.asarray(points,dtype=float)
 if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise ValueError('Invalid raw candidate coordinates')
 valid=np.ones(len(points),bool) if valid is None else np.asarray(valid,bool)
 if valid.shape!=(len(points),):raise ValueError('Invalid valid-region mask')
 kept=[a for a in annotations if not a['is_trash'] and not a['explicit_unknown']]
 ignored=[a for a in annotations if not a['is_trash'] and a['explicit_unknown']]
 rho,delta=radial(points,kept);urho,udelta=radial(points,ignored)
 inside=rho<=1+TOL;expanded=rho<=1+delta[None,:]+TOL
 unknown=(urho<=1+udelta[None,:]+TOL).any(1)
 counts=inside.sum(1);overlap=counts>1;boundary=(counts==0)&expanded.any(1)
 unique=(counts==1)&~unknown&valid
 background=(~expanded.any(1))&~unknown&valid&bool(complete)
 owner=np.full(len(points),-1,dtype=np.int32);owner[background]=0
 if kept:owner[unique]=inside[unique].argmax(1)+1
 target=np.full(len(points),-1,dtype=np.int8);target[owner==0]=0;target[owner>0]=1
 bags=[np.flatnonzero(owner==i+1).tolist() for i in range(len(kept))]
 # Equal total positive weight per covered GT; background class gets total1.
 weight=np.zeros(len(points),dtype=np.float32);populated=sum(bool(b) for b in bags)
 for bag in bags:
  if bag:weight[bag]=1/(populated*len(bag))
 if background.any():weight[background]=1/background.sum()
 radius=np.full(len(points),-1,dtype=np.float32)
 for i,bag in enumerate(bags):radius[bag]=rho[bag,i]
 assert sum(map(len,bags))==sum(owner>0) and not (unknown&(owner>=0)).any()
 assert not (overlap&(owner>0)).any()
 return dict(owner=owner,target=target,weight=weight,radius=radius,bags=bags,confirmed=kept,unknown=unknown,overlap=overlap,boundary=boundary,valid=valid,rho=rho,delta=delta)

def relation_labels(owner,endpoints):
 endpoints=np.asarray(endpoints,dtype=np.int64).reshape(-1,2)
 if len(endpoints) and (endpoints.min()<0 or endpoints.max()>=len(owner)):raise ValueError('Edge references invalid row index')
 a,b=endpoints.T;known=(owner[a]>0)&(owner[b]>0)
 labels=np.full(len(endpoints),-1,dtype=np.int8)
 labels[known]=(owner[a[known]]==owner[b[known]]).astype(np.int8)
 # Equal unordered GT pair weight inside each present relation class. This is
 # optional metadata for the trainer; no candidate-density sampling is hidden.
 weights=np.zeros(len(endpoints),dtype=np.float32)
 for label in (0,1):
  selected=np.flatnonzero(labels==label)
  if not len(selected):continue
  pairs=np.sort(np.column_stack([owner[a[selected]],owner[b[selected]]]),axis=1)
  _,inverse,counts=np.unique(pairs,axis=0,return_inverse=True,return_counts=True)
  weights[selected]=1/(len(counts)*counts[inverse])
 return labels,weights

def self_test():
 def g(center,axes,unknown=False):return dict(xyz_raw=center,shape_tensor_raw=np.diag(np.square(axes)).tolist(),explicit_unknown=unknown,is_trash=False,source_row=1,original_row={'name':'test'})
 ann=[g([0,0,0],[10,5,2]),g([16,0,0],[10,5,2]),g([40,0,0],[3,3,3],True)]
 points=np.array([[0,0,0],[7.5,0,0],[12,0,0],[40,0,0],[60,0,0],[0,4.4,0],[0,0,2.1]])
 d=assign(points,ann,complete=True)
 assert d['owner'].tolist()==[1,-1,2,-1,0,1,-1],d['owner']
 assert abs(float(d['radius'][5])-.88)<1e-6 # full instance includes rho>.7
 labels,_=relation_labels(d['owner'],[[0,5],[0,2],[0,1],[0,3],[0,4]])
 assert labels.tolist()==[1,0,-1,-1,-1]
 # Rotated tensor coordinates and canonical x,y,4z must yield identical rho.
 angle=.7;R=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]])
 tensor=R@np.diag([100,25,4])@R.T;a=g([1,2,3],[1,1,1]);a['shape_tensor_raw']=tensor.tolist()
 p=np.array([[8,2,4],[4,7,3]]);r,_=radial(p,[a]);S=np.diag([1,1,4]);delta=(p-a['xyz_raw'])@S
 expected=np.sqrt(np.einsum('ni,ij,nj->n',delta,np.linalg.inv(S@tensor@S),delta));assert np.allclose(r[:,0],expected)
 assert (assign(points,ann,complete=False)['owner']==0).sum()==0
 return dict(full_inclusion=True,overlap_ignored=True,unknown_ignored=True,boundary_uncertainty=True,anisotropic_tensor=True,relation_masks=True,partial_annotations_no_background=True)

def prepare(inputs_path,annotations_path,out,complete,unknown_reference=None):
 inputs=json.loads(inputs_path.read_text());annotations=json.loads(annotations_path.read_text())
 annotations,unknown_audit=preserve_verified_unknown(annotations,unknown_reference)
 entries=inputs['frames'];bykey={f['key']:f for f in annotations['frames']}
 if len({e['key'] for e in entries})!=len(entries):raise ValueError('Duplicate graph keys')
 if {e['key'] for e in entries}!=set(bykey):raise ValueError('Graph and GT keys must match exactly')
 out.mkdir(parents=True,exist_ok=False);reports=[];uncovered=[];challenge=[]
 dump(out/'effective_annotations.json',annotations)
 for entry in entries:
  key=entry['key'];gt=bykey[key]
  if not re.fullmatch(r'pos\d+_f\d+',key):raise ValueError('Unexpected frame key')
  for name in ('node','edge'):
   if sha(entry[name+'_csv'])!=entry[name+'_sha256']:raise ValueError('Frozen graph hash mismatch')
  if sha(gt['path'])!=gt['source_sha256']:raise ValueError('GT source changed after inventory')
  nodes=rows(entry['node_csv']);edges=rows(entry['edge_csv']);ids=[int(n['candidate_id']) for n in nodes]
  if len(set(ids))!=len(ids):raise ValueError('Duplicate candidate identifiers')
  points=np.array([[float(n[k]) for k in 'xyz'] for n in nodes]);endpoints=np.array([[int(e['left']),int(e['right'])] for e in edges],dtype=np.int64).reshape(-1,2)
  registration=entry.get('coordinate_registration',{});offset=[registration.get(k+'_offset',0) for k in 'xyz']
  if any(float(v)!=0 for v in offset):raise ValueError('This build requires GT and graph in same raw coordinate frame; register explicitly in inventory first')
  d=assign(points,gt['annotations'],complete=complete);relation,edge_weight=relation_labels(d['owner'],endpoints)
  destination=out/key;destination.mkdir();known=d['confirmed'];names=[a['original_row'].get('nodeId') or a['original_row']['name'] for a in known]
  selection=dict(schema=SCHEMA,candidate_ids=ids,bags=d['bags'],background_indices=np.flatnonzero(d['owner']==0).tolist(),unknown_indices=np.flatnonzero(d['owner']<0).tolist(),GT_names=names,GT_centers_xy4z=[(np.array(a['xyz_raw'])*[1,1,4]).tolist() for a in known],GT_source_rows=[a['source_row'] for a in known],unknown_semantics='All unsupervised nodes, including explicit Unknown, overlap and outer boundary uncertainty.',complete_annotations=complete,empty_bag_indices=[i for i,b in enumerate(d['bags']) if not b])
  dump(destination/'selection.json',selection)
  # Reproducible gzip header (mtime0 and no filename).
  with (destination/'relations.csv.gz').open('wb') as raw:
   with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='') as compressed:
    import io
    with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as text:
     writer=csv.writer(text);writer.writerow(['edge_index','left','right','affinity','ownership'])
     writer.writerows((i,int(a),int(b),int(label),int(label)) for i,((a,b),label) in enumerate(zip(endpoints,relation)))
  np.savez_compressed(destination/'targets.npz',candidate_ids=np.array(ids),endpoints=endpoints,node_gt_owner=d['owner'],node_target=d['target'],node_weight=d['weight'],normalized_radius=d['radius'],node_unknown=d['unknown'],node_overlap=d['overlap'],node_boundary=d['boundary'],edge_target=relation,edge_weight=edge_weight,gt_centers_raw=np.array([a['xyz_raw'] for a in known]),gt_shape_tensor_raw=np.array([a['shape_tensor_raw'] for a in known]))
  for i,b in enumerate(d['bags']):
   if not b:uncovered.append(dict(key=key,gt_index=i,name=names[i],source_row=known[i]['source_row']))
  for candidate in ({'pos1_f022':[1519,1594],'pos1_f023':[312,335],'pos1_f027':[448,481],'pos1_f028':[1373,716,726]}.get(key,[])):
   if candidate in ids:
    i=ids.index(candidate);challenge.append(dict(key=key,candidate_id=candidate,index=i,xyz_raw=points[i].tolist(),owner=int(d['owner'][i]),GT_name=names[d['owner'][i]-1] if d['owner'][i]>0 else None,radius=float(d['radius'][i]),unknown=bool(d['unknown'][i]),overlap=bool(d['overlap'][i]),all_gt_rho=d['rho'][i].tolist()))
  report=dict(key=key,pos=gt['pos'],old_G2_training_overlap=bool(gt['in_G2_training_frame_keys']),selection=str(destination/'selection.json'),selection_sha256=sha(destination/'selection.json'),relations=str(destination/'relations.csv.gz'),relations_sha256=sha(destination/'relations.csv.gz'),targets_npz=str(destination/'targets.npz'),targets_npz_sha256=sha(destination/'targets.npz'),node_sha256=entry['node_sha256'],edge_sha256=entry['edge_sha256'],annotation_source=gt['path'],annotation_sha256=gt['source_sha256'],confirmed=len(known),covered=sum(bool(b) for b in d['bags']),positive_nodes=int((d['owner']>0).sum()),safe_background_nodes=int((d['owner']==0).sum()),ignored_nodes=int((d['owner']<0).sum()),overlap_nodes=int(d['overlap'].sum()),unknown_nodes=int(d['unknown'].sum()),boundary_nodes=int(d['boundary'].sum()),relation_counts={str(label):int((relation==label).sum()) for label in [-1,0,1]},full_inclusion_above_rho_point7=int((d['radius']>.7).sum()))
  reports.append(report);dump(out/'progress.json',dict(frames_completed=len(reports),total=len(entries),last=key));print(key,report['covered'],report['confirmed'],report['positive_nodes'],report['relation_counts'],flush=True)
 dump(out/'challenge_labels.json',challenge);dump(out/'uncovered_gt.json',uncovered);dump(out/'unknown_policy_audit.json',dict(reference=str(unknown_reference) if unknown_reference else None,reference_sha256=sha(unknown_reference) if unknown_reference else None,exact_source_matches=unknown_audit,policy='Only explicit current Unknown and exact unchanged source hash+row matching historically verified Unknown. No spatial ambiguity propagation. Original annotation files untouched.'))
 dump(out/'manifest.json',dict(schema=SCHEMA,status='completed',training_only=True,frames=reports,input_manifest=str(inputs_path),input_manifest_sha256=sha(inputs_path),annotation_manifest=str(annotations_path),annotation_manifest_sha256=sha(annotations_path),source_hashes={Path(__file__).name:sha(__file__)},complete_annotations=complete,old_targets_loaded=False,disjoint_bags=True,geometry='Full SPD tensor in raw xyz; no fixed isotropic radius. Unknown ignore expanded by exact maximum half-voxel corner norm. Known outer boundary uncertainty ignored.',edge_policy='Only both uniquely confirmed endpoints supervised; background/ambiguous/Unknown pairs ignored.',empty_bags_allowed=True,uncovered_gt=uncovered,totals={k:sum(f[k] for f in reports) for k in ['confirmed','covered','positive_nodes','safe_background_nodes','ignored_nodes','overlap_nodes','unknown_nodes','boundary_nodes','full_inclusion_above_rho_point7']},self_test=self_test()))

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--inputs',type=Path);parser.add_argument('--annotations',type=Path);parser.add_argument('--out',type=Path)
 parser.add_argument('--complete-annotations',action='store_true',help='Explicitly allow outside all expanded GT shapes to supervise background for these completely annotated views.')
 parser.add_argument('--unknown-reference',type=Path,help='Optional canonical reference preserving verified Unknown only for identical source SHA256 and source row.')
 parser.add_argument('--self-test',action='store_true')
 args=parser.parse_args()
 if args.self_test:print(json.dumps(self_test()));return
 if any(x is None for x in [args.inputs,args.annotations,args.out]):parser.error('--inputs --annotations --out required')
 prepare(args.inputs.resolve(),args.annotations.resolve(),args.out.resolve(),args.complete_annotations,args.unknown_reference.resolve() if args.unknown_reference else None)

if __name__=='__main__':main()
