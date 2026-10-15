#!/usr/bin/env python3
"""Separate training supervision for complete uncapped numeric image graphs.

Partition is an explicit administrative step reading the existing 127-frame
annotation snapshot. Build reads only the sealed 75-frame training partition
and its training GT CSVs. Image feature generation and inference do not import
this module. No candidate is created, moved, filtered or selected here.
"""
from __future__ import annotations
import argparse,copy,csv,gzip,hashlib,importlib.util,io,json,os,re,shutil,sys,time,zipfile
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
from census_g2_uncapped_candidates import install_read_guard,read_json,write_json
from prepare_g2_recall_supervision import assign,relation_labels,sha
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'C++/tmp/g2_retrain_20261007'
DEFAULT_PROTOCOL=BASE/'factorial/current_bce/protocol.json'
DEFAULT_EFFECTIVE=BASE/'supervision/effective_annotations.json'
T9=Path('/Volumes/T9/🦠Cell Universe/🟣Output/🎯Goal Set_Cell Lumen Pavac高质量3D Segmentation/g2_uncapped_training_20261009')
POLICY=Path(__file__).with_name('prepare_g2_recall_supervision.py')
SCHEMA='g2_uncapped_numeric_supervision_v1'


def training_keys(protocol):
    keys=protocol['splits']['train'];other=set(protocol['splits']['validation'])|set(protocol['splits']['test'])
    if len(keys)!=75 or len(set(keys))!=75 or set(keys)&other:raise ValueError('Expected fixed 75 training keys with disjoint heldout keys')
    if any(not re.fullmatch(r'pos[013567]_f[0-9]+',k) for k in keys):raise ValueError('Unexpected training position')
    return keys


def partition(effective,protocol_path,out):
    """Explicitly reads all-frame JSON, but never opens heldout GT CSV files."""
    protocol=read_json(protocol_path);keys=training_keys(protocol);source=read_json(effective)
    bykey={f['key']:f for f in source['frames']}
    if len(bykey)!=len(source['frames']) or not set(keys)<=set(bykey):raise ValueError('Annotation frame scope differs')
    frames=[bykey[k] for k in keys]
    if any(f['pos'] in (2,8) for f in frames):raise ValueError('Heldout annotation in training partition')
    result=dict(schema='g2_effective_training_annotations_v1',policy=source['policy'],frames=frames,expected_train_keys=keys,source_effective_annotations=str(effective.resolve()),source_effective_annotations_sha256=sha(effective),split_protocol=str(protocol_path.resolve()),split_protocol_sha256=sha(protocol_path),partition_audit=dict(stage='administrative partition, separate from target building/training',source_annotation_frame_records_read=len(source['frames']),selected_training_frames=len(keys),heldout_annotation_records_present_in_source=True,heldout_GT_CSV_files_opened=0,annotation_rows_unchanged=True))
    if out.exists():
        if read_json(out)!=result:raise ValueError('Existing training partition differs')
    else:write_json(out,result)
    print('Sealed training annotation partition',out,'75 frames; administrative source contained',len(source['frames']),'frames',flush=True)


def pack_targets(points,ids,endpoints,annotations,complete):
    """Exact existing SPD assignment and balancing, with compact array bags."""
    ids=np.asarray(ids,np.int64);endpoints=np.asarray(endpoints,np.int64).reshape(-1,2)
    if len(ids)!=len(points) or len(np.unique(ids))!=len(ids):raise ValueError('Candidate ID mismatch')
    d=assign(points,annotations,complete=complete)
    labels,legacy_weights=relation_labels(d['owner'],endpoints)
    bags=d['bags'];sizes=np.array([len(b) for b in bags],np.int64)
    offsets=np.r_[np.int64(0),sizes.cumsum()]
    flat=np.concatenate([np.asarray(b,np.int64) for b in bags]) if sizes.sum() else np.empty(0,np.int64)
    # Match trainer's direct reciprocal before float32 cast, including both
    # relation classes. Legacy edge_weight normalizes each class separately.
    relation_weight=np.zeros(len(endpoints),np.float32)
    present=sum(bool(np.any(labels==label)) for label in (0,1))
    a,b=d['owner'][endpoints[:,0]],d['owner'][endpoints[:,1]]
    for label in (0,1):
        indices=np.flatnonzero(labels==label)
        if not len(indices):continue
        pair=np.sort(np.column_stack([a[indices],b[indices]]),axis=1)
        _,inverse,counts=np.unique(pair,axis=0,return_inverse=True,return_counts=True)
        relation_weight[indices]=1./(present*len(counts)*counts[inverse])
    selection_weight=np.zeros(len(ids),np.float32)
    populated=int(np.count_nonzero(sizes));background=np.flatnonzero(d['owner']==0)
    node_classes=int(populated>0)+int(len(background)>0)
    for bag in bags:
        if bag:selection_weight[bag]=1./(node_classes*populated*len(bag))
    if len(background):selection_weight[background]=1./(node_classes*len(background))
    known=d['confirmed']
    arrays=dict(candidate_ids=ids,endpoints=endpoints,node_gt_owner=d['owner'],node_target=d['target'],node_weight=d['weight'],selection_weight=selection_weight,normalized_radius=d['radius'],node_unknown=d['unknown'],node_overlap=d['overlap'],node_boundary=d['boundary'],node_valid=d['valid'],edge_target=labels,edge_weight=legacy_weights,relation_weight=relation_weight,bag_indices=flat,bag_offsets=offsets,gt_names=np.asarray([a['original_row'].get('nodeId') or a['original_row']['name'] for a in known],dtype=np.str_),gt_source_rows=np.asarray([a['source_row'] for a in known],np.int64),gt_centers_raw=np.asarray([a['xyz_raw'] for a in known],np.float64).reshape(-1,3),gt_shape_tensor_raw=np.asarray([a['shape_tensor_raw'] for a in known],np.float64).reshape(-1,3,3))
    report=dict(confirmed=len(known),covered=populated,positive_nodes=int((d['owner']>0).sum()),safe_background_nodes=len(background),ignored_nodes=int((d['owner']<0).sum()),overlap_nodes=int(d['overlap'].sum()),unknown_nodes=int(d['unknown'].sum()),boundary_nodes=int(d['boundary'].sum()),relation_counts={str(v):int((labels==v).sum()) for v in (-1,0,1)},empty_bag_indices=np.flatnonzero(sizes==0).tolist(),GT_names=arrays['gt_names'].tolist(),bag_sizes=sizes.tolist(),full_inclusion_above_rho_point7=int((d['radius']>.7).sum()))
    return arrays,report


def write_npz(path,arrays):
    """Deterministic ZIP timestamps and no object arrays/pickle."""
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,array in arrays.items():
            if np.asarray(array).dtype.hasobject:raise ValueError('Object arrays prohibited')
            data=io.BytesIO();np.save(data,array,allow_pickle=False)
            info=zipfile.ZipInfo(name+'.npy',date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,data.getvalue(),compresslevel=6)


def validate_targets(arrays):
    owner=arrays['node_gt_owner'];offsets=arrays['bag_offsets'];flat=arrays['bag_indices'];n=len(owner)
    if owner.ndim!=1 or offsets.ndim!=1 or not len(offsets) or offsets[0]!=0 or offsets[-1]!=len(flat) or (np.diff(offsets)<0).any():raise ValueError('Invalid bag offsets')
    if len(flat) and (flat.min()<0 or flat.max()>=n or len(np.unique(flat))!=len(flat)):raise ValueError('Invalid disjoint bag indices')
    rebuilt=np.full(n,-1,np.int32);rebuilt[owner==0]=0
    for i,(start,end) in enumerate(zip(offsets[:-1],offsets[1:])):rebuilt[flat[start:end]]=i+1
    if not np.array_equal(owner,rebuilt):raise ValueError('Owner and bags differ')
    if not np.isin(arrays['node_target'],(-1,0,1)).all() or not np.array_equal(arrays['node_target'],np.sign(owner).astype(np.int8)):raise ValueError('Node target differs')
    labels,weights=relation_labels(owner,arrays['endpoints'])
    if labels.tobytes()!=arrays['edge_target'].tobytes() or weights.tobytes()!=arrays['edge_weight'].tobytes():raise ValueError('Relation supervision differs')
    for name in ('node_weight','selection_weight','relation_weight'):
        if not np.isfinite(arrays[name]).all() or (arrays[name]<0).any():raise ValueError('Invalid target weights')
    if np.any(arrays['selection_weight'][owner<0]) or np.any(arrays['relation_weight'][labels<0]):raise ValueError('Ignored targets receive weight')


def read_geometry(entry):
    with gzip.open(entry['node_csv'],'rt',newline='') as stream:nodes=list(csv.DictReader(stream))
    if nodes and list(nodes[0])!=['candidate_id','x','y','z','is_original','original_row_1based']:raise ValueError('Expected numeric graph metadata, no legacy feature CSV')
    ids=np.asarray([int(n['candidate_id']) for n in nodes],np.int64)
    points=np.asarray([[float(n[k]) for k in 'xyz'] for n in nodes],np.float64)
    ep=np.load(entry['edge_endpoints_npy'],allow_pickle=False)
    if len(nodes)!=entry['candidates'] or ep.shape!=(entry['edges'],2) or ep.dtype!=np.int64:raise ValueError('Numeric graph dimensions differ')
    if any(float(entry.get('coordinate_registration',{}).get(k+'_offset',0))!=0 for k in 'xyz'):raise ValueError('Raw coordinate registration required')
    return points,ids,ep


def verify_graph(entry,feature_root,plan_sha,allowed):
    key=entry['key'];folder=feature_root/key;completion=folder/'completion.json'
    allowed.add(str(completion.resolve()));record=read_json(completion)
    if record['plan_sha256']!=plan_sha or record['entry']!=entry:raise ValueError('Feature frame receipt differs')
    if entry['storage_format']!='g2_lossless_numeric_graph_v1':raise ValueError('Expected numeric graph')
    for name,digest in record['output_sha256'].items():
        path=folder/name
        if not path.resolve().is_relative_to(folder.resolve()):raise ValueError('Unsafe graph artifact path')
        allowed.add(str(path.resolve()))
        if sha(path)!=digest:raise ValueError('Feature artifact changed: '+str(path))
    for p,h in [('node_csv','node_sha256'),('node_features_npy','node_features_sha256'),('edge_endpoints_npy','edge_endpoints_sha256'),('edge_store','edge_sha256')]:
        if not Path(entry[p]).resolve().is_relative_to(folder.resolve()) or sha(entry[p])!=entry[h]:raise ValueError('Feature entry path/hash differs')
    return sha(completion)


def build(args):
    protocol=read_json(args.split_protocol);train_keys=training_keys(protocol)
    partition_data=read_json(args.annotations)
    if partition_data.get('schema')!='g2_effective_training_annotations_v1' or partition_data['expected_train_keys']!=train_keys:raise ValueError('Expected sealed train-only effective annotations')
    if partition_data['split_protocol_sha256']!=sha(args.split_protocol):raise ValueError('Annotation split binding differs')
    frames=partition_data['frames'];bykey={f['key']:f for f in frames}
    if len(bykey)!=75 or set(bykey)!=set(train_keys) or any(f['pos'] in (2,8) for f in frames):raise ValueError('Heldout or missing GT in training partition')
    keys=train_keys
    if args.diagnostic_keys:
        if len(set(args.diagnostic_keys))!=len(args.diagnostic_keys) or not set(args.diagnostic_keys)<=set(train_keys):raise ValueError('Diagnostic scope must be explicit training keys')
        keys=[k for k in train_keys if k in args.diagnostic_keys]
    feature_plan_path=args.inputs.parent/'feature_plan.json';feature_plan=read_json(feature_plan_path)
    feature_scope=feature_plan['selected_keys']
    if (not set(keys)<=set(feature_scope) or not set(feature_scope)<=set(train_keys) or (not args.diagnostic_keys and feature_scope!=keys) or not feature_plan['no_gt_inputs'] or not feature_plan['no_count_limit']):raise ValueError('Feature plan scope/policy differs')
    args.out.mkdir(parents=True,exist_ok=True);source=args.out/'source';source.mkdir(exist_ok=True)
    source_hash={str(p.resolve()):sha(p) for p in [Path(__file__),POLICY,Path(__file__).with_name('census_g2_uncapped_candidates.py')]}
    for path,digest in source_hash.items():
        dest=source/Path(path).name
        if dest.exists():
            if sha(dest)!=digest:raise ValueError('Stored source snapshot differs')
        else:shutil.copyfile(path,dest)
    policy_record=dict(schema=SCHEMA,scope='explicit_training_diagnostic_subset' if args.diagnostic_keys else 'all_75_predeclared_training_frames',expected_keys=keys,expected_training_keys=train_keys,feature_plan=str(feature_plan_path),feature_plan_sha256=sha(feature_plan_path),annotation_partition=str(args.annotations),annotation_partition_sha256=sha(args.annotations),split_protocol=str(args.split_protocol),split_protocol_sha256=sha(args.split_protocol),complete_annotations=args.complete_annotations,source_sha256=source_hash,numpy_version=np.__version__,geometry_policy='Exact imported assign() from prepare_g2_recall_supervision.py; effective Unknown classifications preserved unchanged.',weight_policy='Legacy node/edge weights preserved; selection_weight and relation_weight include present-class means exactly as current trainer.',gt_stage='Training target construction only; sealed training partition and training GT CSV hashes. No feature creation or heldout GT source access.',feature_manifest_policy='Running manifest allowed. Each completed frame bound to immutable completion and feature plan. Completed supervision requires all expected keys and completed feature manifest.')
    plan=args.out/'supervision_plan.json'
    if plan.exists():
        if read_json(plan)!=policy_record:raise ValueError('Supervision plan changed; use a new output')
    else:write_json(plan,policy_record)
    if args.prepare_only:print('Prepared supervision only',len(keys),'frames',flush=True);return
    allowed=[args.inputs,args.annotations,args.split_protocol,feature_plan_path,plan,*[bykey[k]['path'] for k in keys]]
    reads,denied,allowed=install_read_guard(allowed)
    manifest=read_json(args.inputs);entries={e['key']:e for e in manifest['frames']}
    if len(entries)!=len(manifest['frames']) or not set(entries)<=set(feature_scope) or manifest['selected_keys']!=feature_scope or manifest['plan_sha256']!=sha(feature_plan_path):raise ValueError('Running feature manifest scope/binding differs')
    entries={key:entry for key,entry in entries.items() if key in keys}
    input_snapshot=args.out/'input_snapshots';input_snapshot.mkdir(exist_ok=True)
    snapshot_data=args.inputs.read_bytes();snapshot_sha=hashlib.sha256(snapshot_data).hexdigest();snapshot=input_snapshot/(snapshot_sha+'.json')
    # Bind the exact parsed snapshot, not a different concurrent replacement.
    if json.loads(snapshot_data)!=manifest:raise ValueError('Feature manifest changed while reading; retry')
    if not snapshot.exists():snapshot.write_bytes(snapshot_data)
    completed=[];started=time.monotonic();plan_sha=sha(plan)
    for key in keys:
        if key not in entries:continue
        for p,digest in source_hash.items():
            if sha(p)!=digest:raise ValueError('Supervision source changed during run')
        gt=bykey[key];entry=entries[key]
        if sha(gt['path'])!=gt['source_sha256']:raise ValueError('Training GT CSV changed: '+key)
        frame_sha=verify_graph(entry,args.inputs.parent,sha(feature_plan_path),allowed)
        final=args.out/key;record_path=final/'completion.json';allowed.add(str(record_path.resolve()))
        if record_path.exists():
            saved=read_json(record_path);target=final/'targets.npz';allowed.add(str(target.resolve()))
            if saved['plan_sha256']!=plan_sha or saved['feature_completion_sha256']!=frame_sha or saved['annotation_sha256']!=gt['source_sha256'] or sha(target)!=saved['targets_npz_sha256']:raise ValueError('Saved supervision binding differs')
            with np.load(target,allow_pickle=False) as arrays:validate_targets(arrays)
            completed.append(saved);print(key,'verified existing supervision',flush=True);continue
        if final.exists():raise ValueError('Unexpected incomplete final supervision directory')
        attempts=args.out/'attempts'/key;attempts.mkdir(parents=True,exist_ok=True);temp=attempts/f'{len(list(attempts.iterdir())):04d}';temp.mkdir()
        target=temp/'targets.npz';allowed.add(str(target.resolve()));t=time.monotonic()
        try:
            points,ids,ep=read_geometry(entry);arrays,report=pack_targets(points,ids,ep,gt['annotations'],args.complete_annotations);validate_targets(arrays);write_npz(target,arrays)
            with np.load(target,allow_pickle=False) as reloaded:
                validate_targets(reloaded)
                for name,value in arrays.items():
                    if reloaded[name].dtype!=value.dtype or reloaded[name].shape!=value.shape or reloaded[name].tobytes()!=value.tobytes():raise ValueError('NPZ target roundtrip changed values')
            if sha(gt['path'])!=gt['source_sha256'] or sha(args.inputs.parent/key/'completion.json')!=frame_sha:raise ValueError('Frame sources changed')
            saved=dict(key=key,schema=SCHEMA,plan_sha256=plan_sha,targets_npz=str(final/'targets.npz'),targets_npz_sha256=sha(target),feature_completion=str(args.inputs.parent/key/'completion.json'),feature_completion_sha256=frame_sha,feature_plan_sha256=sha(feature_plan_path),feature_binding={k:entry[k] for k in ('node_sha256','node_features_sha256','edge_endpoints_sha256','edge_sha256','edge_array_sha256','candidates','edges')},annotation_source=gt['path'],annotation_sha256=gt['source_sha256'],effective_annotation_frame_sha256=hashlib.sha256(json.dumps(gt,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),old_G2_training_overlap=bool(gt['in_G2_training_frame_keys']),seconds=time.monotonic()-t,**report)
            write_json(temp/'completion.json',saved);temp.rename(final);completed.append(saved)
            print(key,report['covered'],'of',report['confirmed'],'GT bags,',report['positive_nodes'],'positive candidates',flush=True)
        except BaseException as exc:
            write_json(temp/'failed.json',dict(key=key,error=repr(exc)));raise
    missing=[k for k in keys if k not in {r['key'] for r in completed}]
    done=not missing and (bool(args.diagnostic_keys) or manifest['status']=='completed')
    sealed=args.out/'image_inputs_manifest.json';sealed_sha=None
    if done:
        selected=dict(schema='g2_uncapped_features_v1',status='completed',storage_format=manifest['storage_format'],frames=[entries[k] for k in keys],expected_frames=len(keys),completed_frames=len(keys),selected_keys=keys,scope=policy_record['scope'],feature_names=manifest['feature_names'],node_dim=27,edge_dim=156,frame_dim=19,no_gt_inputs=True,gt_annotation_reads=0,source_feature_plan_sha256=sha(feature_plan_path),source_manifest_snapshot=str(snapshot),source_manifest_snapshot_sha256=snapshot_sha)
        allowed.add(str(sealed.resolve()))
        if sealed.exists():
            previous=read_json(sealed)
            for name in ('frames','selected_keys','source_feature_plan_sha256','status','scope'):
                if previous[name]!=selected[name]:raise ValueError('Sealed input manifest differs')
        else:write_json(sealed,selected)
        sealed_sha=sha(sealed)
    if denied:raise ValueError('Undeclared GT/data reads occurred')
    result=dict(schema=SCHEMA,status='completed' if done else 'waiting_for_features',training_only=True,production_eligible=False,scope=policy_record['scope'],frames=completed,expected_keys=keys,expected_frames=len(keys),completed_frames=len(completed),missing_keys=missing,supervision_plan=str(plan),supervision_plan_sha256=plan_sha,input_manifest_snapshot=str(snapshot),input_manifest_snapshot_sha256=snapshot_sha,feature_plan_sha256=sha(feature_plan_path),input_manifest=str(sealed) if done else None,input_manifest_sha256=sealed_sha,annotation_partition_sha256=sha(args.annotations),complete_annotations=args.complete_annotations,heldout_GT_CSV_reads=0,heldout_annotation_records_in_partition=0,declared_data_reads=sorted(reads),denied_reads=denied,seconds=time.monotonic()-started,totals={name:sum(r[name] for r in completed) for name in ('confirmed','covered','positive_nodes','safe_background_nodes','ignored_nodes')})
    write_json(args.out/'manifest.json',result)
    print(result['status'],len(completed),'of',len(keys),flush=True)
    if args.require_complete and not done:raise RuntimeError('All predeclared frames are required; feature corpus is not completed')


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    part=sub.add_parser('partition');part.add_argument('--effective',type=Path,default=DEFAULT_EFFECTIVE);part.add_argument('--split-protocol',type=Path,default=DEFAULT_PROTOCOL);part.add_argument('--out',type=Path,default=T9/'supervision/train_effective_annotations.json')
    run=sub.add_parser('build');run.add_argument('--inputs',type=Path,default=T9/'features/train/manifest.json');run.add_argument('--annotations',type=Path,default=T9/'supervision/train_effective_annotations.json');run.add_argument('--split-protocol',type=Path,default=DEFAULT_PROTOCOL);run.add_argument('--out',type=Path,default=T9/'supervision/train');run.add_argument('--complete-annotations',action='store_true');run.add_argument('--diagnostic-keys',nargs='+');run.add_argument('--prepare-only',action='store_true');run.add_argument('--require-complete',action='store_true')
    args=parser.parse_args()
    for name,value in vars(args).items():
        if isinstance(value,Path):setattr(args,name,value.resolve())
    if args.mode=='partition':partition(args.effective,args.split_protocol,args.out)
    else:build(args)

if __name__=='__main__':main()
