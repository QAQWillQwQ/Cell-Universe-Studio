#!/usr/bin/env python3
"""Build every image graph from frozen uncapped ledgers, without GT or ML.

Sequential frames, unchanged feature formulas, disk-backed profile assembly,
lossless float32 chunks, complete hash verification on resume. The native
census is never rerun here. Existing G2 runtime and YAML are never edited.
"""
from __future__ import annotations
import argparse,csv,difflib,gc,gzip,hashlib,importlib.util,json,math,os,re,resource,shutil,signal,sys,time
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENCV_FOR_THREADS_NUM'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import cv2
import numpy as np
from census_g2_uncapped_candidates import DEFAULT_MANIFEST,DEFAULT_OUTPUT as CENSUS,read_json,write_json,sha,install_read_guard,verify_inputs
from g2_numeric_feature_store import write_feature_store,iter_feature_chunks
ROOT=Path(__file__).resolve().parents[2]
SHARED=ROOT/'C++/runtime/cell_lumen_g2_expanded108_s300r300/cell_lumen_neural_stage'
STAGE=SHARED.parent/'cell_lumen_selection_v2'
DEFAULT_OUTPUT=CENSUS.parent/'features'
CENSUS_PLAN_SHA='e96ca4680c41da1b3c40b3129f35383526a6c51e4435458479f3d70dfad62e6a'
STOP=False
NODE_META=['candidate_id','x','y','z','is_original','original_row_1based']


def request_stop(signum,frame):
    global STOP
    STOP=True
    print('Stop requested; finish and verify this frame, then stop.',flush=True)


def derive_builder(original):
    start=original.index('    profile=[]\n')
    end=original.index('    assert np.isfinite(node)',start)
    old=original[start:end]
    if "edge=np.column_stack([edge,np.concatenate(profile)]).astype(np.float32)" not in old:
        raise ValueError('Frozen profile assembly changed')
    new="""    # Same formulas and final float32 cast; store each batch directly.
    mmap_path=Path(frame['candidate_csv']).parent/'profile_feature_store.bin'
    assembled=np.memmap(mmap_path,dtype=np.float32,mode='w+',shape=(len(ep),len(EDGE_NAMES)+len(PROFILE_NAMES)))
    assembled[:,:len(EDGE_NAMES)]=edge
    del edge
    for start in range(0,len(ep),128):
        check_stop()
        if (start//128)%16==0:dump(Path(frame['candidate_csv']).parent/'feature_activity.json',dict(tag=frame['key'],completed_edges=start,total_edges=len(ep),updated_unix=time.time()))
        ai=a[start:start+128];bi=b[start:start+128]
        assembled[start:start+128,len(EDGE_NAMES):]=profiles(volume,points[ai],points[bi],np.sqrt(local_radius[ai]*local_radius[bi]),(background[ai]+background[bi])/2,np.sqrt(noise[ai]*noise[bi]))
    assembled.flush()
    edge=assembled
"""
    return original[:start]+new+original[end:]


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def write_csv(path,fields,rows):
    # Fixed gzip mtime makes content identical across retries.
    import io
    with Path(path).open('wb') as file:
        with gzip.GzipFile(filename='',mode='wb',fileobj=file,mtime=0) as compressed:
            with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as text:
                writer=csv.writer(text);writer.writerow(fields);writer.writerows(rows)


def allow_tree(folder,allowed):
    for p in folder.rglob('*'):
        if p.is_file():allowed.add(str(p.resolve()))


def verify_census(entry,census,plan_sha):
    folder=census/entry['key'];receipt=read_json(folder/'completion.json')
    if receipt['key']!=entry['key'] or receipt['plan_sha256']!=plan_sha or receipt['returncode']!=0:
        raise ValueError('Census receipt binding differs')
    if receipt['raw_sha256']!=entry['raw_sha256'] or receipt['baseline_sha256']!=entry['current_baseline_sha256']:
        raise ValueError('Census source binding differs')
    if receipt['argv'][-2:]!=['all','all']:
        raise ValueError('Ledger was count limited')
    for name,digest in receipt['output_sha256'].items():
        if Path(name).name!=name or sha(folder/name)!=digest:raise ValueError('Census output differs: '+name)
    return receipt


def verify_sources(plan):
    for path,digest in plan['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('Feature source changed: '+path)


def extract(entry,census_receipt,folder,ff,build,allowed,chunk_rows,level):
    work=folder/'work';work.mkdir()
    for name in ('cores.csv','consistent_confidence.csv','candidates.csv','frame_features.json','profile_feature_store.bin'):
        allowed.add(str((work/name).resolve()))
    with Path(entry['current_baseline_csv']).open(newline='') as stream:base=list(csv.DictReader(stream))
    ledger=Path(census_receipt['ledger_path'])
    with ledger.open(newline='') as stream:cores=list(csv.DictReader(stream))
    if len(base)<2 or not cores:raise ValueError('Frozen feature formula requires >=2 baseline cells and a nonempty ledger')
    ok,slices=cv2.imreadmulti(entry['raw'],flags=cv2.IMREAD_UNCHANGED)
    if not ok:raise ValueError('Could not load TIFF')
    volume=np.stack(slices);del slices
    shape=np.array(volume.shape)
    if shape.tolist()!=census_receipt['census']['raw_shape']:raise ValueError('Census image shape differs')
    candidate_volume=volume.astype(np.float32);confidence=[]
    for i,row in enumerate(cores):
        row['entry_id']=str(i);row['seed_id']=f"{entry['raw_sha256']}:{row['seed_x']}:{row['seed_y']}:{row['seed_z_raw']}"
        seed=np.array([int(row[k]) for k in ('seed_z_raw','seed_y','seed_x')])
        sample=ff.offsets(float(row['best_sigma_xy']),7)+seed
        sample=sample[np.all((sample>=0)&(sample<shape),axis=1)]
        mean=float(candidate_volume[tuple(sample.T)].astype(float).mean());peak=float(candidate_volume[tuple(seed)])
        bg=float(row['local_background']);noise=float(row['local_noise_sigma'])
        if noise<=0:raise ValueError('Invalid census noise')
        confidence.append(dict(entry_id=i,core_id=row['seed_id'],seed_intensity=peak,raw_core_mean=mean,raw_core_voxels=len(sample),local_background_exported=bg,local_noise_sigma_exported=noise,core_mean_snr_with_exported_noise=(mean-bg)/noise,seed_intensity_snr_with_exported_noise=(peak-bg)/noise))
    del candidate_volume
    corepath=work/'cores.csv';confpath=work/'consistent_confidence.csv'
    for path,rows in ((corepath,cores),(confpath,confidence)):
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    points,bi,li,x,context,ep,edges,k=ff.make_features(base,cores,confidence,shape.tolist())
    del ep,edges
    if len(points)!=census_receipt['census']['unique_graph_candidates']:raise ValueError('Candidate union lost nodes')
    path=work/'candidates.csv'
    ff.save(path,['candidate_id','frame_index','local_index','x','y','z','ledger_row_1based','original_row_1based']+ff.FEATURES,([i,0,i,*points[i],int(li[i]+1) if li[i]>=0 else -1,int(bi[i]+1) if bi[i]>=0 else -1,*x[i]] for i in range(len(points))))
    context_values=dict(zip(ff.FRAME_FEATURES,context.tolist()))
    frame=dict(key=entry['key'],frame_index=entry['frame_index'],candidate_csv=str(path),source_cores=str(corepath),source_confidence=str(confpath),source_original=entry['current_baseline_csv'],raw=entry['raw'],context_features=context_values)
    del points,bi,li,x,base,cores,confidence
    gc.collect();t=time.monotonic()
    data=build.frame_inputs(frame,dict(candidate_features=ff.FEATURES),volume)
    profile_seconds=time.monotonic()-t;del volume
    names=ff.FEATURES+build.EXTRA_NODE_NAMES;edge_names=build.EDGE_NAMES+ff.PROFILE_NAMES
    if (len(names),len(edge_names),len(context))!=(27,156,19):raise ValueError('Feature schema changed')
    if not np.isfinite(context).all() or not np.isfinite(data['node']).all():raise ValueError('Nonfinite features')
    metadata=folder/'nodes.csv.gz';nodepath=folder/'node_features.npy';endpointpath=folder/'edge_endpoints.npy'
    allowed.update(str(p.resolve()) for p in (metadata,nodepath,endpointpath))
    write_csv(metadata,NODE_META,([int(data['ids'][i]),*data['raw'][i],int(data['original'][i]),int(data['original_rows'][i])] for i in range(len(data['ids']))))
    np.save(nodepath,data['node'],allow_pickle=False);np.save(endpointpath,data['endpoints'],allow_pickle=False)
    if not np.array_equal(np.load(nodepath,allow_pickle=False),data['node']):raise ValueError('Node storage changed values')
    if not np.array_equal(np.load(endpointpath,allow_pickle=False),data['endpoints']):raise ValueError('Endpoint storage changed values')
    store,record=write_feature_store(data['edge'],folder/'edge_features',edge_names,chunk_rows,level)
    allow_tree(folder/'edge_features',allowed)
    checked=0
    for start,chunk in iter_feature_chunks(store):
        # Compare bytes, preserving signed zero as well as every float32 bit.
        if chunk.tobytes()!=np.asarray(data['edge'][start:start+len(chunk)],dtype='<f4',order='C').tobytes():raise ValueError('Feature chunk roundtrip changed bits')
        checked+=len(chunk)
    if checked!=len(data['edge']):raise ValueError('Incomplete edge verification')
    source_intermediate_sha={p.name:sha(p) for p in (corepath,confpath,path)}
    result=dict(storage_format='g2_lossless_numeric_graph_v1',key=entry['key'],frame_index=entry['frame_index'],node_csv=str(metadata),node_sha256=sha(metadata),node_features_npy=str(nodepath),node_features_sha256=sha(nodepath),edge_endpoints_npy=str(endpointpath),edge_endpoints_sha256=sha(endpointpath),edge_store=str(store),edge_sha256=sha(store),node_feature_names=names,edge_feature_names=edge_names,frame_features=[context_values[k] for k in ff.FRAME_FEATURES],candidates=len(data['node']),edges=len(data['edge']),raw=entry['raw'],raw_sha256=entry['raw_sha256'],source_original=entry['current_baseline_csv'],source_original_sha256=entry['current_baseline_sha256'],current_baseline_csv=entry['current_baseline_csv'],current_baseline_sha256=entry['current_baseline_sha256'],edge_array_sha256=record['array_sha256'])
    timing=dict(profile_seconds=profile_seconds,raw_edge_bytes=int(data['edge'].nbytes),compressed_edge_bytes=sum(c['encoded_bytes'] for c in record['chunks']),all_edge_values_bitwise_verified=True,node_values_verified=True,source_intermediate_sha256=source_intermediate_sha)
    data['edge']._mmap.close();del data;gc.collect()
    shutil.rmtree(work)
    return result,timing


def verify_completed(folder,entry,plan_sha):
    record=read_json(folder/'completion.json')
    if record['plan_sha256']!=plan_sha or record['entry']['key']!=entry['key']:raise ValueError('Completed graph binding differs')
    if record['entry']['raw_sha256']!=entry['raw_sha256'] or record['entry']['source_original_sha256']!=entry['current_baseline_sha256']:raise ValueError('Completed raw binding differs')
    for name,digest in record['output_sha256'].items():
        path=folder/name
        if not path.resolve().is_relative_to(folder.resolve()) or sha(path)!=digest:raise ValueError('Completed graph file differs: '+name)
    stored=record['entry']
    total=sum(len(chunk) for _,chunk in iter_feature_chunks(stored['edge_store']))
    if total!=stored['edges']:raise ValueError('Completed graph edge count differs')
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=DEFAULT_MANIFEST)
    parser.add_argument('--census',type=Path,default=CENSUS)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--keys',nargs='+',help='Diagnostic subset only; omit for all manifest frames')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--chunk-rows',type=int,default=8192)
    parser.add_argument('--compression-level',type=int,default=3)
    args=parser.parse_args()
    args.output=args.output.resolve();args.manifest=args.manifest.resolve();args.census=args.census.resolve()
    if args.prepare_only and args.verify_only:parser.error('Choose one mode')
    if args.chunk_rows<1 or not 0<=args.compression_level<=9:parser.error('Invalid chunk settings')
    manifest=read_json(args.manifest);entries=manifest['frames']
    if not entries or len({e['key'] for e in entries})!=len(entries):raise ValueError('Empty or duplicate scope')
    if args.keys:
        if len(set(args.keys))!=len(args.keys) or not set(args.keys)<={e['key'] for e in entries}:raise ValueError('Unknown or duplicate key')
        entries=[e for e in entries if e['key'] in args.keys]
    for e in entries:
        if not re.fullmatch(r'pos[0-9]+_f[0-9]+',e['key']) or {'annotations','gt_count','targets','instance_index'}.intersection(e):raise ValueError('Invalid raw manifest')
    census_plan=args.census/'census_plan.json'
    if sha(census_plan)!=CENSUS_PLAN_SHA:raise ValueError('Frozen census plan differs')
    original=(SHARED/'build_inputs.py').read_text();derived=derive_builder(original)
    args.output.mkdir(parents=True,exist_ok=True);source=args.output/'source';source.mkdir(exist_ok=True)
    derived_path=source/'build_inputs_memmap.py'
    if derived_path.exists() and derived_path.read_text()!=derived:raise ValueError('Stored derived code differs')
    if not derived_path.exists():
        derived_path.write_text(derived)
        (source/'build_inputs_memmap.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),derived.splitlines(True),fromfile=str(SHARED/'build_inputs.py'),tofile=str(derived_path))))
    source_paths=[Path(__file__),Path(__file__).with_name('g2_numeric_feature_store.py'),Path(__file__).with_name('census_g2_uncapped_candidates.py'),derived_path,STAGE/'fresh_features.py']+list(SHARED.glob('*.py'))
    plan=dict(schema='g2_uncapped_features_v1',manifest=str(args.manifest.resolve()),manifest_sha256=sha(args.manifest),census_plan=str(census_plan.resolve()),census_plan_sha256=CENSUS_PLAN_SHA,source_sha256={str(p.resolve()):sha(p) for p in sorted(source_paths)},selected_keys=[e['key'] for e in entries],scope='all_manifest_frames' if args.keys is None else 'explicit_diagnostic_subset',total_manifest_frames=len(manifest['frames']),selected_frames=len(entries),parallelism=1,profile_batch_edges=128,storage_chunk_rows=args.chunk_rows,compression_level=args.compression_level,storage_format='g2_lossless_numeric_graph_v1',no_gt_inputs=True,no_count_limit=True,all_graph_nodes_and_edges=True,feature_formulas='Frozen G2, actual uncapped candidate count retained. Only profile float32 assembly and final storage changed.',disk_policy='Stop before next frame if scratch plus worst-case output plus 512 MiB reserve will not fit. No skipped frames or dropped candidates.')
    plan_path=args.output/'feature_plan.json'
    if plan_path.exists():
        if read_json(plan_path)!=plan:raise ValueError('Plan changed; use another output directory')
    else:write_json(plan_path,plan)
    if args.prepare_only:
        print('Prepared only',plan_path,'frames',len(entries),flush=True);return
    # Import before the data-open audit hook so library resource loading is not mistaken for data input.
    sys.path.insert(0,str(SHARED));build=load_module('uncapped_build_inputs',derived_path)
    ff=load_module('uncapped_fresh_features',STAGE/'fresh_features.py');cv2.setNumThreads(1)
    allowed=[args.manifest,census_plan,plan_path]
    for e in entries:
        allowed.extend([e['raw'],e['current_baseline_csv']])
        allowed.extend((args.census/e['key']/name) for name in ('completion.json','ledger.csv','ledger.entries.csv'))
    reads,denied,allowed=install_read_guard(allowed)
    for p in (args.output/'source',):allow_tree(p,allowed)
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    plan_sha=sha(plan_path);completed=[];started=time.monotonic()
    names=dict(node=ff.FEATURES+build.EXTRA_NODE_NAMES,edge=build.EDGE_NAMES+ff.PROFILE_NAMES,frame=ff.FRAME_FEATURES)
    def progress(status):
        write_json(args.output/'manifest.json',dict(schema='g2_uncapped_features_v1',status=status,storage_format='g2_lossless_numeric_graph_v1',frames=[r['entry'] for r in completed],expected_frames=len(entries),completed_frames=len(completed),selected_keys=plan['selected_keys'],scope=plan['scope'],feature_names=names,node_dim=27,frame_dim=19,edge_dim=156,plan_sha256=plan_sha,no_gt_inputs=True,gt_annotation_reads=0,denied_reads=denied,elapsed_seconds=time.monotonic()-started))
    for e in entries:
        if STOP or (args.output/'STOP_REQUESTED').exists():progress('stopped_between_frames');return
        verify_sources(plan);verify_inputs(e)
        receipt=verify_census(e,args.census,CENSUS_PLAN_SHA)
        receipt['ledger_path']=str(args.census/e['key']/'ledger.entries.csv')
        final=args.output/e['key']
        if (final/'completion.json').exists():
            allow_tree(final,allowed);saved=verify_completed(final,e,plan_sha)
            if saved['census_receipt_sha256']!=sha(args.census/e['key']/'completion.json') or saved['census_ledger_sha256']!=receipt['output_sha256']['ledger.entries.csv']:
                raise ValueError('Completed graph census binding differs')
            completed.append(saved)
            print(e['key'],'verified existing',flush=True);continue
        if args.verify_only:continue
        if final.exists():raise ValueError('Incomplete final directory; inspect before retry: '+str(final))
        bound=receipt['census']['graph_cost_bound']['float32_edge_features_bytes_upper_bound']
        need=2*bound+128*1024**2+512*1024**2
        if shutil.disk_usage(args.output).free<need:
            write_json(args.output/'disk_wait.json',dict(key=e['key'],required_bytes=need,free_bytes=shutil.disk_usage(args.output).free,remaining_frames=len(entries)-len(completed)))
            progress('stopped_for_disk_space');print('Insufficient scratch/output space before',e['key'],flush=True);return
        attempt_root=args.output/'attempts'/e['key'];attempt_root.mkdir(parents=True,exist_ok=True)
        folder=attempt_root/f'{len(list(attempt_root.iterdir())):04d}';folder.mkdir()
        t=time.monotonic();start_reads=set(reads)
        try:
            print(e['key'],'building',receipt['census']['unique_graph_candidates'],'nodes',flush=True)
            result,timing=extract(e,receipt,folder,ff,build,allowed,args.chunk_rows,args.compression_level)
            verify_inputs(e);verify_census(e,args.census,CENSUS_PLAN_SHA);verify_sources(plan)
            if denied:raise ValueError('Undeclared data reads occurred')
            # Bind manifest paths to atomic final location before moving the directory.
            for key in ('node_csv','node_features_npy','edge_endpoints_npy','edge_store'):
                result[key]=str(final/Path(result[key]).relative_to(folder))
            output_hash={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
            record=dict(status='completed',plan_sha256=plan_sha,entry=result,timing=timing,elapsed_seconds=time.monotonic()-t,census_receipt_sha256=sha(args.census/e['key']/'completion.json'),census_ledger_sha256=receipt['output_sha256']['ledger.entries.csv'],process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),output_sha256=output_hash,no_gt_inputs=True,declared_data_reads=sorted(reads-start_reads),denied_reads=[])
            write_json(folder/'completion.json',record);folder.rename(final)
            allow_tree(final,allowed);completed.append(record);progress('running')
            print(e['key'],'completed',result['candidates'],'nodes',result['edges'],'edges',round(record['elapsed_seconds'],2),'seconds',flush=True)
        except BaseException as exc:
            write_json(folder/'failed.json',dict(key=e['key'],error=repr(exc),plan_sha256=plan_sha,elapsed_seconds=time.monotonic()-t,denied_reads=denied));progress('failed');raise
    progress('completed' if len(completed)==len(entries) else 'incomplete_verification')
    print('Verified feature frames',len(completed),'of',len(entries),flush=True)

if __name__=='__main__':main()
