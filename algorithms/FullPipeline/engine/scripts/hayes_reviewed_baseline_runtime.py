"""Run the pinned brightness and hierarchy tracker from one explicit reviewed frame.

Frame checkpoints and immutable event shards allow restart without repeating
completed inference. No future annotation is available to this worker.
"""
import argparse,copy,json,gzip,hashlib,os,signal,subprocess,sys,time,shutil
from pathlib import Path
import numpy as np,tifffile,yaml
import hayes_hierarchy_runtime as rt
from hayes_temporal_runtime import retry_io,canonical,digest_bytes
from hayes_tracking.assignment import solve_assignment as budgeted_assignment
from hayes_tracking.run_timing import Recorder, activate, current, span
from tiff_sequence_inputs import discover_frames

def write(path,value,stage='json_write'):
    with span(stage, events=False):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);rt.write_json(path,value)

def timed_sha(path):
    with span('hashing', events=False):
        return rt.sha(path)

def timed_digest(raw):
    with span('hashing', events=False):
        return digest_bytes(raw)

def archive_trace(source,path):
    """Archive and verify in bounded chunks; return the uncompressed hash.

    Source is preserved until the caller has a verified archive. An interrupted
    archive remains a .partial file and cannot masquerade as a complete shard.
    """
    source,path=Path(source),Path(path)
    partial=path.with_name(path.name+'.partial')
    expected=hashlib.sha256()
    with span('trace_compression'):
        with source.open('rb') as src, partial.open('wb') as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0) as dst:
                while chunk:=src.read(1024*1024):
                    expected.update(chunk);dst.write(chunk)
            raw.flush();os.fsync(raw.fileno())
    actual=hashlib.sha256()
    with span('trace_archive_verify'):
        with gzip.open(partial,'rb') as src:
            while chunk:=src.read(1024*1024):actual.update(chunk)
        if actual.digest()!=expected.digest():
            raise ValueError('Trace compression failed readback verification')
    partial.replace(path)
    return expected.hexdigest()

def run(args):
    if current() is not None:
        return _run(args)
    with Recorder(args.output/'timing') as recorder, activate(recorder):
        with span('baseline_total'):
            return _run(args)

def _run(args):
    if not np.isfinite(args.solver_seconds) or args.solver_seconds <= 0:
        raise ValueError('Solver time budget must be positive and finite')
    with span('configuration'):
        _,section,resources=rt.load_config(args.config)
    rt.solve_assignment=lambda parents,candidates,hypotheses,birth,death: budgeted_assignment(parents,candidates,hypotheses,birth,death,seconds=args.solver_seconds)
    with span('seed_read'):
        seed=json.loads(args.seed.read_text());start=int(seed['frame'])
    with span('input_discovery'):
        paths=retry_io(lambda:discover_frames(args.input_dir,start,args.end))
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    spacing=np.asarray(section['spacing_xyz'],float);settings=section['optimization']
    stamp=dict(config_sha256=timed_sha(args.config),seed_sha256=timed_sha(args.seed),
               runner_sha256=timed_sha(__file__),solver_seconds=args.solver_seconds,start=start,end=args.end,
               input_directory=str(args.input_dir.resolve()),trace_level=getattr(args,'trace_level','full'),
               resources={k:dict(path=str(v),sha256=timed_sha(v)) for k,v in resources.items()})
    stamp_path=out/'run_inputs.json'
    if stamp_path.exists() and json.loads(stamp_path.read_text())!=stamp:
        old=json.loads(stamp_path.read_text())
        allowed={'solver_seconds'}
        if (not args.resume_budget_only or args.solver_seconds <= old.get('solver_seconds',120.)
                or any(old.get(k)!=stamp.get(k) for k in (set(old)|set(stamp))-allowed)):
            raise ValueError('Run inputs changed beyond the explicitly allowed solver budget continuation')
        history=out/'resume_provenance';history.mkdir(exist_ok=True)
        evidence=dict(old_inputs=old,new_inputs=stamp,existing_checkpoints={p.name:timed_sha(p) for p in sorted(p for p in (out/'checkpoints').glob('*.json') if not p.name.startswith('._'))},
                      rationale='Only wall time budget increases; same candidate costs, objective and geometric constraints.',created=time.time())
        write(history/f'budget_resume_{int(time.time())}.json',evidence)
    write(stamp_path,stamp)
    manifest=dict(schema=rt.SCHEMA,status='running',method='Reviewed boundary then pinned Cell Lumen hierarchy perturbation',
        coordinate_system=dict(order='xyz',units='raw_voxel',spacing_xyz=spacing.tolist(),
                               spacing_units='relative XY pixels, not micrometers'),
        events_file='events.jsonl',lineage_file='lineage.json',frames=[],input_directory=str(args.input_dir),
        start=start,end=args.end,config_path=str(args.config),config_sha256=timed_sha(args.config),
        code_sha256=timed_sha(resources['runtime']),resources=stamp['resources'],
        gt_reads=1,manual_initialization=True,initialization=seed,solver_seconds=args.solver_seconds,
        driver_sha256=timed_sha(__file__),continuation_provenance='resume_provenance',
        future_gt_reads=0,nn_training=False,ml_enabled=False,settings=settings,trace_scope=stamp['trace_level'],
        detector_mode='native_brightness_only',created_unix=time.time(),
        limitations=['Only the first frame is supplied by the user; later frames are predictions.',
                     'This is the initial hierarchy pass; subsequent joint refinement is a separate recorded stage.',
                     'Decision traces retain complete candidates and pull summaries; full traces also retain every perturbation. Short native detection retries are not learning.'])
    nc=out/'brightness_config.yaml'
    resolved=rt.brightness_config(yaml.safe_load(resources['source_config'].read_text()))
    nc.write_text(yaml.safe_dump(resolved,sort_keys=False))
    manifest['brightness_config_sha256']=timed_sha(nc)
    lineage=dict(schema=rt.SCHEMA,coordinate_system=manifest['coordinate_system'],gt_reads=1,
                 initialization=seed,frames=[],edges=[],decisions=[])
    previous=[];serial=1
    try:
        for i,(f,path) in enumerate(paths.items()):
            with span('frame_total', frame=f):
                rt.check_cancelled()
                checkpoint=out/'checkpoints'/f'f{f:04}.json'
                shard=out/'trace'/f'f{f:04}.jsonl.gz'
                image_hash=retry_io(lambda:timed_sha(path))
                with span('image_validation'):
                    with tifffile.TiffFile(path) as check:
                        shape=check.series[0].shape
                        if len(shape)!=3 or shape[0]<2:
                            raise ValueError('Raw TIFF is not a readable complete 3D stack: '+str(path))
                if checkpoint.exists():
                    with span('checkpoint_read'):
                        cp=json.loads(checkpoint.read_text())
                    if cp['image_sha256']!=image_hash or timed_sha(shard)!=cp['events_sha256']:
                        raise ValueError('Changed frame checkpoint')
                    record=dict(cp['frame_record'], checkpoint_reused=True, detections_reused=True);previous=cp['cells'];serial=cp['next_id']
                    edges=cp['edges'];decision=cp['decision']
                    print(json.dumps(dict(stage='resumed',frame=f)),flush=True)
                else:
                    fd=out/'segmentation'/f'f{f:04}';fd.mkdir(parents=True,exist_ok=True)
                    csvpath=fd/'cells.csv';log=fd/'native.log';detpath=fd/'detections.json'
                    native_receipt=fd/'parsed_receipt.json'
                    command=[str(resources['binary']),'--cell-lumen',str(path),str(fd),str(nc),str(csvpath)]
                    native_reused=native_receipt.exists()
                    if native_reused:
                        dr=json.loads(native_receipt.read_text())
                        if (dr['image_sha256']!=image_hash or dr['config_sha256']!=timed_sha(nc)
                            or timed_sha(csvpath)!=dr['csv_sha256'] or timed_sha(log)!=dr['log_sha256']):
                            raise ValueError('Changed native detection checkpoint')
                        with span('detection_parse', reused=native_reused):
                            candidates,zscale=rt.read_native_csv(csvpath,log.read_text(),f)
                    else:
                        if (fd/'primary_attempt').exists():
                            raise ValueError('Incomplete native attempt requires review, preserved in '+str(fd))
                        print(json.dumps(dict(stage='segmentation',frame=f,end=args.end)),flush=True)
                        with span('native_detection_process'):
                            with log.open('w') as h:
                                p=subprocess.Popen(command,stdout=h,stderr=subprocess.STDOUT)
                                rt._CHILD=p
                                while p.poll() is None:
                                    rt.check_cancelled();time.sleep(.2)
                                rt._CHILD=None
                            if p.returncode:raise RuntimeError('Native detection failed; see '+str(log))
                        with span('detection_parse', reused=native_reused):
                            candidates,zscale=rt.read_native_csv(csvpath,log.read_text(),f)
                        write(native_receipt,dict(image_sha256=image_hash,config_sha256=timed_sha(nc),
                              csv_sha256=timed_sha(csvpath),log_sha256=timed_sha(log)))
                    write(detpath,dict(frame=f,cells=candidates,native_z_scale=zscale))
                    with span('image_metadata_read'):
                        with tifffile.TiffFile(path) as tf:shape=list(tf.series[0].shape)
                    record=dict(frame=f,image_path=str(path),image_sha256=image_hash,shape_zyx=shape,
                        detections_path=str(detpath.relative_to(out)),detection_sha256=timed_sha(detpath),
                        native_csv=str(csvpath.relative_to(out)),native_csv_sha256=timed_sha(csvpath),
                        native_log=str(log.relative_to(out)),native_log_sha256=timed_sha(log),
                        native_z_scale=zscale,command=command,detections_reused=native_reused,checkpoint_reused=False)
                    # Original Trace emits the exact runtime schema; gzip only after readback.
                    td=out/'trace_work'/f'f{f:04}';td.mkdir(parents=True,exist_ok=True)
                    previous_attempt=td/'events.jsonl'
                    if previous_attempt.exists():
                        preserved=out/'failed_trace_attempts'/f'f{f:04}_{int(time.time())}.jsonl.gz'
                        preserved.parent.mkdir(exist_ok=True)
                        archive_trace(previous_attempt,preserved)
                        previous_attempt.unlink()
                    trace=rt.Trace(td,stamp['trace_level'])
                    try:
                        if i==0:
                            previous=copy.deepcopy(seed['cells']);serial=len(previous)+1;edges=[];decision=None
                            for cell in previous:
                                trace.emit(frame=f,cell_id=cell['cell_id'],kind='initialization',
                                    hypothesis_id='reviewed_boundary',previous=[],proposed=[cell],accepted=[cell],
                                    cost_before=None,cost_after=None,terms={},decision='accepted',
                                    reason='User supplied reviewed boundary. This frame was not inferred.')
                        else:
                            with span('image_read'):
                                volume=retry_io(lambda:tifffile.imread(path))
                            previous,edges,serial,decision=rt.track_frame(volume,previous,candidates,f,
                                trace,settings,spacing,serial)
                            del volume
                    finally:trace.close()
                    shard.parent.mkdir(exist_ok=True)
                    uncompressed_hash=archive_trace(td/'events.jsonl',shard)
                    (td/'events.jsonl').unlink();td.rmdir()
                    cp=dict(frame=f,frame_record=record,image_sha256=image_hash,cells=previous,edges=edges,
                            decision=decision,next_id=serial,events_sha256=timed_sha(shard),
                            events_uncompressed_sha256=uncompressed_hash,event_count=trace.seq)
                    write(checkpoint,cp,stage='checkpoint_write')
                manifest['frames'].append(record)
                lineage['frames'].append(dict(frame=f,cells=previous));lineage['edges'].extend(edges)
                if decision:lineage['decisions'].append(decision)
                write(out/'lineage.json',lineage);write(out/'manifest.json',manifest)
                print(json.dumps(dict(stage='tracking_committed',frame=f,end=args.end,cells=len(previous))),flush=True)
        # Offset-index Studio expects plain JSONL. Only one concatenated copy is needed.
        with span('final_events_assembly'):
            seq=0
            with (out/'events.jsonl').open('w') as dest:
                for f in paths:
                    with gzip.open(out/'trace'/f'f{f:04}.jsonl.gz','rt') as src:
                        for line in src:
                            event=json.loads(line);event['seq']=seq;seq+=1
                            dest.write(json.dumps(event,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        manifest.update(status='complete',event_count=seq,events_sha256=timed_sha(out/'events.jsonl'),
                        lineage_sha256=timed_sha(out/'lineage.json'),completed_unix=time.time())
        write(out/'manifest.json',manifest)
        write(out/'prediction_seal.json',dict(status='complete',schema=rt.SCHEMA,gt_reads=1,
              future_gt_reads=0,manual_initialization=True,manifest_sha256=timed_sha(out/'manifest.json'),
              events_sha256=manifest['events_sha256'],lineage_sha256=manifest['lineage_sha256']))
    except BaseException as e:
        manifest.update(status='failed',error=str(e))
        write(out/'manifest.json',manifest);raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('config','seed','input-dir','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--end',type=int,required=True)
    p.add_argument('--solver-seconds',type=float,default=120.)
    p.add_argument('--resume-budget-only',action='store_true')
    p.add_argument('--trace-level',choices=('full','decisions'),default='full')
    args=p.parse_args()
    signal.signal(signal.SIGTERM,rt.cancel);signal.signal(signal.SIGINT,rt.cancel)
    run(args)
