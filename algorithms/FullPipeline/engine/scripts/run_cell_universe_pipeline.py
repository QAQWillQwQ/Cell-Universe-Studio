#!/usr/bin/env python3
"""Execute the complete development algorithm from one portable dispatch YAML.

Algorithm resources are rooted at an explicit/discovered C++ installation,
never the YAML directory. prepare freezes code, backend, parameters, calibration
and raw inputs before a detached serial run. Prediction CSV is delivered only
after every requested stage and installed Studio import validation completes.
"""
from pathlib import Path
import argparse,csv,hashlib,importlib.util,json,math,os,re,shutil,signal,subprocess,sys,time,traceback
import yaml
from full_pipeline_review import (validate_jobs, freeze_profile_chain, prepare_job_inputs,
    evaluate_job, dependency_gate)
from full_pipeline_quality import stage_quality_gate, pipeline_quality_report, scan_statuses
SCHEMA='cell_universe_full_pipeline_v1'
STAGES=('temporal','joint','texture','family','transient','supported','ownership','evidence')
EXPERIMENTS=Path(os.environ.get('CELLUNIVERSE_STUDIO_SESSION_DIR') or '/Volumes/T9/🦠Cell Universe/🟣Output/1️⃣🧪Experiment🔬')
CHILD=None

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def mounted(destination=None):
    # Check the actual volume before creating output directories. A detached
    # external drive must never silently redirect writes to the system disk.
    destination = destination or os.environ.get('CELLUNIVERSE_STUDIO_SESSION_DIR') or '/Volumes/T9'
    parts = Path(destination).resolve().parts
    if parts[:2] != ('/', 'Volumes'):
        return
    if len(parts) < 3:
        raise ValueError('Choose a folder on a volume')
    volume = Path(*parts[:3])
    for delay in (0,1,2,4,8):
        if delay:time.sleep(delay)
        if volume.is_mount():return
    raise OSError(f'{volume.name} is unavailable. Reconnect the selected volume.')

def write(path,value):
    path=Path(path)
    if path.is_relative_to('/Volumes'):mounted(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def resolve(value,cpp):
    prefix='celluniverse://'
    if not isinstance(value,str) or not value.startswith(prefix):
        raise ValueError('Algorithm resource must use celluniverse://')
    rel=Path(value[len(prefix):])
    if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe algorithm resource')
    path=Path(cpp)/rel
    if not path.is_file():raise FileNotFoundError(path)
    return path

def read_config(path,cpp):
    config=yaml.safe_load(Path(path).read_text())
    if not isinstance(config,dict) or config.get('schema')!=SCHEMA:raise ValueError('Unsupported pipeline YAML')
    if config.get('execution',{}).get('max_parallel')!=1:raise ValueError('This runner requires serial quality-first execution')
    if config.get('initialization','automatic')!='automatic':raise ValueError('This dispatch currently supports automatic initialization only')
    for key in ('runner','baseline_runner','baseline_profile','final_profile'):resolve(config[key],cpp)
    if resolve(config['runner'],cpp).name!=Path(__file__).name:raise ValueError('YAML runner binding mismatch')
    if config.get('session_inputs_required'):
        missing = [k for k in ('python', 'output_root', 'jobs') if not config.get(k)]
        missing += ['export.' + k for k in ('schema_csv', 'studio_source')
                    if not config.get('export', {}).get(k)]
        if missing:
            raise ValueError('Choose this algorithm in Studio or provide the batch settings: '
                             + ', '.join(missing))
    output=Path(config['output_root'])
    if not output.is_absolute() or EXPERIMENTS.resolve() not in output.resolve().parents:raise ValueError('Outputs must stay under the selected run storage')
    if not re.fullmatch(r'[A-Za-z0-9_.]+',str(config['run_tag'])):raise ValueError('Unsafe run tag')
    names=[]
    for job in config['jobs']:
        name=job['name'];names.append(name)
        if not re.fullmatch(r'[A-Za-z0-9_]+',name):raise ValueError('Unsafe job name')
        if type(job['start']) is not int or job['start']<0:raise ValueError('Invalid start frame')
        if job['end']!='last' and (type(job['end']) is not int or job['end']<job['start']):raise ValueError('Invalid end frame')
        for key in ('input_dir','delivery_dir'):
            if not Path(job[key]).is_absolute():raise ValueError('Dataset and delivery paths must be absolute')
    if not names or len(set(names))!=len(names):raise ValueError('Missing or duplicate jobs')
    validate_jobs(config)
    return config

def discover(job, selection_audit=None):
    from tiff_sequence_inputs import select_frames
    files, excluded = select_frames(job['input_dir'])
    if selection_audit is not None:
        selection_audit.extend(excluded)
    end=max(files) if job['end']=='last' and files else job['end']
    if not isinstance(end,int):raise ValueError('No TIFF frames')
    wanted=list(range(job['start'],end+1))
    missing=set(wanted)-set(files)
    if missing:raise ValueError('Missing TIFF frames: '+str(sorted(missing)))
    return [(f,files[f]) for f in wanted]

def snapshot_files(cpp, config=None):
    """Collect code and resources, excluding macOS AppleDouble metadata."""
    cpp=Path(cpp)
    files=list((cpp/'scripts').rglob('*.py'))+list((cpp/'config/experimental').glob('*.yaml'))+list((cpp/'config/Yaml_Cell_Illuminate').glob('*.yaml'))+list((cpp/'runtime/cell_lumen_g2_expanded108_s300r300/native').glob('*'))
    # Historical profiles use the compatibility directories above. New profiles
    # can bind canonical YAMLs directly, even when nested several stages deep.
    canonical_profiles = set()
    pending = [config]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif (isinstance(value, str) and value.startswith('celluniverse://config/Algorithm_Yaml/')
              and value.endswith('.yaml')):
            profile = resolve(value, cpp)
            if profile not in canonical_profiles:
                canonical_profiles.add(profile)
                pending.append(yaml.safe_load(profile.read_text()))
    files.extend(canonical_profiles)
    return [src for src in sorted(set(files)) if src.is_file() and '__pycache__' not in src.parts
            and not any(part.startswith('._') for part in src.relative_to(cpp).parts)]

def studio_frame_calibration(source):
    """Use the TIFF reader shipped in this Studio, including offline packages."""
    module_path = Path(source) / 'celluniverse_napari_app/datasets/voxel_calibration.py'
    if not module_path.is_file():
        raise ValueError(f'The selected Studio lacks its TIFF calibration reader: {module_path}')
    spec = importlib.util.spec_from_file_location('_studio_tiff_calibration', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, 'FrameVoxelCalibration'):
        raise ValueError(f'The Studio TIFF calibration reader is incompatible: {module_path}')
    return module.FrameVoxelCalibration

def prepare(config_path,cpp):
    cpp=Path(cpp).resolve();config_digest=sha(config_path);cfg=read_config(config_path,cpp);root=Path(cfg['output_root'])
    mounted(root)
    if (root/'source_receipt.json').exists() or (root/'run_state.json').exists():raise FileExistsError('Already prepared or started; choose a new output root')
    root.mkdir(parents=True,exist_ok=True);frozen=root/'source_snapshot/C++'
    records={}
    for src in snapshot_files(cpp, cfg):
        dest=frozen/src.relative_to(cpp);before=sha(src)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():raise FileExistsError(dest)
        shutil.copy2(src,dest)
        if sha(src)!=before or sha(dest)!=before:raise ValueError('Source changed during freeze')
        records[str(src.relative_to(cpp))]=dict(sha256=before,bytes=dest.stat().st_size)
    # Only header and calibration values enter the export template; no GT bodies.
    schema=Path(cfg['export']['schema_csv']);target=root/'inputs/export_calibration.csv';target.parent.mkdir(exist_ok=True)
    with schema.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;row=next(reader)
    from pipeline_voxel_calibration import freeze_acquisition_profile, acquisition_metric
    metric = acquisition_metric(cfg)
    spacing = cfg.get('voxel_spacing_xyz')
    axes = ('voxel_size_x', 'voxel_size_y', 'voxel_size_z')
    source = cfg.get('voxel_calibration_source')
    frame_check = studio_frame_calibration(cfg['export']['studio_source']) if source else None
    frame_metric = metric
    if source == 'preset':
        preset = yaml.safe_load(resolve(cfg['baseline_profile'], cpp).read_text())
        frame_metric = preset['hayes_demo']['spacing_xyz']
    if source in ('relative','preset'):
        calibration = {'voxelDisplayRatioXYZ': ':'.join(str(float(v)) for v in frame_metric)}
    else:
        calibration = dict(zip(axes, spacing)) if spacing is not None else {key: row[key] for key in axes}
        if any(not math.isfinite(float(v)) or float(v)<=0 for v in calibration.values()):raise ValueError('Invalid voxel calibration')
    if source:
        calibration['voxelCalibrationSource'] = source
    fields = list(dict.fromkeys([*fields, *calibration]))
    with target.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerow(calibration)
    jobs=[];evaluation_plan={};auxiliary_files={}
    for original_job in cfg['jobs']:
        job=dict(original_job,initialization=original_job.get('initialization',cfg.get('initialization','automatic')))
        job,evaluation,files=prepare_job_inputs(job,root,sha,write)
        auxiliary_files.update(files)
        if evaluation:evaluation_plan[job['name']]=evaluation
        selection_audit=[]
        images=discover(job,selection_audit)
        import tifffile
        raw=[]
        voxel_check = frame_check(frame_metric, source) if frame_check else None
        for frame,p in images:
            with tifffile.TiffFile(p) as tf:
                shape=list(tf.series[0].shape)
                if len(shape)!=3 or min(shape)<2:raise ValueError('Invalid 3D TIFF: '+str(p))
                if voxel_check:
                    voxel_check.check(tf, p, frame)
            raw.append(dict(frame=frame,path=str(p),bytes=p.stat().st_size,sha256=sha(p),shape_zyx=shape))
        jobs.append(dict(job, end=images[-1][0],raw_images=raw,input_selection=selection_audit))
    os.environ['CELLUNIVERSE_CPP_ROOT']=str(frozen);sys.path.insert(0,str(frozen/'scripts'))
    import hayes_hierarchy_runtime as rt
    _,section,resources=rt.load_config(resolve(cfg['baseline_profile'],frozen),frozen)
    from final_volume_review import freeze_calibration
    calibration_binding,calibration_files=freeze_calibration(cfg,cpp,root,section['optimization'],resolve)
    auxiliary_files.update(calibration_files)
    import hayes_evidence_runtime as evidence,hayes_ownership_runtime as ownership,hayes_supported_center_runtime as supported
    import hayes_transient_runtime as transient,hayes_family_pose_runtime as family,hayes_texture_runtime as texture,hayes_joint_runtime as joint
    baseline_profile = cfg['baseline_profile']
    calibrated = {}
    if metric is not None:
        baseline_profile, calibrated = freeze_acquisition_profile(resolve(baseline_profile, frozen),
            resources['source_config'], frozen, metric, sha)
        _, _, resources = rt.load_config(resolve(baseline_profile, frozen), frozen)
    final_profile,generated_profiles=freeze_profile_chain(cfg['final_profile'],frozen,
        cfg.get('temporal_reference_policy','legacy'),resolve,sha,
        baseline_binding=(cfg['baseline_profile'],baseline_profile) if calibrated else None)
    generated_profiles.update(calibrated)
    op=evidence.profile_parent(resolve(final_profile,frozen));sp=ownership.profile_parent(op)
    tr=supported.upstream_profile(sp);fp,_=transient.profile_input(tr);tp=family.read_profile(fp)
    joint.read_profile(texture.read_profile(tp)['upstream'])
    for rel,record in records.items():
        if sha(cpp/rel)!=record['sha256']:raise ValueError('Source changed before freeze completed')
    plan=dict(cfg,jobs=jobs,cpp_root=str(frozen),baseline_profile=baseline_profile,final_profile=final_profile,export=dict(cfg['export'],schema_csv=str(target)))
    if calibration_binding is not None:plan['volume_review_calibration']=calibration_binding
    write(root/'plan.json',plan)
    write(root/'evaluation_plan.json',evaluation_plan)
    auxiliary_files['evaluation_plan.json']=sha(root/'evaluation_plan.json')
    if sha(config_path)!=config_digest:raise ValueError('Dispatch YAML changed during snapshot')
    shutil.copyfile(config_path,root/'dispatch.yaml')
    if sha(root/'dispatch.yaml')!=config_digest or sha(config_path)!=config_digest:raise ValueError('Dispatch YAML changed during copy')
    write(root/'source_receipt.json',dict(schema='full_pipeline_snapshot_v1',created_unix=time.time(),
        files=records,generated_profiles=generated_profiles,auxiliary_files=auxiliary_files,config_sha256=sha(root/'dispatch.yaml'),plan_sha256=sha(root/'plan.json'),
        export_calibration_sha256=sha(target),raw_images_verified=True,
        resources={k:dict(path=str(v),sha256=sha(v)) for k,v in resources.items()},
        source_cpp=str(cpp),frozen_cpp=str(frozen),stable_release=False,future_gt_reads=0))
    return dict(status='prepared',output_root=str(root),jobs=[dict(name=j['name'],start=j['start'],end=j['end'],tiffs=len(j['raw_images'])) for j in jobs])

def verify_snapshot(root,job=None):
    receipt=json.loads((root/'source_receipt.json').read_text());cpp=root/'source_snapshot/C++'
    for rel,item in receipt['files'].items():
        if sha(cpp/rel)!=item['sha256']:raise ValueError('Frozen source changed: '+rel)
    for rel,item in receipt.get('generated_profiles',{}).items():
        if sha(cpp/rel)!=item['sha256']:raise ValueError('Generated profile changed: '+rel)
    for rel,digest in receipt.get('auxiliary_files',{}).items():
        if sha(root/rel)!=digest:raise ValueError('Frozen input changed: '+rel)
    for name,key in [('dispatch.yaml','config_sha256'),('plan.json','plan_sha256'),('inputs/export_calibration.csv','export_calibration_sha256')]:
        if sha(root/name)!=receipt[key]:raise ValueError('Frozen dispatch changed: '+name)
    for resource in receipt['resources'].values():
        if sha(resource['path'])!=resource['sha256']:raise ValueError('Resource changed')
    if job:
        if job.get('reuse_detection_binding'):
            binding=job['reuse_detection_binding'];cache=Path(job['reuse_detections'])
            if sha(cache/'manifest.json')!=binding['manifest_sha256'] or sha(cache/'prediction_seal.json')!=binding['seal_sha256']:raise ValueError('Native detection cache binding changed')
        for item in job['raw_images']:
            if sha(item['path'])!=item['sha256']:raise ValueError('Raw TIFF changed: '+item['path'])

def seal(folder):
    data=json.loads((folder/'prediction_seal.json').read_text())
    if data.get('status')!='complete' or data.get('lineage_sha256')!=sha(folder/'lineage.json'):raise ValueError('Incomplete stage '+str(folder))

def walk(value,path=''):
    if isinstance(value,dict):
        yield path,value
        for k,v in value.items():yield from walk(v,path+'/'+str(k))
    elif isinstance(value,list):
        for i,v in enumerate(value):yield from walk(v,path+'/'+str(i))

def audit_baseline_timing(base):
    # An explicit recovery overlay supplies only this new validator. Scientific
    # modules continue to import from the original frozen runtime package.
    path=Path(__file__).parent/'hayes_tracking/timing_completion.py'
    spec=importlib.util.spec_from_file_location('_celluniverse_timing_completion',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.audit_timing_completion(base)

def quality_gate(base):
    failures=[];warnings=[];scored=attempted=0;rejected=unneeded=0;cached=cached_rejected=cached_unneeded=0
    for p in sorted(p for p in (base/'scene_reviews').glob('*.json') if not p.name.startswith('._')):
        result=scan_statuses(p)
        failures.extend(result['execution_failures']);warnings.extend(result['evidence_warnings'])
        attempted+=result['attempted_model_results'];scored+=result['completed_model_results']
        rejected+=result['logically_rejected_comparisons'];unneeded+=result['logically_unneeded_model_results']
        cached+=result['cached_model_results'];cached_rejected+=result['cached_logically_rejected_comparisons'];cached_unneeded+=result['cached_logically_unneeded_model_results']
    timing=audit_baseline_timing(base)
    failures.extend(timing['execution_failures'])
    report=dict(execution_failures=failures,evidence_warnings=warnings,completed_model_results=scored,attempted_model_results=attempted,
                logically_rejected_comparisons=rejected,logically_unneeded_model_results=unneeded,cached_model_results=cached,
                cached_logically_rejected_comparisons=cached_rejected,cached_logically_unneeded_model_results=cached_unneeded,
                algorithm_execution_complete=not failures,all_requested_comparisons_scored=not failures and not warnings and scored==attempted,accuracy_verified=False,
                timing_audit=timing)
    write(base.parent/'baseline_quality_gate.json',report)
    if failures:raise RuntimeError('Incomplete algorithm computation; final export blocked')
    return report

def run_downstream(base,location,profile,state,*,reference_policy='legacy'):
    import hayes_temporal_runtime as temporal,hayes_joint_runtime as joint,hayes_texture_runtime as texture
    import hayes_family_pose_runtime as family,hayes_transient_runtime as transient
    import hayes_supported_center_runtime as supported,hayes_ownership_runtime as ownership,hayes_evidence_runtime as evidence
    from hayes_tracking.run_timing import span
    op=evidence.profile_parent(profile);sp=ownership.profile_parent(op);tr=supported.upstream_profile(sp)
    fp,_=transient.profile_input(tr);tp=family.read_profile(fp);jp=texture.read_profile(tp)['upstream']
    paths={n:location/n for n in STAGES}
    calls=[('temporal',lambda:temporal.run(base,paths['temporal'],reference_policy=reference_policy)),('joint',lambda:joint.refine(jp,base,paths['temporal'],paths['joint'])),
        ('texture',lambda:texture.refine(tp,base,paths['joint'],paths['texture'])),('family',lambda:family.refine(fp,base,paths['joint'],paths['texture'],paths['family'])),
        ('transient',lambda:transient.refine(tr,base,paths['temporal'],paths['family'],paths['transient'])),('supported',lambda:supported.refine(sp,paths['transient'],base,paths['supported'])),
        ('ownership',lambda:ownership.refine(op,paths['supported'],base,paths['ownership'])),('evidence',lambda:evidence.refine(profile,paths['ownership'],base,paths['evidence']))]
    for name,call in calls:
        state(stage=name)
        with span(name):call()
        seal(paths[name])
        with span(name+'_quality_validation'):stage_quality_gate(paths[name],sha,write)
    return paths['evidence']

def deliver(source,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    dest=folder/source.name
    for p in (dest,dest.with_suffix('.review.json')):
        if p.exists() or p.with_name(p.name+'.partial').exists():raise FileExistsError(p)
    for src,dst in [(source,dest),(source.with_suffix('.review.json'),dest.with_suffix('.review.json'))]:
        tmp=dst.with_name(dst.name+'.partial');shutil.copyfile(src,tmp)
        if sha(src)!=sha(tmp):raise ValueError('Copy validation failed')
        tmp.replace(dst)
    return dest

def verify_frozen_imports(cpp):
    for module_name,module in list(sys.modules.items()):
        if module_name in ('full_pipeline_review','full_pipeline_quality') or module_name.startswith(('hayes_','hayes_tracking')):
            path=getattr(module,'__file__',None)
            if path and not Path(path).resolve().is_relative_to((Path(cpp)/'scripts').resolve()):
                raise ValueError('Recovery imported a non-frozen algorithm module: '+module_name)

def prepare_baseline_resume(root,job,plan):
    """Authorize reuse of a sealed baseline; preserve the failed attempt first.

    This deliberately refuses partially existing downstream output. It is not
    a general checkpoint repair or permission to suppress a failed algorithm.
    """
    root=Path(root).resolve();loc=root/job['name'];base=loc/'baseline'
    if EXPERIMENTS.resolve() not in root.parents:
        raise ValueError('Recovery output must stay under the selected run storage')
    mounted();verify_snapshot(root,job)
    previous=json.loads((loc/'run_state.json').read_text())
    if previous.get('status')!='failed':raise ValueError('Only a failed, stopped job can resume its baseline')
    for name in (*STAGES,'anchored_final','final_volume_review','recorded_boundary_assignments','pipeline_quality_gate.json'):
        if (loc/name).exists():raise FileExistsError('Downstream output already exists; refusing mixed recovery: '+name)
    start=1 if job.get('initialization')=='reviewed_boundary' else job['start']
    filename=f"{job['name']}_f{start}_{job['end']}_FullPipeline_NeedsReview_{plan['run_tag']}.csv"
    for folder in (root/'Review_CSV',Path(job['delivery_dir'])):
        for target in (folder/filename,(folder/filename).with_suffix('.review.json')):
            if target.exists() or target.with_name(target.name+'.partial').exists():raise FileExistsError(target)
    sealed=json.loads((base/'prediction_seal.json').read_text())
    if sealed.get('status')!='complete':raise ValueError('Baseline is not sealed complete')
    bound={}
    for name in ('manifest','lineage','events'):
        path=base/(name+('.jsonl' if name=='events' else '.json'))
        bound[str(path.relative_to(root))]=sha(path)
        if sealed.get(name+'_sha256')!=sha(path):raise ValueError('Baseline seal differs: '+name)
    manifest=json.loads((base/'manifest.json').read_text());lineage=json.loads((base/'lineage.json').read_text())
    wanted=list(range(job['start'],job['end']+1))
    if (manifest.get('status')!='complete' or manifest.get('start')!=job['start'] or manifest.get('end')!=job['end']
            or [f['frame'] for f in manifest['frames']]!=wanted or [f['frame'] for f in lineage['frames']]!=wanted):
        raise ValueError('Baseline does not cover the exact requested range')
    cpp=Path(plan['cpp_root']);profile=resolve(plan['baseline_profile'],cpp);driver=resolve(plan['baseline_runner'],cpp)
    sources=manifest.get('scene_review',{}).get('sources',{})
    if (manifest.get('config_sha256')!=sha(profile) or Path(manifest['config_path']).resolve()!=profile.resolve()
            or sources.get(str(driver))!=sha(driver)
            or (manifest.get('driver_sha256') is not None and manifest['driver_sha256'] not in sources.values())):
        raise ValueError('Baseline algorithm provenance differs from frozen job')
    # driver_sha256 belongs to the reviewed baseline wrapper, while the outer
    # scene runner has its own entry in this sealed source map. Verify both.
    for path,digest in sources.items():
        if not Path(path).resolve().is_relative_to(cpp.resolve()) or sha(path)!=digest:
            raise ValueError('Baseline scene source differs from frozen job')
    if manifest.get('future_gt_reads')!=0:raise ValueError('Unexpected future GT access')
    expected_images={item['frame']:item for item in job['raw_images']}
    for item in manifest['frames']:
        expected=expected_images[item['frame']]
        if item.get('image_path')!=expected['path'] or item.get('image_sha256')!=expected['sha256']:
            raise ValueError('Baseline raw image binding differs from frozen job')
    if job.get('initialization')=='reviewed_boundary':
        seed=json.loads(Path(job['reviewed_boundary']['seed']).read_text())
        if seed['frame']!=job['start'] or lineage['frames'][0]['cells']!=seed['cells']:
            raise ValueError('Baseline initialization differs from reviewed boundary')
    timing=audit_baseline_timing(base)
    if timing['execution_failures']:raise RuntimeError('Baseline timing audit still has unhandled failures')
    verify_frozen_imports(cpp)
    attempts=loc/'resume_attempts';attempts.mkdir(exist_ok=True)
    index=1
    while (attempts/f'attempt_{index:04d}').exists():index+=1
    attempt=attempts/f'attempt_{index:04d}';attempt.mkdir()
    archive={}
    for name in ('run_state.json','baseline_quality_gate.json'):
        src=loc/name
        if src.exists():
            dst=attempt/('previous_'+name);before=sha(src);shutil.copyfile(src,dst)
            if sha(dst)!=before or sha(src)!=before:raise ValueError('Previous attempt changed during archive')
            archive[name]=dict(path=str(dst),sha256=before)
    for name in ('prediction_seal.json','timing/timing_summary.json','timing/timing_events.jsonl'):
        path=base/name;bound[str(path.relative_to(root))]=sha(path)
    overlay={str(path):sha(path) for path in (Path(__file__).resolve(),Path(__file__).parent/'hayes_tracking/timing_completion.py')}
    receipt=dict(schema='sealed_baseline_resume_v1',status='validated',created_unix=time.time(),job=job['name'],
        baseline=str(base),frames=wanted,baseline_files=bound,original_snapshot_sha256=sha(root/'source_receipt.json'),
        original_plan_sha256=sha(root/'plan.json'),overlay_sources=overlay,previous_attempt=archive,timing_audit=timing,
        baseline_recomputed=False,scientific_runtime=str(cpp),
        scope='Only orchestration and timing completion interpretation change; frozen scientific code and baseline evidence are reused unchanged.')
    write(attempt/'recovery_receipt.json',receipt)
    return attempt

def verify_baseline_resume(root,attempt):
    receipt=json.loads((attempt/'recovery_receipt.json').read_text())
    if sha(root/'source_receipt.json')!=receipt['original_snapshot_sha256'] or sha(root/'plan.json')!=receipt['original_plan_sha256']:
        raise ValueError('Recovery source binding changed')
    for relative,digest in receipt['baseline_files'].items():
        if sha(root/relative)!=digest:raise ValueError('Original baseline was modified during recovery: '+relative)
    for path,digest in receipt['overlay_sources'].items():
        if sha(path)!=digest:raise ValueError('Recovery implementation changed during execution')

def worker(root,name,*,resume_baseline=False):
    global CHILD
    plan=json.loads((root/'plan.json').read_text());job=next(j for j in plan['jobs'] if j['name']==name)
    cpp=Path(plan['cpp_root']);os.environ['CELLUNIVERSE_CPP_ROOT']=str(cpp);sys.path.insert(0,str(cpp/'scripts'))
    from hayes_tracking.run_timing import Recorder,activate,span
    loc=root/name;loc.mkdir(exist_ok=True);started=time.time()
    attempt=prepare_baseline_resume(root,job,plan) if resume_baseline else None
    def state(**values):write(loc/'run_state.json',dict(status='running',pid=os.getpid(),started_unix=started,time_unix=time.time(),**values))
    try:
        with Recorder((attempt if attempt is not None else loc)/'timing') as recorder,activate(recorder):
            with span('whole_pipeline'):
                state(stage='preflight')
                with span('preflight'):verify_snapshot(root,job)
                base=loc/'baseline'
                cmd=[sys.executable,'-B','-u',str(resolve(plan['baseline_runner'],cpp)),'--config',str(resolve(plan['baseline_profile'],cpp)),
                     '--input-dir',job['input_dir'],'--start',str(job['start']),'--end',str(job['end']),'--output',str(base),'--cpp-root',str(cpp),
                     '--trace-level',plan['execution'].get('trace_level','full'),'--solver-seconds',str(plan['execution'].get('solver_seconds',120.))]
                if job.get('initialization')=='reviewed_boundary':
                    cmd += ['--seed',job['reviewed_boundary']['seed'],'--seed-kind','reviewed',
                        '--seed-provenance',f"User reviewed frame {job['start']}; predict only later TIFF frames; earlier CSV copied unchanged at export"]
                if job.get('reuse_detections'):cmd += ['--reuse-detections',job['reuse_detections']]
                if resume_baseline:
                    state(stage='baseline_reused',recovery_receipt=str(attempt/'recovery_receipt.json'))
                else:
                    write(loc/'command.json',cmd);state(stage='baseline')
                with span('baseline_reuse' if resume_baseline else 'baseline_process'):
                    if resume_baseline:
                        verify_baseline_resume(root,attempt)
                    else:
                        run_baseline_process(cmd,state)
                with span('baseline_validation'):
                    seal(base);quality=quality_gate(base)
                    lineage=json.loads((base/'lineage.json').read_text())
                    if [f['frame'] for f in lineage['frames']]!=list(range(job['start'],job['end']+1)):raise ValueError('Incomplete baseline range')
                final=run_downstream(base,loc,resolve(plan['final_profile'],cpp),state,
                    reference_policy=plan.get('temporal_reference_policy','legacy'))
                if job.get('initialization')=='reviewed_boundary':
                    state(stage='reviewed_boundary_integration')
                    from hayes_reviewed_boundary_runtime import finalize
                    with span('reviewed_boundary_integration'):finalize(loc)
                    final=loc/'anchored_final';seal(final)
                    with span('reviewed_boundary_quality_validation'):stage_quality_gate(final,sha,write)
                with span('full_pipeline_quality_validation'):
                    stages=list(STAGES)+(['anchored_final'] if job.get('initialization')=='reviewed_boundary' else [])
                    full_quality=pipeline_quality_report(loc,quality,stages,sha,write)
                volume_binding = None
                final_settings = json.loads((base/'manifest.json').read_text())['settings']
                if final_settings.get('volume_sanity_review') is not None:
                    state(stage='final_volume_review')
                    from final_volume_review import run_final_volume_review, load_volume_review_links, WORK_FIELDS
                    volume_binding = run_final_volume_review(final/'lineage.json', base/'manifest.json',
                        final_settings, loc/'final_volume_review')
                    _, volume_summary = load_volume_review_links(volume_binding, final/'lineage.json', base/'manifest.json')
                    full_quality['final_volume_review'] = volume_summary
                    full_quality['all_requested_comparisons_scored'] &= volume_summary['all_requested_comparisons_scored']
                    full_quality['evidence_warnings'].extend(dict(stage='final_volume_review', **warning) for warning in volume_summary['evidence_warnings'])
                    for field in WORK_FIELDS:
                        full_quality[field] = full_quality.get(field, 0) + volume_summary[field]
                    write(loc/'pipeline_quality_gate.json', full_quality)
                state(stage='export_and_validation')
                with span('csv_export_validation'):
                    from export_hayes_studio_review import export
                    export_start=1 if job.get('initialization')=='reviewed_boundary' else job['start']
                    target=root/'Review_CSV'/f"{name}_f{export_start}_{job['end']}_FullPipeline_NeedsReview_{plan['run_tag']}.csv"
                    target.parent.mkdir(exist_ok=True)
                    if job.get('initialization')=='reviewed_boundary':
                        from export_reviewed_extension import export_reviewed_extension
                        export_reviewed_extension(final/'lineage.json',base/'manifest.json',loc/'boundary',
                            job['reviewed_boundary']['csv'],target,dataset=job.get('dataset',name),studio_source=Path(plan['export']['studio_source']),volume_audit=volume_binding,
                            schema_csv=Path(plan['export']['schema_csv']) if plan.get('voxel_calibration_source') else None)
                    else:
                        export(final/'lineage.json',base/'manifest.json',Path(plan['export']['schema_csv']),target,
                            dataset=job.get('dataset',name),studio_source=Path(plan['export']['studio_source']),volume_audit=volume_binding)
                    review=json.loads(target.with_suffix('.review.json').read_text())
                    review.update(accuracy_verified=False,full_algorithm_stages_completed=True,baseline_quality=quality,pipeline_quality=full_quality)
                    write(target.with_suffix('.review.json'),review)
                with span('final_validation'):
                    verify_snapshot(root,job)
                    if attempt is not None:verify_baseline_resume(root,attempt)
                with span('delivery'):delivered=deliver(target,job['delivery_dir'])
        write(loc/'run_state.json',dict(status='complete',stage='delivered',started_unix=started,completed_unix=time.time(),
              delivered_csv=str(delivered),csv_sha256=sha(delivered),full_algorithm_stages_completed=True,accuracy_verified=False,
              final_prediction=str(final/'lineage.json'),final_prediction_sha256=sha(final/'lineage.json'),
              validation_status='pending' if job.get('posthoc_evaluation') else 'not_requested',
              all_requested_comparisons_scored=full_quality['all_requested_comparisons_scored'],evidence_warnings=full_quality['evidence_warnings'],
              recovery_receipt=str(attempt/'recovery_receipt.json') if attempt is not None else None))
    except BaseException as exc:
        stop_child()
        write(loc/'run_state.json',dict(status='failed',stage='stopped_without_final_delivery',error=str(exc),traceback=traceback.format_exc(),time_unix=time.time()))
        raise

def algorithm_process_environment():
    # Finder and Dock do not inherit a terminal's activated Python environment.
    # Native adapters using /usr/bin/env python3 must use this same interpreter.
    # Do not resolve symlinks: that would escape a virtual environment.
    env = dict(os.environ)
    runtime_bin = str(Path(sys.executable).absolute().parent)
    env['PATH'] = runtime_bin + os.pathsep + env.get('PATH', os.defpath)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def in_assisted_frame_group():
    return os.environ.get('CELLUNIVERSE_ASSISTED_FRAME_GROUP') == str(os.getpgrp())


def run_baseline_process(cmd,state):
    global CHILD
    CHILD=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,
                           start_new_session=not in_assisted_frame_group(),
                           env=algorithm_process_environment())
    for line in CHILD.stdout:
        print(line,end='',flush=True)
        try:event=json.loads(line)
        except ValueError:continue
        if event.get('stage') in ('segmentation','tracking_committed','scene_review','frame_timing'):
            state(stage='baseline',child_pid=CHILD.pid,latest_event=event)
    code=CHILD.wait();CHILD.stdout.close();CHILD=None
    if code:raise RuntimeError('Baseline failed with code '+str(code))

def queue(root):
    global CHILD
    plan=json.loads((root/'plan.json').read_text());verify_snapshot(root)
    for state_path in plan['execution'].get('wait_for',[]):
        while True:
            p=Path(state_path)
            value=json.loads(p.read_text()) if p.exists() else {}
            if value.get('status') in ('complete','failed','cancelled'):break
            write(root/'run_state.json',dict(status='waiting',waiting_for=state_path,time_unix=time.time(),pid=os.getpid()))
            time.sleep(15)
    results=[]
    for job in plan['jobs']:
        loc=root/job['name'];loc.mkdir(exist_ok=True)
        if (loc/'run_state.json').exists():raise FileExistsError('Do not overwrite a previous job attempt')
        blocked=dependency_gate(root,job,sha)
        if blocked:
            write(loc/'run_state.json',dict(status='skipped_validation_not_passed',required=blocked,time_unix=time.time()))
            results.append(dict(name=job['name'],returncode=None,status='skipped_validation_not_passed',required=blocked));continue
        write(root/'run_state.json',dict(status='running',job=job['name'],pid=os.getpid(),time_unix=time.time(),completed_jobs=results))
        with (loc/'run.log').open('x') as log:
            CHILD=subprocess.Popen([sys.executable,'-B','-u',str(Path(plan['cpp_root'])/'scripts'/Path(__file__).name),'--worker',job['name'],'--root',str(root)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            code=CHILD.wait();CHILD=None
        gate=None
        if code==0:
            try:gate=evaluate_job(root,job,sha,write)
            except Exception as exc:
                code=1;write(loc/'evaluation_failure.json',dict(error=str(exc),traceback=traceback.format_exc()))
            if gate is not None:
                finished=json.loads((loc/'run_state.json').read_text());finished['validation_status']=gate['status'];write(loc/'run_state.json',finished)
        results.append(dict(name=job['name'],returncode=code,state=str(loc/'run_state.json'),validation_status=gate['status'] if gate else None))
    write(root/'run_state.json',dict(status='complete' if all(r['returncode']==0 for r in results) else 'completed_with_failures',jobs=results,time_unix=time.time(),pid=os.getpid()))

def launch(root):
    plan=json.loads((root/'plan.json').read_text());verify_snapshot(root)
    if (root/'launch_receipt.json').exists():raise FileExistsError('Already launched')
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',QT_QPA_PLATFORM='offscreen',CELL_GENESIS_USE_TMP_NAPARI_DIRS='1',CELLUNIVERSE_CPP_ROOT=plan['cpp_root'])
    for key,name in [('TMPDIR','runtime_tmp'),('XDG_CACHE_HOME','runtime_cache')]:
        (root/name).mkdir(exist_ok=True);env[key]=str(root/name)
    python=plan['python'];env['PATH']=str(Path(python).parent)+os.pathsep+env.get('PATH','')
    command=['/usr/bin/caffeinate','-i','-s',python,'-B','-u',str(Path(plan['cpp_root'])/'scripts'/Path(__file__).name),'--run','--root',str(root)]
    with (root/'queue.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True,cwd=root,env=env)
    result=dict(pid=child.pid,started_unix=time.time(),command=command,network_required=False,parallel_jobs=1)
    write(root/'launch_receipt.json',result);return result

def stop_child():
    global CHILD
    if CHILD is not None and CHILD.poll() is None:
        # Only groups created by this runner are signalled. Waiting prevents a
        # failed dataset from continuing to consume memory beside the next job.
        if in_assisted_frame_group():
            # The frame supervisor owns the group, including grandchildren.
            CHILD.kill()
            CHILD.wait()
        else:
            os.killpg(CHILD.pid,signal.SIGTERM)
            try:CHILD.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(CHILD.pid,signal.SIGKILL);CHILD.wait()
    CHILD=None

def cancel(signum,_):
    stop_child()
    raise InterruptedError('Pipeline cancelled')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path);parser.add_argument('--cpp-root',type=Path,default=Path(__file__).resolve().parents[1]);parser.add_argument('--root',type=Path)
    parser.add_argument('--resume-baseline',action='store_true',help='Explicitly reuse a sealed complete baseline for one failed --worker; downstream output must not exist')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--launch',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--worker')
    args=parser.parse_args();signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)
    if args.resume_baseline and not args.worker:parser.error('--resume-baseline requires --worker')
    if args.prepare:
        if not args.config:parser.error('--prepare requires --config')
        result=prepare(args.config,args.cpp_root)
    else:
        root=args.root or (Path(read_config(args.config,args.cpp_root)['output_root']) if args.config else None)
        if root is None:parser.error('Provide --root or --config')
        result=launch(root) if args.launch else worker(root,args.worker,resume_baseline=args.resume_baseline) if args.worker else queue(root)
    if result is not None:print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
