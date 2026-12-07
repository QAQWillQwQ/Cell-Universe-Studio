"""Bounded wall-time telemetry. Never reads perturbation JSONL or scores."""
from assisted_run_layout import run_path
from copy import deepcopy
import json
from pathlib import Path
import time

COMPONENTS = (
    ('segmentation', 'Cell Illuminate 3D segmentation'),
    ('perturbation', 'Candidate generation and perturbation'),
    ('residual_cost', 'Residual Cost'), ('initial_tracking', 'Initial tracking'),
    ('scene_review', 'Scene and history review'), ('six_model_review', 'Six image models'),
    ('multiframe_joint', 'Multi frame refinement'), ('volume_review', 'Volume review'),
    ('io_validation', 'Input, output and validation'), ('other', 'Other measured work'))
POST = {'temporal','joint','texture','family','transient','supported','ownership','evidence'}
FLOW_GROUPS = [
    dict(key='segmentation', label='Cell Illuminate', component_keys=['segmentation']),
    dict(key='perturbation', label='Perturb + residual', component_keys=['perturbation','residual_cost']),
    dict(key='initial_tracking', label='Initial tracking', component_keys=['initial_tracking']),
    dict(key='scene_review', label='Scene review', component_keys=['scene_review','six_model_review']),
    dict(key='multiframe_joint', label='Multi frame', component_keys=['multiframe_joint']),
    dict(key='volume_review', label='Volume review', component_keys=['volume_review']),
    dict(key='io_validation', label='Export', component_keys=['io_validation','other'])]


def read(path):
    path=Path(path)
    if not path.is_file(): return None
    limit=16_000_000 if path.name=='index.json' else 2_000_000
    if path.stat().st_size > limit:
        raise ValueError('Timing summary exceeds compact telemetry limit: '+str(path))
    value=json.loads(path.read_text())
    return value if isinstance(value,dict) else None


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def component_key(name):
    if name=='native_detection_process':return 'segmentation'
    if name.startswith('residual_score') or name=='identity_residual_score':return 'residual_cost'
    if name=='scene_model':return 'six_model_review'
    if name in {'perturbation','candidate_preparation','tracking_frame','contact_candidate_fit'}:return 'perturbation'
    if name=='initial_assignment':return 'initial_tracking'
    if name in POST:return 'multiframe_joint'
    if 'volume_' in name:return 'volume_review'
    if name.startswith('scene_') or name in {'historical_separation','ancestral_separation','shared_fixed_identity_review','component_assignment'}:return 'scene_review'
    if any(token in name for token in ('read','write','hash','export','validation','provenance','snapshot','archive','compression','delivery','configuration','input','checkpoint','events','seal')) or name in {'preflight','effect_summary','reviewed_boundary_integration'}:return 'io_validation'
    return 'other'


def projected_report(folder, live, now):
    folder=Path(folder)
    report=read(folder/'timing_live.json') or read(folder/'timing_summary.json')
    if not report:return None
    report=deepcopy(report)
    if live and report.get('status')=='running' and report.get('active_details'):
        delta=max(0.,now-float(report['generated_unix']))
        report['elapsed_seconds']+=delta
        rows={r['stage']:r for r in report['stages']}
        for item in report['active_details']:
            rows[item['stage']]['inclusive_seconds']+=delta
            item['elapsed_seconds']+=delta
        rows[report['active_details'][-1]['stage']]['exclusive_seconds']+=delta
    return report


def frame_timing(location,dataset,frame,*,live=False,now=None):
    now=time.time() if now is None else now
    loc=Path(location)/dataset
    state=read(loc/'run_state.json') or {}
    completed=state.get('status')=='complete'
    baseline_live=live and state.get('stage') in {'baseline','initial_segmentation'}
    outer=projected_report(loc/'timing',live,now)
    baseline=projected_report(loc/'baseline/timing',baseline_live,now)
    measured=[r for r in (outer,baseline) if r]
    start=state.get('started_unix');end=state.get('completed_unix')
    compute=max(0.,float(end if end is not None else now)-float(start)) if start is not None and (end is not None or live) else None
    if outer:compute=max(compute or 0.,float(outer['elapsed_seconds']))
    groups={key:dict(key=key,label=label,inclusive_seconds=None,exclusive_seconds=None,calls=0,failures=0,status='not_recorded') for key,label in COMPONENTS}
    rows=[]
    if outer:
        for row in outer['stages']:
            if row['stage']=='baseline_process' and baseline:
                # The child occupies this parent's exclusive waiting interval.
                # Replace it, keeping only process startup and communication.
                rows.append(dict(row,stage='baseline_process_overhead',inclusive_seconds=max(0.,row['inclusive_seconds']-baseline['elapsed_seconds']),exclusive_seconds=max(0.,row['exclusive_seconds']-baseline['elapsed_seconds'])))
            else:rows.append(row)
    if baseline:rows.extend(baseline['stages'])
    for row in rows:
        group=groups[component_key(row['stage'])]
        group['exclusive_seconds']=(group['exclusive_seconds'] or 0.)+float(row['exclusive_seconds'])
        group['calls']+=int(row.get('calls',0))
        group['failures']+=int(row.get('failures',0))
        group['status']='failed' if group['failures'] else 'completed'
    # Inclusive anchors are named operations, not an additive total of parents
    # and children. Details are useful but intentionally cannot form a pie sum.
    anchors={'segmentation':{'native_detection_process'},'perturbation':{'perturbation'},
        'residual_cost':{'residual_score_screen','residual_score_full','identity_residual_score'},
        'initial_tracking':{'initial_assignment'},'scene_review':{'scene_review'},
        'six_model_review':{'scene_model'},'multiframe_joint':POST,'volume_review':{'final_volume_review'}}
    for key,names in anchors.items():
        selected=[r for r in rows if r['stage'] in names]
        if selected:
            groups[key]['inclusive_seconds']=sum(float(r['inclusive_seconds']) for r in selected)
            groups[key]['inclusive_scope']=', '.join(sorted({r['stage'] for r in selected}))
    for report in measured:
        outside=max(0.,float(report['elapsed_seconds'])-sum(float(r['exclusive_seconds']) for r in report['stages']))
        groups['other']['exclusive_seconds']=(groups['other']['exclusive_seconds'] or 0.)+outside
        groups['other']['status']='completed'
    # All reported component times are exclusive. The difference from the
    # worker wall clock is kept explicitly, never assigned to perturbation.
    recorded=sum(g['exclusive_seconds'] or 0. for g in groups.values())
    if compute is not None and recorded <= compute and measured:
        groups['other']['exclusive_seconds']=(groups['other']['exclusive_seconds'] or 0.)+(compute-recorded)
    active=baseline if baseline_live and baseline else outer if live else None
    details=(active or {}).get('active_details',[])
    current=details[-1] if details else None
    active_component=component_key(current['stage']) if current else None
    # A six-model or residual subcall is still part of its owning phase. Do
    # not move the main flow backwards while final volume review uses it.
    stage=state.get('stage','')
    if live and stage in POST:active_component='multiframe_joint'
    elif live and 'volume_review' in stage:active_component='volume_review'
    elif live and stage in {'export_and_validation','initial_csv_export'}:active_component='io_validation'
    elif baseline_live and any(d['stage']=='scene_review' for d in details):active_component='scene_review'
    if live and current and state.get('status')!='failed':
        groups[component_key(current['stage'])]['status']='running'
    for name in state.get('not_applicable_stages',[]):
        if name in POST and groups['multiframe_joint']['exclusive_seconds'] is None:
            groups['multiframe_joint']['status']='not_applicable'
    return dict(frame=int(frame),completed=completed,status=state.get('status','unknown'),compute_seconds=compute,
        observed_unix=now,started_unix=start,
        current_stage=current.get('stage') if current else state.get('stage'),
        current_stage_seconds=current.get('elapsed_seconds') if current else None,
        active_component=active_component,
        components=list(groups.values()),timing_complete=bool(outer and outer.get('status')=='complete'),
        report_dir=str(loc/'timing'),baseline_report_dir=str(loc/'baseline/timing'))


def update(root,location,dataset,frame,*,live=False):
    root=Path(root);value=frame_timing(location,dataset,frame,live=live)
    write(run_path(root, 'timing') / 'current.json',dict(value,flow_groups=FLOW_GROUPS))
    if value['completed']:
        index=read(run_path(root, 'timing') / 'index.json') or dict(schema='assisted_timing_index_v1',frames=[],review_wait_seconds=0.)
        # Historic entries omit repeated paths, prose and labels. At 150 frames
        # this remains around 100 KB, not an ever growing log copied to stdout.
        compact={k:value[k] for k in ('frame','completed','status','compute_seconds','timing_complete')}
        compact['components']=[{k:v for k,v in row.items() if k!='label'} for row in value['components']]
        index['frames']=[r for r in index['frames'] if r['frame']!=int(frame)]+[compact]
        index['frames'].sort(key=lambda r:r['frame'])
        index['flow_groups']=FLOW_GROUPS
        write(run_path(root, 'timing') / 'index.json',index)
    return value


def safe_update(root,location,dataset,frame,*,live=False):
    try:
        result=update(root,location,dataset,frame,live=live)
        problem=run_path(root, 'timing') / 'warning.json'
        if problem.exists():problem.unlink()
        return result
    except (OSError,ValueError,TypeError,KeyError) as exc:
        # Telemetry is observational. A full index or disconnected monitoring
        # file must never cancel correct algorithm work or label it complete.
        warn(root,exc)
        return None


def warn(root,exc):
    value=dict(message='Timing display unavailable: '+str(exc),updated_unix=time.time())
    try:write(run_path(root, 'timing') / 'warning.json',value)
    except OSError:pass


def record_review(root,request,revision):
    try:_record_review(root,request,revision)
    except (OSError,ValueError,TypeError,KeyError) as exc:warn(root,exc)


def _record_review(root,request,revision):
    if revision.get('method')!='human':return
    root=Path(root);index=read(run_path(root, 'timing') / 'index.json') or dict(schema='assisted_timing_index_v1',frames=[],review_wait_seconds=0.)
    ids=index.setdefault('review_request_ids',[])
    if request['request_id'] in ids:return
    ids.append(request['request_id'])
    index['review_wait_seconds']+=max(0.,float(revision['accepted_unix'])-float(request['created_unix'])) if request.get('created_unix') is not None else 0.
    write(run_path(root, 'timing') / 'index.json',index)
