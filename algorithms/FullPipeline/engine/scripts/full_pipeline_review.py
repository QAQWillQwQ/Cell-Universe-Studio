"""Development dispatch inputs and posthoc gates; inference never selects from GT."""
from pathlib import Path
import csv,json,re,shutil
import yaml
from tiff_sequence_inputs import frame_number

def annotation_frame(filename):
    """Use the same observation number as the TIFF sequence used for inference."""
    frame = frame_number(filename)
    if frame is None:
        raise ValueError('Unknown annotation frame: ' + str(filename))
    return frame

def validate_jobs(config):
    seen={}
    policy=config.get('temporal_reference_policy','legacy')
    if policy not in ('legacy','incremental'):raise ValueError('Unknown temporal reference policy')
    for job in config['jobs']:
        mode=job.get('initialization',config.get('initialization','automatic'))
        if mode not in ('automatic','reviewed_boundary'):raise ValueError('Unknown initialization')
        if mode=='reviewed_boundary':
            boundary=job.get('reviewed_boundary',{})
            if boundary.get('frame')!=job['start'] or not Path(boundary.get('csv','')).is_absolute():
                raise ValueError('Reviewed boundary must name the starting frame and an absolute CSV')
            if boundary.get('csv_sha256') is not None and not re.fullmatch(r'[0-9a-f]{64}',str(boundary['csv_sha256'])):raise ValueError('Reviewed boundary hash must be a lowercase SHA256')
            if job.get('reuse_detections'):raise ValueError('Reviewed boundary runs require fresh native detections')
        elif job.get('reviewed_boundary'):raise ValueError('Automatic jobs cannot receive a reviewed boundary')
        for dep in job.get('requires_validation',[]):
            if dep not in seen or not seen[dep].get('evaluation'):raise ValueError('Validation dependency must precede this job and supply a GT evaluation')
        if job.get('evaluation') and not Path(job['evaluation'].get('gt_csv','')).is_absolute():raise ValueError('Evaluation GT must be absolute')
        if (job.get('evaluation') or {}).get('gt_sha256') is not None and not re.fullmatch(r'[0-9a-f]{64}',str(job['evaluation']['gt_sha256'])):raise ValueError('Evaluation GT hash must be a lowercase SHA256')
        if job.get('reuse_detections') and not Path(job['reuse_detections']).is_absolute():raise ValueError('Detection cache path must be absolute')
        seen[job['name']]=job

def freeze_profile_chain(uri,cpp,policy,resolve,sha,*,baseline_binding=None):
    """Rebind the downstream chain to the session's temporal policy and calibrated baseline."""
    if policy not in ('legacy','incremental'):raise ValueError('Unknown temporal reference policy')
    checked=set()
    def current_policy(current):
        if current in checked:raise ValueError('Cyclic profile chain')
        checked.add(current);data=yaml.safe_load(resolve(current,cpp).read_text())
        if data.get('schema')=='cell_lumen_joint_body_v1':
            return data.get('temporal_reference_policy','legacy')
        if isinstance(data.get('upstream'),dict):holder=data['upstream'];key,hkey='path','sha256'
        else:
            found=[(k,h) for k,h in [('family_profile','family_profile_sha256'),('texture_profile','texture_profile_sha256')] if k in data]
            if len(found)!=1:raise ValueError('Unsupported final profile chain')
            holder=data;key,hkey=found[0]
        if sha(resolve(holder[key],cpp))!=holder[hkey]:raise ValueError('Bound upstream profile hash mismatch')
        return current_policy(holder[key])
    if current_policy(uri)==policy and baseline_binding is None:return uri,{}
    generated={}; visiting=set()
    def clone(current):
        path=resolve(current,cpp)
        if current in visiting:raise ValueError('Cyclic profile chain')
        visiting.add(current);data=yaml.safe_load(path.read_text())
        if data.get('schema')=='cell_lumen_joint_body_v1':
            data['temporal_reference_policy']=policy
            if baseline_binding is not None:
                original, replacement = baseline_binding
                if (sha(resolve(data['base_profile'],cpp)) != data['base_profile_sha256']
                        or sha(resolve(original,cpp)) != data['base_profile_sha256']):
                    raise ValueError('Downstream profile does not match the selected baseline')
                data.update(base_profile=replacement, base_profile_sha256=sha(resolve(replacement,cpp)))
        else:
            pairs=[('family_profile','family_profile_sha256'),('texture_profile','texture_profile_sha256')]
            if isinstance(data.get('upstream'),dict):holder=data['upstream'];key,hkey='path','sha256'
            else:
                found=[(k,h) for k,h in pairs if k in data]
                if len(found)!=1:raise ValueError('Unsupported final profile chain: '+str(path))
                holder=data;key,hkey=found[0]
            original=resolve(holder[key],cpp)
            if sha(original)!=holder[hkey]:raise ValueError('Bound upstream profile hash mismatch')
            holder[key]=clone(holder[key]);holder[hkey]=sha(resolve(holder[key],cpp))
        target=Path(cpp)/'config/experimental/dispatch'/path.name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise FileExistsError(target)
        target.write_text(yaml.safe_dump(data,sort_keys=False))
        rel=target.relative_to(cpp).as_posix();generated[rel]=dict(sha256=sha(target),source_uri=current)
        visiting.remove(current);return 'celluniverse://'+rel
    return clone(uri),generated

def prepare_job_inputs(job,root,sha,write):
    """Keep GT evaluation files out of the worker's inference job description."""
    job=dict(job);name=job['name'];evaluator=None;files={}
    evaluation=job.pop('evaluation',None)
    if evaluation:
        src=Path(evaluation['gt_csv']);dst=Path(root)/'evaluation_inputs'/(name+'.csv');dst.parent.mkdir(exist_ok=True)
        before=sha(src)
        if evaluation.get('gt_sha256') is not None and before!=evaluation['gt_sha256']:raise ValueError('Evaluation GT differs from the configured SHA256')
        shutil.copyfile(src,dst)
        if sha(src)!=before or sha(dst)!=before:raise ValueError('GT changed during snapshot')
        evaluator=dict(gt_csv=str(dst),gt_sha256=before,gt_original=str(src))
        files[str(dst.relative_to(root))]=before;job['posthoc_evaluation']=True
    if job.get('initialization','automatic')=='reviewed_boundary':
        from prepare_reviewed_boundary import prepare
        boundary=job['reviewed_boundary'];src=Path(boundary['csv']);anchor=boundary['frame']
        dst=Path(root)/'reviewed_inputs'/(name+'.csv');dst.parent.mkdir(exist_ok=True)
        before=sha(src)
        if boundary.get('csv_sha256') is not None and before!=boundary['csv_sha256']:raise ValueError('Reviewed boundary differs from the configured SHA256')
        with src.open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f);fields=r.fieldnames;rows=list(r)
        def frame(row):
            return annotation_frame(row['file'])
        prefix=[r for r in rows if frame(r)<=anchor]
        if not prefix:raise ValueError('Empty reviewed prefix')
        if len(prefix)==len(rows):shutil.copyfile(src,dst)
        else:
            with dst.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(prefix)
        if sha(src)!=before:raise ValueError('Reviewed CSV changed during snapshot')
        location=Path(root)/name/'boundary';prepare(dst,anchor,location)
        job['reviewed_boundary']=dict(frame=anchor,csv=str(dst),csv_sha256=sha(dst),source_csv=str(src),source_sha256=before,seed=str(location/'seed.json'))
        for path in (dst,location/'seed.json',location/'export_identity_mapping.json'):files[str(path.relative_to(root))]=sha(path)
    if job.get('reuse_detections'):
        base=Path(job['reuse_detections']);m=base/'manifest.json';s=base/'prediction_seal.json';manifest=json.loads(m.read_text());seal=json.loads(s.read_text())
        # Historical hierarchy seals predate their optional status field.
        # Their complete manifest and its exact hash remain authoritative.
        legacy_seal = (seal.get('status') is None and
                       seal.get('schema') == manifest.get('schema') == 'celluniverse_hayes_demo_v1')
        if manifest.get('status')!='complete' or (seal.get('status')!='complete' and not legacy_seal) or seal.get('manifest_sha256')!=sha(m):raise ValueError('Native cache must be sealed and complete')
        job['reuse_detection_binding']=dict(manifest_sha256=sha(m),seal_sha256=sha(s),tracking_reused=False)
    return job,evaluator,files

def graph_issue_scope(report):
    """Keep strict GT issues, excluding only verified abnormal row endpoints.

    An identity can change category between frames. Never exclude its entire
    track because one of its observations was labeled abnormal.
    """
    issues=report['gt_identity_issues']
    if not issues:return dict(blocking=[],excluded_abnormal_warnings=[],all_strict=[])
    def key(endpoint):return endpoint['frame'],endpoint['cell_id']
    known={key(pair['gt']) for frame in report['spatial_frames'] for pair in frame['pairs']}
    known.update(key(row) for frame in report['spatial_frames'] for row in frame['missing_gt'])
    explicit_abnormal=set()
    reference=report.get('ground_truth',{})
    if reference.get('path') and reference.get('sha256'):
        from evaluate_hayes_demo import read_gt,sha256
        from evaluate_joint_lineage import _is_abnormal
        path=Path(reference['path'])
        if sha256(path)!=reference['sha256']:raise ValueError('GT changed before graph issue classification')
        rows,_=read_gt(path,report['frames'])
        with path.open(encoding='utf-8-sig',newline='') as stream:raw=list(csv.DictReader(stream))
        explicit_abnormal={row_key for row_key,row in rows.items() if _is_abnormal(raw[row['row_1based']-2])}
        if sha256(path)!=reference['sha256']:raise ValueError('GT changed during graph issue classification')
    blocking=[];warnings=[]
    for issue in issues:
        endpoints=[key(issue[name]) for name in ('from','to','daughter') if name in issue]
        # Unknown or absent classifications remain blocking. The exception is
        # only for actual explicitly abnormal rows excluded by this evaluator.
        excluded=bool(endpoints) and not any(k in known for k in endpoints) and all(k in explicit_abnormal for k in endpoints)
        (warnings if excluded else blocking).append(issue)
    return dict(blocking=blocking,excluded_abnormal_warnings=warnings,all_strict=issues)

def validation_gate(report):
    """Only normal GT geometry and explicit ancestry determine continuation gate.

    Unmatched output debris is separately reported, but an extra edge out of a
    matched normal GT parent is a real lineage error and blocks continuation.
    """
    normal=report['normal']['gt_ellipsoid'];geometry=report['geometry']['gt_ellipsoid']
    graph=graph_issue_scope(report)
    matched={(f['frame'],p['prediction']['cell_id']) for f in report['spatial_frames'] for p in f['pairs']}
    def known_endpoint(edge, endpoint):
        return (edge[endpoint]['frame'],edge[endpoint]['cell_id']) in matched
    bad_outgoing=[edge for edge in report['spatial_lineage']['false_edges'] if known_endpoint(edge,'from')]
    bad_incident=[edge for edge in report['spatial_lineage']['false_edges']
        if known_endpoint(edge,'from') or known_endpoint(edge,'to')]
    ignored_incident=[edge for edge in report['spatial_lineage'].get('ignored_edges',[])
        if known_endpoint(edge,'from') or known_endpoint(edge,'to')]
    checks=dict(normal_missing_zero=normal['centers']['missing']==0,
        all_required_gt_edges_present=normal['edges']['fn']==0,
        all_required_binary_divisions_present=normal['divisions']['fn']==0,
        no_wrong_outgoing_normal_parent=not bad_outgoing,
        no_wrong_links_touching_known_gt=not bad_incident,
        no_ignored_links_touching_known_gt=not ignored_incident,
        no_unresolved_gt_identity_links=normal['unscorable_edges']==0,
        no_required_gt_graph_issues=not graph['blocking'])
    return dict(status='passed' if all(checks.values()) else 'failed',checks=checks,
        normal=normal,geometry=geometry,wrong_outgoing_normal_parent_edges=bad_outgoing,
        wrong_links_touching_known_gt=bad_incident,ignored_links_touching_known_gt=ignored_incident,
        gt_graph_issues=graph,
        normal_scope='GT rows without explicit abnormal or unknown labels; this is evaluation membership, not biological classification.',
        accuracy_scope='Center inside GT ellipsoid plus explicit normal lineage. Exact 3D segmentation accuracy is not certified by this gate.',
        extra_predictions_reported_separately=True,shape_iou=report['matched_shape_iou'])

def evaluate_job(root,job,sha,write):
    plan_path=Path(root)/'evaluation_plan.json'
    plan=json.loads(plan_path.read_text()) if plan_path.exists() else {}
    if job['name'] not in plan:return None
    spec=plan[job['name']];state=json.loads((Path(root)/job['name']/'run_state.json').read_text())
    source=Path(state['final_prediction']);gt=Path(spec['gt_csv'])
    if state.get('status')!='complete' or sha(source)!=state['final_prediction_sha256'] or sha(gt)!=spec['gt_sha256']:raise ValueError('Unsealed prediction or changed GT cannot be evaluated')
    from evaluate_joint_lineage import evaluate
    report=evaluate(source,gt);out=Path(root)/job['name']/'evaluation';write(out/'evaluation.json',report)
    gate=validation_gate(report);gate.update(prediction=str(source),prediction_sha256=sha(source),gt_sha256=sha(gt),evaluation_sha256=sha(out/'evaluation.json'))
    write(out/'gate.json',gate);return gate

def dependency_gate(root,job,sha):
    failures=[]
    for name in job.get('requires_validation',[]):
        path=Path(root)/name/'evaluation/gate.json'
        try:
            gate=json.loads(path.read_text())
            report_path=path.parent/'evaluation.json'
            if gate.get('status')!='passed' or sha(gate['prediction'])!=gate['prediction_sha256'] or sha(report_path)!=gate['evaluation_sha256']:
                failures.append(name);continue
            report=json.loads(report_path.read_text());rechecked=validation_gate(report)
            reference=report['ground_truth']
            if (rechecked['status']!='passed' or rechecked['checks']!=gate['checks']
                    or reference['sha256']!=gate['gt_sha256'] or sha(reference['path'])!=gate['gt_sha256']
                    or report['prediction']['sha256']!=gate['prediction_sha256']):failures.append(name)
        except (OSError,KeyError,ValueError):failures.append(name)
    return failures
