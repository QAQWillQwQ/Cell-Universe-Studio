"""Native bridge entrypoint: actual baseline -> fresh graph -> model -> CSV/mapping.

Only the candidate ledger executable is invoked. No production detector runs
here. The C++ caller retains its original cell vector until the response passes
all contract checks. Runtime files belong to a fresh per-invocation directory.
"""
import os,sys
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError('Native neural runtime requires Python assertions enabled')
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENCV_FOR_THREADS_NUM'):os.environ[key]='1'
from pathlib import Path
import argparse,csv,gzip,hashlib,io,json,subprocess,time,traceback
HERE=Path(__file__).resolve().parent
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def read_rows(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def csv_bytes(rows):
    stream=io.StringIO(newline='');w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);return stream.getvalue().encode()

def contract_rows(baseline,final,mapping,shape_report):
    fitted={x['final_row_1based'] for x in shape_report['groups'] if x['status']=='fitted'}
    original_by_output={}
    for item in mapping['originals']:original_by_output.setdefault(item['output_row_1based'],[]).append(item)
    rescue_rows={x['output_row_1based'] for x in mapping['rescues']}
    result=[]
    for i,row in enumerate(final,1):
        sources=original_by_output.get(i,[])
        if sources:
            anchor=sources[0]['saved_original_row_1based']
            assert all(x['saved_original_row_1based']==anchor for x in sources)
            assert row['name']==baseline[anchor-1]['name']
            assert all(row[k]==baseline[anchor-1][k] for k in ('x','y','z'))
            kind='merged' if len(sources)>1 else 'original'
        else:assert i in rescue_rows;anchor=0;kind='rescue'
        result.append(dict(output_row=i,kind=kind,saved_original_row=anchor,
            original_rows=[x['original_row_1based'] for x in sources],shape_fitted=i in fitted,
            name=row['name'],**{k:float(row[k]) for k in ('x','y','z','majorRadius','bRadius','minorRadius','theta_x','theta_y','theta_z')}))
    assert sorted(x for row in result for x in row['original_rows'])==list(range(1,len(baseline)+1))
    return result

def execute(req,out):
    # Fail before model imports/reads for any direct-call bypass.
    if req.get('enabled') not in (True,'true','1'):
        return dict(schema=1,status='bypassed',reason='disabled',model_reads=0)
    assert req['schema']=='cell_lumen_native_request_v1'
    assert req['eligible_profile']=='PAVAC_V3_DEFAULT', 'checkpoint_profile_binding_mismatch'
    assert req['selected_profile']==req['active_profile']==req['eligible_profile']
    assert req['selection_reason'] in ('unique_exact_evidence_match','unique_soft_evidence_match')
    assert req['selection_ambiguous'] in (False,'false','0') and req['selection_fresh'] in (True,'true','1')
    assert float(req['internal_z_scale'])==7. and float(req['physical_z_scale'])==4.
    assert sha(__file__)==req['runtime_sha256']
    manifest=Path(req['package_manifest_path']);assert sha(manifest)==req['package_manifest_sha256']
    package=json.loads(manifest.read_text());assert package['schema']=='native_neural_package_actual_views_v3'
    assert package['deployment_use']=='experimental_stage' and package['production_eligible'] is False
    for name,digest in package['files'].items():
        assert Path(name).name==name and sha(HERE/name)==digest
    raw=Path(req['raw']).resolve();baseline=Path(req['baseline']).resolve()
    assert baseline.is_relative_to(out) and baseline.name=='baseline.csv'
    base=read_rows(baseline);assert len(base)>=2 and len(base)==int(req['baseline_count'])
    component_fields={'checkpoint':('checkpoint_path','checkpoint_sha256'),'normalizer':('normalizer_path','normalizer_sha256'),
        'endpoint_marker':('endpoint_marker_path','endpoint_marker_sha256'),'ledger_engine':('ledger_path','ledger_sha256'),
        'training_domain':('training_domain_path','training_domain_sha256')}
    pins={name:dict(path=str(Path(req[a]).resolve()),sha256=req[b]) for name,(a,b) in component_fields.items()}
    pins['domain_bindings']=dict(path=str(HERE/'training_domain_bindings.json'),sha256=package['files']['training_domain_bindings.json'])
    pins['checkpoint_protocol']=dict(path=str(HERE/'checkpoint_protocol.json'),sha256=package['files']['checkpoint_protocol.json'])
    pins['training_source_freeze']=dict(path=str(HERE/'training_source_freeze.json'),sha256=package['files']['training_source_freeze.json'])
    from audit import guard
    shape_path=Path(req['shape_settings_path']).resolve()
    allowed=[raw,baseline,manifest,shape_path,*[HERE/name for name in package['files']],*[item['path'] for item in pins.values()]]
    opened,denied,probes=guard(allowed,out)
    for name,item in pins.items():assert sha(item['path'])==item['sha256'],'component_hash_mismatch:'+name
    marker=json.loads(Path(pins['endpoint_marker']['path']).read_text());assert marker['checkpoint_sha256']==pins['checkpoint']['sha256']
    shape_path=Path(req['shape_settings_path']).resolve();assert sha(shape_path)==req['shape_settings_sha256']
    settings=json.loads(shape_path.read_text())['settings'];assert float(settings['z_scale'])==float(req['physical_z_scale'])
    raw_hash=sha(raw);base_hash=sha(baseline)
    components=out/'components.json';dump(components,dict(components=pins,epoch=marker['epoch']))
    dump(out/'request.json',dict(raw=str(raw),raw_sha256=raw_hash,baseline=str(baseline),baseline_sha256=base_hash,components=str(components)))
    (out/'final').mkdir()
    # This is fresh feature/model inference; no selector or baseline subprocess.
    process=subprocess.run([sys.executable,'-E','-B',str(HERE/'worker.py'),'--output',str(out)],capture_output=True,text=True,timeout=int(req['timeout_seconds']))
    dump(out/'worker_console.json',dict(returncode=process.returncode,stdout=process.stdout,stderr=process.stderr))
    assert process.returncode==0,'fresh worker failed; see worker_console.json'
    worker_report=json.loads((out/'worker_report.json').read_text())
    if worker_report['status']=='abstained':
        decision=worker_report['training_domain_decision']
        assert not decision['controller_allowed'] and worker_report['model_forward_calls']==0
        assert sha(raw)==raw_hash and sha(baseline)==base_hash and not denied
        return dict(schema=1,status='abstained',reason=decision['reason'],training_domain_decision=decision,
            baseline_retained_by_native_caller=True,baseline_sha256=base_hash,baseline_count=len(base),
            model_forward_calls=0,fresh_features=True,GT_reads=0,production_eligible=False,
            python_read_paths=sorted(set(opened)),unexpected_read_denials=denied,native_OS_reads_instrumented=False)
    assert worker_report['status']=='completed' and worker_report['training_domain_decision']['controller_allowed']
    import cv2,numpy as np
    from postprocess import decode_frame
    from shape_fit import fit_frame,patch_csv
    entry=json.loads((out/'inputs/manifest.json').read_text())['frames'][0]
    assert entry['source_original_sha256']==base_hash and entry['raw_sha256']==raw_hash
    nodes=read_rows(entry['node_csv']);scores=read_rows(out/'node_scores.csv.gz');edges=read_rows(out/'edge_scores.csv.gz')
    result,mapping,decisions=decode_frame(base,nodes,scores,edges,raw.name,basebytes=baseline.read_bytes(),key='native_frame')
    ok,slices=cv2.imreadmulti(str(raw),flags=cv2.IMREAD_UNCHANGED);assert ok and slices
    volume=np.stack(slices);assert list(volume.shape)==[int(req[k]) for k in ('depth','height','width')]
    fitted,shape_report=fit_frame(volume,base,result,mapping,decisions['gate_decisions'],settings)
    payload,changed=patch_csv(csv_bytes(result),result,fitted)
    native_rows=contract_rows(base,fitted,mapping,shape_report)
    assert sha(raw)==raw_hash and sha(baseline)==base_hash and not denied
    for name,item in pins.items():assert sha(item['path'])==item['sha256'],'component_hash_mismatch:'+name
    for name,digest in package['files'].items():assert sha(HERE/name)==digest
    final=out/'corrected.csv';final.write_bytes(payload)
    dump(out/'mapping.json',mapping);dump(out/'shape_report.json',shape_report);dump(out/'merge_decisions.json',decisions)
    return dict(schema=1,status='completed',raw_sha256=raw_hash,baseline_sha256=base_hash,baseline_count=len(base),
        internal_z_scale=float(req['internal_z_scale']),physical_z_scale=float(req['physical_z_scale']),
        rows=native_rows,output_csv=str(final),output_csv_sha256=sha(final),mapping_file=str(out/'mapping.json'),
        model_checkpoint_sha256=pins['checkpoint']['sha256'],epoch=marker['epoch'],production_eligible=False,
        fresh_features=True,recursive_native_detector_calls=0,model_forward_calls=1,GT_reads=0,
        training_domain_decision=worker_report['training_domain_decision'],
        python_read_paths=sorted(set(opened)),guard_probe_denials=probes,unexpected_read_denials=denied,native_OS_reads_instrumented=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--request',required=True);args=ap.parse_args()
    request_path=Path(args.request).resolve();out=request_path.parent;started=time.monotonic()
    try:
        req=json.loads(request_path.read_text());response=execute(req,out);response['elapsed_seconds']=time.monotonic()-started
        dump(out/'response.json',response)
        return 0 if response['status'] in ('completed','bypassed','abstained') else 1
    except Exception as exc:
        dump(out/'response.json',dict(schema=1,status='failed',reason=str(exc),traceback=traceback.format_exc(),baseline_retained_by_native_caller=True,elapsed_seconds=time.monotonic()-started))
        return 1
if __name__=='__main__':sys.exit(main())
