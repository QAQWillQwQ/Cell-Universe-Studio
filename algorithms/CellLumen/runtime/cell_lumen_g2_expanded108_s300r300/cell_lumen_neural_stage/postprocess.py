"""GT-free fullFG and fixed merge gate using only this fresh run's scores."""
import os
import sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse
import copy
import csv
import gzip
import io
import json
import shutil
import time
from itertools import zip_longest
import numpy as np
from audit import HERE, sha, dump, rows, guard
from full_fg_decoder import validate_originals, full_fg_groups, decide, append_preserving_baseline
from gate import decide_frame, apply_rows


def read_gzip(path):
    with gzip.open(path, 'rt', newline='') as stream:
        return list(csv.DictReader(stream))


def decode_frame(baseline, nodes, node_scores, edge_scores, raw_name, *, basebytes=None, previous_decode=None, key='frame'):
    """Pure transform; raw_name only affects exported file/name metadata."""
    assert baseline
    ids=[int(n['candidate_id']) for n in nodes]
    assert len(set(ids))==len(ids) and [int(n['candidate_id']) for n in node_scores]==ids
    if basebytes is None:
        buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=list(baseline[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(baseline);basebytes=buffer.getvalue().encode()
    previous_decode=previous_decode or {}
    points, original, original_rows = validate_originals(nodes, baseline)
    candidate_ids = np.array([int(n['candidate_id']) for n in nodes], np.int64)
    pred = {name: np.array([float(n[name]) for n in node_scores], np.float32) for name in ('foreground','residual','quality')}
    endpoints = np.array([[int(e['left']),int(e['right'])] for e in edge_scores], np.int64).reshape(-1,2)
    affinity = np.array([float(e['affinity']) for e in edge_scores], np.float32)
    ownership = np.array([float(e['ownership']) for e in edge_scores], np.float32)
    assert all(np.isfinite(x).all() for x in [points,*pred.values(),affinity,ownership])
    assert not endpoints.size or (endpoints.min() >= 0 and endpoints.max() < len(nodes))
    groups, stats = full_fg_groups(pred['foreground'], affinity, endpoints)
    decisions = decide(groups, pred['residual'], pred['quality'], candidate_ids, original, original_rows)
    fullbytes, rescue_details, skipped = append_preserving_baseline(basebytes, baseline, points, decisions,
        candidate_ids, pred['foreground'], pred['residual'], pred['quality'], raw_name)
    fullrows = list(csv.DictReader(io.StringIO(fullbytes.decode('utf-8-sig'), newline='')))
    assert fullrows[:len(baseline)] == baseline
    # Frozen decoder names have no raw stem. Rename only exported rescues, with exact provenance.
    rename = []
    for i, detail in enumerate(rescue_details):
        local_id = detail['representative_candidate_id']
        before = detail['name']
        after = f'{Path(raw_name).stem}_residual_candidate_{local_id:07d}'
        row_index = len(baseline) + i
        assert fullrows[row_index]['name'] == before
        fullrows[row_index]['name'] = after
        detail['name'] = after
        decisions[detail['group_index']]['name'] = after
        rename.append(dict(local_candidate_id=local_id, frozen_helper_name=before, fresh_raw_name=after,
            fullFG_row_1based=row_index+1, only_field_changed='name'))
    gate_decisions = decide_frame(key, nodes, baseline, node_scores, edge_scores, decisions)
    result, mapping = apply_rows(baseline, fullrows, nodes, gate_decisions)
    by_name = {row['name']: i+1 for i,row in enumerate(result)}
    for item in rename:
        item['final_row_1based'] = by_name[item['fresh_raw_name']]
    member_group = {cid:g['group_index'] for g in decisions for cid in g['members']}
    original_mapping = {item['original_row_1based']:item for item in mapping['originals']}
    residual_mapping = []
    for old in previous_decode.get('groups', []):
        cid = int(old['representative_candidate_id'])
        assert cid in member_group
        group = decisions[member_group[cid]]
        if group['actual_original_rows']:
            destinations = sorted({original_mapping[row]['output_row_1based'] for row in group['actual_original_rows']})
        elif group['decision'] == 'appended':
            destinations = [by_name[group['name']]]
        else:
            destinations = []
        residual_mapping.append(dict(previous_residual_name=old['name'], local_candidate_id=cid,
            fullFG_group_index=group['group_index'], fullFG_decision=group['decision'],
            same_representative_retained=old['name'] in by_name,
            final_component_row_candidates=destinations,
            interpretation='Component provenance only; multiple destination rows are not an asserted unique cell identity.'))
    mapping.update(rescue_name_mapping=rename, previous_residual_rescue_component_mapping=residual_mapping,
        candidate_id_domain='stable unique IDs; endpoints are local row indices', raw_name_used_for_rule_selection=False,key_used_for_rule_selection=False)
    counts = dict(originals_before=len(baseline), originals_removed=len(mapping['removed_original_rows']),
        originals_retained=len(mapping['retained_original_rows']), rescues_appended=len(rescue_details),
        net_count_delta=len(result)-len(baseline), final_rows=len(result),
        accepted_merge_groups=sum(item['accepted'] for item in gate_decisions))
    assert counts['net_count_delta'] == counts['rescues_appended']-counts['originals_removed']
    diagnostic = dict(all_groups=decisions, rescue_groups=rescue_details, skipped=skipped, fullFG_statistics=stats,
        gate_decisions=gate_decisions, counts=counts, model_forward_calls=0, GT_used=False,
        shape_refitted=False, kept_anchor_geometry_exact=True, historical_decisions_input=False)
    return result, mapping, diagnostic


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output).resolve();request=json.loads((out/'request.json').read_text());cp=Path(request['components']).resolve()
    pins=json.loads(cp.read_text())['components'];baseline=Path(request['baseline']).resolve()
    assert baseline.is_relative_to(out)
    opened,denied,probes=guard([cp,*HERE.glob('*.py')],out)
    started=time.monotonic();sources={p.name:sha(p) for p in HERE.glob('*.py')}
    entry=json.loads((out/'inputs/manifest.json').read_text())['frames'];assert len(entry)==1;entry=entry[0]
    assert entry['key']=='raw_frame' and entry['source_original']==str(baseline)
    assert entry['source_original_sha256']==request['baseline_sha256']==sha(baseline)
    wr=json.loads((out/'worker_report.json').read_text());assert wr['status']=='completed' and wr['epoch']==300 and wr['checkpoint_sha256']==pins['checkpoint']['sha256']
    assert wr['input_manifest_sha256']==sha(out/'inputs/manifest.json')
    assert entry['raw_sha256']==request['raw_sha256']
    paths={'nodes':Path(entry['node_csv']).resolve(),'edges':Path(entry['edge_csv']).resolve(),'node_scores':out/'node_scores.csv.gz','edge_scores':out/'edge_scores.csv.gz',
        'old_decode':out/'decode.json','old_csv':out/'final/initial.csv','baseline':baseline,
        'worker_report':out/'worker_report.json','inputs_manifest':out/'inputs/manifest.json'}
    assert all(p.is_relative_to(out) for p in paths.values())
    assert sha(paths['nodes'])==entry['node_sha256']
    assert sha(paths['edges'])==entry['edge_sha256']
    bound={str(p):sha(p) for p in paths.values()}
    basebytes=baseline.read_bytes();base=rows(baseline);assert paths['old_csv'].read_bytes().startswith(basebytes)
    previous_decode=json.loads(paths['old_decode'].read_text())
    edge_scores=read_gzip(paths['edge_scores'])
    with gzip.open(paths['edges'],'rt',newline='') as stream:
        for edge,score in zip_longest(csv.DictReader(stream),edge_scores):
            assert edge is not None and score is not None
            assert (edge['left'],edge['right'])==(score['left'],score['right'])
    result,mapping,diagnostic=decode_frame(base,read_gzip(paths['nodes']),read_gzip(paths['node_scores']),
        edge_scores,Path(request['raw']).name,basebytes=basebytes,previous_decode=previous_decode,key=entry['key'])
    for path,digest in bound.items():assert sha(path)==digest
    prior=out/'residual_before_merge';assert not prior.exists();(out/'final').rename(prior)
    shutil.copyfile(out/'decode.json',prior/'decode.json');shutil.copyfile(out/'worker_report.json',prior/'worker_report.json')
    finaldir=out/'final';finaldir.mkdir();final=finaldir/'initial.csv'
    with final.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(base[0]),lineterminator='\n');writer.writeheader();writer.writerows(result)
    assert rows(final)==result
    assert sha(prior/'initial.csv')==bound[str(paths['old_csv'])]
    dump(finaldir/'mapping.json',mapping);dump(finaldir/'decode.json',diagnostic)
    assert not denied and {p.name:sha(p) for p in HERE.glob('*.py')}==sources
    report=dict(status='completed',fresh_run_inputs_only=True,input_hashes=bound,source_sha256=sources,
        counts=diagnostic['counts'],final_sha256=sha(final),mapping_sha256=sha(finaldir/'mapping.json'),
        decode_sha256=sha(finaldir/'decode.json'),previous_residual_csv_sha256=sha(prior/'initial.csv'),
        baseline_csv_sha256=sha(baseline),model_forward_calls=0,no_new_model_execution=True,
        historical_manifest_or_predictions_read=False,precomputed_decisions_read=False,GT_reads=0,
        python_read_paths=sorted(set(opened)),unexpected_read_denials=denied,guard_test_denials=probes,
        baseline_byte_prefix_claimed=False,original_to_anchor_mapping_complete=True,all_fullFG_rescues_retained=True,
        retained_fields_exact=True,shape_refitted=False,elapsed_seconds=time.monotonic()-started)
    dump(out/'merge_postprocess_report.json',report)
    print(json.dumps(report['counts']),flush=True)


if __name__=='__main__':main()
