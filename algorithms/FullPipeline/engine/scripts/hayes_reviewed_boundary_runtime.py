"""Preserve a reviewed boundary after offline proposals, with explicit provenance.

Unchanged boundary: retain the full pipeline graph exactly. Changed boundary:
restore ONLY the supplied first frame, then use the existing common predictive
linker on the inferred future bodies. No future GT geometry or links are read.
This conditional boundary integration is new and must be reported as such.
"""
from pathlib import Path
from copy import deepcopy
import json,sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from hayes_temporal_runtime import read_json,write_json,sha,StageStore,Volumes
from hayes_joint_runtime import affinity,sources
from hayes_joint.continuation import continuation_support
from hayes_tracking.temporal_linkage import link_sequence
from hayes_tracking.endpoint_completion import validate_graph
from hayes_evidence_runtime import compose_connections,texture_evidence

def exact_boundary_map(first,seed):
    if len(first)!=len(seed):return None
    costs=np.array([[np.linalg.norm(np.subtract(a['center_xyz'],b['center_xyz']))+
                     np.linalg.norm(np.subtract(a['shape_matrix'],b['shape_matrix'])) for b in seed] for a in first])
    rows,cols=linear_sum_assignment(costs)
    if any(not np.allclose(first[i][key],seed[j][key],rtol=0,atol=1e-10)
           for i,j in zip(rows,cols) for key in ('center_xyz','shape_matrix')):return None
    return {first[i]['cell_id']:seed[j]['cell_id'] for i,j in zip(rows,cols)}

def rename_graph(data,initial_map):
    """Rename graph IDs bijectively, reserving reviewed IDs before other tracks."""
    result=deepcopy(data);mapping=dict(initial_map);serial=len(initial_map)+1
    for frame in result['frames']:
        for cell in frame['cells']:
            cid=cell['cell_id']
            if cid not in mapping:
                mapping[cid]=f'cell_{serial:05d}';serial+=1
    for frame in result['frames']:
        frame['cells']=[deepcopy(cell) for cell in frame['cells']]
        for cell in frame['cells']:
            cell['final_proposal_id']=cell['cell_id']
            cell['cell_id']=mapping[cell['cell_id']]
            cell['parent_id']=mapping.get(cell.get('parent_id'))
    for edge in result['edges']:
        for k in ('from_cell_id','to_cell_id'):edge[k]=mapping[edge[k]]
    result.pop('decisions',None)
    return result

def restore_boundary_reference(original, seed, seed_digest):
    """Replace only the reviewed boundary, recording its released transition.

    Future identities remain constrained by their already observed event graph.
    The changed first transition is reassigned using the supplied reviewed
    bodies and predicted future image evidence; no future GT is consumed.
    """
    geometry=deepcopy(original)
    geometry['frames'][0]['cells']=deepcopy(seed['cells'])
    if original.get('reference_policy','legacy') == 'incremental':
        released=[e for e in geometry['edges'] if e['from_frame']==seed['frame']]
        geometry['edges']=[e for e in geometry['edges'] if e['from_frame']!=seed['frame']]
        geometry['topology_evidence']=dict(source='reviewed_boundary_replacement',
            frame=seed['frame'], seed_sha256=seed_digest,
            before_ids=[c['cell_id'] for c in original['frames'][0]['cells']],
            after_ids=[c['cell_id'] for c in seed['cells']],
            released_reference_edges=released, future_geometry_unchanged=True)
    return geometry

def finalize(location):
    location=Path(location);baseline=location/'baseline';tracked=location/'evidence';out=location/'anchored_final'
    seed=read_json(location/'boundary/seed.json');original=read_json(tracked/'lineage.json')
    seal=read_json(tracked/'prediction_seal.json')
    if seal.get('status')!='complete' or seal['lineage_sha256']!=sha(tracked/'lineage.json'):
        raise ValueError('Unsealed upstream result')
    manifest=read_json(baseline/'manifest.json');hierarchy=read_json(baseline/'lineage.json')
    if (seed['frame']!=original['frames'][0]['frame'] or hierarchy['frames'][0]['cells']!=seed['cells']):
        raise ValueError('Prediction was not initialized at the requested reviewed frame')
    reference_policy=original.get('reference_policy','legacy')
    stamp=dict(runtime=sha(__file__),source_hashes=sources(),input=sha(tracked/'lineage.json'),
               seed=sha(location/'boundary/seed.json'),manifest=sha(baseline/'manifest.json'))
    store=StageStore(out/'stages',stamp)
    import hayes_decision_recording
    recorder=hayes_decision_recording.install(location/'recorded_boundary_assignments')
    recorder['stage']='reviewed_boundary_linkage'
    mapping=exact_boundary_map(original['frames'][0]['cells'],seed['cells'])
    mode='preserved_graph' if mapping is not None else 'restored_boundary_and_relinked_future'
    if mapping is not None:
        result=rename_graph(original,mapping)
        result['frames'][0]['cells']=deepcopy(seed['cells'])
    else:
        geometry=restore_boundary_reference(original,seed,sha(location/'boundary/seed.json'))
        for frame in geometry['frames']:
            for cell in frame['cells']:cell.pop('geometry_source_id',None)
        volumes=Volumes(manifest);spacing=manifest['coordinate_system']['spacing_xyz']
        texture=store.get('texture.json',lambda:texture_evidence(geometry['frames'],spacing,volumes.get))
        texture={int(f):v for f,v in texture.items()}
        linked=store.get('links.json',lambda:link_sequence(geometry,manifest,texture,
            division_model='predictive_separation',reference_policy=reference_policy,continuation_evidence=continuation_support(geometry['frames'],hierarchy)))
        by_key={(f['frame'],c['cell_id']):c for f in geometry['frames'] for c in f['cells']}
        result=deepcopy(linked)
        for frame in result['frames'][1:]:
            for cell in frame['cells']:
                source=by_key[frame['frame'],cell['geometry_source_id']]
                cell['final_proposal_id']=source['cell_id']
                for k in ('cellLabels','classification_review','abnormal_review','abnormal_fragment_review',
                          'spatial_background_review','shared_endpoint_recenter'):
                    if k in source:cell[k]=deepcopy(source[k])
        # Completion has its own exact-body texture keys after the relink.
        tex=store.get('completion_texture.json',lambda:texture_evidence(result['frames'],spacing,volumes.get))
        completed=store.get('completion.json',lambda:compose_connections(result,manifest,hierarchy,{int(f):v for f,v in tex.items()}))
        result=completed['lineage']
        result['frames'][0]['cells']=deepcopy(seed['cells'])
    confirmed_labels={c['cell_id']:c.get('cellLabels',[]) for c in seed['cells']}
    for frame in result['frames'][1:]:
        for cell in frame['cells']:
            if cell['cell_id'] in confirmed_labels:
                cell['cellLabels']=deepcopy(confirmed_labels[cell['cell_id']])
                cell['label_provenance']='Same identity as the user reviewed boundary; no inheritance across division.'
    validate_graph(result)
    if result['frames'][0]['cells']!=seed['cells']:raise AssertionError('Reviewed boundary changed')
    for prior,final in zip(original['frames'][1:],result['frames'][1:]):
        if len(prior['cells'])!=len(final['cells']):raise AssertionError('Boundary integration changed future count')
        old={c['cell_id']:c for c in prior['cells']}
        for c in final['cells']:
            p=old[c['final_proposal_id']]
            if any(c[k]!=p[k] for k in ('center_xyz','shape_matrix')):raise AssertionError('Future body geometry changed')
    result.update(manual_initialization=True,gt_reads=1,future_gt_reads=0,
                  boundary_integration=dict(mode=mode,frame=seed['frame'],future_geometry_unchanged=True),
                  review_status='future_predictions_need_manual_review')
    write_json(out/'lineage.json',result)
    write_json(out/'prediction_seal.json',dict(status='complete',manual_initialization=True,gt_reads=1,future_gt_reads=0,
        lineage_sha256=sha(out/'lineage.json'),stamp=stamp,stage_hashes=store.outputs,boundary_mode=mode,
        future_geometry_unchanged=True))
    print(json.dumps(dict(stage='boundary_finalized',mode=mode,frames=len(result['frames']))),flush=True)
    return result
if __name__=='__main__':finalize(sys.argv[1])
