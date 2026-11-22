"""Restore historically separated identities when all image models oppose a merge.

This policy resolves body count separately from geometry variants. It is an
explicit continuity preference, not a calibrated posterior or proof of biology.
"""
import numpy as np
from hayes_tracking.scene_evidence import MODELS
from hayes_tracking.scene_contact import is_independent_continuation_scene


def persistent_scene_choice(scenes, evidence, structural, history, *, competing=False):
    audit = dict(schema='historical_scene_continuity_v1', changed=False,
        status='needs_review', gt_access=False, history=history, candidates={},
        policy='Previously separated independent identities; every declared model improves held-out voxel MSE and paired block loss versus merged scene, at least one passes the existing full comparison gate. Unique lowest explicit structural prior selects among feasible independent continuations. No residual or endpoint total is used for this final geometric choice.')
    selected = scenes['selected']
    if (competing or evidence.get('status') != 'needs_review'
            or sum(len(o['cells']) for o in selected) != 1
            or len(selected) != 2
            or sum(o['kind']=='disappearance' for o in selected) != 1):
        audit.update(status='not_applicable', reason='Requires one merged body and one lost identity, unresolved image review, and no competing identity restoration')
        return None, audit
    if not history.get('complete') or not history.get('separated'):
        audit['reason']='No completed historical image evidence of separated independent bodies'
        return None, audit
    if structural is None:
        audit['reason']='Missing finite explicit structural priors'
        return None, audit
    expected=set(MODELS)
    models=evidence.get('model_reports',[])
    if (len(models)!=len(expected) or {(m.get('background'),m.get('template')) for m in models} != expected
            or any(m.get('status')!='scored' for m in models)):
        audit['reason']='Image comparison did not complete all declared fluorescence models'
        return None,audit
    eligible=[]
    for name, scene in scenes.items():
        if not is_independent_continuation_scene(scene):
            continue
        comparisons=[x for x in evidence.get('dominance',{}).get(name,[]) if x.get('other')=='selected']
        complete=(len(comparisons)==len(expected) and
                  {(x.get('background'),x.get('template')) for x in comparisons}==expected)
        positive=complete and all(np.isfinite(x.get('cv_improvement',np.nan)) and x['cv_improvement']>0
            and np.isfinite(x.get('paired_improvement',np.nan)) and x['paired_improvement']>0 for x in comparisons)
        strong=complete and any(x.get('passes') is True for x in comparisons)
        prior=structural.get(name)
        finite=prior is not None and np.isfinite(prior)
        body_support = None
        if history.get('observed_division_endpoint_used'):
            from hayes_tracking.scene_component import _support
            body_support = _support(evidence, name, sum(len(o['cells']) for o in scene))
        supported = body_support is None or body_support['supported']
        accepted=positive and strong and finite and supported
        audit['candidates'][name]=dict(all_models_improve=bool(positive),
            some_model_passes_full_gate=bool(strong),structural_prior=prior,
            eligible=bool(accepted),comparisons=comparisons,
            birth_endpoint_current_body_support=body_support)
        if accepted:eligible.append((float(prior),name))
    if not eligible:
        audit['reason']='No independent continuation scene has consistent current image support'
        return None,audit
    eligible.sort()
    tolerance=16*np.finfo(float).eps*max(1.,*(abs(v) for v,_ in eligible))
    audit['structural_numeric_tie_tolerance']=float(tolerance)
    if len(eligible)>1 and eligible[1][0]-eligible[0][0]<=tolerance:
        audit['reason']='Independent continuation scenes tie on structural prior; identity remains unresolved'
        return None,audit
    winner=eligible[0][1]
    audit.update(status='corrected',changed=True,selected_name=winner,
                 reason='Historical separation and consistent current image support preserve two existing identities')
    return winner,audit


def historical_basin_separation(lineage, frame, parents, indices, spacing, image_loader, *,
                                observed_division_endpoints=False):
    """Read only earlier algorithm observations and raw images, never GT files."""
    from hayes_joint.physical_evidence import _saddle
    if not isinstance(observed_division_endpoints, bool):
        raise ValueError('observed_division_endpoints must be an explicit boolean')
    audit=dict(complete=True,separated=False,reviewed_independent_boundary=False,frames=[],gt_access=False,
               policy='Unbroken independent continuations to previously observed 3D basins or explicit distinct identities in the reviewed initial boundary. A reviewed contact does not imply a visible dark valley.')
    audit['observed_division_endpoints_enabled'] = observed_division_endpoints
    audit['observed_division_endpoint_used'] = False
    audit['birth_endpoint_evidence_scope'] = ('A complete binary event validates only ledger structure. Distinct daughter bodies and positive raw birth-image basin separation support preserving two observed bodies, but do not certify the old mother-daughter relationship as biological division. The optional path also requires positive per-body current image support in every declared model and validation fold.')
    frames={}
    for record in lineage['frames']:
        f=int(record['frame'])
        if f>=frame:continue
        cells={c['cell_id']:c for c in record['cells']}
        if f in frames or len(cells)!=len(record['cells']):
            audit.update(complete=False,reason='Duplicate historical frame or identity');return audit
        frames[f]=cells
    keys=[(frame-1,parents[i]['cell_id']) for i in indices]
    if len(keys)!=2 or len(set(keys))!=2 or frame-1 not in frames:
        audit['reason']='Missing distinct preceding algorithm observations';return audit
    for i,key in zip(indices,keys):
        saved=frames[key[0]].get(key[1])
        if saved is None or not np.array_equal(saved['center_xyz'],parents[i]['center_xyz']) or not np.array_equal(saved['shape_matrix'],parents[i]['shape_matrix']):
            audit['reason']='History does not match current parent geometry';return audit
    incoming={}
    outgoing={}
    for e in lineage['edges']:
        key=(int(e['to_frame']),e['to_cell_id'])
        if key in incoming:
            audit.update(complete=False,reason='History contains multiple incoming links');return audit
        source=(int(e['from_frame']),e['from_cell_id'])
        outgoing.setdefault(source,[]).append(key)
        incoming[key]=(source[0],source[1],e['kind'])
    walked_continuations = 0
    def valid_endpoint(key, previous):
        if previous is None:
            return False
        pf, pid, kind = previous
        if pf != key[0]-1 or pid not in frames.get(pf, {}):
            return False
        children = outgoing.get((pf, pid), [])
        if kind == 'continuation':
            return pid == key[1] and children == [key]
        if kind != 'division' or len(children) != 2 or len(set(children)) != 2:
            return False
        # Validate the complete binary division, including the other daughter.
        # Merely relabeling one incoming edge must not certify independence.
        return all(f == key[0] and cid != pid
                   and incoming.get((f, cid)) == (pf, pid, 'division')
                   and frames.get(f, {}).get(cid, {}).get('parent_id') == pid
                   for f, cid in children)
    while True:
        cells=[frames.get(f,{}).get(cid) for f,cid in keys]
        if any(c is None for c in cells):break
        previous=[incoming.get(key) for key in keys]
        reviewed_boundary=(keys[0][0]==min(frames) and all(c.get('initialization')=='human_reviewed_boundary' for c in cells))
        continuation=(all(p is not None and p[2]=='continuation' and p[0]==key[0]-1 and p[1]==key[1]
                          and p[1] in frames.get(p[0],{})
                          and outgoing.get((p[0],p[1])) == [key]
                          for p,key in zip(previous,keys)) and
                      len({(p[0],p[1]) for p in previous})==len(keys))
        # A later independently continuing pair may reach one daughter's
        # first recorded frame. Inspect that actual image before stopping;
        # never follow a division backwards and substitute its mother. The default path
        # does not use sisters from the same division; the explicit optional
        # birth-image path below can inspect those two actual observed bodies.
        division_endpoint = (walked_continuations > 0
            and all(valid_endpoint(key, p) for key, p in zip(keys, previous))
            and any(p[2] == 'division' for p in previous)
            and len({(p[0], p[1]) for p in previous}) == len(keys))
        distinct_geometry = not (np.array_equal(cells[0]['center_xyz'], cells[1]['center_xyz'])
            and np.array_equal(cells[0]['shape_matrix'], cells[1]['shape_matrix']))
        delta = np.asarray(cells[0]['center_xyz'], float) - np.asarray(cells[1]['center_xyz'], float)
        center_radii = [float(delta @ np.linalg.solve(np.asarray(c['shape_matrix'], float), delta))
                        for c in cells]
        # This optional witness is the actual daughter pair in its recorded
        # birth image, never two copies of a shared mother. The complete binary
        # ledger and non-contained distinct bodies must exist before pixels are read.
        observed_endpoint = (observed_division_endpoints
            and all(valid_endpoint(key, p) for key, p in zip(keys, previous))
            and any(p[2] == 'division' for p in previous)
            and distinct_geometry and all(np.isfinite(r) and r > 1 for r in center_radii))
        if not reviewed_boundary and not continuation and not division_endpoint and not observed_endpoint:
            audit['reason']='History stops at missing link, division, or unreviewed initialization';break
        f=keys[0][0];saddle=_saddle(image_loader(f),cells,np.asarray(spacing))
        if not np.isfinite(saddle):
            audit.update(complete=False,reason='Nonfinite historical image evidence');return audit
        distinct_geometry = not (np.array_equal(cells[0]['center_xyz'], cells[1]['center_xyz'])
                                 and np.array_equal(cells[0]['shape_matrix'], cells[1]['shape_matrix']))
        audit['frames'].append(dict(frame=f,cell_ids=[k[1] for k in keys],saddle=float(saddle),reviewed_boundary=reviewed_boundary,
                                   division_endpoint=division_endpoint,
                                   observed_division_endpoint=observed_endpoint,
                                   center_containment_squared_radii=center_radii,
                                   common_parent=bool(all(p is not None for p in previous) and len({(p[0], p[1]) for p in previous}) == 1)))
        if saddle>0:
            audit.update(separated=True, observed_division_endpoint_used=bool(observed_endpoint and not continuation),
                reason=('Distinct non-contained daughter bodies have positive basin separation in the actual recorded birth image; complete event structure does not certify biological ancestry and parent geometry was not duplicated'
                        if observed_endpoint and not continuation else 'Distinct basins observed on independent histories'));return audit
        if reviewed_boundary and distinct_geometry:
            audit.update(reviewed_independent_boundary=True,
                         reviewed_independent_initialization=dict(frame=f, cell_ids=[k[1] for k in keys]),
                         reason='Distinct identities explicitly supplied in the reviewed initial frame, even though their fluorescence is connected')
            return audit
        if division_endpoint or observed_endpoint:
            audit['reason']='No basin separation at the structurally complete division endpoint; earlier mother identities were not substituted'
            break
        if not continuation:break
        keys=[(p[0],p[1]) for p in previous]
        walked_continuations += 1
    audit.setdefault('reason','No positive historical basin separation')
    return audit
