"""Review missed divisions using complete candidate fits and shared raw voxels.

One source group with one mother can describe two new daughters, but must not
rename two historically independent cells as daughters. Size alone never creates
this event. No GT, cell identifiers or frame numbers select a repair.
"""
from collections import Counter
import time
import numpy as np
from hayes_tracking.assignment import selected_conflicts
from hayes_tracking.scene_component import _observed, _support
from hayes_tracking.scene_contact import _established
from hayes_tracking.scene_evidence import MODELS, geometry_key
from hayes_tracking.scene_evidence import validate_dominance_rejection


def _history_claims(mother, options, chosen, parents, settings, historical_separation):
    from hayes_tracking.scene_assignment import structural_identity_priors
    sources=set(mother['source_indices']);mp=mother['parent_index']
    if len(sources)<2:return [],False
    buckets={}
    for o in options:
        if _observed(o) and set(o['source_indices'])<sources:
            buckets.setdefault(o['parent_index'],[]).append(o)
    if mp not in buckets:return [],False
    current={o['parent_index']:o for o in chosen if o['parent_index'] is not None}
    claims=[];incomplete=False
    for partner in sorted(set(buckets)-{mp}):
        now=current[partner];priors,_=structural_identity_priors({'current':[now]},settings)
        if priors is None:
            incomplete=True;continue
        plausible=[]
        for b in buckets[partner]:
            bp,_=structural_identity_priors({'candidate':[b]},settings)
            if bp is None or bp['candidate']>=priors['current']:continue
            for a in buckets[mp]:
                if (Counter(a['source_indices']+b['source_indices'])==Counter(sources)
                        and selected_conflicts([a,b],[0,1])[:2]==(set(),set())):
                    plausible.append([a['hypothesis_id'],b['hypothesis_id']])
        if not plausible:continue
        history=historical_separation(sorted((mp,partner))) if historical_separation is not None else {'complete':False,'reason':'No historical identity callback'}
        established,reason=_established(history)
        claims.append(dict(parent_indices=sorted((mp,partner)),parent_ids=[parents[p]['cell_id'] for p in sorted((mp,partner))],
            history=history,established=bool(established),reason=reason,partitions=plausible))
        if not history.get('complete'):incomplete=True
    return claims,incomplete


def review_divisions(image,parents,candidates,options,chosen,settings,spacing,compare_scenes,
                     historical_separation=None,*,protected_hypotheses=()):
    from hayes_tracking.scene_assignment import feasible_scene
    started=time.monotonic();original=list(chosen)
    audit=dict(schema='single_mother_division_review_v1',gt_access=False,changed=False,reviews=[],
        policy='Complete same-mother same-source division proposals are compared with the selected single body on common raw voxels with all other bodies fixed. Both daughters must have positive full-fit and both-fold support in all six models, and all six CV, paired block and geometry BIC gates must pass. Established independent identity claims take precedence. Among supported equal-body-count proposals, the lowest recorded optimized cost selects geometry; a numeric tie between distinct geometries stays unresolved. Volume is reported, never a split rule.',
        protected_hypotheses=sorted(protected_hypotheses))
    protected=set(protected_hypotheses);proposals=[]
    for mother in sorted(original,key=lambda o:o['hypothesis_id']):
        if not _observed(mother) or mother['hypothesis_id'] in protected:continue
        pi=mother['parent_index'];sources=mother['source_indices'];outside=[o for o in original if o is not mother]
        variants=[o for o in options if o.get('kind')=='division' and o.get('parent_index')==pi
            and len(o.get('cells',[]))==2 and Counter(o['source_indices'])==Counter(sources)
            and not o.get('shared_observation') and feasible_scene([o],[pi],sources,outside)]
        if not variants:continue
        row=dict(parent_index=pi,parent_id=parents[pi]['cell_id'],selected_before=mother['hypothesis_id'],sources=list(sources),
            changed=False,status='needs_review',alternatives=[])
        audit['reviews'].append(row)
        claims,incomplete=_history_claims(mother,options,original,parents,settings,historical_separation)
        row['independent_identity_claims']=claims
        if incomplete or any(c['established'] for c in claims):
            row.update(reason='Existing independent identity evidence must be resolved before assigning daughters' if not incomplete else 'Independent identity review is incomplete')
            continue
        # Distinct optimized geometries remain candidates. Exact geometry duplicates
        # do not multiply image fits, but keep the minimum declared old objective.
        by_geometry={}
        for candidate in variants:
            value=candidate.get('terms',{}).get('total')
            if value is None or not np.isfinite(float(value)):continue
            key=geometry_key(candidate['cells'])
            if key not in by_geometry or (float(value),candidate['hypothesis_id']) < (float(by_geometry[key]['terms']['total']),by_geometry[key]['hypothesis_id']):by_geometry[key]=candidate
        eligible=[]
        parent_log=.5*np.linalg.slogdet(parents[pi]['shape_matrix'])[1]
        for candidate in sorted(by_geometry.values(),key=lambda o:o['hypothesis_id']):
            tick=time.monotonic();evidence=compare_scenes(image,{'selected':mother['cells'],'division':candidate['cells']},
                [c for o in outside for c in o['cells']],spacing,extent=settings['roi_extent_multiplier'],selected_name='selected',
                required_dominance=('division','selected'))
            if evidence.get('status')=='ruled_out':
                validate_dominance_rejection(evidence)
                row['alternatives'].append(dict(hypothesis_id=candidate['hypothesis_id'],seconds=time.monotonic()-tick,
                    image_evidence=evidence,eligible=False,all_six_comparison_gates=False,
                    logically_ruled_out=True,positive_support=dict(supported=False,
                        reason='A completed model already disproves required all-model dominance; remaining support tests cannot make this candidate eligible'),
                    daughter_sum_volume_ratio_to_parent=float(sum(np.exp(.5*np.linalg.slogdet(c['shape_matrix'])[1]-parent_log) for c in candidate['cells'])),
                    recorded_same_body_count_cost=float(candidate['terms']['total'])))
                continue
            support=_support(evidence,'division',2)
            comparisons=[x for x in evidence.get('dominance',{}).get('division',[]) if x.get('other')=='selected']
            passed=(len(comparisons)==len(MODELS) and {(x.get('background'),x.get('template')) for x in comparisons}==set(MODELS)
                and all(x.get('passes') is True for x in comparisons))
            report=dict(hypothesis_id=candidate['hypothesis_id'],seconds=time.monotonic()-tick,image_evidence=evidence,
                positive_support=support,all_six_comparison_gates=bool(passed),eligible=bool(passed and support['supported']),
                daughter_sum_volume_ratio_to_parent=float(sum(np.exp(.5*np.linalg.slogdet(c['shape_matrix'])[1]-parent_log) for c in candidate['cells'])),
                recorded_same_body_count_cost=float(candidate['terms']['total']))
            row['alternatives'].append(report)
            if evidence.get('status') not in ('selected','needs_review'):
                insufficient=evidence.get('status') in ('flat_image','insufficient_blocks','outside_image')
                row.update(status='needs_review' if insufficient else 'incomplete',
                    reason='Observation has insufficient image evidence; no division is selected' if insufficient else 'An image comparison did not complete; no division is selected',
                    image_evidence_unavailable=True)
                eligible=[];break
            if report['eligible']:eligible.append(candidate)
        if row.get('image_evidence_unavailable'):continue
        if not eligible:
            row.update(reason='No feasible division has complete six-model and both-fold support');continue
        eligible.sort(key=lambda o:(float(o['terms']['total']),o['hypothesis_id']))
        tol=16*np.finfo(float).eps*max(1.,*(abs(float(o['terms']['total'])) for o in eligible));row['numeric_cost_tolerance']=float(tol)
        if len(eligible)>1 and float(eligible[1]['terms']['total'])-float(eligible[0]['terms']['total'])<=tol:
            row.update(reason='Supported distinct division geometries tie on recorded cost');continue
        winner=eligible[0];row.update(status='proposed',reason='All six image models support both new daughters',selected_after=winner['hypothesis_id'])
        proposals.append((mother,winner,row))
    # Every proposal was checked against the unchanged full frame. Simultaneous
    # replacements can still conflict with each other: keep all such components
    # unresolved instead of allowing input order to choose a cell.
    blocked=set()
    for i,(_,left,_) in enumerate(proposals):
        for j in range(i+1,len(proposals)):
            right=proposals[j][1]
            if selected_conflicts([left,right],[0,1])[:2]!=(set(),set()):blocked.update((i,j))
    replacements={}
    for i,(before,after,row) in enumerate(proposals):
        if i in blocked:row.update(status='needs_review',reason='Supported division replacements conflict with each other');continue
        replacements[before['hypothesis_id']]=after;row.update(status='corrected',changed=True)
    selected=[replacements.get(o['hypothesis_id'],o) for o in original]
    if selected_conflicts(selected,list(range(len(selected))))[:2]!=(set(),set()):raise RuntimeError('Division review introduced a geometric conflict')
    if Counter(i for o in original for i in o['source_indices'])!=Counter(i for o in selected for i in o['source_indices']):raise RuntimeError('Division review changed source ownership')
    audit.update(changed=bool(replacements),status='incomplete' if any(r['status']=='incomplete' for r in audit['reviews']) else 'complete',
        changed_count=len(replacements),seconds=time.monotonic()-started)
    return selected,audit
