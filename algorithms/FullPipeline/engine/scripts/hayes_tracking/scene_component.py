"""Review a fused observation without freezing displaced neighboring identities.

A conditional global assignment is a proposal, not a biological decision. It
keeps two established parents on separate observed bodies in the source group,
then lets every unverified outside assignment move. Complete changed components
are scored on common voxels. No GT or dataset/frame-specific rule is consulted.
"""
from collections import Counter
import time
import numpy as np
from hayes_tracking.assignment import body_conflict, solve_options, selected_conflicts
from hayes_tracking.scene_contact import _established, _positive_bodies
from hayes_tracking.scene_evidence import MODELS


ONE_BODY_KINDS = ('continuation', 'merge_correction')


def _observed(o):
    return (o.get('parent_index') is not None and o.get('kind') in ONE_BODY_KINDS
            and len(o.get('cells', [])) == 1 and bool(o.get('source_indices'))
            and not o.get('shared_observation'))


def _condition_met(selection, condition):
    pair = set(condition['parents']); sources = set(condition['sources'])
    chosen = [o for o in selection if o['parent_index'] in pair]
    return (len(chosen) == 2 and all(_observed(o) for o in chosen)
            and Counter(i for o in chosen for i in o['source_indices']) == Counter(sources))


def _resources(options):
    return ({o['parent_index'] for o in options if o['parent_index'] is not None},
            {i for o in options for i in o['source_indices']})


def _support(evidence, name, count):
    expected = set(MODELS); models = evidence.get('model_reports', [])
    representative = next((g[0] for g in evidence.get('geometry_groups', []) if name in g), name)
    if (evidence.get('status') not in ('selected', 'needs_review') or len(models) != len(expected) or {(m.get('background'),m.get('template')) for m in models} != expected
            or any(m.get('status') != 'scored' for m in models)):
        return dict(supported=False, reason='All six image models must complete')
    reports=[]
    for model in models:
        plan=model.get('plans',{}).get(representative,{})
        per=1 if model['template']=='mask' else 2
        full=_positive_bodies(plan.get('target_weights'),count,per)
        folds=plan.get('cv_fits',[])
        checks=[]
        if isinstance(folds,list) and len(folds)==2:
            for fold in folds:
                weights=fold.get('body_weights') if isinstance(fold,dict) else None
                checks.append(_positive_bodies(weights[-count*per:] if isinstance(weights,list)
                    and len(weights)>=count*per else None,count,per))
        supported=plan.get('body_count')==count and full['supported'] and len(checks)==2 and all(c['supported'] for c in checks)
        reports.append(dict(background=model['background'],template=model['template'],
                            full=full,folds=checks,supported=bool(supported)))
    return dict(supported=all(r['supported'] for r in reports),models=reports)


def review_components(image, parents, candidates, options, chosen, settings, spacing,
                      compare_scenes, historical_separation, *, protected_hypotheses=(),
                      solve=solve_options):
    from hayes_tracking.scene_assignment import structural_identity_priors
    started=time.monotonic(); chosen=list(chosen)
    audit=dict(schema='established_identity_component_review_v1',gt_access=False,
        changed=False,conditions=[],proposals=[],components=[],
        policy='Use existing observed one-body partitions of an overinclusive source group; preserve established identities while globally reallocating unverified neighbors. Complete changed component needs positive target support in every image model and fold, lower validation and paired block loss in all six models, at least one existing full comparison gate, and a strictly lower explicit structural prior. Conflicting restorations without a common feasible proposal remain unresolved.',
        protected_hypotheses=sorted(protected_hypotheses))
    if historical_separation is None:
        audit.update(status='not_available',reason='No historical identity callback',seconds=time.monotonic()-started)
        return chosen,audit
    by_parent={o['parent_index']:o for o in chosen if o['parent_index'] is not None}
    original_ids={o['hypothesis_id'] for o in chosen}
    event_locks={o['hypothesis_id'] for o in chosen
        if not _observed(o) and o['kind']!='disappearance'}
    locked=event_locks|{o['hypothesis_id'] for o in chosen if o['hypothesis_id'] in set(protected_hypotheses)}
    locked_options=[o for o in chosen if o['hypothesis_id'] in locked]
    locked_parents,locked_sources=_resources(locked_options)
    # Previously accepted image/history repairs cannot be undone merely to
    # recover the older local objective. Other current assignments stay free.
    # The solver must search only plans this review can actually validate.
    # A new shared body, division or endpoint cannot be judged by this ordinary
    # continuation component. Letting it win first and rejecting the entire
    # solution would hide an otherwise feasible independent restoration.
    # Already selected nonordinary events stay intact; a selected disappearance
    # may be replaced by an observed continuation.
    available=[o for o in options if o['hypothesis_id'] in locked or
        (o['parent_index'] not in locked_parents and not set(o['source_indices']) & locked_sources
         and (o['hypothesis_id'] in original_ids or _observed(o)))]
    audit['conditional_search_scope']=dict(locked_current_event_ids=sorted(event_locks),
        available_count=len(available),excluded_count=len(options)-len(available),
        rule='New choices are ordinary observed single-body continuations only. Existing nonordinary events remain fixed. Previously selected disappearances may be replaced by observed continuations.')
    observed=[o for o in available if _observed(o)]
    structural={}
    for o in available:
        p,_=structural_identity_priors({'option':[o]},settings)
        structural[o['hypothesis_id']]=None if p is None else p['option']
    unique={};history_cache={}
    for merge in sorted(chosen,key=lambda o:o['hypothesis_id']):
        sources=frozenset(merge['source_indices']);mp=merge['parent_index']
        if not _observed(merge) or len(sources)<2 or mp in locked_parents:continue
        buckets={}
        for o in observed:
            s=set(o['source_indices'])
            if s and s<sources:buckets.setdefault(o['parent_index'],[]).append(o)
        if mp not in buckets:continue
        for partner in sorted(set(buckets)-{mp}):
            if partner in locked_parents:continue
            current=by_parent[partner];current_prior=structural.get(current['hypothesis_id'])
            if current_prior is None:continue
            # An already observed identity is relevant only if a proposal back
            # inside the fused region improves its motion/shape prior. This
            # excludes unrelated neighboring cells without a distance cutoff.
            viable=[o for o in buckets[partner] if structural.get(o['hypothesis_id']) is not None
                    and structural[o['hypothesis_id']] < current_prior]
            if not viable:continue
            # Only complementary source sets can coexist; count feasible pairs
            # without materializing the Cartesian product of fitted variants.
            complementary={}
            for b in viable:
                key=tuple(sorted(b['source_indices']))
                if len(set(key))==len(key):complementary.setdefault(key,[]).append(b)
            partition_count=0
            for a in buckets[mp]:
                owned=set(a['source_indices'])
                if len(owned)!=len(a['source_indices']):continue
                for b in complementary.get(tuple(sorted(sources-owned)),[]):
                    if selected_conflicts([a,b],[0,1])[:2]==(set(),set()):partition_count+=1
            if not partition_count:continue
            pair=tuple(sorted((mp,partner)));key=(pair,tuple(sorted(sources)))
            if key in unique:continue
            if pair not in history_cache:history_cache[pair]=historical_separation(list(pair))
            history=history_cache[pair];established,reason=_established(history)
            condition=dict(parents=list(pair),parent_ids=[parents[p]['cell_id'] for p in pair],
                sources=sorted(sources),merged_hypothesis=merge['hypothesis_id'],history=history,
                internally_feasible_partitions=partition_count,status='established' if established else 'not_established',reason=reason)
            audit['conditions'].append(condition)
            if established:unique[key]=condition
    original_ids={o['hypothesis_id'] for o in chosen};proposals=[];dedupe={}
    for key,condition in sorted(unique.items()):
        pair=set(condition['parents']);sources=set(condition['sources'])
        restricted=[]
        for o in available:
            if o['parent_index'] in pair:
                if _observed(o) and set(o['source_indices']) < sources:restricted.append(o)
            elif not set(o['source_indices']) & sources:restricted.append(o)
        tick=time.monotonic()
        try:
            replacement,solver=solve(parents,candidates,restricted,float(settings.get('component_solver_seconds',120.)))
        except RuntimeError as exc:
            if 'infeasible' not in str(exc).lower():raise
            audit['proposals'].append(dict(condition=condition,status='infeasible',reason=str(exc),seconds=time.monotonic()-tick))
            continue
        if not _condition_met(replacement,condition):raise RuntimeError('Conditional assignment lost its required independent identities')
        new_ids={o['hypothesis_id'] for o in replacement};old=[o for o in chosen if o['hypothesis_id'] not in new_ids];new=[o for o in replacement if o['hypothesis_id'] not in original_ids]
        receipt=dict(condition=condition,status='proposed',seconds=time.monotonic()-tick,
            selected_hypotheses=sorted(new_ids),changed_from=[o['hypothesis_id'] for o in old],
            changed_to=[o['hypothesis_id'] for o in new],solver=solver)
        audit['proposals'].append(receipt)
        # This review preserves established one-body trajectories. A different
        # biological event needs its own complete event model, not this repair.
        if any(len(o['cells'])>1 for o in old) or any(not _observed(o) for o in new):
            receipt.update(status='needs_review',reason='Changed component also creates endpoints or divisions')
            continue
        signature=tuple(sorted(new_ids))
        if signature in dedupe:
            dedupe[signature]['conditions'].append(condition);continue
        proposal=dict(selection=replacement,old=old,new=new,conditions=[condition],receipt=receipt)
        proposals.append(proposal);dedupe[signature]=proposal
    # Components include shared ownership and possible cross-proposal body
    # conflicts, so independent components can be applied simultaneously.
    adjacency={i:set() for i in range(len(proposals))}
    for i,p in enumerate(proposals):
        pp,ps=_resources(p['old']+p['new'])
        for j,q in enumerate(proposals[:i]):
            qp,qs=_resources(q['old']+q['new'])
            conflict=bool(pp&qp or ps&qs)
            if not conflict:
                conflict=any(body_conflict(a,b) for x in p['new'] for a in x['cells']
                             for y in q['new'] for b in y['cells'])
            if conflict:adjacency[i].add(j);adjacency[j].add(i)
    unseen=set(adjacency);accepted=[]
    while unseen:
        pending=[min(unseen)];indices=set()
        while pending:
            i=pending.pop()
            if i in indices:continue
            indices.add(i);pending.extend(adjacency[i]-indices)
        unseen-=indices;group=[proposals[i] for i in sorted(indices)]
        altered_ids={o['hypothesis_id'] for p in group for o in p['old']}
        baseline=[o for o in chosen if o['hypothesis_id'] in altered_ids]
        outside=[o for o in chosen if o['hypothesis_id'] not in altered_ids]
        outside_ids={o['hypothesis_id'] for o in outside}
        touched_parents,touched_sources=_resources([o for p in group for o in p['old']+p['new']])
        conditions=[c for c in unique.values() if set(c['parents']) & touched_parents
                    or set(c['sources']) & touched_sources]
        scenes={'selected':baseline};eligible={}
        component=dict(status='needs_review',changed=False,conditions=conditions,
                       selected_before=[o['hypothesis_id'] for o in baseline],candidates={})
        for index,p in enumerate(group):
            name=f'component_{index:04d}'
            scene=[o for o in p['selection'] if o['hypothesis_id'] not in outside_ids]
            scenes[name]=scene
            eligible[name]=all(_condition_met(p['selection'],c) for c in conditions)
            component['candidates'][name]=dict(hypotheses=[o['hypothesis_id'] for o in scene],
                                              preserves_all_proposed_pairs=eligible[name])
        if not any(eligible.values()):
            component['reason']='Conflicting historical restoration conditions have no common feasible proposal'
            audit['components'].append(component);continue
        priors,pa=structural_identity_priors(scenes,settings);component['identity_priors']=pa
        evidence=compare_scenes(image,{n:[c for o in s for c in o['cells']] for n,s in scenes.items()},
            [c for o in outside for c in o['cells']],spacing,extent=settings['roi_extent_multiplier'],
            selected_name='selected',motion_priors=priors)
        component['image_evidence']=evidence;winners=[]
        for name,scene in scenes.items():
            if name=='selected':continue
            record=component['candidates'][name]
            support=_support(evidence,name,sum(len(o['cells']) for o in scene));record['current_support']=support
            representatives={n:g[0] for g in evidence.get('geometry_groups',[]) for n in g}
            representative=representatives.get(name,name)
            selected_rep=representatives.get('selected','selected')
            comparisons=[c for c in evidence.get('dominance',{}).get(representative,[])
                         if c.get('other')==selected_rep]
            complete=(len(comparisons)==len(MODELS) and {(c.get('background'),c.get('template')) for c in comparisons}==set(MODELS))
            positive=complete and all(np.isfinite(c.get('cv_improvement',np.nan)) and c['cv_improvement']>0
                and np.isfinite(c.get('paired_improvement',np.nan)) and c['paired_improvement']>0 for c in comparisons)
            strong=complete and any(c.get('passes') is True for c in comparisons)
            lower=priors is not None and priors[name]<priors['selected']
            good=eligible[name] and support['supported'] and positive and strong and lower
            record.update(all_models_improve=bool(positive),some_model_passes_full_gate=bool(strong),
                          lower_structural_prior=bool(lower),eligible=bool(good))
            if good:winners.append((priors[name],name))
        winners.sort()
        if winners:
            tolerance=16*np.finfo(float).eps*max(1.,*(abs(v) for v,_ in winners))
            if len(winners)==1 or winners[1][0]-winners[0][0]>tolerance:
                winner=winners[0][1];accepted.append((altered_ids,scenes[winner]))
                component.update(status='corrected',changed=True,selected_name=winner,
                    selected_after=[o['hypothesis_id'] for o in scenes[winner]],
                    reason='Established independent identities and complete component evidence support the reassignment')
            else:component['reason']='Qualifying complete component plans tie on explicit structural prior'
        else:component['reason']='No complete component meets history, current support, image and structural checks'
        audit['components'].append(component)
    replaced={hid for ids,_ in accepted for hid in ids}
    result=[o for o in chosen if o['hypothesis_id'] not in replaced]+[o for _,scene in accepted for o in scene]
    if (Counter(o['parent_index'] for o in result if o['parent_index'] is not None)!=Counter(range(len(parents)))
            or Counter(i for o in result for i in o['source_indices'])!=Counter(range(len(candidates)))
            or selected_conflicts(result,range(len(result)))[:2]!=(set(),set())):
        raise RuntimeError('Component review violated complete frame ownership or geometry')
    audit.update(changed=bool(accepted),status='corrected' if accepted else 'unchanged',
                 conditional_solves=len(audit['proposals']),unique_proposals=len(proposals),seconds=time.monotonic()-started)
    return result,audit
