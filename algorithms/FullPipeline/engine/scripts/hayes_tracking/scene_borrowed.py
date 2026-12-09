"""Borrow complete fitted two-body geometry for two existing independent cells.

A division proposal is also an image-fit candidate. It need not mean the two
bodies share one parent. Source ownership, history, common-image evidence and
explicit structural priors are all checked before reusing its full geometry.
"""
from collections import Counter,defaultdict
from copy import deepcopy
import hashlib,itertools,json,time
import numpy as np
from hayes_tracking.assignment import selected_conflicts
from hayes_tracking.scene_component import _observed,_support
from hayes_tracking.scene_dropout import GeometryOutsideImage
from hayes_tracking.scene_contact import _established
from hayes_tracking.scene_evidence import MODELS,geometry_key


def _source_partition(donor,candidates):
    """Every native source goes to its nearest fitted body in ellipsoid units."""
    groups=[[],[]]
    for source in donor['source_indices']:
        center=np.asarray(candidates[source]['center_xyz'],float);values=[]
        for body in donor['cells']:
            delta=center-np.asarray(body['center_xyz'],float)
            values.append(float(delta@np.linalg.solve(np.asarray(body['shape_matrix'],float),delta)))
        tolerance=16*np.finfo(float).eps*max(1.,*(abs(v) for v in values))
        if not np.isfinite(values).all() or abs(values[0]-values[1])<=tolerance:return None
        groups[int(values[1]<values[0])].append(source)
    return groups if all(groups) else None


def _gate(evidence,name,old='selected'):
    expected=set(MODELS);representatives={n:g[0] for g in evidence.get('geometry_groups',[]) for n in g}
    newrep=representatives.get(name,name);oldrep=representatives.get(old,old)
    if newrep==oldrep:return dict(eligible=False,reason='Rendered geometry is unchanged')
    forward=[d for d in evidence.get('dominance',{}).get(newrep,[]) if d.get('other')==oldrep]
    backward=[d for d in evidence.get('dominance',{}).get(oldrep,[]) if d.get('other')==newrep]
    complete=all(len(ds)==len(expected) and {(d.get('background'),d.get('template')) for d in ds}==expected for ds in (forward,backward))
    some=complete and any(d.get('passes') is True for d in forward)
    opposed=not complete or any(d.get('passes') is True for d in backward)
    return dict(eligible=bool(some and not opposed),all_comparisons_complete=bool(complete),
        some_model_strongly_supports_change=bool(some),some_model_strongly_supports_original=bool(opposed),
        proposed_vs_original=forward,original_vs_proposed=backward,
        all_models_improve=bool(complete and all(d.get('cv_improvement',-np.inf)>0 and d.get('paired_improvement',-np.inf)>0 for d in forward)))


def review_borrowed_geometry(image,parents,candidates,options,chosen,settings,spacing,compare_scenes,
                            historical_separation,score_option,*,protected_hypotheses=()):
    from hayes_tracking.scene_assignment import feasible_scene,structural_identity_priors
    started=time.monotonic();original=list(chosen);generated={};proposals=[]
    audit=dict(schema='independent_borrowed_geometry_review_v1',gt_access=False,changed=False,reviews=[],
        policy='Complete two-body fits may continue two historically independent identities. All native sources remain owned exactly once. Both bodies require full-fit and two-fold positive support in all six image models; at least one model must strongly support the change, no model may strongly support the original, and the explicit structural prior must decrease. Models may disagree in direction; this is not unanimous image improvement. Unique lowest structural prior selects among eligible candidates; numeric ties stay unresolved.',
        source_partition_rule='Assign each consumed native source to its nearest fitted body by squared ellipsoid distance; an exact numeric tie or an empty body source group remains unresolved.',
        protected_hypotheses=sorted(protected_hypotheses))
    if historical_separation is None or score_option is None:
        audit.update(status='not_available',reason='Historical evidence and exact fixed-geometry scoring are required',seconds=time.monotonic()-started)
        return original,[],audit
    owner={i:o for o in original for i in o['source_indices']};protected=set(protected_hypotheses);groups=defaultdict(list)
    # Source-to-current-owner index avoids considering every pair of parents.
    for donor in options:
        if donor.get('kind')!='division' or len(donor.get('cells',[]))!=2 or len(donor['source_indices'])<2:continue
        holders={owner[i]['hypothesis_id']:owner[i] for i in donor['source_indices']}
        if len(holders)!=2 or any(not _observed(o) or o['hypothesis_id'] in protected for o in holders.values()):continue
        pair=tuple(sorted(o['parent_index'] for o in holders.values()));sources=tuple(sorted(donor['source_indices']))
        if donor['parent_index'] not in pair or Counter(i for o in holders.values() for i in o['source_indices'])!=Counter(sources):continue
        groups[(pair,sources)].append(donor)
    available={(o['parent_index'],tuple(sorted(o['source_indices']))) for o in options if _observed(o)}
    cache={};history_cache={}
    for (pair,sources),donors in sorted(groups.items()):
        old=[o for o in original if o['parent_index'] in pair];outside=[o for o in original if o not in old]
        row=dict(parent_indices=list(pair),parent_ids=[parents[p]['cell_id'] for p in pair],sources=list(sources),
            selected_before=[o['hypothesis_id'] for o in old],changed=False,status='needs_review',donors=[],plans={})
        audit['reviews'].append(row)
        if pair not in history_cache:history_cache[pair]=historical_separation(list(pair))
        history=history_cache[pair];established,reason=_established(history);row['history']=history
        if not established:row['reason']=reason;continue
        scenes={'selected':old};seen={};geometry_donors={}
        for donor in sorted(donors,key=lambda o:o['hypothesis_id']):
            key=geometry_key(donor['cells']);geometry_donors.setdefault(key,[]).append(donor['hypothesis_id'])
            if key in seen:continue
            seen[key]=True;partition=_source_partition(donor,candidates)
            receipt=dict(hypothesis_id=donor['hypothesis_id'],source_indices=list(donor['source_indices']),
                source_partition=partition,geometry_optimized=False);row['donors'].append(receipt)
            if partition is None:receipt['reason']='Native source attribution is ambiguous or leaves a body without sources';continue
            for permutation in itertools.permutations(range(2)):
                if any((pi,tuple(sorted(partition[bi]))) not in available for pi,bi in zip(pair,permutation)):continue
                scene=[]
                for pi,bi in zip(pair,permutation):
                    owned=tuple(sorted(partition[bi]));geometry=geometry_key([donor['cells'][bi]]);ck=(pi,owned,geometry)
                    if ck not in cache:
                        body=dict(cell_id=parents[pi]['cell_id'],center_xyz=deepcopy(donor['cells'][bi]['center_xyz']),
                            shape_matrix=deepcopy(donor['cells'][bi]['shape_matrix']),source_candidate_ids=[candidates[i]['cell_id'] for i in owned])
                        before=deepcopy(body)
                        try:
                            terms,domain=score_option(pi,list(owned),[body])
                        except GeometryOutsideImage:
                            receipt.setdefault('outside_image_assignments', []).append(
                                dict(parent_index=pi, donor_body_index=bi))
                            break
                        if body!=before:raise ValueError('Borrowed geometry scoring changed the supplied body')
                        needed=('residual','normalized_residual','motion','shape','complexity','total')
                        if terms.get('exact_full_roi') is not True or any(not np.isfinite(float(terms.get(k,np.nan))) for k in needed):raise ValueError('Borrowed geometry requires finite exact Domain score terms')
                        hid='borrowed_continuation_'+hashlib.sha256(json.dumps((donor['hypothesis_id'],ck),sort_keys=True).encode()).hexdigest()[:20]
                        cache[ck]=dict(hypothesis_id=hid,parent_index=pi,source_indices=list(owned),cells=[body],
                            kind='continuation' if len(owned)==1 else 'merge_correction',terms=deepcopy(terms),
                            borrowed_geometry=dict(donor_hypothesis_id=donor['hypothesis_id'],donor_source_indices=list(sources),
                                donor_body_index=bi,geometry_optimized=False,domain=deepcopy(domain)))
                    scene.append(cache[ck])
                if len(scene) != len(pair) or not feasible_scene(scene,pair,sources,outside):continue
                name='scene_'+hashlib.sha256(json.dumps(sorted(o['hypothesis_id'] for o in scene)).encode()).hexdigest()[:20]
                scenes[name]=scene;row['plans'][name]=dict(hypotheses=[o['hypothesis_id'] for o in scene],donor=donor['hypothesis_id'],
                    parent_source_assignment=[dict(parent_index=o['parent_index'],sources=o['source_indices']) for o in scene])
                for o in scene:generated[o['hypothesis_id']]=o
        if len(scenes)==1:row['reason']='No full feasible independent assignment of complete donor geometry';continue
        priors,pa=structural_identity_priors(scenes,settings);row['structural_priors']=pa
        evidence=compare_scenes(image,{n:[c for o in scene for c in o['cells']] for n,scene in scenes.items()},
            [c for o in outside for c in o['cells']],spacing,extent=settings['roi_extent_multiplier'],selected_name='selected',motion_priors=priors)
        row['image_evidence']=evidence
        if evidence.get('status') not in ('selected','needs_review'):
            insufficient=evidence.get('status') in ('flat_image','insufficient_blocks','outside_image')
            row.update(status='needs_review' if insufficient else 'incomplete',
                reason='Observation has insufficient image evidence' if insufficient else 'Common image review did not complete');continue
        eligible=[]
        for name in sorted(row['plans']):
            support=_support(evidence,name,2);gate=_gate(evidence,name);lower=priors is not None and priors[name]<priors['selected']
            accepted=support['supported'] and gate['eligible'] and lower
            row['plans'][name].update(positive_support=support,image_gate=gate,lower_structural_prior=bool(lower),eligible=bool(accepted))
            if accepted:eligible.append((priors[name],name))
        if not eligible:row['reason']='No complete borrowed scene meets history, image support and structural checks';continue
        eligible.sort();tol=16*np.finfo(float).eps*max(1.,*(abs(x[0]) for x in eligible));row['numeric_prior_tolerance']=float(tol)
        if len(eligible)>1 and eligible[1][0]-eligible[0][0]<=tol:row['reason']='Supported independent geometry assignments tie on structural prior';continue
        name=eligible[0][1];new=scenes[name];row.update(status='proposed',reason='Established histories and supported joint geometry improve explicit structural consistency',
            selected_after=[o['hypothesis_id'] for o in new],selected_name=name)
        proposals.append((old,new,row))
    blocked=set()
    for i,(left_old,left_new,_) in enumerate(proposals):
        left_ids={o['hypothesis_id'] for o in left_old}
        for j in range(i+1,len(proposals)):
            right_old,right_new,_=proposals[j]
            if left_ids&{o['hypothesis_id'] for o in right_old} or selected_conflicts(left_new+right_new,list(range(4)))[:2]!=(set(),set()):blocked.update((i,j))
    remove=set();add=[]
    for i,(old,new,row) in enumerate(proposals):
        if i in blocked:row.update(status='needs_review',reason='Supported repairs compete for existing identities or conflict geometrically');continue
        remove.update(o['hypothesis_id'] for o in old);add.extend(new);row.update(status='corrected',changed=True)
    selected=[o for o in original if o['hypothesis_id'] not in remove]+add
    if Counter(i for o in original for i in o['source_indices'])!=Counter(i for o in selected for i in o['source_indices']):raise RuntimeError('Borrowed geometry changed source ownership')
    if Counter(o['parent_index'] for o in original)!=Counter(o['parent_index'] for o in selected):raise RuntimeError('Borrowed geometry changed parent ownership')
    if selected_conflicts(selected,list(range(len(selected))))[:2]!=(set(),set()):raise RuntimeError('Borrowed geometry introduced a full-frame conflict')
    audit.update(changed=bool(remove),changed_count=sum(r['changed'] for r in audit['reviews']),
        status='incomplete' if any(r['status']=='incomplete' for r in audit['reviews']) else 'complete',seconds=time.monotonic()-started)
    return selected,list(generated.values()),audit
