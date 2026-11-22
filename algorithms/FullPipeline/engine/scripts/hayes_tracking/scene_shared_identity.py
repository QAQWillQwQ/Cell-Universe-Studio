"""Review one-source two-body ancestry on an unchanged full selected scene."""
from collections import Counter,defaultdict
import hashlib,json,time
from hayes_tracking.scene_contact import _established,is_independent_continuation_scene
from hayes_tracking.scene_evidence import geometry_key
from hayes_tracking.scene_identity import review_fixed_geometry_identities


def review_shared_fixed_identities(image,parents,candidates,chosen,settings,spacing,
                                  compare_scenes,historical_separation,score_option,*,
                                  ancestral_separation=None,protected_hypotheses=()):
    from hayes_tracking.scene_assignment import feasible_scene
    from hayes_tracking.assignment import selected_conflicts
    from hayes_tracking.scene_completion import require_completed_scene_evidence
    started=time.monotonic();original=list(chosen);protected=set(protected_hypotheses)
    audit=dict(schema='shared_fixed_identity_pass_v1',gt_access=False,changed=False,
        reviews=[],image_reviews={},competition_components=[],
        policy='Existing selected two-body geometry is immutable. A single native token may support two independently established identities only with complete current image evidence and a unique parent-to-body mapping. Every potential repair is evaluated on the unchanged full scene before any identity is replaced.',
        limitation='This is a conditional continuity prior; the selected segmentation geometry remains unverified.')
    if historical_separation is None or score_option is None:
        audit.update(status='not_available',reason='Historical evidence and exact scoring callbacks required',seconds=time.monotonic()-started)
        return original,[],audit
    if (Counter(o['parent_index'] for o in original if o['parent_index'] is not None)!=Counter(range(len(parents)))
            or Counter(i for o in original for i in o['source_indices'])!=Counter(range(len(candidates)))
            or selected_conflicts(original,list(range(len(original))))[:2]!=(set(),set())):
        raise ValueError('Shared identity review requires a complete feasible original frame')
    owners=[o for o in original if o['parent_index'] is not None and len(o['cells'])==2
            and len(o['source_indices'])==1 and o['hypothesis_id'] not in protected]
    deaths=[o for o in original if o['kind']=='disappearance' and not o['cells'] and not o['source_indices']
            and o['hypothesis_id'] not in protected]
    proposals=[];generated={}
    for owner in sorted(owners,key=lambda o:o['hypothesis_id']):
        for death in sorted(deaths,key=lambda o:o['hypothesis_id']):
            ids=[owner['parent_index'],death['parent_index']]
            if len(set(ids))!=2:continue
            outside=[o for o in original if o not in (owner,death)]
            if not feasible_scene([owner,death],ids,owner['source_indices'],outside):continue
            row=dict(selected_before=[owner['hypothesis_id'],death['hypothesis_id']],
                parent_ids=[parents[i]['cell_id'] for i in ids],source_indices=owner['source_indices'],
                changed=False,status='needs_review')
            audit['reviews'].append(row)
            history=historical_separation(ids);established,reason=_established(history)
            if not established and history.get('complete') is True and ancestral_separation is not None:
                ancestor=ancestral_separation(ids)
                ancestor['direct_continuation_history']=history
                history=ancestor;established,reason=_established(history)
            row['history']=history
            if not established:row['reason']=reason;continue
            key=owner['hypothesis_id']
            if key not in audit['image_reviews']:
                bodies=owner['cells']
                evidence=compare_scenes(image,dict(selected=bodies,first_body_only=bodies[:1],second_body_only=bodies[1:]),
                    [c for o in outside for c in o['cells']],spacing,
                    extent=settings['roi_extent_multiplier'],selected_name='selected')
                require_completed_scene_evidence(evidence)
                audit['image_reviews'][key]=dict(image_evidence=evidence,
                    geometry_sha256=hashlib.sha256(json.dumps(geometry_key(bodies)).encode()).hexdigest(),
                    note='All competing death options have no body, so these targets, surrounding masks and image voxels are identical.')
            image_record=audit['image_reviews'][key]
            proof=dict(history=history,image_evidence=image_record['image_evidence'],
                parent_ids=sorted(parents[i]['cell_id'] for i in ids),source_indices=owner['source_indices'],
                geometry_sha256=image_record['geometry_sha256'])
            replacement,fresh,identity=review_fixed_geometry_identities(
                {'selected':[owner,death]},outside,parents,candidates,settings,score_option,
                shared_identity_evidence=proof)
            # Store large fits once per selected two-body geometry, with an
            # explicit reference from every ancestry comparison that used them.
            proof.pop('image_evidence');proof['image_evidence_reference']=key
            row['identity_evidence']=identity
            for option in fresh:generated[option['hypothesis_id']]=option
            row['generated_hypotheses']=[o['hypothesis_id'] for o in fresh]
            if replacement is None:
                row.update(status=identity['status'],reason=identity['reason']);continue
            if not is_independent_continuation_scene(replacement):
                raise ValueError('Shared identity replacement lost its paired source ledger')
            row.update(status='proposed',selected_after=[o['hypothesis_id'] for o in replacement])
            proposals.append((owner,death,replacement,row))
    # Freeze all feasible biological proposals before accepting any. Graph
    # connectivity avoids first-match choices when a lost identity or owner is
    # claimed by multiple repairs, even through another ambiguous pair.
    adjacent=defaultdict(set)
    for i,(owner,death,_,_) in enumerate(proposals):
        for node in [('owner',owner['hypothesis_id']),('death',death['hypothesis_id'])]:adjacent[node].add(i)
    blocked=set();visited=set()
    for seed in range(len(proposals)):
        if seed in visited:continue
        group=set();pending=[seed]
        while pending:
            i=pending.pop()
            if i in group:continue
            group.add(i);owner,death,_,_=proposals[i]
            pending.extend(adjacent[('owner',owner['hypothesis_id'])]|adjacent[('death',death['hypothesis_id'])])
        visited.update(group)
        if len(group)>1:
            blocked.update(group)
            audit['competition_components'].append(dict(proposal_indices=sorted(group),
                pairs=[proposals[i][3]['selected_before'] for i in sorted(group)],
                reason='Multiple feasible repairs claim the same selected owner or disappearing identity; no pair is selected by iteration order'))
    chosen=list(original)
    for i,(owner,death,replacement,row) in enumerate(proposals):
        if i in blocked:
            row.update(status='needs_review',reason='Competing shared identity restorations require a larger joint decision');continue
        ids=[owner['parent_index'],death['parent_index']]
        outside=[o for o in chosen if o['parent_index'] not in ids]
        if not feasible_scene(replacement,ids,owner['source_indices'],outside):
            raise ValueError('Shared identity replacement conflicts with the full updated frame')
        chosen=outside+replacement;row.update(status='corrected',changed=True,reason=row['identity_evidence']['reason'])
    if (Counter(o['parent_index'] for o in chosen if o['parent_index'] is not None)!=Counter(range(len(parents)))
            or Counter(i for o in chosen for i in o['source_indices'])!=Counter(range(len(candidates)))
            or selected_conflicts(chosen,list(range(len(chosen))))[:2]!=(set(),set())
            or geometry_key([c for o in chosen for c in o['cells']])!=geometry_key([c for o in original for c in o['cells']])):
        raise ValueError('Shared identity review changed geometry or violated complete ownership')
    audit.update(status='complete',changed=any(r['changed'] for r in audit['reviews']),
        changed_count=sum(r['changed'] for r in audit['reviews']),seconds=time.monotonic()-started)
    return chosen,[generated[k] for k in sorted(generated)],audit
