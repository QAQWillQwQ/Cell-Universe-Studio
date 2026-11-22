"""Experimental correction of final bodies that fuse distinct temporal witnesses.

A native center must lie inside exactly one predicted body on each adjacent
frame. Only pairs with different owners on both frames oppose a merged body.
This uses approximate, previously predicted ellipsoids, not biological proof.
It misses fast motion and can inherit wrong neighboring shapes.

The local search preserves body count and exact native candidate coverage,
examines one exchange of two parents, and retains the original recorded costs.
It does not solve candidate rejection, missing proposals or general lineage.
No GT, position-specific exceptions, neural model or learned cutoff is used.
"""

from collections import Counter
from copy import deepcopy
import itertools

import numpy as np

from hayes_tracking.assignment import selected_conflicts
from hayes_tracking.final_contact import separate_final_ellipsoids

def owners(candidates,bodies):
    result=[]
    for c in candidates:
        contained=[]
        for b in bodies:
            d=np.subtract(c['center_xyz'],b['center_xyz'])
            rho2=float(d@np.linalg.solve(b['shape_matrix'],d))
            if rho2<=1.:contained.append(dict(cell_id=b['cell_id'],rho2=rho2))
        result.append(contained)
    return result

def witnesses(candidates,before,after):
    left,right=owners(candidates,before),owners(candidates,after)
    result=[]
    for i,j in itertools.combinations(range(len(candidates)),2):
        if any(len(v)!=1 for v in (left[i],left[j],right[i],right[j])):continue
        if left[i][0]['cell_id']==left[j][0]['cell_id']:continue
        if right[i][0]['cell_id']==right[j][0]['cell_id']:continue
        result.append(dict(indices=[i,j],previous=[left[i][0],left[j][0]],following=[right[i][0],right[j][0]]))
    return result

def conflicts(option,candidates,protected):
    sources=option['source_indices'];bodies=option['cells']
    if len(sources)<2 or not bodies:return []
    memberships={}
    for i in sources:
        d=[np.subtract(candidates[i]['center_xyz'],c['center_xyz']) for c in bodies]
        memberships[i]=int(np.argmin([v@np.linalg.solve(c['shape_matrix'],v) for v,c in zip(d,bodies)]))
    return [p['indices'] for p in protected if all(i in memberships for i in p['indices']) and memberships[p['indices'][0]]==memberships[p['indices'][1]]]

def enumerate_exchanges(data):
 options=data['options']; byid={o['hypothesis_id']:o for o in options}
 original=[byid[h] for h in data['original_choice']]
 selected={o['parent_index']:o for o in original if o['parent_index'] is not None}
 pools={p:[o for o in options if o['parent_index']==p] for p in selected}
 planned=[]; counts=Counter()
 for p,q in itertools.combinations(sorted(selected),2):
  a,b=selected[p],selected[q];s=set(a['source_indices'])|set(b['source_indices']);n=len(a['cells'])+len(b['cells'])
  aa=[o for o in pools[p] if set(o['source_indices'])<=s and set(o['source_indices'])!=set(a['source_indices'])]
  bb=[o for o in pools[q] if set(o['source_indices'])<=s and set(o['source_indices'])!=set(b['source_indices'])]
  for x,y in itertools.product(aa,bb):
   if len(x['cells'])+len(y['cells'])!=n:continue
   if set(x['source_indices'])&set(y['source_indices']) or set(x['source_indices'])|set(y['source_indices'])!=s:continue
   counts['resource_valid']+=1
   plan=[o for o in original if o['parent_index'] not in (p,q)]+[x,y]
   assert Counter(j for o in plan for j in o['source_indices'])==Counter(range(len(data['native_candidates'])))
   assert Counter(o['parent_index'] for o in plan if o['parent_index'] is not None)==Counter(range(len(data['parents'])))
   internal,external,details=selected_conflicts(plan,list(range(len(plan))))
   if internal or external:
    counts['geometry_rejected']+=1
    planned.append({'parents':[p,q],'replace':[a['hypothesis_id'],b['hypothesis_id']],
      'with':[x['hypothesis_id'],y['hypothesis_id']],'feasible':False,'conflicts':details})
    continue
   counts['feasible']+=1
   planned.append({'parents':[p,q],'replace':[a['hypothesis_id'],b['hypothesis_id']],
      'with':[x['hypothesis_id'],y['hypothesis_id']],'feasible':True,'candidate_union':sorted(s),
      'changed_output_bodies':n,'selected_ids':sorted(o['hypothesis_id'] for o in plan)})
 return original,planned,dict(counts)

def correct(cells,native,window):
    """Replace only uniquely mapped single-body options, retaining observation IDs."""
    previous=set(window['original_ids'])-set(window['selected_ids'])
    following=set(window['selected_ids'])-set(window['original_ids'])
    evidence=window['option_evidence']
    old={evidence[h]['parent_index']:evidence[h] for h in previous}
    new={evidence[h]['parent_index']:evidence[h] for h in following}
    if len(old)!=len(previous) or len(new)!=len(following) or set(old)!=set(new):
        return cells,dict(status='ambiguous_parent_mapping')
    if sorted(i for o in old.values() for i in o['source_indices'])!=sorted(i for o in new.values() for i in o['source_indices']):
        raise ValueError('Alternative changed native candidate coverage')
    current=owners(native,cells);replacements={};changes=[]
    for p,before in old.items():
        after=new[p]
        if len(before['cells'])!=1 or len(after['cells'])!=1 or not before['source_indices']:
            return cells,dict(status='requires_body_count_or_lineage_change')
        memberships=[current[i] for i in before['source_indices']]
        if any(len(v)!=1 for v in memberships):
            return cells,dict(status='ambiguous_final_body_ownership')
        ids={v[0]['cell_id'] for v in memberships}
        if len(ids)!=1:
            return cells,dict(status='final_geometry_already_separates_sources')
        cid=ids.pop()
        if cid in replacements:
            return cells,dict(status='non_unique_final_body_mapping')
        body=next(c for c in cells if c['cell_id']==cid)
        proposed=deepcopy(body)
        for k in ('center_xyz','shape_matrix'):proposed[k]=deepcopy(after['cells'][0][k])
        proposed['temporal_ownership_review']=dict(
            previous_hypothesis=before['hypothesis_id'],selected_hypothesis=after['hypothesis_id'],
            previous_sources=before['source_indices'],selected_sources=after['source_indices'],
            reason='Distinct uniquely containing bodies on both adjacent predicted frames',gt_access=False)
        replacements[cid]=proposed
        changes.append(dict(cell_id=cid,before=body,after=proposed))
    result,contacts=separate_final_ellipsoids([replacements.get(c['cell_id'],c) for c in cells])
    # Contact projection may change a neighbor too. Record it, and verify that
    # the proposed correction actually removed every witnessed same-body clash.
    memberships=owners(native,result)
    for pair in window['witness_pairs']:
        a,b=pair['indices']
        if {v['cell_id'] for v in memberships[a]} & {v['cell_id'] for v in memberships[b]}:
            return cells,dict(status='unresolved_after_contact')
    return result,dict(status='corrected',changes=changes,contacts=contacts)

def select_exchange(data, protected):
    """Choose the cheapest recorded feasible exchange without witnessed fusion."""
    original, plans, counts = enumerate_exchanges(data)
    byid = {o['hypothesis_id']: o for o in data['options']}
    blocked = {h: conflicts(o, data['native_candidates'], protected) for h, o in byid.items()}
    blocked = {h: pairs for h, pairs in blocked.items() if pairs}
    choices = [sorted(data['original_choice'])] + [p['selected_ids'] for p in plans if p['feasible']]
    valid = [ids for ids in choices if not any(h in blocked for h in ids)]
    selected = min(valid, key=lambda ids: sum(byid[h]['cost'] for h in ids)) if valid else choices[0]
    old = choices[0]
    return dict(changed=selected != old, unresolved=not valid,
                witness_pairs=protected, blocked_options=blocked,
                original_ids=old, selected_ids=selected, counts=counts,
                original_conflicts={h: blocked[h] for h in old if h in blocked},
                original_cost=sum(byid[h]['cost'] for h in old),
                selected_cost=sum(byid[h]['cost'] for h in selected),
                option_evidence={h: byid[h] for h in sorted(set(old) ^ set(selected))},
                gt_access=False)


def final_conflicts(candidates, cells, protected):
    """Return only witnessed pairs actually inside a shared final body."""
    membership = owners(candidates, cells)
    result = []
    for pair in protected:
        i, j = pair['indices']
        common = sorted({v['cell_id'] for v in membership[i]} &
                        {v['cell_id'] for v in membership[j]})
        if common:
            result.append(dict(**pair, common_current_bodies=common,
                               current=[membership[i], membership[j]]))
    return result


def correct_final_frame(data, cells, before, after):
    """Inspect final geometry first; never revert a previously corrected body."""
    protected = witnesses(data['native_candidates'], before, after)
    present = final_conflicts(data['native_candidates'], cells, protected)
    if not present:
        return cells, dict(status='no_final_conflict', witness_pairs=protected)
    window = select_exchange(data, protected)
    if not window['changed'] or window['unresolved']:
        return cells, dict(status='no_recorded_feasible_correction',
                           final_conflicts=present, selection=window)
    result, report = correct(cells, data['native_candidates'], window)
    return result, dict(**report, final_conflicts=present, selection=window)
