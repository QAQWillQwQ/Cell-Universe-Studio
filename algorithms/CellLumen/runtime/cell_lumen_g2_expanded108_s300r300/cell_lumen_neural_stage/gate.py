"""GT-free complete component consistency gate and exact row deduplication."""
from collections import defaultdict
import numpy as np
from full_fg_decoder import validate_originals,full_fg_groups


def connected_anchors(anchors,ends):
    if len(anchors)<2:return True
    adj=defaultdict(set)
    for a,b in ends:adj[int(a)].add(int(b));adj[int(b)].add(int(a))
    seen={int(anchors[0])};queue=list(seen)
    while queue:
        for b in adj[queue.pop()]:
            if b not in seen:seen.add(b);queue.append(b)
    return all(int(a) in seen for a in anchors)


def decide_frame(key,nodes,baseline,scores,edge_scores,saved_groups):
    _,original,rows=validate_originals(nodes,baseline)
    ids=np.array([int(n['candidate_id']) for n in nodes]);ix={int(c):i for i,c in enumerate(ids)}
    assert len(ix)==len(ids) and ids.tolist()==[int(n['candidate_id']) for n in scores]
    fg=np.array([float(n['foreground']) for n in scores],np.float32);quality=np.array([float(n['quality']) for n in scores],np.float32)
    ep=np.array([[int(e['left']),int(e['right'])] for e in edge_scores],np.int64).reshape(-1,2)
    aff=np.array([float(e['affinity']) for e in edge_scores],np.float32);own=np.array([float(e['ownership']) for e in edge_scores],np.float32)
    assert all(np.isfinite(x).all() for x in (fg,quality,aff,own))
    assert not ep.size or (ep.min()>=0 and ep.max()<len(ids))
    groups,_=full_fg_groups(fg,aff,ep)
    assert [[int(ids[i]) for i in g] for g in groups]==[g['members'] for g in saved_groups]
    membership=np.full(len(ids),-1,int)
    for gi,g in enumerate(saved_groups):
        assert gi==g['group_index'];li=np.array([ix[c] for c in g['members']]);assert np.all(membership[li]<0);membership[li]=gi
        assert g['anchor_candidate_ids']==[int(ids[i]) for i in li if original[i]]
        assert g['actual_original_rows']==[int(rows[i]) for i in li if original[i]]
    assert np.array_equal(membership>=0,fg>0)
    result=[]
    for g in saved_groups:
        if len(g['actual_original_rows'])<2:continue
        gi=g['group_index'];anchors=np.array([ix[c] for c in g['anchor_candidate_ids']]);assert np.all(original[anchors]) and np.all(fg[anchors]>0) and np.all(membership[anchors]==gi)
        ei=np.flatnonzero(np.isin(ep[:,0],anchors)&np.isin(ep[:,1],anchors));positive=(aff[ei]>0)&(own[ei]>0)
        direct_connected=connected_anchors(anchors,ep[ei[positive]]);direct_no_conflict=bool(positive.all());source_audits=[];consistent=True
        for a in anchors:
            incident=np.flatnonzero((ep[:,0]==a)|(ep[:,1]==a));others=np.where(ep[incident,0]==a,ep[incident,1],ep[incident,0]);live=membership[others]>=0;incident=incident[live];others=others[live]
            agree=(aff[incident]>0)&(own[incident]>0);claims=sorted(set(membership[others[agree]].tolist()));same=membership[others]==gi;conflict=incident[same&~agree];ok=claims==[gi] and len(conflict)==0;consistent=consistent and ok
            source_audits.append(dict(candidate_id=int(ids[a]),baseline_row=int(rows[a]),claimed_component_ids=claims,consistent=ok,within_component_conflicting_edges=[dict(edge_index=int(e),candidate_ids=[int(ids[x]) for x in ep[e]],affinity=float(aff[e]),ownership=float(own[e])) for e in conflict]))
        accepted=direct_connected and direct_no_conflict and consistent;anchor=max(anchors.tolist(),key=lambda i:(float(quality[i]),-int(ids[i])))
        center=[float(baseline[rows[anchor]-1][k]) for k in ('x','y','z')];reasons=[]
        if not direct_connected:reasons.append('source_pair_positive_graph_disconnected')
        if not direct_no_conflict:reasons.append('source_pair_conflict')
        if not consistent:reasons.append('source_component_claim_conflict')
        result.append(dict(key=key,group_index=gi,original_rows=g['actual_original_rows'],original_candidate_ids=g['anchor_candidate_ids'],accepted=accepted,rejection_reasons=reasons,intermediate_source_pair_gate_passed=direct_connected and direct_no_conflict,
            direct_pair_edges=[dict(edge_index=int(e),candidate_ids=[int(ids[x]) for x in ep[e]],affinity=float(aff[e]),ownership=float(own[e])) for e in ei],source_claims=source_audits,
            hypothetical_kept_original_row=int(rows[anchor]) if accepted else None,hypothetical_kept_candidate_id=int(ids[anchor]) if accepted else None,hypothetical_kept_original_xyz=center if accepted else None,hypothetical_rows_removed=len(anchors)-1 if accepted else 0))
    return result


def apply_rows(baseline,full_output,nodes,decisions):
    """Save chosen original rows exactly; every rescue row remains unchanged."""
    assert baseline and full_output[:len(baseline)]==baseline
    fields=list(baseline[0]);assert all(list(row)==fields for row in full_output)
    numeric=[k for k in fields if k not in ('file','name')]
    assert all(np.isfinite(float(row[k])) for row in full_output for k in numeric)
    names=[row['name'] for row in full_output];assert len(names)==len(set(names))
    byrow={int(n['original_row_1based']):int(n['candidate_id']) for n in nodes if int(n['is_original'])}
    assert set(byrow)==set(range(1,len(baseline)+1))
    destination={i:i for i in byrow};provenance={};seen=set()
    for d in decisions:
        sources=d['original_rows'];assert len(sources)>=2 and len(sources)==len(set(sources))
        assert not seen.intersection(sources),'Original appears in overlapping groups';seen.update(sources)
        assert all(i in destination for i in sources)
        assert [byrow[i] for i in sources]==d['original_candidate_ids']
        if not d['accepted']:continue
        anchor=d['hypothetical_kept_original_row'];assert anchor in sources and byrow[anchor]==d['hypothetical_kept_candidate_id']
        assert [float(baseline[anchor-1][k]) for k in ('x','y','z')]==d['hypothetical_kept_original_xyz']
        for i in sources:destination[i]=anchor;provenance[i]=d['group_index']
    retained=[i for i in range(1,len(baseline)+1) if destination[i]==i]
    assert all(destination[destination[i]]==destination[i] for i in destination)
    saved={i:n+1 for n,i in enumerate(retained)};rows=[dict(baseline[i-1]) for i in retained]+[dict(r) for r in full_output[len(baseline):]]
    assert len(rows)==len(full_output)-sum(d['hypothetical_rows_removed'] for d in decisions)
    assert len({r['name'] for r in rows})==len(rows)
    mappings=[]
    for i in range(1,len(baseline)+1):
        anchor=destination[i];assert anchor in saved
        mappings.append(dict(original_row_1based=i,original_candidate_id=byrow[i],original_name=baseline[i-1]['name'],saved_original_row_1based=anchor,saved_candidate_id=byrow[anchor],saved_name=baseline[anchor-1]['name'],output_row_1based=saved[anchor],accepted_group_index=provenance.get(i),removed=i!=anchor))
    rescues=[dict(source_row_1based=len(baseline)+j+1,output_row_1based=len(retained)+j+1,name=row['name'],unchanged=True) for j,row in enumerate(full_output[len(baseline):])]
    assert all(rows[m['output_row_1based']-1]==baseline[m['saved_original_row_1based']-1] for m in mappings)
    assert all(rows[m['output_row_1based']-1]==full_output[m['source_row_1based']-1] for m in rescues)
    return rows,dict(originals=mappings,rescues=rescues,retained_original_rows=retained,removed_original_rows=[i for i in destination if destination[i]!=i],every_original_has_exactly_one_saved_anchor=True,all_rescues_retained=True,retained_original_rows_exact=True,all_fields_preserved=True,ellipse_refitted=False)
