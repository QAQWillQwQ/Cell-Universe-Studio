"""Earlier image independence of two distinct, fully recorded ancestor lines.

This supplements direct continuation history when a current identity is a new
daughter of a different lineage. It never treats two daughters' one common
mother as two historical bodies, and never reads later observations or GT.
"""
import numpy as np


def ancestral_basin_separation(lineage, frame, parents, indices, spacing, image_loader):
    from hayes_joint.physical_evidence import _saddle
    audit=dict(complete=False,separated=False,gt_access=False,ancestral_steps=[],frames=[],
        policy='Validate every step back across adjacent continuations or complete binary divisions; only two distinct simultaneous ancestors can establish independent 3D image basins. A common ancestor is never duplicated into two historical targets.',
        limitation='Ancestral image independence supports a continuity prior, not a proof that every recorded division was biologically real.')
    frames={}
    for record in lineage['frames']:
        f=int(record['frame'])
        if f>=frame:continue
        cells={c['cell_id']:c for c in record['cells']}
        if f in frames or len(cells)!=len(record['cells']):
            audit['reason']='Duplicate historical frame or identity';return audit
        frames[f]=cells
    keys=[(frame-1,parents[i]['cell_id']) for i in indices]
    if len(keys)!=2 or len(set(keys))!=2 or frame-1 not in frames:
        audit['reason']='Missing two distinct preceding observations';return audit
    for i,key in zip(indices,keys):
        saved=frames[key[0]].get(key[1])
        if saved is None or not np.array_equal(saved['center_xyz'],parents[i]['center_xyz']) or not np.array_equal(saved['shape_matrix'],parents[i]['shape_matrix']):
            audit['reason']='History does not exactly match current parent geometry';return audit
    incoming={};outgoing={}
    for e in lineage['edges']:
        if int(e['to_frame'])>=frame:continue
        key=(int(e['to_frame']),e['to_cell_id']);source=(int(e['from_frame']),e['from_cell_id'])
        if key in incoming:
            audit['reason']='Multiple historical incoming links';return audit
        incoming[key]=(source,e['kind']);outgoing.setdefault(source,[]).append((key,e['kind']))
    while True:
        previous=[];step=[]
        for key in keys:
            edge=incoming.get(key)
            if edge is None:
                audit.update(complete=True,reason='Ancestral path reaches an unreviewed initialization or missing link');return audit
            source,kind=edge
            if source[0]!=key[0]-1 or source[1] not in frames.get(source[0],{}):
                audit['reason']='Nonadjacent or absent ancestor';return audit
            children=outgoing.get(source,[])
            if kind=='continuation':
                valid=source[1]==key[1] and children==[(key,'continuation')]
            elif kind=='division':
                valid=(len(children)==2 and len({c for c,_ in children})==2
                    and all(k=='division' and c[0]==key[0] and c[1]!=source[1]
                        and incoming.get(c)==(source,'division')
                        and frames.get(c[0],{}).get(c[1],{}).get('parent_id')==source[1]
                        for c,k in children))
            else:valid=False
            if not valid:
                audit['reason']='Incomplete, conflicting or invalid ancestor event';return audit
            previous.append(source);step.append(dict(child=dict(frame=key[0],cell_id=key[1]),
                ancestor=dict(frame=source[0],cell_id=source[1]),event=kind,
                complete_binary_division=kind=='division'))
        audit['ancestral_steps'].append(step)
        if len(set(previous))!=2:
            audit.update(complete=True,reason='Both paths reach the same ancestor; one body cannot establish two independent historical targets');return audit
        if previous[0][0]!=previous[1][0]:
            audit['reason']='Ancestor observations do not share the same frame';return audit
        f=previous[0][0];cells=[frames[f][key[1]] for key in previous]
        saddle=float(_saddle(image_loader(f),cells,np.asarray(spacing)))
        if not np.isfinite(saddle):
            audit['reason']='Nonfinite historical image evidence';return audit
        audit['frames'].append(dict(frame=f,cell_ids=[key[1] for key in previous],saddle=saddle))
        if saddle>0:
            audit.update(complete=True,separated=True,reason='Two distinct fully mapped ancestor lines have independent 3D image basins');return audit
        keys=previous
