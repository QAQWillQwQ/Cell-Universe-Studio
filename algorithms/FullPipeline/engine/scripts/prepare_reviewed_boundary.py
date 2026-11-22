"""Extract only a reviewed anchor frame for future prediction."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from evaluate_hayes_demo import read_gt
from hayes_hierarchy_runtime import geometry

def prepare(path, frame, out):
    path,out=Path(path),Path(out)
    raw=path.read_bytes()
    rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
    gt,trash=read_gt(path,[frame])
    cells=[];mapping={}
    for i,((f,identity),g) in enumerate(gt.items(),1):
        row=rows[g['row_1based']-2]
        cid=f'cell_{i:05}'
        labels=json.loads(row.get('cellLabels') or '[]')
        if not isinstance(labels,list):raise ValueError('Invalid labels')
        cells.append(geometry(cid,g['center'],g['tensor'],parent_id=None,event='initialization',
                      source_candidate_ids=[],cellLabels=labels,initialization='human_reviewed_boundary'))
        mapping[cid]=dict(identity=identity,row=row)
    if not cells:raise ValueError('Empty anchor')
    state=dict(schema='reviewed_boundary_v1',frame=frame,cells=cells,
               source_csv_sha256=hashlib.sha256(raw).hexdigest(),
               access='Only this frame supplies geometry to inference; no future GT is used')
    out.mkdir(parents=True,exist_ok=True)
    for name,value in [('seed.json',state),('export_identity_mapping.json',mapping)]:
        p=out/name
        if p.exists() and json.loads(p.read_text())!=value:raise ValueError('Seed changed')
        p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))
    return state

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gt',type=Path,required=True)
    parser.add_argument('--frame',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.gt,args.frame,args.output)
