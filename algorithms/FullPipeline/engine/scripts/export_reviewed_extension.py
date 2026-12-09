"""Join unchanged reviewed rows with a verified, colored future prediction."""
from pathlib import Path
import csv,json,re,sys,os,colorsys
import numpy as np
from hayes_temporal_runtime import read_json,write_json,sha
from export_hayes_studio_review import export
from full_pipeline_review import annotation_frame
INSTALLED_SOURCE=Path('/Users/wangyiding/CellUniverse/Cell_Universe_Studio/Dist/Cell Universe Studio.app/Contents/Resources/app/src')

def frame_of(row):
    return annotation_frame(row['file'])

def reviewed_family_color(ancestor, generated):
    color = ancestor.get('lineageColor') or generated
    if not isinstance(color, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', color):
        raise ValueError('Invalid reviewed family color: ' + repr(color))
    return color

def export_tiff_folder(manifest, dataset):
    manifest_name = manifest.get('datasetName') or manifest.get('dataset')
    if manifest_name and manifest_name != dataset:
        raise ValueError(f'Manifest dataset {manifest_name!r} differs from export dataset {dataset!r}')
    folders = set()
    for item in manifest['frames']:
        image = item.get('image_path')
        if not image:
            raise ValueError(f'Missing TIFF path for frame {item.get("frame")}')
        folders.add(Path(image).parent.resolve())
    if len(folders) != 1:
        raise ValueError('The prediction manifest must identify one TIFF folder for all frames')
    folder, = folders
    if manifest.get('input_directory') and Path(manifest['input_directory']).resolve() != folder:
        raise ValueError('The manifest input directory differs from its frame TIFF paths')
    return folder


def bind_export_rows(rows, dataset, folder):
    for row in rows:
        name = row.get('datasetName')
        if name and name != dataset:
            raise ValueError(f'CSV dataset {name!r} differs from export dataset {dataset!r}')
        location = row.get('datasetTiffFolder')
        if location and Path(location).expanduser().resolve() != folder:
            raise ValueError(f'CSV TIFF folder {location!r} differs from manifest folder {str(folder)!r}')
        if not name:
            row['datasetName'] = dataset
        if not location:
            row['datasetTiffFolder'] = str(folder)


def export_reviewed_extension(source,manifest,boundary,gt,target,*,dataset,studio_source=INSTALLED_SOURCE,volume_audit=None,
                              schema_csv=None):
    source,manifest,boundary,gt,target=map(Path,(source,manifest,boundary,gt,target))
    studio_source=Path(studio_source)
    seed=read_json(boundary/'seed.json')
    identities=read_json(boundary/'export_identity_mapping.json');anchor=seed['frame']
    final=read_json(source);frames=[f['frame'] for f in final['frames']]
    if frames!=list(range(anchor,frames[-1]+1)) or final['frames'][0]['cells']!=seed['cells']:
        raise ValueError('Prediction must retain exactly the reviewed boundary and all future frames')
    end=frames[-1]
    tmp=target.parent/(target.stem+'_prediction_only.csv')
    if seed['source_csv_sha256']!=sha(gt):raise ValueError('Reviewed prefix changed since initialization')
    raw = export_tiff_folder(read_json(manifest), dataset)
    with gt.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);fields=list(r.fieldnames);prefix=[row for row in r if frame_of(row)<=anchor]
    bind_export_rows(prefix, dataset, raw)
    if not tmp.exists():export(source,manifest,schema_csv or gt,tmp,dataset=dataset,studio_source=studio_source,volume_audit=volume_audit)
    else:
        receipt = read_json(tmp.with_suffix('.review.json'))
        if (receipt.get('source_sha256') != sha(source) or receipt.get('manifest_sha256') != sha(manifest)
                or receipt.get('csv_sha256') != sha(tmp)):
            raise ValueError('Existing prediction CSV does not match its source, TIFF manifest or checksum')
    from final_volume_review import load_volume_review_links
    _, volume_summary = load_volume_review_links(volume_audit, source, manifest)
    if read_json(tmp.with_suffix('.review.json')).get('final_volume_audit') != volume_summary:
        raise ValueError('Existing prediction export has a different final volume audit')
    with tmp.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);fields+= [k for k in r.fieldnames if k not in fields];pred=list(r)
    bind_export_rows(pred, dataset, raw)
    pre=dataset.lower()+'_prediction_';name_map={pre+cid:entry['row'].get('nodeId') or entry['identity'] for cid,entry in identities.items()}
    original={name_map[pre+cid]:entry['row'] for cid,entry in identities.items()}
    occupied={r.get('nodeId') or r['name'] for r in prefix}
    for row in pred:
        cid=row['nodeId']
        if cid not in name_map:
            new=dataset.lower()+'_extension_'+sha(source)[:12]+'_'+cid.removeprefix(pre)
            base_name=new
            suffix=1
            while new in occupied:
                new=f'{base_name}_future_{suffix}'
                suffix+=1
            occupied.add(new)
            name_map[cid]=new
    seedroot={pre+cid:entry['row'] for cid,entry in identities.items()}
    future=[]
    for row in pred:
        f=frame_of(row)
        if f<=anchor:continue
        oldid,oldparent,oldroot=row['nodeId'],row['parentId'],row['lineageRoot']
        row['nodeId']=row['name']=name_map[oldid]
        row['parentId']=name_map.get(oldparent,'')
        ancestor=seedroot.get(oldroot)
        if ancestor:
            row['lineageRoot']=ancestor.get('lineageRoot') or ancestor.get('nodeId') or ancestor['name']
            # A single-frame seed can have no assigned family color yet.
            # Preserve its original row, and keep the generated future color.
            row['lineageColor']=reviewed_family_color(ancestor, row['lineageColor'])
        else:row['lineageRoot']=name_map[oldroot]
        if row['nodeId'] in original:
            old=original[row['nodeId']]
            row['parentId']=old.get('parentId','')
            row['cellAge']=str(int(float(old.get('cellAge') or 1))+f-anchor)
            # Only a directly inherited identity carries the user's category label.
            # Other descendants retain algorithm labels; a parent label is not copied to daughters.
            if old.get('cellLabels'):row['cellLabels']=old['cellLabels']
        row['lineageColorMode']='family'
        row['notes']=f'Prediction after reviewed frame {anchor}; not human GT.'
        ev=json.loads(row['autoLineageEvidence']);ev.update(reviewed_boundary=anchor,csv_identity=row['nodeId'])
        row['autoLineageEvidence']=json.dumps(ev,separators=(',',':'))
        future.append(row)
    fields = list(dict.fromkeys([*fields, 'datasetName', 'datasetTiffFolder']))
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError(target)
    with target.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(prefix+future)
    with target.open(encoding='utf-8-sig',newline='') as f:actual=list(csv.DictReader(f))
    if [{k:r.get(k,'') for k in prefix[0]} for r in actual[:len(prefix)]]!=prefix:
        raise AssertionError('Original reviewed row values changed')
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen');sys.path.insert(0,str(studio_source))
    from celluniverse_napari_app.tracking.auto_lineage_io import load_selection
    from celluniverse_napari_app.annotations.annotation_metadata import annotation_color
    from evaluate_hayes_demo import read_gt
    from tiff_sequence_inputs import discover_frames
    start=min(frame_of(row) for row in prefix)
    volumes=list(discover_frames(raw,start,end).values())
    from pipeline_voxel_calibration import csv_geometry_metric
    voxel=csv_geometry_metric(pred[0]);scale=voxel[2]/(.5*(voxel[0]+voxel[1]))
    loaded=load_selection([target],volumes,scale,tuple(voxel[::-1]),dataset_name=dataset)
    if loaded.frames!=tuple(range(start,end+1)) or loaded.gaps:raise AssertionError('CSV frame range changed')
    final=read_json(source);nodes={};edges=set();max_center=0.
    for f,cells in loaded.cells_by_frame.items():
        for c in cells:
            key=f,c.source_node_id
            if key in nodes:raise AssertionError('Repeated imported identity in frame')
            nodes[key]=c
            if f<=anchor:continue
            if (f-1,c.source_node_id) in nodes:edges.add((f-1,c.source_node_id,f,c.source_node_id,'continuation'))
            elif c.source_parent_id:
                if (f-1,c.source_parent_id) not in nodes:raise AssertionError('Daughter has no parent in previous frame')
                edges.add((f-1,c.source_parent_id,f,c.source_node_id,'division'))
            if c.manual_lineage_linked:raise AssertionError('Future is falsely marked confirmed')
    expected={(e['from_frame'],name_map[pre+e['from_cell_id']],e['to_frame'],name_map[pre+e['to_cell_id']],e['kind']) for e in final['edges']}
    if edges!=expected:raise AssertionError('Export changed predicted connections across boundary')
    for row in future:
        c=nodes[frame_of(row),row['nodeId']]
        color=tuple(int(row['lineageColor'][i:i+2],16)/255 for i in (1,3,5))
        if annotation_color(c)!=color:raise AssertionError('Imported family color changed')
    predicted={(f['frame'],name_map[pre+c['cell_id']]):c for f in final['frames'] for c in f['cells']}
    reread,_=read_gt(target,list(range(anchor+1,end+1)))
    terr=cerr=0.
    for key,value in reread.items():
        c=predicted[key];cerr=max(cerr,float(np.max(np.abs(np.subtract(value['center'],c['center_xyz'])))))
        terr=max(terr,float(np.linalg.norm(np.subtract(value['tensor'],c['shape_matrix']))/np.linalg.norm(c['shape_matrix'])))
    if len(reread)!=len(future) or cerr>1e-9 or terr>1e-9:raise AssertionError('Geometry changed on round trip')
    receipt=dict(csv=str(target),csv_sha256=sha(target),gt=str(gt),gt_sha256=sha(gt),source=str(source),
        source_sha256=sha(source),reviewed_prefix_end=anchor,prefix_rows_preserved=len(prefix),future_rows=len(future),
        future_edges_preserved=len(edges),manual_initialization=True,future_gt_reads=0,
        future_status='needs_review',family_colors_verified=True,maximum_center_error=cerr,maximum_relative_shape_error=terr,
        original_gt_not_modified=True,replay_generated=False)
    if volume_audit is not None:
        if load_volume_review_links(volume_audit, source, manifest)[1] != volume_summary:
            raise RuntimeError('Final volume audit changed during reviewed export')
        receipt['final_volume_audit'] = volume_summary
    write_json(target.with_suffix('.review.json'),receipt);print(json.dumps(receipt,ensure_ascii=False),flush=True)
    return receipt
