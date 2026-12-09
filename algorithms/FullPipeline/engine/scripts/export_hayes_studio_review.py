"""Export sealed predictions with explicit family colors and installed-reader checks.

The human CSV supplies only header names and saved voxel calibration. No human
centers, shapes, counts, identities or connections are copied into predictions.
Output paths must be new and external; delivered/user-edited CSVs are untouched.
"""
import argparse
import colorsys
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace, MethodType

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = Path(os.environ.get('CELLUNIVERSE_STUDIO_SESSION_DIR') or '/Volumes/T9/🦠Cell Universe/🟣Output/1️⃣🧪Experiment🔬')
INSTALLED_SOURCE = REPO / 'Cell_Universe_Studio/Dist/Cell Universe Studio.app/Contents/Resources/app/src'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_seal(source, seal_path):
    source_hash = sha(source)
    seal = json.loads(Path(seal_path).read_text())
    if seal.get('status') != 'complete' or seal.get('lineage_sha256') != source_hash:
        raise ValueError('Export requires a complete seal matching these exact prediction bytes')
    return source_hash, sha(seal_path)


def verify_unreviewed_inventory(inventory, frame_numbers):
    # A suggested anchor is not a confirmed prefix. Studio asks the reviewer
    # before trusting links in a prediction that has not been reviewed yet.
    unexpected_trust = bool(inventory.trusted_prefix_confirmed) or (
        inventory.anchor_frame != frame_numbers[0]
        and not inventory.anchor_confirmation_required
    )
    if inventory.frames != tuple(frame_numbers) or inventory.gaps or unexpected_trust:
        raise AssertionError('Studio selection inventory differs or wrongly trusts the proposal prefix')



def installed_color_probe(builder):
    """Minimal editor state bound to the installed application's real methods."""
    editor = SimpleNamespace(_center_point_color_hex='#808080',
                             _ellipsoid_shell_color_hex='#00ffff')
    editor._rgba_for_cell = MethodType(builder._rgba_for_cell, editor)
    branch_color = getattr(builder, '_branch_review_color', None)
    if branch_color is not None:
        editor._branch_review_color = MethodType(branch_color, editor)
    return editor

def export(source, manifest_path, schema_csv, target, *, seal_path=None,
           studio_source=INSTALLED_SOURCE, dataset='Pos1', volume_audit=None):
    started = time.monotonic()
    source, manifest_path, schema_csv, target, studio_source = map(
        Path, (source, manifest_path, schema_csv, target, studio_source))
    seal_path = Path(seal_path) if seal_path else source.parent / 'prediction_seal.json'
    source_hash, seal_hash = checked_seal(source, seal_path)
    from final_volume_review import load_volume_review_links
    volume_links, volume_summary = load_volume_review_links(volume_audit, source, manifest_path)
    receipt_path = target.with_suffix('.review.json')
    if target.exists() or receipt_path.exists():
        raise FileExistsError('Use a new output name; existing CSV and review evidence will not be replaced')
    if EXPERIMENTS.resolve() not in target.resolve().parents:
        raise ValueError('Prediction review output must be inside the run storage')
    schema_hash, manifest_hash = sha(schema_csv), sha(manifest_path)
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
    sys.path.insert(0, str(studio_source))
    sys.path.insert(1, str(REPO / 'C++/scripts'))
    import numpy as np
    import celluniverse_napari_app.tracking.auto_lineage_io as installed_reader
    from celluniverse_napari_app.core.geometry import rotation_matrix_to_euler, rotation_matrix_from_euler
    from celluniverse_napari_app.tracking.lineage_selection import inspect_csv_selection
    from celluniverse_napari_app.annotations.annotation_metadata import annotation_color, is_abnormal_spheroid
    from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
    from celluniverse_napari_app.editor.synced_review import _cell_color
    from evaluate_hayes_demo import read_predictions
    if studio_source.resolve() not in Path(installed_reader.__file__).resolve().parents:
        raise RuntimeError('Loaded Studio reader does not come from the requested installation')
    data, frame_numbers, _, _ = read_predictions(source)
    manifest = json.loads(manifest_path.read_text())
    volume_by_frame = {int(item['frame']): Path(item['image_path']) for item in manifest['frames']}
    if len(volume_by_frame) != len(manifest['frames']) or frame_numbers != sorted(volume_by_frame):
        raise ValueError('Complete prediction frame range must exactly match the supplied TIFF manifest')
    volumes = [volume_by_frame[f] for f in frame_numbers]
    with schema_csv.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames)
        template = next(reader)
        from pipeline_voxel_calibration import csv_geometry_metric
        voxel = csv_geometry_metric(template)
    if len(fields) != len(set(fields)):
        raise ValueError('Invalid CSV header or unsupported saved calibration')
    for field in ('lineageColorMode', 'cellLabels'):
        if field not in fields:
            fields.append(field)
    # Annotation geometry uses Studio's display Z scale. The individual X
    # and Y acquisition pitches are preserved separately for physical distances.
    scale = voxel[2] / (.5 * (voxel[0] + voxel[1]))
    S = np.diag([1., 1., scale])
    parents, starts, roots, observations, incoming = {}, {}, {}, {}, {}
    for edge in data['edges']:
        incoming[edge['to_frame'], edge['to_cell_id']] = edge
    for frame in data['frames']:
        f = frame['frame']
        for cell in frame['cells']:
            cid = cell['cell_id']
            observations[f, cid] = cell
            edge = incoming.get((f, cid))
            if cid in starts:
                if not edge or edge['kind'] != 'continuation' or edge['from_cell_id'] != cid:
                    raise ValueError('Repeated track lacks the expected continuation')
            else:
                starts[cid] = f
                parent = '' if edge is None else edge['from_cell_id']
                if edge and edge['kind'] != 'division':
                    raise ValueError('New identity must start at a root or daughter event')
                parents[cid] = parent
                roots[cid] = roots[parent] if parent else cid
            if (cell.get('parent_id') or '') != parents[cid]:
                raise ValueError('Parent identity changed along one predicted track')
    root_order = {r: i for i, r in enumerate(dict.fromkeys(roots.values()))}
    prefix = dataset.lower() + '_prediction_'
    name = lambda cid: prefix + cid if cid else ''
    rows = []
    for (f, cid), cell in observations.items():
        q = np.asarray(cell['shape_matrix'], float)
        eig, basis = np.linalg.eigh(S @ q @ S)
        order = np.argsort(eig)[::-1]
        eig, basis = eig[order], basis[:, order]
        for col in range(3):
            if basis[np.argmax(np.abs(basis[:, col])), col] < 0:
                basis[:, col] *= -1
        if np.linalg.det(basis) < 0:
            basis[:, -1] *= -1
        a, b, c = np.sqrt(eig) / [1., 1., scale]
        angles = rotation_matrix_to_euler(basis)
        x, y, z = cell['center_xyz']
        rgb = colorsys.hsv_to_rgb((root_order[roots[cid]] * .61803398875) % 1, .72, 1.)
        labels = cell.get('cellLabels', [])
        if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
            raise ValueError(f'Expected a list of predicted labels for frame {f}, cell {cid}')
        row = dict.fromkeys(fields, '')
        row.update(file=volume_by_frame[f].name, datasetName=dataset,
                   datasetTiffFolder=str(volume_by_frame[f].parent.resolve()), name=name(cid), cellType='Mature cell',
                   x=x, y=y, z=z*scale, displayZ=z, aRadius=a, bRadius=b,
                   cRadius=c*scale, displayCRadius=c, theta_x=angles[0], theta_y=angles[1],
                   theta_z=angles[2], finalized='0', isTrash='0', cellAge=f-starts[cid]+1,
                   nodeId=name(cid), parentId=name(parents[cid]), lineageRoot=name(roots[cid]),
                   lineageColor='#'+''.join(f'{round(v*255):02x}' for v in rgb),
                   lineageColorMode='family', manualLineageLinked='0',
                   annotationGeometrySchema=json.dumps(fields, ensure_ascii=False), cellLabels=json.dumps(labels, ensure_ascii=False),
                   autoLineageStatus='needs_review', autoLineageReviewStatus='not_reviewed',
                   autoLineageSource=f'{source.parent.name}; sha256={source_hash}',
                   autoLineageEvidence=json.dumps({'event':cell['event'],'track_id':cid,
                                                  'incoming_edge':incoming.get((f,cid)),
                                                  **({'final_volume_review':volume_links[f,cid]} if (f,cid) in volume_links else {}),
                                                  **{k:cell[k] for k in ('abnormal_review','abnormal_fragment_review',
                                                                        'spatial_background_review','classification_review',
                                                                        'shared_endpoint_recenter')
                                                     if k in cell}},separators=(',',':')),
                   notes='Algorithm prediction, not human GT. Cell type is generic; biological stage not inferred.',
                   description=f'{dataset} predicted geometry and lineage; manual review required.')
        if template.get('voxelCalibrationSource') in ('relative','preset'):
            row['voxelDisplayRatioXYZ'] = template['voxelDisplayRatioXYZ']
        else:
            for axis, value in zip('xyz', voxel):
                row['voxel_size_'+axis] = repr(value)
        row['annotationZScale'] = repr(scale)
        if template.get('voxelCalibrationSource'):
            row['voxelCalibrationSource'] = template['voxelCalibrationSource']
        rows.append(row)
    buf = io.StringIO(newline='')
    # Single-frame annotation templates can lack every lineage column. Each
    # generated row starts with the original fields, then appends its metadata.
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]) if rows else fields, lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as handle:
        handle.write(buf.getvalue().encode('utf-8-sig'))

    inventory = inspect_csv_selection([target])
    verify_unreviewed_inventory(inventory, frame_numbers)
    editor = installed_color_probe(InitialStateBuilder)
    checks = []
    expected_edges = {(e['from_frame'],e['from_cell_id'],e['to_frame'],e['to_cell_id'],e['kind']) for e in data['edges']}
    for display_scale in sorted(set((scale, 4.))):
        imported = installed_reader.load_selection([target], volumes, display_scale, tuple(voxel[::-1]), dataset_name=dataset)
        if imported.frames != tuple(frame_numbers) or imported.gaps:
            raise AssertionError('Studio importer changed the prediction frame range')
        center_error = tensor_error = 0.
        nodes, reconstructed, families = {}, set(), {}
        D = np.diag([1., 1., display_scale])
        for f, cells in imported.cells_by_frame.items():
            for cell, source_row in zip(cells, imported.rows_by_frame[f]):
                row = source_row.values
                cid = cell.source_node_id.removeprefix(prefix)
                original = observations[f, cid]
                if set(cell.cell_labels) != set(original.get('cellLabels', [])):
                    raise AssertionError('Studio importer changed the predicted labels')
                evidence = json.loads(row['autoLineageEvidence'])
                if evidence.get('final_volume_review') != volume_links.get((f, cid)):
                    raise AssertionError('Studio import lost the final volume audit link')
                for key in ('abnormal_review', 'abnormal_fragment_review', 'spatial_background_review',
                            'classification_review', 'shared_endpoint_recenter'):
                    if evidence.get(key) != original.get(key):
                        raise AssertionError('Studio import lost the provisional classification evidence')
                center_error = max(center_error, float(np.max(np.abs(np.asarray([cell.x,cell.y,cell.z])-original['center_xyz']))))
                basis = np.linalg.solve(D, rotation_matrix_from_euler(cell.theta_x,cell.theta_y,cell.theta_z) @ D)
                actual_q = basis @ np.diag(np.asarray([cell.a,cell.b,cell.c])**2) @ basis.T
                tensor_error = max(tensor_error, float(np.linalg.norm(actual_q-original['shape_matrix'])/np.linalg.norm(original['shape_matrix'])))
                if cell.source_parent_id != name(parents[cid]) or cell.lineage_root_id != name(roots[cid]):
                    raise AssertionError('Imported parent or family identity changed')
                if cell.manual_lineage_linked or row['autoLineageReviewStatus'] != 'not_reviewed' or row['finalized'] != '0':
                    raise AssertionError('Prediction was falsely marked human confirmed')
                expected = tuple(int(row['lineageColor'][i:i+2],16)/255 for i in (1,3,5))
                # Abnormal objects use a separate question-mark marker; Studio
                # intentionally hides their ordinary center point. Their saved
                # family color, ellipsoid shell and synced color remain intact.
                expected_center = (0., 0., 0., 0.) if is_abnormal_spheroid(cell) else (*expected,1)
                if (cell.lineage_color_mode != 'family' or tuple(cell.lineage_color_rgb) != expected
                    or annotation_color(cell) != expected
                    or InitialStateBuilder._rgba_for_center(editor,cell,alpha=1) != expected_center
                    or InitialStateBuilder._rgba_for_ellipsoid_shell(editor,cell,alpha=.15) != (*expected,.15)
                    or _cell_color(cell,0) != (*expected,1)):
                    raise AssertionError('Installed Studio does not display this predicted family color')
                families.setdefault(cell.lineage_root_id,set()).add(expected)
                if (f-1,cid) in nodes:
                    reconstructed.add((f-1,cid,f,cid,'continuation'))
                elif cell.source_parent_id:
                    parent = cell.source_parent_id.removeprefix(prefix)
                    if (f-1,parent) not in nodes:
                        raise AssertionError('Imported daughter has no preceding mother')
                    reconstructed.add((f-1,parent,f,cid,'division'))
                nodes[f,cid] = cell
        if (set(nodes) != set(observations) or reconstructed != expected_edges
                or center_error >= 1e-10 or tensor_error >= 1e-10
                or any(len(values)!=1 for values in families.values())):
            raise AssertionError('Prediction geometry, edges or family colors changed on import')
        checks.append(dict(display_z_scale=display_scale,rows=len(nodes),edges=len(reconstructed),
                           maximum_center_error=center_error,maximum_relative_tensor_error=tensor_error,
                           families=len(families),distinct_colors=len({next(iter(v)) for v in families.values()}),
                           center_shell_and_synced_colors_verified=True,stored_family_rgb_verified=True,
                           abnormal_transparent_centers=sum(is_abnormal_spheroid(c) for cells in imported.cells_by_frame.values() for c in cells),
                           abnormal_marker_layer_visibility_tested=False,unreviewed=len(nodes),manual_linked=0))
    if (checked_seal(source,seal_path)!=(source_hash,seal_hash)
            or sha(schema_csv)!=schema_hash or sha(manifest_path)!=manifest_hash):
        raise RuntimeError('An input changed during export and verification')
    receipt = dict(schema='sealed_studio_prediction_export_v2',source=str(source),source_sha256=source_hash,
                   seal=str(seal_path),seal_sha256=seal_hash,manifest=str(manifest_path),manifest_sha256=manifest_hash,
                   schema_template=str(schema_csv),schema_template_sha256=schema_hash,
                   template_usage='Header and saved voxel calibration only; no GT geometry, identities or links',
                   csv=str(target),csv_sha256=sha(target),frames=frame_numbers,rows=len(rows),tracks=len(starts),
                   root_count=len(root_order),edges=len(data['edges']),
                   divisions=len({(e['from_frame'],e['from_cell_id']) for e in data['edges'] if e['kind']=='division'}),
                   validation=checks,selection='One sealed complete prediction sequence; no GT correction or frame splicing',
                   review_status='All observations remain not_reviewed; family colors do not imply correctness',
                   tested_studio_source=str(studio_source),reader_sha256=sha(installed_reader.__file__),
                   exporter_sha256=sha(__file__),elapsed_seconds=time.monotonic()-started,
                   gui_scope='Installed actual CSV importer and center, shell and synchronized color functions; no GPU screenshot')
    if volume_audit is not None:
        if load_volume_review_links(volume_audit, source, manifest_path)[1] != volume_summary:
            raise RuntimeError('Final volume audit changed during export')
        receipt['final_volume_audit'] = volume_summary
    with receipt_path.open('x') as handle:
        handle.write(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--schema-csv',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--seal',type=Path)
    parser.add_argument('--studio-source',type=Path,default=INSTALLED_SOURCE)
    parser.add_argument('--dataset',default='Pos1')
    args = parser.parse_args()
    print(json.dumps(export(args.source,args.manifest,args.schema_csv,args.output,
                           seal_path=args.seal,studio_source=args.studio_source,dataset=args.dataset),indent=2))


if __name__=='__main__':
    main()
