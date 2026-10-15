"""Freeze current reliable GT to verified, unlearned G2 candidate graphs.

Outputs are new research manifests. Original GT, graphs, production and models
are read only. Annotation bindings are kept out of the image input manifest.
Run with the existing napari Python environment (numpy, pandas, tifffile).
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import re
import shutil
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[2]
OLD = Path('/Volumes/T9/🦠Cell Universe/🟣Output/🎯Goal Set_Cell Lumen Pavac高质量3D Segmentation/neural_brightness_control_v1/expanded_GT_20261003_v1/expanded_training_v1')
RAW_ROOT = Path('/Volumes/T9/🦠Cell Universe/💿Data/PAVAK_2026')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, default=ROOT/'C++/tmp/g2_retrain_20261007/data_inventory')
args = parser.parse_args()
OUT = args.out.resolve()
GT = ROOT/'C++/tmp/recall_20261007/gt_inventory/primary_resolved.json'
REPRO = ROOT/'C++/tmp/recall_20261007/g2_repro'
OUT.mkdir(parents=True, exist_ok=True)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def dump(name, value):
    with (OUT/name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')

old_path = OLD/'image_inputs/manifest.json'
old = json.loads(old_path.read_text())
gt = json.loads(GT.read_text())
assert len(gt['frames']) == 127
assert all(f['key'] != 'pos6_f019' and f['pos'] != 4 for f in gt['frames'])
assert len(next(f for f in gt['frames'] if f['key'] == 'pos6_f005')['annotations']) == 5
assert old['GT_reads'] == 0 and not old['annotation_fields'] and not old['learned_embeddings']
old_by_key = {f['key']: f for f in old['frames']}
catalog = {}
for entry in old['frames']:
    catalog.setdefault(entry['key'], []).append((copy.deepcopy(entry), old_path, 'expanded108', 0))
for root in [REPRO, OUT/'fresh_missing']:
    for manifest in sorted(root.glob('**/neural_controller/*/inputs/manifest.json')):
        match = re.search(r'/predictions/(pos\d+_f\d+)', str(manifest))
        if not match:
            continue
        d = json.loads(manifest.read_text())
        assert d['status'] == 'completed' and d['gt_annotation_reads'] == 0
        assert len(d['frames']) == 1
        e = copy.deepcopy(d['frames'][0])
        e['source_manifest'] = str(manifest)
        e['source_manifest_sha256'] = sha(manifest)
        catalog.setdefault(match[1], []).append((e, manifest, 'fresh_native', 1))

entries, bindings, alternates, checks, raw_changes, missing = [], [], [], [], [], []
verified_paths = {}
def verify(path, expected):
    actual = verified_paths.setdefault(str(path), sha(path)) if str(path) not in verified_paths else verified_paths[str(path)]
    assert actual == expected, (str(path), actual, expected)
    return actual

for f in gt['frames']:
    key = f['key']
    verify(f['path'], f['source_sha256'])
    notes = ' '.join(a['original_row'].get('notes', '') for a in f['annotations'])
    clean_hints = sorted(set(re.findall(r'CleanData_pos\d+(?:_\d+(?:\.\d+)?G)?', notes)))
    assert len(clean_hints) <= 1, (key, clean_hints)
    if clean_hints:
        expected_raw = RAW_ROOT/f"Pos{f['pos']}"/clean_hints[0]/f"SPIMA_t{f['frame']:03d}.tif"
        raw_reason = 'Explicit source dataset in GT export notes'
    elif key in old_by_key:
        expected_raw = Path(old_by_key[key]['raw'])
        raw_reason = 'Existing frozen source binding retained; GT notes have no distinct dataset identifier'
    else:
        expected_raw = RAW_ROOT/f"Pos{f['pos']}"/'SPIMA'/f"SPIMA_t{f['frame']:03d}.tif"
        raw_reason = 'New Pos6 or Pos7 GT notes identify SPIMA; use the matching full source'
    options = catalog.get(key, [])
    matching = [x for x in options if Path(x[0]['raw']) == expected_raw]
    for e, manifest, source, rank in options:
        if Path(e['raw']) != expected_raw:
            alternates.append(dict(independent_frame_key=key, raw=e['raw'], raw_sha256=e['raw_sha256'], source_manifest=str(manifest), source_kind=source, entry=e, role='Alternate raw view only. Not part of training or GT-matched primary evaluation.'))
    if not matching:
        missing.append(dict(key=key, expected_raw=str(expected_raw), reason=raw_reason))
        continue
    e, manifest, source, rank = min(matching, key=lambda x:(x[3], str(x[1])))
    if key in old_by_key and old_by_key[key]['raw'] != str(expected_raw):
        raw_changes.append(dict(key=key, previous_raw=old_by_key[key]['raw'], current_raw=str(expected_raw), reason=raw_reason))
    for kind in ['node', 'edge']:
        verify(e[kind+'_csv'], e[kind+'_sha256'])
    verify(e['raw'], e['raw_sha256'])
    verify(e['source_original'], e['source_original_sha256'])
    if e.get('source_candidate_csv'):
        verify(e['source_candidate_csv'], e['source_candidate_csv_sha256'])
    nodes, edges = pd.read_csv(e['node_csv']), pd.read_csv(e['edge_csv'])
    assert e['node_feature_names'] == old['feature_names']['node']
    assert e['edge_feature_names'] == old['feature_names']['edge']
    assert len(e['frame_features']) == len(old['feature_names']['frame']) == 19
    assert nodes[e['node_feature_names']].shape[1] == 27
    assert edges[e['edge_feature_names']].shape[1] == 156
    assert np.isfinite(nodes[e['node_feature_names']].to_numpy()).all()
    assert np.isfinite(edges[e['edge_feature_names']].to_numpy()).all()
    assert np.isfinite(e['frame_features']).all()
    ep = edges[['left', 'right']].to_numpy(dtype=np.int64)
    assert ep.min() >= 0 and ep.max() < len(nodes)
    assert len(nodes) == e['candidates'] and len(edges) == e['edges']
    assert len(set(nodes['candidate_id'])) == len(nodes)
    with tifffile.TiffFile(e['raw']) as raw_file:
        shape = list(raw_file.series[0].shape)
    assert len(shape) == 3
    coords = np.asarray([a['xyz_raw'] for a in f['annotations']])
    in_bounds = ((coords >= 0) & (coords <= np.asarray(shape[::-1])-1)).all(axis=1)
    assert in_bounds.all(), (key, 'GT center outside expected raw bounds')
    for name in ['key', 'frame_key', 'view_key', 'independent_frame_key', 'independent_frame_group']:
        e[name] = key
    e['frame_index'] = f['frame']
    e['current_baseline_csv'] = e['source_original']
    e['current_baseline_sha256'] = e['source_original_sha256']
    e['baseline_csv'] = e['source_original']
    e['baseline_sha256'] = e['source_original_sha256']
    e['coordinate_registration'] = dict(x_offset=0, y_offset=0, z_offset=0, kind='same_raw')
    e['endpoint_indexing'] = 'Zero-based local node row indices, not global candidate_id values.'
    e.update(node_dim=27, edge_dim=156, frame_dim=19, node_finite=True, edge_finite=True)
    entries.append(e)
    bindings.append(dict(key=key, pos=f['pos'], frame=f['frame'], raw=e['raw'], raw_sha256=e['raw_sha256'], raw_shape_zyx=shape, raw_binding_reason=raw_reason, graph_source_kind=source, graph_source_manifest=str(manifest), graph_source_manifest_sha256=sha(manifest), node_csv=e['node_csv'], node_sha256=e['node_sha256'], edge_csv=e['edge_csv'], edge_sha256=e['edge_sha256'], baseline_csv=e['source_original'], baseline_sha256=e['source_original_sha256'], GT_source=f['path'], GT_sha256=f['source_sha256'], source_id=f['source_id'], annotation_count=len(f['annotations']), explicit_unknown_count=sum(a['explicit_unknown'] or a['is_trash'] for a in f['annotations']), annotations=f['annotations'], GT_center_in_bounds=True))
    checks.append(dict(key=key, source=source, candidates=len(nodes), edges=len(edges), raw_shape_zyx=shape, feature_names_match=True, finite=True, source_hashes_verified=True))
    print('verified', key, source, len(nodes), len(edges), flush=True)

if missing:
    dump('missing_graph_coverage.json', missing)
    raise SystemExit(f'{len(missing)} expected raw graphs missing; no primary manifest published')
assert len(entries) == len(bindings) == 127
new20 = sorted(set(f['key'] for f in gt['frames']) - set(old_by_key))
assert len(new20) == 20
runtime = ROOT/'C++/runtime/cell_lumen_g2_expanded108_s300r300/cell_lumen_selection_v2'
source_paths = dict(selection_training=OLD/'geometry_v2_selection_train108_add300/source_snapshot/selection_finetune.py', selection_loss=OLD/'geometry_v2_selection_train108_add300/source_snapshot/selection_loss.py', selection_model=OLD/'geometry_v2_selection_train108_add300/source_snapshot/model.py', relation_training=OLD/'geometry_v2_relation_train108_add300/code/relation_finetune.py', target_builder=OLD/'supervision/target_builder/build_targets.py', target_geometry=OLD/'supervision/target_builder/target_geometry.py', graph_assembly=OLD/'assemble_image_inputs.py', original_annotations=OLD.parent/'geometry_parser_v2/canonical_annotations.json', original_target_manifest=OLD/'supervision/targets_geometry_v2/manifest.json', original_normalizer=runtime/'normalizer.json', original_selection_checkpoint=OLD/'geometry_v2_selection_train108_add300/selection_additional_300.pt', original_relation_checkpoint=OLD/'geometry_v2_relation_train108_add300/relation_additional_300.pt', runtime_metadata=runtime/'model_metadata.json', original_selection_protocol=OLD/'geometry_v2_selection_train108_add300/protocol.json', original_relation_protocol=OLD/'geometry_v2_relation_train108_add300/protocol.json')
source_inventory = {k:dict(path=str(v), sha256=sha(v)) for k,v in source_paths.items()}
dump('original_training_sources.json', dict(sources=source_inventory, warning='Original training scripts assert old checkpoint hashes and relation frame count108. Reuse model/loss definitions through a new parameterized entry point; never overwrite historical scripts.', transfer_audit='Random initialization and normalization fitted only on training positions. G2 checkpoint cannot substantiate whole-Pos holdout because it was trained on the historical108, including Pos2 and Pos8.'))
dump('current_annotations.json', gt)
image = dict(status='completed', schema='current_g2_raw_inputs_v1', frames=entries, frame_count=127, view_count=127, independent_frame_count=127, feature_names=old['feature_names'], node_dim=27, edge_dim=156, frame_dim=19, annotation_fields=False, learned_embeddings=False, GT_reads=0, GT_annotation_reads=0, model_checkpoint_reads=0, model_forwards=0, nodes_total=sum(e['candidates'] for e in entries), edges_total=sum(e['edges'] for e in entries), source_feature_provenance='Existing raw-only graphs; graph builders did not read GT or learned outputs. This inventory reads GT only to select correct raw provenance and freezes labels separately.', normalizer_reused=False, normalizer_policy='New wholePos transfer audit must fit preprocessing statistics on training positions only.', script_sha256=sha(__file__))
dump('image_inputs_manifest.json', image)
dump('current_graph_gt_manifest.json', dict(schema='current_g2_graph_GT_binding_v1', frames=bindings, frames_count=127, input_manifest=str(OUT/'image_inputs_manifest.json'), input_manifest_sha256=sha(OUT/'image_inputs_manifest.json'), annotation_manifest=str(OUT/'current_annotations.json'), annotation_manifest_sha256=sha(OUT/'current_annotations.json'), source_GT_manifest=str(GT), source_GT_manifest_sha256=sha(GT), unresolved_excluded=['pos6_f019'], explicit_version_decision={'pos6_f005':'Later5cell GT per user'}, original_new20_frame_keys=new20, raw_source_corrections=raw_changes, labels_training_only=True, inference_GT_reads=0))
dump('alternate_raw_views.json', dict(primary_training=False, views=alternates))
keys = {s:[f['key'] for f in gt['frames'] if (f['pos'] == 8 if s == 'validation' else f['pos'] == 2 if s == 'test' else f['pos'] not in [2,8])] for s in ['train','validation','test']}
dump('split_plan.json', dict(transfer_audit=dict(initialization='random', train_positions=[0,1,3,5,6,7], validation_positions=[8], test_positions=[2], training_frame_keys=keys['train'], validation_frame_keys=keys['validation'], heldout_frame_keys=keys['test'], preprocessing='Fit only on train positions', test_usage='One final sealed transfer audit; no threshold/model selection on test', caveat='These positions and failures have already informed historical research. This is a new-model transfer audit, not a fully untouched biological cohort.'), final_all_GT_fit=dict(role='Separate run after protocol frozen;127frames in-sample, no heldout claim', training_frame_keys=[f['key'] for f in gt['frames']], initialization='Must be explicitly recorded by final training run'), original_new20_frame_keys=new20, original_G2_seen_frame_keys=sorted(set(old_by_key)&set(f['key'] for f in gt['frames']))))
dump('validation.json', dict(frames=checks, frame_count=127, feature_dimensions=[27,19,156], current_GT_rows=sum(len(f['annotations']) for f in gt['frames']), explicit_unknown_rows=sum(a['explicit_unknown'] or a['is_trash'] for f in gt['frames'] for a in f['annotations']), raw_source_corrections=raw_changes, coverage_missing=[], new20_frame_keys=new20, graph_source_counts={s:sum(c['source']==s for c in checks) for s in ['expanded108','fresh_native']}, verified_file_hashes=verified_paths))
print(json.dumps(dict(frames=127, source_counts={s:sum(c['source']==s for c in checks) for s in ['expanded108','fresh_native']}, new_frames=len(new20), raw_source_corrections=raw_changes, splits={k:len(v) for k,v in keys.items()}),ensure_ascii=False),flush=True)
