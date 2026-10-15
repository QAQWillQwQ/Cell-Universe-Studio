#!/usr/bin/env python3
"""Bind sealed numeric graph predictions to unchanged GT for evaluation only.

This tool never changes predictions, selects candidates, or feeds GT to inference.
The existing evaluator can consume its output without changing matching rules.
Unavailable raw images or policy references are an error, not a bypass option.
"""
from __future__ import annotations
import argparse
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from evaluate_g2_recall_model import verified_frame_scope
from g2_numeric_feature_store import iter_feature_chunks

GRAPH_HASHES = ('node_sha256', 'node_features_sha256', 'edge_endpoints_sha256',
                'edge_sha256', 'edge_array_sha256', 'current_baseline_sha256')
GRAPH_FILES = (('node_csv', 'node_sha256'), ('node_features_npy', 'node_features_sha256'),
               ('edge_endpoints_npy', 'edge_endpoints_sha256'), ('edge_store', 'edge_sha256'),
               ('current_baseline_csv', 'current_baseline_sha256'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified(path, digest, label):
    if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest) or sha(path) != digest:
        raise ValueError('Changed or invalid hash: '+label)
    return Path(path)


def read(path):
    return json.loads(Path(path).read_text())


def keyed(frames, label):
    keys = [f['key'] for f in frames]
    if not keys or any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(keys):
        raise ValueError('Empty or duplicate frame keys: '+label)
    return dict(zip(keys, frames))


def verify_policy(old, receipt_path, receipt_sha):
    verified(receipt_path, receipt_sha, 'annotation policy receipt')
    receipt = read(receipt_path)
    root = Path(receipt_path).parent
    documents = {}
    for name in ('manifest.json', 'effective_annotations.json', 'unknown_policy_audit.json'):
        path = verified(root/name, receipt['outputs'][name], name)
        documents[name] = read(path)
    prepared = documents['manifest.json']
    for name in ('input_manifest_sha256', 'annotation_manifest_sha256'):
        if prepared[name] != old[name]:
            raise ValueError('Annotation policy is for different original bindings: '+name)
    audit = documents['unknown_policy_audit.json']
    verified(audit['reference'], audit['reference_sha256'], 'Unknown policy reference')
    annotations = read(verified(old['annotation_manifest'], old['annotation_manifest_sha256'],
                                'original annotations'))
    explicit = keyed(annotations['frames'], 'original annotations')
    effective = keyed(documents['effective_annotations.json']['frames'], 'effective annotations')
    originals = keyed(old['frames'], 'old bindings')
    if set(explicit) != set(originals) or set(effective) != set(originals):
        raise ValueError('Annotation policy frame scope changed')
    propagated = {(a['key'], a['source_sha256'], a['source_row'])
                  for a in audit['exact_source_matches'] if not a['already_explicit']}
    for key, binding in originals.items():
        for frame in (explicit[key], effective[key]):
            if frame['source_sha256'] != binding['GT_sha256'] or \
                    Path(frame['path']).resolve() != Path(binding['GT_source']).resolve():
                raise ValueError('GT source binding changed: '+key)
        if explicit[key]['annotations'] != binding['annotations']:
            raise ValueError('Original annotation geometry changed: '+key)
        restored = copy.deepcopy(effective[key])
        if len(restored['annotations']) != len(explicit[key]['annotations']):
            raise ValueError('Effective annotation rows changed: '+key)
        for current, original in zip(restored['annotations'], explicit[key]['annotations']):
            if current['explicit_unknown'] != original['explicit_unknown']:
                identity = (key, binding['GT_sha256'], original['source_row'])
                if original['explicit_unknown'] or not current['explicit_unknown'] or identity not in propagated:
                    raise ValueError('Unverified Unknown policy change: '+key)
                current['explicit_unknown'] = original['explicit_unknown']
                current.pop('supervision_unknown_provenance', None)
        if restored != explicit[key]:
            raise ValueError('Effective annotations changed beyond verified Unknown policy: '+key)
    return explicit, effective


def verify_manifest(manifest):
    if manifest.get('status') != 'completed' or manifest.get('no_gt_inputs') is not True or \
            manifest.get('gt_annotation_reads') != 0:
        raise ValueError('Complete image only manifest required')
    frames = keyed(manifest['frames'], 'numeric input manifest')
    selected = manifest['selected_keys']
    if len(selected) != len(set(selected)) or set(selected) != set(frames) or \
            manifest['completed_frames'] != len(frames) or manifest['expected_frames'] != len(frames):
        raise ValueError('Incomplete numeric manifest scope')
    names = manifest['feature_names']
    if [len(names[k]) for k in ('node', 'frame', 'edge')] != [27, 19, 156]:
        raise ValueError('Feature dimensions changed')
    for entry in frames.values():
        if entry.get('storage_format') != 'g2_lossless_numeric_graph_v1' or \
                entry['node_feature_names'] != names['node'] or entry['edge_feature_names'] != names['edge']:
            raise ValueError('Numeric graph schema or feature order changed')
        if any(k in entry for k in ('annotations', 'targets', 'targets_npz', 'node_gt_owner', 'gt_count')):
            raise ValueError('GT fields in image manifest')
    return frames


def verify_graph(entry):
    for path_key, hash_key in GRAPH_FILES:
        verified(entry[path_key], entry[hash_key], path_key)
    nodes = np.load(entry['node_features_npy'], mmap_mode='r', allow_pickle=False)
    ends = np.load(entry['edge_endpoints_npy'], mmap_mode='r', allow_pickle=False)
    count, edges = entry['candidates'], entry['edges']
    if count < 1 or edges < 0 or nodes.shape != (count, 27) or nodes.dtype != np.float32 or \
            ends.shape != (edges, 2) or ends.dtype != np.int64 or not np.isfinite(nodes).all():
        raise ValueError('Invalid graph arrays')
    if len(ends) and (ends.min() < 0 or ends.max() >= count):
        raise ValueError('Invalid graph endpoints')
    context = np.asarray(entry['frame_features'])
    if context.shape != (19,) or not np.isfinite(context).all():
        raise ValueError('Invalid frame features')
    store = read(entry['edge_store'])
    if store['array_sha256'] != entry['edge_array_sha256'] or store['shape'] != [edges, 156] or \
            store['feature_names'] != entry['edge_feature_names']:
        raise ValueError('Edge store differs from input manifest')
    # Iterate lossless chunks without retaining the complete edge matrix.
    for _start, _chunk in iter_feature_chunks(entry['edge_store']):
        pass
    with gzip.open(entry['node_csv'], 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count or list(rows[0]) != ['candidate_id', 'x', 'y', 'z', 'is_original', 'original_row_1based']:
        raise ValueError('Node metadata schema changed')
    ids = np.array([int(row['candidate_id']) for row in rows], np.int64)
    points = np.array([[float(row[k]) for k in 'xyz'] for row in rows])
    if len(set(ids)) != count or ids.min() < 0 or not np.isfinite(points).all():
        raise ValueError('Invalid candidate identity or coordinates')
    return ids, points, ends


def verify_prediction(run, entry, receipt):
    pred = read(verified(run['prediction'], run['sha256'], 'prediction document'))
    if pred['key'] != run['key'] or pred.get('gt_reads') != 0:
        raise ValueError('Prediction key or GT read receipt differs')
    for field in ('raw_sha256', 'candidates', 'edges')+GRAPH_HASHES:
        if pred[field] != entry[field]:
            raise ValueError('Prediction input binding changed: '+field)
    if Path(pred['raw']).resolve() != Path(entry['raw']).resolve():
        raise ValueError('Prediction raw path changed')
    if pred['scores_sha256'] != run['scores_sha256']:
        raise ValueError('Prediction score hash differs')
    score_path = verified(run['scores'], run['scores_sha256'], 'scores')
    ids, points, endpoints = verify_graph(entry)
    with np.load(score_path, allow_pickle=False) as scores:
        expected = dict(manifest_sha256=receipt['manifest_sha256'],
                        checkpoint_sha256=receipt['checkpoint_sha256'],
                        **{k: entry[k] for k in GRAPH_HASHES})
        for field, value in expected.items():
            if scores[field].shape != () or scores[field].item() != value:
                raise ValueError('Score input binding changed: '+field)
        if scores['candidate_ids'].dtype != np.int64 or not np.array_equal(scores['candidate_ids'], ids) or \
                scores['endpoints'].dtype != np.int64 or not np.array_equal(scores['endpoints'], endpoints):
            raise ValueError('Score candidate IDs or endpoints differ')
        for field, count in (('selection', len(ids)), ('affinity', len(endpoints)), ('ownership', len(endpoints))):
            if scores[field].shape != (count,) or scores[field].dtype != np.float32 or \
                    not np.isfinite(scores[field]).all():
                raise ValueError('Invalid model score: '+field)
        active = set(ids[scores['selection'] > 0].tolist())
    index = {int(value): i for i, value in enumerate(ids)}
    seen = set()
    for group in pred['groups']:
        members = group['candidate_ids']
        if not members or len(set(members)) != len(members) or seen.intersection(members) or not set(members) <= active:
            raise ValueError('Invalid output group membership')
        rows = [index[i] for i in members]
        if not np.array_equal(np.asarray(group['candidate_centers']), points[rows]) or \
                not np.allclose([group[k] for k in 'xyz'], points[rows].mean(0), rtol=0, atol=1e-12):
            raise ValueError('Prediction center differs from its candidates')
        seen.update(members)
    if seen != active or run['count'] != len(pred['groups']):
        raise ValueError('Incomplete selected candidate partition')
    return pred


def bind(predictions, predictions_sha256, old_bindings, old_bindings_sha256,
         annotation_policy_receipt, annotation_policy_receipt_sha256, keys=None):
    """Return bindings only after verifying every requested image and prediction."""
    receipt = read(verified(predictions, predictions_sha256, 'prediction index'))
    old = read(verified(old_bindings, old_bindings_sha256, 'old GT bindings'))
    if receipt.get('schema') != 'g2_recall_image_only_prediction_v1' or \
            receipt.get('status') != 'completed' or receipt.get('gt_reads') != 0 or receipt.get('denied_reads') != []:
        raise ValueError('Completed prediction receipt with zero GT reads required')
    frame_scope = verified_frame_scope(receipt, keys)
    manifest = read(receipt['manifest'])
    inputs = verify_manifest(manifest)
    runs = keyed(receipt['frames'], 'predictions')
    if set(receipt['selected_keys']) != set(runs) or len(receipt['selected_keys']) != len(runs):
        raise ValueError('Prediction selected scope differs')
    for name in ('checkpoint', 'normalizer', 'protocol', 'reference_protocol'):
        verified(receipt[name], receipt[name+'_sha256'], name)
    if not receipt.get('source_hashes'):
        raise ValueError('No executed source hashes')
    for path, digest in receipt['source_hashes'].items():
        verified(path, digest, 'executed inference source')
    originals = keyed(old['frames'], 'old bindings')
    if old['frames_count'] != len(originals) or not set(runs) <= set(originals):
        raise ValueError('Prediction scope has no original GT binding')
    verify_policy(old, annotation_policy_receipt, annotation_policy_receipt_sha256)
    frames = []
    for key, run in runs.items():
        entry, original = inputs[key], originals[key]
        if entry['raw_sha256'] != original['raw_sha256'] or \
                Path(entry['raw']).resolve() != Path(original['raw']).resolve():
            raise ValueError('Raw image differs from verified GT binding: '+key)
        verified(entry['raw'], entry['raw_sha256'], 'raw image '+key)
        verified(original['GT_source'], original['GT_sha256'], 'GT CSV '+key)
        verify_prediction(run, entry, receipt)
        frame = copy.deepcopy(original)
        frame['previous_graph_binding'] = {k: frame.pop(k) for k in list(frame)
            if k.startswith('graph_source_') or k in ('node_csv', 'node_sha256', 'edge_csv', 'edge_sha256',
                                                      'baseline_csv', 'baseline_sha256')}
        for field in ('node_csv', 'node_features_npy', 'edge_endpoints_npy', 'edge_store',
                      'current_baseline_csv', 'storage_format', 'candidates', 'edges')+GRAPH_HASHES:
            frame[field] = entry[field]
        frame.update(graph_source_kind='complete_numeric_image_graph',
                     graph_source_manifest=receipt['manifest'], graph_source_manifest_sha256=receipt['manifest_sha256'])
        frames.append(frame)
    result = copy.deepcopy(old)
    result.update(schema='g2_uncapped_evaluation_binding_v1', status='completed', frames=frames,
        frames_count=len(frames), input_manifest=receipt['manifest'], input_manifest_sha256=receipt['manifest_sha256'],
        previous_bindings=str(Path(old_bindings).resolve()), previous_bindings_sha256=old_bindings_sha256,
        prediction_index=str(Path(predictions).resolve()), prediction_index_sha256=predictions_sha256,
        annotation_policy_receipt=str(Path(annotation_policy_receipt).resolve()),
        annotation_policy_receipt_sha256=annotation_policy_receipt_sha256, frame_scope=frame_scope,
        binder_source_sha256=sha(__file__), evaluation_only=True, gt_used_only_after_predictions=True,
        predictions_modified=False, raw_files_verified=True, graph_and_scores_verified=True,
        note='Matching rules and annotations unchanged. Candidate support is not final detection accuracy.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('predictions', 'old-bindings', 'annotation-policy-receipt'):
        parser.add_argument('--'+name, type=Path, required=True)
        parser.add_argument('--'+name+'-sha256', required=True)
    parser.add_argument('--keys', nargs='+', help='Deliberate probe scope; default requires all input frames')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; preserve previous bindings')
    result = bind(args.predictions, args.predictions_sha256, args.old_bindings, args.old_bindings_sha256,
                  args.annotation_policy_receipt, args.annotation_policy_receipt_sha256, args.keys)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'], frames=result['frames_count'], output=str(args.output),
                         sha256=sha(args.output), evaluation_only=True)))


if __name__ == '__main__':
    main()
