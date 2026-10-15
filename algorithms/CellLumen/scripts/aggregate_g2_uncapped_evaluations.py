#!/usr/bin/env python3
"""Aggregate sealed frame evaluations without rebinding their score manifests.

GT enters this evaluation process only after prediction receipts exist. Numeric
edge caches may have been removed after binding, provided explicit cleanup
evidence preserves their hashes and all sealed evaluation artifacts.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch
import bind_g2_uncapped_evaluation as binding
import evaluate_g2_recall_model as evaluator
from predict_g2_uncapped_model import validate_checkpoint

MODES = ('gt_ellipsoid', 'fixed18', 'neighbor')
COUNTS = ('gt_count', 'pred_count', 'matched', 'missing', 'extra', 'excluded_unknown')


def read(path):
    return json.loads(Path(path).read_text())


def check(path, digest, label):
    return binding.verified(path, digest, label)


def retained_scores(run, entry, receipt):
    """Recheck retained identities and scores even when edge features are gone."""
    for path_key, hash_key in binding.GRAPH_FILES:
        check(entry[path_key], entry[hash_key], path_key)
    nodes = np.load(entry['node_features_npy'], mmap_mode='r', allow_pickle=False)
    ends = np.load(entry['edge_endpoints_npy'], mmap_mode='r', allow_pickle=False)
    n, e = entry['candidates'], entry['edges']
    if nodes.shape != (n, 27) or nodes.dtype != np.float32 or not np.isfinite(nodes).all() or \
            ends.shape != (e, 2) or ends.dtype != np.int64 or \
            (e and (ends.min() < 0 or ends.max() >= n)):
        raise ValueError('Invalid retained graph arrays')
    with gzip.open(entry['node_csv'], 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ids = np.array([int(r['candidate_id']) for r in rows], np.int64)
    points = np.array([[float(r[k]) for k in 'xyz'] for r in rows])
    if len(ids) != n or len(set(ids)) != n or not np.isfinite(points).all():
        raise ValueError('Invalid retained candidate identities')
    pred = read(check(run['prediction'], run['sha256'], 'prediction document'))
    if pred['key'] != run['key'] or pred.get('gt_reads') != 0:
        raise ValueError('Prediction identity or GT read claim differs')
    for field in ('raw_sha256', 'candidates', 'edges') + binding.GRAPH_HASHES:
        if pred[field] != entry[field]:
            raise ValueError('Prediction graph binding differs: '+field)
    if pred['scores_sha256'] != run['scores_sha256']:
        raise ValueError('Prediction score binding differs')
    with np.load(check(run['scores'], run['scores_sha256'], 'scores'), allow_pickle=False) as scores:
        expected = dict(manifest_sha256=receipt['manifest_sha256'],
                        checkpoint_sha256=receipt['checkpoint_sha256'],
                        **{k: entry[k] for k in binding.GRAPH_HASHES})
        for field, digest in expected.items():
            if scores[field].shape != () or scores[field].item() != digest:
                raise ValueError('Score binding differs: '+field)
        if not np.array_equal(scores['candidate_ids'], ids) or scores['candidate_ids'].dtype != np.int64 or \
                not np.array_equal(scores['endpoints'], ends) or scores['endpoints'].dtype != np.int64:
            raise ValueError('Score candidate identity or endpoint ordering differs')
        for field, count in (('selection', n), ('affinity', e), ('ownership', e)):
            if scores[field].shape != (count,) or scores[field].dtype != np.float32 or \
                    not np.isfinite(scores[field]).all():
                raise ValueError('Invalid retained scores')
        active = set(ids[scores['selection'] > 0].tolist())
    lookup = {int(value): i for i, value in enumerate(ids)}
    seen = set()
    for group in pred['groups']:
        members = group['candidate_ids']
        if not members or len(set(members)) != len(members) or seen.intersection(members) or \
                not set(members) <= active:
            raise ValueError('Invalid selected candidate partition')
        indices = [lookup[i] for i in members]
        if not np.array_equal(group['candidate_centers'], points[indices]) or \
                not np.allclose([group[k] for k in 'xyz'], points[indices].mean(0), rtol=0, atol=1e-12):
            raise ValueError('Prediction center differs from retained candidates')
        seen.update(members)
    if seen != active or run['count'] != len(pred['groups']):
        raise ValueError('Incomplete selected candidate partition')
    return pred


def verify_cleanup(record, entry, sealed):
    """Deleted chunks were checked by the sealed binder, not checked again now."""
    path = record.get('edge_cleanup_receipt')
    if path is None:
        # Full verification remains mandatory while no cleanup is declared.
        binding.verify_graph(entry)
        return dict(state='currently_verified', cleanup_receipt=None)
    digest = record['edge_cleanup_receipt_sha256']
    cleanup = read(check(path, digest, 'edge cleanup receipt'))
    if cleanup.get('schema') != 'g2_uncapped_edge_cache_cleanup_v1' or cleanup.get('status') != 'completed' or \
            cleanup['key'] != record['key'] or cleanup['edge_store_sha256'] != entry['edge_sha256'] or \
            Path(cleanup['edge_store']).resolve() != Path(entry['edge_store']).resolve():
        raise ValueError('Cleanup is for a different graph')
    store = read(entry['edge_store'])
    if store['array_sha256'] != entry['edge_array_sha256'] or store['shape'] != [entry['edges'], 156] or \
            store['feature_names'] != entry['edge_feature_names']:
        raise ValueError('Retained edge store schema differs')
    expected = {}
    parent = Path(entry['edge_store']).parent.resolve()
    for chunk in store['chunks']:
        removed = (parent/chunk['file']).resolve()
        if removed.parent != parent or str(removed) in expected:
            raise ValueError('Unsafe or repeated cleanup chunk')
        expected[str(removed)] = chunk['encoded_sha256']
    removed = cleanup['removed_chunks']
    actual = {str(Path(row['path']).resolve()): row['sha256'] for row in removed}
    if len(actual) != len(removed) or actual != expected or any(Path(p).exists() for p in expected):
        raise ValueError('Incomplete, changed or unexpected edge cleanup')
    artifacts = cleanup['sealed_artifacts']
    for filename, pinned in sealed.items():
        if artifacts.get(str(Path(filename).resolve())) != pinned:
            raise ValueError('Cleanup did not seal this evaluation artifact: '+filename)
    return dict(state='previously_verified_then_removed', cleanup_receipt=str(Path(path).resolve()),
                cleanup_receipt_sha256=digest, removed_chunks=len(removed),
                canonical_array_sha256=entry['edge_array_sha256'])


def aggregate(receipts, receipts_sha256, reference_protocol, reference_protocol_sha256,
              expected_input_manifest, expected_input_manifest_sha256,
              checkpoint, checkpoint_sha256, diagnostic_keys=None):
    declaration = read(check(receipts, receipts_sha256, 'evaluation receipt list'))
    if declaration.get('schema') != 'g2_uncapped_evaluation_receipts_v1' or declaration.get('status') != 'completed':
        raise ValueError('Complete explicit evaluation receipt list required')
    reference = read(check(reference_protocol, reference_protocol_sha256, 'reference training protocol'))
    canonical = read(check(expected_input_manifest, expected_input_manifest_sha256, 'expected image scope'))
    all_images = binding.keyed(canonical['frames'], 'expected image scope')
    expected = list(all_images) if diagnostic_keys is None else list(diagnostic_keys)
    if not expected or len(set(expected)) != len(expected) or not set(expected) <= set(all_images):
        raise ValueError('Invalid diagnostic frame scope')
    if diagnostic_keys is None and len(expected) != 127:
        raise ValueError('Full evaluation requires the declared127 frames; use explicit diagnostic keys')
    declared = declaration['expected_keys']
    if len(set(declared)) != len(declared) or set(declared) != set(expected):
        raise ValueError('Declared evaluation scope differs')
    check(checkpoint, checkpoint_sha256, 'fixed model checkpoint')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    completion_path = Path(checkpoint).parent/'completion.json'
    completion = read(completion_path)
    if completion.get('status') != 'completed' or completion['checkpoint_sha256'] != checkpoint_sha256 or \
            Path(completion['checkpoint']).resolve() != Path(checkpoint).resolve() or completion.get('denied_reads'):
        raise ValueError('Model training is not completed for this endpoint')
    if diagnostic_keys is None and (completion['completed_epochs'] != 100 or completion['frames'] != 75):
        raise ValueError('Full evaluation requires completed100epochs on75trainingframes')
    reports, evidence, seen = [], [], set()
    shared = None
    policy_cache = {}
    for link in declaration['records']:
        record = read(check(link['path'], link['sha256'], 'frame evaluation receipt'))
        key = record['key']
        if record.get('schema') != 'g2_uncapped_frame_evaluation_v1' or record.get('status') != 'completed':
            raise ValueError('Incomplete frame evaluation')
        if key in seen or key not in expected:
            raise ValueError('Duplicate or unexpected evaluated frame: '+key)
        seen.add(key)
        paths = {name: check(record[name], record[name+'_sha256'], name)
                 for name in ('prediction_index', 'bindings', 'metrics')}
        prediction, bound, metrics = [read(paths[k]) for k in ('prediction_index', 'bindings', 'metrics')]
        if prediction.get('status') != 'completed' or prediction.get('gt_reads') != 0 or prediction.get('denied_reads') != []:
            raise ValueError('Incomplete or nonisolated inference receipt')
        if prediction['checkpoint_sha256'] != checkpoint_sha256 or \
                Path(prediction['checkpoint']).resolve() != Path(checkpoint).resolve():
            raise ValueError('Mixed model checkpoint')
        evaluator.verified_frame_scope(prediction, [key])
        if prediction['selected_keys'] != [key] or len(prediction['frames']) != 1:
            raise ValueError('Each receipt must seal exactly one frame')
        manifest = read(prediction['manifest'])
        entries = binding.verify_manifest(manifest)
        entry = entries[key]
        for name in ('raw_sha256', 'current_baseline_sha256'):
            if entry[name] != all_images[key][name]:
                raise ValueError('Numeric graph differs from expected image source: '+key)
        if Path(entry['raw']).resolve() != Path(all_images[key]['raw']).resolve():
            raise ValueError('Different raw image path')
        check(entry['raw'], entry['raw_sha256'], 'raw image')
        for name in ('normalizer', 'protocol', 'reference_protocol'):
            check(prediction[name], prediction[name+'_sha256'], name)
        if prediction['reference_protocol_sha256'] != reference_protocol_sha256 or \
                Path(prediction['reference_protocol']).resolve() != Path(reference_protocol).resolve():
            raise ValueError('Mixed reference training protocol')
        for filename, digest in prediction['source_hashes'].items():
            check(filename, digest, 'inference source')
        protocol, normalizer = read(prediction['protocol']), read(prediction['normalizer'])
        epoch = validate_checkpoint(saved, protocol, reference, normalizer, manifest,
            prediction['protocol_sha256'], prediction['normalizer_sha256'], reference_protocol_sha256,
            prediction['run_kind'])
        if epoch != completion['completed_epochs'] or prediction['model_epoch'] != epoch or \
                completion['frames'] != len(saved['training_frame_keys']):
            raise ValueError('Checkpoint completion differs from inference')
        if prediction.get('training_keys_verified') is not True or prediction['trained_frame_keys'] != saved['training_frame_keys']:
            raise ValueError('Unverified training overlap')
        if diagnostic_keys is None and prediction['run_kind'] != 'primary':
            raise ValueError('Benchmark cannot become full evaluation')
        if bound.get('status') != 'completed' or bound.get('graph_and_scores_verified') is not True or \
                bound.get('raw_files_verified') is not True or bound.get('evaluation_only') is not True or \
                bound.get('predictions_modified') is not False or bound.get('gt_used_only_after_predictions') is not True:
            raise ValueError('Unverified evaluation binding')
        if bound['prediction_index_sha256'] != record['prediction_index_sha256'] or \
                bound['input_manifest_sha256'] != prediction['manifest_sha256'] or \
                bound['binder_source_sha256'] != binding.sha(binding.__file__) or \
                set(binding.keyed(bound['frames'], 'frame bindings')) != {key} or bound['frames_count'] != 1:
            raise ValueError('Evaluation binding provenance differs')
        old_path = check(bound['previous_bindings'], bound['previous_bindings_sha256'], 'original GT bindings')
        policy_path = check(bound['annotation_policy_receipt'], bound['annotation_policy_receipt_sha256'], 'GT policy receipt')
        policy_identity = (str(old_path.resolve()), bound['previous_bindings_sha256'],
                           str(policy_path.resolve()), bound['annotation_policy_receipt_sha256'])
        if policy_identity not in policy_cache:
            old = read(old_path)
            _, effective = binding.verify_policy(old, policy_path, bound['annotation_policy_receipt_sha256'])
            policy_cache[policy_identity] = (old, effective)
        old, effective = policy_cache[policy_identity]
        identity = (prediction['normalizer_sha256'], prediction['protocol_sha256'],
                    json.dumps(prediction['source_hashes'], sort_keys=True), policy_identity,
                    metrics['evaluator_source_sha256'], tuple(old['original_new20_frame_keys']))
        if shared is None:
            shared = identity
        elif shared != identity:
            raise ValueError('Mixed inference, GT policy or evaluator versions')
        gt = effective[key]
        original = binding.keyed(old['frames'], 'old GT binding')[key]
        selected_binding = bound['frames'][0]
        for field in ('GT_sha256', 'raw_sha256'):
            if selected_binding[field] != original[field]:
                raise ValueError('GT binding changed')
        for field in binding.GRAPH_HASHES:
            if selected_binding[field] != entry[field]:
                raise ValueError('Bound graph differs from inference')
        check(gt['path'], gt['source_sha256'], 'GT source')
        run = prediction['frames'][0]
        pred = retained_scores(run, entry, prediction)
        sealed = {str(paths[k].resolve()): record[k+'_sha256'] for k in paths}
        sealed.update({str(Path(run['prediction']).resolve()): run['sha256'],
                       str(Path(run['scores']).resolve()): run['scores_sha256']})
        cache = verify_cleanup(record, entry, sealed)
        inventory_path = policy_path.parent/'effective_annotations.json'
        if metrics['prediction_index_sha256'] != record['prediction_index_sha256'] or \
                metrics['binding_manifest_sha256'] != record['bindings_sha256'] or \
                metrics['model_checkpoint_sha256'] != checkpoint_sha256 or \
                metrics['inventory_sha256'] != binding.sha(inventory_path) or \
                metrics['annotation_policy_receipt_sha256'] != bound['annotation_policy_receipt_sha256'] or \
                metrics['unknown_policy_audit_sha256'] != binding.sha(policy_path.parent/'unknown_policy_audit.json') or \
                metrics['evaluator_source_sha256'] != binding.sha(evaluator.__file__) or \
                metrics['annotation_policy'] != 'effective' or metrics.get('raw_GT_binding_verified') is not True or \
                metrics.get('gt_used_only_after_predictions') is not True:
            raise ValueError('Metric evidence differs from sealed inputs')
        if metrics['frame_scope']['evaluated_frame_keys'] != [key] or len(metrics['frames']) != 1:
            raise ValueError('Metric frame scope differs')
        frame = metrics['frames'][0]
        match = re.fullmatch(r'pos(\d+)_f\d+', key)
        if match is None or frame['pos'] != int(match[1]) or frame['key'] != key or frame['gt_sha256'] != gt['source_sha256'] or \
                frame['training_overlap'] != (key in saved['training_frame_keys']) or \
                frame['old_G2_training_overlap'] != gt['in_G2_training_frame_keys']:
            raise ValueError('Metric identity or training overlap differs')
        # Matching remains implemented by the unchanged evaluator. Recomputing
        # from sealed centers detects stale or mismatched metrics after cleanup.
        expected_modes = {mode: evaluator.center_metrics(pred['groups'], gt['annotations'], mode) for mode in MODES}
        if frame['modes'] != expected_modes:
            raise ValueError('Perframe metrics differ from sealed predictions')
        reports.append(frame)
        evidence.append(dict(key=key, receipt=str(Path(link['path']).resolve()), receipt_sha256=link['sha256'],
                             sealed_artifacts=sealed, numeric_edge_evidence=cache))
    if seen != set(expected):
        raise ValueError('Missing frame evaluations: '+repr(sorted(set(expected)-seen)))
    reports.sort(key=lambda f: f['key'])
    new_keys = set(shared[-1])
    scopes = dict(all=reports, old_G2_new_frames=[f for f in reports if f['key'] in new_keys],
                  transfer_train_positions=[f for f in reports if f['pos'] not in (2, 8)],
                  transfer_validation_pos8=[f for f in reports if f['pos'] == 8],
                  transfer_test_pos2=[f for f in reports if f['pos'] == 2])
    for pos in sorted({f['pos'] for f in reports}):
        scopes['pos'+str(pos)] = [f for f in reports if f['pos'] == pos]
    totals = {name: {mode: {k: sum(f['modes'][mode][k] for f in frames) for k in COUNTS}
                     for mode in MODES} for name, frames in scopes.items()}
    return dict(schema='g2_uncapped_aggregate_evaluation_v1', status='completed',
        scope='all127_declared_frames' if diagnostic_keys is None else 'explicit_diagnostic_subset',
        frames=reports, totals=totals, expected_keys=sorted(expected), evaluated_frames=len(reports),
        evaluation_receipts=str(Path(receipts).resolve()), evaluation_receipts_sha256=receipts_sha256,
        expected_input_manifest=str(Path(expected_input_manifest).resolve()),
        expected_input_manifest_sha256=expected_input_manifest_sha256,
        reference_protocol=str(Path(reference_protocol).resolve()), reference_protocol_sha256=reference_protocol_sha256,
        model_checkpoint=str(Path(checkpoint).resolve()), model_checkpoint_sha256=checkpoint_sha256,
        model_completion_sha256=binding.sha(completion_path), frame_evidence=evidence,
        aggregator_source_sha256=binding.sha(__file__), evaluator_source_sha256=binding.sha(evaluator.__file__),
        source_prediction_receipts_modified=False, gt_used_only_after_predictions=True, production_eligible=False,
        note='Exact frame totals from unchanged center matching. Removed numeric chunks were verified before cleanup; they are not currently reverified. No shape or Studio validation.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('receipts', 'reference-protocol', 'expected-input-manifest', 'checkpoint'):
        parser.add_argument('--'+name, type=Path, required=True)
        parser.add_argument('--'+name+'-sha256', required=True)
    parser.add_argument('--diagnostic-keys', nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Preserve existing aggregation; choose a new output')
    result = aggregate(args.receipts, args.receipts_sha256, args.reference_protocol, args.reference_protocol_sha256,
        args.expected_input_manifest, args.expected_input_manifest_sha256, args.checkpoint, args.checkpoint_sha256,
        args.diagnostic_keys)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'], scope=result['scope'], frames=result['evaluated_frames'],
                         output=str(args.output), sha256=binding.sha(args.output))))


if __name__ == '__main__':
    main()
