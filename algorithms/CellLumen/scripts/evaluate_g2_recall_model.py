#!/usr/bin/env python3
"""Score sealed center predictions after inference; never used to choose outputs."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
from scipy.optimize import linear_sum_assignment

SCALE = np.diag([1., 1., 4.])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_frame_scope(receipt, requested_keys=None):
    """Require an exact, explicit frame scope before aggregating accuracy."""
    manifest_path = Path(receipt['manifest'])
    if sha(manifest_path) != receipt['manifest_sha256']:
        raise ValueError('Raw input manifest changed after prediction')
    manifest = json.loads(manifest_path.read_text())

    def keys(frames, source):
        values = [f['key'] for f in frames]
        if not values or len(set(values)) != len(values):
            raise ValueError('Empty or duplicate frame keys in ' + source)
        return values

    available = keys(manifest['frames'], 'raw input manifest')
    evaluated = keys(receipt['frames'], 'prediction index')
    expected = available if requested_keys is None else list(requested_keys)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError('Requested frame keys must be nonempty and unique')
    if not set(expected) <= set(available):
        raise ValueError('Requested keys are absent from raw input manifest: ' +
                         ', '.join(sorted(set(expected) - set(available))))
    if set(evaluated) != set(expected):
        raise ValueError('Prediction frame scope mismatch; missing=' +
                         repr(sorted(set(expected) - set(evaluated))) +
                         '; unexpected=' + repr(sorted(set(evaluated) - set(expected))))
    return dict(mode='all_input_frames' if requested_keys is None else 'explicit_subset',
                input_frame_count=len(available), expected_frame_count=len(expected),
                evaluated_frame_count=len(evaluated), expected_frame_keys=sorted(expected),
                evaluated_frame_keys=sorted(evaluated), input_manifest_sha256=receipt['manifest_sha256'])


def verified_prediction_document(run, seen_keys):
    if sha(run['prediction']) != run['sha256']:
        raise ValueError('Prediction document changed after inference')
    prediction = json.loads(Path(run['prediction']).read_text())
    key = prediction['key']
    if key in seen_keys:
        raise ValueError('Duplicate frame key in prediction documents: ' + key)
    if key != run['key']:
        raise ValueError('Prediction document key differs from index: ' + run['key'])
    seen_keys.add(key)
    return prediction


def center_metrics(predictions, annotations, mode):
    known = [a for a in annotations if not a['is_trash'] and not a['explicit_unknown']]
    unknown = [a for a in annotations if not a['is_trash'] and a['explicit_unknown']]
    pc = np.array([[p[k] for k in 'xyz'] for p in predictions], dtype=float).reshape(-1, 3) @ SCALE
    gc = np.array([g['xyz_raw'] for g in known], dtype=float).reshape(-1, 3) @ SCALE
    distances = np.linalg.norm(pc[:, None]-gc[None], axis=2)
    nn = np.linalg.norm(gc[:, None]-gc[None], axis=2)
    np.fill_diagonal(nn, np.inf)
    gates = np.minimum(18., .45*nn.min(axis=1)) if len(known) else np.empty(0)
    rho = np.empty((len(predictions), len(known)))
    for j, gt in enumerate(known):
        delta = pc-gc[j]
        inverse = np.linalg.inv(SCALE @ np.array(gt['shape_tensor_raw']) @ SCALE)
        rho[:, j] = np.sqrt(np.maximum(0., np.einsum('ni,ij,nj->n', delta, inverse, delta)))
    valid = {'gt_ellipsoid': rho <= 1+1e-7, 'fixed18': distances <= 18., 'neighbor': distances <= gates[None]}[mode]
    pairs = []
    if distances.size:
        # Invalid edges cost more than any change among all valid assignments.
        penalty = (min(distances.shape)+1)*(float(distances.max())+1.)
        rows, cols = linear_sum_assignment(np.where(valid, distances, penalty))
        for i, j in zip(rows, cols):
            if valid[i, j]:
                pairs.append(dict(pred_index=int(i), gt_index=int(j), source_row=known[j]['source_row'],
                                  node_id=known[j]['original_row'].get('nodeId') or known[j]['original_row']['name'],
                                  distance=float(distances[i, j]), ellipsoid_rho=float(rho[i, j]),
                                  neighbor_gate=float(gates[j])))
    matched_p, matched_g = {p['pred_index'] for p in pairs}, {p['gt_index'] for p in pairs}
    extras, ignored = [], []
    for i, center in enumerate(pc):
        if i in matched_p:
            continue
        contained = False
        for gt in unknown:
            delta = center-SCALE@np.array(gt['xyz_raw'])
            contained |= bool(delta @ np.linalg.inv(SCALE@np.array(gt['shape_tensor_raw'])@SCALE) @ delta <= 1+1e-7)
        (ignored if contained else extras).append(i)
    return dict(gt_count=len(known), pred_count=len(predictions), matched=len(pairs),
                missing=len(known)-len(pairs), extra=len(extras), ignored_unknown=ignored,
                excluded_unknown=len(unknown), pairs=pairs, extra_prediction_indices=extras,
                unmatched_gt=[dict(source_row=g['source_row'], node_id=g['original_row'].get('nodeId') or g['original_row']['name'], xyz_raw=g['xyz_raw']) for j, g in enumerate(known) if j not in matched_g],
                mean_distance=float(np.mean([p['distance'] for p in pairs])) if pairs else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--bindings', type=Path, required=True,
                        help='Verified raw image, feature graph and GT source bindings')
    parser.add_argument('--annotation-policy-receipt', type=Path, required=True)
    parser.add_argument('--annotation-policy', choices=('effective', 'explicit'), default='effective',
                        help='effective also excludes verified Unknown identities in the same unchanged lineage CSV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--keys', nargs='+',
                        help='Explicit subset for a deliberate probe; default requires every input frame.')
    args = parser.parse_args()
    receipt = json.loads(args.predictions.read_text())
    assert receipt['gt_reads'] == 0 and not receipt['denied_reads']
    frame_scope = verified_frame_scope(receipt, args.keys)
    inventory = json.loads(args.inventory.read_text())
    frames = {f['key']: f for f in inventory['frames']}
    binding_document = json.loads(args.bindings.read_text())
    assert receipt['manifest_sha256'] == binding_document['input_manifest_sha256']
    policy_receipt = json.loads(args.annotation_policy_receipt.read_text())
    policy_root = args.annotation_policy_receipt.parent
    for name in ('manifest.json', 'unknown_policy_audit.json', 'effective_annotations.json'):
        assert sha(policy_root/name) == policy_receipt['outputs'][name]
    policy_audit = json.loads((policy_root/'unknown_policy_audit.json').read_text())
    assert sha(policy_audit['reference']) == policy_audit['reference_sha256']
    expected_annotation_sha = (policy_receipt['outputs']['effective_annotations.json']
        if args.annotation_policy == 'effective' else binding_document['annotation_manifest_sha256'])
    assert sha(args.inventory) == expected_annotation_sha, 'Annotation policy mismatch'
    bindings = {f['key']: f for f in binding_document['frames']}
    assert len(frames) == len(inventory['frames'])
    assert len(bindings) == len(binding_document['frames'])
    new_keys = set(binding_document['original_new20_frame_keys'])
    reports = []
    document_keys = set()
    for run in receipt['frames']:
        pred = verified_prediction_document(run, document_keys)
        gt = frames[run['key']]
        binding = bindings[run['key']]
        for name in ('raw_sha256', 'node_sha256', 'edge_sha256'):
            assert pred[name] == binding[name], (run['key'], name, 'input binding mismatch')
        assert gt['source_sha256'] == binding['GT_sha256']
        assert sha(gt['path']) == gt['source_sha256']
        modes = {m: center_metrics(pred['groups'], gt['annotations'], m) for m in ['gt_ellipsoid', 'fixed18', 'neighbor']}
        reports.append(dict(key=run['key'], pos=int(re.match(r'pos(\d+)', run['key'])[1]),
                            training_overlap=(run['key'] in receipt['trained_frame_keys'])
                                if receipt.get('training_keys_verified', False) else None,
                            old_G2_training_overlap=gt['in_G2_training_frame_keys'], gt_sha256=gt['source_sha256'], modes=modes))
    scopes = dict(all=reports, old_G2_new_frames=[f for f in reports if f['key'] in new_keys],
                  transfer_train_positions=[f for f in reports if f['pos'] not in (2, 8)],
                  transfer_validation_pos8=[f for f in reports if f['pos'] == 8],
                  transfer_test_pos2=[f for f in reports if f['pos'] == 2])
    for pos in sorted({f['pos'] for f in reports}):
        scopes['pos'+str(pos)] = [f for f in reports if f['pos'] == pos]
    totals = {name: {mode: {k: sum(f['modes'][mode][k] for f in ff) for k in ['gt_count', 'pred_count', 'matched', 'missing', 'extra', 'excluded_unknown']} for mode in ['gt_ellipsoid', 'fixed18', 'neighbor']} for name, ff in scopes.items()}
    result = dict(frames=reports, totals=totals, prediction_index_sha256=sha(args.predictions), inventory_sha256=sha(args.inventory),
                  frame_scope=frame_scope,
                  evaluator_source_sha256=sha(__file__),
                  binding_manifest_sha256=sha(args.bindings), raw_GT_binding_verified=True,
                  annotation_policy=args.annotation_policy,
                  annotation_policy_receipt_sha256=sha(args.annotation_policy_receipt),
                  unknown_policy_audit_sha256=sha(policy_root/'unknown_policy_audit.json'),
                  model_checkpoint_sha256=receipt['checkpoint_sha256'], gt_used_only_after_predictions=True,
                  note='Center matching only in x,y,4z. neighbor=min(18,.45*nearest confirmed GT distance). Training overlap is not generalization.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
