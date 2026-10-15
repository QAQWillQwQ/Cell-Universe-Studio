#!/usr/bin/env python3
"""Audit sealed uncapped evaluations without training targets or inference.

The existing aggregator revalidates the frozen receipt chain, including removed
edge chunk evidence. GT is read only after predictions exist. Support ownership
is evaluation evidence, not a causal intervention or a training label artifact.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

import aggregate_g2_uncapped_evaluations as aggregation
import audit_g2_recall_stage_failures as legacy
import bind_g2_uncapped_evaluation as binding
import evaluate_g2_recall_model as evaluator
import prepare_g2_recall_supervision as geometry

MODES = aggregation.MODES
SCALE = np.array([1., 1., 4.])


def evaluation_support(points, annotations, complete_annotations=False):
    """Exact full-ellipsoid support masks, without targets, weights or labels.

    Positive owners are one-based confirmed annotation indices; -1 is ignored.
    Owner 0 is used only when the frozen policy declares complete annotations.
    Only the pure SPD radial geometry is imported from the existing policy.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Invalid raw candidate coordinates')
    if not isinstance(complete_annotations, bool):
        raise ValueError('Complete annotation policy must be boolean')
    known = [a for a in annotations if not a['is_trash'] and not a['explicit_unknown']]
    unknown_gt = [a for a in annotations if not a['is_trash'] and a['explicit_unknown']]
    rows = [a['source_row'] for a in known]
    if len(set(rows)) != len(rows):
        raise ValueError('Duplicate confirmed GT source rows')
    rho, delta = geometry.radial(points, known)
    unknown_rho, unknown_delta = geometry.radial(points, unknown_gt)
    inside = rho <= 1 + geometry.TOL
    expanded = rho <= 1 + delta[None, :] + geometry.TOL
    unknown = (unknown_rho <= 1 + unknown_delta[None, :] + geometry.TOL).any(1)
    counts = inside.sum(1)
    overlap = counts > 1
    boundary = (counts == 0) & expanded.any(1)
    unique = (counts == 1) & ~unknown
    outside = ~expanded.any(1) & ~unknown
    owner = np.full(len(points), -1, np.int32)
    if complete_annotations:
        owner[outside] = 0
    if known:
        owner[unique] = inside[unique].argmax(1) + 1
    return dict(owner=owner, bags=[np.flatnonzero(owner == i + 1) for i in range(len(known))],
                confirmed=known, unknown=unknown, overlap=overlap, boundary=boundary,
                outside_annotation_regions=outside)


def analyze_frame(points, ids, scores, prediction, annotations, modes, complete_annotations=False):
    """Derive support evidence from immutable centers and scores; never decode."""
    points, ids = np.asarray(points, float), np.asarray(ids)
    selection, affinity, ownership = [np.asarray(scores[k]) for k in ('selection', 'affinity', 'ownership')]
    endpoints = np.asarray(scores['endpoints'])
    n = len(ids)
    if ids.dtype != np.int64 or ids.shape != (n,) or len(set(ids.tolist())) != n or \
            (n and ids.min() < 0) or points.shape != (n, 3):
        raise ValueError('Invalid candidate identities or coordinates')
    if endpoints.dtype != np.int64 or endpoints.ndim != 2 or endpoints.shape[1] != 2 or \
            (len(endpoints) and (endpoints.min() < 0 or endpoints.max() >= n)):
        raise ValueError('Invalid score endpoint ordering')
    for value, length in ((selection, n), (affinity, len(endpoints)), (ownership, len(endpoints))):
        if value.shape != (length,) or not np.isfinite(value).all():
            raise ValueError('Invalid score dimensions or values')
    support = evaluation_support(points, annotations, complete_annotations)
    owner, known, bags = [support[k] for k in ('owner', 'confirmed', 'bags')]
    names = [a['original_row'].get('nodeId') or a['original_row']['name'] for a in known]
    groups = prediction['groups']
    expected = {mode: evaluator.center_metrics(groups, annotations, mode) for mode in MODES}
    if modes != expected:
        raise ValueError('Metrics differ from frozen centers and effective annotations')
    lookup = {int(value): i for i, value in enumerate(ids)}
    node_group = np.full(n, -1, np.int64)
    group_reports = []
    for index, group in enumerate(groups):
        members = group['candidate_ids']
        if not members or len(set(members)) != len(members) or any(v not in lookup for v in members):
            raise ValueError('Invalid output group identities')
        rows = np.array([lookup[v] for v in members], np.int64)
        if (node_group[rows] >= 0).any() or (selection[rows] <= 0).any():
            raise ValueError('Output groups conflict with selected partition')
        if not np.array_equal(group['candidate_centers'], points[rows]) or \
                not np.allclose([group[k] for k in 'xyz'], points[rows].mean(0), rtol=0, atol=1e-12):
            raise ValueError('Output center differs from candidate mean')
        node_group[rows] = index
        owners = sorted(set((owner[rows][owner[rows] > 0] - 1).tolist()))
        group_reports.append(dict(pred_index=index, candidate_ids=members,
            confirmed_GT_indices=owners, confirmed_GT_names=[names[i] for i in owners],
            mixed_confirmed_support=len(owners) > 1,
            background_members=int((owner[rows] == 0).sum()), ignored_members=int((owner[rows] < 0).sum()),
            outside_annotation_members=int(support['outside_annotation_regions'][rows].sum())))
    if not np.array_equal(node_group >= 0, selection > 0):
        raise ValueError('Incomplete selected candidate partition')
    objects = []
    for gi, bag in enumerate(bags):
        live = bag[selection[bag] > 0]
        own_groups = sorted(set(node_group[live].tolist()))
        mixed = [i for i in own_groups if group_reports[i]['mixed_confirmed_support']]
        pure = [i for i in own_groups if not group_reports[i]['mixed_confirmed_support']]
        best = int(bag[np.argmax(selection[bag])]) if len(bag) else None
        objects.append(dict(gt_index=gi, source_row=known[gi]['source_row'], name=names[gi],
            center_raw=known[gi]['xyz_raw'], bag_candidates=len(bag), positive_candidates=len(live),
            candidate_ids=ids[bag].tolist(), positive_candidate_ids=ids[live].tolist(),
            max_selection_logit=float(selection[best]) if best is not None else None,
            best_candidate_id=int(ids[best]) if best is not None else None,
            output_group_indices=own_groups, pure_group_indices=pure, mixed_group_indices=mixed,
            fragmented_support=len(own_groups) > 1,
            attribution_if_unmatched=legacy.attribution(len(bag), len(live), own_groups, pure, mixed)))
    for group in group_reports:
        group['fragmented_GT_indices'] = [i for i in group['confirmed_GT_indices'] if objects[i]['fragmented_support']]
    centers = np.asarray([a['xyz_raw'] for a in known], float).reshape(-1, 3)
    outputs = np.asarray([[g[k] for k in 'xyz'] for g in groups], float).reshape(-1, 3)
    nn = np.linalg.norm((centers[:, None] - centers[None]) * SCALE, axis=2)
    np.fill_diagonal(nn, np.inf)
    gates = np.minimum(18., .45 * nn.min(1)) if len(known) else np.empty(0)
    row_lookup = {a['source_row']: i for i, a in enumerate(known)}
    unmatched, extras, ignored = {}, {}, {}
    for mode in MODES:
        metric = modes[mode]
        assigned = {p['pred_index']: p for p in metric['pairs']}
        unmatched[mode] = []
        for missing in metric['unmatched_gt']:
            gi = row_lookup[missing['source_row']]
            obj = objects[gi]
            delta = outputs - centers[gi]
            distance = np.linalg.norm(delta * SCALE, axis=1)
            rho = np.sqrt(np.maximum(0, np.einsum('ni,ij,nj->n', delta,
                np.linalg.inv(known[gi]['shape_tensor_raw']), delta)))
            valid = {'gt_ellipsoid': rho <= 1 + 1e-7, 'fixed18': distance <= 18.,
                     'neighbor': distance <= gates[gi]}[mode]
            own = obj['output_group_indices']
            evidence = ('no_emitted_support' if not own else 'support_centers_outside_gate'
                        if not any(valid[i] for i in own) else 'support_center_assigned_to_other_GT')
            nearest = int(np.argmin(np.linalg.norm((points - centers[gi]) * SCALE, axis=1))) if n else None
            unmatched[mode].append(dict(obj, criterion=mode, neighbor_gate=float(gates[gi]),
                center_evidence=evidence, valid_center_group_indices=np.flatnonzero(valid).tolist(),
                supporting_group_details=[dict(pred_index=i, distance_xy4z=float(distance[i]),
                    ellipsoid_rho=float(rho[i]), passes_criterion=bool(valid[i]),
                    matched_to_source_row=assigned.get(i, {}).get('source_row'),
                    matched_to_GT=assigned.get(i, {}).get('node_id')) for i in own],
                nearest_raw_candidate=None if nearest is None else dict(candidate_id=int(ids[nearest]),
                    xyz_raw=points[nearest].tolist(), selection_logit=float(selection[nearest]),
                    support_owner=int(owner[nearest]),
                    distance_xy4z=float(np.linalg.norm((points[nearest] - centers[gi]) * SCALE)))))
        extras[mode] = [dict(group_reports[i]) for i in metric['extra_prediction_indices']]
        ignored[mode] = [dict(group_reports[i]) for i in metric['ignored_unknown']]
    left, right = endpoints.T
    cross = (owner[left] > 0) & (owner[right] > 0) & (owner[left] != owner[right])
    positive = (affinity > 0) & (ownership > 0)
    both_selected = (selection[left] > 0) & (selection[right] > 0)
    same_group = (node_group[left] >= 0) & (node_group[left] == node_group[right])
    evidence_edges = np.flatnonzero(cross & positive)
    top = evidence_edges[np.argsort(-np.minimum(affinity[evidence_edges], ownership[evidence_edges]), kind='stable')[:10]]
    relation_evidence = dict(positive_cross_owner_edges=len(evidence_edges),
        both_selected_positive_cross_owner_edges=int((cross & positive & both_selected).sum()),
        positive_cross_owner_edges_in_same_output_group=int((cross & positive & same_group).sum()),
        top10=[dict(edge_index=int(i), candidate_ids=ids[endpoints[i]].tolist(),
            confirmed_GT_names=[names[owner[j] - 1] for j in endpoints[i]],
            selected=[bool(selection[j] > 0) for j in endpoints[i]],
            same_output_group=bool(same_group[i]), affinity_logit=float(affinity[i]),
            ownership_logit=float(ownership[i])) for i in top],
        interpretation='Cross-owner scores are secondary evidence; signed barriers or removed endpoints may prevent a merge.')
    counts = dict(GT=len(known), GT_with_bag=sum(bool(len(b)) for b in bags),
        GT_with_positive_candidate=sum(o['positive_candidates'] > 0 for o in objects),
        GT_with_output_support=sum(bool(o['output_group_indices']) for o in objects),
        GT_with_mixed_group=sum(bool(o['mixed_group_indices']) for o in objects),
        GT_with_fragmented_support=sum(o['fragmented_support'] for o in objects),
        output_groups=len(groups), mixed_groups=sum(g['mixed_confirmed_support'] for g in group_reports),
        selected_nodes=int((selection > 0).sum()), selected_nodes_not_emitted=0,
        ignored_nodes=int((owner < 0).sum()), background_nodes=int((owner == 0).sum()),
        unknown_nodes=int(support['unknown'].sum()), overlap_nodes=int(support['overlap'].sum()),
        boundary_nodes=int(support['boundary'].sum()))
    return dict(counts=counts, objects=objects, groups=group_reports, unmatched=unmatched,
                extra_groups=extras, ignored_unknown_groups=ignored, relation_evidence=relation_evidence,
                complete_annotations=complete_annotations)


def verified_aggregate(path, digest):
    """Revalidate all frozen sources, retaining the aggregator's exact scope."""
    saved = binding.read(binding.verified(path, digest, 'aggregate evaluation'))
    if saved.get('schema') != 'g2_uncapped_aggregate_evaluation_v1' or saved.get('status') != 'completed':
        raise ValueError('Completed uncapped aggregate required')
    if saved['scope'] not in ('all127_declared_frames', 'explicit_diagnostic_subset'):
        raise ValueError('Unrecognized aggregate scope')
    fresh = aggregation.aggregate(saved['evaluation_receipts'], saved['evaluation_receipts_sha256'],
        saved['reference_protocol'], saved['reference_protocol_sha256'],
        saved['expected_input_manifest'], saved['expected_input_manifest_sha256'],
        saved['model_checkpoint'], saved['model_checkpoint_sha256'],
        saved['expected_keys'] if saved['scope'] == 'explicit_diagnostic_subset' else None)
    if fresh != saved:
        raise ValueError('Aggregate report differs from its frozen evaluation receipts')
    return saved


def audit(aggregate_path, aggregate_sha256):
    aggregate = verified_aggregate(aggregate_path, aggregate_sha256)
    reports = []
    metrics = binding.keyed(aggregate['frames'], 'aggregate metrics')
    for evidence in aggregate['frame_evidence']:
        record = binding.read(binding.verified(evidence['receipt'], evidence['receipt_sha256'], 'frame receipt'))
        index = binding.read(binding.verified(record['prediction_index'], record['prediction_index_sha256'], 'prediction index'))
        bound = binding.read(binding.verified(record['bindings'], record['bindings_sha256'], 'evaluation binding'))
        manifest = binding.read(binding.verified(index['manifest'], index['manifest_sha256'], 'input manifest'))
        entry = binding.keyed(manifest['frames'], 'numeric inputs')[record['key']]
        if any(float(entry.get('coordinate_registration', {}).get(k + '_offset', 0)) != 0 for k in 'xyz'):
            raise ValueError('Raw coordinate registration required')
        run = index['frames'][0]
        prediction = aggregation.retained_scores(run, entry, index)
        policy_path = Path(bound['annotation_policy_receipt'])
        policy = binding.read(binding.verified(policy_path, bound['annotation_policy_receipt_sha256'], 'annotation policy'))
        effective_path = policy_path.parent/'effective_annotations.json'
        effective = binding.read(binding.verified(effective_path, policy['outputs']['effective_annotations.json'], 'effective annotations'))
        annotation = binding.keyed(effective['frames'], 'effective annotations')[record['key']]
        prepared_path = policy_path.parent/'manifest.json'
        prepared = binding.read(binding.verified(prepared_path, policy['outputs']['manifest.json'], 'annotation preparation'))
        with gzip.open(entry['node_csv'], 'rt', newline='') as stream:
            nodes = list(csv.DictReader(stream))
        points = np.asarray([[float(row[k]) for k in 'xyz'] for row in nodes], float).reshape(-1, 3)
        ids = np.asarray([int(row['candidate_id']) for row in nodes], np.int64)
        with np.load(run['scores'], allow_pickle=False) as source:
            scores = {k: source[k] for k in ('selection', 'affinity', 'ownership', 'endpoints')}
        frame = metrics[record['key']]
        result = analyze_frame(points, ids, scores, prediction, annotation['annotations'], frame['modes'],
                               prepared.get('complete_annotations', False))
        result.update(key=record['key'], pos=frame['pos'], training_overlap=frame['training_overlap'],
            old_G2_training_overlap=frame['old_G2_training_overlap'], gt_sha256=frame['gt_sha256'],
            prediction_index_sha256=record['prediction_index_sha256'], prediction_sha256=run['sha256'],
            scores_sha256=run['scores_sha256'], input_manifest_sha256=index['manifest_sha256'],
            effective_annotations_sha256=policy['outputs']['effective_annotations.json'],
            annotation_policy_receipt_sha256=bound['annotation_policy_receipt_sha256'],
            numeric_edge_evidence=evidence['numeric_edge_evidence'],
            domain_gate_applied=prediction.get('domain_gate_applied'),
            modes=frame['modes'])
        reports.append(result)
    scopes = dict(all=reports, training_overlap=[r for r in reports if r['training_overlap']],
        no_training_overlap=[r for r in reports if not r['training_overlap']],
        old_G2_training_overlap=[r for r in reports if r['old_G2_training_overlap']],
        no_old_G2_training_overlap=[r for r in reports if not r['old_G2_training_overlap']],
        transfer_validation_pos8=[r for r in reports if r['pos'] == 8],
        transfer_test_pos2=[r for r in reports if r['pos'] == 2])
    summary = {name: dict(frames=len(rows),
        counts={k: sum(r['counts'][k] for r in rows) for k in reports[0]['counts']},
        unmatched_by_stage={mode: dict(Counter(o['attribution_if_unmatched'] for r in rows for o in r['unmatched'][mode])) for mode in MODES},
        unmatched_center_evidence={mode: dict(Counter(o['center_evidence'] for r in rows for o in r['unmatched'][mode])) for mode in MODES},
        extra_groups={mode: sum(len(r['extra_groups'][mode]) for r in rows) for mode in MODES}) for name, rows in scopes.items()}
    binding.verified(aggregate_path, aggregate_sha256, 'aggregate evaluation')
    return dict(schema='g2_uncapped_stage_failure_audit_v1', status='completed',
        aggregate_evaluation=str(Path(aggregate_path).resolve()), aggregate_evaluation_sha256=aggregate_sha256,
        scope=aggregate['scope'], expected_keys=aggregate['expected_keys'], frames=reports, summary=summary,
        model_checkpoint_sha256=aggregate['model_checkpoint_sha256'], evaluation_only=True,
        gt_used_only_after_predictions=True, predictions_modified=False, training_targets_written=False,
        model_forward_calls=0, decoder_calls=0, production_eligible=False,
        source_hashes={str(Path(p).resolve()): binding.sha(p) for p in
            (__file__, aggregation.__file__, binding.__file__, evaluator.__file__, geometry.__file__, legacy.__file__)},
        caveats=['Support ownership is evaluation evidence, not a causal intervention.',
            'Empty support means no unambiguous candidate in the full GT ellipsoid, not no nearby raw proposal.',
            'Unknown regions are expanded for support exclusion; center matching keeps the unchanged evaluator policy.',
            'Pure among confirmed owners may still include ignored or background members.',
            'Fragmentation is secondary support evidence, not automatically an extra prediction.',
            'Center evidence is specific to each matching gate; assignment competition is reported separately.',
            'Signed relation barriers can block positive relations; scores alone do not establish observed merges.',
            'Training overlap is not generalization. No shape fitting or Studio validation.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregate', type=Path, required=True)
    parser.add_argument('--aggregate-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; preserve previous audit')
    result = audit(args.aggregate, args.aggregate_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='completed', frames=len(result['frames']),
                          output=str(args.output), sha256=binding.sha(args.output))))


if __name__ == '__main__':
    main()
