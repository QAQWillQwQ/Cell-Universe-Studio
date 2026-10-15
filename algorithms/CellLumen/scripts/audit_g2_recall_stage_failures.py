#!/usr/bin/env python3
"""Attribute sealed G2 recall errors using evaluation-only GT support labels.

No model forward, decoder rerun, inference edits or GT edits occur here. These
are stage attributions from candidate support, not proof of a unique cause.
NumPy only; no Torch or SciPy dependency.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
import numpy as np

MODES = ('gt_ellipsoid', 'fixed18', 'neighbor')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def keyed(frames):
    result = {f['key']: f for f in frames}
    if len(result) != len(frames):
        raise ValueError('Duplicate frame keys')
    return result


def attribution(bag_count, surviving_count, own_groups, pure_groups, mixed_groups):
    if bag_count == 0:
        return 'proposal_not_covered'
    if surviving_count == 0:
        return 'unary_removed'
    if not own_groups:
        return 'selected_not_emitted'
    if mixed_groups and not pure_groups:
        return 'relation_merge_support'
    return 'center_or_assignment_error'


def self_test():
    assert attribution(0, 0, [], [], []) == 'proposal_not_covered'
    assert attribution(3, 0, [], [], []) == 'unary_removed'
    assert attribution(3, 1, [], [], []) == 'selected_not_emitted'
    assert attribution(3, 1, [0], [], [0]) == 'relation_merge_support'
    assert attribution(3, 1, [0], [0], []) == 'center_or_assignment_error'
    # Mixed support remains secondary if a pure group also survived.
    assert attribution(3, 2, [0, 1], [0], [1]) == 'center_or_assignment_error'
    return {'six_stage_cases': True}


def load_points(entry, candidate_ids):
    if sha(entry['node_csv']) != entry['node_sha256']:
        raise ValueError('Raw node file changed')
    opener = gzip.open if entry['node_csv'].endswith('.gz') else open
    with opener(entry['node_csv'], 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    actual_ids = np.array([int(r['candidate_id']) for r in rows], dtype=np.int64)
    if not np.array_equal(actual_ids, candidate_ids):
        raise ValueError('Node row ordering differs from score candidate IDs')
    return np.array([[float(r[k]) for k in 'xyz'] for r in rows], dtype=float)


def audit(prediction_index, effective_metrics, supervision_manifest, output):
    index, metrics, supervision = map(read, [prediction_index, effective_metrics, supervision_manifest])
    if metrics['prediction_index_sha256'] != sha(prediction_index):
        raise ValueError('Metrics belong to a different prediction index')
    if metrics.get('annotation_policy') != 'effective':
        raise ValueError('This audit requires effective-policy metrics matching supervision')
    effective_path = supervision_manifest.parent / 'effective_annotations.json'
    if sha(effective_path) != metrics['inventory_sha256']:
        raise ValueError('Effective GT policy mismatch')
    effective = keyed(read(effective_path)['frames'])
    if index['gt_reads'] != 0 or index['denied_reads']:
        raise ValueError('Predictions do not have a clean image-only receipt')
    if index['checkpoint_sha256'] != metrics['model_checkpoint_sha256']:
        raise ValueError('Model binding mismatch')
    if index['manifest_sha256'] != supervision['input_manifest_sha256']:
        raise ValueError('Prediction and supervision graph manifests differ')
    if sha(index['manifest']) != index['manifest_sha256']:
        raise ValueError('Raw graph manifest changed')
    inputs = keyed(read(index['manifest'])['frames'])
    runs, evaluations, targets = keyed(index['frames']), keyed(metrics['frames']), keyed(supervision['frames'])
    if runs.keys() != evaluations.keys() or not runs.keys() <= targets.keys():
        raise ValueError('Frame scope mismatch')
    reports = []
    for key, run in runs.items():
        target, evaluation, entry = targets[key], evaluations[key], inputs[key]
        if sha(run['prediction']) != run['sha256']:
            raise ValueError('Prediction bytes changed')
        prediction = read(run['prediction'])
        for field in ('node_sha256', 'edge_sha256'):
            if not prediction[field] == target[field] == entry[field]:
                raise ValueError('Graph binding mismatch: ' + key)
        for field in ('selection', 'targets_npz'):
            if sha(target[field]) != target[field + '_sha256']:
                raise ValueError('Supervision bytes changed: ' + key)
        selection = read(target['selection'])
        score_path = Path(run.get('scores', str(Path(run['prediction']).parent / 'scores.npz')))
        score_sha = sha(score_path)
        score_precommitted = 'scores_sha256' in run
        if score_precommitted and score_sha != run['scores_sha256']:
            raise ValueError('Scores changed from prediction receipt: ' + key)
        with np.load(score_path, allow_pickle=False) as saved:
            ids = saved['candidate_ids'].astype(np.int64)
            logits = saved['selection'].reshape(-1)
            endpoints = saved['endpoints'].astype(np.int64)
            affinity, ownership = saved['affinity'].reshape(-1), saved['ownership'].reshape(-1)
        with np.load(target['targets_npz'], allow_pickle=False) as saved:
            owner = saved['node_gt_owner'].astype(np.int64)
            centers, tensors = saved['gt_centers_raw'], saved['gt_shape_tensor_raw']
            if not np.array_equal(ids, saved['candidate_ids']) or not np.array_equal(endpoints, saved['endpoints']):
                raise ValueError('Target and score node or edge ordering differ')
        if not np.array_equal(ids, selection['candidate_ids']) or len(set(ids)) != len(ids):
            raise ValueError('Selection candidate IDs differ')
        if len(logits) != len(ids) or len(affinity) != len(endpoints) or len(ownership) != len(endpoints):
            raise ValueError('Score dimensions differ')
        if not all(np.isfinite(v).all() for v in (logits, affinity, ownership)):
            raise ValueError('Nonfinite scores')
        known = [g for g in effective[key]['annotations'] if not g['is_trash'] and not g['explicit_unknown']]
        if [g['source_row'] for g in known] != selection['GT_source_rows']:
            raise ValueError('Effective GT and target row identities differ')
        if not np.allclose(centers, [g['xyz_raw'] for g in known]):
            raise ValueError('GT centers differ')
        id_to_index = {int(v): i for i, v in enumerate(ids)}
        group_reports = []
        node_group = np.full(len(ids), -1, dtype=np.int64)
        for group_index, group in enumerate(prediction['groups']):
            member = np.array([id_to_index[int(v)] for v in group['candidate_ids']], dtype=np.int64)
            if not len(member) or np.any(node_group[member] >= 0) or np.any(logits[member] <= 0):
                raise ValueError('Decoded groups conflict with positive candidate partition')
            node_group[member] = group_index
            owners = sorted(set(int(v)-1 for v in owner[member] if v > 0))
            group_reports.append(dict(pred_index=group_index, candidate_ids=[int(ids[i]) for i in member],
                confirmed_GT_indices=owners, confirmed_GT_names=[selection['GT_names'][i] for i in owners],
                mixed_confirmed_support=len(owners) > 1,
                background_members=int((owner[member] == 0).sum()), ignored_members=int((owner[member] < 0).sum())))
        points = None
        neighbor_distances = np.linalg.norm((centers[:, None] - centers[None]) * [1, 1, 4], axis=2)
        np.fill_diagonal(neighbor_distances, np.inf)
        gates = np.minimum(18., .45 * neighbor_distances.min(1)) if len(centers) else np.empty(0)
        group_centers = np.array([[g[k] for k in 'xyz'] for g in prediction['groups']], dtype=float).reshape(-1, 3)
        objects = []
        for gi, bag in enumerate(selection['bags']):
            bag = np.array(bag, dtype=np.int64)
            if not np.all(owner[bag] == gi + 1):
                raise ValueError('Bag has conflicting owner')
            live = bag[logits[bag] > 0]
            own_groups = sorted(set(int(v) for v in node_group[live] if v >= 0))
            mixed = [i for i in own_groups if group_reports[i]['mixed_confirmed_support']]
            pure = [i for i in own_groups if not group_reports[i]['mixed_confirmed_support']]
            best = int(bag[np.argmax(logits[bag])]) if len(bag) else None
            objects.append(dict(gt_index=gi, source_row=selection['GT_source_rows'][gi], name=selection['GT_names'][gi],
                bag_candidates=len(bag), positive_candidates=len(live), candidate_ids=[int(ids[i]) for i in bag],
                max_selection_logit=float(logits[best]) if best is not None else None,
                best_candidate_id=int(ids[best]) if best is not None else None,
                positive_candidate_ids=[int(ids[i]) for i in live], output_group_indices=own_groups,
                pure_group_indices=pure, mixed_group_indices=mixed, fragmented_support=len(own_groups) > 1,
                attribution_if_unmatched=attribution(len(bag), len(live), own_groups, pure, mixed)))
        failures = {}
        for mode in MODES:
            metric = evaluation['modes'][mode]
            if metric['gt_count'] != len(objects) or metric['pred_count'] != len(group_reports):
                raise ValueError('Metric counts conflict with target identities')
            row_to_index = {o['source_row']: o['gt_index'] for o in objects}
            assigned = {p['pred_index']: p for p in metric['pairs']}
            failures[mode] = []
            for missing in metric['unmatched_gt']:
                gi = row_to_index[missing['source_row']]
                object_report = objects[gi]
                if missing['node_id'] != object_report['name']:
                    raise ValueError('Metric identity and supervision identity differ')
                if points is None:
                    points = load_points(entry, ids)
                delta = group_centers - centers[gi]
                distances = np.linalg.norm(delta * [1, 1, 4], axis=1)
                rho = np.sqrt(np.maximum(0, np.einsum('ni,ij,nj->n', delta, np.linalg.inv(tensors[gi]), delta)))
                valid = {'gt_ellipsoid': rho <= 1 + 1e-7, 'fixed18': distances <= 18., 'neighbor': distances <= gates[gi]}[mode]
                nearest_node = int(np.argmin(np.linalg.norm((points - centers[gi]) * [1, 1, 4], axis=1)))
                group_details = [dict(pred_index=i, distance=float(distances[i]), ellipsoid_rho=float(rho[i]),
                    passes_criterion=bool(valid[i]), matched_to_GT=assigned.get(i, {}).get('node_id'))
                    for i in object_report['output_group_indices']]
                failure = dict(object_report, criterion=mode, center_raw=centers[gi].tolist(), neighbor_gate=float(gates[gi]),
                    supporting_group_details=group_details,
                    valid_center_group_indices=np.flatnonzero(valid).tolist(),
                    nearest_raw_candidate=dict(candidate_id=int(ids[nearest_node]), xyz_raw=points[nearest_node].tolist(),
                        distance_xy4z=float(np.linalg.norm((points[nearest_node]-centers[gi])*[1,1,4])),
                        selection_logit=float(logits[nearest_node]), support_owner=int(owner[nearest_node])),
                    bag_scores=[dict(candidate_id=int(ids[i]), selection_logit=float(logits[i]), xyz_raw=points[i].tolist())
                        for i in selection['bags'][gi]])
                # A wrong relation can be latent when unary selection removed
                # one endpoint. Record it separately, without claiming a merge
                # happened or that promoting this candidate would be sufficient.
                left, right = endpoints.T
                outward = (owner[left] == gi + 1) & (owner[right] > 0) & (owner[right] != gi + 1) & (logits[right] > 0)
                inward = (owner[right] == gi + 1) & (owner[left] > 0) & (owner[left] != gi + 1) & (logits[left] > 0)
                wrong_positive = np.flatnonzero((outward | inward) & (affinity > 0) & (ownership > 0))
                top = wrong_positive[np.argsort(-np.minimum(affinity[wrong_positive], ownership[wrong_positive]), kind='stable')[:10]]
                examples = []
                for edge_index in top:
                    a, b = map(int, endpoints[edge_index])
                    if owner[a] != gi + 1:
                        a, b = b, a
                    examples.append(dict(edge_index=int(edge_index), candidate_id=int(ids[a]),
                        candidate_selected=bool(logits[a] > 0), candidate_selection_logit=float(logits[a]),
                        other_candidate_id=int(ids[b]), other_selection_logit=float(logits[b]),
                        other_GT_name=selection['GT_names'][owner[b] - 1],
                        affinity_logit=float(affinity[edge_index]), ownership_logit=float(ownership[edge_index]),
                        combined_relation_logit=float(min(affinity[edge_index], ownership[edge_index]))))
                failure['secondary_positive_relations_to_other_GT'] = dict(count=len(wrong_positive),
                    top10_by_combined_logit=examples,
                    interpretation='Latent same-instance preference across distinct confirmed owners; not an observed merge if own endpoint was unary-removed.')
                failures[mode].append(failure)
            if len(failures[mode]) != metric['missing']:
                raise ValueError('Unmatched count mismatch')
        counts = dict(GT=len(objects), GT_with_bag=sum(o['bag_candidates'] > 0 for o in objects),
            GT_with_positive_candidate=sum(o['positive_candidates'] > 0 for o in objects),
            GT_with_output_support=sum(bool(o['output_group_indices']) for o in objects),
            GT_with_mixed_group=sum(bool(o['mixed_group_indices']) for o in objects),
            GT_with_fragmented_support=sum(o['fragmented_support'] for o in objects),
            output_groups=len(group_reports), mixed_groups=sum(g['mixed_confirmed_support'] for g in group_reports),
            selected_nodes=int((logits > 0).sum()), selected_nodes_not_emitted=int(((logits > 0) & (node_group < 0)).sum()))
        reports.append(dict(key=key, old_G2_training_overlap=target['old_G2_training_overlap'],
            prediction_sha256=run['sha256'], scores=str(score_path), scores_sha256=score_sha,
            score_hash_precommitted_in_prediction_index=score_precommitted,
            score_hash_scope='prediction receipt' if score_precommitted else 'frozen at this analysis; not precommitted during prediction',
            selection_sha256=target['selection_sha256'], targets_npz_sha256=target['targets_npz_sha256'],
            counts=counts, objects=objects, groups=group_reports, unmatched=failures))
    scopes = {'all': reports, 'old_G2_new_frames': [r for r in reports if not r['old_G2_training_overlap']]}
    summary = {scope: dict(counts={k: sum(r['counts'][k] for r in rr) for k in reports[0]['counts']},
        unmatched_by_stage={mode: dict(Counter(o['attribution_if_unmatched'] for r in rr for o in r['unmatched'][mode])) for mode in MODES})
        for scope, rr in scopes.items()}
    document = dict(schema='g2_recall_stage_failure_audit_v1', evaluation_only=True, frames=reports, summary=summary,
        prediction_index_sha256=sha(prediction_index), effective_metrics_sha256=sha(effective_metrics),
        supervision_manifest_sha256=sha(supervision_manifest), effective_annotations_sha256=sha(effective_path),
        source_sha256=sha(__file__), self_test=self_test(),
        caveats=['Support ownership comes from uniquely owned full GT ellipsoids; it is not a causal intervention.',
                 'Empty bag means no unambiguous candidate inside GT shape, not necessarily no nearby raw candidate.',
                 'A group pure among confirmed owners may include ignored or background members.',
                 'Fragmented support is secondary evidence, not automatically an extra prediction.',
                 'When pure and mixed groups both support a missed GT, center_or_assignment_error is primary and mixed support remains secondary.',
                 'Legacy scores without a prediction-time hash are frozen only at audit time.',
                 'Secondary cross-owner relation scores do not establish a causal merge when the own endpoint was never selected.',
                 'This replay may bypass the production domain gate; consult prediction scope.'],
        prediction_scope=index.get('scope'), domain_gate_applied=False if all(not read(r['prediction']).get('domain_gate_applied', True) for r in runs.values()) else 'mixed_or_unspecified')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('predictions', 'metrics', 'supervision', 'output'):
        parser.add_argument('--' + arg, type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return
    if any(getattr(args, a) is None for a in ('predictions', 'metrics', 'supervision', 'output')):
        parser.error('--predictions --metrics --supervision --output are required')
    audit(args.predictions.resolve(), args.metrics.resolve(), args.supervision.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
