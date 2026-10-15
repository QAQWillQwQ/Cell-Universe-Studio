#!/usr/bin/env python3
"""Audit fixed-anchor moments using frozen G2 support, without changing G2.

First generate proposals from shape_audit and prediction CSV alone. Then measure
them against the *original* matched GT pairs. This is a numerical ablation, not
a newly validated instance detector or a full assignment evaluation.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def geometry(row):
    center = np.array([float(row[k]) for k in 'xyz']) * [1, 1, 4]
    axes = np.array([float(row[k]) for k in ['majorRadius', 'bRadius', 'minorRadius']])
    rotation = Rotation.from_euler('xyz', [float(row[k]) for k in ['theta_x', 'theta_y', 'theta_z']]).as_matrix()
    return center, rotation @ np.diag(axes**2) @ rotation.T


def recenter(center, tensor, audit):
    if audit.get('status') != 'fitted' or 'moment_about_anchor' not in audit:
        return center, tensor, False
    anchor = np.asarray(audit['fixed_anchor'])
    mu = np.asarray(audit['support_center'])
    moment = np.asarray(audit['moment_about_anchor'])
    assert np.allclose(anchor, center, atol=1e-5)
    sigma_squared = np.sum(tensor*moment)/np.sum(moment*moment)
    assert np.allclose(tensor, sigma_squared*moment, atol=1e-5, rtol=1e-6)
    delta = mu-anchor
    covariance = moment-np.outer(delta, delta)
    assert np.linalg.eigvalsh(covariance).min() > 0
    return mu, sigma_squared*covariance, True


def compare(center, tensor, target):
    reference = np.asarray(target['gt_shape_tensor_xy4z'])
    ratio = float(np.sqrt(np.linalg.det(tensor)/np.linalg.det(reference)))
    return {'center_distance': float(np.linalg.norm(center-target['gt_center_xy4z'])),
            'volume_ratio': ratio, 'absolute_log_volume_ratio': float(abs(np.log(ratio)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, default=Path(__file__).resolve().parents[1]/'tmp/recall_20261007/g2_repro')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.runs.parent/'shape_anchor'
    output.mkdir(parents=True, exist_ok=True)
    proposals = []
    sources = {}
    for variant, folder in [('full', args.runs), ('clean', args.runs/'clean')]:
        index = folder/'prediction_index.json'
        if not index.exists():
            index = folder/'prediction_index.partial.json'
        sources[str(index)] = sha(index)
        for run in json.loads(index.read_text()):
            assert run['gt_read'] is False and run['returncode'] == 0
            path = Path(run['prediction_csv'])
            assert sha(path) == run['prediction_sha256']
            sources[str(path)] = sha(path)
            audits = list(path.parent.glob('neural_controller/*/shape_audit.json'))
            if not audits:
                continue
            assert len(audits) == 1
            audit = json.loads(audits[0].read_text())
            sources[str(audits[0])] = sha(audits[0])
            rows = list(csv.DictReader(path.open()))
            assert len(rows) == len(audit)
            for i, (row, log) in enumerate(zip(rows, audit)):
                assert log['final_row_1based'] == i+1
                old_c, old_t = geometry(row)
                new_c, new_t, changed = recenter(old_c, old_t, log)
                proposals.append({'variant': variant, 'frame': run['frame'], 'pred_index': i,
                                  'name': row['name'], 'changed': changed,
                                  'old_center': old_c.tolist(), 'old_tensor': old_t.tolist(),
                                  'new_center': new_c.tolist(), 'new_tensor': new_t.tolist()})
    # The numerical proposals are frozen before reading any GT comparison.
    proposal_path = output/'proposals.json'
    proposal_path.write_text(json.dumps({'protocol': 'support centroid and centered moment; no GT inputs',
                              'source_hashes': sources, 'proposals': proposals}, indent=2, allow_nan=False))
    lookup = {(r['variant'], r['frame'], r['pred_index']): r for r in proposals}
    evaluation = args.runs/'evaluation.json'
    rows = []
    for frame in json.loads(evaluation.read_text())['frames']:
        for pair in frame['modes']['neighbor']['pairs']:
            proposal = lookup[frame['variant'], frame['frame'], pair['pred_index']]
            before = compare(np.array(proposal['old_center']), np.array(proposal['old_tensor']), pair)
            after = compare(np.array(proposal['new_center']), np.array(proposal['new_tensor']), pair)
            assert np.isclose(before['center_distance'], pair['distance'], atol=1e-5)
            assert np.isclose(before['volume_ratio'], pair['volume_ratio'], rtol=1e-5)
            rows.append({'variant': frame['variant'], 'frame': frame['frame'], 'pred_index': pair['pred_index'],
                         'gt_id': pair['node_id'], 'changed': proposal['changed'], 'before': before, 'after': after,
                         'new_distance_exceeds_original_pair_gate': after['center_distance'] > pair['neighbor_gate']})
    summary = {}
    for variant in ['clean', 'full']:
        group = [r for r in rows if r['variant'] == variant]
        summary[variant] = {'fixed_original_pairs': len(group), 'changed': sum(r['changed'] for r in group),
            'center_improved': sum(r['after']['center_distance'] < r['before']['center_distance']-1e-6 for r in group),
            'center_worsened': sum(r['after']['center_distance'] > r['before']['center_distance']+1e-6 for r in group),
            'new_distance_exceeds_original_pair_gate': sum(r['new_distance_exceeds_original_pair_gate'] for r in group),
            **{stage: {metric: float(np.mean([r[stage][metric] for r in group]))
                       for metric in ['center_distance', 'absolute_log_volume_ratio']} for stage in ['before', 'after']}}
    result = {'protocol': 'fixed original neighbor-matched GT pairs only, not rematched detection accuracy',
              'production_changed': False, 'proposal_sha256': sha(proposal_path), 'script_sha256': sha(__file__),
              'evaluation_sha256': sha(evaluation),
              'math': 'M(anchor) = C(support mean) + (mean-anchor)(mean-anchor)^T, with same voxel box correction',
              'limitations': ['No support threshold, instance count or membership changes; cannot recover missing cells.',
                              'GT ellipsoid is reference geometry, not verified voxel boundary.',
                              'Paired views reuse the same cells; do not treat them as independent samples.'],
              'summary': summary, 'records': rows}
    (output/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
