#!/usr/bin/env python3
"""Score a completed lineage JSON against a Studio GT CSV after inference.

Example: python evaluate_joint_lineage.py --prediction lineage.json --gt reviewed.csv
    --output evaluation.json

The primary spatial gate matches centers inside annotated ellipsoids. Other
views distinguish physical presence, sparse artifact annotations and biological
links. No file or position-specific choice affects inference.
"""
import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import qmc

import evaluate_hayes_demo as evaluator
from hayes_tracking.ellipsoid_contact import ellipsoid_contact


def _labels(record):
    labels = record.get('cellLabels') or []
    if isinstance(labels, str):
        labels = json.loads(labels)
    return {str(v).casefold() for v in labels}


def _is_abnormal(record):
    return ('abnormal spheroid' in _labels(record)
            or 'abnormal' in str(record.get('objectCategory', '')).casefold())


def _sphere_samples():
    points = qmc.Sobol(d=3, scramble=True, seed=119).random_base2(12)
    angle = 2*np.pi*points[:, 0]
    height = 2*points[:, 1]-1
    radial = np.sqrt(1-height*height)
    return np.c_[radial*np.cos(angle), radial*np.sin(angle), height] * np.cbrt(points[:, 2])[:, None]


def _iou(first, second, samples):
    va, vb = (np.sqrt(np.linalg.det(row['tensor'])) for row in (first, second))
    if va > vb:
        first, second, va, vb = second, first, vb, va
    points = samples @ np.linalg.cholesky(first['tensor']).T + (first['center']-second['center'])
    rho = np.einsum('ij,jk,ik->i', points, np.linalg.inv(second['tensor']), points)
    intersection = va * np.mean(rho <= 1.)
    return float(intersection / (va+vb-intersection))


def _contacts(records):
    by_frame = defaultdict(list)
    for key, row in records.items():
        by_frame[key[0]].append((key[1], row))
    intersections, near_contact = [], []
    for frame, rows in by_frame.items():
        for (a, left), (b, right) in combinations(rows, 2):
            delta = np.abs(left['center']-right['center'])
            if np.any(delta > np.sqrt(left['tensor'].diagonal()) + np.sqrt(right['tensor'].diagonal())):
                continue
            geometry = [dict(center_xyz=r['center'], shape_matrix=r['tensor']) for r in (left, right)]
            result = ellipsoid_contact(*geometry)
            pair = dict(frame=frame, left=a, right=b, contact_value=result['contact_value'])
            if result['relation'] == 'intersecting':
                intersections.append(pair)
            elif result['relation'] == 'contact_within_numerical_tolerance':
                near_contact.append(pair)
    return dict(intersection_count=len(intersections), intersections=intersections, near_contact=near_contact)


def _summary(result):
    return {gate: dict(centers=entry['totals'], edges=entry['lineage']['all_edges'],
                       divisions={k: entry['lineage']['divisions'][k] for k in ('tp','fp','fn')},
                       unscorable_edges=len(entry['lineage']['unscorable_edges']))
            for gate, entry in result.items()}


def _missing_grade(gt_edges):
    outgoing = defaultdict(list)
    for source, target, kind in gt_edges:
        outgoing[source].append((target, kind))
    return [dict(parent=evaluator.point_dict(p), only_daughter=evaluator.point_dict(v[0][0]))
            for p, v in sorted(outgoing.items()) if len(v) == 1 and v[0][1] == 'division']


def _category_coverage(all_rows, explicit, unknown_ids, flagged, gt_edges):
    mapping = {
        (pair['gt']['frame'], pair['gt']['cell_id']): (pair['prediction']['frame'], pair['prediction']['cell_id'])
        for fr in all_rows['gt_ellipsoid']['frames'] for pair in fr['pairs']
    }
    mitotic = {k[1] for p, daughters in evaluator.division_events(gt_edges) for k in (p, *daughters)} - unknown_ids
    never_tagged = {p: g for g, p in mapping.items() if g[1] not in unknown_ids}
    return dict(explicit_abnormal_rows=len(explicit), flagged_prediction_rows=len(flagged),
                explicit_abnormal_center_matches=sum(key in mapping for key in explicit),
                explicit_abnormal_tag_hits=sum(mapping.get(key) in flagged for key in explicit),
                never_tagged_identity_center_matches=len(never_tagged),
                proposed_tags_on_never_tagged_identity=[
                    dict(prediction=evaluator.point_dict(p), gt=evaluator.point_dict(g))
                    for p, g in sorted(never_tagged.items()) if p in flagged],
                mitosis_identity_center_matches=sum(g[1] in mitotic for g in mapping),
                proposed_tags_on_mitosis_identity=sum(g[1] in mitotic and p in flagged for g,p in mapping.items()))


def evaluate(prediction_path, gt_path):
    prediction_path, gt_path = Path(prediction_path), Path(gt_path)
    prediction_sha = evaluator.sha256(prediction_path)
    payload, frames, predictions, edges = evaluator.read_predictions(prediction_path)
    spacing = np.asarray(payload['coordinate_system'].get('spacing_xyz'), dtype=float)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError('Predictions must record positive finite XYZ spacing')
    # Express distance gates in equivalent lateral voxels while preserving XYZ anisotropy.
    spacing = spacing / np.mean(spacing[:2])
    reference_sha = evaluator.sha256(gt_path)
    gt, trash = evaluator.read_gt(gt_path, frames)
    with gt_path.open(encoding='utf-8-sig', newline='') as stream:
        source_rows = list(csv.DictReader(stream))
    explicit = {k for k, v in gt.items() if _is_abnormal(source_rows[v['row_1based']-2])}
    for k in explicit:
        gt[k]['unknown'] = True
    unknown_ids = {k[1] for k, r in gt.items() if r['unknown']}
    flagged = {(fr['frame'], c['cell_id']) for fr in payload['frames'] for c in fr['cells'] if _is_abnormal(c)}
    gt_edges, issues = evaluator.gt_graph(gt)
    unflagged = {k: r for k, r in predictions.items() if k not in flagged}
    unflagged_edges = {edge for edge in edges if edge[0] not in flagged and edge[1] not in flagged}
    # Four views share the same immutable centers/tensors; only scoring membership changes.
    def score(bodies, refs, pred_edges):
        return evaluator.evaluate(bodies, refs, frames, pred_edges, gt_edges, spacing_xyz=spacing)

    geometry = score(predictions, gt, edges)
    normal = score(unflagged, gt, unflagged_edges)
    sensitivity = score(unflagged, {k: dict(r, unknown=k[1] in unknown_ids) for k,r in gt.items()}, unflagged_edges)
    all_rows = score(predictions, {k: dict(r, unknown=False) for k,r in gt.items()}, edges)
    samples = _sphere_samples()
    spatial = geometry['gt_ellipsoid']
    ious = []
    for fr in spatial['frames']:
        f = fr['frame']
        for pair in fr['pairs']:
            value = _iou(predictions[(f, pair['prediction']['cell_id'])],
                         gt[(f, pair['gt']['cell_id'])], samples)
            pair['estimated_shape_iou'] = value
            ious.append(value)
    if evaluator.sha256(prediction_path) != prediction_sha or evaluator.sha256(gt_path) != reference_sha:
        raise RuntimeError('Prediction or GT changed during evaluation')
    return dict(
        schema='joint_lineage_posthoc_v1',
        prediction=dict(path=str(prediction_path.resolve()), sha256=prediction_sha),
        ground_truth=dict(path=str(gt_path.resolve()), sha256=reference_sha, excluded_trash=trash),
        frames=frames, distance_spacing_over_mean_xy=spacing.tolist(),
        protocols=dict(geometry='Center and lineage checks before penalizing predicted abnormal labels, explicit GT abnormal/unknown rows excluded.',
            normal='Only predictions without an abnormal tag vs. known GT rows.',
            sensitivity='Treat all rows of GT identities ever labeled abnormal or unknown in the evaluated range as uncertain.',
            all_rows='Include every non-trash GT geometry regardless of label; useful for sparse class annotation. Unlabeled areas may contain unannotated debris.',
            shape='Estimated volumetric IoU on center-matched pairs, using 4096 fixed Sobol samples uniform in the smaller solid ellipsoid.',
            division='Binary division requires both explicit daughters under the matched parent. Edges are scored separately by identity and kind.'),
        geometry=_summary(geometry), normal=_summary(normal), sensitivity=_summary(sensitivity), all_rows=_summary(all_rows),
        matched_shape_iou=dict(median=float(np.median(ious)) if ious else None,
                               percentile10=float(np.quantile(ious,.1)) if ious else None, count=len(ious)),
        category_coverage=_category_coverage(all_rows, explicit, unknown_ids, flagged, gt_edges),
        predicted_contacts=_contacts(predictions), known_gt_contacts=_contacts({k:r for k,r in gt.items() if not r['unknown']}),
        gt_identity_issues=issues, gt_incomplete_binary_divisions=_missing_grade(gt_edges),
        gt_link_scope=evaluator.gt_identity_scope(gt, gt_edges, frames),
        spatial_frames=spatial['frames'], spatial_lineage=spatial['lineage'],
        normal_frames=normal['gt_ellipsoid']['frames'], normal_lineage=normal['gt_ellipsoid']['lineage'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction', required=True, type=Path, help='Completed raw-voxel lineage JSON')
    parser.add_argument('--gt', required=True, type=Path, help='Reviewed Studio CSV')
    parser.add_argument('--output', required=True, type=Path, help='Destination JSON report')
    args = parser.parse_args()
    if args.output.resolve() in (args.prediction.resolve(), args.gt.resolve()):
        parser.error('Output must be separate from prediction and GT')
    report = evaluate(args.prediction, args.gt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, mode='w', encoding='utf-8', delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps(report['geometry']['gt_ellipsoid'], indent=2))


if __name__ == '__main__':
    main()
