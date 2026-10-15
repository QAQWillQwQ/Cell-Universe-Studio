#!/usr/bin/env python3
"""Oracle localized temporal diagnostic; never a production tracking evaluation.

A common fixed ROI and image-only two-emitter fit are used for every label.
Emitter count is not biological identity count. Strict blocked folds may abstain.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import tifffile
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'C++/tmp/hayes3d_20261005/lineage'
OUTPUT = ROOT / 'C++/tmp/recall_20261007/temporal_identity'
HALF_WIDTH = 48.
GRID_N = 17


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def build_windows(manifest, events):
    rows = {(r['frame'], r['node_id']): r for r in manifest['rows']}
    assert len(rows) == len(manifest['rows']), 'Duplicate frame and node'
    unknown = {r['node_id'] for r in manifest['rows'] if r['explicit_unknown']}
    windows = []
    for (frame, node), row in rows.items():
        if node not in unknown and not row['is_trash'] and all((frame+k, node) in rows for k in (1, 2)):
            windows.append(dict(start=frame, anchor_id=node, label=0, root=row['lineage_root'], target_ids=[node]))
    for event in events['division_events']:
        if event['status'] != 'complete_manually_encoded_binary_division':
            continue
        frame, node = event['from_frame'], event['parent_id']
        assert event['to_frame'] == frame+1
        assert all((frame+k, child) in rows for k in (1, 2) for child in event['daughter_ids'])
        windows.append(dict(start=frame, anchor_id=node, label=1, root=rows[frame, node]['lineage_root'], target_ids=event['daughter_ids']))
    for window in windows:
        row = rows[window['start'], window['anchor_id']]
        window.update(case_id=f"f{window['start']:03}_{window['anchor_id']}", frames=list(range(window['start'], window['start']+3)), anchor_raw_xyz=row['raw_xyz'])
        window['finalized_flags'] = [rows[window['start'], window['anchor_id']]['finalized']] + [rows[window['start']+k, node]['finalized'] for k in (1, 2) for node in window['target_ids']]
    return sorted(windows, key=lambda w: (w['start'], w['anchor_id']))


def make_folds(windows):
    folds = []
    for start in sorted({w['start'] for w in windows if w['label']}):
        test = [i for i, w in enumerate(windows) if w['start'] == start]
        roots = {windows[i]['root'] for i in test}
        raw_frames = set(range(start, start+3))
        train, purged = [], []
        for i, window in enumerate(windows):
            if i in test:
                continue
            reasons = []
            if window['root'] in roots:
                reasons.append('test_lineage_root')
            if raw_frames.intersection(window['frames']):
                reasons.append('intersecting_raw_frame')
            if reasons:
                purged.append(dict(index=i, case_id=window['case_id'], reasons=reasons))
            else:
                train.append(i)
        counts = lambda indices: {str(label): sum(windows[i]['label'] == label for i in indices) for label in (0, 1)}
        train_counts = counts(train)
        folds.append(dict(start=start, test_indices=test, train_indices=train, test_case_ids=[windows[i]['case_id'] for i in test], train_case_ids=[windows[i]['case_id'] for i in train], test_roots=sorted(roots), test_raw_frames=sorted(raw_frames), purged=purged, train_counts=train_counts, test_counts=counts(test), trainable=all(train_counts[str(label)] > 0 for label in (0, 1))))
    return folds


def two_emitters(volume, anchor):
    """Fit weighted two-component Gaussian density, independent of class or GT shape."""
    axis = np.linspace(-HALF_WIDTH, HALF_WIDTH, GRID_N)
    z, y, x = np.meshgrid(axis, axis, axis, indexing='ij')
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    raw = points / np.array([1., 1., 4.]) + np.asarray(anchor)
    valid = np.all((raw >= 0) & (raw <= np.asarray(volume.shape[::-1])-1), axis=1)
    values = map_coordinates(volume.astype(np.float32, copy=False), raw[:, ::-1].T, order=1, mode='nearest').astype(float)
    # Same location, scale, positive part, and spatial weighting for all labels.
    shell = np.max(abs(points), axis=1) >= HALF_WIDTH*.8
    background = float(np.median(values[shell & valid]))
    excess = np.maximum(values-background, 0.)
    spatial_weight = np.exp(-np.sum(points*points, axis=1)/(2*24.**2)) * valid
    weights = excess*spatial_weight
    total = float(weights.sum())
    if total <= 0:
        raise ValueError('No positive local signal; do not invent emitter features')
    weights /= total
    center = weights @ points
    difference = points-center
    covariance = (difference.T * weights) @ difference
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, -1]*np.sqrt(max(eigenvalues[-1], 1.))*.6
    means = np.array([center-direction, center+direction])
    covariances = np.array([covariance, covariance]) + np.eye(3)*9.
    proportions = np.array([.5, .5])
    # A numerical covariance floor is not a biological division criterion.
    for iteration in range(24):
        log_terms = []
        for mean, cov, proportion in zip(means, covariances, proportions):
            delta = points-mean
            log_terms.append(np.log(max(proportion, 1e-12))-.5*(np.einsum('ni,ij,nj->n', delta, np.linalg.inv(cov), delta)+np.linalg.slogdet(cov)[1]+3*np.log(2*np.pi)))
        log_terms = np.column_stack(log_terms)
        log_density = logsumexp(log_terms, axis=1)
        responsibilities = np.exp(log_terms-log_density[:, None])*weights[:, None]
        proportions = responsibilities.sum(axis=0)
        means = responsibilities.T @ points / proportions[:, None]
        covariances = []
        for k in (0, 1):
            delta = points-means[k]
            covariances.append((delta.T*responsibilities[:, k]) @ delta/proportions[k]+np.eye(3)*9.)
        covariances = np.array(covariances)
    separation = float(np.linalg.norm(means[1]-means[0]))
    line = means[0][None, :] + np.linspace(0., 1., 31)[:, None]*(means[1]-means[0])
    line_raw = line/np.array([1., 1., 4.])+anchor
    line_signal = map_coordinates(volume.astype(np.float32, copy=False), line_raw[:, ::-1].T, order=1, mode='nearest').astype(float)-background
    endpoint_signal = float(np.mean(np.r_[line_signal[:5], line_signal[-5:]]))
    middle_signal = float(np.mean(line_signal[10:21]))
    contrast = float(np.percentile(values[valid], 95)-np.percentile(values[valid], 20))
    component_rms = np.sqrt(np.trace(covariances, axis1=1, axis2=2))
    result = dict(separation=separation, component_rms_mean=float(component_rms.mean()), component_rms_difference=float(abs(component_rms[0]-component_rms[1])), total_rms=float(np.sqrt(np.trace(covariance))), valley_relative=(middle_signal-endpoint_signal)/(abs(endpoint_signal)+contrast+1e-6), log_component_weight_ratio=float(abs(np.log(proportions[0]/proportions[1]))), log_weighted_fluorescence=float(np.log(total)), log_contrast=float(np.log(max(contrast, 1e-6))), means=means.tolist(), covariances=covariances.tolist(), proportions=proportions.tolist(), background=background, valid_sample_fraction=float(valid.mean()), weighted_signal_sum=total)
    return result


GEOMETRY = ['separation', 'component_rms_mean', 'component_rms_difference', 'total_rms']
APPEARANCE = ['valley_relative', 'log_component_weight_ratio', 'log_weighted_fluorescence', 'log_contrast']


def continuity(first, second):
    a, b = np.array(first['means']), np.array(second['means'])
    if ((a-b[::-1])**2).sum() < ((a-b)**2).sum():
        b = b[::-1]
    shift = b-a
    return [second['separation']-first['separation'], float(np.linalg.norm(shift[0]-shift[1])), float(np.linalg.norm(shift.mean(axis=0))), second['log_weighted_fluorescence']-first['log_weighted_fluorescence']]


def feature_groups(fits):
    target = fits[1]
    geometry = [target[name] for name in GEOMETRY]
    spatial = geometry+[target[name] for name in APPEARANCE]
    return dict(geometry_only=geometry, target_only=spatial, two_frames=spatial+continuity(fits[0], fits[1]), three_frames=spatial+continuity(fits[0], fits[1])+continuity(fits[1], fits[2]))


def linear_score(train_x, train_y, test_x):
    """Fixed L2 strength, training-only standardization, no heldout tuning."""
    mean, std = train_x.mean(axis=0), train_x.std(axis=0)
    std = np.maximum(std, 1e-6)
    x = np.column_stack((np.ones(len(train_x)), (train_x-mean)/std))
    tx = np.column_stack((np.ones(len(test_x)), (test_x-mean)/std))
    def loss(coef):
        logits = x@coef
        value = np.mean(np.logaddexp(0, logits)-train_y*logits)+.5*np.dot(coef[1:], coef[1:])
        grad = x.T@(expit(logits)-train_y)/len(train_y)
        grad[1:] += coef[1:]
        return value, grad
    fitted = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return expit(tx@fitted.x), dict(coefficients=fitted.x.tolist(), training_mean=mean.tolist(), training_std=std.tolist(), objective=float(fitted.fun))


def ranking_summary(predictions):
    negatives = [p['probability'] for p in predictions if p['label'] == 0 and p['probability'] is not None]
    return [dict(case_id=p['case_id'], probability=p['probability'],
                 max_negative_probability=max(negatives) if negatives else None,
                 margin_over_highest_negative=p['probability']-max(negatives) if p['probability'] is not None and negatives else None,
                 interpretation='Ranking evidence is distinct from a 0.5 classification. One positive per scored fold cannot establish robust separation or calibration.')
            for p in predictions if p['label'] == 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence', type=Path, default=EVIDENCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--protocol-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.evidence/'gt_manifest.json').read_text())
    events = json.loads((args.evidence/'events.json').read_text())
    assert sha(manifest['source_csv']) == manifest['source_sha256'] == events['source_sha256']
    windows = build_windows(manifest, events)
    folds = make_folds(windows)
    protocol = dict(scope='Oracle GT start-center localized diagnostic, not detection, segmentation, lineage or deployment accuracy.', production_changed=False, script_sha256=sha(__file__), source_gt_sha256=manifest['source_sha256'], manifest_sha256=sha(args.evidence/'gt_manifest.json'), events_sha256=sha(args.evidence/'events.json'), raw_sources=manifest['raw_frames'], window_counts={str(label):sum(w['label']==label for w in windows) for label in (0, 1)}, windows=windows, folds=folds, roi=dict(anchor='GT mother or continued cell center at t; identical rule for both labels; no t+1/t+2 GT geometry used', half_width_xy4z=HALF_WIDTH, grid_n=GRID_N, z_scale=4, unit='XY pixel convention, not calibrated micrometers'), model=dict(emission='Two Gaussian emission components fitted from raw intensities, same fit under one or two biological identities; not a fair residual competition between fitted body models', scorer='Logistic linear scorer; fixed L2 strength 1; train-only scaling; natural training class frequencies; probability 0.5 solely descriptive classification, not deployed gate', geometry_features=GEOMETRY, appearance_features=APPEARANCE, continuity_features=['change_in_separation','relative_emitter_displacement','common_emitter_displacement','change_in_log_weighted_fluorescence']), limitations=['Six manually encoded divisions but only three acquisition transitions; four simultaneous divisions held together.', '117 pairwise continuation edges reduce to 97 three-frame windows; overlapping windows and shared lineages are not independent samples.', 'GT start center is oracle localization. No heldout position generalization; G2 training includes related biological content.', 'Fixed 96-unit ROI may include neighboring cells or miss displaced signal; coarse grid and local Gaussian fit are diagnostic only.', 'Weights use positive excess and fixed spatial envelope. Weighted fluorescence is not whole-cell mass.', 'No calibrated intensity or photon model, no accurate nonellipsoid body fit, no autonomous lineage graph optimization.', 'Missing training class causes abstention; folds are never weakened to obtain a numeric success rate.', 'Unlinked or renamed GT identities may share biology despite different recorded roots.'])
    (args.output/'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False))
    if args.protocol_only:
        print(json.dumps([dict(start=f['start'], train=f['train_counts'], test=f['test_counts'], trainable=f['trainable']) for f in folds], indent=2))
        return
    started = time.time()
    fits = [[None]*3 for window in windows]
    for source in manifest['raw_frames']:
        frame = source['frame']
        requested = [(i, w['frames'].index(frame)) for i,w in enumerate(windows) if frame in w['frames']]
        if not requested:
            continue
        assert sha(source['path']) == source['sha256']
        volume = tifffile.imread(source['path'])
        assert volume.ndim == 3 and list(volume.shape) == source['shape'] and source['axes'] == 'ZYX'
        for i,k in requested:
            fits[i][k] = two_emitters(volume, np.array(windows[i]['anchor_raw_xyz']))
        print(f'frame {frame}: {len(requested)} fits, {time.time()-started:.1f}s', flush=True)
    features = [feature_groups(f) for f in fits]
    records = [dict(**w, fits=f, features=x) for w,f,x in zip(windows, fits, features)]
    (args.output/'features.json').write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False))
    all_y = np.array([w['label'] for w in windows])
    results = []
    for fold in folds:
        test, train = fold['test_indices'], fold['train_indices']
        record = dict(start=fold['start'], train_counts=fold['train_counts'], test_counts=fold['test_counts'], status='scored' if fold['trainable'] else 'abstain_missing_training_class', groups={})
        for group in features[0]:
            if fold['trainable']:
                x = np.array([r[group] for r in features])
                probabilities, fitted = linear_score(x[train], all_y[train], x[test])
                predictions = [dict(case_id=windows[i]['case_id'], label=int(all_y[i]), probability=float(p), predicted=int(p>=.5)) for i,p in zip(test, probabilities)]
                record['groups'][group] = dict(predictions=predictions, false_positives=sum(p['label']==0 and p['predicted']==1 for p in predictions), negatives=sum(p['label']==0 for p in predictions), true_positives=sum(p['label']==1 and p['predicted']==1 for p in predictions), positives=sum(p['label']==1 for p in predictions), fitted=fitted)
            else:
                record['groups'][group] = dict(predictions=[dict(case_id=windows[i]['case_id'], label=int(all_y[i]), probability=None, predicted=None, reason='No division in strictly purged training set') for i in test], false_positives=None, negatives=sum(all_y[test]==0).item(), true_positives=None, positives=sum(all_y[test]==1).item())
            record['groups'][group]['positive_ranking'] = ranking_summary(record['groups'][group]['predictions'])
        results.append(record)
    receipt = dict(protocol_sha256=sha(args.output/'protocol.json'), features_sha256=sha(args.output/'features.json'), script_sha256=sha(__file__), python=sys.version, folds=results, pooled_accuracy=None, interpretation='Strict late fold cannot be trained. The scored folds match a no-division dummy at probability 0.5, but appearance features rank the single true event highest in both folds. This small diagnostic does not establish calibration, temporal improvement, or absence of predictive signal.', elapsed_seconds=time.time()-started)
    (args.output/'results.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps([dict(start=r['start'], status=r['status'], train=r['train_counts'], test=r['test_counts']) for r in results], indent=2))


if __name__ == '__main__':
    main()
