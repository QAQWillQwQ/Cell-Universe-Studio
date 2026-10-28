"""Pinned predictive equations from the main Cell Lumen temporal linker.

Source: C++/scripts/hayes_tracking/temporal_evidence.py and temporal_linkage.py.
These functions are kept byte-identical to main and checked by parity tests.
They are statistical models, not calibrated biological probabilities. Callers
may provide explicitly trusted earlier links, then earlier predictions only.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import gammaln


def geometry_id(cell):
    """Keep geometry provenance separate from identities assigned by tracking."""
    return cell['geometry_source_id'] if 'geometry_source_id' in cell else cell['cell_id']


def texture_descriptor(volume, cell, neighbors, spacing, grid=21, radius=1.5):
    """Sample real XYZ texture in a physical ellipsoid coordinate cube.

    Input volume is ZYX. The symmetric shape square root normalizes shape but
    does not estimate rotation. Neighbor weights reduce overlapping signal.
    Grid and radius are numerical sampling choices, not division thresholds.
    """
    volume = np.asarray(volume, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    if volume.ndim != 3 or spacing.shape != (3,) or np.any(spacing <= 0):
        raise ValueError('Expected a 3D volume and positive XYZ spacing')
    if grid < 2 or radius <= 0:
        raise ValueError('Invalid texture sampling grid')
    S = np.diag(spacing)
    tensor = S @ np.asarray(cell['shape_matrix']) @ S
    values, vectors = np.linalg.eigh(tensor)
    if np.any(values <= 0):
        raise ValueError('Body tensor must be positive definite')
    root = (vectors * np.sqrt(values)) @ vectors.T
    axis = np.linspace(-radius, radius, grid)
    z, y, x = np.meshgrid(axis, axis, axis, indexing='ij')
    q = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    xyz = np.asarray(cell['center_xyz']) + (q @ root.T) / spacing
    own = np.exp(-.5 * np.sum(q * q, axis=1))
    other = np.zeros(len(q))
    for neighbor in neighbors:
        delta = xyz - neighbor['center_xyz']
        other += np.exp(-.5 * np.einsum(
            'ni,ij,nj->n', delta, np.linalg.inv(neighbor['shape_matrix']), delta))
    weights = own * own / np.maximum(own + other, np.finfo(float).tiny)
    weights *= np.all((xyz >= 0) & (xyz <= np.array(volume.shape[::-1]) - 1), axis=1)
    intensity = map_coordinates(volume, xyz[:, ::-1].T, order=1,
                                mode='nearest', prefilter=False)
    return intensity, weights


def texture_affinity(source, target):
    """Residual after nonnegative gain and free offset, normalized by variance.

    A constant target or reversed contrast gets unit residual, not a spurious
    perfect match. The raw gain remains available for temporal calibration.
    """
    x, wx = source
    y, wy = target
    w = np.sqrt(wx * wy)
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Texture windows have no valid shared support')
    mx, my = w @ x / total, w @ y / total
    x, y = x - mx, y - my
    vx, vy, covariance = w @ (x * x), w @ (y * y), w @ (x * y)
    correlation = max(0., float(covariance / np.sqrt(vx * vy))) if vx > 0 and vy > 0 else 0.
    return dict(normalized_residual=max(0., 1 - min(correlation, 1.) ** 2),
                gain=max(0., float(covariance / vx)) if vx > 0 else 0.,
                positive_correlation=correlation)


def appearance_features(affinity):
    return np.array([
        np.arctanh(min(affinity['positive_correlation'], 1 - np.finfo(float).eps)),
        np.log1p(affinity['gain']),
    ])


def feature_posterior(samples, prior_mean, prior_variance):
    """Independent Student t marginals from a shared NIG prior.

    One prior observation, alpha=2, beta=unlabeled variance. These are explicit
    statistical assumptions. They are shared by matched and unmatched classes.
    """
    prior_mean, prior_variance = np.asarray(prior_mean), np.asarray(prior_variance)
    X = np.asarray(samples).reshape(-1, len(prior_mean))
    n = len(X)
    mean = X.mean(0) if n else prior_mean
    kappa, alpha = 1 + n, 2 + n / 2
    beta = prior_variance + (.5 * np.sum((X - mean) ** 2, axis=0) if n else 0)
    beta += n * (mean - prior_mean) ** 2 / (2 * kappa)
    return dict(count=n, df=float(2 * alpha),
                location=((prior_mean + n * mean) / kappa).tolist(),
                scale2=(beta * (kappa + 1) / (alpha * kappa)).tolist())


def feature_log_density(x, model):
    nu = model['df']
    scale = np.asarray(model['scale2'])
    z = (x - np.asarray(model['location'])) ** 2 / scale
    return float(np.sum(gammaln((nu + 1) / 2) - gammaln(nu / 2)
                        - .5 * np.log(nu * np.pi * scale)
                        - (nu + 1) / 2 * np.log1p(z / nu)))


def calibrate_appearance(frames, edges, affinities, current):
    """Fit from past predicted links; current features supply unlabeled scale.

    Both classes are identical before any past links are available. No labels
    from later frames or GT should enter this call. Earlier tracking mistakes
    can bias these distributions; conditional feature independence is assumed.
    """
    positive, negative = [], []
    for old, new in zip(frames[:-1], frames[1:]):
        affinity = affinities[new['frame']]
        parents = {c['cell_id']: geometry_id(c) for c in old['cells']}
        children = {c['cell_id']: geometry_id(c) for c in new['cells']}
        selected = {(parents[e['from_cell_id']], children[e['to_cell_id']])
                    for e in edges if e['to_frame'] == new['frame']}
        for i, parent in enumerate(affinity['parents']):
            for j, child in enumerate(affinity['children']):
                group = positive if (parent, child) in selected else negative
                group.append(appearance_features(affinity['values'][i][j]))
    pool = np.asarray(positive + negative + [appearance_features(a)
                      for row in current['values'] for a in row])
    mu, variance = pool.mean(0), np.maximum(pool.var(0), np.finfo(float).eps)
    return dict(matched=feature_posterior(positive, mu, variance),
                unmatched=feature_posterior(negative, mu, variance))


def appearance_cost(affinity, model):
    x = appearance_features(affinity)
    return -feature_log_density(x, model['matched']) + feature_log_density(x, model['unmatched'])


def motion_posterior(frames, edges, S):
    """NIW posterior predictive motion using earlier continuations only.

    Zero prior drift, kappa=1 and nu=d+2. Prior covariance is mean first-frame
    physical body covariance plus two voxel quantization covariances. This
    broad prior uses body size; it is not a known biological movement law.
    """
    velocities = []
    for old, new in zip(frames[:-1], frames[1:]):
        parents = {c['cell_id']: c for c in old['cells']}
        children = {c['cell_id']: c for c in new['cells']}
        for edge in edges:
            if edge['to_frame'] == new['frame'] and edge['kind'] == 'continuation':
                velocities.append(S @ (np.asarray(children[edge['to_cell_id']]['center_xyz'])
                                       - parents[edge['from_cell_id']]['center_xyz']))
    prior = np.mean([S @ np.asarray(c['shape_matrix']) @ S / 5
                     for c in frames[0]['cells']], axis=0) + 2 * S @ S / 12
    X = np.asarray(velocities).reshape(-1, 3)
    n = len(X)
    mean = X.mean(0) if n else np.zeros(3)
    kappa, nu = 1 + n, 5 + n
    scatter = (X - mean).T @ (X - mean)
    psi = prior + scatter + n / kappa * np.outer(mean, mean)
    df = nu - 3 + 1
    scale = (kappa + 1) / (kappa * df) * psi
    return dict(count=n, location=(n * mean / kappa).tolist(), df=float(df),
                scale=scale.tolist(), prior_covariance=prior.tolist())


def motion_cost(delta, model):
    """Negative predictive log density of displacement minus predicted drift."""
    delta = np.asarray(delta)
    d, df, covariance = len(delta), model['df'], np.asarray(model['scale'])
    sign, determinant = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError('Motion covariance must be positive definite')
    squared_distance = float(delta @ np.linalg.solve(covariance, delta))
    return float(gammaln(df / 2) - gammaln((df + d) / 2)
                 + .5 * (d * np.log(df * np.pi) + determinant)
                 + (df + d) / 2 * np.log1p(squared_distance / df))


def body_covariance(cell, spacing_matrix):
    return spacing_matrix @ np.asarray(cell['shape_matrix']) @ spacing_matrix / 5


def event_parameters(frames, edges, spacing_matrix):
    counts = np.ones(3)
    births, exposure, spread = 1.0, 1, []
    for old, new in zip(frames[:-1], frames[1:]):
        parents = {c['cell_id']: c for c in old['cells']}
        children = {c['cell_id']: c for c in new['cells']}
        outgoing = {p: [] for p in parents}
        incoming = set()
        for edge in edges:
            if edge['to_frame'] == new['frame']:
                if edge['from_frame'] != old['frame']:
                    raise ValueError('Expected consecutive frame edges')
                outgoing[edge['from_cell_id']].append(edge['to_cell_id'])
                incoming.add(edge['to_cell_id'])
        births += len(set(children) - incoming)
        exposure += 1
        for pid, kids in outgoing.items():
            if len(kids) > 2:
                raise ValueError('More than two daughters for one parent')
            counts[len(kids)] += 1
            if len(kids) == 2:
                delta = (
                    spacing_matrix
                    @ (
                        np.asarray(children[kids[0]]['center_xyz'])
                        - children[kids[1]]['center_xyz']
                    )
                    / 2
                )
                spread.append(
                    float(
                        delta
                        @ np.linalg.solve(
                            body_covariance(parents[pid], spacing_matrix), delta
                        )
                    )
                    / 3
                )
    return dict(
        event_probabilities=(counts / counts.sum()).tolist(),
        birth_rate=births / exposure,
        division_scale=float(np.mean(spread)) if spread else 1.0,
        previous_divisions=len(spread),
    )


def gaussian_cost(delta, covariance):
    sign, determinant = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError('Daughter covariance must be positive definite')
    return 0.5 * (
        float(delta @ np.linalg.solve(covariance, delta))
        + determinant
        + 3 * np.log(2 * np.pi)
    )

