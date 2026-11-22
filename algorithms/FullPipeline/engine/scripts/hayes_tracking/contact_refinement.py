"""Experimental image fitting with nonintersecting solid ellipsoid supports.

Only isotropic radii change: centers, principal-axis ratios and rotations stay
fixed. Fixed separating planes are sufficient to prevent interior overlap but
can conservatively exclude feasible fits with another plane orientation. This
is not a complete segmentation method or a remedy for absent proposals.

Each training fold fits nonnegative template amplitudes, a free image offset,
and one log radius per body. The unit-variance Gaussian log-radius prior and
effective-block MDL term are explicit modelling assumptions, not calibrated
biological probabilities. Templates and proposals may already have seen target
voxels; withholding amplitude/radius-fit targets does not validate that earlier
proposal generation independently. No GT, neural training or frame rule here.
The stable tracking defaults do not enable this experimental module.
"""
import numpy as np
from scipy.optimize import minimize, nnls
from .ellipsoid_contact import ellipsoid_contact


def support_constraints(bodies, outside=()):
    """Return (left index, right index or None, support radii, center distance).

    Every fitted pair and every fitted-versus-fixed body receives a separating
    support constraint. None denotes a fixed outside body. Normals come from
    the exact solid-ellipsoid contact calculation at the initial geometry.
    """
    # Validate lone bodies as well, even when no pair needs a constraint.
    for candidate in list(bodies) + list(outside):
        ellipsoid_contact(candidate, candidate)
    rows = []
    for i, a in enumerate(bodies):
        others = [(j, bodies[j]) for j in range(i + 1, len(bodies))]
        others.extend((None, b) for b in outside)
        for j, b in others:
            contact = ellipsoid_contact(a, b)
            if contact['normal_xyz'] is None:
                raise ValueError('Coincident centers: radius changes cannot separate them')
            A, B = np.asarray(a['shape_matrix']), np.asarray(b['shape_matrix'])
            delta = np.asarray(b['center_xyz']) - np.asarray(a['center_xyz'])
            normal = np.asarray(contact['normal_xyz'])
            ha, hb = np.sqrt(normal @ A @ normal), np.sqrt(normal @ B @ normal)
            distance = float(normal @ delta)
            if j is None and distance <= hb:
                # A point outside B has a separating normal B^-1 delta even
                # when the original two-body contact normal is unsuitable.
                normal = np.linalg.solve(B, delta)
                normal /= np.linalg.norm(normal)
                ha, hb = np.sqrt(normal @ A @ normal), np.sqrt(normal @ B @ normal)
                distance = float(normal @ delta)
            if j is None and distance <= hb:
                raise ValueError('Center inside fixed outside body: radius-only fit infeasible')
            if distance <= 0 or not np.all(np.isfinite([ha, hb, distance])):
                raise ValueError('Invalid separating support geometry')
            rows.append((i, j, float(ha), float(hb), distance))
    return rows


def margins(q, rows):
    """Dimensionless nonoverlap margins; nonnegative means feasible."""
    scales = np.exp(np.asarray(q))
    return np.asarray([1. - (ha * scales[i] + hb * (1. if j is None else scales[j])) / distance
                       for i, j, ha, hb, distance in rows])


def jacobian(q, rows):
    result = np.zeros((len(rows), len(q)))
    scales = np.exp(np.asarray(q))
    for k, (i, j, ha, hb, distance) in enumerate(rows):
        result[k, i] = -ha * scales[i] / distance
        if j is not None:
            result[k, j] = -hb * scales[j] / distance
    return result


def amplitude_fit(X, y):
    """Nonnegative template weights and an unrestricted fitted image offset."""
    xm, ym = X.mean(0), y.mean()
    coef = nnls(X - xm, y - ym, maxiter=10000)[0]
    return coef, float(ym - xm @ coef)


def fit_train(build, nuisance, y, training, blocks, bodies, outside=(), *,
              rows=None, max_iterations=100, ftol=1e-8):
    """Fit only training targets; ``build(q, mask)`` must return masked columns.

    Optional rows cache support_constraints(bodies, outside); callers must not
    reuse it after changing geometry. A failed optimum is explicitly reported
    as unconverged and must not be selected as a validated inference result.
    """
    nuisance, y = np.asarray(nuisance, float), np.asarray(y, float)
    training, blocks = np.asarray(training), np.asarray(blocks)
    nbody = len(bodies)
    if (y.ndim != 1 or nuisance.ndim != 2 or len(nuisance) != len(y)
            or training.shape != y.shape or training.dtype != np.bool_
            or blocks.ndim != 2 or len(blocks) != len(y) or not training.any()
            or nbody < 1):
        raise ValueError('Inconsistent fit arrays, empty training set or no bodies')
    if not isinstance(max_iterations, int) or max_iterations < 1 or not np.isfinite(ftol) or ftol <= 0:
        raise ValueError('Invalid numerical optimizer settings')
    xx, yy = nuisance[training], y[training]
    if not np.all(np.isfinite(xx)) or not np.all(np.isfinite(yy)):
        raise ValueError('Training observations must be finite')
    rows = support_constraints(bodies, outside) if rows is None else rows
    for i, j, ha, hb, distance in rows:
        if (not 0 <= i < nbody or (j is not None and (not 0 <= j < nbody or j == i))
                or not np.all(np.isfinite([ha, hb, distance])) or min(ha, hb, distance) <= 0):
            raise ValueError('Invalid cached support constraint')
    _, counts = np.unique(blocks[training], axis=0, return_counts=True)
    neff = float(counts.sum() ** 2 / np.sum(counts ** 2))

    def calculate(q):
        columns = np.asarray(build(q, training), float)
        if columns.shape != (training.sum(), nbody) or not np.all(np.isfinite(columns)):
            raise ValueError('Renderer must return finite columns for training rows only')
        X = np.column_stack([xx, columns])
        coef, offset = amplitude_fit(X, yy)
        error = X @ coef + offset - yy
        variance = max(float(np.mean(error ** 2)), np.finfo(float).eps)
        objective = .5 * np.log(variance) + .5 * float(q @ q) / neff
        return objective, coef, offset, variance

    feasible_scale = min([1.] + [(d - hb) / ha if j is None else d / (ha + hb)
                                for i, j, ha, hb, d in rows])
    if feasible_scale <= 0:
        raise ValueError('No positive initial radius satisfies support planes')
    # Tiny interior offset is numerical initialization, not a biological gap.
    initial = np.full(nbody, np.log(feasible_scale * (1. - 1e-10)))
    constraints = [] if not rows else [dict(type='ineq', fun=lambda q: margins(q, rows),
                                           jac=lambda q: jacobian(q, rows))]
    optimum = minimize(lambda q: calculate(q)[0], initial, method='SLSQP', constraints=constraints,
                       options=dict(maxiter=max_iterations, ftol=ftol))
    q = np.asarray(optimum.x).copy()
    before = float(np.min(margins(q, rows))) if rows else None
    converged = bool(optimum.success and np.all(np.isfinite(q))
                     and (before is None or before >= -1e-8))
    correction = 0.
    if converged and before is not None and before < 0.:
        # SLSQP can accept a tiny negative margin. Bring that numerical error
        # back to the SAME support planes before scoring or solid contact tests.
        # This is not an image-fitting operation or a biological minimum gap.
        scales = np.exp(q)
        factor = min((d - hb) / (ha * scales[i]) if j is None
                     else d / (ha * scales[i] + hb * scales[j])
                     for i, j, ha, hb, d in rows)
        correction = float(np.log(factor * (1. - 128 * np.finfo(float).eps)))
        q += correction
    final = calculate(q)
    minimum = float(np.min(margins(q, rows))) if rows else None
    converged = converged and (minimum is None or minimum >= 0.)
    return dict(log_radius=q.tolist(), weights=final[1].tolist(), offset=final[2],
                variance=final[3], train_objective=final[0], initial_objective=calculate(initial)[0],
                converged=converged, message=str(optimum.message), iterations=int(optimum.nit),
                evaluations=int(optimum.nfev), effective_training_blocks=neff,
                minimum_support_margin=minimum, initial_log_radius=initial.tolist(),
                optimizer_minimum_support_margin=before, numerical_log_radius_correction=correction,
                constraint_feasibility_tolerance=1e-8)


def score_radius_fit(build, nuisance, y, xyz, spacing, bodies, outside=()):
    """Two held-out block folds with the same targets/ROI for all body choices.

    The checkerboard has physical block width twice the largest voxel spacing
    and is defined in acquisition axes; it is not rotationally invariant to a
    regridded image. Common physical unit changes leave the fold membership
    unchanged. Effective block count and MDL remain heuristic approximations.
    """
    nuisance, y = np.asarray(nuisance, float), np.asarray(y, float)
    xyz, spacing = np.asarray(xyz, float), np.asarray(spacing, float)
    if (xyz.shape != (len(y), 3) or spacing.shape != (3,) or not np.all(np.isfinite(xyz))
            or not np.all(np.isfinite(spacing)) or np.min(spacing) <= 0
            or not np.all(np.isfinite(y)) or not np.all(np.isfinite(nuisance))):
        raise ValueError('Invalid image coordinates, spacing or observations')
    rows = support_constraints(bodies, outside)
    blocks = np.floor(xyz * spacing / (2 * max(spacing))).astype(int)
    parity = blocks.sum(1) % 2
    if len(np.unique(parity)) != 2:
        raise ValueError('Both held-out block folds must contain observations')
    folds, weights = [], []
    for p in (0, 1):
        train, test = parity == p, parity != p
        fitted = fit_train(build, nuisance, y, train, blocks, bodies, outside, rows=rows)
        columns = np.asarray(build(np.asarray(fitted['log_radius']), test), float)
        if columns.shape != (test.sum(), len(bodies)) or not np.all(np.isfinite(columns)):
            raise ValueError('Renderer must return finite validation columns')
        X = np.column_stack([nuisance[test], columns])
        error = X @ np.asarray(fitted['weights']) + fitted['offset'] - y[test]
        variance = fitted['variance']
        fitted['validation_nll'] = float(.5 * np.mean(np.log(2 * np.pi * variance) + error ** 2 / variance))
        fitted['validation_mse'] = float(np.mean(error ** 2))
        folds.append(fitted)
        _, counts = np.unique(blocks[test], axis=0, return_counts=True)
        weights.extend((.5 * counts / test.sum()).tolist())
    neff = float(1. / np.sum(np.asarray(weights) ** 2))
    cv = float(np.mean([f['validation_nll'] for f in folds]))
    penalty = float(.5 * (nuisance.shape[1] + 2 * len(bodies) + 2) * np.log(neff) / neff)
    return dict(cv_nll=cv, penalty=penalty, objective=cv + penalty, folds=folds,
                converged=all(f['converged'] for f in folds), effective_blocks=neff,
                constraint_count=len(rows),
                geometry_scope='Isotropic radii with fixed separating normals; fixed centers and outside shapes')
