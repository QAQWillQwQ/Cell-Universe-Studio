"""True 3D contact of two solid ellipsoids, in any shared affine coordinates.

This utility does not change the historical center-containment assignment rule.
It evaluates the Perram--Wertheim contact function. Its maximum is below one
for intersecting interiors, one for tangency and above one for disjoint bodies.
No brightness, cell size, biological distance or GT threshold is involved.

The reported bounds use concavity and a floating-point roundoff allowance;
they are numerical bounds, not a formal interval-arithmetic certificate.
"""
import numpy as np


def _geometry(body):
    center = np.asarray(body['center_xyz'], dtype=float)
    matrix = np.asarray(body['shape_matrix'], dtype=float)
    if center.shape != (3,) or matrix.shape != (3, 3):
        raise ValueError('Expected a 3D center and 3 by 3 shape matrix')
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(matrix)):
        raise ValueError('Ellipsoid geometry must be finite')
    scale = float(np.max(np.abs(matrix)))
    if scale == 0 or np.max(np.abs(matrix - matrix.T)) > 128 * np.finfo(float).eps * scale:
        raise ValueError('Shape matrix must be symmetric')
    matrix = (matrix + matrix.T) * .5
    try:
        factor = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Shape matrix must be positive definite') from exc
    return center, matrix, factor


def ellipsoid_contact(left, right, *, rtol=1e-10, max_iterations=100):
    """Return an affine-invariant contact value and a separating-plane witness.

    Shape matrices Q describe (x-c)' inv(Q) (x-c) <= 1. The plane normal points
    from left to right. If ``projection_gap`` is positive, all left points lie
    below ``left_support`` and all right points above ``right_support`` along
    this normal; their midpoint plane separates the complete ellipsoids.

    For overlapping bodies this normal is only a candidate separation direction,
    not a valid separating plane. Coincident centers have no unique direction.
    A value straddling one within numerical error is explicitly labelled rather
    than silently claimed to prove either overlap or separation.
    """
    if not np.isfinite(rtol) or rtol < 64 * np.finfo(float).eps:
        raise ValueError('rtol must be finite and at least 64 machine epsilons')
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError('max_iterations must be a positive integer')
    ca, A, L = _geometry(left)
    cb, B, _ = _geometry(right)
    delta = cb - ca
    if np.all(delta == 0):
        return dict(contact_value=0., lower_bound=0., upper_bound=0.,
                    relation='intersecting', **{'lambda': .5}, iterations=0,
                    tolerance=0., normal_xyz=None, plane_offset=None,
                    projection_gap=None, left_support=None, right_support=None)

    # Whitening exposes a sum of strictly concave scalar terms:
    # f(t) = sum z_i^2 t(1-t)/(1+t(e_i-1)),
    # f''(t) = -2 sum z_i^2 e_i/(1+t(e_i-1))^3 <= 0.
    # This permits a bounded derivative search without sampling surface meshes.
    whitened = np.linalg.solve(L, B)
    whitened = np.linalg.solve(L, whitened.T).T
    eig, vectors = np.linalg.eigh((whitened + whitened.T) * .5)
    if not np.all(np.isfinite(eig)) or eig.min() <= 0:
        raise ValueError('Ill-conditioned shape matrices in contact calculation')
    z2 = (vectors.T @ np.linalg.solve(L, delta)) ** 2

    def evaluate(t):
        k = eig - 1.
        den = (1. - t) + t * eig
        value = float(np.sum(z2 * t * (1. - t) / den))
        derivative = float(np.sum(z2 * (1. - 2. * t - k * t * t) / den ** 2))
        return value, derivative

    lo, hi = 0., 1.
    flo, glo = evaluate(lo)
    fhi, ghi = evaluate(hi)
    best, best_t = 0., .5
    for iteration in range(1, max_iterations + 1):
        middle = (lo + hi) * .5
        value, derivative = evaluate(middle)
        if value > best:
            best, best_t = value, middle
        if derivative >= 0:
            lo, flo, glo = middle, value, derivative
        else:
            hi, fhi, ghi = middle, value, derivative
        # The two tangent lines bound a concave function from above.
        crossing = (fhi - flo + glo * lo - ghi * hi) / (glo - ghi)
        crossing = float(np.clip(crossing, lo, hi))
        upper = max(best, min(flo + glo * (crossing - lo), fhi + ghi * (crossing - hi)))
        tolerance = max(rtol, 128 * np.finfo(float).eps) * max(1., abs(upper))
        if upper - best <= tolerance:
            break
    else:
        raise RuntimeError('Ellipsoid contact search did not reach numerical tolerance')

    lower = max(0., best - tolerance)
    upper += tolerance
    if upper < 1.:
        relation = 'intersecting'
    elif lower > 1.:
        relation = 'separated'
    else:
        relation = 'contact_within_numerical_tolerance'
    normal = np.linalg.solve((1. - best_t) * A + best_t * B, delta)
    normal /= np.linalg.norm(normal)
    left_support = float(normal @ ca + np.sqrt(normal @ A @ normal))
    right_support = float(normal @ cb - np.sqrt(normal @ B @ normal))
    return dict(contact_value=best, lower_bound=lower, upper_bound=upper,
                relation=relation, **{'lambda': best_t}, iterations=iteration,
                tolerance=tolerance, normal_xyz=normal.tolist(),
                plane_offset=(left_support + right_support) * .5,
                projection_gap=right_support - left_support,
                left_support=left_support, right_support=right_support)


def body_intersection(left, right):
    """True only when intersecting interiors are resolved beyond numerical error."""
    return ellipsoid_contact(left, right)['relation'] == 'intersecting'
