"""Experimental pixel evidence for a body on fixed predicted geometry.

Compare two explanations of exactly the same raw 3D voxels: a shared background
and neighboring bodies, with or without the target body. Fit nonnegative body
amplitudes on alternating spatial blocks; report squared errors on held out
blocks. Geometry is NOT held out: it was already fitted using this image.

This diagnostic neither classifies abnormal objects nor deletes observations
or lineage links. Positive gain does not establish biological identity. A
nonpositive gain is evidence against these particular body templates, not proof
that a biological cell is absent. No stable preset enables automatic rejection.
"""
import numpy as np
from scipy.optimize import nnls


def body_columns(xyz, cell):
    """Compact quadratic body and Gaussian peak, in raw XYZ coordinates.

    The peak uses exp(-2*rho_squared), truncated at rho=2. These common shape
    assumptions are explicit; neither template models arbitrary cell texture.
    """
    delta = xyz - cell['center_xyz']
    rho2 = np.einsum('ij,ij->i', delta,
                     np.linalg.solve(cell['shape_matrix'], delta.T).T)
    return np.column_stack((np.maximum(1-rho2, 0),
                            np.exp(-2*rho2)*(rho2 <= 4)))


def fit_components(background, positive, y):
    """Least squares with unrestricted background, nonnegative body weights."""
    basis, singular, _ = np.linalg.svd(background, full_matrices=False)
    rank = np.sum(singular > np.finfo(float).eps*max(background.shape)*singular[0])
    q = basis[:, :rank]
    ry = y-q@(q.T@y)
    if positive.shape[1]:
        rx = positive-q@(q.T@positive)
        norms = np.linalg.norm(rx, axis=0)
        valid = norms > np.finfo(float).eps*max(len(y), 1)
        weights = np.zeros(positive.shape[1])
        if valid.any():
            weights[valid] = nnls(rx[:, valid]/norms[valid], ry,
                                  maxiter=10000)[0]/norms[valid]
    else:
        weights = np.empty(0)
    offset = np.linalg.lstsq(background, y-positive@weights, rcond=None)[0]
    return offset, weights


def _validate_cell(cell):
    center, shape = np.asarray(cell['center_xyz']), np.asarray(cell['shape_matrix'])
    if (center.shape != (3,) or shape.shape != (3, 3)
            or not np.all(np.isfinite(center)) or not np.all(np.isfinite(shape))
            or not np.allclose(shape, shape.T) or np.linalg.eigvalsh(shape).min() <= 0):
        raise ValueError('Body presence needs finite centers and positive definite shape matrices')


def score_body_presence(image, cell, others, spacing, extent, *, background_model='affine'):
    """Return body benefit; spacing is physical XYZ, image is raw ZYX.

    ROI extent is supplied by the caller's existing configuration. Both models
    share its voxels, background, and all neighboring templates whose
    support intersects the ROI. Block side length is twice the coarsest voxel
    spacing, a correlation-scale assumption rather than a learned probability.
    The default affine model is unchanged. The optional complete quadratic
    background can explain curved halos, but can also absorb genuine cell
    signal. Neither option is a universally valid fluorescence model.
    """
    if background_model not in ('affine', 'quadratic'):
        raise ValueError('Background model must be affine or quadratic')
    image, spacing = np.asarray(image), np.asarray(spacing)
    if (image.ndim != 3 or min(image.shape) == 0 or spacing.shape != (3,)
            or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0)
            or not np.isfinite(extent) or extent <= 0):
        raise ValueError('Expected a nonempty ZYX image, positive XYZ spacing and ROI extent')
    others = list(others)
    for body in [cell, *others]:
        _validate_cell(body)
    if any(other['cell_id'] == cell['cell_id'] for other in others):
        raise ValueError('Target must not also appear among neighboring bodies')
    center = np.asarray(cell['center_xyz'])
    radius = np.sqrt(np.diag(cell['shape_matrix']))*extent
    lo = np.maximum(0, np.floor(center-radius).astype(int))
    hi = np.minimum(image.shape[::-1], np.ceil(center+radius).astype(int)+1)
    if np.any(hi <= lo):
        return dict(status='outside_image')
    z, y, x = np.mgrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    target = image[z, y, x].ravel().astype(float)
    if not np.all(np.isfinite(target)):
        raise ValueError('Nonfinite raw image samples in body ROI')
    blocks = np.floor(xyz*spacing/(2*max(spacing))).astype(int)
    _, indices, counts = np.unique(blocks, axis=0, return_inverse=True, return_counts=True)
    parity = blocks.sum(axis=1) % 2
    if len(counts) < 2 or len(np.unique(parity)) < 2:
        return dict(status='insufficient_blocks')
    sd, mean = float(target.std()), float(target.mean())
    if sd <= np.finfo(float).eps:
        return dict(status='flat_image', cv_gain=0., normalized_gain=0.)
    target = (target-mean)/sd
    coordinates = (xyz-center)/np.maximum(radius, 1.)
    if background_model == 'affine':
        background = np.column_stack((np.ones(len(xyz)), coordinates))
    else:
        bx, by, bz = coordinates.T
        background = np.column_stack((np.ones(len(xyz)), bx, by, bz,
                                      bx*bx, bx*by, bx*bz, by*by, by*bz, bz*bz))
    neighbors, neighbor_ids = [], []
    for other in others:
        width = 2*np.sqrt(np.diag(other['shape_matrix']))
        if (np.any(np.asarray(other['center_xyz'])+width < lo)
                or np.any(np.asarray(other['center_xyz'])-width > hi)):
            continue
        col = body_columns(xyz, other)
        if np.any(col):
            neighbors.extend(col.T)
            neighbor_ids.append(other['cell_id'])
    null = np.column_stack(neighbors) if neighbors else np.empty((len(xyz), 0))
    full = np.column_stack((null, body_columns(xyz, cell)))
    errors, parameters = [], []
    for design in (null, full):
        residual, fitted = np.zeros(len(target)), []
        for fold in (0, 1):
            test = parity == fold
            off, coef = fit_components(background[~test], design[~test], target[~test])
            residual[test] = (target[test]-background[test]@off-design[test]@coef)**2
            fitted.append(dict(background=off.tolist(), body_weights=coef.tolist()))
        errors.append(residual)
        parameters.append(fitted)
    gain = errors[0]-errors[1]
    block_gain = np.bincount(indices, weights=gain)/counts
    return dict(status='scored', roi_lo=lo.tolist(), roi_hi=hi.tolist(),
                voxels=len(xyz), blocks=len(counts), neighbors=neighbor_ids,
                cv_gain=float(gain.mean()*sd**2), normalized_gain=float(gain.mean()),
                null_mse=float(errors[0].mean()*sd**2), body_mse=float(errors[1].mean()*sd**2),
                block_gain_mean=float(block_gain.mean()),
                block_gain_se=float(block_gain.std(ddof=1)/np.sqrt(len(counts))),
                fitted=parameters)
