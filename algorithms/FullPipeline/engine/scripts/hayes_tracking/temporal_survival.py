"""Unsupervised persistence evidence for provisional detection paths.

Two geometric survival components have uniform Beta priors; mixture weights
have a uniform Dirichlet prior. Terminal paths are right censored. A component
with greater survival probability is called persistent, not a verified cell.
No GT, minimum path length, cell count, or biological acceptance rule is used.
Short true paths and persistent debris violate the intended interpretation.
This module is experimental and is not enabled by a stable preset.
"""

import numpy as np
from scipy.special import digamma, logsumexp


def fit_path_survival(paths, end_frame, *, tolerance=1e-10, max_iterations=10000):
    """Return approximate persistence probabilities, not selected cell outputs.

    ``paths`` maps an identity to observed consecutive frame numbers. Birth
    times are conditioned on, so no probability of existence before the first
    observation is inferred. An end before the observation window ends counts
    as a disappearance. Missing associations can therefore corrupt this model.
    Label symmetry and variational overconfidence remain limitations.
    """
    if not paths:
        raise ValueError('At least one path is required')
    if not isinstance(end_frame, (int, np.integer)):
        raise ValueError('end_frame must be an integer')
    if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError('Invalid numerical convergence settings')
    keys = sorted(paths)
    checked = {}
    for key in keys:
        values = list(paths[key])
        if not values or any(not isinstance(x, (int, np.integer)) for x in values):
            raise ValueError('Paths require integer frame observations')
        if values[-1] > end_frame or values != list(range(values[0], values[-1] + 1)):
            raise ValueError('Paths must be consecutive and end within the window')
        checked[key] = [int(x) for x in values]
    success = np.array([len(checked[k]) - 1 for k in keys], dtype=float)
    ended = np.array([checked[k][-1] < end_frame for k in keys], dtype=float)
    responsibilities = np.column_stack([1 / (2 + success), 1 - 1 / (2 + success)])
    for iteration in range(max_iterations):
        alpha = 1 + responsibilities.T @ success
        beta = 1 + responsibilities.T @ ended
        mixing = 1 + responsibilities.sum(axis=0)
        logp = (digamma(mixing) - digamma(mixing.sum()))[None, :]
        logp = logp + success[:, None] * (digamma(alpha) - digamma(alpha + beta))[None, :]
        logp = logp + ended[:, None] * (digamma(beta) - digamma(alpha + beta))[None, :]
        updated = np.exp(logp - logsumexp(logp, axis=1)[:, None])
        delta = float(np.max(np.abs(updated - responsibilities)))
        responsibilities = updated
        if delta < tolerance:
            break
    else:
        raise RuntimeError('Survival mixture did not converge')
    alpha = 1 + responsibilities.T @ success
    beta = 1 + responsibilities.T @ ended
    mixing = 1 + responsibilities.sum(axis=0)
    means = alpha / (alpha + beta)
    persistent = int(np.argmax(means))
    return dict(
        iterations=iteration + 1,
        delta=delta,
        components=dict(
            beta_a=alpha.tolist(), beta_b=beta.tolist(),
            survival_mean=means.tolist(), mixture_mean=(mixing / mixing.sum()).tolist(),
            persistent_component=persistent,
        ),
        paths=[dict(
            path=k, frames=checked[k], continuation_count=int(success[i]),
            observed_end=bool(ended[i]), right_censored=not bool(ended[i]),
            persistent_probability=float(responsibilities[i, persistent]),
        ) for i, k in enumerate(keys)],
    )
