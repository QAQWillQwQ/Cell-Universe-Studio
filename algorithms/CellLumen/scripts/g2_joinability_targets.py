"""Experimental relation supervision; not connected to a trainer or decoder.

Column 0 preserves G2's known-identity affinity supervision. Column 1 learns
whether an edge may join two candidates into one real cell. Verified background
is never a cell, so background-background edges are negative in column 1.
Unknown, overlapping and uncertain boundary candidates must already have owner
-1. This function does not infer background or resolve annotation uncertainty.

Build weights ONCE on the complete frame graph, then slice them for streaming.
Each present binary class has equal total weight; each unordered owner pair in
that class has equal weight, divided across its edge rows. The two head losses
are averaged by the caller, as in the existing BCE objective.

For balancing only, all background nodes share token 0: (0,0) is one negative
bucket and (0,k) is one negative bucket for each known identity k. This bounds
the influence of numerous background edges without claiming they are the same
object. There is no background identity to merge, no per-frame threshold, and
no graph or output modification. This simple weighting is an experimental
control, not evidence that background errors or fragmentation are solved.
"""
from __future__ import annotations

import numpy as np


def _integers(values, name):
    array = np.asarray(values)
    # Support natural empty lists as well as explicitly typed empty arrays.
    if array.size == 0 and array.dtype.kind == "f":
        return array.astype(np.int64)
    if array.dtype.kind not in "iu":
        raise ValueError(name + " must contain integers, not booleans or floats")
    if array.dtype.kind == "u" and array.size and array.max() > np.iinfo(np.int64).max:
        raise ValueError(name + " exceeds the supported integer range")
    return array.astype(np.int64, copy=False)


def build_joinability_targets(owner, endpoints, *, complete_gt):
    """Return globally balanced relation labels and weights, both [E,2].

    owner: one-dimensional integers; -1 ignored, 0 verified background,
        positive numbers are confirmed GT identities (need not be consecutive).
    endpoints: integer [E,2] node row indices, in the exact feature edge order.
        Input order, endpoint orientation and repeated rows are preserved.
    complete_gt: explicitly required bool. Only True permits supervision on
        owner-0 edges; False leaves them ignored even if zeros are supplied.

    labels are int8: -1 ignored, 0 cannot join, 1 same known cell. Weights are
    float32, zero on ignored rows. For each nonempty head their mathematical
    sum is 1. Head 0 weights include the existing trainer's average over present
    classes, unlike the legacy builder's optional per-class metadata weights.
    No inputs are mutated; no GT-dependent inference or decoding occurs here.
    """
    if not isinstance(complete_gt, (bool, np.bool_)):
        raise ValueError("complete_gt must be explicitly True or False")
    identities = _integers(owner, "owner")
    edges = _integers(endpoints, "endpoints")
    if identities.ndim != 1 or (identities < -1).any():
        raise ValueError("owner must be one-dimensional with values >= -1")
    if edges.shape == (0,):
        edges = edges.reshape(0, 2)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("endpoints must have shape [E,2]")
    if edges.size and (edges.min() < 0 or edges.max() >= len(identities)):
        raise ValueError("Endpoint references an invalid node row")

    left, right = identities[edges[:, 0]], identities[edges[:, 1]]
    known = (left > 0) & (right > 0)
    labels = np.full((len(edges), 2), -1, np.int8)
    labels[known, :] = (left[known] == right[known])[:, None]
    if complete_gt:
        background_edge = (left >= 0) & (right >= 0) & ((left == 0) | (right == 0))
        labels[background_edge, 1] = 0

    weights = np.zeros((len(edges), 2), np.float32)
    for column in range(2):
        present = sum(bool((labels[:, column] == value).any()) for value in (0, 1))
        for value in (0, 1):
            indices = np.flatnonzero(labels[:, column] == value)
            if not len(indices):
                continue
            pairs = np.sort(np.column_stack([left[indices], right[indices]]), axis=1)
            _, inverse, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
            weights[indices, column] = 1. / (present * len(counts) * counts[inverse])
    return labels, weights
