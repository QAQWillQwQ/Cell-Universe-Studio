"""Experimental negative connectivity loss; no trainer or inference integration.

First replay the unchanged signed decoder on detached scores, without owners.
Then supervise bottlenecks of accepted forest paths between different trusted
GT identities in the resulting groups. Owners > 0 are trusted identities; 0
(background) and -1 (ignored, including Unknown) are never terminal identities.
They can still be intermediate vertices, and no node receives a new label.
This DOES change the ignored-edge supervision policy: an edge incident to an
ignored node can receive a negative connectivity gradient. Preserve original
ignore reasons elsewhere; this module cannot infer their biological meaning.

For each unordered identity pair, choose its STRONGEST accepted forest path:
the maximum of the path minima over its connected trusted terminal pairs.
Apply softplus(min(affinity, ownership)) to one bottleneck edge on that path,
then average over identity pairs in this one frame. Neither candidate-pair
multiplicity nor the number of distinct bottleneck edges affects pair weight.
Changes to support geometry or accepted topology can still change the chosen
witness. Frames should be averaged equally by the caller. This maximum is
relative to the actual signed accepted forest, not the raw graph's ordinary
maximum spanning tree: nonpositive barriers can veto otherwise positive paths.

Each accepted union edge is a weakest edge for every newly connected path.
The first union that connects an identity pair supplies its strongest witness.
Equal-strength witnesses choose that earliest accepted union; on its path the
union edge is the LAST accepted tied edge. Component owner histograms find it
without enumerating candidate pairs. Cost depends on distinct owner pairs
across accepted unions, which can still be quadratic in the number of owners.
The original decoder's member and barrier set costs are unchanged.

Keep original selection and positive relation losses outside this module. This
negative term cannot fix missing proposals or missing graph edges, guarantees
neither cell separation after one update nor absence of fragmentation, and is
not a validation result. Recompute the detached topology each training step;
GT never changes decoder unions, output selection, or inference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class SignedUnionReplay:
    """Node row groups and accepted edge rows in exact decoder union order."""

    groups: tuple[tuple[int, ...], ...]
    accepted_edges: tuple[int, ...]
    stats: dict[str, int]


@dataclass(frozen=True)
class ConnectivityPlan:
    """Detached, auditable one-frame supervision; weights have no gradient.

    Each pair_edge_indices entry contains its one strongest witness edge.
    pair_edge_weights are one PER pair. Consolidated edge_weights sum to
    one over the frame, or zero when no different trusted owners co-merge.
    pair_path_counts count connected unordered terminal candidate pairs, only
    for diagnostics. A pair appearing in several groups is still one bucket.
    """

    replay: SignedUnionReplay
    pairs: tuple[tuple[int, int], ...]
    pair_edge_indices: tuple[tuple[int, ...], ...]
    pair_edge_weights: tuple[tuple[float, ...], ...]
    pair_path_counts: tuple[int, ...]
    edge_indices: np.ndarray
    edge_weights: np.ndarray


def _numpy(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu()
        # All bfloat16 values are represented exactly by float32.
        if values.dtype == torch.bfloat16:
            values = values.float()
        return values.numpy()
    return np.asarray(values)


def _integers(values, name):
    array = _numpy(values)
    if array.size == 0 and array.dtype.kind == "f":
        array = array.astype(np.int64)
    if array.dtype.kind not in "iu":
        raise ValueError(name + " must contain integers, not booleans or floats")
    if array.dtype.kind == "u" and array.size and array.max() > np.iinfo(np.int64).max:
        raise ValueError(name + " exceeds the supported integer range")
    return array.astype(np.int64, copy=False)


def _graph_arrays(selection, affinity, ownership, endpoints):
    scores = [_numpy(value) for value in (selection, affinity, ownership)]
    if any(value.ndim != 1 or value.dtype.kind != "f" for value in scores):
        raise ValueError("Scores must be one-dimensional floating point arrays")
    if not all(np.isfinite(value).all() for value in scores):
        raise ValueError("Nonfinite model scores")
    selected, aff, own = scores
    edges = _integers(endpoints, "endpoints")
    if edges.shape == (0,):
        edges = edges.reshape(0, 2)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("endpoints must have shape [E,2]")
    if aff.shape != (len(edges),) or own.shape != aff.shape:
        raise ValueError("Score dimensions differ from candidates or edges")
    if edges.size and (edges.min() < 0 or edges.max() >= len(selected)):
        raise ValueError("Endpoint references an invalid node row")
    return selected, np.minimum(aff, own), edges


def _replay(selected, relation, edges):
    # Intentionally mirrors full_fg_groups in the frozen G2 runtime. No owner
    # array or training metadata is available in this function.
    active = selected > 0
    parent = np.arange(len(active))
    members = {int(i): {int(i)} for i in np.flatnonzero(active)}
    barriers = {i: set() for i in members}
    pair_active = active[edges[:, 0]] & active[edges[:, 1]]
    negative = np.flatnonzero(pair_active & (relation <= 0))
    positive = np.flatnonzero(pair_active & (relation > 0))
    for index in negative:
        i, j = map(int, edges[index])
        barriers[i].add(j)
        barriers[j].add(i)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    accepted = []
    veto = 0
    for index in positive[np.argsort(-relation[positive], kind="stable")]:
        i, j = map(int, edges[index])
        a, b = root(i), root(j)
        if a == b:
            continue
        if barriers[a] & members[b] or barriers[b] & members[a]:
            veto += 1
            continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        parent[b] = a
        members[a] |= members.pop(b)
        barriers[a] = (barriers[a] | barriers.pop(b)) - members[a]
        accepted.append(int(index))
    groups = tuple(sorted((tuple(sorted(g)) for g in members.values()), key=lambda g: g[0]))
    stats = dict(retained_candidates=int(active.sum()), positive_edges=len(positive),
                 negative_edges=len(negative), vetoed_unions=veto)
    return SignedUnionReplay(groups, tuple(accepted), stats)


def replay_signed_union(selection, affinity, ownership, endpoints):
    """GT-free signed replay, including zero barriers and stable score ties.

    Inputs may be NumPy arrays or tensors, and are never modified. Tensor
    scores are detached before any topology decision. Inactive vertices and
    their incident edges do not take part, exactly as in the existing decoder.
    """
    return _replay(*_graph_arrays(selection, affinity, ownership, endpoints))


def build_connectivity_plan(selection, affinity, ownership, endpoints, owner):
    """Build equal identity-pair weights AFTER the GT-free decoder replay.

    owner is integer [N] with -1 ignored, 0 background, and > 0 trusted GT.
    Only use a complete frame graph, in its original edge order. This is not
    a chunk-local objective; chunking would change unions and normalization.
    """
    selected, relation, edges = _graph_arrays(selection, affinity, ownership, endpoints)
    identities = _integers(owner, "owner")
    if identities.shape != selected.shape or (identities < -1).any():
        raise ValueError("owner must have shape [N] and values >= -1")
    replay = _replay(selected, relation, edges)

    # A second union traversal labels the already fixed forest, so GT cannot
    # affect signed barriers, accepted edges, or the final output partition.
    parent = np.arange(len(selected))
    histograms = {i: ({int(identities[i]): 1} if identities[i] > 0 else {})
                  for group in replay.groups for i in group}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    first_edge = {}
    path_counts = {}
    for edge_index in replay.accepted_edges:
        i, j = map(int, edges[edge_index])
        a, b = root(i), root(j)
        left, right = histograms[a], histograms[b]
        for first, first_count in left.items():
            for second, second_count in right.items():
                if first == second:
                    continue
                pair = (min(first, second), max(first, second))
                first_edge.setdefault(pair, edge_index)
                path_counts[pair] = path_counts.get(pair, 0) + first_count * second_count
        if len(left) < len(right):
            a, b, left, right = b, a, right, left
        parent[b] = a
        for identity, count in right.items():
            left[identity] = left.get(identity, 0) + count
        del histograms[b]

    pairs = tuple(sorted(first_edge))
    pair_edges = tuple((first_edge[pair],) for pair in pairs)
    pair_weights = tuple((1.0,) for _ in pairs)
    pair_counts = tuple(path_counts[pair] for pair in pairs)
    consolidated = {}
    for indices, weights in zip(pair_edges, pair_weights):
        for index, weight in zip(indices, weights):
            consolidated[index] = consolidated.get(index, 0.0) + weight / len(pairs)
    edge_indices = np.array(sorted(consolidated), dtype=np.int64)
    edge_weights = np.array([consolidated[int(i)] for i in edge_indices], dtype=np.float64)
    return ConnectivityPlan(replay, pairs, pair_edges, pair_weights, pair_counts,
                            edge_indices, edge_weights)


def connectivity_negative_loss(selection, affinity, ownership, endpoints, owner, *, return_plan=False):
    """Return a scalar loss; optionally also return the detached audit plan.

    affinity and ownership must be floating tensors of the same dtype/device.
    Only selected bottleneck relation scores get a gradient. torch.minimum
    sends it to the smaller head, or splits equally when head values tie.
    Selection has zero gradient: its unchanged > 0 gate is detached. An empty
    plan returns a differentiable zero, including for an empty edge tensor.
    Half-precision relation losses accumulate in float32; double stays double.
    """
    if not all(isinstance(value, torch.Tensor) and value.is_floating_point()
               for value in (affinity, ownership)):
        raise ValueError("affinity and ownership must be floating tensors")
    if affinity.dtype != ownership.dtype or affinity.device != ownership.device:
        raise ValueError("affinity and ownership must share dtype and device")
    if isinstance(selection, torch.Tensor) and selection.device != affinity.device:
        raise ValueError("selection and relation tensors must share device")
    plan = build_connectivity_plan(selection, affinity, ownership, endpoints, owner)
    dtype = torch.float64 if affinity.dtype == torch.float64 else torch.float32
    # Empty sums avoid overflow even for very large finite logits and preserve
    # explicit zero gradients for both relation heads and tensor selection.
    loss = affinity[:0].sum(dtype=dtype) + ownership[:0].sum(dtype=dtype)
    if isinstance(selection, torch.Tensor):
        loss = loss + selection[:0].sum(dtype=dtype)
    if len(plan.edge_indices):
        indices = torch.as_tensor(plan.edge_indices, device=affinity.device)
        weights = torch.as_tensor(plan.edge_weights, device=affinity.device, dtype=dtype)
        relation = torch.minimum(affinity[indices], ownership[indices]).to(dtype=dtype)
        loss = loss + (F.softplus(relation) * weights).sum()
    return (loss, plan) if return_plan else loss
