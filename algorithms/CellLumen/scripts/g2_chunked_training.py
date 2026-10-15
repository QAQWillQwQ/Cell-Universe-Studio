"""Exact BCE gradient accumulation for the independent proposal-context ablation.

This handles one frame, retaining full normalized node features and compact
targets but only one edge-feature chunk and its autograd graph. Every candidate
and edge is visited; there is no sampling, candidate limit or optimizer step.
It matches train_g2_recall_model.objective with coverage_weight=0, up to floating
point summation order. It is not valid for the original message-passing GNN.

Call optimizer.zero_grad before this function and optimizer.step exactly once
after successful return. A failed iterator or validation leaves partial gradients;
discard those gradients and do not step. Feature normalization and checkpoint
variant/hash validation belong to the caller. The caller must also verify that
feature rows, endpoints and targets share the same graph binding; contiguous row
ranges alone cannot detect a permutation inside an otherwise valid chunk.
Input tensors are not modified.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from g2_proposal_context_ablation import ProposalContextAblation


def _cpu_tensor(values, name):
    if isinstance(values, torch.Tensor):
        return values.detach().cpu()
    array = np.asarray(values)
    if not array.flags.writeable:
        array = array.copy()
    try:
        return torch.as_tensor(array)
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid numeric " + name) from error


def _integer_tensor(values, name):
    result = _cpu_tensor(values, name)
    if result.dtype == torch.bool or result.is_floating_point() or result.is_complex():
        raise ValueError(name + " must have an integer dtype")
    return result.to(torch.long)


def _features(values, reference):
    if isinstance(values, torch.Tensor):
        return values.to(dtype=reference.dtype, device=reference.device)
    # A bounded copy also supports readonly memory maps without unsafe sharing.
    return torch.tensor(np.asarray(values), dtype=reference.dtype, device=reference.device)


def chunked_bce_backward(model, nodes, frame, edge_iter, owner,
                         relation_labels, relation_weights,
                         node_chunk_rows=1024, edge_chunk_rows=4096,
                         collect_scores=False):
    """Accumulate one full-frame gradient, with coverage penalty disabled.

    nodes: normalized floating tensor [N,27], N>0.
    frame: normalized floating tensor [19], same dtype/device as nodes.
    owner: integer array/tensor [N] or [N,1]: -1 ignored, 0 background,
        positive GT identity. Empty GT bags naturally have no loss.
    relation_labels: integer array/tensor [E,2], -1 ignored, 0 different GT,
        1 same GT; columns affinity then ownership.
    relation_weights: finite nonnegative array/tensor [E,2]. These must be the
        trainer's GLOBAL class-and-GT-pair weights, not normalized per chunk.
    edge_iter: single-pass iterable of (start, endpoints[M,2], features[M,156]),
        covering all E edges exactly once in contiguous original row order.
        Endpoints are global node row indices. Features are already normalized.
        Incoming chunks may be subdivided; their storage is caller-owned.
    collect_scores: return detached CPU selection[N], affinity[E], ownership[E].

    Returns detached Python loss totals plus visit counts, optional scores and
    working chunk sizes. Does not clear preexisting gradients or step optimizer.
    """
    if not isinstance(model, ProposalContextAblation):
        raise TypeError("Chunked BCE requires ProposalContextAblation, not the original GNN")
    for name, value in (("node_chunk_rows", node_chunk_rows), ("edge_chunk_rows", edge_chunk_rows)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(name + " must be a positive integer")
    if not isinstance(nodes, torch.Tensor) or not nodes.is_floating_point() or nodes.ndim != 2 or nodes.shape[1] != 27 or not len(nodes):
        raise ValueError("nodes must be a nonempty normalized floating tensor [N,27]")
    if not isinstance(frame, torch.Tensor) or frame.shape != (19,) or frame.dtype != nodes.dtype or frame.device != nodes.device:
        raise ValueError("frame must be normalized [19] with the node dtype and device")
    if not bool(torch.isfinite(nodes).all()) or not bool(torch.isfinite(frame).all()):
        raise ValueError("Nonfinite normalized node or frame features")
    identities = _integer_tensor(owner, "owner")
    if identities.shape == (len(nodes), 1):
        identities = identities[:, 0]
    if identities.shape != (len(nodes),) or bool((identities < -1).any()):
        raise ValueError("owner must have N identities: -1 ignored, 0 background, positive GT ID")
    labels = _integer_tensor(relation_labels, "relation_labels")
    weights = _cpu_tensor(relation_weights, "relation_weights")
    if labels.ndim != 2 or labels.shape[1] != 2 or weights.shape != labels.shape:
        raise ValueError("relation_labels and relation_weights must both be [E,2]")
    if bool(((labels < -1) | (labels > 1)).any()):
        raise ValueError("Relation labels must be -1, 0 or 1")
    if weights.is_complex() or not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("Relation weights must be finite and nonnegative")
    if bool(((weights > 0) & (labels < 0)).any()):
        raise ValueError("Ignored relations cannot carry positive loss weight")
    total_edges = len(labels)
    present_heads = (weights > 0).any(0)
    head_count = int(present_heads.sum())
    positive = identities > 0
    background = identities == 0
    _, positive_inverse, positive_counts = torch.unique(identities[positive], sorted=True,
                                                       return_inverse=True, return_counts=True)
    instance_count = len(positive_counts)
    background_count = int(background.sum())
    class_count = int(instance_count > 0) + int(background_count > 0)
    node_weights = torch.zeros(len(nodes), dtype=nodes.dtype)
    if instance_count:
        node_weights[positive] = 1. / (class_count * instance_count * positive_counts[positive_inverse].to(nodes.dtype))
    if background_count:
        node_weights[background] = 1. / (class_count * background_count)
    result = dict(total=0., selection=0., relation=0., coverage=0.,
                  candidates=len(nodes), edges=total_edges, visited_candidates=0,
                  visited_edges=0, covered_instances=instance_count,
                  background_candidates=background_count, ignored_candidates=int((identities < 0).sum()),
                  present_relation_heads=head_count, max_node_chunk=0, max_edge_chunk=0,
                  max_endpoint_nodes=0,
                  optimizer_step_performed=False, scores=None)
    collected = None
    if collect_scores:
        collected = dict(selection=torch.empty(len(nodes), dtype=nodes.dtype),
                         affinity=torch.empty(total_edges, dtype=nodes.dtype),
                         ownership=torch.empty(total_edges, dtype=nodes.dtype))
    empty_features = nodes.new_empty((0, 156))
    empty_endpoints = torch.empty((0, 2), dtype=torch.long, device=nodes.device)
    for start in range(0, len(nodes), node_chunk_rows):
        stop = min(len(nodes), start + node_chunk_rows)
        scores = model(nodes[start:stop], frame, empty_features, empty_endpoints)
        selection = scores["selection"]
        sign = torch.where(identities[start:stop] > 0, -1., 1.).to(dtype=nodes.dtype, device=nodes.device)
        loss = (F.softplus(selection * sign) * node_weights[start:stop].to(nodes.device)).sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError("Nonfinite chunk selection loss")
        loss.backward()
        result["selection"] += float(loss.detach())
        result["visited_candidates"] += stop - start
        result["max_node_chunk"] = max(result["max_node_chunk"], stop - start)
        if collected is not None:
            collected["selection"][start:stop] = selection.detach().cpu()
        del scores, selection, loss
    seen = 0
    for item in edge_iter:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError("Edge iterator must yield (start, endpoints, normalized features)")
        start, raw_endpoints, raw_features = item
        if isinstance(start, bool) or not isinstance(start, (int, np.integer)) or int(start) != seen:
            raise ValueError("Edge chunks must cover contiguous original rows exactly once")
        if not hasattr(raw_endpoints, "shape") or len(raw_endpoints.shape) != 2 or raw_endpoints.shape[1] != 2:
            raise ValueError("Edge chunk endpoints must have shape [M,2]")
        count = len(raw_endpoints)
        if not hasattr(raw_features, "shape") or raw_features.shape != (count, 156) or seen + count > total_edges:
            raise ValueError("Edge feature chunk length or global edge coverage mismatch")
        for offset in range(0, count, edge_chunk_rows):
            stop_offset = min(count, offset + edge_chunk_rows)
            lo, hi = seen + offset, seen + stop_offset
            endpoints = _integer_tensor(raw_endpoints[offset:stop_offset], "edge endpoints")
            if bool(((endpoints < 0) | (endpoints >= len(nodes))).any()):
                raise ValueError("Edge endpoint references an invalid node row")
            weighted = weights[lo:hi] > 0
            left, right = identities[endpoints[:, 0]], identities[endpoints[:, 1]]
            expected = (left == right).to(torch.long)[:, None]
            if bool((weighted & ((left <= 0) | (right <= 0))[:, None]).any()) or bool((weighted & (labels[lo:hi] != expected)).any()):
                raise ValueError("Weighted relation conflicts with confirmed GT ownership")
            edge_features = _features(raw_features[offset:stop_offset], nodes)
            if not bool(torch.isfinite(edge_features).all()):
                raise ValueError("Nonfinite normalized edge features")
            unique, inverse = torch.unique(endpoints.flatten(), sorted=True, return_inverse=True)
            with torch.set_grad_enabled(head_count > 0):
                scores = model(nodes[unique.to(nodes.device)], frame, edge_features,
                               inverse.reshape(-1, 2).to(nodes.device))
                terms = []
                for column, name in enumerate(("affinity", "ownership")):
                    if bool(present_heads[column]):
                        sign = (1 - 2 * labels[lo:hi, column].clamp_min(0)).to(dtype=nodes.dtype, device=nodes.device)
                        loss_weight = weights[lo:hi, column].to(dtype=nodes.dtype, device=nodes.device)
                        terms.append((F.softplus(scores[name] * sign) * loss_weight).sum())
                if terms:
                    loss = torch.stack(terms).sum() / head_count
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Nonfinite chunk relation loss")
                    loss.backward()
                    result["relation"] += float(loss.detach())
                    del loss
            if collected is not None:
                for name in ("affinity", "ownership"):
                    collected[name][lo:hi] = scores[name].detach().cpu()
            result["visited_edges"] += hi - lo
            result["max_edge_chunk"] = max(result["max_edge_chunk"], hi - lo)
            result["max_endpoint_nodes"] = max(result["max_endpoint_nodes"], len(unique))
            del scores, terms, edge_features, unique, inverse
        seen += count
    if seen != total_edges:
        raise ValueError("Edge iterator ended before all target edges were visited")
    if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
           for parameter in model.parameters()):
        raise ValueError("Nonfinite accumulated frame gradient; do not step optimizer")
    result["total"] = result["selection"] + result["relation"]
    result["scores"] = collected
    return result
