#!/usr/bin/env python3
"""Research CPU inference with every input node and edge, in bounded edge chunks.

This is not a candidate generator or a production route. The CSV loader and
decoder still hold the full graph, and upstream C++ candidate limits remain.
Only edge encoding, messages, and relation heads are chunked. Global node mean
and max are computed over all nodes, exactly as in the frozen SelectionModel.
The callable accepts normalized float32 arrays, including read-only memmaps.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "C++/runtime/cell_lumen_g2_expanded108_s300r300"
MANIFEST = ROOT / "C++/tmp/g2_retrain_20261007/data_inventory/image_inputs_manifest.json"
HEADS = ("foreground", "residual", "quality", "affinity", "ownership", "selection")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _edge_slice(values, begin, end):
    """Copy only one array slice; never write to a read-only feature store."""
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu" or values.dtype != torch.float32:
            raise ValueError("This prototype requires CPU float32 edge features")
        return values[begin:end]
    array = np.asarray(values[begin:end])
    if array.dtype != np.float32:
        raise ValueError("Edge feature array must be normalized float32")
    return torch.from_numpy(np.array(array, copy=True, order="C"))


@torch.inference_mode()
def chunked_forward(model, x, context, edge_features, edges, chunk_size):
    """Preserve the full graph and the original ab-then-ba accumulation order.

    Chunk size affects working storage only, never candidate or edge membership.
    Edge embeddings are recomputed in each pass rather than cached for all edges.
    Matrix multiplication kernels may differ with batch size; float32 tolerance
    and final decoder equality must be checked when changing a deployed model.
    """
    if model.training:
        raise ValueError("Call model.eval(); this function supports inference only")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if x.device.type != "cpu" or context.device.type != "cpu" or edges.device.type != "cpu":
        raise ValueError("CPU only; GPU index_add has different determinism semantics")
    if x.dtype != torch.float32 or context.dtype != torch.float32 or edges.dtype != torch.int64:
        raise ValueError("Expected float32 node/context features and int64 endpoints")
    if len(x) < 1 or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("Expected a nonempty node graph and E by 2 endpoints")
    if tuple(edge_features.shape) != (len(edges), model.edge[0].in_features):
        raise ValueError("Edge feature shape differs from graph/model")
    if len(edges) and (int(edges.min()) < 0 or int(edges.max()) >= len(x)):
        raise ValueError("Invalid graph endpoint")
    if not torch.isfinite(x).all() or not torch.isfinite(context).all():
        raise ValueError("Nonfinite node or context feature")
    count = len(edges)
    slices = lambda: (slice(i, min(i + chunk_size, count)) for i in range(0, count, chunk_size))
    z = model.node(x)
    # Original order is all ab additions followed by all ba additions. Mixing
    # directions within a chunk would change the floating point summation order.
    for message, update in zip(model.messages, model.updates):
        incoming = torch.zeros_like(z)
        degree = z.new_zeros((len(z), 1))
        for direction in (0, 1):
            for s in slices():
                endpoints = edges[s]
                a, b = endpoints[:, direction], endpoints[:, 1 - direction]
                edge_x = _edge_slice(edge_features, s.start, s.stop)
                if not torch.isfinite(edge_x).all():
                    raise ValueError("Nonfinite edge feature")
                e = model.edge(edge_x)
                values = message(torch.cat([z[a], z[b], e], 1))
                incoming.index_add_(0, a, values)
                degree.index_add_(0, a, z.new_ones((len(a), 1)))
        z = z + update(torch.cat([z, incoming / degree.clamp_min(1)], 1))
    c = model.context(torch.cat([z.mean(0), z.amax(0), context]))
    nodes = torch.cat([z, c.expand(len(z), -1), x], 1)
    result = {name: getattr(model, name)(nodes).flatten()
              for name in ("foreground", "residual", "quality", "selection")}
    result.update({name: x.new_empty(count) for name in ("affinity", "ownership")})
    for s in slices():
        a, b = edges[s, 0], edges[s, 1]
        e = model.edge(_edge_slice(edge_features, s.start, s.stop))
        pairs = torch.cat([(z[a] + z[b]) / 2, torch.abs(z[a] - z[b]),
                           e, c.expand(len(e), -1)], 1)
        for name in ("affinity", "ownership"):
            result[name][s] = getattr(model, name)(pairs).flatten()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--checkpoint", type=Path,
                        default=RUNTIME / "cell_lumen_selection_v2/selection300_relation300.pt")
    parser.add_argument("--normalizer", type=Path,
                        default=RUNTIME / "cell_lumen_selection_v2/normalizer.json")
    parser.add_argument("--key", default="pos1_f023")
    parser.add_argument("--chunk-sizes", nargs="+", default=["1", "257", "full"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(args.runtime))
    from cell_lumen_neural_stage.common import load_inputs, normalize, read_csv
    from cell_lumen_selection_v2.model import SelectionModel
    from cell_lumen_selection_v2.decode import decode
    from predict_g2_recall_model import guard_data_reads
    manifest = json.loads(args.manifest.read_text())
    entries = [e for e in manifest["frames"] if e["key"] == args.key]
    if len(entries) != 1:
        raise ValueError("Frame key must resolve exactly once in raw image manifest")
    entry = entries[0]
    if {"annotations", "gt_count", "targets", "instance_index"}.intersection(entry):
        raise ValueError("Use a raw image manifest without annotation fields")
    paths = [args.manifest, args.checkpoint, args.normalizer, entry["node_csv"],
             entry["edge_csv"], entry["current_baseline_csv"]]
    source_hashes = {str(p): sha(p) for p in
                     [Path(__file__), Path(__file__).with_name("predict_g2_recall_model.py"),
                      args.runtime / "cell_lumen_selection_v2/model.py",
                      args.runtime / "cell_lumen_selection_v2/decode.py",
                      args.runtime / "cell_lumen_neural_stage/common.py"]}
    input_hashes = {str(p): sha(p) for p in paths}
    reads, denied = guard_data_reads(paths)
    normalizer = json.loads(args.normalizer.read_text())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("normalizer_sha256"):
        if checkpoint["normalizer_sha256"] != input_hashes[str(args.normalizer)]:
            raise ValueError("Checkpoint normalizer hash differs")
    if checkpoint.get("schema") == "g2_recall_checkpoint_v1":
        if checkpoint["feature_names"] != manifest["feature_names"]:
            raise ValueError("Checkpoint feature order differs")
    model = SelectionModel(27, 19, 156)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    data = normalize(load_inputs(entry), normalizer)
    nodes = read_csv(entry["node_csv"])
    if sha(entry["current_baseline_csv"]) != entry["current_baseline_sha256"]:
        raise ValueError("Baseline hash mismatch")
    baseline = read_csv(entry["current_baseline_csv"])
    x = torch.from_numpy(data["node_features"])
    context = torch.from_numpy(data["frame_features"])
    edges = torch.from_numpy(data["edge_endpoints"])
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    with torch.inference_mode():
        reference = model(x, context, torch.from_numpy(data["edge_features"]), edges)
    reference_seconds = time.perf_counter() - start
    reference_np = {k: v.numpy().copy() for k, v in reference.items()}
    # Exercise the array interface with an explicitly read-only backing array.
    data["edge_features"].flags.writeable = False
    def decoded(prediction):
        return decode(nodes, *(prediction[k] for k in ("selection", "affinity", "ownership")),
                      data["edge_endpoints"], baseline)
    ref_groups, ref_rejected, ref_stats = decoded(reference_np)
    reports = []
    for chunk_arg in args.chunk_sizes:
        chunk_size = max(1, len(edges)) if chunk_arg == "full" else int(chunk_arg)
        start = time.perf_counter()
        actual = chunked_forward(model, x, context, data["edge_features"], edges, chunk_size)
        seconds = time.perf_counter() - start
        actual_np = {k: v.numpy().copy() for k, v in actual.items()}
        differences = {}
        for name in HEADS:
            a, b = actual_np[name], reference_np[name]
            differences[name] = dict(max_abs_difference=float(np.max(np.abs(a - b), initial=0)),
                                     allclose=bool(np.allclose(a, b, rtol=1e-5, atol=5e-5)),
                                     signs_equal=bool(np.array_equal(a > 0, b > 0)))
        groups, rejected, stats = decoded(actual_np)
        group_equal = groups == ref_groups
        rejected_equal = [(r["original_row"], r["candidate_id"]) for r in rejected] == [
            (r["original_row"], r["candidate_id"]) for r in ref_rejected]
        passed = all(v["allclose"] for v in differences.values()) and group_equal and rejected_equal
        reports.append(dict(chunk_size=chunk_size, seconds=seconds, passed=passed,
                            differences=differences, decoder_groups_exact=group_equal,
                            rejected_candidate_ids_exact=rejected_equal, stats=stats))
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **actual_np, candidate_ids=data["candidate_ids"],
                            endpoints=data["edge_endpoints"])
        (args.output / f"scores_chunk_{chunk_size}.npz").write_bytes(buffer.getvalue())
        print(f"chunk {chunk_size}: passed={passed}, groups={len(groups)}, seconds={seconds:.3f}", flush=True)
    receipt = dict(schema="g2_chunked_forward_research_v1", passed=all(r["passed"] for r in reports),
                   key=args.key, candidates=len(x), edges=len(edges), baseline_count=len(baseline),
                   decoded_groups=len(ref_groups), reference_seconds=reference_seconds,
                   reference_stats=ref_stats, reference_groups=ref_groups, comparisons=reports,
                   tolerance=dict(rtol=1e-5, atol=5e-5), source_hashes=source_hashes,
                   input_hashes=input_hashes, raw_path=entry["raw"], raw_sha256=entry["raw_sha256"],
                   declared_data_reads=sorted(reads), denied_reads=denied, gt_reads=0,
                   no_node_or_edge_filtering=True, global_node_pooling="all node mean and max",
                   memory_scope="O(NW) node state, O(E) endpoints/scores, O(chunk_size * W) edge intermediates; full raw feature array and decoder are still resident.",
                   limitations=["One frozen graph is an equivalence check, not segmentation accuracy.",
                                "No upstream candidate generation limit was removed.",
                                "CSV reading and feature normalization still load the complete raw graph.",
                                "Readonly ndarray was tested; disk memmap and GPU execution were not tested.",
                                "Edge encoding is repeated for each direction and round to limit working memory.",
                                "Small float32 changes may alter decoder decisions on other graphs near zero or tied edges.",
                                "No production runtime, checkpoint, YAML or Studio app was modified."])
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if denied or not receipt["passed"]:
        raise SystemExit("Chunked inference equivalence check failed; see receipt.json")


if __name__ == "__main__":
    main()
