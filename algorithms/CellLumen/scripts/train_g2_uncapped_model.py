#!/usr/bin/env python3
"""Train on complete numeric candidate graphs, one frame at a time.

This is a controlled research comparison, not a stable G2 release. The old
training-only normalizer, BCE objective, optimizer, seed and decoder are held
fixed while the proposal pool changes. No candidate or edge is sampled away.
The original GNN uses one complete frame; the independent ablation accumulates
exact chunk gradients, followed by one optimizer step per complete frame.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import gc
import gzip
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True
import numpy as np
import torch
from train_g2_recall_model import (ARCHITECTURE, DEFAULT_RUNTIME, ROOT,
                                   dump, feature_names, objective, sha)
from g2_numeric_feature_store import iter_feature_chunks

STOP = False


def stop_requested(signum, frame):
    global STOP
    STOP = True
    print('Stop requested; finish and save the current frame.', flush=True)


def read(path):
    return json.loads(Path(path).read_text())


def install_training_read_guard(allowed):
    """Record declared data reads, including compressed numeric edge chunks."""
    allowed = {str(Path(p).resolve()) for p in allowed}
    reads, denied = set(), []
    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path, mode, flags = args
        reading = ('r' in mode or '+' in mode) if isinstance(mode, str) else \
            (flags & os.O_RDWR or not flags & os.O_WRONLY)
        resolved = Path(os.fsdecode(path)).resolve()
        if not reading or resolved.suffix.lower() not in \
                {'.csv', '.gz', '.json', '.npy', '.npz', '.pt', '.tif', '.tiff', '.zlib'}:
            return
        value = str(resolved)
        if value not in allowed:
            denied.append(value)
            raise RuntimeError('Undeclared training data read: ' + value)
        reads.add(value)
    sys.addaudithook(audit)
    return reads, denied, allowed


def atomic_snapshot(source, destination):
    destination = Path(destination)
    temporary = destination.with_name(destination.name + '.tmp')
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def normalize(values, name, normalizer):
    stats = normalizer['statistics'][name]
    mean, scale = (np.asarray(stats[k], np.float32) for k in ('mean', 'scale'))
    if mean.shape != (values.shape[-1],) or scale.shape != mean.shape or \
            not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid normalization statistics: ' + name)
    output = ((values - mean) / scale).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite normalized input: ' + name)
    return output


def validate_scope(inputs, targets, reference, run_kind, keys=None):
    """Never quietly turn a partial cache into a full training experiment."""
    if inputs.get('status') != 'completed' or targets.get('status') != 'completed':
        raise ValueError('Training needs sealed, complete input and target manifests')
    entries = {f['key']: f for f in inputs['frames']}
    labels = {f['key']: f for f in targets['frames']}
    if len(entries) != len(inputs['frames']) or len(labels) != len(targets['frames']):
        raise ValueError('Duplicate frame keys')
    expected = reference['splits']['train']
    selected = sorted(entries) if keys is None else sorted(keys)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError('Empty or duplicate selected keys')
    if set(entries) != set(labels) or not set(selected) <= set(entries):
        raise ValueError('Input/target scope differs')
    if not set(entries) <= set(expected):
        raise ValueError('Non-training position in input cache')
    if run_kind == 'primary' and (keys is not None or selected != sorted(expected)):
        raise ValueError('Primary run must use every reference training frame')
    return entries, labels, selected


def numeric_frame(entry, target, normalizer, names):
    """Validate source arrays and labels; return nodes and a lazy edge iterator."""
    if entry.get('storage_format') != 'g2_lossless_numeric_graph_v1':
        raise ValueError('Expected a complete numeric graph')
    for path_key, digest_key in (
        ('node_csv', 'node_sha256'), ('node_features_npy', 'node_features_sha256'),
        ('edge_endpoints_npy', 'edge_endpoints_sha256'), ('edge_store', 'edge_sha256')):
        if sha(entry[path_key]) != entry[digest_key]:
            raise ValueError('Changed input: ' + path_key)
    if entry['node_feature_names'] != names['node'] or entry['edge_feature_names'] != names['edge']:
        raise ValueError('Numeric feature order differs')
    for field in ('node_sha256', 'node_features_sha256', 'edge_endpoints_sha256',
                  'edge_sha256', 'edge_array_sha256', 'candidates', 'edges'):
        if target['feature_binding'][field] != entry[field]:
            raise ValueError('Targets belong to another graph')
    if sha(target['targets_npz']) != target['targets_npz_sha256']:
        raise ValueError('Changed target array')
    nodes = np.load(entry['node_features_npy'], allow_pickle=False)
    endpoints = np.load(entry['edge_endpoints_npy'], allow_pickle=False)
    with np.load(target['targets_npz'], allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    n, e = entry['candidates'], entry['edges']
    if nodes.shape != (n, 27) or nodes.dtype != np.float32 or endpoints.shape != (e, 2):
        raise ValueError('Invalid graph dimensions')
    if endpoints.dtype != np.int64 or (e and (endpoints.min() < 0 or endpoints.max() >= n)):
        raise ValueError('Invalid graph endpoints')
    if not np.array_equal(endpoints, arrays['endpoints']):
        raise ValueError('Target endpoint ordering differs')
    owner = arrays['node_gt_owner']
    label = arrays['edge_target']
    weight = arrays['relation_weight']
    if owner.dtype != np.int32 or owner.shape != (n,) or (owner < -1).any() or \
            (owner > len(arrays['gt_centers_raw'])).any() or label.shape != (e,) or weight.shape != (e,):
        raise ValueError('Invalid target dimensions')
    with gzip.open(entry['node_csv'], 'rt', newline='') as stream:
        ids = np.asarray([int(row['candidate_id']) for row in csv.DictReader(stream)], np.int64)
    if ids.shape != (n,) or len(np.unique(ids)) != n or not np.array_equal(ids, arrays['candidate_ids']):
        raise ValueError('Candidate identity ordering differs')
    if not np.isin(label, (-1, 0, 1)).all() or not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError('Invalid relation targets')
    a, b = owner[endpoints[:, 0]], owner[endpoints[:, 1]]
    valid = (a > 0) & (b > 0)
    expected = np.where(valid, (a == b).astype(np.int8), -1)
    if not np.array_equal(label, expected) or (weight[~valid] != 0).any():
        raise ValueError('Relations violate confirmed identity policy')
    # Ensure weighting still equals the frozen instance/pair balanced loss.
    expected_weight = np.zeros(e, np.float32)
    present = sum(bool((label == value).any()) for value in (0, 1))
    for value in (0, 1):
        indices = np.flatnonzero(label == value)
        if not len(indices):
            continue
        pairs = np.sort(np.column_stack([a[indices], b[indices]]), axis=1)
        _, inverse, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
        expected_weight[indices] = 1. / (present * len(counts) * counts[inverse])
    if not np.array_equal(weight, expected_weight):
        raise ValueError('Relation balancing differs from frozen objective')
    context = np.asarray(entry['frame_features'], np.float32)
    if context.shape != (19,):
        raise ValueError('Invalid frame context')
    store = read(entry['edge_store'])
    if store['shape'] != [e, 156] or store['feature_names'] != names['edge'] or \
            store['array_sha256'] != entry['edge_array_sha256']:
        raise ValueError('Compressed edge schema differs')
    def chunks():
        for start, values in iter_feature_chunks(entry['edge_store']):
            yield start, torch.from_numpy(endpoints[start:start+len(values)]), \
                torch.from_numpy(normalize(values, 'edge_features', normalizer))
    return dict(nodes=torch.from_numpy(normalize(nodes, 'node_features', normalizer)),
                frame=torch.from_numpy(normalize(context, 'frame_features', normalizer)),
                endpoints=endpoints, owner=owner, labels=np.repeat(label[:, None], 2, axis=1),
                weights=np.repeat(weight[:, None], 2, axis=1), chunks=chunks,
                instances=len(arrays['gt_centers_raw']), candidate_ids=arrays['candidate_ids'])


def monolithic_backward(model, sample):
    """Original GNN, with every edge participating in message passing."""
    count = len(sample['endpoints'])
    edge = torch.empty((count, 156), dtype=torch.float32)
    offset = 0
    for start, endpoints, values in sample['chunks']():
        if start != offset:
            raise ValueError('Non-contiguous edge input')
        edge[start:start+len(values)] = values
        offset += len(values)
    if offset != count:
        raise ValueError('Incomplete graph input')
    owner = sample['owner']
    target = dict(bags=[torch.from_numpy(np.flatnonzero(owner == i+1))
                       for i in range(sample['instances'])],
                  background=torch.from_numpy(np.flatnonzero(owner == 0)),
                  relation_labels=torch.from_numpy(sample['labels']),
                  relation_weights=[torch.from_numpy(sample['weights'][:, j]) for j in range(2)])
    scores = model(sample['nodes'], sample['frame'], edge, torch.from_numpy(sample['endpoints']))
    loss, values = objective(scores, target, 0.)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite loss')
    loss.backward()
    return dict(total=float(loss.detach()), selection=values['selection'], relation=values['relation'])


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(args.runtime_root.resolve()))
    from cell_lumen_selection_v2.model import SelectionModel
    from g2_proposal_context_ablation import (ProposalContextAblation, variant_metadata,
                                              freeze_unused_parameters)
    from g2_chunked_training import chunked_bce_backward
    inputs, targets, reference, norm = map(read, (args.inputs, args.targets, args.reference_protocol, args.normalizer))
    if targets['input_manifest_sha256'] != sha(args.inputs):
        raise ValueError('Supervision does not bind these image inputs')
    entries, target_by_key, keys = validate_scope(inputs, targets, reference, args.run_kind, args.keys)
    if norm['training_keys'] != reference['splits']['train'] or \
            sha(args.normalizer) != reference['normalizer_sha256']:
        raise ValueError('Controlled comparison requires the exact reference training-only normalizer')
    names = feature_names(args.runtime_root)
    if inputs['feature_names'] != names or reference['feature_names'] != names:
        raise ValueError('Feature names differ')
    output = args.out.resolve()
    if output.is_relative_to(ROOT / 'C++/runtime') or output.is_relative_to(ROOT / 'C++/config'):
        raise ValueError('Research output cannot replace stable runtime/config')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output/'training.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.manual_seed(args.seed)
    variant = args.model_variant
    model = (SelectionModel if variant == 'g2' else ProposalContextAblation)(**ARCHITECTURE)
    for name, parameter in model.named_parameters():
        if name.startswith(('foreground.', 'residual.', 'quality.')):
            parameter.requires_grad_(False)
    if variant != 'g2':
        freeze_unused_parameters(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
    source_paths = [Path(__file__)] + [Path(__file__).with_name(name) for name in (
        'train_g2_recall_model.py', 'g2_proposal_context_ablation.py', 'g2_chunked_training.py',
        'g2_numeric_feature_store.py', 'census_g2_uncapped_candidates.py')] + [
        args.runtime_root/'cell_lumen_selection_v2'/name for name in ('model.py', 'decode.py')]
    source_hashes = {str(p.resolve()): sha(p) for p in source_paths}
    protocol = dict(schema='g2_uncapped_training_v1', architecture=ARCHITECTURE,
        model_variant=variant, feature_names=names, training_frame_keys=keys,
        reference_protocol=str(args.reference_protocol.resolve()), reference_protocol_sha256=sha(args.reference_protocol),
        input_manifest=str(args.inputs.resolve()), input_manifest_sha256=sha(args.inputs),
        target_manifest=str(args.targets.resolve()), target_manifest_sha256=sha(args.targets),
        source_hashes=source_hashes, normalizer_sha256=sha(args.normalizer),
        normalization='Frozen original75 training-frame normalizer for controlled candidate-pool comparison',
        initialization='Random weights; no pretrained weights', seed=args.seed,
        objective='Same instance and identity-pair balanced BCE; coverage weight0',
        optimizer=dict(name='AdamW', lr=.001, weight_decay=.0001, steps_per_frame=1),
        run_kind=args.run_kind, planned_epochs=args.epochs,
        node_chunk_rows=args.node_chunk_rows, edge_chunk_rows=args.edge_chunk_rows,
        graph_policy='Every candidate and edge; no sampling or count truncation',
        endpoint_selection='Fixed endpoint, no validation/test reads during training',
        production_eligible=False, decoder_changed=False)
    if variant != 'g2':
        protocol['variant_metadata'] = variant_metadata()
        protocol['variant_source_sha256'] = sha(Path(__file__).with_name('g2_proposal_context_ablation.py'))
    saved = None
    if args.resume:
        if read(output/'protocol.json') != protocol:
            raise ValueError('Resume protocol differs')
        saved = torch.load(output/'latest.pt', map_location='cpu', weights_only=True)
        if saved['protocol_sha256'] != sha(output/'protocol.json'):
            raise ValueError('Checkpoint protocol binding differs')
    elif (output/'protocol.json').exists():
        raise ValueError('Run already exists; use --resume')
    else:
        dump(output/'protocol.json', protocol)
        shutil.copyfile(args.normalizer, output/'normalizer.json')
        (output/'source_snapshot').mkdir()
        for p in source_paths:
            shutil.copyfile(p, output/'source_snapshot'/p.name)
    allowed = [args.inputs, args.targets, args.reference_protocol, args.normalizer,
               output/'protocol.json', output/'latest.pt', output/'normalizer.json']
    allowed.extend(output/f'epoch_{e:03}.pt' for e in (1, 25, 50, 100, args.epochs))
    for key in keys:
        entry = entries[key]
        allowed.extend(entry[k] for k in ('node_csv', 'node_features_npy', 'edge_endpoints_npy', 'edge_store'))
        allowed.append(target_by_key[key]['targets_npz'])
        edge_store = Path(entry['edge_store'])
        for chunk in read(edge_store)['chunks']:
            path = edge_store.parent/chunk['file']
            if path.parent.resolve() != edge_store.parent.resolve():
                raise ValueError('Unsafe feature chunk path')
            allowed.append(path)
    reads, denied, allowed_paths = install_training_read_guard(allowed)
    signal.signal(signal.SIGINT, stop_requested)
    signal.signal(signal.SIGTERM, stop_requested)
    epoch, next_frame, permutation, history, losses, elapsed = 1, 0, [], [], [], 0.
    if saved is not None:
        model.load_state_dict(saved['state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        torch.set_rng_state(saved['torch_rng_state'])
        epoch, next_frame, permutation, history, losses, elapsed = [saved[k] for k in
            ('next_epoch', 'next_frame_index', 'permutation', 'history', 'epoch_losses', 'compute_seconds')]
        # A crash may occur between advancing latest.pt and retaining an epoch
        # snapshot. At this boundary latest contains precisely that endpoint.
        if history and next_frame == 0 and not permutation:
            completed = history[-1]['epoch']
            if completed in (1, 25, 50, 100, args.epochs):
                atomic_snapshot(output/'latest.pt', output/f'epoch_{completed:03}.pt')
    def checkpoint():
        value = dict(schema='g2_uncapped_recall_checkpoint_v1', state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(), torch_rng_state=torch.get_rng_state(),
            architecture=ARCHITECTURE, feature_names=names, model_variant=variant,
            training_frame_keys=keys, normalizer_sha256=protocol['normalizer_sha256'],
            protocol_sha256=sha(output/'protocol.json'), source_hashes=source_hashes,
            next_epoch=epoch, next_frame_index=next_frame, permutation=permutation,
            history=history, epoch_losses=losses, compute_seconds=elapsed, production_eligible=False)
        if variant != 'g2':
            value.update(variant_metadata=protocol['variant_metadata'], variant_source_sha256=protocol['variant_source_sha256'])
        temporary = output/'latest.pt.tmp'
        torch.save(value, temporary)
        temporary.replace(output/'latest.pt')
    def status(state, key=None):
        dump(output/'status.json', dict(status=state, completed_epochs=len(history),
            active_epoch=epoch, completed_frames_in_epoch=next_frame, frames=len(keys), last_frame=key,
            compute_seconds=elapsed, declared_data_reads=sorted(reads), denied_reads=denied,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)))
    checkpoint()
    status('ready')
    while epoch <= args.epochs:
        if not permutation:
            permutation = torch.randperm(len(keys)).tolist()
        model.train()
        while next_frame < len(permutation):
            if STOP or (output/'STOP_REQUESTED').exists():
                checkpoint(); status('stopped_at_saved_frame'); return
            for path, digest in source_hashes.items():
                if sha(path) != digest:
                    raise ValueError('Training source changed: ' + path)
            key = keys[permutation[next_frame]]
            status('reading_frame', key)
            started = time.monotonic()
            sample = numeric_frame(entries[key], target_by_key[key], norm, names)
            optimizer.zero_grad(set_to_none=True)
            status('training_frame', key)
            if variant == 'g2':
                values = monolithic_backward(model, sample)
            else:
                result = chunked_bce_backward(model, sample['nodes'], sample['frame'], sample['chunks'](),
                    sample['owner'], sample['labels'], sample['weights'],
                    node_chunk_rows=args.node_chunk_rows, edge_chunk_rows=args.edge_chunk_rows)
                values = {k: float(result[k]) for k in ('total', 'selection', 'relation')}
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite training gradient')
            optimizer.step()
            next_frame += 1
            duration = time.monotonic()-started
            elapsed += duration
            losses.append(dict(key=key, **values, seconds=duration,
                candidates=len(sample['owner']), edges=len(sample['endpoints']),
                instances=sample['instances'], coverable_instances=len(np.unique(sample['owner'][sample['owner']>0]))))
            del sample; gc.collect()
            checkpoint(); status('running', key)
            print(json.dumps(dict(epoch=epoch, frame=next_frame, frames=len(keys), **losses[-1])), flush=True)
        history.append(dict(epoch=epoch, mean_loss={k: float(np.mean([r[k] for r in losses]))
            for k in ('total', 'selection', 'relation')}, compute_seconds=elapsed))
        dump(output/f'epoch_{epoch:03}_frames.json', losses)
        completed = epoch
        epoch += 1; next_frame = 0; permutation = []; losses = []
        checkpoint()
        if completed in (1, 25, 50, 100) or completed == args.epochs:
            atomic_snapshot(output/'latest.pt', output/f'epoch_{completed:03}.pt')
        status('running')
    endpoint = output/f'epoch_{args.epochs:03}.pt'
    dump(output/'completion.json', dict(status='completed', checkpoint=str(endpoint), checkpoint_sha256=sha(endpoint),
        completed_epochs=len(history), frames=len(keys), compute_seconds=elapsed,
        production_eligible=False, heldout_data_reads=0, declared_data_reads=sorted(reads), denied_reads=denied))
    status('completed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('inputs', 'targets', 'normalizer', 'reference-protocol', 'out'):
        parser.add_argument('--'+field, type=Path, required=True)
    parser.add_argument('--runtime-root', type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument('--model-variant', choices=('g2', 'proposal_context_ablation_v1'), required=True)
    parser.add_argument('--run-kind', choices=('primary', 'benchmark'), default='primary')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--keys', nargs='+')
    parser.add_argument('--seed', type=int, default=20261007)
    parser.add_argument('--node-chunk-rows', type=int, default=1024)
    parser.add_argument('--edge-chunk-rows', type=int, default=4096)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or (args.run_kind == 'primary' and args.epochs != 100):
        parser.error('Primary endpoint is100; short performance trials require --run-kind benchmark')
    if min(args.node_chunk_rows, args.edge_chunk_rows) < 1:
        parser.error('Chunk sizes must be positive')
    run(args)


if __name__ == '__main__':
    main()
