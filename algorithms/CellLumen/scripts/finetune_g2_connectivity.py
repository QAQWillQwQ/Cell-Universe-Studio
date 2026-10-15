#!/usr/bin/env python3
"""Isolated epoch100 GNN warm-start: unchanged BCE or BCE + connectivity.

Both arms use a fresh AdamW, seed20261007, original normalization, complete
graphs and ten additional epochs. Benchmark subsets are training-only smoke
tests, never validation evidence. This runner does not alter any decoder or
the original supervision manifest. Connectivity may supervise a bottleneck
incident to an ignored vertex; that vertex never becomes a trusted GT label.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import os
from pathlib import Path
import shutil
import signal
import sys
import time

sys.dont_write_bytecode = True
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
import numpy as np
import torch

from train_g2_uncapped_model import (atomic_snapshot, install_training_read_guard,
                                     numeric_frame, read, validate_scope)
from train_g2_recall_model import ARCHITECTURE, DEFAULT_RUNTIME, ROOT, dump, feature_names, objective, sha
from g2_connectivity_objective import connectivity_negative_loss

SEED = 20261007
ORIGINAL_EPOCHS = 100
ADDITIONAL_EPOCHS = 10
STOP = False


def stop_requested(signum, frame):
    global STOP
    STOP = True
    print('Stop requested; finish and save the current frame.', flush=True)


def monolithic_connectivity_backward(model, sample, connectivity_weight):
    """Exactly the original full-frame BCE, with an optional additive loss.

    Weight zero takes the original arithmetic path, without evaluating a
    detached connectivity plan. No monkeypatch or changed BCE target policy.
    """
    if connectivity_weight not in (0., 1.):
        raise ValueError('Controlled connectivity weight must be zero or one')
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
    connectivity, pairs, witnesses = 0., 0, 0
    if connectivity_weight:
        extra, plan = connectivity_negative_loss(scores['selection'], scores['affinity'],
            scores['ownership'], sample['endpoints'], owner, return_plan=True)
        # Preserve even None-versus-zero gradient semantics when the term is
        # empty: AdamW must not decay an otherwise unused relation parameter.
        if plan.pairs:
            loss = loss + connectivity_weight * extra
        connectivity, pairs, witnesses = float(extra.detach()), len(plan.pairs), len(plan.edge_indices)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite loss')
    loss.backward()
    return dict(total=float(loss.detach()), selection=values['selection'], relation=values['relation'],
                connectivity=connectivity, connectivity_pairs=pairs, connectivity_witnesses=witnesses)


def verify_hashes(bindings, message):
    for path, digest in bindings.items():
        if sha(path) != digest:
            raise ValueError(message + ': ' + str(path))


def validate_initializer(initializer, original, args, reference, names):
    """Only a complete original GNN epoch100 can initialize either arm."""
    if initializer.get('schema') != 'g2_uncapped_recall_checkpoint_v1' or \
            original.get('schema') != 'g2_uncapped_training_v1':
        raise ValueError('Unsupported initializer schema')
    if initializer['protocol_sha256'] != sha(args.initializer_protocol):
        raise ValueError('Initializer protocol binding differs')
    for field in ('architecture', 'model_variant', 'feature_names', 'training_frame_keys',
                  'normalizer_sha256', 'source_hashes'):
        if initializer[field] != original[field]:
            raise ValueError('Initializer protocol field differs: ' + field)
    if original['architecture'] != ARCHITECTURE or original['model_variant'] != 'g2' or \
            original['feature_names'] != names or original['run_kind'] != 'primary' or \
            original['planned_epochs'] != ORIGINAL_EPOCHS or original['decoder_changed'] is not False:
        raise ValueError('Initializer must be the original primary GNN experiment')
    if sorted(initializer['training_frame_keys']) != sorted(reference['splits']['train']):
        raise ValueError('Initializer training scope differs from original reference')
    history = initializer['history']
    if [h['epoch'] for h in history] != list(range(1, ORIGINAL_EPOCHS+1)) or \
            initializer['next_epoch'] != ORIGINAL_EPOCHS+1 or initializer['next_frame_index'] != 0 or \
            initializer['permutation'] or initializer['epoch_losses']:
        raise ValueError('Initializer must be a completed epoch100 boundary')
    for field, path in (('input_manifest_sha256', args.inputs), ('target_manifest_sha256', args.targets),
                        ('normalizer_sha256', args.normalizer),
                        ('reference_protocol_sha256', args.reference_protocol)):
        if original[field] != sha(path):
            raise ValueError('Original data binding differs: ' + field)
    # This includes the original trainer, loader, model and decoder sources.
    required = [Path(__file__).with_name(name) for name in (
        'train_g2_uncapped_model.py', 'train_g2_recall_model.py', 'g2_numeric_feature_store.py')]
    required += [args.runtime_root/'cell_lumen_selection_v2'/name for name in ('model.py', 'decode.py')]
    if any(str(path.resolve()) not in original['source_hashes'] for path in required):
        raise ValueError('Initializer lacks original scientific source bindings')
    verify_hashes(original['source_hashes'], 'Initializer source changed')


def source_paths(runtime):
    """Bind every local scientific dependency, including feature declarations."""
    paths = [Path(__file__)] + [Path(__file__).with_name(name) for name in (
        'train_g2_uncapped_model.py', 'train_g2_recall_model.py',
        'g2_numeric_feature_store.py', 'g2_connectivity_objective.py')]
    paths += [runtime/'cell_lumen_selection_v2'/name for name in ('model.py', 'decode.py')]
    package_init = runtime/'cell_lumen_selection_v2/__init__.py'
    if package_init.exists():
        paths.append(package_init)
    paths += [runtime/'cell_lumen_neural_stage'/name for name in (
        'candidate_features.py', 'build_inputs.py', 'profile_features.py')]
    return paths


def check_options(args):
    if not 1 <= args.epochs <= ADDITIONAL_EPOCHS or \
            (args.run_kind == 'primary' and args.epochs != ADDITIONAL_EPOCHS):
        raise ValueError('Primary endpoint is ten additional epochs; shorter runs require benchmark')
    output = args.out.resolve()
    forbidden = [ROOT/'C++/runtime', ROOT/'C++/config', args.runtime_root.resolve(),
                 args.initializer.resolve().parent]
    if any(output.is_relative_to(path) for path in forbidden):
        raise ValueError('Research output cannot replace stable runtime/config or initializer folder')
    if len(args.initializer_sha256) != 64 or any(c not in '0123456789abcdef' for c in args.initializer_sha256):
        raise ValueError('Initializer requires its explicit lowercase SHA256')


def run(args):
    global STOP
    STOP = False
    args.initializer_protocol = args.initializer_protocol or args.initializer.parent/'protocol.json'
    check_options(args)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(args.runtime_root.resolve()))
    from cell_lumen_selection_v2.model import SelectionModel

    output = args.out.resolve()
    # Install before any checkpoint, manifest, feature or label reads. Only
    # validated train entries may extend the exact data path allowlist.
    metadata = [args.inputs, args.targets, args.normalizer, args.reference_protocol,
                args.initializer, args.initializer_protocol, output/'protocol.json',
                output/'latest.pt', output/'normalizer.json', output/'initialization.json']
    metadata += [output/f'epoch_{epoch:03}.pt' for epoch in range(1, args.epochs+1)]
    reads, denied, allowed = install_training_read_guard(metadata)
    if sha(args.initializer) != args.initializer_sha256:
        raise ValueError('Initializer SHA256 differs')
    inputs, targets, reference, norm, original = map(read, (
        args.inputs, args.targets, args.reference_protocol, args.normalizer, args.initializer_protocol))
    if targets['input_manifest_sha256'] != sha(args.inputs):
        raise ValueError('Supervision does not bind these image inputs')
    entries, target_by_key, keys = validate_scope(inputs, targets, reference, args.run_kind, args.keys)
    if args.run_kind == 'primary' and len(keys) != 75:
        raise ValueError('Primary fine-tune requires exactly the original75 train frames')
    if set(reference['splits']['train']) & set().union(*(set(v) for k, v in reference['splits'].items()
            if k in ('validation', 'test', 'excluded'))):
        raise ValueError('Reference training and heldout scopes overlap')
    if norm['training_keys'] != reference['splits']['train'] or \
            sha(args.normalizer) != reference['normalizer_sha256']:
        raise ValueError('Controlled comparison requires the exact reference training-only normalizer')
    names = feature_names(args.runtime_root)
    if names != inputs['feature_names'] or names != reference['feature_names']:
        raise ValueError('Feature names differ')
    initializer = torch.load(args.initializer, map_location='cpu', weights_only=True)
    validate_initializer(initializer, original, args, reference, names)
    hashes = dict(original['source_hashes'])
    hashes.update({str(path.resolve()): sha(path) for path in source_paths(args.runtime_root)})
    # Never overwrite an original source binding with different executed code.
    for path, digest in original['source_hashes'].items():
        if hashes[path] != digest:
            raise ValueError('Executed source differs from original experiment: ' + path)
    data_hashes = {str(path.resolve()): sha(path) for path in metadata[:6]}
    for key in keys:
        entry, target = entries[key], target_by_key[key]
        for field in ('node_csv', 'node_features_npy', 'edge_endpoints_npy', 'edge_store'):
            allowed.add(str(Path(entry[field]).resolve()))
        allowed.add(str(Path(target['targets_npz']).resolve()))
        store = Path(entry['edge_store'])
        if sha(store) != entry['edge_sha256']:
            raise ValueError('Changed input: edge_store')
        for chunk in read(store)['chunks']:
            path = store.parent/chunk['file']
            if path.parent.resolve() != store.parent.resolve():
                raise ValueError('Unsafe feature chunk path')
            allowed.add(str(path.resolve()))

    torch.manual_seed(SEED)
    model = SelectionModel(**ARCHITECTURE)
    model.load_state_dict(initializer['state_dict'], strict=True)
    for name, parameter in model.named_parameters():
        if name.startswith(('foreground.', 'residual.', 'quality.')):
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
    weight = 0. if args.arm == 'control' else 1.
    protocol = dict(schema='g2_uncapped_training_v1', experiment='g2_connectivity_finetune_v1',
        architecture=ARCHITECTURE, model_variant='g2', feature_names=names,
        training_frame_keys=keys, reference_protocol=str(args.reference_protocol.resolve()),
        reference_protocol_sha256=sha(args.reference_protocol), input_manifest=str(args.inputs.resolve()),
        input_manifest_sha256=sha(args.inputs), target_manifest=str(args.targets.resolve()),
        target_manifest_sha256=sha(args.targets), source_hashes=hashes,
        normalizer_sha256=sha(args.normalizer), normalization='Frozen original training-only normalizer',
        initializer=str(args.initializer.resolve()), initializer_sha256=args.initializer_sha256,
        initializer_protocol=str(args.initializer_protocol.resolve()),
        initializer_protocol_sha256=sha(args.initializer_protocol),
        initialization='Warm-start original primary GNN epoch100 weights; optimizer RESET',
        original_epochs=ORIGINAL_EPOCHS, additional_epochs=args.epochs,
        total_epochs=ORIGINAL_EPOCHS+args.epochs, seed=SEED, arm=args.arm,
        objective='Original instance and identity-pair balanced BCE plus optional negative connectivity',
        coverage_weight=0., connectivity_weight=weight,
        connectivity_objective_sha256=sha(Path(__file__).with_name('g2_connectivity_objective.py')),
        optimizer=dict(name='AdamW', lr=.001, weight_decay=.0001, steps_per_frame=1, initialization='RESET'),
        run_kind=args.run_kind, planned_epochs=args.epochs,
        graph_policy='Every candidate and edge; no sampling or count truncation',
        endpoint_selection='Fixed endpoint; no validation/test images or labels read',
        production_eligible=False, decoder_changed=False,
        ignored_policy='Original BCE ignores preserved; connectivity may penalize ignored intermediate edges')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output/'training.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    saved = None
    initialization = output/'initialization.json'
    pending_initialization = dict(status='initializing', protocol=protocol)
    initialize = False
    if args.resume:
        if (output/'protocol.json').exists() and read(output/'protocol.json') != protocol:
            raise ValueError('Resume protocol differs')
        if (output/'latest.pt').exists():
            saved = torch.load(output/'latest.pt', map_location='cpu', weights_only=True)
            if saved['protocol_sha256'] != sha(output/'protocol.json'):
                raise ValueError('Checkpoint protocol binding differs')
            for field in ('source_hashes', 'training_frame_keys', 'architecture', 'feature_names', 'model_variant'):
                if saved[field] != protocol[field]:
                    raise ValueError('Resume checkpoint field differs: ' + field)
        elif initialization.exists() and read(initialization) == pending_initialization:
            # The marker is advanced before training can begin. Only this
            # exact unfinished initialization may rebuild its first snapshot.
            if (output/'status.json').exists() or (output/'completion.json').exists() or \
                    any(output.glob('epoch_*')):
                raise ValueError('Missing latest checkpoint with progress artifacts; refusing to reset')
            initialize = True
        else:
            raise ValueError('Missing latest checkpoint after initialization; refusing to reset')
    elif any(path.exists() for path in (output/'protocol.json', initialization, output/'latest.pt')):
        raise ValueError('Run already exists; use --resume')
    else:
        # Persist the exact bindings before publishing any run artifacts.
        dump(initialization, pending_initialization)
        initialize = True
    if initialize:
        if not (output/'protocol.json').exists():
            dump(output/'protocol.json', protocol)
        atomic_snapshot(args.normalizer, output/'normalizer.json')
        (output/'source_snapshot').mkdir(exist_ok=True)
        for index, path in enumerate(sorted(hashes)):
            atomic_snapshot(path, output/'source_snapshot'/f'{index:02}_{Path(path).name}')
    signal.signal(signal.SIGINT, stop_requested)
    signal.signal(signal.SIGTERM, stop_requested)
    epoch, next_frame, permutation, history, losses, elapsed = 1, 0, [], [], [], 0.
    if saved is not None:
        model.load_state_dict(saved['state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        torch.set_rng_state(saved['torch_rng_state'])
        epoch, next_frame, permutation, history, losses, elapsed = [saved[k] for k in
            ('next_epoch', 'next_frame_index', 'permutation', 'history', 'epoch_losses', 'compute_seconds')]
        if [h['epoch'] for h in history] != list(range(1, epoch)) or not 1 <= epoch <= args.epochs+1 or \
                (permutation and sorted(permutation) != list(range(len(keys)))) or \
                not 0 <= next_frame <= len(permutation) or len(losses) != next_frame:
            raise ValueError('Invalid resume progress')
        reads.update(saved.get('declared_data_reads', []))
        if history and next_frame == 0 and not permutation:
            atomic_snapshot(output/'latest.pt', output/f"epoch_{history[-1]['epoch']:03}.pt")

    def checkpoint():
        value = dict(schema='g2_uncapped_recall_checkpoint_v1', state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(), torch_rng_state=torch.get_rng_state(),
            architecture=ARCHITECTURE, feature_names=names, model_variant='g2', training_frame_keys=keys,
            normalizer_sha256=protocol['normalizer_sha256'], protocol_sha256=sha(output/'protocol.json'),
            source_hashes=hashes, next_epoch=epoch, next_frame_index=next_frame, permutation=permutation,
            history=history, epoch_losses=losses, compute_seconds=elapsed, production_eligible=False,
            original_epochs=ORIGINAL_EPOCHS, additional_epochs=args.epochs,
            initializer_sha256=args.initializer_sha256, declared_data_reads=sorted(reads))
        temporary = output/'latest.pt.tmp'
        torch.save(value, temporary)
        temporary.replace(output/'latest.pt')

    def status(state, key=None):
        dump(output/'status.json', dict(status=state, completed_epochs=len(history), active_epoch=epoch,
            completed_frames_in_epoch=next_frame, frames=len(keys), last_frame=key,
            compute_seconds=elapsed, declared_data_reads=sorted(reads), denied_reads=denied))

    checkpoint()
    dump(initialization, dict(status='checkpoint_published', protocol_sha256=sha(output/'protocol.json')))
    status('ready')
    while epoch <= args.epochs:
        if not permutation:
            permutation = torch.randperm(len(keys)).tolist()
        model.train()
        while next_frame < len(permutation):
            if STOP or (output/'STOP_REQUESTED').exists():
                checkpoint(); status('stopped_at_saved_frame'); return
            verify_hashes(hashes, 'Training source changed')
            verify_hashes(data_hashes, 'Bound initializer or manifest changed')
            key = keys[permutation[next_frame]]
            status('reading_frame', key)
            started = time.monotonic()
            sample = numeric_frame(entries[key], target_by_key[key], norm, names)
            optimizer.zero_grad(set_to_none=True)
            status('training_frame', key)
            values = monolithic_connectivity_backward(model, sample, weight)
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite training gradient')
            # Reject modifications during a forward before committing any step.
            verify_hashes(hashes, 'Training source changed')
            verify_hashes(data_hashes, 'Bound initializer or manifest changed')
            optimizer.step()
            next_frame += 1
            duration = time.monotonic()-started
            elapsed += duration
            losses.append(dict(key=key, **values, seconds=duration,
                candidates=len(sample['owner']), edges=len(sample['endpoints']), instances=sample['instances']))
            del sample
            gc.collect()
            checkpoint(); status('running', key)
        history.append(dict(epoch=epoch, mean_loss={k: float(np.mean([r[k] for r in losses]))
            for k in ('total', 'selection', 'relation', 'connectivity')}, compute_seconds=elapsed))
        dump(output/f'epoch_{epoch:03}_frames.json', losses)
        completed = epoch
        epoch += 1; next_frame = 0; permutation = []; losses = []
        checkpoint()
        atomic_snapshot(output/'latest.pt', output/f'epoch_{completed:03}.pt')
        status('running')
    endpoint = output/f'epoch_{args.epochs:03}.pt'
    dump(output/'completion.json', dict(status='completed', checkpoint=str(endpoint), checkpoint_sha256=sha(endpoint),
        completed_epochs=len(history), original_epochs=ORIGINAL_EPOCHS, additional_epochs=args.epochs,
        frames=len(keys), compute_seconds=elapsed, arm=args.arm, initializer_sha256=args.initializer_sha256,
        production_eligible=False, heldout_data_reads=0, declared_data_reads=sorted(reads), denied_reads=denied))
    status('completed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('initializer', 'inputs', 'targets', 'normalizer', 'reference-protocol', 'out'):
        parser.add_argument('--'+field, type=Path, required=True)
    parser.add_argument('--initializer-sha256', required=True)
    parser.add_argument('--initializer-protocol', type=Path)
    parser.add_argument('--runtime-root', type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument('--arm', choices=('control', 'connectivity'), required=True)
    parser.add_argument('--run-kind', choices=('primary', 'benchmark'), default='primary')
    parser.add_argument('--epochs', type=int, default=ADDITIONAL_EPOCHS)
    parser.add_argument('--keys', nargs='+')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
