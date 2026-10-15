#!/usr/bin/env python3
"""Run research G2 weights on frozen image graphs, without annotation reads.

This evaluates learned selection and grouping only. It does not claim a native
deployment, domain eligibility, shape fitting, or a stable release.
"""
from pathlib import Path
import argparse
import builtins
import hashlib
import io
import json
import os
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'C++/runtime/cell_lumen_g2_expanded108_s300r300'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def guard_data_reads(allowed):
    """Allow declared model/image data only; imports may still read code files."""
    allowed = {str(Path(p).resolve()) for p in allowed}
    reads, denied = set(), []
    original_open, original_io, original_os = builtins.open, io.open, os.open

    def check(file, mode='r'):
        if not isinstance(file, (str, bytes, os.PathLike)):
            return
        if 'r' not in str(mode) and '+' not in str(mode):
            return
        path = Path(os.fsdecode(file)).resolve()
        # All data access must be declared; normal Python import code is allowed.
        if path.suffix in {'.csv', '.gz', '.json', '.npz', '.npy', '.pt', '.tif', '.tiff'}:
            if str(path) not in allowed:
                denied.append(str(path))
                raise RuntimeError('Undeclared data read: ' + str(path))
            reads.add(str(path))

    def opened(file, mode='r', *a, **kw):
        check(file, mode)
        return original_open(file, mode, *a, **kw)

    def io_opened(file, mode='r', *a, **kw):
        check(file, mode)
        return original_io(file, mode, *a, **kw)

    def os_opened(file, flags, *a, **kw):
        if flags & os.O_RDWR or not flags & os.O_WRONLY:
            check(file)
        return original_os(file, flags, *a, **kw)

    builtins.open, io.open, os.open = opened, io_opened, os_opened
    return reads, denied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--normalizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, default=RUNTIME)
    parser.add_argument('--keys', nargs='*', help='Optional raw frame key subset, never GT IDs.')
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime))
    from cell_lumen_neural_stage.common import load_inputs, normalize, read_csv
    from cell_lumen_selection_v2.model import SelectionModel
    from cell_lumen_selection_v2.decode import decode
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest = json.loads(args.manifest.read_text())
    frames = manifest['frames']
    if args.keys:
        frames = [f for f in frames if f['key'] in args.keys]
        assert {f['key'] for f in frames} == set(args.keys)
    assert len(frames) == len({f['key'] for f in frames}) and frames
    allowed = [args.manifest, args.checkpoint, args.normalizer]
    for entry in frames:
        assert not {'annotations', 'gt_count', 'targets', 'instance_index'}.intersection(entry)
        allowed.extend([entry['node_csv'], entry['edge_csv'], entry['current_baseline_csv']])
    source_hashes = {n: sha(args.runtime/'cell_lumen_selection_v2'/n) for n in ['model.py', 'decode.py']}
    source_hashes['common.py'] = sha(args.runtime/'cell_lumen_neural_stage/common.py')
    source_hashes['predict_g2_recall_model.py'] = sha(__file__)
    checkpoint_sha, norm_sha, manifest_sha = map(sha, [args.checkpoint, args.normalizer, args.manifest])
    reads, denied = guard_data_reads(allowed)
    normalizer = json.loads(args.normalizer.read_text())
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('normalizer_sha256'):
        assert checkpoint['normalizer_sha256'] == norm_sha
    training_keys_verified = checkpoint.get('schema') == 'g2_recall_checkpoint_v1'
    if training_keys_verified:
        assert checkpoint['training_frame_keys'] == normalizer['training_keys']
        assert checkpoint['feature_names'] == manifest['feature_names']
    dimensions = (len(frames[0]['node_feature_names']), len(frames[0]['frame_features']), len(frames[0]['edge_feature_names']))
    assert dimensions == (27, 19, 156)
    variant = checkpoint.get('model_variant', 'g2')
    if variant == 'proposal_context_ablation_v1':
        variant_path = Path(__file__).with_name('g2_proposal_context_ablation.py')
        variant_sha = sha(variant_path)
        if variant_sha != checkpoint.get('variant_source_sha256'):
            raise ValueError('Research model variant source differs from trained checkpoint')
        from g2_proposal_context_ablation import ProposalContextAblation, validate_variant_metadata
        validate_variant_metadata(checkpoint.get('variant_metadata'))
        model = ProposalContextAblation(*dimensions)
        source_hashes[variant_path.name] = variant_sha
    elif variant == 'g2':
        model = SelectionModel(*dimensions)
    else:
        raise ValueError('Unsupported research model variant')
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    start = time.time()
    for entry in frames:
        assert sha(entry['current_baseline_csv']) == entry['current_baseline_sha256']
        data = normalize(load_inputs(entry), normalizer)
        nodes, baseline = read_csv(entry['node_csv']), read_csv(entry['current_baseline_csv'])
        with torch.no_grad():
            prediction = model(*(torch.from_numpy(data[k]) for k in
                                 ['node_features', 'frame_features', 'edge_features', 'edge_endpoints']))
        scores = {k: prediction[k].numpy() for k in ['selection', 'affinity', 'ownership']}
        assert all(np.isfinite(v).all() for v in scores.values())
        if np.any(scores['selection'] > 0):
            groups, rejected, stats = decode(nodes, scores['selection'], scores['affinity'], scores['ownership'], data['edge_endpoints'], baseline)
        else:
            groups, rejected, stats = [], [], {'retained_candidates': 0, 'empty_selection': True}
        target = args.output/entry['key']
        target.mkdir()
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **scores, candidate_ids=data['candidate_ids'], endpoints=data['edge_endpoints'])
        score_bytes = buffer.getvalue()
        (target/'scores.npz').write_bytes(score_bytes)
        document = dict(key=entry['key'], groups=groups, rejected=rejected, stats=stats,
                        baseline_count=len(baseline), raw=entry['raw'], raw_sha256=entry['raw_sha256'],
                        node_sha256=entry['node_sha256'], edge_sha256=entry['edge_sha256'],
                        gt_reads=0, model_forward_calls=1, domain_gate_applied=False,
                        geometry='Centers only in raw x,y,z; shapes not evaluated here.')
        prediction_path = target/'prediction.json'
        prediction_path.write_text(json.dumps(document, indent=2)+'\n')
        # Hash written bytes without reading undeclared output through the guard.
        prediction_hash = hashlib.sha256((json.dumps(document, indent=2)+'\n').encode()).hexdigest()
        results.append(dict(key=entry['key'], prediction=str(prediction_path.resolve()), sha256=prediction_hash,
                            scores=str((target/'scores.npz').resolve()),
                            scores_sha256=hashlib.sha256(score_bytes).hexdigest(), count=len(groups)))
        print(entry['key'], len(baseline), '->', len(groups), flush=True)
    receipt = dict(schema='g2_recall_image_only_prediction_v1', frames=results,
                   checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_sha,
                   normalizer=str(args.normalizer.resolve()), normalizer_sha256=norm_sha,
                   manifest=str(args.manifest.resolve()), manifest_sha256=manifest_sha,
                   model_epoch=checkpoint.get('epoch'), trained_frame_keys=checkpoint.get('training_frame_keys', []),
                   training_keys_verified=training_keys_verified,
                   source_hashes=source_hashes, gt_reads=0, denied_reads=denied,
                   declared_data_reads=sorted(reads), seconds=time.time()-start,
                   scope='Frozen raw feature graph replay. Domain gate and shape fit are not exercised.')
    if variant != 'g2':
        receipt['model_variant'] = variant
    (args.output/'prediction_index.json').write_text(json.dumps(receipt, indent=2)+'\n')
    assert not denied


if __name__ == '__main__':
    main()
