#!/usr/bin/env python3
"""Replay complete numeric image graphs with bound research checkpoints.

Every node and edge reaches the frozen model and decoder. Chunk sizes control
working memory only. This tool reads no targets, evaluates no GT, and does not
exercise the production domain gate or shape fitter.
"""
from __future__ import annotations
import argparse
import csv
import gc
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

sys.dont_write_bytecode = True
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
import numpy as np
import torch
from g2_numeric_feature_store import load_graph
from stream_g2_recall_inference import chunked_forward

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT/'C++/runtime/cell_lumen_g2_expanded108_s300r300'
ARCHITECTURE = dict(node_dim=27, frame_dim=19, edge_dim=156, width=32, rounds=2)
HEADS = ('foreground', 'residual', 'quality', 'selection', 'affinity', 'ownership')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    encoded = (json.dumps(value, indent=2, allow_nan=False)+'\n').encode()
    temporary = Path(str(path)+'.tmp')
    temporary.write_bytes(encoded)
    temporary.replace(path)
    return hashlib.sha256(encoded).hexdigest()


class ImageReadGuard:
    """Exact data allowlist, including lossless zlib chunks and own scratch.

    The audit hook is disabled on context exit so tests can use isolated guards.
    Imports remain allowed; imported code is independently hash checked.
    """
    SUFFIXES = {'.csv', '.gz', '.json', '.npz', '.npy', '.pt', '.tif', '.tiff',
                '.zlib', '.txt', '.yaml', '.yml', '.h5', '.hdf5', '.pkl'}

    def __init__(self, paths):
        self.allowed = {str(Path(p).resolve()) for p in paths}
        self.reads, self.denied = set(), []
        self.active = False

    def add(self, *paths):
        self.allowed.update(str(Path(p).resolve()) for p in paths)

    def audit(self, event, args):
        if not self.active or event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path, mode, flags = args
        reading = ('r' in mode or '+' in mode) if isinstance(mode, str) else \
            (flags & os.O_RDWR or not flags & os.O_WRONLY)
        resolved = Path(os.fsdecode(path)).resolve()
        value = str(resolved)
        if not reading or (resolved.suffix.lower() not in self.SUFFIXES and value not in self.allowed):
            return
        if value not in self.allowed:
            self.denied.append(value)
            raise RuntimeError('Undeclared image-only data read: '+value)
        self.reads.add(value)

    def __enter__(self):
        sys.addaudithook(self.audit)
        self.active = True
        return self

    def __exit__(self, *_):
        self.active = False


def normalize(values, kind, normalizer):
    """Same float32 arithmetic as frozen training, without clipping."""
    stats = normalizer['statistics'][kind]
    mean, scale = (np.asarray(stats[k], np.float32) for k in ('mean', 'scale'))
    if mean.shape != (values.shape[-1],) or scale.shape != mean.shape or \
            not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid normalization statistics: '+kind)
    output = ((values-mean)/scale).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite normalized feature: '+kind)
    return output


def validate_manifest(manifest, keys=None):
    if manifest.get('status') != 'completed' or manifest.get('no_gt_inputs') is not True or \
            manifest.get('gt_annotation_reads') != 0:
        raise ValueError('A sealed complete image-only manifest is required')
    frames = manifest['frames']
    actual = [f['key'] for f in frames]
    if not actual or len(actual) != len(set(actual)) or \
            any(not isinstance(k, str) or Path(k).name != k or k in ('.', '..') for k in actual):
        raise ValueError('Invalid or duplicate frame keys')
    if sorted(actual) != sorted(manifest['selected_keys']) or \
            manifest['expected_frames'] != len(actual) or manifest['completed_frames'] != len(actual):
        raise ValueError('Incomplete declared frame scope')
    if keys is not None and (len(keys) != len(set(keys)) or set(keys) != set(actual)):
        raise ValueError('Keys must exactly match the sealed manifest; prepare a separate subset manifest')
    forbidden = {'annotations', 'gt_count', 'targets', 'targets_npz', 'instance_index', 'node_gt_owner'}
    for frame in frames:
        if forbidden.intersection(frame):
            raise ValueError('Annotation or target field in image input')
        if frame.get('storage_format') != 'g2_lossless_numeric_graph_v1':
            raise ValueError('Expected lossless numeric graph')
        if frame['node_feature_names'] != manifest['feature_names']['node'] or \
                frame['edge_feature_names'] != manifest['feature_names']['edge']:
            raise ValueError('Feature order differs from sealed manifest')
    names = manifest['feature_names']
    if [len(names[k]) for k in ('node', 'frame', 'edge')] != [27, 19, 156] or any(
            not name.startswith('f_') or any(s in name.lower() for s in ('target', 'annotation'))
            for group in names.values() for name in group):
        raise ValueError('Invalid feature names')
    return frames


def validate_checkpoint(checkpoint, protocol, reference, normalizer, manifest,
                        protocol_sha, normalizer_sha, reference_sha, run_kind):
    if checkpoint.get('schema') != 'g2_uncapped_recall_checkpoint_v1' or \
            protocol.get('schema') != 'g2_uncapped_training_v1':
        raise ValueError('Unsupported checkpoint or training protocol schema')
    if checkpoint['protocol_sha256'] != protocol_sha or protocol['reference_protocol_sha256'] != reference_sha:
        raise ValueError('Checkpoint or reference protocol hash differs')
    if checkpoint['normalizer_sha256'] != normalizer_sha or protocol['normalizer_sha256'] != normalizer_sha or \
            reference['normalizer_sha256'] != normalizer_sha:
        raise ValueError('Frozen normalizer hash differs')
    for field in ('architecture', 'model_variant', 'feature_names', 'training_frame_keys', 'source_hashes'):
        if checkpoint[field] != protocol[field]:
            raise ValueError('Checkpoint protocol field differs: '+field)
    if checkpoint['architecture'] != ARCHITECTURE or checkpoint['feature_names'] != manifest['feature_names'] or \
            reference['feature_names'] != manifest['feature_names']:
        raise ValueError('Architecture or feature order differs')
    training = checkpoint['training_frame_keys']
    expected = reference['splits']['train']
    if not training or len(set(training)) != len(training) or not set(training) <= set(expected) or \
            normalizer['training_keys'] != expected:
        raise ValueError('Training and normalization scope cannot be verified')
    if run_kind != protocol['run_kind'] or run_kind not in ('benchmark', 'primary'):
        raise ValueError('Explicit run kind must match checkpoint training protocol')
    if run_kind == 'primary' and sorted(training) != sorted(expected):
        raise ValueError('Primary checkpoint lacks the full reference training scope')
    if run_kind == 'benchmark' and not set(manifest['selected_keys']) <= set(training):
        raise ValueError('Benchmark replay is restricted to its declared training frames')
    history = checkpoint['history']
    if not history or [h['epoch'] for h in history] != list(range(1, len(history)+1)) or \
            checkpoint['next_epoch'] != len(history)+1 or checkpoint['next_frame_index'] != 0 or \
            checkpoint['permutation'] or checkpoint['epoch_losses']:
        raise ValueError('Replay requires a completed epoch boundary, not a partial training frame')
    if len(history) > protocol['planned_epochs']:
        raise ValueError('Checkpoint epoch exceeds declared endpoint')
    if checkpoint.get('production_eligible') is not False or protocol.get('decoder_changed') is not False:
        raise ValueError('Unsupported deployment or decoder claim')
    return len(history)


def verify_bound_sources(checkpoint, runtime):
    """Require exact source bytes for executed model, decoder and numeric loader."""
    paths = [runtime/'cell_lumen_selection_v2/model.py', runtime/'cell_lumen_selection_v2/decode.py',
             Path(__file__).with_name('g2_numeric_feature_store.py')]
    variant = checkpoint['model_variant']
    if variant == 'proposal_context_ablation_v1':
        paths.append(Path(__file__).with_name('g2_proposal_context_ablation.py'))
    elif variant != 'g2':
        raise ValueError('Unsupported model variant')
    sources = checkpoint['source_hashes']
    for path in paths:
        if sha(path) != sources.get(str(path.resolve())):
            raise ValueError('Executed source differs from checkpoint: '+str(path))
    if variant != 'g2' and sha(paths[-1]) != checkpoint.get('variant_source_sha256'):
        raise ValueError('Variant source differs')
    return {str(p.resolve()): sha(p) for p in paths}


@torch.inference_mode()
def independent_forward(model, x, context, edge_features, endpoints, chunk_rows):
    """Exact independent architecture with bounded relation-head storage."""
    from g2_proposal_context_ablation import _masked
    if model.training or chunk_rows < 1:
        raise ValueError('Inference needs eval mode and a positive chunk size')
    if x.dtype != torch.float32 or context.dtype != torch.float32 or endpoints.dtype != torch.int64 or \
            x.device.type != 'cpu' or context.device.type != 'cpu' or endpoints.device.type != 'cpu':
        raise ValueError('CPU float32 features and int64 endpoints are required')
    if x.shape != (len(x), 27) or not len(x) or context.shape != (19,) or \
            endpoints.shape != (len(edge_features), 2) or edge_features.shape[1] != 156:
        raise ValueError('Invalid graph dimensions')
    if len(endpoints) and (endpoints.min() < 0 or endpoints.max() >= len(x)):
        raise ValueError('Invalid graph endpoint')
    x = _masked(x, 'node_features')
    context = _masked(context, 'frame_features')
    z = model.node(x)
    c = model.context(torch.cat([z.new_zeros(2*model.width), context]))
    nodes = torch.cat([z, c.expand(len(z), -1), x], 1)
    scores = {k: getattr(model, k)(nodes).flatten() for k in HEADS[:4]}
    scores.update({k: x.new_empty(len(endpoints)) for k in HEADS[4:]})
    for start in range(0, len(endpoints), chunk_rows):
        stop = min(start+chunk_rows, len(endpoints))
        values = np.asarray(edge_features[start:stop])
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError('Invalid normalized edge feature')
        e = model.edge(_masked(torch.from_numpy(np.array(values, copy=True)), 'edge_features'))
        a, b = endpoints[start:stop].T
        pairs = torch.cat([(z[a]+z[b])/2, torch.abs(z[a]-z[b]), e, c.expand(len(e), -1)], 1)
        for name in HEADS[4:]:
            scores[name][start:stop] = getattr(model, name)(pairs).flatten()
    return scores


def load_numeric(entry, names, normalizer, scratch, guard=None):
    if entry['node_feature_names'] != names['node'] or entry['edge_feature_names'] != names['edge']:
        raise ValueError('Frame feature order differs')
    spec = read(entry['edge_store'])
    if spec['array_sha256'] != entry['edge_array_sha256']:
        raise ValueError('Canonical edge array binding differs')
    if guard:
        guard.add(scratch)
    data = load_graph(entry, edge_scratch=scratch)
    edge = data['edge_features']
    for start in range(0, len(edge), 8192):
        edge[start:start+8192] = normalize(edge[start:start+8192], 'edge_features', normalizer)
    edge.flush()
    for kind in ('node_features', 'frame_features'):
        data[kind] = normalize(data[kind], kind, normalizer)
    return data


def read_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', newline='') as stream:
        return list(csv.DictReader(stream))


def decode_complete(nodes, scores, endpoints, baseline):
    from cell_lumen_selection_v2.decode import decode, full_fg_groups
    try:
        return decode(nodes, scores['selection'], scores['affinity'], scores['ownership'], endpoints, baseline)
    except ValueError as error:
        # decode has already validated provenance before its empty-result error.
        if str(error) != 'No selected nuclei' or np.any(scores['selection'] > 0):
            raise
        _, stats = full_fg_groups(scores['selection'], np.minimum(scores['affinity'], scores['ownership']), endpoints)
        stats['empty_selection'] = True
        rejected = [dict(original_row=int(row['original_row_1based']), candidate_id=int(row['candidate_id']),
                         selection_logit=float(scores['selection'][i]), reason='selection_nonpositive')
                    for i, row in enumerate(nodes) if int(row['is_original'])]
        return [], rejected, stats


def replay(args):
    started = time.monotonic()
    torch.set_num_threads(1)
    protocol_path = args.protocol or args.checkpoint.parent/'protocol.json'
    initial = [args.manifest, args.checkpoint, args.normalizer, protocol_path]
    output = args.output.resolve()
    if any(output.is_relative_to(ROOT/p) for p in ('C++/runtime', 'C++/config')):
        raise ValueError('Research output cannot replace stable runtime/config')
    with ImageReadGuard(initial) as guard:
        hashes = {str(p.resolve()): sha(p) for p in initial}
        manifest, normalizer, protocol = map(read, (args.manifest, args.normalizer, protocol_path))
        frames = validate_manifest(manifest, args.keys)
        reference_path = Path(protocol['reference_protocol'])
        guard.add(reference_path)
        reference_sha = sha(reference_path)
        reference = read(reference_path)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        epoch = validate_checkpoint(checkpoint, protocol, reference, normalizer, manifest,
            hashes[str(protocol_path.resolve())], hashes[str(args.normalizer.resolve())], reference_sha, args.run_kind)
        sources = verify_bound_sources(checkpoint, args.runtime.resolve())
        for path in (Path(__file__), Path(__file__).with_name('stream_g2_recall_inference.py')):
            sources[str(path.resolve())] = sha(path)
        sys.path.insert(0, str(args.runtime.resolve()))
        from cell_lumen_selection_v2.model import SelectionModel
        if checkpoint['model_variant'] == 'g2':
            model = SelectionModel(**checkpoint['architecture'])
        else:
            from g2_proposal_context_ablation import ProposalContextAblation, validate_variant_metadata
            validate_variant_metadata(checkpoint.get('variant_metadata'))
            if checkpoint['variant_metadata'] != protocol.get('variant_metadata') or \
                    checkpoint['variant_source_sha256'] != protocol.get('variant_source_sha256'):
                raise ValueError('Variant protocol binding differs')
            model = ProposalContextAblation(**checkpoint['architecture'])
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        model.eval()
        for entry in frames:
            guard.add(*(entry[k] for k in ('node_csv', 'node_features_npy', 'edge_endpoints_npy',
                                          'edge_store', 'current_baseline_csv', 'raw')))
            if sha(entry['edge_store']) != entry['edge_sha256']:
                raise ValueError('Changed edge store')
            store = Path(entry['edge_store'])
            for chunk in read(store)['chunks']:
                path = store.parent/chunk['file']
                if path.parent.resolve() != store.parent.resolve():
                    raise ValueError('Unsafe feature chunk path')
                guard.add(path)
        output.mkdir(parents=True, exist_ok=False)
        results = []
        for entry in frames:
            frame_started = time.monotonic()
            for path, digest in sources.items():
                if sha(path) != digest:
                    raise ValueError('Inference source changed during replay: '+path)
            for path_key, digest_key in [('raw', 'raw_sha256'), ('current_baseline_csv', 'current_baseline_sha256')]:
                if sha(entry[path_key]) != entry[digest_key]:
                    raise ValueError('Image/baseline binding differs: '+path_key)
            target = output/entry['key']
            target.mkdir()
            with tempfile.TemporaryDirectory(prefix='normalized_edges_', dir=target) as scratch_dir:
                data = load_numeric(entry, manifest['feature_names'], normalizer,
                                    Path(scratch_dir)/'edges.npy', guard)
                x, context = [torch.from_numpy(data[k]) for k in ('node_features', 'frame_features')]
                endpoints = torch.from_numpy(np.array(data['edge_endpoints'], copy=True))
                forward = chunked_forward if checkpoint['model_variant'] == 'g2' else independent_forward
                tensors = forward(model, x, context, data['edge_features'], endpoints, args.edge_chunk_rows)
                scores = {k: tensors[k].numpy().copy() for k in HEADS}
                if any(not np.isfinite(v).all() for v in scores.values()):
                    raise ValueError('Nonfinite model score')
                nodes, baseline = read_rows(entry['node_csv']), read_rows(entry['current_baseline_csv'])
                groups, rejected, stats = decode_complete(nodes, scores, data['edge_endpoints'], baseline)
                buffer = io.BytesIO()
                binding = {k: entry[k] for k in ('node_sha256', 'node_features_sha256', 'edge_endpoints_sha256',
                                                'edge_sha256', 'edge_array_sha256', 'current_baseline_sha256')}
                np.savez_compressed(buffer, **{k: scores[k] for k in ('selection', 'affinity', 'ownership')},
                    candidate_ids=data['candidate_ids'], endpoints=data['edge_endpoints'],
                    manifest_sha256=hashes[str(args.manifest.resolve())],
                    checkpoint_sha256=hashes[str(args.checkpoint.resolve())], **binding)
                encoded = buffer.getvalue()
                (target/'scores.npz').write_bytes(encoded)
                score_sha = hashlib.sha256(encoded).hexdigest()
                edge = data.pop('edge_features')
                edge._mmap.close()
                del edge, data, tensors, x, context, endpoints
                gc.collect()
            document = dict(key=entry['key'], groups=groups, rejected=rejected, stats=stats,
                baseline_count=len(baseline), raw=entry['raw'], raw_sha256=entry['raw_sha256'], **binding,
                candidates=entry['candidates'], edges=entry['edges'], gt_reads=0, model_forward_calls=1,
                logical_full_graph_passes=1, edge_chunk_rows=args.edge_chunk_rows,
                model_variant=checkpoint['model_variant'], domain_gate_applied=False,
                geometry='Centers only in raw x,y,z; shapes not evaluated here.', scores_sha256=score_sha,
                seconds=time.monotonic()-frame_started)
            prediction_path = target/'prediction.json'
            prediction_sha = write_json(prediction_path, document)
            results.append(dict(key=entry['key'], prediction=str(prediction_path), sha256=prediction_sha,
                scores=str(target/'scores.npz'), scores_sha256=score_sha, count=len(groups)))
            print(json.dumps(dict(key=entry['key'], candidates=entry['candidates'], edges=entry['edges'],
                                  output_groups=len(groups), seconds=document['seconds'])), flush=True)
        for path, digest in hashes.items():
            if sha(path) != digest:
                raise ValueError('Sealed replay input changed: '+path)
        if sha(reference_path) != reference_sha:
            raise ValueError('Reference protocol changed')
        receipt = dict(schema='g2_recall_image_only_prediction_v1', status='completed', frames=results,
            checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=hashes[str(args.checkpoint.resolve())],
            normalizer=str(args.normalizer.resolve()), normalizer_sha256=hashes[str(args.normalizer.resolve())],
            manifest=str(args.manifest.resolve()), manifest_sha256=hashes[str(args.manifest.resolve())],
            protocol=str(protocol_path.resolve()), protocol_sha256=hashes[str(protocol_path.resolve())],
            reference_protocol=str(reference_path.resolve()), reference_protocol_sha256=reference_sha,
            model_epoch=epoch, trained_frame_keys=checkpoint['training_frame_keys'], training_keys_verified=True,
            normalizer_training_keys=normalizer['training_keys'], run_kind=args.run_kind,
            model_variant=checkpoint['model_variant'], selected_keys=[e['key'] for e in frames],
            source_hashes=sources, training_source_hashes=checkpoint['source_hashes'], gt_reads=0,
            denied_reads=guard.denied, declared_data_reads=sorted(guard.reads), seconds=time.monotonic()-started,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
            production_eligible=False, decoder_changed=False, graph_policy='Every declared node and edge; no count truncation',
            scope='Complete frozen image graph replay; no domain gate, shape fitting or accuracy evaluation.')
        if guard.denied:
            raise ValueError('Denied data reads occurred')
        write_json(output/'prediction_index.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'checkpoint', 'normalizer', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--protocol', type=Path, help='Default: protocol.json beside checkpoint')
    parser.add_argument('--runtime', type=Path, default=RUNTIME)
    parser.add_argument('--run-kind', choices=('primary', 'benchmark'), required=True)
    parser.add_argument('--keys', nargs='+', help='Must exactly equal sealed manifest scope')
    parser.add_argument('--edge-chunk-rows', type=int, default=4096)
    args = parser.parse_args()
    if args.edge_chunk_rows < 1:
        parser.error('Edge chunk rows must be positive')
    replay(args)


if __name__ == '__main__':
    main()
