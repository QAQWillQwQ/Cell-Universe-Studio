#!/usr/bin/env python3
"""Research comparator: signed weighted grouping of frozen G2 model scores.

Greedy additive edge contraction (GAEC) starts with selected-node singletons
and merges the pair with greatest positive sum of observed cross-group logits.
The objective is the sum of min(affinity, ownership) over observed edges whose
endpoints share a group. Unobserved edges are neutral, not negative evidence.
This reaches only a local optimum against further pair merges, not a global
optimum or an optimum allowing splits. Correlated or uncalibrated edge scores
may produce false merges. This probe is not a deployed segmentation method.

Selection, arithmetic centers and original-row bindings are unchanged. No GT,
training targets, model forward or geometry fitting is read or run here.
"""

from pathlib import Path
import argparse
import builtins
from contextlib import contextmanager
import csv
import gzip
import hashlib
import heapq
import io
import json
import math
import os
import time
import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_scores(selection, affinity, ownership, endpoints, candidate_ids):
    selection = np.asarray(selection).reshape(-1)
    affinity, ownership = np.asarray(affinity).reshape(-1), np.asarray(ownership).reshape(-1)
    endpoints, ids = np.asarray(endpoints), np.asarray(candidate_ids)
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('Edges require integer row endpoint pairs')
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(set(ids.tolist())) != len(ids) or np.any(ids < 0):
        raise ValueError('Invalid candidate IDs')
    if len(selection) != len(ids) or len(affinity) != len(endpoints) or len(ownership) != len(endpoints):
        raise ValueError('Score dimensions differ')
    if not all(np.isfinite(values).all() for values in (selection, affinity, ownership)):
        raise ValueError('Nonfinite model scores')
    if len(endpoints) and (endpoints.min() < 0 or endpoints.max() >= len(ids)):
        raise ValueError('Invalid edge endpoint')
    if np.any(endpoints[:, 0] == endpoints[:, 1]):
        raise ValueError('Self edges are not grouping evidence')
    return selection, np.minimum(affinity, ownership).astype(np.float64), endpoints, ids


def partition_objective(groups, weights, endpoints, active):
    """Verify a complete positive-node partition before computing its score."""
    owner = np.full(len(active), -1, dtype=np.int64)
    for index, group in enumerate(groups):
        if not group or len(set(group)) != len(group):
            raise ValueError('Empty or repeated group members')
        rows = np.asarray(group, dtype=np.int64)
        if rows.min() < 0 or rows.max() >= len(active) or np.any(owner[rows] >= 0) or not active[rows].all():
            raise ValueError('Groups overlap or include unselected nodes')
        owner[rows] = index
    if not np.array_equal(owner >= 0, active):
        raise ValueError('Selected candidate lost during grouping')
    pair_active = active[endpoints[:, 0]] & active[endpoints[:, 1]]
    same = pair_active & (owner[endpoints[:, 0]] == owner[endpoints[:, 1]])
    return math.fsum(float(v) for v in weights[same])


def gaec_groups(selection, affinity, ownership, endpoints, candidate_ids):
    selection, weights, endpoints, ids = checked_scores(selection, affinity, ownership, endpoints, candidate_ids)
    active = selection > 0
    members = {int(ids[row]): [int(row)] for row in np.flatnonzero(active)}
    adjacency = {root: {} for root in members}
    versions = dict.fromkeys(members, 0)
    observed = {}
    pair_active = active[endpoints[:, 0]] & active[endpoints[:, 1]]
    for (i, j), weight in zip(endpoints[pair_active], weights[pair_active]):
        a, b = sorted((int(ids[i]), int(ids[j])))
        observed.setdefault((a, b), []).append(float(weight))
    queue = []
    for (a, b), values in sorted(observed.items()):
        weight = math.fsum(sorted(values))
        adjacency[a][b] = adjacency[b][a] = weight
        if weight > 0:
            heapq.heappush(queue, (-weight, a, b, 0, 0))
    gains = []
    while queue:
        negative_gain, a, b, va, vb = heapq.heappop(queue)
        if a not in members or b not in members or versions[a] != va or versions[b] != vb:
            continue
        gain = adjacency[a].get(b, 0.)
        if gain != -negative_gain or gain <= 0:
            raise AssertionError('Heap and current cluster weights disagree')
        gains.append(gain)
        neighbors = (adjacency[a].keys() | adjacency[b].keys()) - {a, b}
        updates = {c: math.fsum((adjacency[a].get(c, 0.), adjacency[b].get(c, 0.)))
                   for c in sorted(neighbors)}
        members[a].extend(members.pop(b))
        versions[a] += 1
        adjacency.pop(b)
        adjacency[a] = updates
        for c, weight in updates.items():
            adjacency[c].pop(b, None)
            adjacency[c][a] = weight
            if weight > 0:
                left, right = sorted((a, c))
                heapq.heappush(queue, (-weight, left, right, versions[left], versions[right]))
    groups = [sorted(rows) for _, rows in sorted(members.items())]
    objective = partition_objective(groups, weights, endpoints, active)
    if not math.isclose(objective, math.fsum(gains), rel_tol=1e-12, abs_tol=1e-9):
        raise AssertionError('Merge gains disagree with original edge objective')
    remaining = max((v for edges in adjacency.values() for v in edges.values()), default=0.)
    if remaining > 0:
        raise AssertionError('A profitable pair merge remains')
    stats = dict(retained_candidates=int(active.sum()),
                 positive_edges=int((pair_active & (weights > 0)).sum()),
                 negative_edges=int((pair_active & (weights <= 0)).sum()),
                 additive_merges=len(gains), weighted_objective=objective,
                 maximum_remaining_cross_group_weight=remaining,
                 merge_local_optimum=True, global_optimum_claimed=False)
    return groups, stats


def render_groups(nodes, baseline, selection, groups):
    """Keep frozen decode's binding, representative and arithmetic mean rules."""
    ids = [int(n['candidate_id']) for n in nodes]
    points = np.array([[float(n[k]) for k in 'xyz'] for n in nodes], dtype=float).reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError('Invalid candidate coordinates')
    bindings = []
    for node, point in zip(nodes, points):
        original, row = int(node['is_original']), int(node['original_row_1based'])
        if original not in (0, 1) or bool(row > 0) != bool(original):
            raise ValueError('Invalid source binding')
        if original:
            if row > len(baseline):
                raise ValueError('Original row outside baseline')
            expected = [float(format(float(baseline[row - 1][k]), '.9g')) for k in 'xyz']
            if list(point) != expected:
                raise ValueError('Original center differs from baseline')
        bindings.append(row if original else 0)
    if sorted(row for row in bindings if row) != list(range(1, len(baseline) + 1)):
        raise ValueError('Every baseline row must bind exactly once')
    output, kept = [], set()
    for index, group in enumerate(groups, 1):
        representative = max(group, key=lambda row: (float(selection[row]), -ids[row]))
        center = points[group].mean(0)
        originals = sorted(bindings[row] for row in group if bindings[row])
        kept.update(originals)
        output.append(dict(output_row=index, kind='selected_group', name=f'selected_candidate_{ids[representative]}',
                           candidate_ids=[ids[row] for row in group], candidate_centers=points[group].tolist(),
                           candidate_original_rows=[bindings[row] for row in group], original_rows=originals,
                           x=float(center[0]), y=float(center[1]), z=float(center[2]),
                           representative_candidate_id=ids[representative]))
    rejected = [dict(original_row=row, candidate_id=ids[i], selection_logit=float(selection[i]), reason='selection_nonpositive')
                for i, row in enumerate(bindings) if row and row not in kept] if groups else []
    if any(row['selection_logit'] > 0 for row in rejected):
        raise ValueError('Positive original rejected')
    return output, rejected


@contextmanager
def data_read_guard(allowed):
    allowed = {str(Path(p).resolve()) for p in allowed}
    reads, denied = set(), []
    original_open, original_io, original_os = builtins.open, io.open, os.open
    original_path_open = Path.open
    def check(file, mode='r'):
        if not isinstance(file, (str, bytes, os.PathLike)) or ('r' not in str(mode) and '+' not in str(mode)):
            return
        path = Path(os.fsdecode(file)).resolve()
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
    def path_opened(self, mode='r', *a, **kw):
        # Python 3.10 Path uses a cached accessor that bypasses io.open.
        check(self, mode)
        return original_path_open(self, mode, *a, **kw)
    builtins.open, io.open, os.open = opened, io_opened, os_opened
    Path.open = path_opened
    try:
        yield reads, denied
    finally:
        builtins.open, io.open, os.open = original_open, original_io, original_os
        Path.open = original_path_open


def read_csv(path):
    with (gzip.open(path, 'rt', newline='') if str(path).endswith('.gz') else open(path, newline='')) as stream:
        return list(csv.DictReader(stream))


def frame_map(frames):
    result = {f['key']: f for f in frames}
    if not frames or len(result) != len(frames):
        raise ValueError('Empty or duplicate frame keys')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True, help='Frozen prediction_index.json with score hashes')
    parser.add_argument('--manifest', type=Path, required=True, help='Original raw image graph manifest')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--keys', nargs='+', help='Explicit diagnostic subset of image frame keys')
    args = parser.parse_args()
    # These two explicitly provided inventories contain no GT annotations.
    with data_read_guard([args.predictions, args.manifest]) as (inventory_reads, _):
        parent_sha, manifest_sha = sha(args.predictions), sha(args.manifest)
        parent, manifest = json.loads(args.predictions.read_text()), json.loads(args.manifest.read_text())
    if parent['gt_reads'] != 0 or parent['denied_reads'] or parent['manifest_sha256'] != manifest_sha:
        raise ValueError('Parent image-only score provenance mismatch')
    runs, frames = frame_map(parent['frames']), frame_map(manifest['frames'])
    keys = sorted(frames if args.keys is None else args.keys)
    if len(set(keys)) != len(keys) or not set(keys) <= runs.keys() or not set(keys) <= frames.keys():
        raise ValueError('Requested frame scope differs from available frozen scores')
    if args.keys is None and runs.keys() != frames.keys():
        raise ValueError('Default replay requires all manifest frames')
    allowed = [args.predictions, args.manifest]
    for key in keys:
        entry, run = frames[key], runs[key]
        if {'annotations', 'gt_count', 'targets', 'instance_index'}.intersection(entry):
            raise ValueError('Manifest contains training or evaluation data')
        allowed.extend([entry['node_csv'], entry['edge_csv'], entry['current_baseline_csv'], run['prediction'], run['scores']])
    args.output.mkdir(parents=True, exist_ok=False)
    start, results = time.time(), []
    with data_read_guard(allowed) as (reads, denied):
        for key in keys:
            entry, run = frames[key], runs[key]
            for path_key, hash_key in [('node_csv', 'node_sha256'), ('edge_csv', 'edge_sha256'),
                                       ('current_baseline_csv', 'current_baseline_sha256')]:
                if sha(entry[path_key]) != entry[hash_key]:
                    raise ValueError('Image graph or baseline bytes changed: ' + key)
            if sha(run['prediction']) != run['sha256'] or sha(run['scores']) != run['scores_sha256']:
                raise ValueError('Sealed predictions or scores changed: ' + key)
            document = json.loads(Path(run['prediction']).read_text())
            if document['key'] != key or document['gt_reads'] != 0:
                raise ValueError('Prediction identity or inference scope mismatch')
            for field in ('raw_sha256', 'node_sha256', 'edge_sha256'):
                if document[field] != entry[field]:
                    raise ValueError('Prediction input binding mismatch: ' + key)
            nodes, baseline = read_csv(entry['node_csv']), read_csv(entry['current_baseline_csv'])
            with np.load(run['scores'], allow_pickle=False) as saved:
                selection, affinity, ownership = [saved[name] for name in ('selection', 'affinity', 'ownership')]
                endpoints, ids = saved['endpoints'], saved['candidate_ids']
            if not np.array_equal(ids, [int(row['candidate_id']) for row in nodes]):
                raise ValueError('Score candidate ordering differs from raw graph')
            # Stream the large feature CSV; use only endpoints, never features or GT.
            with (gzip.open(entry['edge_csv'], 'rt', newline='') if entry['edge_csv'].endswith('.gz') else open(entry['edge_csv'], newline='')) as stream:
                edge_pairs = np.array([(int(row['left']), int(row['right'])) for row in csv.DictReader(stream)], dtype=np.int64).reshape(-1, 2)
            if not np.array_equal(endpoints, edge_pairs):
                raise ValueError('Score edge ordering differs from raw graph')
            selection, weights, endpoints, ids = checked_scores(selection, affinity, ownership, endpoints, ids)
            lookup = {int(candidate_id): row for row, candidate_id in enumerate(ids)}
            previous_groups = [[lookup[int(v)] for v in group['candidate_ids']] for group in document['groups']]
            previous_objective = partition_objective(previous_groups, weights, endpoints, selection > 0)
            groups, stats = gaec_groups(selection, affinity, ownership, endpoints, ids)
            output, rejected = render_groups(nodes, baseline, selection, groups)
            if rejected != document['rejected']:
                raise ValueError('Grouping changed original-row rejection decisions')
            stats.update(parent_weighted_objective=previous_objective, parent_group_count=len(previous_groups))
            document.update(groups=output, rejected=rejected, stats=stats, model_forward_calls=0,
                            scores_replayed=True, grouping_algorithm='greedy_additive_edge_contraction',
                            grouping_source_sha256=sha(__file__), parent_prediction_sha256=run['sha256'])
            target = args.output / key
            target.mkdir()
            prediction_path = target / 'prediction.json'
            content = (json.dumps(document, indent=2) + '\n').encode()
            prediction_path.write_bytes(content)
            results.append(dict(key=key, prediction=str(prediction_path.resolve()), sha256=hashlib.sha256(content).hexdigest(),
                                scores=run['scores'], scores_sha256=run['scores_sha256'], count=len(output)))
            print(key, len(previous_groups), '->', len(groups), 'objective', previous_objective, '->', stats['weighted_objective'], flush=True)
    receipt = dict(parent)
    receipt.update(frames=results, parent_prediction_index=str(args.predictions.resolve()), parent_prediction_index_sha256=parent_sha,
                   manifest=str(args.manifest.resolve()), manifest_sha256=manifest_sha,
                   source_hashes={**parent['source_hashes'], 'probe_g2_weighted_groups.py': sha(__file__)},
                   gt_reads=0, denied_reads=denied, declared_data_reads=sorted(reads | inventory_reads), seconds=time.time() - start,
                   grouping_algorithm='greedy_additive_edge_contraction', model_forward_calls=0,
                   objective='sum of observed within-group min(affinity, ownership) logits',
                   scope='Frozen image graph and model score replay. Only grouping differs; selection and arithmetic centers retain original rules. No shape fit or domain gate run.',
                   limitations=['Pair-merge local optimum only; no split moves or global optimality.',
                                'Unobserved edges neutral; correlated or uncalibrated logits can cause false merges.',
                                'No GT used in inference. Requires independent evaluation before any deployment.'])
    (args.output / 'prediction_index.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
