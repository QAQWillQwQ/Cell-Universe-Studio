#!/usr/bin/env python3
"""Count every image-derived proposal with pinned native all/all, no GT or ML.

Sequential census only. No timeout, count limit, graph construction or output
selection. Completed frames resume only after all input/output hashes validate.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / 'C++/tmp/g2_retrain_20261007/data_inventory/image_inputs_manifest.json'
DIAGNOSTIC = ROOT / 'C++/tmp/g2_retrain_20261007/data_inventory/no_count_truncation_diagnostic'
BINARY = DIAGNOSTIC / 'ledger_uncapped'
BINARY_SHA = 'c556c71edc2b193e534acbe4d513f8cc28e70b92d484583f7b341fd04025f176'
SOURCE_MANIFEST_SHA = '3bcfd774cb4954c1882ed66052fd6f8f161807f1b1c0a0b2b4351ec5c7b14ba3'
DEFAULT_OUTPUT = Path('/Volumes/T9/🦠Cell Universe/🟣Output/🎯Goal Set_Cell Lumen Pavac高质量3D Segmentation/g2_uncapped_training_20261009/census')
STOP = False


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def request_stop(signum, frame):
    global STOP
    STOP = True
    print('Stop requested. Finish and save the active native frame, then stop.', flush=True)


def install_read_guard(allowed):
    """Guard Python data opens; native process receives only explicit TIFF/CSV."""
    allowed = {str(Path(p).resolve()) for p in allowed}
    reads, denied = set(), []

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path, mode, flags = args
        if isinstance(mode, str):
            reading = 'r' in mode or '+' in mode
        else:
            reading = flags & os.O_RDWR or not flags & os.O_WRONLY
        if not reading:
            return
        resolved = Path(os.fsdecode(path)).resolve()
        if resolved.suffix.lower() not in {'.csv', '.gz', '.json', '.npy', '.npz', '.pt', '.tif', '.tiff'}:
            return
        value = str(resolved)
        if value not in allowed:
            denied.append(value)
            raise RuntimeError('Undeclared data read: ' + value)
        reads.add(value)
    sys.addaudithook(audit)
    return reads, denied, allowed


def summarize_ledger(summary_path, entries_path, baseline_path, original):
    with Path(summary_path).open(newline='') as stream:
        summaries = list(csv.DictReader(stream))
    if len(summaries) != 1:
        raise ValueError('Expected exactly one native summary row')
    summary = summaries[0]
    if summary['tag'] != 'raw_frame':
        raise ValueError('Native tag differs')
    shape = [int(summary[k]) for k in ('slices', 'rows', 'cols')]
    if any(v <= 0 for v in shape):
        raise ValueError('Invalid volume shape')
    with Path(baseline_path).open(newline='') as stream:
        baseline = list(csv.DictReader(stream))
    base_points = {tuple(float(r[k]) for k in 'xyz') for r in baseline}
    if len(baseline) != int(summary['existing']) or len(base_points) != len(baseline):
        raise ValueError('Baseline count differs or contains duplicate centers')
    seeds = set()
    scales, statuses = collections.Counter(), collections.Counter()
    count = boundary = ready = 0
    snr_min, snr_max, noise_min = math.inf, -math.inf, math.inf
    with Path(entries_path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            seed = tuple(float(row[k]) for k in ('seed_x', 'seed_y', 'seed_z_raw'))
            snr = float(row['local_raw_snr'])
            noise = float(row['local_noise_sigma'])
            if not all(math.isfinite(v) for v in (*seed, snr, noise)) or noise <= 0:
                raise ValueError('Nonfinite candidate or invalid noise')
            if not (0 <= seed[0] < shape[2] and 0 <= seed[1] < shape[1] and 0 <= seed[2] < shape[0]):
                raise ValueError('Candidate outside image')
            seeds.add(seed)
            scales[row['best_sigma_xy']] += 1
            statuses[row['status']] += 1
            boundary += int(row['support_touches_boundary'])
            ready += int(row['supplemental_ready'])
            snr_min, snr_max = min(snr_min, snr), max(snr_max, snr)
            noise_min = min(noise_min, noise)
            count += 1
    if count != int(summary['ledger_entries']) or ready != int(summary['supplemental_ready']):
        raise ValueError('Incomplete ledger or native summary mismatch')
    n = len(seeds | base_points)
    k = min(max(0, n - 1), math.ceil(math.log2(n + 1)))
    bk = min(len(baseline), math.ceil(math.log2(len(baseline) + 1)))
    # Directed proposals bound unique undirected edges from the existing graph rule.
    max_edges = min(n * max(0, n - 1) // 2, n * (k + bk))
    return dict(raw_shape=shape, baseline_count=len(baseline), ledger_entries=count,
                unique_ledger_seed_count=len(seeds), unique_graph_candidates=n,
                original_peak_coincidences=len(seeds & base_points),
                raw_local_maxima=int(summary['raw_local_maxima']),
                candidates_by_sigma=dict(sorted(scales.items())), statuses=dict(sorted(statuses.items())),
                boundary_support=boundary, supplemental_ready=ready,
                snr_min=snr_min if count else None, snr_max=snr_max if count else None,
                noise_min=noise_min if count else None,
                paired_original=dict(unique_graph_candidates=original['candidates'],
                                     graph_edges=original['edges'],
                                     graph_node_sha256=original['node_sha256'],
                                     graph_edge_sha256=original['edge_sha256'],
                                     meaning='Original capped graph metadata, not rerun here; normalization/noise also differs from this census.'),
                graph_cost_bound=dict(candidate_knn=k, nearest_baseline_k=bk,
                                      unique_edges_upper_bound=max_edges,
                                      float32_edge_features_bytes_upper_bound=max_edges * 156 * 4,
                                      endpoint_int64_bytes_upper_bound=max_edges * 2 * 8,
                                      caveat='Conservative bound from existing graph rule; edges/features were not built.'))


def verify_inputs(entry):
    for path_key, hash_key in [('raw', 'raw_sha256'), ('current_baseline_csv', 'current_baseline_sha256')]:
        if sha(entry[path_key]) != entry[hash_key]:
            raise ValueError('Input hash differs: ' + entry['key'] + ' ' + path_key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--keys', nargs='+', help='Explicit diagnostic subset. Omit for every manifest frame.')
    parser.add_argument('--prepare-only', action='store_true', help='Write and verify protocol only; no native job.')
    parser.add_argument('--verify-only', action='store_true', help='Validate existing completed receipts; no native job.')
    args = parser.parse_args()
    if args.prepare_only and args.verify_only:
        parser.error('Choose one mode')
    m = read_json(args.manifest)
    entries = m['frames']
    if not entries or len({e['key'] for e in entries}) != len(entries):
        raise ValueError('Empty or duplicate frame scope')
    if args.keys:
        requested = set(args.keys)
        if len(requested) != len(args.keys) or not requested <= {e['key'] for e in entries}:
            raise ValueError('Invalid requested key scope')
        entries = [e for e in entries if e['key'] in requested]
    for e in entries:
        if not re.fullmatch(r'pos\d+_f\d+', e['key']):
            raise ValueError('Unsafe frame key')
        if {'annotations', 'gt_count', 'targets', 'instance_index'}.intersection(e):
            raise ValueError('Input is not a raw image manifest')
        if not Path(e['raw']).is_file() or not Path(e['current_baseline_csv']).is_file():
            raise ValueError('Missing raw input or baseline: ' + e['key'])
    source_manifest = DIAGNOSTIC / 'source_manifest.json'
    if sha(BINARY) != BINARY_SHA or sha(source_manifest) != SOURCE_MANIFEST_SHA:
        raise ValueError('Diagnostic source/binary pin differs')
    source = read_json(source_manifest)
    for name, digest in source['source_hashes'].items():
        if sha(DIAGNOSTIC / 'source' / name) != digest:
            raise ValueError('Diagnostic native source differs: ' + name)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / 'census_plan.json'
    plan = dict(schema='g2_uncapped_candidate_census_v1', manifest=str(args.manifest.resolve()),
                manifest_sha256=sha(args.manifest), binary=str(BINARY), binary_sha256=BINARY_SHA,
                native_source_manifest_sha256=SOURCE_MANIFEST_SHA, native_sources=source['source_hashes'],
                runner=str(Path(__file__).resolve()), runner_sha256=sha(__file__),
                raw_frame_keys=[e['key'] for e in entries],
                frame_scope='all_manifest_frames' if args.keys is None else 'explicit_subset',
                total_manifest_frames=len(m['frames']), selected_frames=len(entries),
                native_parameters=dict(internal_z_scale=7, per_scale='all', final='all'),
                parallelism=1, timeout=None, gt_inputs=False, ml=False, graph_construction=False,
                no_count_limit=True, full_ledger_retained=True,
                semantics='Noise-consistent isolated native binary, original image gates/scales/NMS. No GT-based frame or candidate selection.')
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError('Existing plan differs; use a new output for a changed protocol')
    else:
        write_json(plan_path, plan)
    if args.prepare_only:
        print('Prepared only:', plan_path, 'frames=', len(entries), flush=True)
        return
    plan_sha = sha(plan_path)
    allowed = [args.manifest, source_manifest, plan_path, args.output / 'status.json']
    for e in entries:
        allowed += [e['raw'], e['current_baseline_csv']]
        for name in ('completion.json', 'failed.json', 'ledger.csv', 'ledger.entries.csv'):
            allowed += [args.output / e['key'] / name]
        partial_root = args.output / 'attempts' / e['key']
        # Each frame retries only in a new numbered directory; old failures are preserved.
        if partial_root.exists():
            for p in partial_root.glob('*'):
                allowed += [p / n for n in ('failed.json', 'ledger.csv', 'ledger.entries.csv')]
    reads, denied, guarded_paths = install_read_guard(allowed)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    completed = []
    started = time.monotonic()
    for e in entries:
        final = args.output / e['key']
        receipt_path = final / 'completion.json'
        if STOP or (args.output / 'STOP_REQUESTED').exists():
            write_json(args.output / 'status.json', dict(status='stopped_between_frames', completed=len(completed), total=len(entries), last_completed=completed[-1]['key'] if completed else None))
            return
        verify_inputs(e)
        if sha(BINARY) != BINARY_SHA:
            raise ValueError('Native binary changed during census')
        if receipt_path.exists():
            saved = read_json(receipt_path)
            if saved['plan_sha256'] != plan_sha or saved['key'] != e['key'] or saved['returncode'] != 0:
                raise ValueError('Completed receipt binding differs')
            if saved['raw_sha256'] != e['raw_sha256'] or saved['baseline_sha256'] != e['current_baseline_sha256']:
                raise ValueError('Completed input receipt differs')
            for name, digest in saved['output_sha256'].items():
                if sha(final / name) != digest:
                    raise ValueError('Completed output hash differs: ' + str(final / name))
            if summarize_ledger(final / 'ledger.csv', final / 'ledger.entries.csv', e['current_baseline_csv'], e) != saved['census']:
                raise ValueError('Completed census values differ')
            completed.append(saved)
            print(e['key'], 'verified existing', saved['census']['ledger_entries'], flush=True)
            continue
        if args.verify_only:
            continue
        if final.exists():
            raise ValueError('Frame directory exists without completion; preserve and inspect: ' + str(final))
        partial_root = args.output / 'attempts' / e['key']
        partial_root.mkdir(parents=True, exist_ok=True)
        number = len(list(partial_root.iterdir()))
        partial = partial_root / f'{number:04d}'
        partial.mkdir(exist_ok=False)
        guarded_paths.update(str((partial / name).resolve()) for name in ('ledger.csv', 'ledger.entries.csv'))
        argv = [str(BINARY), e['raw'], e['current_baseline_csv'], '7', str(partial / 'ledger.csv'), 'raw_frame', 'all', 'all']
        write_json(args.output / 'status.json', dict(status='native_running', key=e['key'], completed=len(completed), total=len(entries), argv=argv))
        environment = os.environ.copy()
        environment.update({k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENCV_FOR_THREADS_NUM')})
        t = time.monotonic()
        with (partial / 'stdout.txt').open('wb') as stdout, (partial / 'stderr.txt').open('wb') as stderr:
            process = subprocess.run(argv, stdout=stdout, stderr=stderr, env=environment, start_new_session=True)
        elapsed = time.monotonic() - t
        receipt = dict(key=e['key'], plan_sha256=plan_sha, raw_sha256=e['raw_sha256'], baseline_sha256=e['current_baseline_sha256'], binary_sha256=BINARY_SHA, argv=argv, returncode=process.returncode, seconds=elapsed, gt_reads=0)
        if process.returncode != 0:
            write_json(partial / 'failed.json', receipt)
            write_json(args.output / 'status.json', dict(status='native_failed', key=e['key'], completed=len(completed), total=len(entries), failed_receipt=str(partial / 'failed.json')))
            raise RuntimeError('Native failed; frame is not skipped: ' + e['key'])
        verify_inputs(e)
        if sha(BINARY) != BINARY_SHA:
            raise ValueError('Native binary changed during frame')
        receipt['census'] = summarize_ledger(partial / 'ledger.csv', partial / 'ledger.entries.csv', e['current_baseline_csv'], e)
        receipt['output_sha256'] = {name: sha(partial / name) for name in ('ledger.csv', 'ledger.entries.csv', 'stdout.txt', 'stderr.txt')}
        write_json(partial / 'completion.json', receipt)
        # Publish the validated complete directory atomically; incomplete attempts
        # never count as successful and are preserved on interruption or failure.
        partial.rename(final)
        completed.append(receipt)
        print(e['key'], 'ledger', receipt['census']['ledger_entries'], 'unique', receipt['census']['unique_graph_candidates'], 'seconds', round(elapsed, 2), flush=True)
    state = dict(status='verified_existing' if args.verify_only else 'completed', expected_frames=len(entries), completed_frames=len(completed), complete_scope=len(completed)==len(entries), seconds=time.monotonic()-started, plan_sha256=plan_sha, gt_reads=0, denied_reads=denied, declared_reads=sorted(reads), frames=completed)
    write_json(args.output / ('verification.json' if args.verify_only else 'completion.json'), state)
    write_json(args.output / 'status.json', {k: v for k, v in state.items() if k not in ('frames', 'declared_reads')})
    if denied:
        raise RuntimeError('Data read guard failed')


if __name__ == '__main__':
    main()
