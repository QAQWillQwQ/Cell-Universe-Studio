#!/usr/bin/env python3
"""Offline temporal refinement of a sealed Cell Lumen + Hayes baseline.

This opt-in entry point is not a stable preset. It consumes raw TIFF and the
baseline's predictions, never GT. It uses future predicted divisions to propose
earlier geometry, compares complete intensity regions, then recursively assigns
fixed bodies with predictive motion and texture. It is not an online algorithm
or a joint refit of every body. The final frame has no future template.
"""
from __future__ import annotations

import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'

import argparse
import errno
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import tifffile
from hayes_tracking.temporal_registration import Patch
from hayes_tracking.temporal_timing import propose_pairs, compare_family, retime
from hayes_tracking.temporal_linkage import link_sequence
from hayes_tracking.temporal_evidence import texture_descriptor, texture_affinity


def progress(stage, **values):
    print(json.dumps(dict(stage=stage, **values), ensure_ascii=False), flush=True)


def retry_io(operation, delays=(1, 2, 4, 8, 15, 20, 30), retry_missing=True):
    """Retry temporary media errors at the same path; never switch storage.

    Missing paths are retried because a mounted external volume can disappear
    briefly. Permission, disk full, invalid JSON and hash failures fail directly.
    """
    transient = {
        errno.ENOENT,
        errno.EIO,
        errno.ENODEV,
        errno.ENXIO,
        errno.ESTALE,
        errno.ETIMEDOUT,
    }
    if not retry_missing:
        transient.remove(errno.ENOENT)
    for attempt in range(len(delays) + 1):
        try:
            return operation()
        except OSError as exc:
            if exc.errno not in transient or attempt == len(delays):
                raise
            progress(
                'storage_retry',
                attempt=attempt + 1,
                wait_seconds=delays[attempt],
                reason=str(exc),
            )
            time.sleep(delays[attempt])


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    def read():
        h = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()

    return retry_io(read)


def check_mount(path):
    path = Path(path)
    if path.parts[:2] == ('/', 'Volumes'):
        mount = Path(*path.parts[:3])
        if not mount.is_mount():
            raise OSError(errno.ENODEV, 'External volume is unavailable', str(mount))


def read_json(path, retry_missing=True):
    def read():
        check_mount(path)
        return Path(path).read_bytes()

    return json.loads(retry_io(read, retry_missing=retry_missing))


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(',', ':'), allow_nan=False
    ).encode()


def write_json(path, value):
    """Atomic replacement, followed by byte verification on the same volume."""
    path = Path(path)
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode()

    def write():
        # Do not create a missing /Volumes mount point on the system disk.
        check_mount(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + '.partial')
        with temp.open('wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        if path.read_bytes() != data:
            raise RuntimeError(f'Written content failed verification: {path}')

    retry_io(write)


class StageStore:
    """Resume only complete records bound to identical inputs and source."""

    def __init__(self, output, stamp):
        self.output, self.stamp = Path(output), stamp
        self.outputs = {}

    def get(self, name, compute):
        path = self.output / name
        try:
            saved = read_json(path, retry_missing=False)
        except FileNotFoundError:
            saved = None
        if saved is not None:
            if saved['stamp'] != self.stamp:
                raise ValueError(
                    f'Source or input changed; use a new output directory: {path}'
                )
            if digest_bytes(canonical(saved['result'])) != saved['result_sha256']:
                raise ValueError(f'Stage content failed verification: {path}')
            result = saved['result']
            progress('stage_reused', path=name)
        else:
            started = time.monotonic()
            result = compute()
            write_json(
                path,
                dict(
                    stamp=self.stamp,
                    result=result,
                    result_sha256=digest_bytes(canonical(result)),
                    elapsed_seconds=time.monotonic() - started,
                ),
            )
            progress(
                'stage_complete',
                path=name,
                seconds=round(time.monotonic() - started, 2),
            )
        self.outputs[name] = sha(path)
        return result


def source_hashes():
    scripts = Path(__file__).resolve().parent
    paths = [
        Path(__file__).resolve(),
        *sorted(p for p in (scripts / 'hayes_tracking').glob('*.py') if not p.name.startswith('._')),
    ]
    return {str(p.relative_to(scripts)): sha(p) for p in paths}


def validate_baseline(baseline):
    seal = read_json(baseline / 'prediction_seal.json')
    for name in ('manifest', 'lineage'):
        if sha(baseline / (name + '.json')) != seal[name + '_sha256']:
            raise ValueError(f'Baseline {name} hash mismatch')
    manifest, lineage = read_json(baseline / 'manifest.json'), read_json(
        baseline / 'lineage.json'
    )
    if manifest['status'] != 'complete':
        raise ValueError('Baseline is not complete')
    frames = [r['frame'] for r in lineage['frames']]
    if len(frames) < 2 or frames != list(range(frames[0], frames[-1] + 1)):
        raise ValueError('At least two consecutive frames required')
    spacing = np.asarray(manifest['coordinate_system']['spacing_xyz'], dtype=float)
    if (
        spacing.shape != (3,)
        or not np.all(np.isfinite(spacing))
        or np.any(spacing <= 0)
    ):
        raise ValueError('Invalid XYZ spacing')
    if (
        manifest['coordinate_system'].get('units') != 'raw_voxel'
        or manifest['coordinate_system'].get('order') != 'xyz'
    ):
        raise ValueError('Baseline coordinates must be raw XYZ voxels')
    for frame in lineage['frames']:
        if not frame['cells']:
            raise ValueError(
                'Empty baseline frame is not supported by this temporal model'
            )
        ids = [c['cell_id'] for c in frame['cells']]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate cell identity in baseline frame')
        for cell in frame['cells']:
            center, tensor = np.asarray(cell['center_xyz']), np.asarray(
                cell['shape_matrix']
            )
            if (
                center.shape != (3,)
                or tensor.shape != (3, 3)
                or not np.all(np.isfinite(center))
                or not np.all(np.isfinite(tensor))
                or not np.allclose(tensor, tensor.T)
                or np.any(np.linalg.eigvalsh(tensor) <= 0)
            ):
                raise ValueError('Invalid baseline body tensor')
    return manifest, lineage, seal


class Volumes:
    def __init__(self, manifest):
        self.records = {r['frame']: r for r in manifest['frames']}
        self.cache = {}

    def get(self, frame):
        if frame not in self.cache:
            rec = self.records[frame]
            path = Path(rec['image_path'])
            # Read once: the pixels decoded are exactly the bytes that were hashed.
            import io

            raw = retry_io(path.read_bytes)
            if digest_bytes(raw) != rec['image_sha256']:
                raise ValueError(f'Raw TIFF hash mismatch: {path}')
            image = tifffile.imread(io.BytesIO(raw))
            if list(image.shape) != rec['shape_zyx'] or image.ndim != 3:
                raise ValueError(f'Raw TIFF shape mismatch: {path}')
            self.cache[frame] = image
            while len(self.cache) > 3:
                del self.cache[next(iter(self.cache))]
        return self.cache[frame]


def run(baseline, output, reference_policy="legacy"):
    baseline, output = Path(baseline).resolve(), Path(output).absolute()
    if output == baseline or baseline in output.parents:
        raise ValueError('Use a separate output directory; preserve baseline evidence')
    manifest, lineage, seal = validate_baseline(baseline)
    sources = source_hashes()
    stamp = dict(
        schema='hayes_temporal_runtime_v1',
        reference_policy=reference_policy,
        source_hashes=sources,
        libraries={
            name: importlib.metadata.version(name)
            for name in ('numpy', 'scipy', 'tifffile')
        },
        manifest_sha256=seal['manifest_sha256'],
        baseline_sha256=seal['lineage_sha256'],
    )
    store = StageStore(output, stamp)
    store.get(
        'protocol.json',
        lambda: dict(
            description=__doc__,
            gt_access=False,
            baseline=str(baseline),
            limitations=[
                'Offline future proposals; no future template at last frame',
                'Geometry selection is not independent of spatial score validation',
                'Fixed geometry during recursive assignment; all bodies consumed',
                'Block scale, priors and Gaussian separation are model assumptions',
                'No complete perturb replay is emitted by this entry point',
            ],
        ),
    )
    frames = {r['frame']: r['cells'] for r in lineage['frames']}
    spacing = np.asarray(manifest['coordinate_system']['spacing_xyz'], dtype=float)
    volumes = Volumes(manifest)
    all_cases = []
    for frame in list(frames)[:-1]:

        def registration():
            current, future = volumes.get(frame), volumes.get(frame + 1)
            cells = frames[frame + 1]
            results = {'full_local': [], 'full_coarse': []}
            for i, cell in enumerate(cells):
                context = Patch(
                    future,
                    current,
                    cell,
                    [c for j, c in enumerate(cells) if i != j],
                    spacing,
                    manifest['settings'],
                )
                for mode in results:
                    row = context.fit(coarse_start=mode == 'full_coarse')
                    row['future_id'] = cell['cell_id']
                    results[mode].append(row)
                progress('registration', frame=frame, cell=i + 1, total=len(cells))
            return results

        registered = store.get(f'registration/f{frame:04}.json', registration)
        families = store.get(
            f'pairs/f{frame:04}.json', lambda: propose_pairs(frame, lineage, registered)
        )

        def comparison():
            candidates = [f for f in families if f['proposal'] is not None]
            if not candidates:
                return []
            available = {
                t: volumes.get(t) for t in (frame - 1, frame, frame + 1) if t in frames
            }
            cases = [
                compare_family(frame, family, frames, available, spacing)
                for family in candidates
            ]
            if reference_policy == 'incremental':
                from hayes_tracking.temporal_timing import review_timing_case
                cases = [review_timing_case(case, frames, volumes.get, spacing,
                    extent=manifest['settings'].get('roi_extent_multiplier', 1.5)) for case in cases]
            return cases

        all_cases.extend(store.get(f'timing/f{frame:04}.json', comparison))
    timed = store.get(
        'timed_geometry.json',
        lambda: dict(zip(('lineage', 'evidence'), retime(lineage, all_cases,
            require_scene_evidence=reference_policy == 'incremental'))),
    )
    geometry = timed['lineage']
    affinities = {}
    for previous, current in zip(geometry['frames'][:-1], geometry['frames'][1:]):
        f = current['frame']

        def affinity():
            descriptors = []
            for record in (previous, current):
                image = volumes.get(record['frame']).astype(float)
                cells = record['cells']
                descriptors.append(
                    [
                        texture_descriptor(
                            image,
                            cell,
                            [c for j, c in enumerate(cells) if i != j],
                            spacing,
                        )
                        for i, cell in enumerate(cells)
                    ]
                )
            return dict(
                frame=f,
                parents=[c['cell_id'] for c in previous['cells']],
                children=[c['cell_id'] for c in current['cells']],
                values=[
                    [texture_affinity(a, b) for b in descriptors[1]]
                    for a in descriptors[0]
                ],
            )

        affinities[f] = store.get(f'affinity/f{f:04}.json', affinity)

    def on_frame(f, frames, edges, decisions):
        progress(
            'linkage',
            frame=f,
            cells=len(frames[-1]['cells']),
            divisions=sum(o['kind'] == 'division' for o in decisions[-1]['chosen']),
        )

    final = store.get(
        'assignment.json',
        lambda: link_sequence(geometry, manifest, affinities, on_frame, reference_policy=reference_policy),
    )
    if source_hashes() != sources:
        raise RuntimeError(
            'Source changed during inference; use a new output directory'
        )
    write_json(output / 'lineage.json', final)
    write_json(
        output / 'prediction_seal.json',
        dict(
            stamp=stamp,
            gt_access=False,
            lineage_sha256=sha(output / 'lineage.json'),
            stage_hashes=store.outputs,
            status='complete',
            created_unix=time.time(),
        ),
    )
    progress('complete', output=str(output / 'lineage.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--baseline',
        type=Path,
        required=True,
        help='Complete baseline with manifest and prediction seal',
    )
    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='Separate persistent output; matching verified stages can resume',
    )
    parser.add_argument("--reference-policy", choices=("legacy", "incremental"), default="legacy")
    args = parser.parse_args()
    run(args.baseline, args.output, reference_policy=args.reference_policy)


if __name__ == '__main__':
    main()
