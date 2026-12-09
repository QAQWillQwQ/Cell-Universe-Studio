#!/usr/bin/env python3
"""Run existing scene inference with accepted, hash-bound past observations.

Only the historical separation callback is augmented. The ordinary baseline
lineage and its output range remain unchanged for all downstream validators.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import signal

import hayes_scene_review_runtime as scene
from tiff_sequence_inputs import discover_frames


def with_accepted_history(original, binding):
    from assisted_pipeline import read, sha
    import tifffile
    path = Path(binding['path'])
    if sha(path) != binding['sha256']:
        raise ValueError('Accepted historical observations changed')
    history = read(path)
    images = {row['frame']: row for row in history['raw_images']}
    def evaluate(lineage, frame, parents, indices, spacing, image_loader, settings, **kwargs):
        current = {f['frame']: f for f in lineage['frames']}
        combined = deepcopy(lineage)
        combined['frames'] = [deepcopy(f) for f in history['frames'] if f['frame'] not in current and f['frame'] < frame]
        combined['frames'] += deepcopy(lineage['frames'])
        combined['frames'].sort(key=lambda f: f['frame'])
        known = {(f['frame'], c['cell_id']) for f in combined['frames'] for c in f['cells']}
        edge_keys = {(e['from_frame'], e['from_cell_id'], e['to_frame'], e['to_cell_id']) for e in lineage['edges']}
        combined['edges'] = deepcopy(lineage['edges'])
        for e in history['edges']:
            key = e['from_frame'], e['from_cell_id'], e['to_frame'], e['to_cell_id']
            if key not in edge_keys and (key[0], key[1]) in known and (key[2], key[3]) in known:
                combined['edges'].append(deepcopy(e))
        def load(f):
            if f in current:
                return image_loader(f)
            if f not in images:
                raise ValueError('Historical TIFF is not bound to this session: ' + str(f))
            record = images[f]
            if sha(record['path']) != record['sha256']:
                raise ValueError('Historical raw TIFF changed')
            return tifffile.imread(record['path'])
        return original(combined, frame, parents, indices, spacing, load, settings, **kwargs)
    return evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'input-dir', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    for name in ('seed', 'cpp-root', 'reuse-detections'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--seed-kind', choices=('algorithm', 'reviewed'))
    parser.add_argument('--seed-provenance', default='Accepted frame from assisted session')
    parser.add_argument('--start', type=int); parser.add_argument('--end', type=int, required=True)
    parser.add_argument('--solver-seconds', type=float, default=120.)
    parser.add_argument('--trace-level', choices=('full', 'decisions'), default='decisions')
    parser.add_argument('--resume-budget-only', action='store_true')
    args = parser.parse_args(); args.validate_only = False
    if args.seed:
        binding = json.loads(args.seed.read_text()).get('accepted_history')
        if binding:
            scene.read_history_with_policy = with_accepted_history(scene.read_history_with_policy, binding)
            args.seed_kind = 'reviewed' if binding['source'] == 'human' else 'algorithm'
            args.seed_provenance = 'Immutable accepted prefix; approval method: ' + binding['source']
    signal.signal(signal.SIGTERM, scene.rt.cancel)
    signal.signal(signal.SIGINT, scene.rt.cancel)
    # The pinned baseline predates OME names and AppleDouble crop filtering.
    # Use the same observations selected during session preparation.
    previous_discover = scene.rt.discover_frames
    try:
        scene.rt.discover_frames = discover_frames
        scene.run(args)
    finally:
        scene.rt.discover_frames = previous_discover


if __name__ == '__main__':
    main()
