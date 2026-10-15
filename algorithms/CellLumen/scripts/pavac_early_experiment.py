#!/usr/bin/env python3
"""Run image-only Pavac experiments; annotations are never detector inputs.

Overrides affect only the Pavac profile in a copy of the unified YAML. Each
experiment keeps its configuration, binary hash, exact commands and CSV output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import yaml


REPO = Path(__file__).resolve().parents[2]
OUTPUT = Path('/Volumes/T9/🦠Cell Universe/🟣Output/🎯Goal Set_Cell Lumen Pavac高质量3D Segmentation')
DATA = Path('/Volumes/T9/🦠Cell Universe/💿Data/PAVAK_2026')
SOURCE = REPO / 'C++/config/🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v3.yaml'
FOLDERS = {0: 'Pos0/CleanData_pos0_2.45G', 1: 'Pos1/CleanData_pos1', 8: 'Pos8/SPIMA'}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--binary', type=Path, default=REPO / 'C++/build/celluniverse')
    parser.add_argument('--config', type=Path, default=SOURCE)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--overrides', default='{}', help='JSON mapping of Pavac cell_lumen overrides')
    parser.add_argument('--frames', required=True, nargs='+', help='position:frame, e.g. 0:7 1:1')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    if Path(args.name).name != args.name:
        parser.error('--name must be one directory name')
    output = OUTPUT / args.name
    output.mkdir(exist_ok=False)
    document = yaml.safe_load(args.config.read_text())
    overrides = json.loads(args.overrides)
    document['profiles']['PAVAC_V3_DEFAULT']['expanded_config']['cell_lumen'].update(overrides)
    config = output / 'experiment.yaml'
    config.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False))
    binary = args.binary.resolve()
    manifest = {'source_yaml': str(args.config), 'overrides': overrides,
                'binary': str(binary), 'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
                'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(), 'frames': []}
    env = dict(os.environ, CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF='1',
               CELLUNIVERSE_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads))
    failed = False
    for item in args.frames:
        position, frame = map(int, item.split(':'))
        image = DATA / FOLDERS[position] / f'SPIMA_t{frame:03d}.tif'
        if not image.is_file():
            raise FileNotFoundError(image)
        folder = output / f'pos{position}_f{frame:03d}'
        folder.mkdir()
        input_hash = hashlib.sha256(image.read_bytes()).hexdigest()
        if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest['binary_sha256']:
            raise RuntimeError('Experiment binary changed after the run was prepared')
        command = [str(binary), '--cell-lumen', str(image), str(folder), str(config), str(folder / 'initial.csv')]
        started = time.monotonic()
        with (folder / 'run.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        record = {'position': position, 'frame': frame, 'command': command,
                  'returncode': result.returncode, 'seconds': time.monotonic() - started,
                  'input_sha256': input_hash,
                  'binary_sha256': manifest['binary_sha256'],
                  'config_sha256': manifest['config_sha256'],
                  'threads': args.threads}
        stable = (hashlib.sha256(image.read_bytes()).hexdigest() == input_hash
                  and hashlib.sha256(binary.read_bytes()).hexdigest() == manifest['binary_sha256']
                  and hashlib.sha256(config.read_bytes()).hexdigest() == manifest['config_sha256'])
        record['provenance_unchanged'] = stable
        record['prediction_exists'] = (folder / 'initial.csv').is_file()
        record['image_outputs'] = [str(path.relative_to(folder)) for path in folder.rglob('*')
                                   if path.suffix.lower() in {'.tif', '.tiff', '.png', '.npz'}]
        (folder / 'run.json').write_text(json.dumps(record, indent=2, ensure_ascii=False))
        manifest['frames'].append(record)
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        print(json.dumps(record, ensure_ascii=False), flush=True)
        failed |= (result.returncode != 0 or not stable or not record['prediction_exists']
                   or bool(record['image_outputs']))
        if not stable:
            break
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
