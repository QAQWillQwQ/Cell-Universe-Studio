#!/usr/bin/env python3
"""Freeze and compare CSV-only regressions independently of manual annotations.

The detector sees only the raw stack and authored YAML. Hash equality is a
strict behavior regression, not an assertion of biological accuracy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import yaml


REPO = Path(__file__).resolve().parents[2]
OUTPUT = Path('/Volumes/T9/🦠Cell Universe/🟣Output/🎯Goal Set_Cell Lumen Pavac高质量3D Segmentation')
DATA = Path('/Volumes/T9/🦠Cell Universe/💿Data')
PAVAC = 'PAVAC_V3_DEFAULT'


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def canonical_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def manifest() -> list[dict[str, str]]:
    rows = []

    def append(case: str, path: Path, profile: str, scope: str) -> None:
        rows.append(dict(case=case, input=str(path), expected_profile=profile,
                         scope=scope))

    # Cover middle/late density endpoints and previously difficult neighbors.
    for position, frames, folder in [
        (0, [35, 70, 86, 107], 'SPIMA_original_5.46G'),
        (1, [25, 50, 55, 57, 149], 'SPIMA'),
        (5, [46], 'SPIMA'), (7, [32, 33], 'SPIMA'),
        (8, [67, 132], 'SPIMA'),
    ]:
        for frame in frames:
            append(f'pos{position}_f{frame:03d}',
                   DATA / 'PAVAK_2026' / f'Pos{position}' / folder / f'SPIMA_t{frame:03d}.tif',
                   PAVAC, 'pavac_original_variant' if position == 0 else 'pavac_middle_late')

    for sequence in ['01', '02']:
        append(f'a549_{sequence}_f005', DATA / 'A549 Lung Cancer cells embedded in a Matrigel matrix'
               / sequence / 't005.tif', 'A549_V5', 'other_profile')
    append('mda_01_f005', DATA / 'Cell_Tracking_Challenge'
           / 'MDA231 human breast carcinoma cells infected with a pMSCV vector including the GFP sequence, embedded in a collagen matrix'
           / 'Fluo-C3DL-MDA231_Training_DataSet/01/t005.tif',
           'MDA_PAVAC_V3_STAGE', 'other_profile')
    append('original_f065', DATA / 'PAVAK_2026/original_data 5.57G/frame065.tif',
           'ORIGINAL_TAIL_ROUTE_V3', 'other_profile')
    for frame, profile in [
        (0, 'F001_084_cell_lumen_v107_density_guarded_no_miss'),
        (100, 'F085_120_temporal_repair_verified'),
        (150, 'F121_170_deterministic_split_verified'),
        (190, 'F170_174_late_baseline_verified'),
    ]:
        append(f'ce_f{frame:03d}', DATA / 'C.elegans_developing embryo_Fluo-N3DH-CE_Training 1.54G'
               / '01' / f't{frame:03d}.tif', profile, 'other_profile')
    # Largest stack last, so compact cases complete promptly.
    append('dros_01_f000', DATA / 'Developing Drosophila Melanogaster embryo 7.08G/01/t000.tif',
           'DROS_BEST', 'other_profile')
    return rows


def compare_configs(baseline: Path, candidate: Path) -> dict:
    old, new = [yaml.safe_load(path.read_text()) for path in [baseline, candidate]]
    entries = []
    for key, left, right in [
        ('cell_lumen', old.get('cell_lumen'), new.get('cell_lumen')),
        ('unified_density_profile_yaml', old.get('unified_density_profile_yaml'),
         new.get('unified_density_profile_yaml')),
    ]:
        entries.append(dict(key=key, unchanged=left == right,
                            baseline_sha256=canonical_digest(left),
                            candidate_sha256=canonical_digest(right)))
    for name in sorted(set(old['profiles']) | set(new['profiles'])):
        left, right = old['profiles'].get(name), new['profiles'].get(name)
        entries.append(dict(key='profiles.' + name, unchanged=left == right,
                            required_unchanged=name != PAVAC,
                            baseline_sha256=canonical_digest(left),
                            candidate_sha256=canonical_digest(right)))
    protected = [row for row in entries if row.get('required_unchanged', True)]
    return dict(passed=all(row['unchanged'] for row in protected), entries=entries)


def profile_evidence(log: str, default_profile: str | None) -> dict:
    selector = re.findall(r'\[CellLumen Standalone Runtime Profile Selector\]([^\n]+)', log)
    fields = dict(re.findall(r'(\w+)=([^\s]+)', selector[-1])) if selector else {}
    applied = re.findall(r'\[CellLumen Standalone Runtime Profile Apply\][^\n]*selectedProfile=([^\s]+)', log)
    return dict(selected_profile=applied[-1] if applied else default_profile,
                selector_selected_profile=fields.get('selected'),
                selector_ambiguous=fields.get('ambiguous') == '1',
                selector_reason=fields.get('reason'))


def run(args: argparse.Namespace) -> int:
    rows = json.loads(args.manifest.read_text())
    if args.cases:
        selected = set(args.cases.split(','))
        missing = selected - {row['case'] for row in rows}
        if missing:
            raise ValueError(f'Unknown cases: {sorted(missing)}')
        rows = [row for row in rows if row['case'] in selected]
    binary_hash, config_hash = digest(args.binary), digest(args.config)
    config_document = yaml.safe_load(args.config.read_text())
    default_profile = config_document.get('unified_density_profile_yaml', {}).get('default_profile')
    env = dict(os.environ, CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF='1')
    results = []
    for row in rows:
        if digest(args.binary) != binary_hash or digest(args.config) != config_hash:
            raise RuntimeError('Binary or YAML changed during this run; freeze both before regression.')
        case_dir = args.output / row['case']
        case_dir.mkdir(parents=True, exist_ok=True)
        result_file = case_dir / 'result.json'
        signature = dict(binary_sha256=binary_hash, config_sha256=config_hash,
                         input_sha256=digest(Path(row['input'])))
        if result_file.exists():
            previous = json.loads(result_file.read_text())
            if all(previous.get(key) == value for key, value in signature.items()) and previous.get('returncode') == 0 and 'cells.csv' in previous.get('artifacts', {}):
                if all((case_dir / name).exists() and digest(case_dir / name) == value
                       for name, value in previous.get('artifacts', {}).items()):
                    # Acceptance scope may be clarified after prediction. It
                    # changes no detector input, output or frozen provenance.
                    previous['scope'] = row['scope']
                    previous.update(profile_evidence((case_dir / 'run.log').read_text(errors='replace'), default_profile))
                    save(result_file, previous)
                    results.append(previous)
                    print(f"{row['case']}: cached {previous.get('count')} cells", flush=True)
                    continue
            raise ValueError(f'Results already exist with different provenance: {case_dir}')
        command = [str(args.binary), '--cell-lumen', row['input'], str(case_dir),
                   str(args.config), str(case_dir / 'cells.csv')]
        print(f"{row['case']}: running", flush=True)
        start = time.monotonic()
        with (case_dir / 'run.log').open('w') as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        log = (case_dir / 'run.log').read_text(errors='replace')
        selection = profile_evidence(log, default_profile)
        artifacts = {str(path.relative_to(case_dir)): digest(path)
                     for path in sorted(case_dir.rglob('*.csv'))}
        count = None
        if (case_dir / 'cells.csv').exists():
            with (case_dir / 'cells.csv').open() as handle:
                count = sum(1 for _ in csv.DictReader(handle))
        image_outputs = [str(path.relative_to(case_dir)) for path in case_dir.rglob('*')
                         if path.suffix.lower() in {'.tif', '.tiff', '.png', '.npz'}]
        returncode = completed.returncode or (1 if count is None or image_outputs else 0)
        result = dict(row, **signature, command=command, returncode=returncode,
                      seconds=time.monotonic() - start, count=count,
                      **selection, image_outputs=image_outputs, artifacts=artifacts)
        save(result_file, result)
        results.append(result)
        save(args.output / 'summary.json', results)
        print(f"{row['case']}: {count} cells, {result['seconds']:.1f}s, profile={result['selected_profile']}", flush=True)
        if returncode:
            return returncode
    save(args.output / 'summary.json', results)
    return 0


def compare_runs(baseline: Path, candidate: Path) -> dict:
    rows = []
    for old_path in sorted(baseline.glob('*/result.json')):
        old = json.loads(old_path.read_text())
        new_path = candidate / old_path.parent.name / 'result.json'
        new = json.loads(new_path.read_text()) if new_path.exists() else {}
        same_input = old.get('input_sha256') == new.get('input_sha256')
        same_profile = old.get('selected_profile') == new.get('selected_profile')
        same_artifacts = old.get('artifacts') == new.get('artifacts')
        artifact_integrity = all(
            bool(record.get('artifacts')) and all(
                (directory / name).is_file() and digest(directory / name) == expected
                for name, expected in record.get('artifacts', {}).items())
            for directory, record in [(old_path.parent, old), (new_path.parent, new)])
        required_unchanged = old.get('scope') != 'reliable_gt_target'
        valid = bool(new) and 'cells.csv' in old.get('artifacts', {}) and old.get('returncode') == new.get('returncode') == 0 and same_input and same_profile and artifact_integrity
        passed = valid and (same_artifacts or not required_unchanged)
        rows.append(dict(case=old['case'], passed=passed, scope=old.get('scope'),
                         required_unchanged=required_unchanged,
                         requires_separate_gt_audit=not required_unchanged,
                         baseline_count=old.get('count'),
                         candidate_count=new.get('count'), same_input=same_input,
                         same_profile=same_profile, same_artifacts=same_artifacts,
                         artifact_integrity=artifact_integrity))
    return dict(passed=bool(rows) and all(row['passed'] for row in rows),
                acceptance='Byte equality for protected cases; reliable GT targets need separate center matching.',
                cases=rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    init = sub.add_parser('manifest')
    init.add_argument('--output', type=Path, default=OUTPUT / 'regression/manifest.json')
    execute = sub.add_parser('run')
    execute.add_argument('--manifest', type=Path, default=OUTPUT / 'regression/manifest.json')
    execute.add_argument('--binary', type=Path, required=True)
    execute.add_argument('--config', type=Path, required=True)
    execute.add_argument('--output', type=Path, required=True)
    execute.add_argument('--cases')
    for name in ['compare', 'compare-configs']:
        command = sub.add_parser(name)
        command.add_argument('--baseline', type=Path, required=True)
        command.add_argument('--candidate', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'manifest':
        rows = manifest()
        missing = [row['input'] for row in rows if not Path(row['input']).is_file()]
        if missing:
            raise FileNotFoundError('\n'.join(missing))
        save(args.output, rows)
        print(f'{len(rows)} available cases: {args.output}')
        return 0
    if args.command == 'run':
        return run(args)
    result = (compare_configs if args.command == 'compare-configs' else compare_runs)(args.baseline, args.candidate)
    save(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
