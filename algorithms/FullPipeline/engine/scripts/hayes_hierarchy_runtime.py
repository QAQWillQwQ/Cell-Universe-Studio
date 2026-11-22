#!/usr/bin/env python3
"""Image-only 3D basin hierarchy proposals, perturbation and spatial lineage assignment.

This is not a reproduction of Hayes' 2D stochastic universe ensemble. It uses
Cell Lumen's native brightness detector, fitted-level 3D residuals, ellipsoid
coordinate pulling and a framewise global assignment. Every evaluated proposal
is recorded; playback does not rerun or invent proposals. GT is never an input.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import time

import numpy as np
import tifffile
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.transform import Rotation

from collections import Counter

SCHEMA = 'celluniverse_hayes_demo_v1'
_CANCELLED = False
_CHILD = None


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def progress(stage, frame, current, total, message):
    print(json.dumps(dict(type='progress', stage=stage, frame=frame,
                         current=current, total=total, message=message)), flush=True)


def cancel(signum, _stack):
    global _CANCELLED
    _CANCELLED = True
    if _CHILD is not None and _CHILD.poll() is None:
        _CHILD.terminate()


def check_cancelled():
    if _CANCELLED:
        raise InterruptedError('Run cancelled by user')


def resource_root(explicit=None):
    roots = [Path(explicit)] if explicit else []
    if os.environ.get('CELLUNIVERSE_CPP_ROOT'):
        roots.append(Path(os.environ['CELLUNIVERSE_CPP_ROOT']))
    roots.append(Path(__file__).resolve().parents[1])
    for root in roots:
        if (root / 'scripts').is_dir() and (root / 'config').is_dir():
            return root.resolve()
    raise ValueError('Cannot find C++ resource root; set CELLUNIVERSE_CPP_ROOT')


def resolve_resource(value, root):
    prefix = 'celluniverse://'
    if not isinstance(value, str) or not value.startswith(prefix):
        raise ValueError('Runtime resources must use celluniverse://')
    relative = Path(value[len(prefix):])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Resource path must remain within C++ installation')
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError('Resource resolves outside C++ installation')
    return resolved


def load_config(path, root=None):
    config = yaml.safe_load(Path(path).read_text())
    section = config.get('hayes_demo', {})
    if section.get('schema') != SCHEMA:
        raise ValueError(f'Expected hayes_demo.schema: {SCHEMA}')
    root = resource_root(root)
    resources = {}
    for key in ('runtime', 'binary', 'source_config'):
        binding = section.get(key)
        if not isinstance(binding, dict):
            raise ValueError(f'Missing pinned {key} resource')
        target = resolve_resource(binding['path'], root)
        expected = binding.get('sha256', '')
        if len(expected) != 64 or sha(target) != expected:
            raise ValueError(f'{key} resource hash does not match: {target}')
        resources[key] = target
    if resources['runtime'] != Path(__file__).resolve():
        # Copies bundled inside Studio are allowed only when byte-identical.
        if sha(resources['runtime']) != sha(__file__):
            raise ValueError('Invoked runtime differs from pinned runtime')
    spacing = np.asarray(section['spacing_xyz'], dtype=float)
    if spacing.shape != (3,) or np.any(spacing <= 0) or not np.all(np.isfinite(spacing)):
        raise ValueError('spacing_xyz must contain 3 finite positive values')
    # Pin every helper as well as the CLI, so a moved YAML cannot silently
    # resolve to a different proposal generator or assignment implementation.
    helpers = section.get('tracking_helpers', {})
    for name in ('__init__.py', 'regions.py', 'proposals.py', 'assignment.py', 'hierarchy.py'):
        binding = helpers.get(name, {})
        target = resolve_resource(binding.get('path'), root)
        local = Path(__file__).resolve().parent / 'hayes_tracking' / name
        if (len(binding.get('sha256', '')) != 64 or sha(target) != binding['sha256']
                or sha(local) != binding['sha256']):
            raise ValueError(f'Tracking helper hash mismatch: {name}')
        resources['helper:' + name] = target
    return config, section, resources


def brightness_config(source):
    """Create a separate immutable brightness-only config, never edit G2."""
    config = copy.deepcopy(source)
    def visit(value):
        if isinstance(value, dict):
            for key, child in list(value.items()):
                if key == 'neuralController' and isinstance(child, dict):
                    child['enabled'] = False
                if key == 'initialPriorCsvPath':
                    value[key] = ''
                if key == 'initialPriorClusterCollapseEnabled':
                    value[key] = False
                if key == 'fineTopologyV2Enabled':
                    value[key] = False
                if key == 'previewImagesEnabled':
                    value[key] = False
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(config)
    return config


def discover_frames(directory, start, end):
    selected = {}
    for path in Path(directory).iterdir():
        if path.suffix.lower() not in ('.tif', '.tiff'):
            continue
        match = re.search(r'(\d+)$', path.stem)
        if match:
            frame = int(match.group(1))
            if start <= frame <= end:
                if frame in selected:
                    raise ValueError(f'Ambiguous TIFF files for frame {frame}')
                selected[frame] = path.resolve()
    missing = sorted(set(range(start, end + 1)) - selected.keys())
    if missing:
        raise ValueError(f'Consecutive TIFF frames missing: {missing}')
    return dict(sorted(selected.items()))


def geometry(cell_id, center, tensor, **extra):
    center = np.asarray(center, dtype=float)
    tensor = np.asarray(tensor, dtype=float)
    if center.shape != (3,) or tensor.shape != (3, 3):
        raise ValueError('Invalid geometry dimensions')
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(tensor)):
        raise ValueError('Nonfinite geometry')
    if not np.allclose(tensor, tensor.T) or np.linalg.eigvalsh(tensor).min() <= 0:
        raise ValueError('Shape matrix must be symmetric positive definite')
    return dict(cell_id=str(cell_id), center_xyz=center.tolist(),
                shape_matrix=tensor.tolist(), **extra)


def read_native_csv(path, log, frame):
    matches = re.findall(r'\[CellLumen Dataset\].*?effective_z_scaling=([0-9.eE+-]+)', log)
    if not matches:
        raise ValueError('Native log has no verified output geometry calibration')
    scale = float(matches[-1])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid native geometry calibration')
    invscale = np.diag([1., 1., 1. / scale])
    cells = []
    with Path(path).open() as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            radius = [float(row[key]) for key in ('majorRadius', 'bRadius', 'minorRadius')]
            rotation = Rotation.from_euler('xyz', [float(row.get(key, 0)) for key in ('theta_x', 'theta_y', 'theta_z')]).as_matrix()
            tensor = invscale @ rotation @ np.diag(np.square(radius)) @ rotation.T @ invscale
            cid = f'd{frame:04}_{index:04}'
            cells.append(geometry(cid, [float(row[k]) for k in ('x', 'y', 'z')], tensor,
                                  source_candidate_ids=[cid], native_name=row['name']))
    return cells, scale


class Trace:
    def __init__(self, output, level='full'):
        self.level = level
        self.counts = Counter()
        self.path = Path(output) / 'events.jsonl'
        self.stream = self.path.open('w')
        self.seq = 0

    def emit(self, **event):
        check_cancelled()
        self.counts[event['kind']] += 1
        if self.level == 'decisions' and event['kind'] == 'perturb':
            return -1
        if self.level == 'decisions':
            event.pop('global_assignment', None)  # Solver evidence remains in lineage.json.
        event = dict(seq=self.seq, **event)
        self.stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        self.stream.flush()
        self.seq += 1
        return event['seq']

    def close(self):
        self.stream.close()


def physical_shape(cell, spacing):
    metric = np.diag(spacing)
    return metric @ np.asarray(cell['shape_matrix']) @ metric


def cell_radius(cell, spacing):
    return float(np.linalg.det(physical_shape(cell, spacing)) ** (1. / 6.))


def combine(cells, cell_id):
    """Uniform-density ellipsoid moment match; covariance of an ellipsoid is T/5."""
    weights = np.asarray([np.sqrt(np.linalg.det(c['shape_matrix'])) for c in cells])
    weights /= weights.sum()
    center = sum(w * np.asarray(c['center_xyz']) for w, c in zip(weights, cells))
    tensor = sum(w * (np.asarray(c['shape_matrix']) + 5 * np.outer(np.asarray(c['center_xyz']) - center,
                                                                                np.asarray(c['center_xyz']) - center))
                 for w, c in zip(weights, cells))
    return geometry(cell_id, center, tensor)


class Domain:
    """One fixed full voxel domain and normalization, shared by all hypotheses."""
    def __init__(self, volume, parent, candidates, settings, spacing):
        centers = [parent] + candidates
        margin = float(settings['roi_extent_multiplier'])
        lo = np.floor(np.min([np.asarray(c['center_xyz']) - margin * np.sqrt(np.diag(c['shape_matrix'])) for c in centers], axis=0)) - 2
        hi = np.ceil(np.max([np.asarray(c['center_xyz']) + margin * np.sqrt(np.diag(c['shape_matrix'])) for c in centers], axis=0)) + 3
        lo = np.maximum(lo, 0).astype(int)
        hi = np.minimum(hi, np.asarray(volume.shape[::-1])).astype(int)
        if np.any(hi <= lo):
            raise ValueError('Empty parent ROI')
        zz, yy, xx = np.mgrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
        self.xyz = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(np.float64)
        values = volume[zz, yy, xx].ravel().astype(np.float64)
        self.background = float(np.median(values))
        self.amplitude = max(float(np.percentile(values, 99.5) - self.background), 1.)
        self.y = (values - self.background) / self.amplitude
        self.lo, self.hi = lo, hi
        n = len(values)
        if n < 4:
            raise ValueError('Not enough voxels to fit a local image model')
        # Bounded screening cost only; every finalist is evaluated on ALL voxels.
        self.ids = np.unique(np.linspace(0, n - 1, min(n, int(settings['screen_voxels'])), dtype=int))
        self.spacing = spacing
        self.settings = settings
        self.parent = parent
        self.volume_shape = np.asarray(volume.shape[::-1])
        self.description = dict(low_xyz=lo.tolist(), high_xyz_exclusive=hi.tolist(),
                                full_voxels=n, screen_voxels=len(self.ids),
                                sampling='deterministic evenly spaced flat indices for search; every finalist exact on full ROI',
                                background=self.background, intensity_scale=self.amplitude,
                                neighbor_exclusion='none; no GT ownership or GT ROI')

    def score(self, cells, exact=False):
        xyz, y = (self.xyz, self.y) if exact else (self.xyz[self.ids], self.y[self.ids])
        mask = np.zeros(len(y), dtype=bool)
        for cell in cells:
            delta = xyz - np.asarray(cell['center_xyz'])
            rho = np.einsum('ni,ij,nj->n', delta, np.linalg.inv(cell['shape_matrix']), delta)
            mask |= rho <= 1.
        inside = int(mask.sum())
        # The foreground and background levels are fit independently with a
        # nonnegative contrast constraint. A mask spanning all samples cannot
        # lower the constant-background fit.
        mean = float(y.mean())
        variance = float(np.mean((y - mean) ** 2))
        if 0 < inside < len(y):
            low = float(y[~mask].mean())
            high = max(low, float(y[mask].mean()))
            if high == low:
                low = high = mean
        else:
            low = high = mean
        residual = y - np.where(mask, high, low)
        mse = float(np.mean(residual * residual))
        normalized = mse / max(variance, 1e-12)
        # Explicit experimental priors, no anatomy/dataset branching. These
        # are not a theorem that fluorescence uniquely establishes identity.
        complexity = float(self.settings['extra_body_penalty']) * max(0, len(cells) - 1)
        motion = shape = 0.
        if cells:
            centroid = combine(cells, 'joint')
            delta = (np.asarray(centroid['center_xyz']) - self.parent['center_xyz']) * self.spacing
            inverse = np.linalg.inv(physical_shape(self.parent, self.spacing))
            motion = float(self.settings['motion_weight']) * float(delta @ inverse @ delta)
            prev_volume = np.sqrt(np.linalg.det(self.parent['shape_matrix']))
            new_volume = sum(np.sqrt(np.linalg.det(c['shape_matrix'])) for c in cells)
            shape = float(self.settings['volume_weight']) * float(np.log(new_volume / prev_volume) ** 2)
        total = normalized + complexity + motion + shape
        return dict(residual=mse, normalized_residual=normalized, null_residual=variance,
                    absolute_difference=float(np.abs(residual).mean()),
                    signed_difference=float(residual.mean()), complexity=complexity,
                    motion=motion, shape=shape, total=total, foreground_level=high,
                    background_level=low, intensity_scale=self.amplitude,
                    occupied_voxels=inside, evaluated_voxels=len(y), exact_full_roi=bool(exact))

    def valid(self, cells):
        for cell in cells:
            center = np.asarray(cell['center_xyz'])
            extent = np.sqrt(np.diag(cell['shape_matrix']))
            # Search domain containment is a numerical optimization bound, not
            # a division classifier. It ensures comparable fixed support.
            if np.any(center < 0) or np.any(center >= self.volume_shape):
                return False
            if np.any(center - extent < self.lo - 1) or np.any(center + extent > self.hi + 1):
                return False
            if np.linalg.eigvalsh(physical_shape(cell, self.spacing)).min() < float(self.settings['minimum_axis']) ** 2:
                return False
        return True


def perturb(cell, operation, axis, amount, spacing):
    center = np.asarray(cell['center_xyz']).copy()
    tensor = physical_shape(cell, spacing)
    vals, vectors = np.linalg.eigh(tensor)
    if operation == 'translation':
        center[axis] += amount / spacing[axis]
    elif operation == 'axis_scale':
        vals[axis] *= math.exp(2 * amount)
        tensor = vectors @ np.diag(vals) @ vectors.T
    elif operation == 'rotation':
        rotation = Rotation.from_rotvec(np.eye(3)[axis] * amount).as_matrix()
        tensor = rotation @ tensor @ rotation.T
    inv = np.diag(1. / spacing)
    return geometry(cell['cell_id'], center, inv @ tensor @ inv)


def pull(domain, seed, trace, frame, parent, hid, settings):
    current = copy.deepcopy(seed)
    best = domain.score(current)
    seed_exact = domain.score(current, exact=True)
    trace.emit(frame=frame, cell_id=parent['cell_id'], kind='hypothesis', hypothesis_id=hid,
               previous=[parent], proposed=current, accepted=current,
               cost_before=None, cost_after=seed_exact['total'], terms=seed_exact, decision='evaluated',
               reason='Seed recomputed on every voxel before sampled search; retained as exact fallback', roi=domain.description)
    trace.emit(frame=frame, cell_id=parent['cell_id'], kind='hypothesis', hypothesis_id=hid,
               previous=[parent], proposed=current, accepted=current,
               cost_before=None, cost_after=best['total'], terms=best,
               decision='evaluated', reason='Seed evaluated on fixed search sample; global assignment pending', roi=domain.description)
    for round_index, fraction in enumerate(settings['step_fractions']):
        for body in range(len(current)):
            for operation in ('translation', 'axis_scale', 'rotation'):
                for axis in range(3):
                    for sign in (-1., 1.):
                        check_cancelled()
                        amount = sign * float(fraction)
                        if operation == 'translation':
                            amount *= cell_radius(parent, domain.spacing)
                        elif operation == 'rotation':
                            amount *= math.pi / 2
                        trial = copy.deepcopy(current)
                        trial[body] = perturb(trial[body], operation, axis, amount, domain.spacing)
                        if not domain.valid(trial):
                            # No fake cost assigned to a proposal outside numerical domain.
                            trace.emit(frame=frame, cell_id=parent['cell_id'], kind='perturb', hypothesis_id=hid,
                                       previous=[parent], proposed=trial, accepted=current,
                                       cost_before=best['total'], cost_after=None, terms={},
                                       decision='rejected', reason='Outside fixed ROI or minimum numerical axis; residual not evaluated',
                                       operation=operation, axis=axis, amount=amount, search_round=round_index, evaluated=False)
                            continue
                        value = domain.score(trial)
                        before = best['total']
                        improved = value['total'] < before - 1e-12
                        if improved:
                            current, best = trial, value
                        trace.emit(frame=frame, cell_id=parent['cell_id'], kind='perturb', hypothesis_id=hid,
                                   previous=[parent], proposed=trial, accepted=current,
                                   cost_before=before, cost_after=value['total'], terms=value,
                                   decision='accepted' if improved else 'rejected',
                                   reason='Local objective improved; global assignment pending' if improved else 'Local objective did not improve',
                                   operation=operation, axis=axis, amount=amount, search_round=round_index, evaluated=True)
    exact = domain.score(current, exact=True)
    if exact['total'] > seed_exact['total'] + 1e-12:
        trace.emit(frame=frame, cell_id=parent['cell_id'], kind='hypothesis', hypothesis_id=hid,
                   previous=[parent], proposed=current, accepted=seed,
                   cost_before=seed_exact['total'], cost_after=exact['total'], terms=exact, decision='rejected',
                   reason='Sampled pulling worsened full ROI objective; exact seed restored', roi=domain.description)
        current, exact = copy.deepcopy(seed), seed_exact
    trace.emit(frame=frame, cell_id=parent['cell_id'], kind='hypothesis', hypothesis_id=hid,
               previous=[parent], proposed=current, accepted=current,
               cost_before=None, cost_after=exact['total'], terms=exact, decision='evaluated',
               reason='Finalist recomputed on every voxel of fixed ROI; global assignment pending', roi=domain.description)
    return current, exact


def solve_assignment(parents, candidates, hypotheses, birth_cost, disappearance_cost):
    from hayes_tracking import solve_assignment as spatial_assignment
    check_cancelled()
    return spatial_assignment(parents, candidates, hypotheses, birth_cost, disappearance_cost)


def track_frame(volume, previous, candidates, frame, trace, settings, spacing, next_id):
    hypotheses = []
    raw_winners = {}
    from hayes_tracking.hierarchy import extra_seeds
    parent_distances = (np.linalg.norm(
        (np.asarray([p['center_xyz'] for p in previous])[:, None, :]
         - np.asarray([c['center_xyz'] for c in candidates])[None, :, :]) * spacing, axis=2)
        if candidates and previous else np.empty((len(previous), len(candidates))))
    for pi, parent in enumerate(previous):
        radius = cell_radius(parent, spacing)
        center = np.asarray(parent['center_xyz'])
        distances = np.asarray([np.linalg.norm((np.asarray(c['center_xyz']) - center) * spacing) for c in candidates])
        allowed = [i for i, d in enumerate(distances) if d <= float(settings['search_radius_multiplier']) * radius]
        original_allowed = list(allowed)
        nearest = (np.flatnonzero(parent_distances[pi] == parent_distances.min(axis=0)).tolist()
                   if candidates else [])
        allowed = sorted(set(allowed) | set(nearest))
        trace.emit(frame=frame, cell_id=parent['cell_id'], kind='nearest_parent_supplement',
                   hypothesis_id='coverage', previous=[parent], proposed=[], accepted=[],
                   cost_before=None, cost_after=None, terms={}, decision='evaluated',
                   reason='Nearest previous parent is an additional proposal, not forced ancestry; births still compete.',
                   original_indices=original_allowed, added_indices=sorted(set(allowed)-set(original_allowed)),
                   nearest_parent_indices=nearest)
        nearby = [candidates[i] for i in allowed]
        trace.emit(frame=frame, cell_id=parent['cell_id'], kind='candidate_search', hypothesis_id='search',
                   previous=[parent], proposed=[], accepted=[], cost_before=None, cost_after=None, terms={},
                   decision='evaluated', reason='Physical search domain determined before looking at residual costs',
                   search=dict(parent_equivalent_radius=radius, radius_multiplier=float(settings['search_radius_multiplier']),
                               radius=radius * float(settings['search_radius_multiplier']), metric_spacing_xyz=spacing.tolist(),
                               candidates=[dict(cell_id=c['cell_id'], distance=float(distances[i]), included=i in allowed) for i, c in enumerate(candidates)]))
        domain = Domain(volume, parent, nearby, settings, spacing)
        seeds = []
        for ci in allowed:
            candidate = candidates[ci]
            # Both candidate geometry and previous body moved to candidate
            # location compete; single-body search is not limited to uniform scale.
            moved = geometry(parent['cell_id'], candidate['center_xyz'], parent['shape_matrix'])
            seeds += [('continuation', [ci], [candidate]), ('continuation', [ci], [moved])]
        # Merge hypothesis consumes multiple independent detector peaks as ONE
        # body. Pair union and one-body moment competitor receive equal pulling.
        for left, right in itertools.combinations(allowed, 2):
            pair = [candidates[left], candidates[right]]
            seeds += [('division', [left, right], pair),
                      ('merge_correction', [left, right], [combine(pair, parent['cell_id'])])]
        # Pure motion may recover detector dropouts, but cannot compete for a
        # real candidate invisibly; it is only proposed when none is in range.
        if not allowed:
            seeds.append(('unobserved_continuation', [], [parent]))
        seeds.extend(extra_seeds(sys.modules[__name__], volume, parent, candidates,
                                 allowed, domain, spacing, trace, frame))
        for si, (kind, indices, seed) in enumerate(seeds):
            hid = f'f{frame:04}_{parent["cell_id"]}_{si:04}_{kind}'
            fitted, terms = pull(domain, seed, trace, frame, parent, hid, settings)
            if kind == 'unobserved_continuation':
                terms['unobserved_penalty'] = float(settings['unobserved_penalty'])
                terms['total'] += terms['unobserved_penalty']
            hypothesis = dict(parent_index=pi, source_indices=indices, cells=fitted,
                              kind=kind, hypothesis_id=hid, terms=terms)
            hypotheses.append(hypothesis)
        eligible = [h for h in hypotheses if h['parent_index'] == pi]
        if eligible:
            raw_winners[parent['cell_id']] = min(eligible, key=lambda h: h['terms']['residual'])['hypothesis_id']
        progress('tracking', frame, pi + 1, len(previous), f'Evaluated all hypotheses for {parent["cell_id"]}')
    chosen, solver = solve_assignment(previous, candidates, hypotheses,
                                       float(settings['birth_cost']), float(settings['disappearance_cost']))
    chosen_ids = {h['hypothesis_id'] for h in chosen}
    cells, edges = [], []
    for hypothesis in chosen:
        pi = hypothesis['parent_index']
        parent = previous[pi] if pi is not None else None
        kind = hypothesis['kind']
        selected = []
        for child in hypothesis['cells']:
            if parent is not None and len(hypothesis['cells']) == 1:
                cid, parent_id = parent['cell_id'], parent.get('parent_id')
            else:
                cid, next_id = f'cell_{next_id:05}', next_id + 1
                parent_id = parent['cell_id'] if parent else None
            output = geometry(cid, child['center_xyz'], child['shape_matrix'], parent_id=parent_id,
                              source_candidate_ids=[candidates[i]['cell_id'] for i in hypothesis['source_indices']],
                              event=kind, hypothesis_id=hypothesis['hypothesis_id'])
            selected.append(output)
            cells.append(output)
            if parent is not None:
                edges.append(dict(from_frame=frame - 1, from_cell_id=parent['cell_id'],
                                  to_frame=frame, to_cell_id=cid, kind='division' if len(hypothesis['cells']) == 2 else 'continuation'))
        trace.emit(frame=frame, cell_id=parent['cell_id'] if parent else selected[0]['cell_id'],
                   kind='decision' if parent else 'birth', hypothesis_id=hypothesis['hypothesis_id'],
                   previous=[parent] if parent else [], proposed=hypothesis['cells'], accepted=selected,
                   cost_before=None, cost_after=hypothesis['terms']['total'], terms=hypothesis['terms'],
                   decision='accepted', reason=f'Global assignment chose {kind}; candidate ownership jointly enforced',
                   decision_kind=kind, global_assignment=solver,
                   source_candidate_ids=[candidates[i]['cell_id'] for i in hypothesis['source_indices']],
                   raw_residual_winner=raw_winners.get(parent['cell_id']) if parent else None)
    rejected_options = list(hypotheses)
    rejected_options += [dict(parent_index=pi, source_indices=[], cells=[], kind='disappearance',
                             hypothesis_id=f'{p["cell_id"]}_disappearance', terms=dict(total=float(settings['disappearance_cost'])))
                         for pi, p in enumerate(previous)]
    rejected_options += [dict(parent_index=None, source_indices=[ci], cells=[c], kind='birth',
                             hypothesis_id=f'{c["cell_id"]}_birth', terms=dict(total=float(settings['birth_cost'])))
                         for ci, c in enumerate(candidates)]
    for hypothesis in rejected_options:
        if hypothesis['hypothesis_id'] not in chosen_ids:
            parent = previous[hypothesis['parent_index']] if hypothesis['parent_index'] is not None else None
            trace.emit(frame=frame, cell_id=parent['cell_id'] if parent else hypothesis['cells'][0]['cell_id'], kind='decision', hypothesis_id=hypothesis['hypothesis_id'],
                       previous=[parent] if parent else [], proposed=hypothesis['cells'], accepted=[], cost_before=None,
                       cost_after=hypothesis['terms']['total'], terms=hypothesis['terms'], decision='rejected',
                       reason='Not selected by global assignment; local improvement alone does not establish lineage',
                       decision_kind=hypothesis['kind'])
    return cells, edges, next_id, dict(frame=frame, solver=solver, raw_residual_winners=raw_winners,
                                      chosen_hypotheses=sorted(chosen_ids), evaluated_hypotheses=len(hypotheses))


def run(args):
    global _CHILD
    config, section, resources = load_config(args.config, args.cpp_root)
    if args.validate_only:
        print(json.dumps(dict(valid=True, schema=SCHEMA, resources={k: str(v) for k, v in resources.items()})), flush=True)
        return
    if args.input_dir is None or args.output is None or args.start is None or args.end is None:
        raise ValueError('--input-dir, --output, --start, --end required for a run')
    if args.start < 0 or args.end < args.start:
        raise ValueError('Frame interval is invalid')
    paths = discover_frames(args.input_dir, args.start, args.end)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output).free < 256 * (1 << 20):
        raise ValueError('At least 256 MiB free disk required for trace and native logs')
    if (output / 'manifest.json').exists():
        raise ValueError('Output already has a manifest; use a new output directory')
    spacing = np.asarray(section['spacing_xyz'], dtype=float)
    settings = section['optimization']
    manifest = dict(schema=SCHEMA, status='running', method='Whole 3D basin hierarchy proposals, nearest parent coverage, original residual pulling and spatial assignment',
                    coordinate_system=dict(order='xyz', units='raw_voxel', spacing_xyz=spacing.tolist(),
                                           spacing_units='relative XY pixels, not micrometers'),
                    events_file='events.jsonl', lineage_file='lineage.json', frames=[],
                    input_directory=str(args.input_dir.resolve()), start=args.start, end=args.end,
                    config_path=str(args.config.resolve()), config_sha256=sha(args.config),
                    code_sha256=sha(__file__), resources={k: dict(path=str(v), sha256=sha(v)) for k, v in resources.items()},
                    gt_reads=0, nn_training=False, ml_enabled=False, settings=settings,
                    trace_scope=args.trace_level,
                    detector_mode='native_brightness_only',
                    limitations=['Experimental 3D extension, not exact reproduction of published 2D algorithm',
                                 'Framewise global assignment; no multi-frame universe ensemble or backward lineage selection',
                                 'No ground truth, masks or manual initialization used during inference',
                                 'Fitted fluorescence residual does not uniquely establish biological identity or boundary',
                                 'Explicit generic motion, volume, extra-body and birth penalties are uncalibrated priors',
                                 'Every Cell Lumen detection is consumed; unresolved extra candidates may become births',
                                 'Nearest-parent supplement bypasses radius only for this route; finite proposal search can miss better assignments',
                                 'Center containment exclusion uses approximate ellipsoids, not biological masks',
                                 '3D watershed adjacency proposes divisions; a dark valley alone does not prove division',
                                 'All saddle levels supply larger connected basin unions; hierarchy is not exhaustive connected subset search',
                                 'Search uses deterministic sampled voxels; finalists use full common voxel ROI'],
                    created_unix=time.time())
    write_json(output / 'manifest.json', manifest)
    trace = Trace(output, args.trace_level)
    lineage = dict(schema=SCHEMA, coordinate_system=manifest['coordinate_system'], gt_reads=0,
                   frames=[], edges=[], decisions=[])
    try:
        resolved = brightness_config(yaml.safe_load(resources['source_config'].read_text()))
        native_config = output / 'brightness_config.yaml'
        native_config.write_text(yaml.safe_dump(resolved, sort_keys=False))
        sources = output / 'sources'
        sources.mkdir()
        shutil.copy2(__file__, sources / Path(__file__).name)
        shutil.copytree(Path(__file__).parent / 'hayes_tracking', sources / 'hayes_tracking',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy2(args.config, sources / 'run_config.yaml')
        shutil.copy2(resources['source_config'], sources / 'source_config.yaml')
        cache_frames = {}
        if args.reuse_detections:
            cache_path = args.reuse_detections.resolve()
            cache_manifest = json.loads((cache_path / 'manifest.json').read_text())
            cache_seal = json.loads((cache_path / 'prediction_seal.json').read_text())
            if cache_manifest['status'] != 'complete' or cache_seal['manifest_sha256'] != sha(cache_path / 'manifest.json'):
                raise ValueError('Cached detections require a complete sealed source run')
            for name in ('binary', 'source_config'):
                if cache_manifest['resources'][name]['sha256'] != sha(resources[name]):
                    raise ValueError(f'Cached detections use different {name}')
            if cache_manifest['brightness_config_sha256'] != sha(native_config):
                raise ValueError('Cached detections use a different native brightness config')
            cache_frames = {f['frame']: f for f in cache_manifest['frames']}
            manifest['detection_cache'] = dict(path=str(cache_path), manifest_sha256=sha(cache_path / 'manifest.json'),
                                              policy='Native input TIFF, binary, brightness config, CSV and detection geometry hashes checked; source log hash checked when recorded; tracker always reruns')
        manifest['brightness_config_sha256'] = sha(native_config)
        detections = {}
        for current, (frame, image) in enumerate(paths.items(), 1):
            check_cancelled()
            progress('segmentation', frame, current, len(paths), 'Running native Cell Lumen brightness detection')
            frame_dir = output / 'segmentation' / f'f{frame:04}'
            frame_dir.mkdir(parents=True)
            native_csv = frame_dir / 'cells.csv'
            native_log = frame_dir / 'native.log'
            command = [str(resources['binary']), '--cell-lumen', str(image), str(frame_dir), str(native_config), str(native_csv)]
            reused = frame in cache_frames
            if reused:
                cached = cache_frames[frame]
                if cached['image_sha256'] != sha(image):
                    raise ValueError(f'Cached raw frame {frame} hash mismatch')
                previous_csv = cache_path / cached['native_csv']
                previous_log = cache_path / cached['native_log']
                if sha(previous_csv) != cached['native_csv_sha256']:
                    raise ValueError(f'Cached detection CSV {frame} hash mismatch')
                if cached.get('native_log_sha256') and sha(previous_log) != cached['native_log_sha256']:
                    raise ValueError(f'Cached native log {frame} hash mismatch')
                saved_detections = cache_path / cached['detections_path']
                if sha(saved_detections) != cached['detection_sha256']:
                    raise ValueError(f'Cached detection geometry {frame} hash mismatch')
                parsed_cells, parsed_scale = read_native_csv(previous_csv, previous_log.read_text(), frame)
                if parsed_scale != cached['native_z_scale'] or parsed_cells != json.loads(saved_detections.read_text())['cells']:
                    raise ValueError(f'Cached log calibration disagrees with sealed geometry at frame {frame}')
                shutil.copy2(previous_csv, native_csv)
                shutil.copy2(previous_log, native_log)
                result = 0
            else:
                with native_log.open('w') as log:
                    _CHILD = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                    while _CHILD.poll() is None:
                        if _CANCELLED:
                            _CHILD.terminate()
                        time.sleep(.2)
                    result = _CHILD.returncode
                    _CHILD = None
            check_cancelled()
            if result != 0 or not native_csv.exists():
                raise RuntimeError(f'Native detector failed at frame {frame}; see {native_log}')
            cells, zscale = read_native_csv(native_csv, native_log.read_text(), frame)
            if not cells:
                progress('segmentation', frame, current, len(paths), 'No candidates; recorded empty brightness result')
            detections[frame] = cells
            detection_path = frame_dir / 'detections.json'
            write_json(detection_path, dict(frame=frame, cells=cells, native_z_scale=zscale))
            with tifffile.TiffFile(image) as tif:
                shape = list(tif.series[0].shape)
            if len(shape) != 3:
                raise ValueError(f'Expected 3D TIFF, got {shape}')
            manifest['frames'].append(dict(frame=frame, image_path=str(image), image_sha256=sha(image),
                                           shape_zyx=shape, detections_path=str(detection_path.relative_to(output)),
                                           detection_sha256=sha(detection_path), native_csv=str(native_csv.relative_to(output)),
                                           native_csv_sha256=sha(native_csv), native_log=str(native_log.relative_to(output)),
                                           native_log_sha256=sha(native_log), detections_reused=bool(reused),
                                           native_z_scale=zscale, command=command))
            write_json(output / 'manifest.json', manifest)
        previous = []
        next_id = 1
        for index, (frame, image) in enumerate(paths.items()):
            check_cancelled()
            if index == 0:
                for candidate in detections[frame]:
                    cell = geometry(f'cell_{next_id:05}', candidate['center_xyz'], candidate['shape_matrix'],
                                    parent_id=None, source_candidate_ids=candidate['source_candidate_ids'], event='initialization')
                    previous.append(cell)
                    next_id += 1
                    trace.emit(frame=frame, cell_id=cell['cell_id'], kind='initialization', hypothesis_id='initialization',
                               previous=[], proposed=[candidate], accepted=[cell], cost_before=None, cost_after=None, terms={},
                               decision='accepted', reason='First frame initialized by native Cell Lumen brightness only; no GT')
                lineage['frames'].append(dict(frame=frame, cells=previous))
            else:
                volume = tifffile.imread(image)
                if not np.all(np.isfinite(volume)):
                    raise ValueError(f'Nonfinite TIFF samples at frame {frame}')
                previous, edges, next_id, decision = track_frame(volume, previous, detections[frame], frame,
                                                                 trace, settings, spacing, next_id)
                lineage['frames'].append(dict(frame=frame, cells=previous))
                lineage['edges'].extend(edges)
                lineage['decisions'].append(decision)
            write_json(output / 'lineage.json', lineage)
            progress('tracking', frame, index + 1, len(paths), f'Committed {len(previous)} tracked cells for frame {frame}')
        trace.close()
        manifest.update(status='complete', completed_unix=time.time(), event_count=trace.seq,
                        events_sha256=sha(output / 'events.jsonl'), lineage_sha256=sha(output / 'lineage.json'),
                        executed_event_counts=dict(trace.counts))
        write_json(output / 'manifest.json', manifest)
        write_json(output / 'prediction_seal.json', dict(schema=SCHEMA, gt_reads=0,
                   manifest_sha256=sha(output / 'manifest.json'), events_sha256=manifest['events_sha256'],
                   lineage_sha256=manifest['lineage_sha256'], created_unix=time.time()))
        progress('complete', args.end, len(paths), len(paths), 'Sequence and immutable replay evidence completed')
    except BaseException as error:
        trace.close()
        manifest.update(status='cancelled' if isinstance(error, InterruptedError) else 'failed',
                        error=str(error), event_count=trace.seq, completed_unix=time.time())
        write_json(output / 'manifest.json', manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cpp-root', type=Path)
    parser.add_argument('--reuse-detections', type=Path, help='Reuse sealed, hash-checked native detections; always rerun tracker')
    parser.add_argument('--trace-level', choices=('full', 'decisions'), default='full',
                        help='Full replay by default; decisions omits perturb events but still executes every trial')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    try:
        run(args)
    except Exception as error:
        print(json.dumps(dict(type='error', message=str(error))), flush=True)
        sys.exit(130 if isinstance(error, InterruptedError) else 1)


if __name__ == '__main__':
    main()
