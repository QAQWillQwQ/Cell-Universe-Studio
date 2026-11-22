#!/usr/bin/env python3
"""Experimental offline Cell Lumen body and lineage inference on consecutive raw TIFFs.

Use --input-dir --start --end for a new sequence. Previously sealed upstream
runs can instead be supplied with --baseline and --temporal. Predictions and
per-stage choices can be checked against GT separately after this run.
"""
from pathlib import Path
import argparse
import importlib.metadata
import subprocess
import sys

from hayes_temporal_runtime import (StageStore, Volumes, canonical, digest_bytes,
                                    read_json, sha, validate_baseline, write_json)
import numpy as np
import yaml

from hayes_hierarchy_runtime import resolve_resource
from hayes_tracking.assignment import selected_conflicts
from hayes_tracking.final_contact import separate_final_ellipsoids
from hayes_tracking.temporal_evidence import texture_descriptor, texture_affinity
from hayes_tracking.temporal_linkage import link_sequence, reference_after_body_merges
from hayes_tracking.temporal_timing import retime
from hayes_joint.artifacts import annotate_artifact_tracks, annotate_fragment_review
from hayes_joint.physical_evidence import feasible_timing_case, repair_geometry
from hayes_joint.center_anchors import refine_centers
from hayes_joint.continuation import continuation_support
from hayes_joint.pose import refine_native_poses
from hayes_joint.birth_shape import refine_retimed_extents

SCRIPTS = Path(__file__).resolve().parent


def read_profile(path):
    config = yaml.safe_load(path.read_text())
    if config['schema'] != 'cell_lumen_joint_body_v1':
        raise ValueError('Expected joint body detection profile')
    if config['division_model'] not in ('predictive_separation', 'empirical_gaussian'):
        raise ValueError('Unknown daughter separation model')
    if config.get('temporal_reference_policy', 'legacy') not in ('legacy', 'incremental'):
        raise ValueError('Unknown temporal reference policy')
    if config.get('center_refinement') not in (None, 'bracketed_native'):
        raise ValueError('Unknown center refinement')
    if config.get('persistence_evidence') not in (None, 'hierarchy_continuation'):
        raise ValueError('Unknown persistence evidence')
    profile = resolve_resource(config['base_profile'], SCRIPTS.parent)
    if sha(profile) != config['base_profile_sha256']:
        raise ValueError('Base detection profile hash mismatch')
    return config, profile


def load_stage(folder, seal, filename):
    path = folder / filename
    if sha(path) != seal['stage_hashes'][filename]:
        raise ValueError(f'Temporal stage hash mismatch: {filename}')
    stage = read_json(path)
    if (stage['stamp'] != seal['stamp']
            or digest_bytes(canonical(stage['result'])) != stage['result_sha256']):
        raise ValueError(f'Temporal stage data mismatch: {filename}')
    return stage['result']


def affinity(frames, spacing, volume_get):
    values = {}
    previous = None
    for frame in frames:
        cells = frame['cells']
        volume = volume_get(frame['frame']).astype(float)
        current = [texture_descriptor(volume, cell, [other for other in cells if other is not cell], spacing)
                   for cell in cells]
        ids = [cell['cell_id'] for cell in cells]
        if previous is not None:
            parent_ids, descriptors = previous
            values[frame['frame']] = dict(frame=frame['frame'], parents=parent_ids, children=ids,
                                           values=[[texture_affinity(a, b) for b in current] for a in descriptors])
        previous = ids, current
    return values


def sources():
    paths = [Path(__file__).resolve(), SCRIPTS / 'hayes_temporal_runtime.py',
             *sorted(p for p in (SCRIPTS / 'hayes_joint').glob('*.py') if not p.name.startswith('._')),
             *sorted(p for p in (SCRIPTS / 'hayes_tracking').glob('*.py') if not p.name.startswith('._'))]
    return {str(path.relative_to(SCRIPTS)): sha(path) for path in paths}


def refine(config_path, baseline, temporal, output):
    config, _ = read_profile(config_path)
    reference_policy = config.get('temporal_reference_policy', 'legacy')
    manifest, hierarchy, initial_seal = validate_baseline(baseline)
    if manifest['config_sha256'] != config['base_profile_sha256']:
        raise ValueError('Baseline was generated with a different YAML')
    time_seal = read_json(temporal / 'prediction_seal.json')
    if (time_seal['status'] != 'complete' or time_seal['gt_access']
            or time_seal['stamp']['baseline_sha256'] != initial_seal['lineage_sha256']
            or time_seal['stamp']['manifest_sha256'] != initial_seal['manifest_sha256']
            or sha(temporal / 'lineage.json') != time_seal['lineage_sha256']):
        raise ValueError('Temporal evidence does not match the sealed baseline')
    stamp = dict(schema=config['schema'], config_sha256=sha(config_path), source_hashes=sources(),
                 baseline_manifest_sha256=initial_seal['manifest_sha256'],
                 temporal_seal_sha256=sha(temporal / 'prediction_seal.json'),
                 libraries={n: importlib.metadata.version(n) for n in ('numpy','scipy','tifffile')})
    store = StageStore(output / 'stages', stamp)
    volumes = Volumes(manifest)
    frames = {f['frame']: f['cells'] for f in hierarchy['frames']}
    spacing = manifest['coordinate_system']['spacing_xyz']

    def timing():
        trials = []
        for f in sorted(frames)[:-1]:
            for case in load_stage(temporal, time_seal, f'timing/f{f:04}.json'):
                candidate = feasible_timing_case(case, frames, volumes.get, np.asarray(spacing))
                if reference_policy == 'incremental':
                    from hayes_tracking.temporal_timing import review_timing_case
                    candidate = review_timing_case(candidate, frames, volumes.get, np.asarray(spacing),
                        extent=manifest['settings'].get('roi_extent_multiplier', 1.5))
                trials.append(candidate)
        geometry, evidence = retime(hierarchy, trials,
            require_scene_evidence=reference_policy == 'incremental')
        return dict(geometry=geometry, evidence=evidence)

    timed = store.get('timing.json', timing)

    def body_selection():
        provisional = link_sequence(timed['geometry'], manifest,
                                    affinity(timed['geometry']['frames'], spacing, volumes.get),
                                    reference_policy=reference_policy)
        geometry, merges = repair_geometry(provisional, manifest, lambda f: load_stage(
            temporal, time_seal, f'registration/f{f:04}.json'), volumes.get)
        if reference_policy == 'incremental':
            geometry = reference_after_body_merges(geometry, provisional, merges)
        geometry, poses = refine_native_poses(geometry, hierarchy, manifest, baseline, volumes.get)
        geometry, birth_shapes = refine_retimed_extents(geometry, timed['evidence'], manifest, baseline, volumes.get)
        preliminary = []
        for frame in geometry['frames']:
            for cell in frame['cells']:
                cell.pop('geometry_source_id', None)
            # Exactly coincident centers need an upstream identity decision.
            if selected_conflicts([dict(cells=frame['cells'])], [0])[0]:
                frame['cells'], changes = separate_final_ellipsoids(frame['cells'])
                preliminary.append(dict(frame=frame['frame'], changes=changes))
        return dict(geometry=geometry, merges=merges, poses=poses, birth_shapes=birth_shapes,
                    preliminary=preliminary)

    bodies = store.get('bodies.json', body_selection)
    geometry = bodies['geometry']
    links = store.get('links.json', lambda: link_sequence(
        geometry, manifest, affinity(geometry['frames'], spacing, volumes.get),
        division_model=config['division_model'],
        reference_policy=reference_policy,
        continuation_evidence=continuation_support(geometry['frames'], hierarchy)
        if config.get('persistence_evidence') == 'hierarchy_continuation' else None))

    def classify_and_separate():
        annotated, evidence = annotate_artifact_tracks(links, manifest, volumes.get)
        annotated, fragments = annotate_fragment_review(annotated, manifest, volumes.get)
        contacts = []
        for frame in annotated['frames']:
            frame['cells'], changes = separate_final_ellipsoids(frame['cells'])
            contacts.append(dict(frame=frame['frame'], changes=changes))
        annotated['geometry_mode'] = 'Physical timing, backward occupancy, native pose alternatives and contact correction'
        annotated['review_status'] = 'algorithm_predictions_not_reviewed'
        return dict(lineage=annotated, contacts=contacts, artifact_evidence=evidence,
                    possible_artifact_fragments=fragments)

    final = store.get('final.json', classify_and_separate)
    if sources() != stamp['source_hashes'] or sha(config_path) != stamp['config_sha256']:
        raise ValueError('Input settings or source changed during refinement')
    lineage = final['lineage']
    if config.get('center_refinement') == 'bracketed_native':
        def center_stage():
            adjusted, evidence = refine_centers(lineage, hierarchy, manifest, baseline)
            return dict(lineage=adjusted, evidence=evidence)
        lineage = store.get('center_refinement.json', center_stage)['lineage']
    if sources() != stamp['source_hashes'] or sha(config_path) != stamp['config_sha256']:
        raise ValueError('Input settings or source changed during final center refinement')
    write_json(output / 'lineage.json', lineage)
    write_json(output / 'prediction_seal.json', dict(status='complete', stamp=stamp, gt_access=False,
               lineage_sha256=sha(output / 'lineage.json'), stage_hashes=store.outputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'input-dir', 'baseline', 'temporal', 'output'):
        parser.add_argument('--' + name, type=Path, required=name in ('config','output'))
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int)
    parser.add_argument('--trace-level', choices=('decisions','full'), default='decisions')
    args = parser.parse_args()
    config, profile = read_profile(args.config)
    if args.baseline is None:
        if args.input_dir is None or args.start is None or args.end is None or args.start >= args.end:
            parser.error('New inference requires --input-dir and at least two consecutive frames')
        args.baseline = args.output / 'baseline'
        subprocess.run([sys.executable, str(SCRIPTS / 'hayes_hierarchy_runtime.py'),
                        '--config', str(profile), '--input-dir', str(args.input_dir),
                        '--start', str(args.start), '--end', str(args.end), '--trace-level', args.trace_level,
                        '--output', str(args.baseline)], check=True)
    elif args.input_dir is not None or args.start is not None or args.end is not None:
        parser.error('Choose raw inference or a sealed baseline')
    if args.temporal is None:
        args.temporal = args.output / 'temporal'
        subprocess.run([sys.executable, str(SCRIPTS / 'hayes_temporal_runtime.py'), '--baseline',
                        str(args.baseline), '--output', str(args.temporal), '--reference-policy',
                        config.get('temporal_reference_policy', 'legacy')], check=True)
    refine(args.config.resolve(), args.baseline, args.temporal, args.output / 'joint')


if __name__ == '__main__':
    main()
