#!/usr/bin/env python3
"""Refit unsupported final centers from the TIFF after the complete family tracker.

Use --input-dir, --start and --end for a fresh sequence. Alternatively use
--tracked and --baseline to reuse hash-matched predictions and native candidates.
An optional profile compares disconnected lights with stationary 3D image
templates. This stage has no GT input and never adds, removes or relinks cells.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from cell_lumen_radial_center_detector import supported_center
from hayes_hierarchy_runtime import resolve_resource
from hayes_temporal_runtime import (
    StageStore, Volumes, digest_bytes, read_json, retry_io, sha, validate_baseline, write_json,
)
from hayes_tracking.ellipsoid_contact import body_intersection
from hayes_tracking.final_contact import separate_final_ellipsoids

SCRIPTS = Path(__file__).resolve().parent


def competing_sources(body, native):
    """A final body spans separate detections but its center lies in none of them."""
    sources = []
    center = np.asarray(body['center_xyz'])
    radius = np.sqrt(np.diag(body['shape_matrix']))
    for candidate in native:
        delta = center - candidate['center_xyz']
        shape = np.asarray(candidate['shape_matrix'])
        if np.any(np.abs(delta) >= radius + np.sqrt(shape.diagonal())):
            continue
        if delta @ np.linalg.solve(shape, delta) <= 1.:
            return []
        if body_intersection(body, candidate):
            sources.append(candidate)
    if any(not body_intersection(a, b) for a, b in combinations(sources, 2)):
        return [c['cell_id'] for c in sources]
    return []


def correct_frame(cells, native, image_loader, spacing, extent):
    proposals, moves = [], {}
    image = None
    for i, body in enumerate(cells):
        sources = competing_sources(body, native)
        if sources:
            if image is None:
                image = image_loader()
            center = supported_center(body, cells, image, spacing, extent)
            if center is not None and not np.array_equal(center, body['center_xyz']):
                moves[i] = dict(id=body['cell_id'], native=sources, before=body['center_xyz'], after=center)
                proposals.append(dict(body, center_xyz=center))
                continue
        proposals.append(body)
    # Degenerate proposed centers cannot share a positive-volume final body.
    # Reverting one trial can coincide with another; resolve until stable.
    while moves:
        centers = {}
        revert = set()
        for i, body in enumerate(proposals):
            key = tuple(body['center_xyz'])
            if key in centers:
                revert.update((i, centers[key]))
            else:
                centers[key] = i
        revert.intersection_update(moves)
        if not revert:
            break
        for i in revert:
            proposals[i] = cells[i]
            del moves[i]
    separated, contacts = separate_final_ellipsoids(proposals) if moves else (cells, [])
    return dict(cells=separated, moves=list(moves.values()), contacts=contacts)


def upstream_profile(profile):
    doc = yaml.safe_load(profile.read_text())
    if doc['schema'] != 'cell_lumen_supported_final_center_v1':
        raise ValueError('Expected the supported final center experiment profile')
    binding = doc['upstream']
    path = resolve_resource(binding['path'], SCRIPTS.parent)
    if sha(path) != binding['sha256']:
        raise ValueError('The upstream family tracking profile has changed')
    return path


def absent_review_policy(document):
    """Validate the optional, separately pinned image explanation experiment."""
    policy = document.get('absent_background_review')
    if policy is None:
        return None
    source = SCRIPTS/'hayes_joint/absent_background.py'
    count = policy.get('max_reference_frames') if isinstance(policy, dict) else None
    if (not isinstance(policy, dict)
            or policy.get('method') != 'fixed_location_during_absence'
            or type(count) is not int or count < 3
            or sha(source) != policy.get('source_sha256')
            or sha(SCRIPTS/'hayes_joint/fragment_texture.py') != policy.get('template_source_sha256')):
        raise ValueError('Unknown or modified absent background review model')
    return policy


def classification_policy(document):
    """Retaining provisional labels is explicit; historical profiles keep theirs."""
    policy = document.get('classification_policy')
    if policy not in (None, 'retain_unconfirmed_artifact_proposals'):
        raise ValueError('Unknown classification policy')
    return policy


def refine(profile, tracked, baseline, output):
    parent = upstream_profile(profile)
    document = yaml.safe_load(profile.read_text())
    policy = document.get('artifact_review')
    absent_policy = absent_review_policy(document)
    category_policy = classification_policy(document)
    if policy is not None:
        artifact_source = SCRIPTS/'hayes_joint/fragment_texture.py'
        if (not isinstance(policy, dict) or policy.get('method') not in ('fixed_fluorescence', 'corroborated_fixed_fluorescence')
                or sha(artifact_source) != policy.get('source_sha256')):
            raise ValueError('Unknown or modified stationary fluorescence classifier')
    manifest, baseline_lineage, base = validate_baseline(baseline)
    tracked_seal = tracked / 'prediction_seal.json'
    seal = read_json(tracked_seal)
    if (seal.get('status') != 'complete' or seal.get('gt_access') is not False
            or seal['stamp']['config_sha256'] != sha(parent)
            or seal['stamp']['baseline_manifest_sha256'] != base['manifest_sha256']
            or seal['stamp']['baseline_lineage_sha256'] != base['lineage_sha256']
            or seal['lineage_sha256'] != sha(tracked / 'lineage.json')):
        raise ValueError('Tracked poses and native candidates must belong to the same verified run')
    def stamp():
        inputs = dict(profile_sha256=sha(profile), upstream_profile_sha256=sha(parent),
                    tracked_seal_sha256=sha(tracked_seal), tracked_lineage_sha256=sha(tracked/'lineage.json'),
                    baseline_manifest_sha256=sha(baseline/'manifest.json'), sources={name:sha(SCRIPTS/name) for name in
                    ('hayes_supported_center_runtime.py','cell_lumen_radial_center_detector.py',
                     'cell_lumen_surface_detector.py','hayes_joint/birth_shape.py','hayes_tracking/candidate_contact.py','hayes_tracking/final_contact.py',
                     'hayes_tracking/ellipsoid_contact.py','hayes_temporal_runtime.py')})
        if category_policy is not None:
            inputs['sources']['hayes_joint/classification_review.py'] = sha(SCRIPTS/'hayes_joint/classification_review.py')
        if policy is not None:
            inputs['sources']['hayes_joint/fragment_texture.py'] = sha(artifact_source)
            inputs['sources']['hayes_tracking/contact_refinement.py'] = sha(SCRIPTS/'hayes_tracking/contact_refinement.py')
        if absent_policy is not None:
            for name in ('hayes_joint/absent_background.py', 'hayes_joint/fragment_texture.py',
                         'hayes_tracking/contact_refinement.py'):
                inputs['sources'][name] = sha(SCRIPTS/name)
        return inputs
    inputs = stamp()
    store = StageStore(output/'stages', inputs)
    volumes = Volumes(manifest)
    tracked_lineage = read_json(tracked/'lineage.json')
    records = {r['frame']: r for r in manifest['frames']}
    frames = []
    for frame in tracked_lineage['frames']:
        f = frame['frame']
        record = records[f]
        def compute():
            raw = retry_io((baseline/record['detections_path']).read_bytes)
            if digest_bytes(raw) != record['detection_sha256']:
                raise ValueError(f'Native candidates changed at frame {f}')
            return correct_frame(frame['cells'], json.loads(raw)['cells'], lambda:volumes.get(f),
                                 np.array(manifest['coordinate_system']['spacing_xyz']), manifest['settings']['roi_extent_multiplier'])
        result = store.get(f'centers/f{f:04}.json', compute)
        frames.append(dict(frame,cells=result['cells']))
    lineage = dict(tracked_lineage, frames=frames, geometry_mode='Radial center fit for a body spanning competing native detections')
    if policy is not None:
        from hayes_joint.fragment_texture import annotate_fixed_fragments

        def classify():
            annotated, evidence = annotate_fixed_fragments(
                lineage, manifest, volumes, corroborate=policy['method']=='corroborated_fixed_fluorescence')
            return dict(frames=annotated['frames'], evidence=evidence)

        lineage['frames'] = store.get('fixed_fragments.json', classify)['frames']
    if absent_policy is not None:
        from hayes_joint.absent_background import annotate_absent_background

        def review_absent_texture():
            annotated, evidence = annotate_absent_background(
                lineage, manifest, volumes,
                max_reference_frames=absent_policy['max_reference_frames'])
            return dict(frames=annotated['frames'], evidence=evidence)

        lineage['frames'] = store.get('absent_background.json', review_absent_texture)['frames']
        lineage['background_review_mode'] = (
            'Experimental fixed image explanation; abnormal labels need human review. '
            'All detected objects, shapes and lineage edges are retained.')
    if category_policy is not None:
        from hayes_joint.classification_review import retain_uncertain_objects

        def review_categories():
            reviewed, report = retain_uncertain_objects(lineage, baseline_lineage)
            return dict(frames=reviewed['frames'], evidence=report)

        category_result = store.get('classification_review.json', review_categories)
        lineage['frames'] = category_result['frames']
        lineage['classification_policy'] = category_result['evidence']['policy']
    if inputs != stamp():
        raise ValueError('Inputs changed during center refinement')
    write_json(output/'lineage.json', lineage)
    write_json(output/'prediction_seal.json', dict(status='complete',gt_access=False,stamp=inputs,
               lineage_sha256=sha(output/'lineage.json'),stage_hashes=store.outputs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('config','output','tracked','baseline','input-dir'):
        p.add_argument('--'+flag, type=Path, required=flag in ('config','output'))
    p.add_argument('--start',type=int)
    p.add_argument('--end',type=int)
    args = p.parse_args()
    out, profile = args.output.resolve(), args.config.resolve()
    upstream = upstream_profile(profile)
    if args.input_dir:
        if args.tracked or args.baseline or args.start is None or args.end is None or args.end <= args.start:
            p.error('Specify a raw sequence and a consecutive interval')
        args.tracked = out/'upstream'
        subprocess.run([sys.executable,str(SCRIPTS/'hayes_transient_runtime.py'),'--config',str(upstream),
                        '--input-dir',str(args.input_dir),'--start',str(args.start),'--end',str(args.end),
                        '--output',str(args.tracked)],check=True)
        args.baseline = args.tracked/'family/upstream_texture/upstream/baseline'
    elif not args.tracked or not args.baseline or args.start is not None or args.end is not None:
        p.error('Provide both --tracked and --baseline when reusing a completed run')
    if any(source.resolve()==out or source.resolve() in out.parents for source in (args.tracked,args.baseline)):
        p.error('Use a separate output folder')
    refine(profile,args.tracked.resolve(),args.baseline.resolve(),out)


if __name__=='__main__':
    main()
