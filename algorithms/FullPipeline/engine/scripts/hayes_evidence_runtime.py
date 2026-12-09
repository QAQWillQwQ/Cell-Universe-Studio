#!/usr/bin/env python3
"""Experimental raw image review and continuation completion of sealed bodies.

Uses the same configured model on every sequence. Unconfirmed artifact labels
are retained by the bound upstream profile. A body may be removed only when it
does not improve the configured block evidence and is on an unbranched endpoint.
A profile can recheck the center of an unsupported shared observation before
trimming. Previously unconnected endpoints can compete for continuation.

No GT is accepted during inference. The quadratic background, body templates
and motion mixture are modeling assumptions, not guarantees of generalization.
Use --tracked and --baseline for a sealed run, or --input-dir --start --end to
invoke the complete upstream development chain. This is not a stable preset.
"""
from copy import deepcopy
import argparse
import importlib.metadata
from pathlib import Path
import subprocess
import sys

import yaml

from hayes_hierarchy_runtime import resolve_resource
from hayes_joint.continuation import continuation_support
from hayes_joint_runtime import affinity, sources
from hayes_temporal_runtime import (
    StageStore, Volumes, read_json, retry_io, sha, validate_baseline, write_json,
)
from hayes_tracking.body_presence import score_body_presence
from hayes_tracking.block_presence import score_block_presence
from hayes_tracking.body_rejection import trim_unsupported_endpoints
from hayes_tracking.endpoint_completion import propose_connections, reidentify, validate_graph
from hayes_tracking.shared_endpoint import review_shared_endpoints

SCRIPTS = Path(__file__).resolve().parent
POLICIES = dict(body_evidence='quadratic_background_spatial_blocks',
                rejection='unsupported_unbranched_endpoints',
                connections='motion_mixture_unoccupied_endpoints')
BODY_POLICIES = frozenset((POLICIES['body_evidence'], 'conditional_block_bic'))


def read_profile(profile):
    document = yaml.safe_load(retry_io(Path(profile).read_text))
    if (not isinstance(document, dict)
            or document.get('schema') != 'cell_lumen_evidence_review_v1'
            or set(document) - {'shared_endpoint_recenter'} != {'schema', 'upstream', *POLICIES}
            or document.get('body_evidence') not in BODY_POLICIES
            or any(document.get(k) != v for k, v in POLICIES.items() if k != 'body_evidence')):
        raise ValueError('Expected the experimental body evidence and continuation profile')
    if 'shared_endpoint_recenter' in document and (
            document['shared_endpoint_recenter'] != 'bounded_unique_peak'
            or document['body_evidence'] != POLICIES['body_evidence']):
        raise ValueError('Shared endpoint recentering requires the quadratic spatial block profile')
    return document


def profile_parent(profile):
    document = read_profile(profile)
    binding = document['upstream']
    parent = resolve_resource(binding['path'], SCRIPTS.parent)
    if sha(parent) != binding['sha256']:
        raise ValueError('Upstream ownership profile changed')
    return parent


def validate_input(profile, tracked, baseline, output, end):
    parent = profile_parent(profile)
    if any(output.resolve() == p.resolve() or p.resolve() in output.resolve().parents
           for p in (tracked, baseline)):
        raise ValueError('Use an output directory separate from source predictions')
    manifest, hierarchy, base = validate_baseline(baseline)
    seal = read_json(tracked/'prediction_seal.json')
    if (seal.get('status') != 'complete' or seal.get('gt_access') is not False
            or seal['stamp']['profile_sha256'] != sha(parent)
            or seal['stamp']['baseline_manifest_sha256'] != base['manifest_sha256']
            or seal['stamp']['baseline_lineage_sha256'] != base['lineage_sha256']
            or sha(tracked/'lineage.json') != seal['lineage_sha256']):
        raise ValueError('Ownership predictions must match the sealed baseline and profile')
    original = read_json(tracked/'lineage.json')
    validate_graph(original)
    if original['coordinate_system'] != manifest['coordinate_system']:
        raise ValueError('Prediction and image coordinate systems differ')
    available = [f['frame'] for f in original['frames']]
    last = available[-1] if end is None else end
    if last not in available or last <= available[0]:
        raise ValueError('At least two available consecutive frames are required')
    original['frames'] = [f for f in original['frames'] if f['frame'] <= last]
    original['edges'] = [e for e in original['edges'] if e['to_frame'] <= last]
    # Native continuation support must use precisely the same temporal scope.
    hierarchy['frames'] = [f for f in hierarchy['frames'] if available[0] <= f['frame'] <= last]
    hierarchy['edges'] = [e for e in hierarchy['edges']
                          if available[0] <= e['from_frame'] and e['to_frame'] <= last]
    if [f['frame'] for f in hierarchy['frames']] != [f['frame'] for f in original['frames']]:
        raise ValueError('Native evidence does not cover the selected frames')
    return manifest, hierarchy, original


def compose_connections(original, manifest, hierarchy, affinities):
    """Connect free endpoints, preserving geometry, labels and existing edges."""
    data = deepcopy(original)
    for frame in data['frames']:
        for cell in frame['cells']:
            cell['geometry_source_id'] = cell['cell_id']
    added, audits = propose_connections(data, manifest, affinities,
                                        continuation_support(data['frames'], hierarchy))
    result = deepcopy(original)
    # Audit records refer to pre-completion IDs and must not be mutated below.
    result['edges'].extend(deepcopy(added))
    reidentify(result)
    for old, new in zip(original['frames'], result['frames']):
        if len(old['cells']) != len(new['cells']):
            raise ValueError('Completion changed observation count')
        for a, b in zip(old['cells'], new['cells']):
            if any(a.get(k) != b.get(k) for k in
                   ('center_xyz', 'shape_matrix', 'cellLabels', 'classification_review')):
                raise ValueError('Completion changed geometry or classification')
    result.pop('decisions', None)
    return dict(lineage=result, added_edges=added, audits=audits)


def texture_evidence(frames, spacing, volume_get):
    # JSON object keys are strings. Normalize before StageStore computes its
    # sorted content hash: integer frames 2,10 sort differently after a reload.
    return {str(f): value for f, value in affinity(frames, spacing, volume_get).items()}


def refine(profile, tracked, baseline, output, end=None):
    profile, tracked, baseline, output = map(Path, (profile, tracked, baseline, output))
    manifest, hierarchy, original = validate_input(profile, tracked, baseline, output, end)
    document = read_profile(profile)
    policies = {key: document[key] for key in POLICIES}
    if 'shared_endpoint_recenter' in document:
        policies['shared_endpoint_recenter'] = document['shared_endpoint_recenter']
    block_bic = policies['body_evidence'] == 'conditional_block_bic'

    def stamp():
        return dict(schema='cell_lumen_evidence_review_v1', profile_sha256=sha(profile),
                    tracked_seal_sha256=sha(tracked/'prediction_seal.json'),
                    tracked_lineage_sha256=sha(tracked/'lineage.json'),
                    baseline_manifest_sha256=sha(baseline/'manifest.json'),
                    baseline_lineage_sha256=sha(baseline/'lineage.json'), end=end,
                    runtime_sha256=sha(Path(__file__)), source_hashes=sources(),
                    libraries={n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'tifffile')})

    inputs = stamp()
    store = StageStore(output/'stages', inputs)
    store.get('protocol.json', lambda: dict(policies=policies, gt_access=False,
        input_predictions=str(tracked), baseline=str(baseline),
        geometry='Existing automatic shapes; raw image blocks do not hold out shape fitting',
        limitations=['Positive body benefit does not establish a normal biological cell',
                     'Nonpositive benefit can also occur for a dim or poorly modeled cell',
                     'Conditional BIC assumes fixed geometry and independent Gaussian block means; it is not a calibrated biological probability',
                     'Existing divisions are fixed; this pass does not fix wrong divisions',
                     'No full perturbation replay is generated by this review stage']))
    volumes, spacing = Volumes(manifest), manifest['coordinate_system']['spacing_xyz']
    rows = []
    for frame in original['frames']:
        f, cells = frame['frame'], frame['cells']

        def score_frame():
            image = volumes.get(f)
            scorer = score_block_presence if block_bic else score_body_presence
            options = {} if block_bic else dict(background_model='quadratic')
            return [dict(frame=f, cell_id=cell['cell_id'], **scorer(
                image, cell, [c for c in cells if c is not cell], spacing,
                manifest['settings']['roi_extent_multiplier'], **options))
                for cell in cells]

        rows.extend(store.get(f'body/f{f:04}.json', score_frame))
    evidence_key = 'conditional_log_evidence' if block_bic else 'cv_gain'
    proposed = {(r['frame'], r['cell_id']) for r in rows
                if r['status'] in ('scored', 'flat_image') and r[evidence_key] <= 0}

    recovery = None
    if 'shared_endpoint_recenter' in policies:
        recovery = store.get('shared_endpoint_recentering.json', lambda: review_shared_endpoints(
            original, hierarchy, proposed, volumes.get, spacing, manifest['settings']['roi_extent_multiplier']))

    def trim():
        corrected = original
        recovered = {}
        if recovery and recovery['shifts']:
            corrected = deepcopy(original)
            recovered = {(r['frame'], r['cell_id']): r for r in recovery['reviews'] if r['status'] == 'recentered'}
            for frame in corrected['frames']:
                for cell in frame['cells']:
                    review = recovered.get((frame['frame'], cell['cell_id']))
                    if review:
                        cell['center_xyz'] = review['peak_xyz']
                        cell['shared_endpoint_recenter'] = review
        lineage, report = trim_unsupported_endpoints(corrected, proposed - recovered.keys())
        if recovery is not None:
            report['shared_endpoint_recentering'] = recovery
            report['geometry_changed'] = bool(recovered)
        return dict(lineage=lineage, report=report)

    trimmed = store.get('trim.json', trim)
    geometry = trimmed['lineage']
    # Neighbors changed after trimming: recompute exact-body texture from TIFF.
    texture = store.get('texture.json', lambda: texture_evidence(geometry['frames'], spacing, volumes.get))
    texture = {int(f): v for f, v in texture.items()}
    completed = store.get('completion.json', lambda: compose_connections(
        geometry, manifest, hierarchy, texture))
    result = deepcopy(completed['lineage'])
    removed = [list(key) for key in trimmed['report']['removed']]
    result['review_status'] = 'experimental_predictions_not_reviewed'
    result['body_rejection'] = dict(method=policies['rejection'], evidence=policies['body_evidence'],
        removed=removed, score_directory='stages/body', gt_access=False)
    if recovery is not None:
        result['body_rejection']['shared_endpoint_recentering'] = recovery
    result['endpoint_completion'] = dict(method=policies['connections'],
        added_edges=completed['added_edges'], gt_access=False,
        existing_edges_preserved=True, geometry_changed=False)
    if inputs != stamp():
        raise ValueError('Input or source changed during evidence review')
    write_json(output/'lineage.json', result)
    write_json(output/'prediction_seal.json', dict(status='complete', gt_access=False,
        stamp=inputs, lineage_sha256=sha(output/'lineage.json'), stage_hashes=store.outputs,
        removed_observations=removed, added_edges=completed['added_edges']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'tracked', 'baseline', 'output', 'input-dir'):
        parser.add_argument('--'+name, type=Path, required=name in ('config', 'output'))
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int)
    args = parser.parse_args()
    parent = profile_parent(args.config)
    if args.input_dir:
        if args.tracked or args.baseline or args.start is None or args.end is None or args.start >= args.end:
            parser.error('A fresh run needs input directory, start and end only')
        args.tracked = args.output/'upstream'
        subprocess.run([sys.executable, str(SCRIPTS/'hayes_ownership_runtime.py'),
                        '--config', str(parent), '--input-dir', str(args.input_dir),
                        '--start', str(args.start), '--end', str(args.end),
                        '--output', str(args.tracked)], check=True)
        args.baseline = args.tracked/'upstream/upstream/family/upstream_texture/upstream/baseline'
    elif not args.tracked or not args.baseline or args.start is not None:
        parser.error('Supply sealed tracked and baseline folders, with optional end')
    refine(args.config, args.tracked, args.baseline, args.output, args.end)


if __name__ == '__main__':
    main()
