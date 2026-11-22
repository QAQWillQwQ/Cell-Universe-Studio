"""Provisional image-source review using an observation's absent intervals.

A short detection can lack the motion statistics required by track classifiers.
This alternative compares its raw 3D image with independently observed fixed
texture at the same coordinates, using frames outside that track's lifetime.
Reference frames containing another unflagged predicted body are excluded.
The normal template comes only from predicted division families, never GT.

Fixed texture winning does not establish biological identity: a stationary
untracked cell could also resemble this model. Positive results therefore add a
review label and its evidence, never remove observations or change their shapes
or links. Existing abnormal labels are not cleared when this model loses.
The spatial-block score is not a calibrated posterior probability.
"""
from collections import defaultdict
from copy import deepcopy
import json

import numpy as np

from hayes_joint.fragment_texture import _normal_reference, _source_trial, _target_voxels
from hayes_tracking.ellipsoid_contact import body_intersection


def _labels(cell):
    labels = cell.get('cellLabels') or []
    return json.loads(labels) if isinstance(labels, str) else labels


def annotate_absent_background(lineage, manifest, volumes, *, max_reference_frames=7):
    """Return a review copy and a complete report for every eligible observation.

    ``volumes.get(frame)`` must return the verified raw ZYX volume, as provided by
    ``hayes_temporal_runtime.Volumes``. The caller remains responsible for seals.
    Every track outside a predicted division family is eligible; no cell count
    limit or GT-based selection is applied. Family protection is a limitation:
    this stage cannot correct an artifact already assigned a division.

    ``max_reference_frames`` is solely a computational budget for independent
    image references per observation, not a cell-candidate cutoff. ``None`` uses
    all available references. At least three references are required for the
    existing leave-one-out texture controls; insufficient evidence changes no
    label. All observations in an eligible track are visited, including ones
    that cannot be scored.
    """
    if max_reference_frames is not None and (
        isinstance(max_reference_frames, bool)
        or not isinstance(max_reference_frames, int)
        or max_reference_frames < 3
    ):
        raise ValueError('Reference-frame budget must be an integer >= 3 or None')

    result = deepcopy(lineage)
    tracks = defaultdict(list)
    for frame in lineage['frames']:
        for cell in frame['cells']:
            tracks[cell['cell_id']].append((frame['frame'], cell))
    family = {
        edge[key] for edge in lineage['edges'] if edge['kind'] == 'division'
        for key in ('from_cell_id', 'to_cell_id')
    }
    eligible = {key: rows for key, rows in tracks.items() if key not in family}
    report = dict(
        status='experimental_review_not_biological_confirmation',
        eligible_tracks=len(eligible),
        eligible_observations=sum(map(len, eligible.values())),
        protected_division_family_tracks=len(set(tracks) & family),
        max_reference_frames=max_reference_frames,
        scored=0, unscored=0, new_labels=[], trials=[],
    )
    if not eligible:
        return result, report

    spacing = np.asarray(manifest['coordinate_system']['spacing_xyz'])
    extent = manifest['settings']['roi_extent_multiplier']
    normal = _normal_reference(lineage['frames'], family, volumes, spacing, extent, grid=15)
    foreground = {
        frame['frame']: [cell for cell in frame['cells']
                         if 'Abnormal Spheroid' not in _labels(cell)]
        for frame in lineage['frames']
    }
    for key, rows in eligible.items():
        observed_frames = {frame for frame, _ in rows}
        for frame, cell in rows:
            references = [
                record['frame'] for record in lineage['frames']
                if record['frame'] not in observed_frames
                and not any(body_intersection(cell, other)
                            for other in foreground[record['frame']])
            ]
            available = len(references)
            references.sort(key=lambda other: (abs(other-frame), other))
            if max_reference_frames is not None:
                references = references[:max_reference_frames]
            references.sort()
            trial = dict(
                frame=frame, cell_id=key,
                previous_abnormal='Abnormal Spheroid' in _labels(cell),
                track_frames=sorted(observed_frames),
                available_reference_count=available,
                reference_frames=references,
                status='insufficient_independent_reference',
            )
            if len(references) >= 3:
                if normal is None:
                    trial['status'] = 'no_normal_template'
                else:
                    target = _target_voxels(cell, volumes.get(frame), spacing, extent, normal)
                    evidence = (_source_trial(target, references, volumes, spacing)
                                if target is not None else None)
                    if evidence is None:
                        trial['status'] = 'insufficient_voxel_support'
                    else:
                        trial.update(evidence)
                        trial['status'] = 'scored'
                        trial['fixed_texture_preferred'] = bool(
                            evidence['fixed_gain'] > evidence['fixed_se']
                            and (evidence['additional_gain'] <= evidence['additional_se']
                                 or evidence['relative_additional'] <= evidence['reference_max'])
                        )
            report['trials'].append(trial)

    by_key = {(trial['frame'], trial['cell_id']): trial for trial in report['trials']}
    for frame in result['frames']:
        for cell in frame['cells']:
            trial = by_key.get((frame['frame'], cell['cell_id']))
            if trial is None or not trial.get('fixed_texture_preferred'):
                continue
            cell['spatial_background_review'] = dict(
                status='needs_review_not_biological_confirmation',
                model='fixed 3D fluorescence during absent intervals',
                **{key: trial[key] for key in (
                    'fixed_gain', 'fixed_se', 'relative_additional', 'relative_se',
                    'reference_max', 'reference_frames')},
            )
            if 'Abnormal Spheroid' not in _labels(cell):
                cell['cellLabels'] = [*_labels(cell), 'Abnormal Spheroid']
                report['new_labels'].append(dict(frame=frame['frame'], cell_id=cell['cell_id']))
    result['background_review_mode'] = (
        'Experimental image source explanation; abnormal labels require human review; '
        'geometry and links unchanged.'
    )
    report['scored'] = sum(trial['status'] == 'scored' for trial in report['trials'])
    report['unscored'] = len(report['trials']) - report['scored']
    return result, report
