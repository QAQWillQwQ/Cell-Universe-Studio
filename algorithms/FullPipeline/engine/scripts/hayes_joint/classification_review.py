"""Keep unconfirmed artifact proposals separate from biological class labels.

This is an output policy, not a biological classifier. It cannot decide whether
a stationary source is a cell. Upstream proposal scores remain available, but a
needs-review score cannot silently exclude an observation from normal tracking.
"""
from copy import deepcopy
import json


def _labels(cell):
    value = cell.get('cellLabels') or []
    return json.loads(value) if isinstance(value, str) else list(value)


def retain_uncertain_objects(lineage, original):
    """Preserve input annotations; demote only documented provisional labels.

Original annotations are protected per frame and identity, not propagated from
one frame to another. Call before exporting or evaluating final predictions.
No TIFF, GT, coordinates, frame-specific rule or score threshold is used here.
"""
    protected = {(f['frame'], c['cell_id']): set(_labels(c))
                 for f in original['frames'] for c in f['cells']}
    result = deepcopy(lineage)
    changes = []
    review_fields = ('abnormal_review', 'spatial_background_review', 'abnormal_fragment_review')
    for frame in result['frames']:
        for cell in frame['cells']:
            labels = _labels(cell)
            if 'Abnormal Spheroid' not in labels:
                continue
            if 'Abnormal Spheroid' in protected.get((frame['frame'], cell['cell_id']), set()):
                continue
            confirmation = cell.get('category_confirmation') or {}
            if confirmation.get('status') == 'confirmed' and confirmation.get('source') == 'human':
                continue
            evidence = {key: deepcopy(cell[key]) for key in review_fields
                        if isinstance(cell.get(key), dict)
                        and 'review' in str(cell[key].get('status', '')).lower()}
            if not evidence:
                # Unknown provenance is not permission to remove a supplied label.
                continue
            cell['cellLabels'] = [label for label in labels if label != 'Abnormal Spheroid']
            cell['classification_review'] = dict(
                status='uncertain_retained', proposed_label='Abnormal Spheroid',
                biological_identity_confirmed=False, evidence=evidence,
                reason='Automatic review evidence does not establish a non-cell identity.')
            changes.append(dict(frame=frame['frame'], cell_id=cell['cell_id'],
                                evidence_fields=sorted(evidence)))
    return result, dict(policy='retain_unconfirmed_artifact_proposals', changes=changes,
                        observations_retained=len(changes), geometry_changed=False,
                        lineage_changed=False, gt_access=False)
