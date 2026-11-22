"""Development volume triggers and mandatory signal-support audit.

No geometry, identity or category is changed here. A selected-vs-absent test
can establish image support, never that one ellipsoid has the right boundary.
Numeric limits must be supplied by an explicitly versioned calibration; this
module never reads a GT file, dataset name, frame number or manual label.
"""
from copy import deepcopy
import hashlib
import time
import numpy as np

from hayes_tracking.scene_assignment import volume_flags
from hayes_tracking.scene_evidence import MODELS, geometry_key
from hayes_tracking.scene_completion import require_completed_scene_evidence
from hayes_tracking.scene_component import _support
from hayes_tracking.run_timing import span


class VolumeReviewFailure(RuntimeError):
    """Carry the failed audit so a caller can persist it before stopping."""
    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = audit


def _policy(settings):
    value = settings.get('volume_sanity_review')
    if value is None:
        return None
    if not isinstance(value, dict) or value.get('schema') != 'volume_sanity_review_v1':
        raise ValueError('Expected explicit volume_sanity_review_v1 policy')
    allowed = {'schema', 'same_frame_volume_ratio', 'continuation_volume_ratio',
               'calibration_sha256'}
    if set(value) - allowed:
        raise ValueError('Unknown volume sanity policy fields')
    digest = value.get('calibration_sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Volume limits require a calibration SHA256')
    result = deepcopy(value)
    for key in ('same_frame_volume_ratio', 'continuation_volume_ratio'):
        limits = value.get(key)
        if (not isinstance(limits, (list, tuple)) or len(limits) != 2
                or any(isinstance(x, bool) for x in limits)):
            raise ValueError('Volume ratio limits require two positive numbers')
        lo, hi = map(float, limits)
        if not np.isfinite([lo, hi]).all() or not 0 < lo < 1 < hi:
            raise ValueError('Volume limits must straddle one with finite positive bounds')
        result[key] = [lo, hi]
    return result


def _log_volume(body):
    shape = np.asarray(body['shape_matrix'], float)
    if (shape.shape != (3, 3) or not np.isfinite(shape).all()
            or not np.allclose(shape, shape.T, rtol=1e-10, atol=1e-12)
            or np.linalg.eigvalsh(shape).min() <= 0):
        raise ValueError('Volume audit requires finite positive definite geometry')
    return float(.5 * np.linalg.slogdet(shape)[1])


def _limits_trigger(value, limits, name):
    if value < limits[0]:
        return [name + '_below_calibrated_limit']
    if value > limits[1]:
        return [name + '_above_calibrated_limit']
    return []


def collect_volume_triggers(parents, chosen, settings, spacing):
    """Union empirical limits with existing relative Tukey diagnostics.

    The new same-frame denominator is the arithmetic median of volumes: for
    even N, the arithmetic mean of the two central volumes. The calculation is
    log-scaled to avoid overflow. It intentionally includes all inferred bodies,
    with no use of manual abnormal labels. Calibrating normals does not turn a
    production prediction into a normal or abnormal biological classification.
    """
    policy = _policy(settings)
    if policy is None:
        return []
    spacing = np.asarray(spacing, float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('Expected positive finite XYZ spacing')
    bodies = [(o, i, c) for o in chosen for i, c in enumerate(o['cells'])]
    if not bodies:
        return []
    logs = np.asarray([_log_volume(c) for _, _, c in bodies])
    offset = float(np.max(logs))
    median_scaled = float(np.median(np.exp(logs - offset)))
    if not median_scaled > 0:
        raise ValueError('Volume range exceeds supported finite median calculation')
    median_log = offset + np.log(median_scaled)
    old_flags = volume_flags(parents, chosen)
    rows = []
    for (option, body_index, body), logv in zip(bodies, logs):
        pi = option['parent_index']
        eligible = (pi is not None and len(option['cells']) == 1
                    and bool(option['source_indices'])
                    and option['kind'] not in ('division', 'unobserved_continuation'))
        ratio = float(np.exp(logv - median_log))
        growth = None if pi is None else float(np.exp(logv - _log_volume(parents[pi])))
        if not np.isfinite(ratio) or (growth is not None and not np.isfinite(growth)):
            raise ValueError('Nonfinite measured volume ratio')
        legacy = [f for f in old_flags if f['hypothesis_id'] == option['hypothesis_id']
                  and np.array_equal(f['body_center'], body['center_xyz'])]
        triggers = sorted({t for f in legacy for t in f['triggers']})
        triggers += _limits_trigger(ratio, policy['same_frame_volume_ratio'], 'frame_median_volume')
        if eligible:
            triggers += _limits_trigger(growth, policy['continuation_volume_ratio'], 'continuation_volume')
        if not triggers:
            continue
        physical_shape = spacing[:, None] * np.asarray(body['shape_matrix']) * spacing[None, :]
        axes = np.sqrt(np.linalg.eigvalsh(physical_shape))
        previous_axes = (None if pi is None else np.sqrt(np.linalg.eigvalsh(
            spacing[:, None] * np.asarray(parents[pi]['shape_matrix']) * spacing[None, :])))
        rows.append(dict(hypothesis_id=option['hypothesis_id'], body_index=body_index,
            parent_index=pi, body_center=deepcopy(body['center_xyz']), body_geometry_key=geometry_key([body]),
            status='requires_review',
            rule='Empirical median volume and continuation growth limits OR existing two-sided log-volume Tukey fences',
            reason='Size requests image and available geometry review; size alone never establishes a split, disappearance or biological category.',
            triggers=sorted(set(triggers)), ratio_to_frame_median=ratio,
            ratio_to_previous=growth, continuation_ratio_eligible=eligible,
            median_definition='np.median(V); even N uses arithmetic mean of central two volumes',
            frame_body_count=len(bodies), peer_reference_status='available' if len(bodies) >= 4 else 'insufficient_peers',
            frame_reference_scope='all inferred bodies; no GT or manual class labels',
            log_frame_median_volume_without_constant=float(median_log),
            physical_semiaxes=axes.tolist(), physical_axis_ratio=float(axes[-1] / axes[0]),
            longest_axis_ratio_to_previous=None if pi is None else float(axes[-1]/previous_axes[-1]),
            elongation_scope='reported only; no calibrated axis threshold applied',
            tukey_reference_records=deepcopy(legacy)))
    return rows


def _image_digest(image):
    image = np.asarray(image)
    digest = hashlib.sha256()
    digest.update(str((image.shape, image.dtype.str)).encode())
    # Buffered iteration bounds the temporary array even for noncontiguous views.
    for values in np.nditer(image, flags=['external_loop', 'buffered', 'zerosize_ok'],
                            order='C', op_flags=['readonly'], buffersize=262144):
        digest.update(values.tobytes())
    return digest.hexdigest()


def _related_reviews(value, hypothesis_id, path='scene_review'):
    rows = []
    if isinstance(value, dict):
        refs = []
        for key in ('selected_before', 'selected_after', 'hypothesis_id'):
            item = value.get(key, [])
            refs.extend([item] if isinstance(item, str) else item if isinstance(item, list) else [])
        if hypothesis_id in refs and ('status' in value or 'changed' in value):
            rows.append(dict(path=path, status=value.get('status'), changed=value.get('changed'),
                             reason=value.get('reason'), link_basis='explicit hypothesis reference'))
        for key, child in value.items():
            if key != 'image_evidence':
                rows.extend(_related_reviews(child, hypothesis_id, path + '/' + str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            rows.extend(_related_reviews(child, hypothesis_id, path + '/' + str(index)))
    return rows


def review_volume_sanity(image, parents, chosen, settings, spacing, compare_scenes,
                         *, phase, cache=None, related_scene_review=None):
    """Check every flagged body, including births and absent-alternative cases.

    Call before and after geometric scene review. Cache only within one frame;
    it binds the exact image, target, all neighbors, spacing, ROI and callback.
    A reused result embeds its complete evidence plus an explicit reference, so
    an independently saved final audit remains verifiable. This terminal audit
    does not restart geometric repair or silently convert uncertainty to truth.
    """
    if not isinstance(phase, str) or not phase or phase.strip() != phase:
        raise ValueError('Volume review phase must be an explicit nonempty string')
    started = time.monotonic()
    policy = _policy(settings)
    audit = dict(schema='mandatory_volume_signal_review_v1', phase=str(phase),
        gt_access=False, changes_geometry=False, changes_identity=False, changes_category=False,
        policy=policy, status='not_enabled' if policy is None else 'complete', reviews=[],
        scope='Signal support only. A supported large ellipsoid may still contain multiple cells; one-body boundaries and ancestry are not certified.',
        interpretation='Completed unresolved volume flags remain unresolved. Existing joint identity, component and division review own any actual repair.',
        comparison_count=0, cached_comparison_count=0)
    body_count = sum(len(o['cells']) for o in chosen)
    audit['frame_reference'] = dict(body_count=body_count,
        status='available' if body_count >= 4 else 'insufficient_peers',
        median_definition='np.median(V); even N uses arithmetic mean of central two volumes',
        interpretation='Sparse peer ratios can be computed but do not establish normal size. Low N alone does not trigger fitting; an empirical ratio violation can still trigger review despite sparse peers.')
    if policy is None:
        audit['seconds'] = time.monotonic() - started
        return audit
    cache = {} if cache is None else cache
    with span('volume_sanity_measurement', phase=phase):
        flags = collect_volume_triggers(parents, chosen, settings, spacing)
    audit['triggered_body_count'] = len(flags)
    if not flags:
        audit['seconds'] = time.monotonic() - started
        return audit
    with span('volume_sanity_image_hash', phase=phase):
        image_sha = _image_digest(image)
    flat = [(o['hypothesis_id'], i, c) for o in chosen for i, c in enumerate(o['cells'])]
    for index, flag in enumerate(flags):
        body = next(c for h, i, c in flat if h == flag['hypothesis_id'] and i == flag['body_index'])
        others = [c for h, i, c in flat if (h, i) != (flag['hypothesis_id'], flag['body_index'])]
        key = (image_sha, geometry_key([body]), geometry_key(others), tuple(map(float, spacing)),
               float(settings['roi_extent_multiplier']), tuple(MODELS), id(compare_scenes))
        row = dict(flag, status='completed_unresolved', image_sha256=image_sha,
            linked_scene_reviews=_related_reviews(related_scene_review, flag['hypothesis_id']))
        tick = time.monotonic()
        evidence = None
        try:
            if key in cache:
                cached = cache[key]
                evidence = deepcopy(cached['image_evidence'])
                row.update(evidence_reused=True, evidence_reference=deepcopy(cached['reference']))
                audit['cached_comparison_count'] += 1
            else:
                audit['comparison_count'] += 1
                with span('volume_sanity_image_review', phase=phase, hypothesis_id=flag['hypothesis_id']):
                    evidence = compare_scenes(image, {'selected': [body], 'absent': []}, others, spacing,
                        extent=settings['roi_extent_multiplier'], selected_name='selected')
                row['evidence_reused'] = False
            require_completed_scene_evidence(evidence, 'volume_sanity/' + str(phase) + '/' + str(index))
            status = evidence.get('status')
            if status not in ('selected', 'needs_review', 'flat_image', 'outside_image', 'insufficient_blocks'):
                raise RuntimeError('Volume signal review has unknown or incomplete status: ' + str(status))
            if status in ('selected', 'needs_review') and 'model_reports' not in evidence:
                raise RuntimeError('Volume signal review lacks completed six-model evidence')
        except Exception as exc:
            row.update(status='failed', error=str(exc), image_evidence=deepcopy(evidence),
                       seconds=time.monotonic() - tick)
            audit['reviews'].append(row)
            audit.update(status='failed', seconds=time.monotonic() - started)
            raise VolumeReviewFailure(str(exc), audit) from exc
        row['image_evidence'] = evidence
        support = _support(evidence, 'selected', 1)
        row['positive_support'] = support
        row['signal_supported'] = bool(status == 'selected' and evidence.get('selected_name') == 'selected'
                                       and support['supported'])
        row['reason'] = ('All six models support the body signal; oversized or undersized boundary remains unresolved.'
                         if row['signal_supported'] else
                         'The signal comparison is inconclusive or does not support this body; geometry and category remain unchanged.')
        row['boundary_correctness_verified'] = False
        row['seconds'] = time.monotonic() - tick
        if not row['evidence_reused']:
            cache[key] = dict(image_evidence=deepcopy(evidence),
                              reference=dict(phase=str(phase), review_index=index,
                                             hypothesis_id=flag['hypothesis_id'], body_index=flag['body_index']))
        audit['reviews'].append(row)
    audit['seconds'] = time.monotonic() - started
    if (audit['comparison_count'] + audit['cached_comparison_count'] != len(audit['reviews'])
            or audit['cached_comparison_count'] != sum(bool(r.get('evidence_reused')) for r in audit['reviews'])):
        raise RuntimeError('Volume audit comparison accounting mismatch')
    require_completed_scene_evidence(audit)
    return audit


def link_actual_scene_repairs(audit, scene_review, final_chosen):
    """Link an initial flagged geometry to actual subsequent scene decisions.

    Removal or replacement of a flagged shape is reported as an observation,
    never inferred to be correct from volume thresholds or signal support.
    """
    result = deepcopy(audit)
    final_keys = {geometry_key([c]) for o in final_chosen for c in o['cells']}
    for row in result.get('reviews', []):
        row['linked_scene_reviews'] = _related_reviews(scene_review, row['hypothesis_id'])
        key = tuple(tuple(x) for x in row['body_geometry_key'])
        row['original_geometry_still_present'] = key in final_keys
        row['replacement_scope'] = ('Original shape retained; size warning remains unresolved.'
            if row['original_geometry_still_present'] else
            'Original shape no longer present after scene review; this alone does not certify replacement boundary or ancestry.')
    return result
