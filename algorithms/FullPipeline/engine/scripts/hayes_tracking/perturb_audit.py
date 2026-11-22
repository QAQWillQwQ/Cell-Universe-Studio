"""Observe existing perturbation decisions without changing their computation.

Score improvement is numerical image agreement, not a GT accuracy claim. A
pull_summary records one fitted hypothesis; the later frame assignment decides
whether that hypothesis is used. Historical runtime and presets stay unchanged.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import time

import numpy as np

from hayes_tracking.run_timing import span

_COUNT_NAMES = ('attempted', 'scored', 'invalid_not_scored', 'accepted',
                'rejected_after_scoring', 'residual_improved_but_total_rejected',
                'accepted_without_residual_improvement')


def _delta(before, after):
    """After minus before, only across the same voxel support and normalization."""
    fields = ('residual', 'normalized_residual', 'null_residual', 'total',
              'complexity', 'motion', 'shape', 'absolute_difference')
    result = {k: float(after[k]) - float(before[k]) for k in fields
              if k in before and k in after}
    if all(k in before and k in after for k in ('complexity', 'motion', 'shape')):
        result['prior_sum'] = sum(float(after[k]) - float(before[k])
                                  for k in ('complexity', 'motion', 'shape'))
    return result


def _geometry_difference(seed, retained, spacing):
    if len(seed) != len(retained):
        return dict(changed=True, body_count_changed=True, bodies=[])
    bodies = []
    for index, (old, new) in enumerate(zip(seed, retained)):
        a, b = np.asarray(old['shape_matrix']), np.asarray(new['shape_matrix'])
        shift = np.subtract(new['center_xyz'], old['center_xyz'])
        bodies.append(dict(body_index=index, center_shift_xyz=shift.tolist(),
            center_shift_raw_voxel_norm=float(np.linalg.norm(shift)),
            center_shift_calibrated_norm=float(np.linalg.norm(shift * spacing)),
            relative_shape_matrix_change=float(np.linalg.norm(b-a)/max(np.linalg.norm(a), np.finfo(float).tiny)),
            volume_ratio=float(np.sqrt(np.linalg.det(b)/np.linalg.det(a)))))
    changed = any(not np.array_equal(old[k], new[k])
                  for old, new in zip(seed, retained) for k in ('center_xyz', 'shape_matrix'))
    return dict(changed=bool(changed), body_count_changed=False, bodies=bodies)


def observe_pull(original_pull, domain, seed, trace, frame, parent, hid, settings):
    """Delegate the unchanged pull through observers; return its exact objects."""
    meta = dict(frame=frame, cell_id=parent['cell_id'], hypothesis_id=hid)
    state = dict(screen=None, seed_exact=None, fitted_exact=None, fitted_geometry=None, exact_fallback=False)
    counts = Counter(dict.fromkeys(_COUNT_NAMES, 0))
    operations = defaultdict(lambda: Counter(dict.fromkeys(_COUNT_NAMES, 0)))
    score_calls = {name: dict(calls=0, failed_calls=0, seconds=0., evaluated_voxels=0)
                   for name in ('screen', 'full_roi')}

    class ObservedDomain:
        def __getattr__(self, name):
            return getattr(domain, name)

        def score(self, cells, exact=False):
            label = 'full_roi' if exact else 'screen'
            item = score_calls[label]
            with span('residual_score_full' if exact else 'residual_score_screen', events=False, **meta):
                started = time.perf_counter()
                item['calls'] += 1
                try:
                    result = domain.score(cells, exact=exact)
                except BaseException:
                    item['failed_calls'] += 1
                    raise
                finally:
                    item['seconds'] += time.perf_counter() - started
            item['evaluated_voxels'] += int(result.get('evaluated_voxels', 0))
            if exact:
                if state['seed_exact'] is None:
                    state['seed_exact'] = deepcopy(result)
                state['fitted_exact'] = deepcopy(result)
                state['fitted_geometry'] = deepcopy(cells)
            elif state['screen'] is None:
                state['screen'] = deepcopy(result)
            return result

    class ObservedTrace:
        def __getattr__(self, name):
            return getattr(trace, name)

        def emit(self, **event):
            if event['kind'] == 'perturb':
                counts['attempted'] += 1
                op = operations[event['operation']]
                op['attempted'] += 1
                before = state['screen']
                event['score_terms_before'] = deepcopy(before)
                event['comparison_basis'] = 'same fixed screening sample and normalization; not full ROI validation'
                evaluated = bool(event.get('evaluated'))
                key = 'scored' if evaluated else 'invalid_not_scored'
                counts[key] += 1; op[key] += 1
                if evaluated:
                    after = event['terms']
                    event['score_terms_delta_after_minus_before'] = _delta(before, after)
                    residual_gain = after['normalized_residual'] < before['normalized_residual']
                    accepted = event['decision'] == 'accepted'
                    key = 'accepted' if accepted else 'rejected_after_scoring'
                    counts[key] += 1; op[key] += 1
                    if residual_gain and not accepted:
                        counts['residual_improved_but_total_rejected'] += 1
                        op['residual_improved_but_total_rejected'] += 1
                    if accepted and not residual_gain:
                        counts['accepted_without_residual_improvement'] += 1
                        op['accepted_without_residual_improvement'] += 1
                    if accepted:
                        state['screen'] = deepcopy(after)
                else:
                    event['score_terms_delta_after_minus_before'] = None
            elif (event['kind'] == 'hypothesis' and event.get('decision') == 'rejected'
                  and event.get('terms', {}).get('exact_full_roi') is True):
                state['exact_fallback'] = True
            return trace.emit(**event)

    started = time.perf_counter()
    with span('perturbation', **meta):
        try:
            retained, terms = original_pull(ObservedDomain(), seed, ObservedTrace(),
                                           frame, parent, hid, settings)
        except BaseException as exc:
            # Never claim a partly evaluated hypothesis is a completed pull.
            try:
                trace.emit(**meta, kind='pull_summary', schema='perturb_effect_v1',
                    status='failed', reason=type(exc).__name__ + ': ' + str(exc),
                    previous=[parent], proposed=seed, accepted=[], cost_before=None,
                    cost_after=None, terms={}, decision='failed',
                    attempt_counts=dict(counts), score_calls=score_calls)
            except BaseException:
                pass  # Preserve the original failure, including cancellation.
            raise
        elapsed = time.perf_counter() - started
        summary = dict(schema='perturb_effect_v1', status='complete',
            seed_full_roi_terms=state['seed_exact'],
            fitted_full_roi_terms_before_fallback=state['fitted_exact'],
            retained_full_roi_terms=deepcopy(terms),
            full_roi_delta_after_minus_before=_delta(state['seed_exact'], terms),
            exact_seed_restored=bool(state['exact_fallback']),
            geometry_effect=_geometry_difference(seed, retained, domain.spacing),
            fitted_geometry_effect_before_fallback=_geometry_difference(seed, state['fitted_geometry'], domain.spacing),
            attempt_counts=dict(counts), operations={k: dict(v) for k,v in operations.items()},
            score_calls=score_calls, elapsed_seconds_before_summary_write=elapsed,
            comparison_basis='seed and actual retained geometry scored on every voxel of the same ROI with the same normalization',
            final_selection='pending; join frame and hypothesis_id to later chosen_hypotheses or decision events',
            interpretation='Local image and objective change only. Not a causal GT accuracy improvement or a full algorithm ablation.')
        trace.emit(**meta, kind='pull_summary', previous=seed, proposed=retained,
            accepted=retained, cost_before=state['seed_exact']['total'], cost_after=terms['total'],
            terms=deepcopy(terms), decision='evaluated',
            reason='Observed perturbation outcome; later global assignment can reject this hypothesis', **summary)
        return retained, terms


def summarize_selection(pull_events, selected_hypotheses):
    """Join one frame's observed pulls to its actual initial tracking selection.

    No re-scoring or inference happens here. Per-hypothesis residual changes are
    kept separate because different parent ROIs must not be summed as one scene
    image cost. Later scene fitting and lineage postprocessing can change output.
    """
    events = [e for e in pull_events if e.get('kind') == 'pull_summary']
    frames = {e['frame'] for e in events if 'frame' in e}
    if len(frames) > 1:
        raise ValueError('Selection summary requires pull events from only one frame')
    latest = {e['hypothesis_id']: e for e in events}
    selected_ids = list(dict.fromkeys(selected_hypotheses))
    completed = [e for e in events if e.get('status') == 'complete']
    selected_completed = []
    records = []
    for hid in selected_ids:
        event = latest.get(hid)
        if event is None or event.get('status') != 'complete':
            if event is not None:
                reason = 'pull_failed_or_incomplete'
            elif hid.endswith('_birth'):
                reason = 'birth_uses_fixed_cost_without_pull'
            elif hid.endswith('_disappearance'):
                reason = 'disappearance_uses_fixed_cost_without_pull'
            elif hid.startswith('fixed_identity_'):
                reason = 'scene_identity_reuses_fixed_geometry_without_a_new_pull'
            else:
                reason = 'no_observed_pull_summary_for_this_hypothesis'
            records.append(dict(hypothesis_id=hid, pull_observed=False,
                                status='no_complete_pull', reason=reason,
                                full_roi_delta_after_minus_before=None))
            continue
        selected_completed.append(event)
        records.append(dict(hypothesis_id=hid, cell_id=event.get('cell_id'),
            pull_observed=True, status='complete',
            seed_full_roi_terms=deepcopy(event['seed_full_roi_terms']),
            fitted_full_roi_terms_before_fallback=deepcopy(event['fitted_full_roi_terms_before_fallback']),
            retained_full_roi_terms=deepcopy(event['retained_full_roi_terms']),
            full_roi_delta_after_minus_before=deepcopy(event['full_roi_delta_after_minus_before']),
            attempt_counts=deepcopy(event['attempt_counts']),
            exact_seed_restored=bool(event['exact_seed_restored']),
            geometry_effect=deepcopy(event['geometry_effect'])))

    def counts_for(items):
        attempts = Counter(dict.fromkeys(_COUNT_NAMES, 0))
        for event in items:
            attempts.update(event['attempt_counts'])
        return dict(hypotheses=len(items), attempt_counts=dict(attempts),
            full_roi_seed_rollbacks=sum(bool(e['exact_seed_restored']) for e in items),
            retained_geometry_changed=sum(bool(e['geometry_effect']['changed']) for e in items),
            retained_residual_improved=sum(e['full_roi_delta_after_minus_before'].get('normalized_residual', 0.) < 0. for e in items),
            retained_total_improved=sum(e['full_roi_delta_after_minus_before'].get('total', 0.) < 0. for e in items))

    return dict(schema='perturb_selection_v1', scope='initial_tracking_frame_selection',
        frame=next(iter(frames), None),
        all_completed_pulls=counts_for(completed),
        failed_or_incomplete_pulls=len(events)-len(completed),
        duplicate_hypothesis_summaries=len(events)-len(latest),
        selected_pulls=counts_for(selected_completed),
        selected_without_complete_pull=len(records)-len(selected_completed),
        selected_hypotheses=records,
        interpretation='Initial tracking selection only, before downstream scene fitting and lineage postprocessing. Per-hypothesis image and objective changes do not establish GT accuracy or causal benefit. Pull scores exclude penalties added later; residuals from different ROIs are not summed.')
