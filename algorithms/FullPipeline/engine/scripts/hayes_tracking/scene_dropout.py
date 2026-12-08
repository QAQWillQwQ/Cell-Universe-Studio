"""Recover distinct continuing tracks when one native detection takes its neighbor's ID."""

from itertools import combinations

from .assignment import body_conflict, containment
from .scene_component import _support
from .scene_completion import require_completed_scene_evidence
from .scene_source_review import _register_previous


class GeometryOutsideImage(ValueError):
    """A proposed body is outside the fixed pose scoring domain."""


def displaced_observations(parents, candidates, chosen, protected):
    """Both the raw candidate and its fitted body must uniquely identify the same former owner."""
    deaths = {option['parent_index']: option for option in chosen
              if option['kind'] == 'disappearance' and option['hypothesis_id'] not in protected}
    if not deaths:
        return
    for option in chosen:
        indices = option['source_indices']
        if (option['kind'] != 'continuation' or len(indices) != 1 or len(option['cells']) != 1
                or option.get('shared_observation') or option['hypothesis_id'] in protected):
            continue
        source, fitted = candidates[indices[0]], option['cells'][0]
        owner = option['parent_index']
        if any(body_conflict(parents[owner], body) for body in (source, fitted)):
            continue
        claimants = [i for i, prior in enumerate(parents)
                     if body_conflict(prior, source) or body_conflict(prior, fitted)]
        if len(claimants) != 1 or claimants[0] not in deaths:
            continue
        prior = parents[claimants[0]]
        if all(max(containment(prior, body)) < 1.0 for body in (source, fitted)):
            yield option, deaths[claimants[0]]


def _proposal(option, death, row, image, parents, chosen, settings, spacing,
              compare_scenes, history_for, previous_image):
    owner, returning = option['parent_index'], death['parent_index']
    history = history_for([owner, returning])
    row['history'] = history
    if not (history.get('complete') and history.get('separated')
            and any(frame.get('saddle', 0) > 0 for frame in history.get('frames', []))):
        row['reason'] = 'No distinct raw image basins on the independent track histories'
        return None
    fit = _register_previous(previous_image(), image, parents[owner],
                             parents[:owner] + parents[owner + 1:], settings, spacing)
    row['registration'] = {key: fit[key] for key in ('success', 'message', 'before', 'after')}
    if not fit['success'] or fit['after']['gain'] <= 0 or fit['after']['normalized_mse'] >= 1:
        row['reason'] = 'Prior body could not be registered with positive contrast'
        return None
    registered, observed = fit['cell'], option['cells'][0]
    neighbors = [body for peer in chosen if peer is not option for body in peer['cells']]
    row['registered_center_xyz'] = registered['center_xyz']
    if any(body_conflict(registered, body) for body in [observed, *neighbors]):
        row['reason'] = 'Registered track center conflicts with another selected body'
        return None
    evidence = compare_scenes(image, {'selected': [observed], 'restored': [observed, registered]},
                              neighbors, spacing, extent=settings['roi_extent_multiplier'],
                              selected_name='selected', required_dominance=('restored', 'selected'))
    require_completed_scene_evidence(evidence)
    support = _support(evidence, 'restored', 2)
    row.update(image_evidence=evidence, positive_support=support)
    if evidence.get('selected_name') != 'restored' or not support['supported']:
        row['reason'] = 'Six held-out image models did not support both bodies'
        return None
    return registered


def review_temporal_dropouts(image, parents, candidates, chosen, settings, spacing,
                             compare_scenes, history_for, score_option, previous_image,
                             protected_hypotheses=()):
    if settings['temporal_dropout_review'] != 'registered_independent_tracks':
        raise ValueError('Unknown temporal dropout review policy')
    if any(callback is None for callback in (history_for, score_option, previous_image)):
        raise ValueError('Temporal dropout review requires history, TIFF and fixed geometry scorer')
    audit = dict(schema='registered_independent_tracks_v1', gt_access=False, reviews=[])
    proposals = []
    for option, death in displaced_observations(parents, candidates, chosen, set(protected_hypotheses)):
        row = dict(changed=False, selected_before=[option['hypothesis_id'], death['hypothesis_id']],
                   parent_indices=[option['parent_index'], death['parent_index']])
        audit['reviews'].append(row)
        body = _proposal(option, death, row, image, parents, chosen, settings, spacing,
                         compare_scenes, history_for, previous_image)
        if body is not None:
            proposals.append((option, death, row, body))
    blocked = set()
    for (i, (_, death_a, _, body_a)), (j, (_, death_b, _, body_b)) in combinations(enumerate(proposals), 2):
        if death_a is death_b or body_conflict(body_a, body_b):
            blocked.update((i, j))
    replacements = {}
    for i, (option, death, row, registered) in enumerate(proposals):
        if i in blocked:
            row['reason'] = 'Multiple tracks claim the same observation or space'
            continue
        pair = {}
        for old, source, indices in ((death, option['cells'][0], option['source_indices']),
                                     (option, registered, [])):
            pi = old['parent_index']
            body = dict(center_xyz=source['center_xyz'], shape_matrix=source['shape_matrix'])
            try:
                terms, _ = score_option(pi, indices, [body])
            except GeometryOutsideImage:
                row['reason'] = 'Proposed body falls outside valid image support'
                break
            kind = 'continuation' if indices else 'unobserved_continuation'
            if not indices:
                terms['unobserved_penalty'] = float(settings['unobserved_penalty'])
                terms['total'] += terms['unobserved_penalty']
            pair[old['hypothesis_id']] = dict(
                hypothesis_id=old['hypothesis_id'] + '_registered_history', kind=kind,
                parent_index=pi, source_indices=list(indices), cells=[body], terms=terms)
        if len(pair) != 2:
            continue
        replacements.update(pair)
        row.update(changed=True, selected_after=[pair[k]['hypothesis_id'] for k in row['selected_before']],
                   reason='One observed and one registered independent continuation')
    selected = [replacements.get(option['hypothesis_id'], option) for option in chosen]
    audit.update(status='complete', changed=bool(replacements),
                 changed_count=sum(row['changed'] for row in audit['reviews']))
    return selected, list(replacements.values()), audit
