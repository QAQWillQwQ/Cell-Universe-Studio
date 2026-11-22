"""Preserve established independent identities while their images touch.

One connected fluorescence region does not establish biological fusion. This
explicit nonfusion prior applies only to two established identities with current
image support in every declared model. It may override the current image model's
preference for one body; it is not a claim that the two ellipsoids fit pixels
better. Unestablished oversegmentation remains eligible for ordinary repair.
"""
import numpy as np
from hayes_tracking.scene_evidence import MODELS


def is_independent_continuation_scene(scene):
    """Validate two identities and their explicit observation ownership.

    A merge_correction combines detector fragments for one existing identity;
    with exactly one output body it is still a biological continuation. The
    proposal label must not erase this valid alternative to identity fusion.

    Normally each identity owns separate source candidates. A touching pair
    may instead share one coarse observation, recorded on both options while
    its ownership token appears exactly once. An empty-source option alone is
    never evidence for an observed continuation.
    """
    if (len(scene) != 2 or any(o.get('kind') not in ('continuation', 'merge_correction')
            or len(o.get('cells', [])) != 1 for o in scene)):
        return False
    parents = [o.get('parent_index') for o in scene]
    if (any(type(p) is not int or p < 0 for p in parents)
            or len(set(parents)) != 2):
        return False
    sources = [o.get('source_indices') for o in scene]
    if any(not isinstance(s, list) or any(type(i) is not int or i < 0 for i in s)
           for s in sources):
        return False
    tokens = [i for source in sources for i in source]
    if len(set(tokens)) != len(tokens):
        return False
    groups = [o.get('shared_observation') for o in scene]
    if all(g is None for g in groups):
        return all(sources)
    if not all(isinstance(g, dict) for g in groups):
        return False
    first = groups[0]
    group_id = first.get('group_id')
    if not isinstance(group_id, str) or not group_id:
        return False
    expected_sources = first.get('source_indices')
    if (not isinstance(expected_sources, list) or len(expected_sources) != 1
            or type(expected_sources[0]) is not int or expected_sources[0] < 0
            or tokens != expected_sources):
        return False
    for group in groups:
        members = group.get('parent_indices')
        if (group.get('group_id') != group_id
                or group.get('source_indices') != expected_sources
                or not isinstance(members, list) or len(members) != 2
                or any(type(i) is not int for i in members)
                or set(members) != set(parents)):
            return False
    return True


def _established(history):
    if history.get('complete') is not True:
        return False, 'Historical identity evidence is incomplete or conflicting'
    if history.get('separated') is True:
        return True, 'Earlier image evidence established two independent basins'
    boundary = history.get('reviewed_independent_initialization')
    if isinstance(boundary, dict):
        ids = boundary.get('cell_ids', [])
        frame = boundary.get('frame')
        if (isinstance(frame, int) and not isinstance(frame, bool)
                and isinstance(ids, list) and len(ids) == 2
                and all(isinstance(x, str) and x for x in ids) and len(set(ids)) == 2):
            return True, 'Two distinct identities were explicitly reviewed at initialization'
    return False, 'No independent historical basins or reviewed two-identity initialization'


def _positive_bodies(weights, bodies, perbody):
    try:
        values = np.asarray(weights, float)
    except (TypeError, ValueError):
        return dict(supported=False, reason='Missing or nonnumeric target coefficients')
    if (values.shape != (bodies * perbody,) or not np.isfinite(values).all()
            or np.any(values < 0)):
        return dict(supported=False, reason='Invalid target coefficient count or values')
    with np.errstate(over='ignore', invalid='ignore'):
        sums = values.reshape(bodies, perbody).sum(axis=1)
    if not np.isfinite(sums).all():
        return dict(supported=False, reason='Nonfinite total target amplitude')
    # Only reject values indistinguishable from floating-point roundoff. This
    # is not an empirical signal threshold or a confidence probability.
    tolerance = float(np.finfo(float).eps * max(len(values), 1)
                      * max(1., float(np.max(np.abs(values)))))
    good = bool(np.all(sums > tolerance))
    return dict(supported=good, body_amplitudes=sums.tolist(), numerical_tolerance=tolerance,
                reason='Every target has positive fluorescence support' if good
                else 'At least one target lacks positive fluorescence support')


def _model_support(model, representative):
    report = dict(background=model.get('background'), template=model.get('template'),
                  representative=representative, supported=False)
    plan = model.get('plans', {}).get(representative)
    if not isinstance(plan, dict) or plan.get('body_count') != 2:
        report['reason'] = 'Missing two-body model fit'; return report
    perbody = 1 if model['template'] == 'mask' else 2
    report['full_fit'] = _positive_bodies(plan.get('target_weights'), 2, perbody)
    folds = plan.get('cv_fits', [])
    if not isinstance(folds, list) or len(folds) != 2:
        report['reason'] = 'Both cross-validation fits must be recorded'; return report
    reports = []
    for fold in folds:
        values = fold.get('body_weights') if isinstance(fold, dict) else None
        if not isinstance(values, list) or len(values) < 2 * perbody:
            reports.append(dict(supported=False, reason='Missing cross-validation target weights'))
        else:
            # Neighbor basis columns precede target columns in the scorer.
            reports.append(_positive_bodies(values[-2 * perbody:], 2, perbody))
    report['cross_validation_fits'] = reports
    report['supported'] = report['full_fit']['supported'] and all(x['supported'] for x in reports)
    report['reason'] = ('Both targets remain supported in full fit and both folds'
                        if report['supported'] else 'A target is unsupported in a fitted model or fold')
    return report


def contact_scene_choice(scenes, evidence, structural, history, *, competing=False):
    """Choose among caller-validated feasible independent continuations.

    The caller must validate source ownership and non-overlap against the whole
    assignment before applying the chosen replacement. History must come from
    existing algorithm records or explicitly supplied reviewed initialization,
    never a later GT frame. Score positivity preserves observations; historical
    identity establishes that two bodies should continue, even if touching.
    """
    audit = dict(schema='established_contact_continuity_v1', status='needs_review',
        changed=False, gt_access=False, history=history, candidates={},
        policy='Established independent identities cannot fuse solely because the current fluorescence favors one body. Require positive support for both bodies in all six models and both validation folds. Discard independent geometries robustly dominated by another supported independent geometry in all six models, then select the unique lowest structural prior among survivors.',
        image_ranking_overridden=False,
        limitations=['Positive fitted amplitudes are observational support, not calibrated evidence of biological identity.',
                     'This is an explicit nonfusion model assumption and may retain shape uncertainty.',
                     'Only existing feasible two-parent alternatives are considered; absent alternatives require a separate proposal mechanism.'])
    selected = scenes.get('selected', [])
    if (competing or len(selected) != 2 or sum(len(o.get('cells', [])) for o in selected) != 1
            or sum(o.get('kind') == 'disappearance' for o in selected) != 1):
        audit.update(status='not_applicable', reason='Requires an unambiguous merged observation plus one lost identity')
        return None, audit
    established, reason = _established(history)
    audit['established_identity_basis'] = reason
    if not established:
        audit['reason'] = reason; return None, audit
    if structural is None:
        audit['reason'] = 'Missing explicit structural priors'; return None, audit
    models = evidence.get('model_reports', [])
    expected = set(MODELS)
    if (evidence.get('status') not in ('selected', 'needs_review')
            or len(models) != len(expected)
            or {(m.get('background'), m.get('template')) for m in models} != expected
            or any(m.get('status') != 'scored' for m in models)):
        audit['reason'] = 'All six image models must complete before contact persistence is considered'
        return None, audit
    representatives = {name: group[0] for group in evidence.get('geometry_groups', [])
                       for name in group if group}
    expected_parents = {o.get('parent_index') for o in selected}
    eligible = []
    for name, scene in scenes.items():
        if (not is_independent_continuation_scene(scene)
                or {o.get('parent_index') for o in scene} != expected_parents
                or len(expected_parents) != 2 or None in expected_parents):
            continue
        prior = structural.get(name)
        try:
            finite = prior is not None and np.isfinite(float(prior))
        except (TypeError, ValueError, OverflowError):
            finite = False
        representative = representatives.get(name, name)
        support = [_model_support(m, representative) for m in models]
        supported = all(m['supported'] for m in support)
        audit['candidates'][name] = dict(structural_prior=float(prior) if finite else None,
            all_models_and_folds_support_both_bodies=supported, eligible=bool(finite and supported),
            model_support=support)
        if finite and supported:
            eligible.append((float(prior), name))
    if not eligible:
        audit['reason'] = 'No feasible independent continuation has complete current support for both targets'
        return None, audit
    # Preserve body count separately from geometric fitting. An unchanged
    # motion seed has zero structural cost, but cannot beat a refined two-body
    # geometry that all image models robustly prefer. Only already eligible
    # independent scenes may eliminate another scene; a merged one-body fit
    # cannot erase the established identity. Use the scorer's existing gates,
    # never introduce a new tuned improvement threshold here.
    survivors = []
    for prior, name in eligible:
        representative = representatives.get(name, name)
        dominated_by = []
        for _, other in eligible:
            other_rep = representatives.get(other, other)
            if other_rep == representative:
                continue
            comparisons = [d for d in evidence.get('dominance', {}).get(other_rep, [])
                           if d.get('other') == representative]
            complete = (len(comparisons) == len(expected)
                and {(d.get('background'), d.get('template')) for d in comparisons} == expected)
            if complete and all(d.get('passes') is True for d in comparisons):
                dominated_by.append(other)
        audit['candidates'][name]['dominated_by_independent_scenes'] = dominated_by
        audit['candidates'][name]['survives_geometry_pruning'] = not dominated_by
        if not dominated_by:
            survivors.append((prior, name))
    eligible = survivors
    if not eligible:
        audit['reason'] = 'Conflicting geometric dominance leaves no independent scene'
        return None, audit
    eligible.sort()
    tolerance = 16 * np.finfo(float).eps * max(1., *(abs(v) for v, _ in eligible))
    audit['structural_numeric_tie_tolerance'] = float(tolerance)
    if len(eligible) > 1 and eligible[1][0] - eligible[0][0] <= tolerance:
        audit['reason'] = 'Independent continuation plans tie on structural prior; identity remains unresolved'
        return None, audit
    winner = eligible[0][1]
    audit.update(status='corrected', changed=True, selected_name=winner,
        image_ranking_overridden=True,
        reason='Historical independent identities and current support preserve two touching cells despite the current image ranking')
    return winner, audit
