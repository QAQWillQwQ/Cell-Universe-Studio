"""Review complete source ownership, independent identities and missed divisions.

The existing assignment supplies proposals, not immutable biological truth.
Review compares complete feasible scenes on identical raw voxels. Independent
identity repairs require historical evidence. A new division requires complete
six-model image support. Size alone never creates a split. No GT is read and
unscorable decisions remain explicit in the receipt with their alternatives.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import itertools
import numpy as np
from hayes_tracking.assignment import selected_conflicts


def options_with_endpoints(parents, candidates, hypotheses, birth_cost, death_cost):
    options = list(hypotheses)
    options += [dict(parent_index=i, source_indices=[], cells=[], kind='disappearance',
                     hypothesis_id=f'{p["cell_id"]}_disappearance', terms=dict(total=death_cost))
                for i, p in enumerate(parents)]
    options += [dict(parent_index=None, source_indices=[i], cells=[c], kind='birth',
                     hypothesis_id=f'{c["cell_id"]}_birth', terms=dict(total=birth_cost))
                for i, c in enumerate(candidates)]
    return options


def feasible_scene(scene, parents, sources, outside):
    if Counter(o['parent_index'] for o in scene) != Counter(parents):
        return False
    if Counter(i for o in scene for i in o['source_indices']) != Counter(sources):
        return False
    internal, external, _ = selected_conflicts(scene + outside, range(len(scene + outside)))
    return not internal and not external


def scene_key(scene):
    """Compress ordinary allocations, retain joint contact geometry variants.

    Variants of the same allocation use the old optimized local objective to
    choose their geometry. This is proposal compression, not the final common
    image score. Shared observations must instead keep distinct per-identity
    geometries: isolated one-body costs cannot discard a dark body's motion
    prediction before the first joint two-body fit. There is no rank cutoff.
    """
    allocation = tuple(sorted((o['parent_index'], tuple(sorted(o['source_indices'])),
                               len(o['cells'])) for o in scene))
    geometry = ()
    if any(o.get('shared_observation') for o in scene):
        from hayes_tracking.scene_evidence import geometry_key
        geometry = tuple(sorted((o['parent_index'], geometry_key(o['cells'])) for o in scene))
    return allocation, geometry


def cost(scene):
    return sum(float(o['terms']['total']) for o in scene)


def structural_identity_priors(scenes, settings):
    """Expose finite motion, shape and event terms without the image residual.

    Same-geometry identity ties and complete component comparisons use these
    priors under their separately logged policies. They are penalties, not
    historical image evidence. Normal hypotheses record motion, shape and complexity.
    The unobserved penalty is required only for an unobserved continuation (or
    when explicitly present). Endpoint costs come from the declared settings.
    Missing terms never fall back to the image-containing legacy total.
    """
    plans = {}
    for name, scene in scenes.items():
        components, valid = [], True
        for option in scene:
            kind = option['kind']
            terms = option.get('terms', {})
            if kind in ('birth', 'disappearance'):
                term = 'birth_cost' if kind == 'birth' else 'disappearance_cost'
                values = {term: settings.get(term)}
                origin = 'declared endpoint cost'
            else:
                required = ['motion', 'shape', 'complexity']
                if kind == 'unobserved_continuation' or 'unobserved_penalty' in terms:
                    required.append('unobserved_penalty')
                values = {term: terms.get(term) for term in required}
                origin = 'recorded structural terms'
            numbers, missing = {}, []
            for term, value in values.items():
                try:
                    value = float(value)
                except (TypeError, ValueError, OverflowError):
                    value = None
                if value is None or not np.isfinite(value):
                    missing.append(term)
                    numbers[term] = None
                else:
                    numbers[term] = value
            complete = not missing
            value = sum(numbers.values()) if complete else None
            if value is not None and not np.isfinite(value):
                complete, value = False, None
                missing.append('structural_sum')
            valid &= complete
            components.append(dict(hypothesis_id=option['hypothesis_id'], kind=kind,
                origin=origin, components=numbers, complete=complete,
                missing_or_nonfinite=missing,
                value=value))
        value = sum(c['value'] for c in components) if valid else None
        if value is not None and not np.isfinite(value):
            valid, value = False, None
        plans[name] = dict(complete=bool(valid), value=value, hypotheses=components)
    complete = all(p['complete'] for p in plans.values())
    priors = {name: p['value'] for name, p in plans.items()} if complete else None
    audit = dict(policy='Explicit motion, shape, complexity, applicable unobserved penalty and declared endpoint costs; image residuals and legacy total are excluded. Same-geometry identity ties and complete component review apply these finite priors under separately recorded policies, not as historical image evidence.',
        plans=plans, supplied_to_motion_priors=complete,
        unresolved_plans=[name for name, p in plans.items() if not p['complete']],
        missing_term_policy='If any plan lacks a finite required term, no identity priors are supplied; a geometric tie remains unresolved.')
    return priors, audit


def _independent_scenes(scenes):
    from hayes_tracking.scene_contact import is_independent_continuation_scene
    return [name for name, scene in scenes.items()
            if is_independent_continuation_scene(scene)]


def identity_competition_components(original, options, regions, parents):
    """Freeze the bipartite conflict graph before any region can be changed.

    Edges are internally feasible potential independent restorations. Outside
    bodies can move after another repair, so they must not erase an identity
    competition edge. Shared merged choices and
    shared disappearing identities are both ambiguous. Every review receives
    the entire connected component, independent of caller iteration order.
    """
    by_id = {o['hypothesis_id']: o for o in original}
    adjacent = defaultdict(set)
    for mid, did in regions:
        scenes, _ = enumerate_scenes(original, options, by_id[mid], by_id[did],
                                     check_outside_geometry=False)
        if not _independent_scenes(scenes):
            continue
        merge_node, death_node = ('merge', mid), ('death', did)
        adjacent[merge_node].add(death_node)
        adjacent[death_node].add(merge_node)
    components, unseen = {}, set(adjacent)
    while unseen:
        pending, nodes = [min(unseen)], set()
        while pending:
            node = pending.pop()
            if node in nodes:
                continue
            nodes.add(node)
            pending.extend(adjacent[node] - nodes)
        unseen.difference_update(nodes)
        merges = sorted(hid for kind, hid in nodes if kind == 'merge')
        deaths = sorted(hid for kind, hid in nodes if kind == 'death')
        edges = sorted((mid, did) for mid in merges
                       for kind, did in adjacent[('merge', mid)])
        audit = dict(
            competing_merged_hypothesis_ids=merges,
            competing_merged_parent_ids=sorted(parents[by_id[hid]['parent_index']]['cell_id'] for hid in merges),
            competing_disappearing_hypothesis_ids=deaths,
            competing_disappearing_parent_ids=sorted(parents[by_id[hid]['parent_index']]['cell_id'] for hid in deaths),
            identity_competition_edges=[dict(merged_hypothesis_id=mid,
                disappearing_hypothesis_id=did,
                merged_parent_id=parents[by_id[mid]['parent_index']]['cell_id'],
                disappearing_parent_id=parents[by_id[did]['parent_index']]['cell_id']) for mid, did in edges],
            identity_competition_requires_review=len(edges) > 1)
        for edge in edges:
            components[edge] = audit
    return components


def _record_identity_basis(evidence, audit):
    evidence['identity_prior_basis'] = audit['policy']
    if evidence.get('identity_resolution'):
        evidence['identity_resolution'] = 'Unique lowest explicit structural prior among identical geometries; no image residual or legacy total used'


def enumerate_scenes(chosen, options, merge, death, *, check_outside_geometry=True):
    """Enumerate exact ownership with internal geometry always enforced.

    Only the frozen potential-competition graph ignores outside geometry.
    Actual image plans and replacements retain the default complete check.
    Compression happens after feasibility; its key includes both source sets
    and body counts, so it preserves existence of independent continuations
    across all fitted geometry variants of one allocation.
    """
    parents = [merge['parent_index'], death['parent_index']]
    sources = set(merge['source_indices'])
    outside = [o for o in chosen if o['parent_index'] not in parents]
    buckets = [[o for o in options if o['parent_index'] == pi
                and set(o['source_indices']) <= sources] for pi in parents]
    representatives = {}
    for left, right in itertools.product(*buckets):
        scene = [left, right]
        if any(o.get('shared_observation') for o in scene) and not _independent_scenes({'pair': scene}):
            continue
        if not feasible_scene(scene, parents, sources,
                              outside if check_outside_geometry else []):
            continue
        key = scene_key(scene)
        if key not in representatives or (cost(scene), tuple(o['hypothesis_id'] for o in scene)) < (
                cost(representatives[key]), tuple(o['hypothesis_id'] for o in representatives[key])):
            representatives[key] = scene
    # Preserve the actual selected geometry even if another proposal in its
    # allocation has a marginally different score.
    scenes = {'selected': [merge, death]}
    for i, (_, scene) in enumerate(sorted(representatives.items())):
        if {o['hypothesis_id'] for o in scene} != {o['hypothesis_id'] for o in scenes['selected']}:
            scenes[f'alternative_{i:04d}'] = scene
    return scenes, outside


def volume_flags(parents, chosen):
    """Review volume outliers; never classify, delete or split from size alone.

    Same-frame fences use log volume so reciprocal small and large ratios are
    symmetric. Temporal fences use observed one-body continuations only, not
    daughters, births or unobserved predictions. Daughter-sum volume is recorded
    for divisions but is not compared with the continuation growth population.
    Sparse or zero-spread temporal references do not justify a temporal flag.
    """
    bodies = [(o, c) for o in chosen for c in o['cells']]
    if not bodies:
        return []
    def log_volume(cell):
        return .5 * np.linalg.slogdet(cell['shape_matrix'])[1]
    def fences(values, *, require_spread=False):
        if len(values) < 4:
            return dict(status='insufficient_peers', count=len(values))
        q1, q3 = np.quantile(values, [.25, .75])
        tolerance = 64 * np.finfo(float).eps * max(1., abs(q1), abs(q3))
        if require_spread and q3-q1 <= tolerance:
            return dict(status='degenerate_peer_spread', count=len(values),
                        median=float(np.median(values)))
        return dict(status='available', count=len(values),
                    median=float(np.median(values)),
                    lower=float(q1-1.5*(q3-q1)), upper=float(q3+1.5*(q3-q1)),
                    numerical_tolerance=float(tolerance))
    def outside(value, reference):
        if reference['status'] != 'available':
            return None
        if value < reference['lower']-reference['numerical_tolerance']:
            return 'lower'
        if value > reference['upper']+reference['numerical_tolerance']:
            return 'upper'
        return None
    logv = np.asarray([log_volume(c) for _, c in bodies])
    frame_reference = fences(logv)
    median = float(np.median(logv))
    temporal_values = [log_volume(o['cells'][0])-log_volume(parents[o['parent_index']])
        for o in chosen if o['parent_index'] is not None and len(o['cells']) == 1
        and o['source_indices'] and o['kind'] not in ('division', 'unobserved_continuation')]
    temporal_reference = fences(temporal_values, require_spread=True)
    flags = []
    for (option, body), lv in zip(bodies, logv):
        pi = option['parent_index']
        previous = None if pi is None else log_volume(parents[pi])
        growth = None if previous is None else float(np.exp(lv-previous))
        temporal_eligible = (pi is not None and len(option['cells']) == 1
            and bool(option['source_indices'])
            and option['kind'] not in ('division', 'unobserved_continuation'))
        side = outside(lv, frame_reference)
        temporal_side = outside(lv-previous, temporal_reference) if temporal_eligible else None
        triggers = []
        if side:
            triggers.append('same_frame_'+side+'_volume')
        if temporal_side:
            triggers.append('continuation_'+('shrink' if temporal_side == 'lower' else 'growth')+'_outlier')
        if not triggers:
            continue
        group_ratio = (None if previous is None else
            float(sum(np.exp(log_volume(c)-previous) for c in option['cells'])))
        flags.append(dict(hypothesis_id=option['hypothesis_id'], parent_index=pi,
            body_center=body['center_xyz'], ratio_to_frame_median=float(np.exp(lv-median)),
            ratio_to_previous=growth, output_group_ratio_to_previous=group_ratio,
            rule='two-sided Tukey fences of same-frame log volumes and eligible continuation log volume changes',
            triggers=triggers, log_volume=float(lv),
            log_lower_fence=frame_reference.get('lower'), log_upper_fence=frame_reference.get('upper'),
            frame_reference=frame_reference, temporal_reference=temporal_reference,
            temporal_eligible=temporal_eligible,
            temporal_exclusion_reason=None if temporal_eligible else (
                'birth has no previous identity' if pi is None else
                'division or multiple output bodies are not continuation growth peers' if len(option['cells']) != 1 or option['kind'] == 'division' else
                'no observed candidate support'),
            status='requires_review',
            reason='Size and growth outliers request available image review; they do not establish abnormality, division or disappearance'))
    return flags



def _record_solver_selection(report, original, chosen):
    """Keep the initial MILP selection while exposing the current selection.

    The per-review original_selected field still describes that review's input;
    original_solver_selection and each option's original_selected are immutable
    across repeated reviews of the same solver receipt.
    """
    alternatives = report.get('alternatives')
    if 'original_solver_selection' not in report:
        ids = ([o['hypothesis_id'] for o in alternatives if o['selected']]
               if alternatives is not None else [o['hypothesis_id'] for o in original])
        report['original_solver_selection'] = dict(
            selected_hypotheses=sorted(ids), objective=report.get('objective'),
            status=report.get('status'), mip_gap=report.get('mip_gap'),
            selection_basis='recorded solver alternatives' if alternatives is not None
                            else 'caller chosen options; solver alternatives absent')
    if alternatives is not None:
        ids = {o['hypothesis_id'] for o in chosen}
        if not ids <= {o['hypothesis_id'] for o in alternatives}:
            raise ValueError('Reviewed selection is absent from solver alternatives')
        for option in alternatives:
            option.setdefault('original_selected', option['selected'])
            option['selected'] = option['hypothesis_id'] in ids

def review_assignment(image, parents, candidates, hypotheses, chosen, solver,
                      settings, spacing, compare_scenes, *, score_option=None, historical_separation=None,
                      contact_proposals=None, component_solve=None, ancestral_separation=None, previous_image=None):
    original = list(chosen); chosen = list(chosen)
    from hayes_tracking.volume_sanity_review import (
        review_volume_sanity, link_actual_scene_repairs, collect_volume_triggers)
    volume_cache = {}
    initial_volume_audit = review_volume_sanity(
        image, parents, chosen, settings, spacing, compare_scenes,
        phase='initial_scene', cache=volume_cache)
    options = options_with_endpoints(parents, candidates, hypotheses,
                                    settings['birth_cost'], settings['disappearance_cost'])
    flags = (collect_volume_triggers(parents, chosen, settings, spacing)
             if settings.get('volume_sanity_review') is not None
             else volume_flags(parents, chosen))
    reviews = []
    identity_options = []
    history_cache = {}
    def history_for(indices):
        key = tuple(sorted(indices))
        if key not in history_cache:
            history_cache[key] = historical_separation(indices)
        return history_cache[key]
    shared_regions, shared_reviews = [], []
    if contact_proposals is not None and historical_separation is not None:
        from hayes_tracking.scene_contact_proposals import shared_observation_basis
        for merge in original:
            for death in original:
                basis = shared_observation_basis(parents, candidates, merge, death,
                    existing_hypotheses=hypotheses)
                if basis is None:
                    continue
                history = history_for([merge['parent_index'], death['parent_index']])
                established = history.get('complete') and (history.get('separated')
                    or history.get('reviewed_independent_initialization'))
                audit = dict(parent_ids=[parents[o['parent_index']]['cell_id'] for o in (merge, death)],
                    source_indices=merge['source_indices'], history=history, generated=[], review_trigger=basis)
                if established:
                    generated = contact_proposals(merge, death)
                    hypotheses.extend(generated); options.extend(generated); identity_options.extend(generated)
                    shared_regions.append((merge['hypothesis_id'], death['hypothesis_id']))
                    audit.update(status='proposed', generated=[o['hypothesis_id'] for o in generated])
                else:
                    audit.update(status='not_established', reason='No prior evidence of two independent identities')
                shared_reviews.append(audit)
    # One pass in stable order. Accepted changes are checked against the entire
    # updated assignment; later regions cannot restore a consumed parent twice.
    regions = [(m['hypothesis_id'], d['hypothesis_id']) for m in original
               if m['parent_index'] is not None and m['cells'] and len(m['source_indices']) > 1
               for d in original if d['kind'] == 'disappearance'
               and any(o['parent_index'] == d['parent_index'] and len(o['cells']) == 1
                       and o['source_indices'] and set(o['source_indices']) < set(m['source_indices'])
                       for o in options)]
    regions = sorted(set(regions + shared_regions))
    # A pair may share either side of the restoration with another region.
    # Freeze complete competing components before any mutation, so no shared
    # disappearing identity or merged choice is assigned by iteration order.
    competition = identity_competition_components(original, options, regions, parents)
    for mid, did in regions:
        by_id = {o['hypothesis_id']: o for o in chosen}
        if mid not in by_id or did not in by_id:
            continue
        merge, death = by_id[mid], by_id[did]
        scenes, outside = enumerate_scenes(chosen, options, merge, death)
        independent = _independent_scenes(scenes)
        component = competition.get((mid, did), dict(
            competing_merged_hypothesis_ids=[], competing_merged_parent_ids=[],
            competing_disappearing_hypothesis_ids=[], competing_disappearing_parent_ids=[],
            identity_competition_edges=[], identity_competition_requires_review=False))
        ambiguity = component['identity_competition_requires_review']
        audit = dict(selected_before=[mid, did], parent_ids=[parents[o['parent_index']]['cell_id'] for o in (merge, death)],
                     source_indices=merge['source_indices'], trigger=('one coarse observation covers two historical identities'
                         if len(merge['source_indices']) == 1 else 'one parent consumes multiple sources while an existing identity disappears'),
                     selected_event_kind=merge['kind'], selected_body_count=len(merge['cells']),
                     plans={name: dict(hypotheses=[o['hypothesis_id'] for o in scene],
                                       original_cost=cost(scene), bodies=sum(len(o['cells']) for o in scene),
                                       independent_continuations=name in independent)
                            for name, scene in scenes.items()}, changed=False,
                     **deepcopy(component))
        if not independent:
            audit.update(status='needs_review', reason='No feasible two-identity continuation proposal')
            reviews.append(audit); continue
        alternative_cost = min(cost(scenes[name]) for name in independent)
        gap = alternative_cost - cost(scenes['selected'])
        audit['legacy_cost_gap'] = gap
        audit['close_legacy_costs'] = abs(gap) <= float(settings['extra_body_penalty'])
        audit['close_cost_reference'] = 'Existing extra-body penalty; diagnostic only, not a repair gate'
        neighbors = [c for o in outside for c in o['cells']]
        bodies = {name: [c for o in scene for c in o['cells']] for name, scene in scenes.items()}
        priors, audit['identity_priors'] = structural_identity_priors(scenes, settings)
        evidence = compare_scenes(image, bodies, neighbors, spacing,
                                  extent=settings['roi_extent_multiplier'], selected_name='selected',
                                  motion_priors=priors)
        _record_identity_basis(evidence, audit['identity_priors'])
        audit['image_evidence'] = evidence
        winner = evidence.get('selected_name')
        # This repair has one defined purpose. Image preference for two bodies
        # cannot by itself establish a new split of just one parent.
        if ambiguity:
            audit.update(status='needs_review',
                         reason='Feasible restoration regions share a merged choice or disappearing identity; pair image evidence cannot resolve the complete competing component')
        elif evidence.get('status') == 'selected' and winner in independent:
            replacement = scenes[winner]
            if feasible_scene(replacement, [merge['parent_index'], death['parent_index']],
                              set(merge['source_indices']), outside):
                chosen = outside + replacement
                audit.update(status='corrected', changed=True, selected_after=audit['plans'][winner]['hypotheses'],
                             reason='Common image models support two independent continuations')
        else:
            audit.update(status='retained' if evidence.get('status') == 'selected' and winner == 'selected' else 'needs_review',
                         reason='No robust image preference for two independent continuations')
            if evidence.get('status') not in ('selected', 'needs_review'):
                audit['reason'] = ('Image review incomplete (' + str(evidence.get('status', 'unknown'))
                                   + '): ' + str(evidence.get('reason', 'No completed image comparison'))
                                   + '; the original assignment is retained, not verified')
        if (not audit['changed'] and historical_separation is not None
                and not ambiguity and sum(len(o['cells']) for o in scenes['selected']) == 1
                and evidence.get('status') == 'needs_review'):
            from hayes_tracking.scene_persistence import persistent_scene_choice
            history = history_for([merge['parent_index'], death['parent_index']])
            persistence_winner, audit['persistence_evidence'] = persistent_scene_choice(
                scenes, evidence, priors, history, competing=ambiguity)
            if persistence_winner is not None:
                replacement = scenes[persistence_winner]
                if feasible_scene(replacement, [merge['parent_index'], death['parent_index']],
                                  set(merge['source_indices']), outside):
                    chosen = outside + replacement
                    audit.update(status='corrected', changed=True,
                        selected_after=audit['plans'][persistence_winner]['hypotheses'],
                        reason=audit['persistence_evidence']['reason'])

        if (not audit['changed'] and historical_separation is not None and not ambiguity
                and sum(len(o['cells']) for o in scenes['selected']) == 1
                and evidence.get('status') in ('selected', 'needs_review')):
            from hayes_tracking.scene_contact import contact_scene_choice
            history = history_for([merge['parent_index'], death['parent_index']])
            contact_winner, audit['contact_identity_evidence'] = contact_scene_choice(
                scenes, evidence, priors, history, competing=ambiguity)
            if contact_winner is not None:
                replacement = scenes[contact_winner]
                if feasible_scene(replacement, [merge['parent_index'], death['parent_index']],
                                  set(merge['source_indices']), outside):
                    chosen = outside + replacement
                    audit.update(status='corrected', changed=True,
                        selected_after=audit['plans'][contact_winner]['hypotheses'],
                        reason=audit['contact_identity_evidence']['reason'])

        # Geometry and ancestry answer different questions. If no geometric
        # repair was selected, compare ancestry while keeping the exact chosen
        # two bodies. This does not require their shape to beat itself under
        # six image models, and does not claim its shape is verified.
        if (not audit['changed'] and score_option is not None
                and evidence.get('status') in ('selected', 'needs_review')):
            from hayes_tracking.scene_identity import review_fixed_geometry_identities
            replacement, generated, identity = review_fixed_geometry_identities(
                scenes, outside, parents, candidates, settings, score_option,
                competition_requires_review=ambiguity)
            audit['identity_evidence'] = identity
            existing_ids = {o['hypothesis_id'] for o in hypotheses}
            fresh = [o for o in generated if o['hypothesis_id'] not in existing_ids]
            hypotheses.extend(fresh)
            options.extend(fresh)
            identity_options.extend(fresh)
            if replacement is not None:
                chosen = outside + replacement
                audit.update(status='corrected', changed=True,
                             selected_after=[o['hypothesis_id'] for o in replacement],
                             reason='Existing structural priors prefer two independent continuations on the exact retained geometry; image evidence and shape uncertainty are unchanged')
        reviews.append(audit)
    # Size only requests an image recheck. It cannot assign ancestry or force a
    # new division. A one-parent alternative is therefore diagnostic, even when
    # the image model prefers two bodies. Actual repair above needs two parents.
    reviewed_ids = {hid for review in reviews for hid in review['selected_before']}
    for flag in flags:
        hid = flag['hypothesis_id']
        if hid in reviewed_ids:
            indices = [i for i, r in enumerate(reviews) if hid in r['selected_before']]
            linked = [reviews[i] for i in indices]
            completed = all(r.get('image_evidence', {}).get('status') in ('selected', 'needs_review')
                            for r in linked)
            corrected = any(r['changed'] for r in linked)
            flag.update(status='joint_scene_corrected' if corrected else (
                            'joint_scene_review_completed' if completed else 'joint_scene_review_incomplete'),
                        review_indices=indices,
                        reason='See linked joint review for image evidence and identity decision; a requested review is not proof of correctness')
            continue
        current = next((o for o in chosen if o['hypothesis_id'] == hid), None)
        if current is None:
            flag.update(status='replaced_by_joint_review'); continue
        pi, sources = current['parent_index'], set(current['source_indices'])
        if pi is None:
            flag.update(status='needs_review', reason='No previous identity for this volume outlier birth'); continue
        outside = [o for o in chosen if o is not current]
        alternatives = {}
        for option in options:
            if (option['parent_index'] != pi or set(option['source_indices']) != sources
                    or not feasible_scene([option], [pi], sources, outside)):
                continue
            count = len(option['cells'])
            if count not in alternatives or cost([option]) < cost([alternatives[count]]):
                alternatives[count] = option
        plans = {'selected': current}
        plans.update({f'bodies_{n}': o for n, o in sorted(alternatives.items()) if o['hypothesis_id'] != hid})
        if len(plans) == 1:
            flag.update(status='needs_review', reason='No feasible alternative geometry was proposed'); continue
        priors, flag['identity_priors'] = structural_identity_priors(
            {name: [o] for name, o in plans.items()}, settings)
        flag['image_evidence'] = compare_scenes(image,
            {name: o['cells'] for name, o in plans.items()},
            [c for o in outside for c in o['cells']], spacing,
            extent=settings['roi_extent_multiplier'], selected_name='selected',
            motion_priors=priors)
        _record_identity_basis(flag['image_evidence'], flag['identity_priors'])
        flag['plans'] = {name: o['hypothesis_id'] for name, o in plans.items()}
        flag.update(status='needs_review',
                    reason='Volume rechecked against available image proposals; shape count cannot establish ancestry')
        if flag['image_evidence'].get('status') not in ('selected', 'needs_review'):
            flag['reason'] = ('Volume image review incomplete ('
                              + str(flag['image_evidence'].get('status', 'unknown')) + '): '
                              + str(flag['image_evidence'].get('reason', 'No completed image comparison'))
                              + '; no shape or identity change was made')
    # A swallowed identity can be assigned to a different observation instead
    # of disappearing. Revisit the entire affected assignment component; keep
    # earlier accepted image/history repairs protected from the legacy cost.
    from hayes_tracking.scene_component import review_components
    protected = [hid for review in reviews if review.get('changed')
                 for hid in review.get('selected_after', [])]
    chosen, component_review = review_components(
        image, parents, candidates, options, chosen, settings, spacing,
        compare_scenes, historical_separation, protected_hypotheses=protected,
        **({'solve': component_solve} if component_solve is not None else {}))
    from hayes_tracking.scene_borrowed import review_borrowed_geometry
    protected += [hid for component in component_review.get('components', [])
                  if component.get('changed') for hid in component.get('selected_after', [])]
    chosen, generated, borrowed_review = review_borrowed_geometry(
        image, parents, candidates, options, chosen, settings, spacing,
        compare_scenes, historical_separation, score_option, protected_hypotheses=protected)
    existing_ids = {o['hypothesis_id'] for o in hypotheses}
    fresh = [o for o in generated if o['hypothesis_id'] not in existing_ids]
    hypotheses.extend(fresh); options.extend(fresh); identity_options.extend(fresh)
    protected += [hid for review in borrowed_review.get('reviews', [])
                  if review.get('changed') for hid in review.get('selected_after', [])]
    from hayes_tracking.scene_division import review_divisions
    chosen, division_review = review_divisions(
        image, parents, candidates, options, chosen, settings, spacing,
        compare_scenes, historical_separation, protected_hypotheses=protected)
    # Single native observations can already have two fitted bodies but the
    # wrong ancestry. Review these explicitly after geometric repairs, keeping
    # every selected body fixed and competing restorations unresolved together.
    protected += [review['selected_after'] for review in division_review.get('reviews', [])
                  if review.get('changed')]
    if settings.get('split_peak_review') is not None:
        from hayes_tracking.scene_division_flank import review_selected_division_flanks
        if settings['split_peak_review'] != 'persistent_unimodal_flank':
            raise ValueError('Unknown split peak review policy')
        chosen, generated, flank_reviews = review_selected_division_flanks(
            image, previous_image, parents, candidates, chosen, spacing, score_option,
            protected_hypotheses=protected)
        hypotheses.extend(generated)
        options.extend(generated)
        identity_options.extend(generated)
        protected.extend(o['hypothesis_id'] for o in generated)
        division_review['flank_reviews'] = flank_reviews
        division_review['changed'] |= bool(generated)
        division_review['changed_count'] += sum(row['changed'] for row in flank_reviews)
    from hayes_tracking.scene_shared_identity import review_shared_fixed_identities
    from hayes_tracking.run_timing import span
    with span('shared_fixed_identity_review'):
        chosen, generated, shared_identity_review = review_shared_fixed_identities(
            image, parents, candidates, chosen, settings, spacing, compare_scenes,
            historical_separation, score_option, ancestral_separation=ancestral_separation,
            protected_hypotheses=protected)
    existing_ids = {o['hypothesis_id'] for o in hypotheses}
    fresh = [o for o in generated if o['hypothesis_id'] not in existing_ids]
    hypotheses.extend(fresh); options.extend(fresh); identity_options.extend(fresh)
    protected += [hid for review in shared_identity_review.get('reviews', [])
                  if review.get('changed') for hid in review['selected_after']]
    source_review = None
    if settings.get('merge_source_review') is not None:
        from hayes_tracking.scene_source_review import review_source_basins
        with span('merge_source_review'):
            chosen, generated, source_review = review_source_basins(
                image, parents, candidates, chosen, settings, spacing, compare_scenes,
                score_option, previous_image, protected_hypotheses=protected)
        hypotheses.extend(generated)
        identity_options.extend(generated)
        protected += [hid for review in source_review['reviews'] if review['changed']
                      for hid in review['selected_after']]
    dropout_review = None
    if settings.get('temporal_dropout_review') is not None:
        from hayes_tracking.scene_dropout import review_temporal_dropouts
        with span('temporal_dropout_review'):
            chosen, generated, dropout_review = review_temporal_dropouts(
                image, parents, candidates, chosen, settings, spacing, compare_scenes,
                history_for if historical_separation is not None else None,
                score_option, previous_image, protected_hypotheses=protected)
        hypotheses.extend(generated)
        identity_options.extend(generated)
    report = deepcopy(solver)
    if identity_options and 'alternatives' in report:
        report['alternatives'].extend(dict(
            hypothesis_id=o['hypothesis_id'], parent_index=o['parent_index'],
            source_indices=o['source_indices'], kind=o['kind'],
            cost=float(o['terms']['total']), selected=False, original_selected=False,
            introduced_by_scene_review=True, recorded_proposal=deepcopy(o)) for o in identity_options)
        report['options_after_scene_review'] = len(report['alternatives'])
    report['scene_review'] = dict(schema='cell_lumen_joint_scene_review_v1', gt_access=False,
        original_selected=[o['hypothesis_id'] for o in original],
        selected=[o['hypothesis_id'] for o in chosen],
        original_objective=cost(original), selected_legacy_objective=cost(chosen),
        volume_flags=flags, reviews=reviews, shared_observation_proposals=shared_reviews,
        component_review=component_review, borrowed_geometry_review=borrowed_review,
        division_review=division_review, shared_fixed_identity_review=shared_identity_review,
        limitations=['Experimental common-image comparison, not a globally optimal joint pixel solver',
                     'Initial optimized geometry was fitted on these same images',
                     'Scene feasibility enforces center containment exclusion only; complete solid ellipsoid contact is a separate downstream check',
                     'Two-identity restoration conditions may reassign complete affected components; unsupported or conflicting components remain for review',
                     'Conditional identity review can retain unverified geometry; it compares explicit structural priors only between identical rendered bodies',
                     'A volume flag never forces a split or declares an abnormal cell'])
    if source_review is not None:
        report['scene_review']['merge_source_review'] = source_review
    if dropout_review is not None:
        report['scene_review']['temporal_dropout_review'] = dropout_review
    final_volume_audit = review_volume_sanity(
        image, parents, chosen, settings, spacing, compare_scenes,
        phase='final_scene', cache=volume_cache, related_scene_review=report['scene_review'])
    report['scene_review']['volume_sanity_review'] = dict(
        initial=link_actual_scene_repairs(initial_volume_audit, report['scene_review'], chosen),
        final=final_volume_audit)
    report['selected_after_scene_review'] = [o['hypothesis_id'] for o in chosen]
    if Counter(o['parent_index'] for o in chosen if o['parent_index'] is not None) != Counter(range(len(parents))):
        raise ValueError('Scene review violated parent ownership')
    if Counter(i for o in chosen for i in o['source_indices']) != Counter(range(len(candidates))):
        raise ValueError('Scene review violated candidate ownership')
    if selected_conflicts(chosen, range(len(chosen)))[:2] != (set(), set()):
        raise ValueError('Scene review introduced a geometric conflict')
    _record_solver_selection(report, original, chosen)
    return chosen, report
