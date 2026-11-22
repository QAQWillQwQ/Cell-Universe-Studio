"""Review ancestry conditional on the exact two bodies already selected.

Different fitted masks can obscure an identity error behind an inconclusive
image comparison. This module does not change a mask, infer a split from size,
or certify image accuracy. It asks whether the selected two bodies can instead
continue two existing identities that already have independent proposals.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import itertools
import json
import numpy as np

from hayes_tracking.scene_evidence import geometry_key


def _valid_indices(option, parents, candidates):
    pi = option.get('parent_index')
    sources = option.get('source_indices', [])
    return (type(pi) is int and 0 <= pi < len(parents)
            and all(type(i) is int and 0 <= i < len(candidates) for i in sources)
            and len(sources) == len(set(sources)))


def review_fixed_geometry_identities(scenes, outside, parents, candidates,
                                     settings, score_option, *,
                                     competition_requires_review=False,
                                     shared_identity_evidence=None):
    """Return (replacement or None, generated options, audit).

    ``score_option(parent_index, source_indices, cells)`` returns the actual
    full-ROI Domain.score terms and its domain description. It must not optimize
    or change the supplied cells. The original score is retained for comparison;
    only its explicit structural components decide between identical geometry.
    The caller must retain the original image-review evidence separately.
    """
    # Deferred import lets scene_assignment call this helper without a cycle.
    from hayes_tracking.scene_assignment import feasible_scene, structural_identity_priors

    audit = dict(schema='cell_lumen_conditional_identity_review_v1',
                 status='not_applicable', changed=False, gt_access=False,
                 policy='Keep selected body geometry exactly fixed; compare explicit structural priors only among feasible assignments of those same bodies to existing identities.',
                 image_claim='Conditional ancestry review only; selected geometry is retained, not newly verified by image models.',
                 plans={}, generated_options=[])
    selected = scenes.get('selected', [])
    if len(selected) != 2 or any(not _valid_indices(o, parents, candidates) for o in selected):
        audit['reason'] = 'Expected two valid selected parent options'
        return None, [], audit
    body_options = [o for o in selected if len(o.get('cells', [])) == 2]
    deaths = [o for o in selected if o.get('kind') == 'disappearance'
              and not o.get('cells') and not o['source_indices']]
    if len(body_options) != 1 or len(deaths) != 1:
        audit['reason'] = 'Selected scene is not two bodies plus one disappearing identity'
        return None, [], audit
    owner, death = body_options[0], deaths[0]
    parent_indices = sorted([owner['parent_index'], death['parent_index']])
    sources = sorted(owner['source_indices'])
    if len(set(parent_indices)) != 2 or not sources:
        audit['reason'] = 'Two distinct parent identities and a real source are required'
        return None, [], audit
    complete_scene = selected + list(outside)
    if (Counter(o.get('parent_index') for o in complete_scene if o.get('parent_index') is not None)
            != Counter(range(len(parents)))
            or Counter(i for o in complete_scene for i in o.get('source_indices', []))
            != Counter(range(len(candidates)))):
        audit['reason'] = 'Complete assignment does not own every parent and candidate exactly once'
        return None, [], audit
    if not feasible_scene(selected, parent_indices, sources, outside):
        audit['reason'] = 'Selected scene is not feasible against its full surroundings'
        return None, [], audit
    if competition_requires_review:
        audit.update(status='needs_review', reason='Shared identity competition requires a larger joint decision')
        return None, [], audit

    shared = None
    if len(sources) == 1:
        from hayes_tracking.scene_contact import _established, _model_support
        from hayes_tracking.scene_evidence import MODELS
        proof = shared_identity_evidence or {}
        audit['shared_identity_evidence'] = proof
        established, reason = _established(proof.get('history', {}))
        evidence = proof.get('image_evidence', {})
        models = evidence.get('model_reports', [])
        groups = {name: group[0] for group in evidence.get('geometry_groups', []) for name in group if group}
        exact_binding = (proof.get('parent_ids') == sorted(parents[i]['cell_id'] for i in parent_indices)
            and proof.get('source_indices') == sources
            and proof.get('geometry_sha256') == hashlib.sha256(json.dumps(geometry_key(owner['cells'])).encode()).hexdigest())
        complete = (evidence.get('status') in ('selected', 'needs_review')
            and len(models) == len(MODELS)
            and {(m.get('background'), m.get('template')) for m in models} == set(MODELS)
            and all(m.get('status') == 'scored' for m in models))
        support = [_model_support(m, groups.get('selected', 'selected')) for m in models] if complete else []
        audit['shared_selected_body_support'] = support
        if not (exact_binding and established and complete and all(m['supported'] for m in support)):
            audit.update(status='needs_review', reason='A shared token requires exact evidence bindings, independent historical identities and positive support for both fixed bodies in all six models and folds')
            return None, [], audit
        key = (tuple(sorted(o['hypothesis_id'] for o in selected)), tuple(parent_indices), tuple(sources))
        shared = dict(group_id='fixed_shared_' + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20],
            parent_indices=parent_indices, source_indices=sources,
            meaning='Two already selected bodies continue established identities; one coarse native observation token is consumed once',
            identity_evidence='Historical independent basins and complete positive fluorescence in all six models and both folds; exact evidence is in the identity review')
        audit['policy'] = 'Keep both selected bodies exactly fixed; independent historical identities and positive image support permit paired shared observation ledgers. Explicit structural priors must uniquely identify the biological mapping.'

    # Preserve every distinct existing source partition. Duplicate fitted
    # variants do not create multiple identical ancestry competitors.
    partitions = {}
    for name, scene in sorted(scenes.items()):
        if name == 'selected' or len(scene) != 2:
            continue
        if any(not _valid_indices(o, parents, candidates)
               or o.get('kind') not in ('continuation', 'merge_correction')
               or len(o.get('cells', [])) != 1 or not o['source_indices'] for o in scene):
            continue
        if not feasible_scene(scene, parent_indices, sources, outside):
            continue
        ordered = sorted(scene, key=lambda o: o['parent_index'])
        key = tuple((o['parent_index'], tuple(sorted(o['source_indices']))) for o in ordered)
        partitions.setdefault(key, []).append(dict(name=name,
            hypothesis_ids=[o['hypothesis_id'] for o in ordered]))
    if shared is not None:
        # Token ownership is bookkeeping only; both possible complete ledgers
        # describe the same observed pair, and neither duplicates a source.
        for holder in parent_indices:
            key = tuple((pi, tuple(sources) if pi == holder else ()) for pi in parent_indices)
            partitions[key] = [dict(name='shared_fixed_selected_geometry',
                hypothesis_ids=sorted(o['hypothesis_id'] for o in selected),
                basis='Existing selected two bodies and separately recorded historical and current image evidence')]
    if not partitions:
        audit.update(status='needs_review', reason='No feasible independent continuation source partition exists')
        return None, [], audit

    fixed_bodies = sorted(owner['cells'], key=lambda c: geometry_key([c]))
    fixed_key = geometry_key(fixed_bodies)
    plans = {'selected': selected}
    generated, cached = [], {}
    rejected = []
    for partition, provenance in sorted(partitions.items()):
        for permutation in itertools.permutations(range(2)):
            plan = []
            plan_key = (owner['hypothesis_id'], death['hypothesis_id'], partition, permutation)
            digest = hashlib.sha256(json.dumps(plan_key, sort_keys=True).encode()).hexdigest()[:20]
            name = 'fixed_identity_' + digest
            for (pi, source_ids), body_index in zip(partition, permutation):
                cache_key = (pi, source_ids, body_index)
                if cache_key not in cached:
                    # Carry no stale parent or division metadata from the old
                    # proposal. Shape and center are copied without rounding.
                    cell = dict(cell_id=parents[pi]['cell_id'],
                                center_xyz=deepcopy(fixed_bodies[body_index]['center_xyz']),
                                shape_matrix=deepcopy(fixed_bodies[body_index]['shape_matrix']),
                                source_candidate_ids=[candidates[i]['cell_id'] for i in source_ids])
                    unchanged = deepcopy(cell)
                    terms, domain = score_option(pi, list(source_ids), [cell])
                    if cell != unchanged:
                        raise ValueError('Conditional identity scoring changed fixed geometry or metadata')
                    needed = ('residual', 'normalized_residual', 'motion', 'shape', 'complexity', 'total')
                    if (terms.get('exact_full_roi') is not True
                            or any(not np.isfinite(float(terms.get(k, np.nan))) for k in needed)):
                        raise ValueError('Conditional identity scoring requires finite exact Domain.score terms')
                    hid_key = (owner['hypothesis_id'], death['hypothesis_id'], cache_key)
                    hid = 'fixed_identity_' + hashlib.sha256(json.dumps(hid_key).encode()).hexdigest()[:20]
                    cached[cache_key] = dict(parent_index=pi, source_indices=list(source_ids),
                        cells=[cell], kind='merge_correction' if len(source_ids) > 1 else 'continuation',
                        hypothesis_id=hid, terms=deepcopy(terms),
                        conditional_identity=dict(selected_hypothesis_ids=sorted(o['hypothesis_id'] for o in selected),
                            selected_body_index=body_index, domain=deepcopy(domain),
                            geometry_optimized=False))
                if shared is not None:
                    cached[cache_key]['shared_observation'] = deepcopy(shared)
                plan.append(cached[cache_key])
            identical = geometry_key([c for o in plan for c in o['cells']]) == fixed_key
            if not identical:
                raise ValueError('Conditional identity review changed the selected image geometry')
            if not feasible_scene(plan, parent_indices, sources, outside):
                rejected.append(dict(name=name, reason='Full candidate, parent or geometry feasibility failed'))
                continue
            plans[name] = plan
            audit['plans'][name] = dict(hypotheses=[o['hypothesis_id'] for o in plan],
                existing_independent_proposals=provenance, geometry_exactly_selected=True,
                parent_body_assignment=[dict(parent_index=o['parent_index'],
                    source_indices=o['source_indices'], center_xyz=o['cells'][0]['center_xyz'],
                    terms=o['terms'], domain=o['conditional_identity']['domain']) for o in plan])
    unique_options = {o['hypothesis_id']: o for n, plan in plans.items() if n != 'selected' for o in plan}
    generated = [unique_options[k] for k in sorted(unique_options)]
    audit['generated_options'] = [o['hypothesis_id'] for o in generated]
    audit['rejected_plans'] = rejected
    audit['plans']['selected'] = dict(hypotheses=[o['hypothesis_id'] for o in selected],
        geometry_exactly_selected=True)
    if len(plans) == 1:
        audit.update(status='needs_review', reason='No feasible exact-geometry identity alternative')
        return None, generated, audit
    priors, audit['structural_priors'] = structural_identity_priors(plans, settings)
    if priors is None:
        audit.update(status='needs_review', reason='A required structural term is missing or nonfinite')
        return None, generated, audit
    # A source token records observation ownership, not biological identity.
    # Two valid ledgers can assign exactly the same retained body to each old
    # parent; those are one ancestry hypothesis, not two competing identities.
    groups = {}
    for name, plan in plans.items():
        identity = tuple(sorted((o['parent_index'], geometry_key(o['cells'])) for o in plan))
        groups.setdefault(identity, []).append(name)
    minimum = min(priors.values())
    tolerance = 16 * np.finfo(float).eps * max(1., *(abs(value) for value in priors.values()))
    winners = sorted(name for name, value in priors.items() if value <= minimum + tolerance)
    winning_groups = [identity for identity, names in groups.items()
                      if min(priors[name] for name in names) <= minimum + tolerance]
    audit['structural_prior_roundoff_tolerance'] = tolerance
    audit['lowest_prior_names'] = winners
    audit['lowest_prior_identity_group_count'] = len(winning_groups)
    audit['identity_groups'] = [dict(plan_names=sorted(names),
        minimum_structural_prior=min(priors[name] for name in names),
        parent_geometry=[dict(parent_index=pi, exact_geometry_key=geometry) for pi,geometry in identity],
        equivalence='Same old parent owns exactly the same selected body geometry; only candidate source bookkeeping may differ')
        for identity,names in sorted(groups.items())]
    if len(winning_groups) != 1:
        audit.update(status='needs_review', reason='Different parent-to-body identity assignments have equal structural priors')
        return None, generated, audit
    equivalent = sorted(groups[winning_groups[0]])
    if 'selected' in equivalent:
        winner = 'selected'
    else:
        ledgers = []
        for name in equivalent:
            entries = []; distance = 0.
            for option in sorted(plans[name], key=lambda o:o['parent_index']):
                if len(option['cells']) != 1:
                    raise ValueError('Independent identity ledger must own one fixed body per parent')
                body = option['cells'][0]
                for source in sorted(option['source_indices']):
                    delta = np.subtract(candidates[source]['center_xyz'],body['center_xyz'])
                    rho2 = float(delta @ np.linalg.solve(np.asarray(body['shape_matrix']),delta))
                    if not np.isfinite(rho2) or rho2 < 0:
                        raise ValueError('Invalid native source distance in identity ledger')
                    distance += rho2
                    entries.append(dict(parent_index=option['parent_index'],source_index=source,
                                        native_center_squared_ellipsoid_distance=rho2))
            signature = tuple((o['parent_index'],tuple(sorted(o['source_indices'])))
                              for o in sorted(plans[name],key=lambda o:o['parent_index']))
            ledgers.append(dict(name=name,structural_prior=priors[name],distance=distance,signature=signature,entries=entries))
        ledgers.sort(key=lambda row:(row['structural_prior'],row['distance'],row['signature'],row['name']))
        winner = ledgers[0]['name']
        audit['equivalent_source_ledgers'] = ledgers
        audit['source_ledger_policy'] = ('After one parent-to-exact-body mapping wins, among the minimum-prior ledgers choose a complete feasible ledger with the smallest sum of native-center squared ellipsoid distances to its assigned bodies; an exact distance tie uses sorted parent/source indices. All equivalent ledgers are retained here. This tie break changes no body or biological identity.')
        audit['source_ledger_distance_tie'] = len(ledgers)>1 and ledgers[1]['structural_prior']==ledgers[0]['structural_prior'] and ledgers[1]['distance']==ledgers[0]['distance']
    audit['selected_name'] = winner
    if winner == 'selected':
        audit.update(status='retained', reason='Original identity assignment has the unique lowest structural prior on fixed geometry')
        return None, generated, audit
    replacement = plans[winner]
    audit.update(status='corrected', changed=True,
                 reason='Two existing identities have the unique lowest-prior parent-to-body mapping on exactly unchanged selected geometry; equivalent source ledgers do not create an identity tie',
                 selected_after=[o['hypothesis_id'] for o in replacement])
    return replacement, generated, audit
