"""Historical body proposals inside one coarse detector observation.

One detection is counted once in the assignment ledger. Its fluorescence may
support two already established identities; it is not evidence of a new split.
These candidates are never accepted here. Shared-scene image support, history,
identity competition and whole-frame feasibility are checked by the caller.
"""
from copy import deepcopy
import numpy as np
from hayes_tracking.ellipsoid_contact import ellipsoid_contact
from hayes_tracking.run_timing import span


def shared_observation_basis(parents, candidates, merge, death, *, existing_hypotheses=()):
    """Explain a review trigger, never a decision to retain a missing body.

    A small detector fit can miss the adjacent normal body completely. An
    already scored continuation competing for that exact detection is useful
    evidence that its ownership needs review, even without solid intersection.
    Historical independence and common-scene image tests remain mandatory.
    """
    if (merge['parent_index'] is None or len(merge['cells']) != 1
            or len(merge['source_indices']) != 1 or death['kind'] != 'disappearance'
            or death['parent_index'] == merge['parent_index']):
        return None
    ci = merge['source_indices'][0]
    detection = candidates[ci]
    contacts = [ellipsoid_contact(parents[i], detection)
                for i in (merge['parent_index'], death['parent_index'])]
    if all(c['relation'] != 'separated' for c in contacts):
        return dict(reason='native_observation_intersects_both_previous_bodies',
                    source_indices=[ci], contact_values=[c['contact_value'] for c in contacts])
    competing = []
    for option in existing_hypotheses:
        if (option.get('parent_index') != death['parent_index']
                or option.get('kind') not in ('continuation', 'merge_correction')
                or option.get('source_indices') != [ci] or len(option.get('cells', [])) != 1
                or option.get('shared_observation')):
            continue
        terms = option.get('terms', {})
        try:
            center = np.asarray(option['cells'][0]['center_xyz'], dtype=float)
            shape = np.asarray(option['cells'][0]['shape_matrix'], dtype=float)
            values = np.asarray([terms[k] for k in ('total', 'normalized_residual',
                'foreground_level', 'background_level')], dtype=float)
            valid = (center.shape == (3,) and shape.shape == (3, 3)
                     and np.all(np.isfinite(center)) and np.all(np.isfinite(shape))
                     and np.all(np.linalg.eigvalsh(shape) > 0) and np.all(np.isfinite(values))
                     and terms.get('exact_full_roi') is True and values[1] < 1.
                     and values[2] > values[3])
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
            valid = False
        if valid:
            competing.append(dict(hypothesis_id=option['hypothesis_id'],
                normalized_residual=float(values[1]), foreground_level=float(values[2]),
                background_level=float(values[3]), total=float(values[0])))
    if not competing:
        return None
    return dict(reason='scored_existing_identity_competes_for_same_observation',
        source_indices=[ci], contact_values=[c['contact_value'] for c in contacts],
        competing_hypotheses=competing,
        policy='Existing individually fitted continuation beats background on full image support; no new search radius, automatic survival or synthetic detection.')


def shared_observation_supported(parents, candidates, merge, death, *, existing_hypotheses=()):
    return shared_observation_basis(parents, candidates, merge, death,
        existing_hypotheses=existing_hypotheses) is not None


def shared_observation_hypotheses(rt, volume, parents, candidates, merge, death,
                                 settings, spacing, trace, frame, *, existing_hypotheses=()):
    basis = shared_observation_basis(parents, candidates, merge, death,
        existing_hypotheses=existing_hypotheses)
    if basis is None:
        return []
    indices = [merge['parent_index'], death['parent_index']]
    ci = merge['source_indices'][0]
    pair = [parents[i] for i in indices]
    group = 'shared_f%04d_%s_%s_%d' % (frame, pair[0]['cell_id'], pair[1]['cell_id'], ci)
    shared = dict(group_id=group, parent_indices=indices, source_indices=[ci],
                  meaning='One coarse observation jointly supports two existing identities; ledger token consumed once',
                  review_trigger=basis)
    mass = np.array([np.sqrt(np.linalg.det(p['shape_matrix'])) for p in pair])
    centroid = np.average(np.asarray([p['center_xyz'] for p in pair]), axis=0, weights=mass)
    shift = np.asarray(candidates[ci]['center_xyz']) - centroid
    # A weighted sum may leave roundoff even for an exactly centered detector.
    # Do not turn that into a second, numerically identical identity plan.
    scale = np.maximum(1., np.maximum(np.abs(centroid), np.abs(candidates[ci]['center_xyz'])))
    shift[np.abs(shift) <= np.finfo(float).eps * len(pair) * scale] = 0.
    hypotheses = []
    with span('contact_candidate_fit', frame=frame):
        for index, pi in enumerate(indices):
            parent = parents[pi]
            seeds = [rt.geometry(parent['cell_id'], parent['center_xyz'], parent['shape_matrix'])]
            moved = rt.geometry(parent['cell_id'], np.asarray(parent['center_xyz'])+shift, parent['shape_matrix'])
            if not np.array_equal(moved['center_xyz'], seeds[0]['center_xyz']):
                seeds.append(moved)
            domain = rt.Domain(volume, parent, [candidates[ci]] + pair + seeds, settings, spacing)
            for si, seed in enumerate(seeds):
                hid = group + '_%d_%d_continuation' % (index, si)
                if not domain.valid([seed]):
                    trace.emit(frame=frame, cell_id=parent['cell_id'], hypothesis_id=hid,
                        kind='contact_proposal', previous=[parent], proposed=[seed], accepted=[],
                        cost_before=None, cost_after=None, terms={}, decision='rejected',
                        reason='Historical shape is outside valid image support', shared_observation=shared)
                    continue
                fitted, terms = rt.pull(domain, [seed], trace, frame, parent, hid, settings)
                hypotheses.append(dict(parent_index=pi, source_indices=[ci] if index==0 else [],
                    cells=fitted, kind='continuation', hypothesis_id=hid, terms=terms,
                    shared_observation=deepcopy(shared)))
                # An isolated one-body fit can be attracted to the brighter
                # neighbor. Keep its motion prediction available to the later
                # joint two-body image fit, even when isolated pulling lowers
                # the one-body residual. This is a proposal, never a forced
                # identity or geometry; all scene checks still apply.
                if not (np.array_equal(fitted[0]['center_xyz'], seed['center_xyz'])
                        and np.array_equal(fitted[0]['shape_matrix'], seed['shape_matrix'])):
                    seed_terms = domain.score([seed], exact=True)
                    seed_hid = hid + '_motion_seed'
                    trace.emit(frame=frame, cell_id=parent['cell_id'], hypothesis_id=seed_hid,
                        kind='contact_proposal', previous=[parent], proposed=[seed], accepted=[seed],
                        cost_before=None, cost_after=seed_terms['total'], terms=seed_terms,
                        decision='evaluated', shared_observation=shared,
                        reason='Unmodified motion prediction retained for joint scene comparison; isolated one-body improvement cannot remove it',
                        roi=domain.description)
                    hypotheses.append(dict(parent_index=pi, source_indices=[ci] if index==0 else [],
                        cells=[deepcopy(seed)], kind='continuation', hypothesis_id=seed_hid,
                        terms=seed_terms, shared_observation=deepcopy(shared)))
    return hypotheses
