"""Carry an explicitly marked object through observed bodies, never a family.

This is a separate annotation proposal. It does not modify biological lineage,
geometry, object categories, observation count, or human trust flags. Only an
explicit Abnormal Spheroid label in the first selected frame starts a track;
an Unknown category or a stationary normal cell cannot create a new seed.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..tracking import _lineage_predictive as predictive
from .annotation_metadata import parse_cell_labels
from ..tracking.auto_lineage import _node
from ..tracking.fixed_geometry_lineage import FixedLineageOptions, _body, _cancel, _descriptors

LABEL = "Abnormal Spheroid"


def is_seed_label(label):
    return str(label).strip().casefold() == LABEL.casefold()


def _has_seed_label(cell):
    return any(is_seed_label(label) for label in parse_cell_labels(getattr(cell, "cell_labels", ())))


def _motion_model(observations, S):
    """Main NIW motion equations applied to observed displacement per frame.

    A missing observation contributes no synthetic measurement. For later
    reacquisition, measured displacement is divided by its actual frame gap.
    The temporary coordinates below encode velocity samples only; they are not
    cells and are never published or used to fill an empty image frame.
    """
    coordinate = np.zeros(3)
    frames = [dict(frame=0, cells=[dict(observations[0][1], cell_id="object", center_xyz=coordinate.tolist())])]
    edges = []
    for i, ((a, previous), (b, current)) in enumerate(zip(observations[:-1], observations[1:]), 1):
        coordinate = coordinate + (np.asarray(current["center_xyz"]) - previous["center_xyz"]) / (b - a)
        frames.append(dict(frame=i, cells=[dict(current, cell_id="object", center_xyz=coordinate.tolist())]))
        edges.append(dict(from_frame=i-1, to_frame=i, from_cell_id="object", to_cell_id="object", kind="continuation"))
    return predictive.motion_posterior(frames, edges, S)


def _appearance_model(positive, negative, current):
    samples = positive + negative + current
    if not samples:
        return None
    pool = np.asarray(samples)
    mean, variance = pool.mean(axis=0), np.maximum(pool.var(axis=0), np.finfo(float).eps)
    return dict(matched=predictive.feature_posterior(positive, mean, variance),
                unmatched=predictive.feature_posterior(negative, mean, variance))


def _assignment(costs, forbidden=None):
    """One target per seed, with one private no-observation choice per seed."""
    costs = np.asarray(costs, float)
    rows, columns = costs.shape
    matrix = np.full((rows, columns + rows), np.inf)
    matrix[:, :columns] = costs
    for i in range(rows):
        matrix[i, columns + i] = 0.
    if forbidden is not None:
        matrix[forbidden] = np.inf
    if not rows:
        return {}, 0.
    r, c = linear_sum_assignment(matrix)
    return {int(i): int(j) for i, j in zip(r, c)}, float(matrix[r, c].sum())


def _division_observations(cells_by_frame, events):
    """Use actual paired edges, not binary-looking names or shape guesses."""
    parents, children = set(), set()
    frames = sorted(cells_by_frame)
    for old, new in zip(frames[:-1], frames[1:]):
        previous = {_node(c): i for i, c in enumerate(cells_by_frame[old])}
        current = {_node(c): i for i, c in enumerate(cells_by_frame[new])}
        groups = {}
        for j, cell in enumerate(cells_by_frame[new]):
            parent = str(getattr(cell, "source_parent_id", "") or "")
            if _node(cell) not in previous and parent in previous and parent not in current:
                groups.setdefault(parent, []).append(j)
        for parent, targets in groups.items():
            if len(targets) == 2:
                parents.add((old, previous[parent]))
                children.update((new, j) for j in targets)
    for event in events:
        if event.kind == "division" and event.parent_index is not None and len(event.child_indices) == 2:
            parents.add((event.frame_from, event.parent_index))
            children.update((event.frame_to, j) for j in event.child_indices)
    return parents, children


def annotate_seeded_objects(proposal, source_cells_by_frame, *, volume_loader=None,
                            options=None, progress=None, cancelled=None):
    """Return a new LineageProposal with separate, reviewable label additions.

    Existing trusted identity continuations are used directly. At an identity
    gap, all observed bodies compete against an explicit unmatched alternative
    using predictive displacement and, when supplied, the real 3D texture
    model. The null is an unrelated body uniformly located in the field of view
    with equal prior odds. A strict positive global assignment margin is needed;
    only floating-point equality tolerance is used, not a distance or biological
    confidence cutoff. These are model choices, not calibrated certainty.
    """
    started = time.monotonic()
    options = options or proposal.options or FixedLineageOptions()
    output = copy.deepcopy(proposal.cells_by_frame)
    frames = sorted(output)
    if not frames:
        raise ValueError("No observations to annotate")
    if set(frames) != set(source_cells_by_frame) or any(len(output[f]) != len(source_cells_by_frame[f]) for f in frames):
        raise ValueError("Object annotations require the unchanged input observation inventory")
    spacing = np.asarray(options.scale_zyx, float)[::-1]
    S = np.diag(spacing)
    seed_frame = frames[0]
    seed_indices = [i for i, cell in enumerate(source_cells_by_frame[seed_frame]) if _has_seed_label(cell)]
    summary = copy.deepcopy(proposal.summary)
    report = dict(algorithm="seeded_object_annotation_v1", seed_frame=seed_frame,
        seed_policy="Only explicit Abnormal Spheroid labels in the first selected frame",
        seeds=[], changes=[], observations=[], suggestions=[],
        geometry_unchanged=True, lineage_unchanged=True, object_categories_unchanged=True,
        review_required=True, unobserved_bodies_created=0,
        image_evidence="real 3D texture" if volume_loader is not None else "geometry only",
        confidence="Model comparison and exact assignment margin, not calibrated biological confidence",
        null_model="Unrelated observation uniform in field of view; equal prior odds with a continuing object",
        inheritance="Same observed object only; never across a division or by family color")
    if not seed_indices:
        report["elapsed_seconds"] = time.monotonic() - started
        summary["object_annotations"] = report
        return replace(proposal, cells_by_frame=output, summary=summary)
    bodies = {f: [_body(cell, i, spacing) for i, cell in enumerate(output[f])] for f in frames}
    if volume_loader is not None:
        descriptors, shape = _descriptors(volume_loader, seed_frame, bodies[seed_frame], spacing, options, cancelled)
    else:
        descriptors, shape = None, None
    tracks = []
    for index in seed_indices:
        seed = source_cells_by_frame[seed_frame][index]
        tracks.append(dict(seed_index=index, seed_node_id=_node(seed), observations=[(seed_frame,bodies[seed_frame][index])],
                           last_frame=seed_frame, last_index=index, last_node=_node(output[seed_frame][index]),
                           descriptor=descriptors[index] if descriptors is not None else None, halted=False))
        report["seeds"].append(dict(frame=seed_frame, cell_index=index, node_id=_node(seed)))
        report["observations"].append(dict(frame=seed_frame, cell_index=index, seed_node_id=_node(seed), method="explicit seed label"))
    division_parents, division_children = _division_observations(output, proposal.events)
    continuation_events = {(e.frame_to, e.parent_index): e.child_indices[0] for e in proposal.events
                           if e.kind == "continuation" and e.parent_index is not None and len(e.child_indices) == 1}
    positive, negative = [], []
    for step, frame in enumerate(frames[1:], 1):
        _cancel(cancelled)
        if progress:
            progress(frames[step-1], frame, step-1, len(frames)-1, f"Following marked objects in frame {frame}; cell geometry and lineage stay unchanged")
        if volume_loader is not None:
            current_descriptors, shape = _descriptors(volume_loader, frame, bodies[frame], spacing, options, cancelled)
        else:
            current_descriptors = None
        if shape is not None:
            exposure = float(np.prod(shape) * np.linalg.det(S))
            exposure_source = "TIFF field of view"
        else:
            extent_bodies = bodies[frame] + [track["observations"][-1][1] for track in tracks]
            lower = np.min([S @ np.asarray(b["center_xyz"]) - np.sqrt(np.diag(S @ np.asarray(b["shape_matrix"]) @ S)) for b in extent_bodies],axis=0)
            upper = np.max([S @ np.asarray(b["center_xyz"]) + np.sqrt(np.diag(S @ np.asarray(b["shape_matrix"]) @ S)) for b in extent_bodies],axis=0)
            exposure = float(np.prod(np.maximum(upper-lower,spacing)))
            exposure_source = "observed ellipsoid bounding box; approximate field of view"
        affinities = {}
        if current_descriptors is not None:
            for ti, track in enumerate(tracks):
                if not track["halted"]:
                    _cancel(cancelled)
                    affinities[ti] = [predictive.texture_affinity(track["descriptor"], d) for d in current_descriptors]
        current_features = [predictive.appearance_features(a) for row in affinities.values() for a in row]
        appearance = _appearance_model(positive, negative, current_features)
        accepted, claimed, unresolved = {}, {}, []
        for ti, track in enumerate(tracks):
            if track["halted"]:
                continue
            last_frame, last_index = track["last_frame"], track["last_index"]
            if (last_frame,last_index) in division_parents and last_frame == frames[step-1]:
                track["halted"] = True
                report["suggestions"].append(dict(frame=frame,seed_node_id=track["seed_node_id"],
                    reason="Existing paired division meets this object track. Label propagation stopped; review the lineage or object identity."))
                continue
            direct = None
            if last_frame == frames[step-1]:
                if frame > proposal.anchor_frame:
                    direct = continuation_events.get((frame,last_index))
                else:
                    previous = output[last_frame][last_index]
                    matches = [j for j,c in enumerate(output[frame]) if _node(c) == track["last_node"]]
                    confirmed_prefix = proposal.summary.get("prefix_trust_authorization") == "User confirmed the selected prefix"
                    if len(matches)==1 and (confirmed_prefix or (getattr(previous,"manual_lineage_linked",False) and getattr(output[frame][matches[0]],"manual_lineage_linked",False))):
                        direct = matches[0]
            if direct is not None and (frame,direct) not in division_children:
                if direct in claimed:
                    other = claimed.pop(direct)
                    accepted.pop(other,None)
                    unresolved.extend([other,ti])
                else:
                    accepted[ti] = dict(index=direct, method="trusted continuation" if frame <= proposal.anchor_frame else "predicted continuation", margin=None)
                    claimed[direct] = ti
            else:
                unresolved.append(ti)
        unresolved = list(dict.fromkeys(unresolved))
        targets = [j for j in range(len(output[frame])) if j not in claimed]
        costs = np.empty((len(unresolved),len(targets)))
        terms = {}
        for row, ti in enumerate(unresolved):
            track = tracks[ti]
            model = _motion_model(track["observations"],S)
            gap = frame-track["last_frame"]
            location = np.asarray(model["location"])
            previous_center = S @ np.asarray(track["observations"][-1][1]["center_xyz"])
            for col,j in enumerate(targets):
                delta = (S @ np.asarray(bodies[frame][j]["center_xyz"])-previous_center)/gap-location
                motion = predictive.motion_cost(delta,model)+3*np.log(gap)-np.log(exposure)
                texture = predictive.appearance_cost(affinities[ti][j],appearance) if ti in affinities and appearance is not None else 0.
                costs[row,col] = motion+texture
                terms[row,col] = dict(motion_log_ratio=float(motion),texture_log_ratio=float(texture),
                    observation_gap=gap,exposure_source=exposure_source,model=model)
        assigned, objective = _assignment(costs)
        for row,ti in enumerate(unresolved):
            _cancel(cancelled)
            col = assigned[row]
            if col >= len(targets):
                report["suggestions"].append(dict(frame=frame,seed_node_id=tracks[ti]["seed_node_id"],
                    reason="No observed body was preferred over the unmatched alternative. No body or label was fabricated.",
                    best_model_cost=float(np.min(costs[row])) if len(targets) else None))
                continue
            _, alternative = _assignment(costs,forbidden=(row,col))
            margin = alternative-objective
            tolerance = 64*np.finfo(float).eps*max(1.,abs(objective),abs(alternative))
            j = targets[col]
            evidence = dict(terms[row,col],assignment_margin=float(margin),null_cost=0.,
                            matched_cost=float(costs[row,col]),numerical_equality_tolerance=float(tolerance))
            if margin <= tolerance:
                report["suggestions"].append(dict(frame=frame,cell_index=j,seed_node_id=tracks[ti]["seed_node_id"],
                    reason="An equally good global assignment exists. Label not propagated.",evidence=evidence))
            elif (frame,j) in division_children:
                tracks[ti]["halted"] = True
                report["suggestions"].append(dict(frame=frame,cell_index=j,seed_node_id=tracks[ti]["seed_node_id"],
                    reason="The proposed body participates in a paired division. Object-label propagation stopped for review.",evidence=evidence))
            else:
                accepted[ti] = dict(index=j,method="predictive object bridge",margin=float(margin),evidence=evidence)
        for ti,match in accepted.items():
            track, j = tracks[ti],match["index"]
            cell = output[frame][j]
            row = dict(frame=frame,cell_index=j,seed_frame=seed_frame,seed_node_id=track["seed_node_id"],
                       method=match["method"],margin=match["margin"],evidence=match.get("evidence",{}))
            if not _has_seed_label(cell):
                cell.cell_labels = tuple(dict.fromkeys((*parse_cell_labels(getattr(cell,"cell_labels",())),LABEL)))
                report["changes"].append(dict(row,added_labels=[LABEL],review_status="needs_review"))
            report["observations"].append(row)
            if ti in affinities:
                for candidate,affinity in enumerate(affinities[ti]):
                    (positive if candidate==j else negative).append(predictive.appearance_features(affinity))
            track["observations"].append((frame,bodies[frame][j]))
            track.update(last_frame=frame,last_index=j,last_node=_node(cell),
                         descriptor=current_descriptors[j] if current_descriptors is not None else None)
        if progress:
            progress(frames[step-1],frame,step,len(frames)-1,f"Frame {frame}: {len(accepted)} marked objects followed; original cell shapes and lineage retained")
    report["elapsed_seconds"] = time.monotonic()-started
    report["changed_observations"] = len(report["changes"])
    report["limitations"] = ["Existing identity links may themselves be wrong", "Texture and motion model scores are not calibrated confidence", "No observation can be created for an omitted object", "Division conflicts and model ties require human review"]
    summary["object_annotations"] = report
    _cancel(cancelled)
    return replace(proposal,cells_by_frame=output,summary=summary)
