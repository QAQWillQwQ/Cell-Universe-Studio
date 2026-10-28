"""Build a review lineage without changing any supplied 3D observation.

The predictive motion, event-frequency, daughter-spread and real 3D texture
models come from Cell Lumen's temporal linker. Unlike its segmentation stage,
this adapter never excludes or refits input ellipsoids. Every target is owned
exactly once by a continuation, paired division, or unresolved appearance.
All candidate children and all unordered pairs remain eligible. Scores are
negative model log densities, not calibrated probabilities of biological truth.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from itertools import combinations
import math
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from . import _lineage_predictive as predictive
from ..annotations.annotation_metadata import PAIR_LABEL, parse_cell_labels
from .auto_lineage import (LineageCancelled, LineageEvent, LineageProposal, _color,
                           _eligible, _geometry, _node, _valid_color)
from .manual_lineage import validate_lineage


def _control(default, label, help_text, minimum=None, maximum=None):
    return field(default=default, metadata={"label": label, "help": help_text,
                                           "min": minimum, "max": maximum})


@dataclass(frozen=True)
class FixedLineageOptions:
    scale_zyx: tuple[float, float, float] = field(default=(1., 1., 1.), metadata={
        "label": "Voxel spacing Z, Y, X", "readonly": True,
        "help": "Use the same calibration as the imported 3D bodies."})
    inherit_labels: bool = _control(True, "Inherit family labels", "Keep ordinary family labels and each target's own annotations.")
    solver_time_limit: float = _control(30., "Assignment time limit (seconds)", "Stop if the optimum is not established. Cancellation is checked between solver calls; a difficult solve may take time to stop.", .1, 300.)
    texture_grid: int = _control(21, "3D texture samples per axis", "Numerical image sampling resolution, not a biological division threshold.", 5, 51)
    texture_radius: float = _control(1.5, "3D texture window (body radii)", "Extent of the 3D texture sampling region around each supplied body.", 1., 3.)


def _cancel(cancelled):
    if cancelled is not None and cancelled():
        raise LineageCancelled("Lineage generation cancelled; source cells and files unchanged.")


def _validate_options(options):
    spacing = np.asarray(options.scale_zyx, float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Voxel spacing must contain three finite positive values")
    for name in ("solver_time_limit", "texture_grid", "texture_radius"):
        value = getattr(options, name)
        meta = options.__dataclass_fields__[name].metadata
        if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value) or not meta["min"] <= value <= meta["max"]:
            raise ValueError(f"Invalid lineage option: {name}")
    if not isinstance(options.texture_grid, int):
        raise ValueError("Texture sampling grid must be an integer")


def _body(cell, index, scale_xyz):
    # Studio radii are calibrated before rotation. Convert the resulting tensor
    # back to raw XYZ once, so the main mathematical functions see their usual
    # convention. No field on the supplied cell is changed.
    geometry = _geometry(cell, scale_xyz)
    inverse = np.diag(1 / scale_xyz)
    return dict(cell_id=_node(cell), geometry_source_id=f"observation_{index}",
                center_xyz=[float(cell.x), float(cell.y), float(cell.z)],
                shape_matrix=(inverse @ geometry.covariance @ inverse).tolist(),
                parent_id=str(getattr(cell, "source_parent_id", "") or ""),
                observation_index=index)


def _trusted(cell):
    # Display colors must never promote a previous algorithm proposal to truth.
    review = str(getattr(cell, "auto_lineage_review_status", "") or "").casefold()
    if review == "not_reviewed":
        return False
    return bool(getattr(cell, "manual_lineage_linked", False)) or review == "human_checked"


def _prefix_edges(frames, proposed, trusted_prefix=False):
    result = []
    for old, new in zip(frames[:-1], frames[1:]):
        old_cells = {c["cell_id"]: c for c in old["cells"]}
        groups = {}
        for child in new["cells"]:
            source = proposed[new["frame"]][child["observation_index"]]
            if not (trusted_prefix or _trusted(source)):
                continue
            cid, pid = child["cell_id"], child.get("parent_id")
            if cid in old_cells:
                parent = old_cells[cid]
                if trusted_prefix or _trusted(proposed[old["frame"]][parent["observation_index"]]):
                    result.append(dict(from_frame=old["frame"], to_frame=new["frame"],
                        from_cell_id=cid, to_cell_id=cid, kind="continuation"))
            elif pid in old_cells:
                parent = old_cells[pid]
                if trusted_prefix or _trusted(proposed[old["frame"]][parent["observation_index"]]):
                    groups.setdefault(pid, []).append(cid)
        for pid, children in groups.items():
            # One annotated daughter alone is incomplete evidence, not a known
            # binary split from which to learn daughter separation.
            if len(children) == 2:
                result.extend(dict(from_frame=old["frame"], to_frame=new["frame"],
                    from_cell_id=pid, to_cell_id=cid, kind="division") for cid in children)
    return result


def _model(frames, edges, S, affinities, current, image_available):
    # Statistical rates require complete observed transitions. Use trusted seed
    # edges (or earlier proposed edges), and explicitly report absent links.
    event = predictive.event_parameters(frames, edges, S)
    if any(frame["cells"] for frame in frames):
        first_nonempty = next(i for i, f in enumerate(frames) if f["cells"])
        motion = predictive.motion_posterior(frames[first_nonempty:],
                    [e for e in edges if e["from_frame"] >= frames[first_nonempty]["frame"]], S)
    else:
        motion = dict(count=0, location=[0., 0., 0.], df=3.,
                      scale=(S @ S / 9).tolist(), prior_covariance=(S @ S / 6).tolist())
    appearance = None
    if image_available and current["parents"] and current["children"]:
        appearance = predictive.calibrate_appearance(frames, edges, affinities, current)
    return dict(**event, motion_predictive=motion, appearance_predictive=appearance)


def _options(parents, children, S, model, volume, current, cancelled=None):
    """Same event equations as main choose(), with explicit cost components."""
    motion = model["motion_predictive"]
    probabilities = np.asarray(model["event_probabilities"])
    centers = [S @ np.asarray(c["center_xyz"]) for c in children]
    drift = np.asarray(motion["location"])
    result = []
    for pi, parent in enumerate(parents):
        _cancel(cancelled)
        mu = S @ np.asarray(parent["center_xyz"]) + drift
        covariance = predictive.body_covariance(parent, S) * model["division_scale"] + S @ S / 12
        result.append(dict(parent_index=pi, source_indices=[], kind="death", terms={
            "event_prior": float(-np.log(probabilities[0]))}))
        for ci, center in enumerate(centers):
            result.append(dict(parent_index=pi, source_indices=[ci], kind="continuation", terms={
                "event_prior": float(-np.log(probabilities[1])),
                "motion": predictive.motion_cost(center - mu, motion)}))
        for ai, bi in combinations(range(len(children)), 2):
            a, b = centers[ai], centers[bi]
            result.append(dict(parent_index=pi, source_indices=[ai, bi], kind="division", terms={
                "event_prior": float(-np.log(probabilities[2])),
                "midpoint_motion": predictive.motion_cost((a + b) / 2 - mu, motion),
                "daughter_spread": predictive.gaussian_cost((a - b) / 2, covariance),
                "coordinate_jacobian": float(2 * np.log(2))}))
    for ci in range(len(children)):
        result.append(dict(parent_index=None, source_indices=[ci], kind="birth", terms={
            "appearance_prior": float(np.log(volume) - np.log(model["birth_rate"]))}))
    appearance = model["appearance_predictive"]
    for index, option in enumerate(result):
        if index % 256 == 0:
            _cancel(cancelled)
        pi, child_indices = option["parent_index"], option["source_indices"]
        if pi is not None and child_indices and appearance is not None:
            option["terms"]["texture_residual_evidence"] = sum(
                predictive.appearance_cost(current["values"][pi][ci], appearance) for ci in child_indices)
        option["cost"] = float(sum(option["terms"].values()))
    return result


def _assign(options, parent_count, child_count, seconds, cancelled=None):
    """Exact ownership assignment, without any segmentation collision filter."""
    if not options:
        return [], dict(objective=0., options=0, elapsed_seconds=0., optimal=True)
    rows, cols = [], []
    for column, item in enumerate(options):
        if item["parent_index"] is not None:
            rows.append(item["parent_index"]); cols.append(column)
        for child in item["source_indices"]:
            rows.append(parent_count + child); cols.append(column)
    costs = np.asarray([item["cost"] for item in options])
    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite lineage model costs")
    count = parent_count + child_count
    matrix = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(count, len(options))).tocsc()
    constraint = LinearConstraint(matrix, np.ones(count), np.ones(count))
    started = time.monotonic()
    # HiGHS has no resumable search or Python cancellation callback through
    # scipy.milp. Short initial attempts make easy cases responsive; each retry
    # gets a larger interval instead of repeatedly discarding a 2-second search.
    # A difficult final call can delay cancellation until the remaining deadline.
    # No incumbent or partial assignment is ever published as an optimum.
    attempt = 0
    while True:
        _cancel(cancelled)
        remaining = seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise RuntimeError("Lineage assignment did not establish an optimum before its time limit")
        interval = min(remaining, .5 * (4. ** attempt))
        solution = milp(costs, integrality=np.ones(len(costs)), bounds=Bounds(np.zeros(len(costs)), np.ones(len(costs))),
                        constraints=constraint, options={"time_limit": interval, "mip_rel_gap": 0.})
        _cancel(cancelled)
        attempt += 1
        if solution.success and solution.x is not None:
            chosen = np.flatnonzero(solution.x > .5).tolist()
            coverage = np.asarray(matrix[:, chosen].sum(axis=1)).ravel()
            if not np.array_equal(coverage, np.ones(count)):
                raise RuntimeError("Lineage solver violated unique ownership")
            return chosen, dict(objective=float(solution.fun), options=len(options),
                elapsed_seconds=time.monotonic() - started, optimal=True, attempts=attempt,
                solver_policy="Increasing fresh solver attempts within a total deadline; cancellation between attempts",
                every_parent_once=True, every_observation_once=True, biological_merge_allowed=False)
        if solution.status != 1:
            raise RuntimeError(f"Lineage assignment failed: {solution.message}")


def _descriptors(volume_loader, frame, bodies, spacing, options, cancelled):
    _cancel(cancelled)
    volume = np.asarray(volume_loader(frame))
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError(f"Frame {frame}: expected a finite 3D TIFF volume")
    result = []
    for index, body in enumerate(bodies):
        _cancel(cancelled)
        result.append(predictive.texture_descriptor(volume, body,
            [other for j, other in enumerate(bodies) if j != index], spacing,
            grid=options.texture_grid, radius=options.texture_radius))
    return result, tuple(volume.shape)


def _affinity(parents, children, before, after, cancelled):
    values = []
    for descriptor in before:
        _cancel(cancelled)
        values.append([predictive.texture_affinity(descriptor, other) for other in after])
    return dict(parents=[predictive.geometry_id(c) for c in parents],
                children=[predictive.geometry_id(c) for c in children], values=values)


def _new_identity(cell, node, root, color, parent=""):
    cell.name = cell.source_node_id = node
    cell.source_parent_id = parent
    cell.lineage_root_id = root
    cell.lineage_color_rgb = copy.deepcopy(color)
    cell.manual_lineage_linked = False
    cell.lineage_color_mode = "family"


def propose_lineage(cells_by_frame: dict[int, list[Any]], anchor_frame: int,
                    options: FixedLineageOptions | None = None, *,
                    progress: Callable | None = None, cancelled: Callable | None = None,
                    volume_loader: Callable | None = None,
                    volume_shape_zyx=None, trusted_prefix: bool = False) -> LineageProposal:
    """Preserve the trusted prefix and infer only later connections.

    TIFFs, when supplied, are sampled as complete 3D neighborhoods. Future
    names, parent IDs, family colors and pair labels never enter scoring.
    CSV-only mode omits image evidence explicitly. It does not manufacture a
    valley or a pixel residual from ellipsoid geometry. ``trusted_prefix=True``
    is reserved for a user-confirmed prefix and can override stale review flags;
    it does not alter the saved prefix or trust any later inferred connection.
    """
    started = time.monotonic()
    options = options or FixedLineageOptions()
    _validate_options(options)
    _cancel(cancelled)
    frames = sorted(cells_by_frame)
    if not frames or any(not isinstance(frame, int) or isinstance(frame, bool) or frame < 0 for frame in frames):
        raise ValueError("Choose cells with integer frame numbers")
    if anchor_frame not in frames:
        raise ValueError("Anchor frame is not in selected cells")
    if any(b != a + 1 for a, b in zip(frames[:-1], frames[1:])):
        raise ValueError("Selected frame numbers are not continuous")
    proposed = copy.deepcopy(cells_by_frame)
    seed = {f: proposed[f] for f in frames if f <= anchor_frame}
    validate_lineage(seed)
    spacing = np.asarray(options.scale_zyx, float)[::-1]
    S = np.diag(spacing)
    bodies = {f: [_body(c, i, spacing) for i, c in enumerate(proposed[f]) if _eligible(c)] for f in frames}
    # Validate excluded observations too: exclusion is semantic, never hiding
    # broken geometry or removing the original row.
    for f in frames:
        for cell in proposed[f]:
            _geometry(cell, spacing)
    history = [dict(frame=f, cells=copy.deepcopy(bodies[f])) for f in frames if f <= anchor_frame]
    edges = _prefix_edges(history, proposed, trusted_prefix=trusted_prefix)
    prefix_edge_count = len(edges)
    occupied = {_node(cell) for values in seed.values() for cell in values}
    parent_map = {_node(c): str(getattr(c, "source_parent_id", "") or "") for values in seed.values() for c in values}
    roots, colors, labels = {}, {}, {}
    for values in seed.values():
        for cell in values:
            node = _node(cell)
            root = node
            while parent_map.get(root):
                root = parent_map[root]
            root = str(getattr(cell, "lineage_root_id", "") or root)
            roots[node] = root
            color = getattr(cell, "lineage_color_rgb", None)
            if _valid_color(color):
                colors.setdefault(root, tuple(color))
            labels.setdefault(root, tuple(label for label in parse_cell_labels(getattr(cell, "cell_labels", ())) if label != PAIR_LABEL and label.casefold() != "abnormal spheroid"))
    affinities = {}
    descriptors = None
    shape = tuple(volume_shape_zyx) if volume_shape_zyx is not None else None
    if shape is not None and (len(shape) != 3 or any(not math.isfinite(float(x)) or x <= 0 for x in shape)):
        raise ValueError("Expected a positive volume shape Z, Y, X")
    if volume_loader is not None:
        previous_bodies = None
        for i, f in enumerate(f for f in frames if f <= anchor_frame):
            if progress:
                progress(f, f, i, len(seed), f"Reading 3D texture and trusted history at frame {f}")
            current, shape = _descriptors(volume_loader, f, bodies[f], spacing, options, cancelled)
            if previous_bodies is not None:
                affinities[f] = _affinity(previous_bodies, bodies[f], descriptors, current, cancelled)
            descriptors, previous_bodies = current, bodies[f]
    transitions = [(a, b) for a, b in zip(frames[:-1], frames[1:]) if b > anchor_frame]
    events, diagnostics = [], []
    for step, (old, new) in enumerate(transitions, 1):
        _cancel(cancelled)
        if progress:
            progress(old, new, step - 1, len(transitions), f"Connecting fixed bodies: frame {old} -> {new}")
        parents, children = history[-1]["cells"], copy.deepcopy(bodies[new])
        image_available = volume_loader is not None
        if image_available:
            current_descriptors, shape = _descriptors(volume_loader, new, children, spacing, options, cancelled)
            current = _affinity(parents, children, descriptors, current_descriptors, cancelled)
            descriptors = current_descriptors
        else:
            current = dict(parents=[predictive.geometry_id(c) for c in parents],
                           children=[predictive.geometry_id(c) for c in children], values=[])
        affinities[new] = current
        model = _model(history, edges, S, affinities, current, image_available)
        if shape is not None:
            volume = float(np.prod(shape) * np.linalg.det(S))
            volume_source = "TIFF field of view" if image_available else "supplied field of view"
        else:
            # CSV-only exposure: a data-derived bounding box including the full
            # ellipsoid extents. This is an explicit scene-volume approximation.
            combined = parents + children
            if combined:
                lo = np.min([S @ np.asarray(c["center_xyz"]) - np.sqrt(np.diag(S @ np.asarray(c["shape_matrix"]) @ S)) for c in combined], axis=0)
                hi = np.max([S @ np.asarray(c["center_xyz"]) + np.sqrt(np.diag(S @ np.asarray(c["shape_matrix"]) @ S)) for c in combined], axis=0)
                volume = float(np.prod(np.maximum(hi - lo, spacing)))
            else:
                volume = float(np.prod(spacing))
            volume_source = "CSV ellipsoid bounding box; approximate exposure"
        choices = _options(parents, children, S, model, volume, current, cancelled)
        selected, solver = _assign(choices, len(parents), len(children), options.solver_time_limit, cancelled)
        assigned_targets = set()
        for selected_index in selected:
            option = choices[selected_index]
            pi, cis = option["parent_index"], option["source_indices"]
            source = proposed[old][parents[pi]["observation_index"]] if pi is not None else None
            kind = option["kind"]
            parent_id = _node(source) if source is not None else ""
            root = str(getattr(source, "lineage_root_id", "") or roots.get(parent_id, parent_id)) if source else ""
            color = colors.get(root, getattr(source, "lineage_color_rgb", None)) if source else None
            if not _valid_color(color):
                color = _color(root)
            ordered = sorted(cis, key=lambda ci: tuple(children[ci]["center_xyz"]))
            if kind == "division":
                stem, serial = parent_id, 1
                while stem + "0" in occupied or stem + "1" in occupied:
                    serial += 1
                    stem = f"{parent_id}__division{serial}_"
            for order, ci in enumerate(ordered):
                original_index = children[ci]["observation_index"]
                target = proposed[new][original_index]
                assigned_targets.add(original_index)
                if kind == "continuation":
                    node, parent = parent_id, str(getattr(source, "source_parent_id", "") or "")
                elif kind == "division":
                    node, parent = stem + str(order), parent_id
                else:
                    node, serial = f"auto_f{new}_cell{original_index + 1}_1", 1
                    while node in occupied:
                        serial += 1
                        node = f"auto_f{new}_cell{original_index + 1}_{serial}_1"
                    parent, root, color = "", node, _color(node)
                occupied.add(node)
                _new_identity(target, node, root, color, parent)
                roots[node] = root
                if source is not None and options.inherit_labels:
                    inherited = tuple(label for label in parse_cell_labels(getattr(source, "cell_labels", ())) if label != PAIR_LABEL and label.casefold() != "abnormal spheroid")
                    target.cell_labels = tuple(dict.fromkeys((*labels.get(root, ()), *inherited,
                                                            *parse_cell_labels(getattr(target, "cell_labels", ())))))
                children[ci].update(cell_id=node, parent_id=parent)
                if source is not None:
                    edges.append(dict(from_frame=old, to_frame=new, from_cell_id=parent_id, to_cell_id=node, kind=kind))
            child_indices = tuple(children[ci]["observation_index"] for ci in cis)
            evidence = dict(cost_components=option["terms"], transition_objective=solver["objective"],
                model=model, image_evidence="3D texture residual" if image_available else "not supplied",
                all_child_pairs_eligible=True, volume_source=volume_source,
                geometry_fixed=True, assignment_options=len(choices))
            reason = {
                "continuation": "One previous cell keeps its identity in this observation. Review this proposed connection; supplied 3D bodies are unchanged.",
                "division": "The mother is replaced by these two observations together. Review the proposed daughter pair; supplied 3D bodies are unchanged.",
                "birth": "No previous parent was selected. This may be a missed continuation or division link, or entry into view; it is not a confirmed biological birth. Inspect this observation.",
                "death": "No following observation was selected for this cell. This may be a missed connection or exit from view; it does not establish cell death. Inspect this ending.",
            }[kind]
            events.append(LineageEvent(old, new, kind, parent_id,
                tuple(_node(proposed[new][i]) for i in child_indices), option["cost"], None,
                reason,
                evidence, True, parents[pi]["observation_index"] if pi is not None else None, child_indices))
        for i, target in enumerate(proposed[new]):
            if i in assigned_targets:
                continue
            # Unknown/debris rows remain present, independently named, and are
            # not used as evidence for cell motion or division rates.
            node, serial = f"auto_f{new}_excluded{i + 1}_1", 1
            while node in occupied:
                serial += 1
                node = f"auto_f{new}_excluded{i + 1}_{serial}_1"
            occupied.add(node)
            _new_identity(target, node, node, _color(node))
            events.append(LineageEvent(old, new, "birth", children=(node,), child_indices=(i,),
                reason="Non-cell or Unknown annotation retained without an inferred biological link.",
                evidence={"eligible_cell": False, "geometry_fixed": True}))
        history.append(dict(frame=new, cells=children))
        diagnostics.append(dict(frame=new, model=model, solver=solver, volume_source=volume_source))
        if progress:
            progress(old, new, step, len(transitions), f"Frame {new} finished: {len(proposed[new])} input bodies retained")
    _cancel(cancelled)
    validate_lineage(proposed)
    counts = {kind: sum(e.kind == kind for e in events) for kind in ("continuation", "division", "ambiguous", "birth", "death")}
    summary = dict(**counts, frames=len(frames), transitions=len(transitions), elapsed_seconds=time.monotonic() - started,
        algorithm_id="fixed_geometry_main_v1", algorithm="Main temporal predictive model with fixed supplied geometry",
        geometry_preserved=True, all_observations_retained=True, review_required=True,
        prefix_trusted_edges=prefix_edge_count, prefix_trust_authorization=("User confirmed the selected prefix" if trusted_prefix else "Explicit row trust flags"), inferred_edges=len(edges) - prefix_edge_count,
        prefix_frame_count=len(seed), image_evidence="3D texture residual" if volume_loader else "CSV geometry only; no pixel evidence",
        candidate_policy="All children and all unordered daughter pairs; no distance, angle, size or candidate-count gates",
        training="No neural training. Explicitly trusted earlier links calibrate statistical models; later steps use earlier proposals only.",
        score_interpretation="Negative predictive log densities and model ratios, not calibrated biological confidence. Exact assignment uncertainty not estimated.",
        limitations=["Previous predicted mistakes can bias later model estimates", "Incomplete trusted links can bias event rates", "Gaussian daughter spread and Student t motion are assumptions", "Whole sequence is processed forward, not optimized jointly over future frames"],
        transitions_detail=diagnostics)
    return LineageProposal(proposed, tuple(events), summary, options, anchor_frame)


propose_fixed_geometry_lineage = propose_lineage
