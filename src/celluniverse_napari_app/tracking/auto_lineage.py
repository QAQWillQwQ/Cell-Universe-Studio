"""Conservative, Qt-free proposals for adjacent-frame cell lineage.

This is an adjustable geometry model, not a trained classifier. Each transition
is solved jointly (binary integer assignment), with explicit births and deaths;
the whole movie is not claimed to be a single globally optimal trajectory.
Frame keys are real dataset frame NUMBERS, unlike manual_lineage's UI indices.
CSV ellipsoids are not segmentation masks, so no image valley is invented from
their axes. An optional provider can supply actual image evidence separately.
"""

from __future__ import annotations

import colorsys
import copy
from dataclasses import asdict, dataclass, field
import hashlib
import itertools
import math
import time
from typing import Any, Callable, Mapping

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix

from ..annotations.annotation_metadata import PAIR_LABEL, parse_cell_labels
from ..core.geometry import rotation_matrix_from_euler
from .manual_lineage import validate_lineage


def _control(default, label, help_text, minimum=None, maximum=None):
    return field(default=default, metadata={"label": label, "help": help_text,
                                          "min": minimum, "max": maximum})


@dataclass(frozen=True)
class LineageOptions:
    scale_zyx: tuple[float, float, float] = field(
        default=(1.0, 1.0, 1.0), metadata={"label": "Voxel spacing Z, Y, X", "readonly": True,
        "help": "Physical voxel spacing; positions and ellipsoid radii use the same calibration."})
    inherit_labels: bool = _control(True, "Inherit ordinary labels", "Keep target labels and inherit founder labels, never another frame's daughter pair ID.")
    max_displacement_radii: float = _control(2.5, "Maximum movement (cell radii)", "Movement gate after optional drift compensation, in calibrated ellipsoid radii.", 0.1, 20.0)
    max_continuation_volume_ratio: float = _control(2.0, "Continuation volume ratio limit", "Accept volume ratios between 1 / limit and limit.", 1.01, 10.0)
    min_division_volume_ratio: float = _control(0.55, "Minimum combined daughter volume", "Combined daughter volume divided by mother volume.", 0.01, 1.5)
    max_division_volume_ratio: float = _control(1.6, "Maximum combined daughter volume", "Combined daughter volume divided by mother volume.", 0.1, 4.0)
    max_daughter_volume_ratio: float = _control(0.88, "Largest daughter volume ratio", "Each daughter must be smaller than this fraction of the mother.", 0.1, 1.5)
    max_daughter_separation_radii: float = _control(3.0, "Maximum daughter separation", "Pair separation divided by the mother's largest physical semiaxis.", 0.1, 10.0)
    movement_weight: float = _control(1.0, "Movement weight", "Relative weight of calibrated displacement.", 0.0, 10.0)
    volume_weight: float = _control(0.8, "Volume weight", "Relative weight of log volume changes.", 0.0, 10.0)
    shape_weight: float = _control(0.35, "Shape weight", "Relative weight of calibrated ellipsoid shape changes.", 0.0, 10.0)
    division_axis_weight: float = _control(0.35, "Division axis weight", "Soft long-axis alignment; weak for nearly spherical mothers, never a hard axis rule.", 0.0, 10.0)
    valley_weight: float = _control(0.45, "Image valley weight", "Only used if a provider supplies a measured daughter-pair valley score in [0, 1].", 0.0, 10.0)
    division_penalty: float = _control(0.3, "Division prior cost", "A division must improve on continuation plus an unmatched observation.", 0.0, 10.0)
    unmatched_cost: float = _control(1.4, "Unmatched cell cost", "Birth or disappearance cost; unknown objects remain unmatched rather than forced into a lineage.", 0.01, 20.0)
    ambiguity_margin: float = _control(0.2, "Minimum assignment margin", "If forbidding a link gives a near-equal global transition solution, leave the link unresolved.", 0.0, 10.0)
    estimate_drift: bool = _control(True, "Estimate common frame drift", "Robust translation only with enough mutually consistent observations; no scaling or deformation.")
    drift_min_cells: int = _control(3, "Minimum drift support", "Minimum consensus matches before applying a common translation.", 3, 100)
    max_drift_radii: float = _control(3.0, "Maximum drift (cell radii)", "Bound on estimated whole-frame translation in median physical cell radii.", 0.0, 20.0)
    drift_consensus_radii: float = _control(0.4, "Drift consensus tolerance (radii)", "Maximum residual from a common translation, in median physical cell radii.", 0.01, 5.0)
    drift_support_fraction: float = _control(0.5, "Minimum drift support fraction", "Fraction of the smaller frame needed to agree on a common translation; the minimum cell count also applies.", 0.01, 1.0)
    max_drift_hypotheses: int = _control(256, "Maximum drift hypotheses", "Bounded deterministic translation samples; increase for a crowded or irregular scene.", 1, 4096)
    max_candidates_per_cell: int = _control(8, "Candidates per mother", "Nearest feasible children considered for daughter pairs; all feasible continuations remain available.", 2, 30)
    solver_time_limit: float = _control(10.0, "Solver limit per assignment (seconds)", "Abort rather than present an unverified non-optimal assignment after this limit.", 0.1, 120.0)


@dataclass(frozen=True)
class LineageEvent:
    frame_from: int
    frame_to: int
    kind: str
    parent: str = ""
    children: tuple[str, ...] = ()
    score: float = 0.0
    margin: float | None = None
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    review_required: bool = True
    parent_index: int | None = None
    child_indices: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LineageProposal:
    cells_by_frame: dict[int, list[Any]]
    events: tuple[LineageEvent, ...]
    summary: dict[str, Any]
    options: LineageOptions
    anchor_frame: int


class LineageCancelled(RuntimeError):
    """No caller-owned cells or files were changed."""


@dataclass(frozen=True)
class _Geometry:
    center: np.ndarray
    covariance: np.ndarray
    radii: np.ndarray
    major_axis: np.ndarray
    volume: float


@dataclass(frozen=True)
class _Candidate:
    mother: int
    children: tuple[int, ...]
    cost: float
    evidence: dict[str, Any]


def _node(cell) -> str:
    return str(getattr(cell, "source_node_id", "") or cell.name).strip()


def _eligible(cell) -> bool:
    category = str(getattr(cell, "object_category", "") or "").strip().casefold()
    return category not in {"unknown spheroid", "non-cell object", "debris", "imaging artifact"}


def _geometry(cell, scale_xyz: np.ndarray) -> _Geometry:
    center = np.asarray((cell.x, cell.y, cell.z), dtype=float) * scale_xyz
    raw_radii = np.asarray((cell.a, cell.b, cell.c), dtype=float)
    angles = tuple(float(getattr(cell, key, 0.0)) for key in ("theta_x", "theta_y", "theta_z"))
    if not (np.isfinite(center).all() and np.isfinite(raw_radii).all()
            and np.all(raw_radii > 0) and all(math.isfinite(v) for v in angles)):
        raise ValueError(f"Cell {_node(cell)!r} has invalid center, positive radii or rotation.")
    # Studio rotates physical local axes, not voxel-space axes followed by a Z stretch.
    rotation = rotation_matrix_from_euler(*angles)
    covariance = rotation @ np.diag((raw_radii * scale_xyz) ** 2) @ rotation.T
    values, vectors = np.linalg.eigh(covariance)
    radii = np.sqrt(np.maximum(values, 1e-20))
    return _Geometry(center, covariance, radii, vectors[:, -1], float(np.prod(radii)))


def _distance(delta, covariance) -> float:
    return math.sqrt(max(0.0, float(delta @ np.linalg.solve(covariance, delta))))


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():
        raise LineageCancelled("Lineage construction cancelled. Original cells and CSV files are unchanged.")


def _drift(previous, current, options) -> tuple[np.ndarray, int]:
    """Translation mode followed by one-to-one consensus, not image registration."""
    if (not options.estimate_drift or min(len(previous), len(current)) < options.drift_min_cells
            or not options.max_drift_radii):
        return np.zeros(3), 0
    p = np.asarray([g.center for g in previous])
    q = np.asarray([g.center for g in current])
    radius = float(np.median([np.cbrt(g.volume) for g in previous]))
    tolerance = max(radius * options.drift_consensus_radii, 1e-9)
    shifts = (q[None, :, :] - p[:, None, :]).reshape(-1, 3)
    shifts = shifts[np.linalg.norm(shifts, axis=1) <= options.max_drift_radii * radius]
    if not len(shifts):
        return np.zeros(3), 0
    # A fixed bounded sample avoids quadratic consensus work on large datasets.
    sample = shifts[np.linspace(0, len(shifts) - 1, min(options.max_drift_hypotheses, len(shifts)), dtype=int)]
    best = (0, float("inf"), np.zeros(3))
    hypotheses = []
    for shift in sample:
        distances = np.linalg.norm(q[None, :, :] - p[:, None, :] - shift, axis=2)
        rows, cols = linear_sum_assignment(distances)
        good = distances[rows, cols] <= tolerance
        support = int(np.count_nonzero(good))
        residual = float(distances[rows[good], cols[good]].sum())
        if support:
            refined = np.median(q[cols[good]] - p[rows[good]], axis=0)
            hypotheses.append((support, residual, refined))
        if support > best[0] or (support == best[0] and residual < best[1]):
            if support:
                best = (support, residual, refined)
    required = max(options.drift_min_cells, math.ceil(min(len(p), len(q)) * options.drift_support_fraction))
    if best[0] < required:
        return np.zeros(3), 0
    if any(support == best[0] and residual <= best[1] + tolerance * support * 0.1
           and np.linalg.norm(shift - best[2]) > tolerance
           for support, residual, shift in hypotheses):
        # Repeated arrangements may support several incompatible translations.
        # Do not turn an ambiguous registration into confident lineage links.
        return np.zeros(3), 0
    return np.asarray(best[2]), best[0]


def _candidates(previous, current, source_cells, target_cells, options, drift,
                frame_from, frame_to, image_evidence, cancelled):
    result: list[_Candidate] = []
    for i, mother in enumerate(previous):
        _check_cancel(cancelled)
        if not _eligible(source_cells[i]):
            continue
        nearby: list[tuple[float, int]] = []
        for j, child in enumerate(current):
            if not _eligible(target_cells[j]):
                continue
            delta = child.center - mother.center - drift
            distance = _distance(delta, (mother.covariance + child.covariance) / 2)
            if distance > options.max_displacement_radii:
                continue
            nearby.append((distance, j))
            volume_ratio = child.volume / mother.volume
            if not 1 / options.max_continuation_volume_ratio <= volume_ratio <= options.max_continuation_volume_ratio:
                continue
            shape_error = float(np.linalg.norm(np.log(child.radii / mother.radii))) / math.sqrt(3)
            cost = (options.movement_weight * distance
                    + options.volume_weight * abs(math.log(volume_ratio))
                    + options.shape_weight * shape_error)
            if cost < 2 * options.unmatched_cost:
                result.append(_Candidate(i, (j,), cost, {
                    "movement_radii": distance, "volume_ratio": volume_ratio,
                    "shape_log_error": shape_error, "image_valley": None}))
        pair_indices = [j for _, j in sorted(nearby)[:options.max_candidates_per_cell]]
        for j, k in itertools.combinations(pair_indices, 2):
            a, b = current[j], current[k]
            ratio_a, ratio_b = a.volume / mother.volume, b.volume / mother.volume
            volume_ratio = ratio_a + ratio_b
            if (not options.min_division_volume_ratio <= volume_ratio <= options.max_division_volume_ratio
                    or max(ratio_a, ratio_b) > options.max_daughter_volume_ratio):
                continue
            separation = b.center - a.center
            separation_length = float(np.linalg.norm(separation))
            separation_radii = separation_length / mother.radii[-1]
            if separation_radii > options.max_daughter_separation_radii or separation_length < 1e-10:
                continue
            center = (a.center * a.volume + b.center * b.volume) / (a.volume + b.volume)
            center_error = _distance(center - mother.center - drift, mother.covariance)
            if center_error > options.max_displacement_radii:
                continue
            alignment = abs(float(separation @ mother.major_axis)) / separation_length
            elongation = 1 - float(mother.radii[0] / mother.radii[-1])
            balance_error = abs(math.log(a.volume / b.volume))
            axis_error = (1 - alignment) * elongation
            cost = (options.division_penalty + options.movement_weight * center_error
                    + options.volume_weight * abs(math.log(volume_ratio))
                    + options.shape_weight * balance_error
                    + options.division_axis_weight * axis_error)
            evidence = {"movement_radii": center_error, "combined_volume_ratio": volume_ratio,
                        "daughter_volume_ratios": (ratio_a, ratio_b),
                        "daughter_separation_radii": separation_radii,
                        "mother_long_axis_alignment": alignment, "mother_elongation": elongation,
                        "daughter_balance_log_error": balance_error, "image_valley": None}
            if image_evidence is not None:
                measured = image_evidence(frame_from, frame_to, source_cells[i], target_cells[j], target_cells[k])
                if measured is not None:
                    measured = dict(measured) if isinstance(measured, Mapping) else {"valley_score": measured}
                    score = measured.get("valley_score") if measured.get("available", True) is not False else None
                    if score is not None:
                        score = float(score)
                        if not math.isfinite(score) or not 0 <= score <= 1:
                            raise ValueError("Image valley score must be finite and in [0, 1].")
                        cost += options.valley_weight * (1 - score)
                    evidence["image_valley"] = measured
            if cost < 3 * options.unmatched_cost:
                result.append(_Candidate(i, (j, k), cost, evidence))
    return result


def _assign(candidates, mother_count, child_count, options, cancelled):
    """Each source and target is covered exactly once, with no merges possible."""
    count = len(candidates)
    costs = np.asarray([c.cost for c in candidates] + [options.unmatched_cost] * (mother_count + child_count))
    if not len(costs):
        return [], {}, 0.0
    rows, cols = [], []
    for column, candidate in enumerate(candidates):
        rows.append(candidate.mother)
        cols.append(column)
        for child in candidate.children:
            rows.append(mother_count + child)
            cols.append(column)
    for row in range(mother_count + child_count):
        rows.append(row)
        cols.append(count + row)
    matrix = coo_matrix((np.ones(len(rows)), (rows, cols)),
                        shape=(mother_count + child_count, len(costs))).tocsc()
    constraint = LinearConstraint(matrix, np.ones(matrix.shape[0]), np.ones(matrix.shape[0]))
    def solve(forbidden=None):
        _check_cancel(cancelled)
        upper = np.ones(len(costs))
        if forbidden is not None:
            upper[forbidden] = 0
        solution = milp(costs, integrality=np.ones(len(costs)), bounds=Bounds(np.zeros(len(costs)), upper),
                        constraints=constraint, options={"time_limit": options.solver_time_limit, "mip_rel_gap": 0.0})
        _check_cancel(cancelled)
        if not solution.success:
            raise RuntimeError(f"Lineage assignment did not reach an optimal solution: {solution.message}")
        return solution
    solution = solve()
    selected = [index for index in range(count) if solution.x[index] > 0.5]
    # Exact transition-level alternatives: a margin is not a local nearest-neighbor gap.
    margins = {index: max(0.0, float(solve(index).fun - solution.fun)) for index in selected}
    return selected, margins, float(solution.fun)


def _color(root: str):
    hue = int.from_bytes(hashlib.sha256(root.encode("utf-8")).digest()[:4], "big") / 2**32
    return colorsys.hsv_to_rgb(hue, 0.78, 0.95)


def _valid_color(value):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(
        isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in value)


def _copy_identity(source, target, node, parent, roots, colors, founder_labels, options):
    source_node = _node(source)
    root = str(getattr(source, "lineage_root_id", "") or roots.get(source_node, source_node))
    target.name = target.source_node_id = node
    target.source_parent_id = parent
    target.lineage_root_id = root
    source_color = getattr(source, "lineage_color_rgb", None)
    target.lineage_color_rgb = copy.deepcopy(colors.get(root, source_color if _valid_color(source_color) else _color(root)))
    target.manual_lineage_linked = True
    if options.inherit_labels:
        source_labels = tuple(dict.fromkeys((*founder_labels.get(root, ()), *(
            label for label in parse_cell_labels(getattr(source, "cell_labels", ())) if label != PAIR_LABEL))))
        target.cell_labels = tuple(dict.fromkeys((*source_labels, *parse_cell_labels(getattr(target, "cell_labels", ())))))
    # Never copy label_pair_id, pair_id, pair_role, categories, completion, notes,
    # CSV provenance, geometry, object descriptions or target-specific labels.


def _validate_options(options):
    scale = np.asarray(options.scale_zyx, dtype=float)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Voxel spacing Z, Y, X must contain three finite positive values.")
    for name, definition in options.__dataclass_fields__.items():
        value = getattr(options, name)
        if name == "scale_zyx" or isinstance(value, bool):
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid lineage option: {name}.")
        minimum, maximum = definition.metadata.get("min"), definition.metadata.get("max")
        if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
            raise ValueError(f"Lineage option {name} is outside its allowed range.")
    for name in ("drift_min_cells", "max_drift_hypotheses", "max_candidates_per_cell"):
        if not isinstance(getattr(options, name), int):
            raise ValueError(f"Lineage option {name} must be an integer.")
    if options.min_division_volume_ratio > options.max_division_volume_ratio:
        raise ValueError("Minimum division volume ratio cannot exceed the maximum.")


def propose_lineage(cells_by_frame: dict[int, list[Any]], anchor_frame: int,
                    options: LineageOptions | None = None, *,
                    progress: Callable[[int, int, int, int, str], None] | None = None,
                    cancelled: Callable[[], bool] | None = None,
                    image_evidence: Callable[[int, int, Any, Any, Any], Mapping | float | None] | None = None,
                    ) -> LineageProposal:
    """Return a review proposal without changing input cells or writing any file.

    ``progress(from_frame, to_frame, completed, total, message)`` runs between
    transitions. Input frames must be contiguous. Every cell at/before anchor is
    deep-copied unchanged, including its labels and manually trusted links.
    Missing or uncertain objects get new roots, not forced nearest-neighbor links.
    Image callbacks must be read-only and return an optional measured valley_score.
    """
    started = time.monotonic()
    options = options or LineageOptions()
    _validate_options(options)
    _check_cancel(cancelled)
    frames = sorted(cells_by_frame)
    if not frames or any(not isinstance(frame, int) or isinstance(frame, bool) or frame < 0 for frame in frames):
        raise ValueError("Choose CSV cells with integer dataset frame numbers.")
    if anchor_frame not in cells_by_frame:
        raise ValueError("The trusted anchor frame must be among the selected CSV frames.")
    gaps = [(a, b) for a, b in zip(frames, frames[1:]) if b != a + 1]
    if gaps:
        raise ValueError("Selected frame numbers are not continuous; gaps: " + ", ".join(f"{a} -> {b}" for a, b in gaps))
    proposed = copy.deepcopy(cells_by_frame)
    seed = {frame: proposed[frame] for frame in frames if frame <= anchor_frame}
    validate_lineage(seed)
    scale_xyz = np.asarray(options.scale_zyx, dtype=float)[::-1]
    for frame in frames:
        for cell in proposed[frame]:
            _geometry(cell, scale_xyz)
    occupied = {_node(cell) for cells in seed.values() for cell in cells}
    parent_map = {_node(cell): str(getattr(cell, "source_parent_id", "") or "") for cells in seed.values() for cell in cells}
    roots: dict[str, str] = {}
    colors: dict[str, tuple[float, float, float]] = {}
    founder_labels: dict[str, tuple[str, ...]] = {}
    for cells in seed.values():
        for cell in cells:
            node = _node(cell)
            root = node
            while parent_map.get(root):
                root = parent_map[root]
            root = str(getattr(cell, "lineage_root_id", "") or root)
            roots[node] = root
            founder_labels.setdefault(root, tuple(label for label in parse_cell_labels(
                getattr(cell, "cell_labels", ())) if label != PAIR_LABEL))
            color = getattr(cell, "lineage_color_rgb", None)
            if _valid_color(color):
                colors.setdefault(root, tuple(color))
    events: list[LineageEvent] = []
    transitions = [(a, b) for a, b in zip(frames, frames[1:]) if b > anchor_frame]
    for step, (frame_from, frame_to) in enumerate(transitions, 1):
        _check_cancel(cancelled)
        if progress:
            progress(frame_from, frame_to, step - 1, len(transitions), f"Matching frame {frame_from} -> {frame_to}")
        sources, targets = proposed[frame_from], proposed[frame_to]
        previous = [_geometry(cell, scale_xyz) for cell in sources]
        current = [_geometry(cell, scale_xyz) for cell in targets]
        # Unknown objects do not vote on stage drift.
        drift, support = _drift([g for g, c in zip(previous, sources) if _eligible(c)],
                                [g for g, c in zip(current, targets) if _eligible(c)], options)
        candidates = _candidates(previous, current, sources, targets, options, drift,
                                 frame_from, frame_to, image_evidence, cancelled)
        selected, margins, objective = _assign(candidates, len(sources), len(targets), options, cancelled)
        linked_sources, linked_targets = set(), set()
        pending_events = []
        for candidate_index in selected:
            candidate = candidates[candidate_index]
            source = sources[candidate.mother]
            margin = margins[candidate_index]
            evidence = dict(candidate.evidence, drift_xyz=tuple(float(v) for v in drift),
                            drift_support=support, transition_objective=objective)
            if margin <= max(options.ambiguity_margin, 1e-9):
                competing = sorted((other for other in candidates if other is not candidate and (
                    other.mother == candidate.mother or set(other.children).intersection(candidate.children))),
                    key=lambda other: other.cost)
                evidence["alternatives"] = [{"parent_index": other.mother,
                    "child_indices": other.children, "cost": other.cost} for other in competing[:8]]
                pending_events.append(("ambiguous", candidate, margin, evidence,
                    "Near-equal alternative transition assignment; no lineage link was applied."))
                continue
            linked_sources.add(candidate.mother)
            linked_targets.update(candidate.children)
            parent_id = _node(source)
            if len(candidate.children) == 1:
                j = candidate.children[0]
                _copy_identity(source, targets[j], parent_id, str(getattr(source, "source_parent_id", "") or ""), roots, colors, founder_labels, options)
                reason = "One-to-one geometry continuation; inspect the proposal before accepting."
                kind = "continuation"
            else:
                ordered = sorted(candidate.children, key=lambda j: tuple(current[j].center))
                stem = parent_id
                serial = 1
                while stem + "0" in occupied or stem + "1" in occupied:
                    serial += 1
                    stem = f"{parent_id}__division{serial}_"
                for suffix, j in enumerate(ordered):
                    identity = stem + str(suffix)
                    occupied.add(identity)
                    _copy_identity(source, targets[j], identity, parent_id, roots, colors, founder_labels, options)
                kind = "division"
                measured_valley = evidence["image_valley"]
                has_measurement = (isinstance(measured_valley, Mapping)
                    and measured_valley.get("available", True) is not False
                    and measured_valley.get("valley_score") is not None)
                reason = ("Two smaller daughters jointly replace the mother; human review required. "
                          + ("Measured image evidence supplied." if has_measurement
                             else "No TIFF valley evidence was supplied; CSV shape alone cannot prove division."))
            pending_events.append((kind, candidate, margin, evidence, reason))
        for j, cell in enumerate(targets):
            if j in linked_targets:
                continue
            identity = f"auto_f{frame_to}_cell{j + 1}_1"
            serial = 1
            while identity in occupied:
                serial += 1
                identity = f"auto_f{frame_to}_cell{j + 1}_{serial}_1"
            occupied.add(identity)
            cell.name = cell.source_node_id = identity
            cell.source_parent_id = ""
            cell.lineage_root_id = identity
            cell.lineage_color_rgb = _color(identity)
            cell.manual_lineage_linked = False
            roots[identity] = identity
            founder_labels[identity] = tuple(label for label in parse_cell_labels(
                getattr(cell, "cell_labels", ())) if label != PAIR_LABEL)
            events.append(LineageEvent(frame_from, frame_to, "birth", children=(identity,),
                score=options.unmatched_cost, reason="Unresolved appearance or unlinked uncertain observation; inspect for missed lineage.",
                evidence={"eligible_cell": _eligible(cell)}, child_indices=(j,)))
        for i, source in enumerate(sources):
            if i not in linked_sources:
                events.append(LineageEvent(frame_from, frame_to, "death", parent=_node(source),
                    score=options.unmatched_cost, reason="Unresolved disappearance, exit, missed observation or uncertain link; not asserted biological death.",
                    evidence={"eligible_cell": _eligible(source)}, parent_index=i))
        for kind, candidate, margin, evidence, reason in pending_events:
            events.append(LineageEvent(frame_from, frame_to, kind, _node(sources[candidate.mother]),
                tuple(_node(targets[j]) for j in candidate.children), candidate.cost, margin,
                reason, evidence, True, candidate.mother, candidate.children))
        if progress:
            linked = len(linked_sources)
            progress(frame_from, frame_to, step, len(transitions),
                     f"Frame {frame_to}: {linked} linked mothers, {len(targets) - len(linked_targets)} unresolved observations")
    _check_cancel(cancelled)
    validate_lineage(proposed)
    counts = {kind: sum(event.kind == kind for event in events)
              for kind in ("continuation", "division", "ambiguous", "birth", "death")}
    summary = {**counts, "transitions": len(transitions), "frames": len(frames),
               "elapsed_seconds": time.monotonic() - started,
               "review_required": True, "algorithm": "adjacent transition integer assignment; geometry, optional measured image evidence",
               "score_interpretation": "Scores are assignment costs (lower is better), not calibrated biological probabilities. Margin is the extra transition cost when the chosen link is forbidden.",
               "training": "No model was trained. Trusted seed links are preserved, not used as hidden GT during inference."}
    metadata = getattr(image_evidence, "metadata", None)
    if callable(metadata):
        summary["image_evidence"] = copy.deepcopy(metadata())
    return LineageProposal(proposed, tuple(events), summary, options, anchor_frame)
