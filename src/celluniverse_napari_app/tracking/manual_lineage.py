"""Transactional, Qt-free lineage edits for independently imported GT frames.

The C++ tracker (Frame.cpp, buildDaughter) names the two daughters by appending
``0`` and ``1`` to their mother's name. A continued track keeps its name; its
parent field still refers to the division that originally created that track.
Frame keys here are dataset indices, not frame numbers parsed from file names.
"""

from __future__ import annotations

import colorsys
import copy
from dataclasses import dataclass
import json
import math
import re
import uuid
from typing import TYPE_CHECKING

from ..annotations.annotation_metadata import apply_cell_label

if TYPE_CHECKING:
    from ..editor.initial_state_tool import ManualCell


@dataclass(frozen=True)
class LineageEditResult:
    changed: bool
    changed_cells: tuple[tuple[int, int], ...] = ()
    mother_id: str = ""
    child_ids: tuple[str, ...] = ()
    message: str = ""


class LineageConflictError(ValueError):
    """An existing edge needs explicit replacement, not a blind second link."""


_FIELDS = (
    "name", "source_node_id", "source_parent_id", "lineage_root_id",
    "lineage_color_rgb", "manual_lineage_linked", "abnormal_observation_id", "abnormal_sources", "cell_labels",
)
_DETECTION_NAME = re.compile(r"(?:.*_cell_\d+|[MPC]\d{3,})", re.IGNORECASE)

# These are explicit annotations, not an automatic biological classification.
# Spheroid and tetraploid remain different labels; either can document an
# exceptional history which must survive saving and recovery unchanged.
_ABNORMAL_HISTORY_LABELS = {"abnormal spheroid", "abnormal spheriod", "abnormal tetraploid"}


def is_detection_serial(name: str) -> bool:
    """The last digit of an independent detection ID is not a division code."""
    return bool(_DETECTION_NAME.fullmatch(name))


def _has_abnormal_history_label(cell) -> bool:
    labels = getattr(cell, "cell_labels", ()) or ()
    if isinstance(labels, str):
        labels = (labels,)
    return any(" ".join(str(label).casefold().split()) in _ABNORMAL_HISTORY_LABELS
               for label in labels)


def explicitly_abnormal(cell) -> bool:
    return any(str(label).strip().casefold() in {"abnormal spheroid", "abnormal spheriod"}
               for label in getattr(cell, "cell_labels", ()))


def detach_unlabelled_abnormal_edges(cells_by_frame, *, targets=None):
    """Drop only incident exceptional edges. Keep stable observation IDs for partial imports."""
    selected = None if targets is None else {id(cell) for cell in targets}
    removed_sources = set()
    changed_frames = set()
    for frame, cells in cells_by_frame.items():
        for cell in cells:
            if (selected is not None and id(cell) not in selected) or explicitly_abnormal(cell):
                continue
            if cell.abnormal_observation_id:
                removed_sources.add((cell.frame, cell.abnormal_observation_id))
            if cell.abnormal_sources:
                cell.abnormal_sources = ()
                changed_frames.add(frame)
    if removed_sources:
        for frame, cells in cells_by_frame.items():
            for cell in cells:
                if cell.abnormal_sources:
                    remaining = tuple(source for source in cell.abnormal_sources
                                      if (cell.frame - 1, source) not in removed_sources)
                    if remaining != cell.abnormal_sources:
                        cell.abnormal_sources = remaining
                        changed_frames.add(frame)
    return changed_frames


def parse_abnormal_sources(value):
    if not value:
        return ()
    sources = json.loads(value) if isinstance(value, str) else value
    if not isinstance(sources, (list, tuple)) or not all(isinstance(s, str) and s for s in sources):
        raise ValueError("Invalid abnormal spheroid source list.")
    return tuple(dict.fromkeys(sources))


def _link_abnormal(cells_by_frame, before, sources, after, targets):
    # Prepare the two frames together. Only the picked observations inherit
    # the label, even when their track IDs also appear in later frames.
    proposed = {frame: list(cells_by_frame[frame]) for frame in (before, after)}
    observations = []
    for index in sources:
        cell = proposed[before][index] = copy.copy(cells_by_frame[before][index])
        if not getattr(cell, "abnormal_observation_id", ""):
            cell.abnormal_observation_id = uuid.uuid4().hex
        observations.append(cell.abnormal_observation_id)
    for index in targets:
        cell = proposed[after][index] = copy.copy(cells_by_frame[after][index])
        if not explicitly_abnormal(cell):
            apply_cell_label([cell], "Abnormal Spheroid")
        incoming = getattr(cell, "abnormal_sources", ())
        cell.abnormal_sources = tuple(dict.fromkeys((*incoming, *observations)))
    changed = _commit(cells_by_frame, proposed)
    return LineageEditResult(bool(changed), changed,
                             message=f"Abnormal spheroids: {len(sources)} sources → {len(targets)} results.")


def _node(cell: ManualCell) -> str:
    return str(cell.source_node_id or cell.name).strip()


def _locations(cells_by_frame: dict[int, list[ManualCell]]):
    for frame in sorted(cells_by_frame):
        for index, cell in enumerate(cells_by_frame[frame]):
            yield frame, index, cell


def _check_nodes(cells_by_frame: dict[int, list[ManualCell]]) -> None:
    for frame, cells in cells_by_frame.items():
        seen: set[str] = set()
        for cell in cells:
            node = _node(cell)
            if not node:
                raise ValueError(f"A cell in dataset frame {frame + 1} has no name or node ID.")
            if node in seen:
                raise ValueError(
                    f"Duplicate node ID {node!r} in dataset frame {frame + 1}; "
                    "give these cells different IDs before linking."
                )
            seen.add(node)


def _parents(cells_by_frame: dict[int, list[ManualCell]], *, allow_missing=False) -> dict[str, str]:
    result: dict[str, str] = {}
    first: dict[str, tuple[int, str]] = {}
    for frame, _index, cell in _locations(cells_by_frame):
        node = _node(cell)
        parent = str(cell.source_parent_id or "").strip()
        if allow_missing and not parent:
            continue
        number = getattr(cell, "frame", frame + 1)
        if parent == node:
            raise ValueError(f"Track {node!r} cannot be its own parent in frame {number}.")
        first_number, first_parent = first.setdefault(node, (number, parent))
        if first_parent != parent:
            raise ValueError(
                f"Track {node!r} has inconsistent parent IDs across frames. "
                f"Frame {first_number} records {repr(first_parent) if first_parent else 'no parent'}, "
                f"frame {number} records {repr(parent) if parent else 'no parent'}. "
                "Resolve its history before linking or saving."
            )
        if parent:
            result[node] = parent
    for node in result:
        visited: set[str] = set()
        current = node
        while current in result:
            if current in visited:
                raise ValueError(f"Existing lineage contains a cycle at {current!r}.")
            visited.add(current)
            current = result[current]
    return result


def _root(node: str, parents: dict[str, str]) -> str:
    while node in parents:
        node = parents[node]
    return node


def validate_lineage(cells_by_frame: dict[int, list[ManualCell]], *, nodes=None) -> None:
    """Validate complete track histories, not just the two displayed frames.

    Partial imports may legitimately reference a mother outside the loaded
    interval. Explicit nonbinary IDs are also valid; only newly assigned names
    use the C++ zero/one convention. A mother persisting after daughter birth
    requires an explicit abnormal annotation on that family in the conflicting
    interval. This preserves reviewed observations without rewriting identities.
    Structural corruption (duplicate IDs, cycles, inconsistent parents) is
    still rejected regardless of labels.
    """
    _check_nodes(cells_by_frame)
    parents = _parents(cells_by_frame)
    frames: dict[str, list[int]] = {}
    children: dict[str, set[str]] = {}
    abnormal_frames: dict[str, list[int]] = {}
    observations = {}
    incoming = []
    labelled_frames = {}
    loaded_numbers = set()
    for frame, _, cell in _locations(cells_by_frame):
        number = getattr(cell, "frame", frame + 1)
        loaded_numbers.add(number)
        observation = getattr(cell, "abnormal_observation_id", "")
        if observation:
            if observation in observations:
                raise ValueError(f"Duplicate abnormal observation ID in frame {number}.")
            observations[observation] = (number, cell)
        if getattr(cell, "abnormal_sources", ()):
            incoming.append((number, cell))
        if explicitly_abnormal(cell):
            labelled_frames.setdefault(_node(cell), set()).add(frame)
        node = _node(cell)
        frames.setdefault(node, []).append(frame)
        if _has_abnormal_history_label(cell):
            abnormal_frames.setdefault(node, []).append(frame)
    for number, cell in incoming:
        if not explicitly_abnormal(cell):
            raise ValueError(f"Frame {number}: detach the abnormal links to {cell.name} or restore its Abnormal Spheroid label.")
        for source in cell.abnormal_sources:
            previous = observations.get(source)
            if previous is None and number - 1 not in loaded_numbers:
                continue  # A partial CSV can start at the receiving observation.
            if previous is None or previous[0] != number - 1 or not explicitly_abnormal(previous[1]):
                raise ValueError(f"Frame {number}: {cell.name} needs a labelled abnormal source in frame {number - 1}.")
    for child, parent in parents.items():
        children.setdefault(parent, set()).add(child)
        if nodes is not None and child not in nodes and parent not in nodes:
            continue
        if parent in frames and min(frames[child]) <= max(frames[parent]):
            birth, last_parent = min(frames[child]), max(frames[parent])
            if not any(birth <= frame <= last_parent
                       for node in (parent, child)
                       for frame in abnormal_frames.get(node, ())):
                raise ValueError(
                    f"Track {parent!r} still exists at or after daughter {child!r} is born "
                    f"(daughter first frame {birth + 1}; mother last frame {last_parent + 1}). "
                    "Repair the lineage, or label the related observation Abnormal Spheroid "
                    "in this interval if this is an intentional abnormal history. No files were written."
                )
    for parent, daughters in children.items():
        if len(daughters) > 2 and (nodes is None or parent in nodes or daughters.intersection(nodes)):
            if all((birth := min(frames[d])) in labelled_frames.get(d, ())
                   and birth - 1 in labelled_frames.get(parent, ()) for d in daughters):
                continue
            raise ValueError(f"Track {parent!r} has more than two recorded daughters across the loaded sequence.")


def _commit(
    original: dict[int, list[ManualCell]], proposed: dict[int, list[ManualCell]],
) -> tuple[tuple[int, int], ...]:
    changed: list[tuple[int, int]] = []
    for frame, index, candidate in _locations(proposed):
        target = original[frame][index]
        if any(getattr(target, field, False if field == "manual_lineage_linked" else None)
               != getattr(candidate, field, False if field == "manual_lineage_linked" else None)
               for field in _FIELDS):
            for field in _FIELDS:
                if hasattr(candidate, field) or field == "manual_lineage_linked":
                    setattr(target, field, getattr(candidate, field, False))
            changed.append((frame, index))
    return tuple(changed)


def _initialize(cells_by_frame: dict[int, list[ManualCell]], *, allow_missing=False) -> None:
    _check_nodes(cells_by_frame)
    locations = list(_locations(cells_by_frame))
    occurrences: dict[str, list[int]] = {}
    for frame, _index, cell in locations:
        occurrences.setdefault(_node(cell), []).append(frame)
    occupied = set(occurrences)
    recorded_mothers = {
        str(cell.source_parent_id) for frame, _index, cell in locations
        if any(value < frame for value in occurrences.get(str(cell.source_parent_id), ()))
    }

    # Detection serials are not binary ancestry. In particular, the generic CSV
    # importer used to infer "..._cell_00" as parent of "..._cell_001".
    # Normalizing independent detections to a final "_1" also leaves a separate
    # namespace for binary suffixes, rather than colliding with serial 0010.
    for frame, _index, cell in locations:
        node = _node(cell)
        parent = str(cell.source_parent_id or "").strip()
        linked = bool(getattr(cell, "manual_lineage_linked", False))
        serial = is_detection_serial(node)
        # A recorded mother can be outside a partial import, even when her
        # ID happens to look like an old detector suffix guess.
        guess = (parent == node[:-1] and node[-1] in "01" and parent not in occupied
                 and not getattr(cell, "source_parent_recorded", False))
        if serial and not linked and (not parent or guess):
            cell.source_parent_id = ""
            cell.lineage_root_id = node
            if len(occurrences[node]) == 1 and node not in recorded_mothers:
                candidate = f"{node}_1"
                suffix = 2
                while candidate in occupied:
                    candidate = f"{node}_manual{suffix}_1"
                    suffix += 1
                occupied.add(candidate)
                cell.name = candidate
                node = candidate
                cell.lineage_root_id = node
        cell.source_node_id = node
        cell.manual_lineage_linked = linked

    parents = _parents(cells_by_frame, allow_missing=allow_missing)
    occurrences = {}
    cells_by_node: dict[str, list[ManualCell]] = {}
    for frame, _index, cell in locations:
        occurrences.setdefault(_node(cell), []).append(frame)
        cells_by_node.setdefault(_node(cell), []).append(cell)

    # A node explicitly continuing in several frames or an actual earlier
    # parent is already known lineage. Do not discard it or rename C++ tracks.
    for frame, _index, cell in locations:
        node = _node(cell)
        parent = str(cell.source_parent_id or "")
        if len(set(occurrences[node])) > 1:
            cell.manual_lineage_linked = True
        if parent:
            # A retained division parent may be outside the loaded frame range.
            # Serial-number guesses were removed above; real imported branches
            # should still be visibly marked as linked in a partial sequence.
            cell.manual_lineage_linked = True
        if parent and any(value < frame for value in occurrences.get(parent, ())):
            cell.manual_lineage_linked = True
            for parent_cell in cells_by_node[parent]:
                parent_cell.manual_lineage_linked = True

    explicit_roots = {
        _node(cell): str(cell.lineage_root_id).strip()
        for _frame, _index, cell in locations if cell.lineage_root_id
    }
    root_order: list[str] = []
    for _frame, _index, cell in locations:
        node = _node(cell)
        # Explicit founder IDs may refer to a founder outside imported frames.
        root = _root(node, parents)
        explicit = explicit_roots.get(root, "")
        if not explicit and root not in cells_by_node:
            explicit = str(cell.lineage_root_id or "").strip()
        if explicit:
            root = explicit
        cell.lineage_root_id = root
        if root not in root_order:
            root_order.append(root)
    known_colors: dict[str, tuple[float, float, float]] = {}
    for _frame, _index, cell in locations:
        value = cell.lineage_color_rgb
        if not cell.manual_lineage_linked or not isinstance(value, (list, tuple)) or len(value) != 3:
            continue
        try:
            color = tuple(float(channel) for channel in value)
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(channel) and 0 <= channel <= 1 for channel in color):
            known_colors.setdefault(cell.lineage_root_id, color)
    colors: dict[str, tuple[float, float, float]] = {}
    used_colors: set[tuple[int, int, int]] = set()
    for root in root_order:
        candidate = known_colors.get(root)
        if candidate is None:
            continue
        key = tuple(round(channel * 255) for channel in candidate)
        if key not in used_colors:
            colors[root] = candidate
            used_colors.add(key)
    for index, root in enumerate(root_order):
        if root in colors:
            continue
        candidate = None
        attempt = index
        while candidate is None or tuple(round(channel * 255) for channel in candidate) in used_colors:
            candidate = colorsys.hsv_to_rgb((0.08 + attempt * 0.61803398875) % 1.0, 0.82, 1.0)
            attempt += 1
        colors[root] = candidate
        used_colors.add(tuple(round(channel * 255) for channel in candidate))
    for _frame, _index, cell in locations:
        cell.lineage_color_rgb = colors[cell.lineage_root_id]


def initialize_roots(cells_by_frame: dict[int, list[ManualCell]]) -> LineageEditResult:
    """Give independent cells distinct founders/colors, preserving known tracks.

    The input cells are updated in place only after validation succeeds. Geometry,
    CSV row provenance, categories and all unrelated metadata are never modified.
    Repeating initialization is safe. Empty frame entries do not affect founders.
    """
    proposed = copy.deepcopy(cells_by_frame)
    _initialize(proposed)
    changed = _commit(cells_by_frame, proposed)
    return LineageEditResult(bool(changed), changed, message="Lineage families ready.")


def _subtree_suffixes(node: str, parents: dict[str, str]) -> dict[str, str]:
    """Recover binary branch paths, including explicit nonbinary imported IDs."""
    children: dict[str, list[str]] = {}
    for child, parent in parents.items():
        children.setdefault(parent, []).append(child)
    result = {node: ""}
    pending = [node]
    while pending:
        parent = pending.pop()
        descendants = sorted(children.get(parent, ()))
        if len(descendants) > 2:
            if all((birth := min(frames[d])) in labelled_frames.get(d, ())
                   and birth - 1 in labelled_frames.get(parent, ()) for d in daughters):
                continue
            raise ValueError(f"Track {parent!r} has more than two daughters; resolve it before linking.")
        used: set[str] = set()
        for child in descendants:
            if child in (parent + "0", parent + "1"):
                branch = child[-1]
                used.add(branch)
                result[child] = result[parent] + branch
        for child in descendants:
            if child not in result:
                branch = next(value for value in "01" if value not in used)
                used.add(branch)
                result[child] = result[parent] + branch
            pending.append(child)
    return result


def _restore_outside_edit(
    original: dict[int, list[ManualCell]], proposed: dict[int, list[ManualCell]],
    edited_locations: set[tuple[int, int]],
) -> None:
    """Keep initialization from becoming an edit to other observations."""
    for frame, index, _cell in _locations(proposed):
        if (frame, index) not in edited_locations:
            proposed[frame][index] = copy.deepcopy(original[frame][index])


def _inherit_founder_color(original, proposed, mother_frame, mother_index):
    """Use the earliest known ancestor's saved color, not a stale middle row.

    Initialization can assign distinct colors to unrelated families that share
    a color. Linking must not recolor a known family for that unrelated reason.
    For partial imports, use the oldest available ancestor in the parent chain.
    """
    mother = proposed[mother_frame][mother_index]
    parents = _parents(proposed)
    ancestors = [_node(mother)]
    while ancestors[-1] in parents:
        ancestors.append(parents[ancestors[-1]])
    for node in reversed(ancestors):
        for frame, index, candidate in _locations(proposed):
            if frame > mother_frame or _node(candidate) != node:
                continue
            value = original[frame][index].lineage_color_rgb
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                continue
            try:
                valid = all(math.isfinite(float(c)) and 0 <= float(c) <= 1 for c in value)
            except (TypeError, ValueError):
                valid = False
            if valid:
                mother.lineage_color_rgb = copy.deepcopy(value)
                return


def link_cells(
    cells_by_frame: dict[int, list[ManualCell]], mother_frame: int, mother_index: int | tuple[int, ...],
    child_frame: int, child_indices: list[int],
) -> LineageEditResult:
    """Link adjacent observations. Labelled spheroids allow arbitrary cardinality.

    Normal cells allow one mother to continue or divide into two daughters.

    Existing different incoming/outgoing edges and ID collisions are errors, not
    implicit replacements. The same complete selection is idempotent (including
    reversed daughter click order). Later descendants are rebased as one atomic
    operation, making it safe to establish a lineage in either temporal order.
    """
    if child_frame != mother_frame + 1:
        raise ValueError("Choose a mother and one or two cells in the immediately following dataset frame.")
    if mother_frame not in cells_by_frame or child_frame not in cells_by_frame:
        raise ValueError("Both selected frames must contain imported cells.")
    sources = [mother_index] if isinstance(mother_index, int) else list(mother_index)
    indices = sorted(child_indices)
    for frame, selected in ((mother_frame, sources), (child_frame, indices)):
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Select distinct observations in both frames.")
        if any(not 0 <= index < len(cells_by_frame[frame]) for index in selected):
            raise ValueError("A selected observation no longer exists.")
    abnormal = [explicitly_abnormal(cells_by_frame[mother_frame][i]) for i in sources]
    if all(abnormal):
        return _link_abnormal(cells_by_frame, mother_frame, sorted(sources), child_frame, indices)
    if any(abnormal) or any(explicitly_abnormal(cells_by_frame[child_frame][i]) for i in indices):
        raise ValueError("An abnormal link requires every source in the earlier frame to be labelled Abnormal Spheroid.")
    if len(sources) != 1 or len(indices) not in (1, 2):
        raise ValueError("Select one mother and one or two different daughter cells.")
    mother_index = sources[0]

    proposed = copy.deepcopy(cells_by_frame)
    _initialize(proposed)
    mother = proposed[mother_frame][mother_index]
    _inherit_founder_color(cells_by_frame, proposed, mother_frame, mother_index)
    children = [proposed[child_frame][index] for index in indices]
    mother_id = _node(mother)
    target_ids = ((mother_id,) if len(children) == 1 else (mother_id + "0", mother_id + "1"))
    target_parent = str(mother.source_parent_id or "") if len(children) == 1 else mother_id
    parents = _parents(proposed)

    outgoing = {
        index for index, cell in enumerate(proposed[child_frame])
        if _node(cell) == mother_id or str(cell.source_parent_id or "") == mother_id
    }
    if outgoing and outgoing != set(indices):
        raise LineageConflictError(f"Mother {mother_id!r} already has different linked cells in the next frame.")
    existing_ids = tuple(_node(child) for child in children)
    exact = (set(existing_ids) == set(target_ids)
             and all(str(child.source_parent_id or "") == target_parent for child in children))
    if outgoing and not exact:
        raise LineageConflictError(f"Mother {mother_id!r} already has a different continuation or division.")
    if exact:
        mother.manual_lineage_linked = True
        descendants = {node for target in target_ids for node in _subtree_suffixes(target, parents)}
        edited_locations = {(mother_frame, mother_index)}
        for frame, index, cell in _locations(proposed):
            if frame >= child_frame and _node(cell) in descendants:
                cell.manual_lineage_linked = True
                cell.lineage_root_id = mother.lineage_root_id
                cell.lineage_color_rgb = copy.deepcopy(mother.lineage_color_rgb)
                edited_locations.add((frame, index))
        _restore_outside_edit(cells_by_frame, proposed, edited_locations)
        validate_lineage(proposed, nodes={mother_id, *descendants})
        changed = _commit(cells_by_frame, proposed)
        message = (f"Connection retained; family metadata repaired in {len(changed)} observation(s)."
                   if changed else "These cells are already linked.")
        return LineageEditResult(bool(changed), changed, mother_id, target_ids, message)

    earlier_nodes = {
        _node(cell) for frame, _index, cell in _locations(proposed) if frame < child_frame
    }
    for child in children:
        old_id = _node(child)
        old_parent = str(child.source_parent_id or "")
        if old_id in earlier_nodes or old_parent:
            raise LineageConflictError(f"Cell {old_id!r} already belongs to another incoming lineage.")

    mapping: dict[str, str] = {}
    root_old_ids = set(existing_ids)
    for child, new_id in zip(children, target_ids):
        for old_id, suffix in _subtree_suffixes(_node(child), parents).items():
            if old_id in mapping:
                raise ValueError("The selected cells already belong to the same branch.")
            mapping[old_id] = new_id + suffix
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("This link would create duplicate lineage IDs.")

    affected: list[ManualCell] = []
    edited_locations = {(mother_frame, mother_index)}
    for frame, index, cell in _locations(proposed):
        old_id = _node(cell)
        if old_id not in mapping:
            if old_id in mapping.values() and (old_id != mother_id or frame >= child_frame):
                raise ValueError(f"Lineage ID {old_id!r} is already used by another cell. No cells were changed.")
            continue
        if frame < child_frame:
            raise ValueError(f"Descendant {old_id!r} occurs before the selected daughters; resolve this inconsistent lineage first.")
        affected.append(cell)
        edited_locations.add((frame, index))
        old_parent = str(cell.source_parent_id or "")
        cell.source_node_id = mapping[old_id]
        cell.name = cell.source_node_id
        cell.source_parent_id = target_parent if old_id in root_old_ids else mapping.get(old_parent, old_parent)
        cell.lineage_root_id = mother.lineage_root_id
        cell.lineage_color_rgb = mother.lineage_color_rgb
        cell.manual_lineage_linked = True
    mother.manual_lineage_linked = True
    _restore_outside_edit(cells_by_frame, proposed, edited_locations)
    validate_lineage(proposed, nodes={mother_id, *mapping.values()})
    changed = _commit(cells_by_frame, proposed)
    action = "Division" if len(children) == 2 else "Continuation"
    message = f"{action}: {mother_id} → {', '.join(target_ids)}; {len(affected)} observation(s) updated."
    return LineageEditResult(bool(changed), changed, mother_id, target_ids, message)


def replace_link_cells(cells_by_frame, mother_frame, mother_index, child_frame, child_indices):
    """Explicit replacement as one transaction, preserving downstream structure.

    Detach conflicting next-frame observations only on a private copy, then
    reconnect the selected branches. Former children not selected become
    independent branches. Any validation failure leaves the original untouched.
    """
    proposed = copy.deepcopy(cells_by_frame)
    try:
        result = link_cells(proposed, mother_frame, mother_index, child_frame, child_indices)
    except LineageConflictError:
        mother_id = _node(proposed[mother_frame][mother_index])
        outgoing = {index for index, cell in enumerate(proposed[child_frame])
                    if _node(cell) == mother_id or str(cell.source_parent_id or "") == mother_id}
        for index in sorted(outgoing | set(child_indices)):
            detach_branch(proposed, child_frame, index)
        result = link_cells(proposed, mother_frame, mother_index, child_frame, child_indices)
    validate_lineage(proposed)
    changed = _commit(cells_by_frame, proposed)
    return LineageEditResult(bool(changed), changed, result.mother_id, result.child_ids,
                             "Replaced selected lineage connection. " + result.message)


def detach_branch(cells_by_frame, frame: int, index: int) -> LineageEditResult:
    """Explicitly detach a track from this observation onward, never earlier.

    A private temporary namespace keeps old C++ branches unambiguous until the
    user reconnects them. Descendants remain attached to this detached track.
    """
    if frame not in cells_by_frame or not 0 <= index < len(cells_by_frame[frame]):
        raise ValueError("Select the cell whose incoming lineage needs repair.")
    target = cells_by_frame[frame][index]
    if getattr(target, "abnormal_sources", ()):
        target.abnormal_sources = ()
        return LineageEditResult(True, ((frame, index),), message="Detached incoming abnormal spheroid links.")
    proposed = copy.deepcopy(cells_by_frame)
    # Detaching the inconsistent suffix can itself resolve a missing parent.
    # The finished edit still has to pass full history validation below.
    _initialize(proposed, allow_missing=True)
    old = _node(proposed[frame][index])
    suffixes = _subtree_suffixes(old, _parents(proposed, allow_missing=True))
    occupied = {_node(cell) for _, _, cell in _locations(proposed)}
    serial = 1
    while True:
        new = f"Detached_f{frame + 1}_{serial}_1"
        mapping = {node: new + suffix for node, suffix in suffixes.items()}
        if not occupied.intersection(mapping.values()):
            break
        serial += 1
    used_colors = {tuple(round(v * 255) for v in cell.lineage_color_rgb)
                   for _, _, cell in _locations(proposed)}
    color_index = len(occupied)
    while True:
        color = colorsys.hsv_to_rgb((0.08 + color_index * 0.61803398875) % 1.0, 0.82, 1.0)
        if tuple(round(v * 255) for v in color) not in used_colors:
            break
        color_index += 1
    for current, cell_index, cell in _locations(proposed):
        node = _node(cell)
        if current < frame or node not in mapping:
            # Initialization is for validation, not permission to modify the
            # metadata or colors of earlier/unrelated observations.
            proposed[current][cell_index] = copy.deepcopy(cells_by_frame[current][cell_index])
            continue
        cell.name = cell.source_node_id = mapping[node]
        cell.source_parent_id = "" if node == old else mapping.get(cell.source_parent_id, cell.source_parent_id)
        cell.lineage_root_id = new
        cell.lineage_color_rgb = color
        cell.manual_lineage_linked = False if node == old else True
    validate_lineage(proposed, nodes={old, *mapping.values()})
    changed = _commit(cells_by_frame, proposed)
    return LineageEditResult(bool(changed), changed, old, (new,),
                             f"Detached {old} from this frame onward. Earlier observations and descendant structure are kept.")


def move_division_earlier(cells_by_frame, merged_frame: int, merged_index: int,
                          next_frame: int, child_indices: list[int]) -> LineageEditResult:
    """Repair a one-frame-late split using the two already known daughters.

    Only the merged observation is replaced. No artificial cells are propagated
    through later frames, and existing daughter IDs/subtrees never get rebased.
    Geometry is an editable estimate from the following frame, not a detection.
    """
    if next_frame != merged_frame + 1 or merged_frame - 1 not in cells_by_frame:
        raise ValueError("This repair needs annotated preceding, merged and immediately following TIFF frames.")
    if (merged_frame not in cells_by_frame or next_frame not in cells_by_frame
            or not 0 <= merged_index < len(cells_by_frame[merged_frame])
            or len(child_indices) != 2 or len(set(child_indices)) != 2
            or any(not 0 <= i < len(cells_by_frame[next_frame]) for i in child_indices)):
        raise ValueError("Select the merged cell and its two daughters in the next frame.")
    proposed = copy.deepcopy(cells_by_frame)
    _initialize(proposed)
    merged = proposed[merged_frame][merged_index]
    parent_id = _node(merged)
    previous = [c for c in proposed[merged_frame - 1] if _node(c) == parent_id]
    daughters = [proposed[next_frame][i] for i in child_indices]
    if len(previous) != 1:
        raise ValueError("The merged cell must continue a unique mother in the preceding frame.")
    if (len({_node(c) for c in daughters}) != 2
            or any(str(c.source_parent_id or "") != parent_id for c in daughters)):
        raise ValueError("The two selected next-frame cells must already be recorded as daughters of the merged track.")
    if any(_node(c) == parent_id for c in proposed[next_frame]):
        raise ValueError("The parent also persists in the next frame. Resolve that conflicting observation first.")
    daughter_ids = {_node(c) for c in daughters}
    if any(_node(c) in daughter_ids for f, _, c in _locations(proposed) if f <= merged_frame):
        raise ValueError("A selected daughter already exists at or before the merged frame; no cells were changed.")
    daughters.sort(key=_node)
    center = {axis: sum(getattr(c, axis) for c in daughters) / 2 for axis in ("x", "y", "z")}
    replacements = []
    for branch, daughter in enumerate(daughters):
        cell = copy.deepcopy(daughter)
        cell.frame = merged.frame
        for axis in ("x", "y", "z"):
            setattr(cell, axis, getattr(merged, axis) + 0.5 * (getattr(daughter, axis) - center[axis]))
        cell.source_csv_row = merged.source_csv_row if branch == 0 else -1
        cell.source_template_csv_row = (merged.source_csv_row if merged.source_csv_row >= 0
                                        else getattr(merged, "source_template_csv_row", -1))
        cell.notes = "Estimated earlier daughter; verify geometry manually. " + str(getattr(merged, "notes", ""))
        cell.manual_lineage_linked = True
        replacements.append(cell)
    proposed[merged_frame][merged_index] = replacements[0]
    proposed[merged_frame].append(replacements[1])
    validate_lineage(proposed, nodes={parent_id, *daughter_ids})
    # No other observation needs mutation: existing identities and calibration
    # stay authoritative. Preserve the old object's identity for editor views.
    target = cells_by_frame[merged_frame][merged_index]
    target.__dict__.update(copy.deepcopy(replacements[0].__dict__))
    cells_by_frame[merged_frame].append(replacements[1])
    changed = ((merged_frame, merged_index), (merged_frame, len(cells_by_frame[merged_frame]) - 1))
    return LineageEditResult(True, changed, parent_id, tuple(_node(c) for c in replacements),
                             "Division moved one frame earlier. Two estimated ellipsoids need manual geometry review; later branches are unchanged.")
