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
import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .initial_state_tool import ManualCell


@dataclass(frozen=True)
class LineageEditResult:
    changed: bool
    changed_cells: tuple[tuple[int, int], ...] = ()
    mother_id: str = ""
    child_ids: tuple[str, ...] = ()
    message: str = ""


_FIELDS = (
    "name", "source_node_id", "source_parent_id", "lineage_root_id",
    "lineage_color_rgb", "manual_lineage_linked",
)
_DETECTION_NAME = re.compile(r"(?:.*_cell_\d+|[MPC]\d{3,})", re.IGNORECASE)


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


def _parents(cells_by_frame: dict[int, list[ManualCell]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for _frame, _index, cell in _locations(cells_by_frame):
        node = _node(cell)
        parent = str(cell.source_parent_id or "").strip()
        if not parent or parent == node:
            continue
        if node in result and result[node] != parent:
            raise ValueError(f"Track {node!r} already has conflicting parent IDs.")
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
                setattr(target, field, getattr(candidate, field, False))
            changed.append((frame, index))
    return tuple(changed)


def _initialize(cells_by_frame: dict[int, list[ManualCell]]) -> None:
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
        serial = bool(_DETECTION_NAME.fullmatch(node))
        earlier_parent = any(value < frame for value in occurrences.get(parent, ()))
        if serial and not linked and not earlier_parent:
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
        if cell.source_parent_id == node:
            cell.source_parent_id = ""
        cell.manual_lineage_linked = linked

    parents = _parents(cells_by_frame)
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


def link_cells(
    cells_by_frame: dict[int, list[ManualCell]], mother_frame: int, mother_index: int,
    child_frame: int, child_indices: list[int],
) -> LineageEditResult:
    """Link one mother to one continuation or two daughters in the next frame.

    Existing different incoming/outgoing edges and ID collisions are errors, not
    implicit replacements. The same complete selection is idempotent (including
    reversed daughter click order). Later descendants are rebased as one atomic
    operation, making it safe to establish a lineage in either temporal order.
    """
    if child_frame != mother_frame + 1:
        raise ValueError("Choose a mother and one or two cells in the immediately following dataset frame.")
    if len(child_indices) not in (1, 2) or len(set(child_indices)) != len(child_indices):
        raise ValueError("Select one continuation or two different daughter cells.")
    if mother_frame not in cells_by_frame or child_frame not in cells_by_frame:
        raise ValueError("Both selected frames must contain imported cells.")
    if not 0 <= mother_index < len(cells_by_frame[mother_frame]):
        raise ValueError("The selected mother no longer exists.")
    indices = sorted(child_indices)
    if any(not 0 <= index < len(cells_by_frame[child_frame]) for index in indices):
        raise ValueError("A selected daughter no longer exists.")

    proposed = copy.deepcopy(cells_by_frame)
    _initialize(proposed)
    mother = proposed[mother_frame][mother_index]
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
        raise ValueError(f"Mother {mother_id!r} already has different linked cells in the next frame. Undo that link first.")
    existing_ids = tuple(_node(child) for child in children)
    exact = (set(existing_ids) == set(target_ids)
             and all(str(child.source_parent_id or "") == target_parent for child in children))
    if outgoing and not exact:
        raise ValueError(f"Mother {mother_id!r} already has a different continuation or division. Undo that link first.")
    if exact:
        mother.manual_lineage_linked = True
        for child in children:
            child.manual_lineage_linked = True
        changed = _commit(cells_by_frame, proposed)
        return LineageEditResult(bool(changed), changed, mother_id, target_ids, "These cells are already linked.")

    earlier_nodes = {
        _node(cell) for frame, _index, cell in _locations(proposed) if frame < child_frame
    }
    for child in children:
        old_id = _node(child)
        old_parent = str(child.source_parent_id or "")
        if old_id in earlier_nodes or old_parent:
            raise ValueError(f"Cell {old_id!r} already belongs to another incoming lineage. Undo that link first.")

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
    for frame, _index, cell in _locations(proposed):
        old_id = _node(cell)
        if old_id not in mapping:
            if old_id in mapping.values() and (old_id != mother_id or frame >= child_frame):
                raise ValueError(f"Lineage ID {old_id!r} is already used by another cell. No cells were changed.")
            continue
        if frame < child_frame:
            raise ValueError(f"Descendant {old_id!r} occurs before the selected daughters; resolve this inconsistent lineage first.")
        affected.append(cell)
        old_parent = str(cell.source_parent_id or "")
        cell.source_node_id = mapping[old_id]
        cell.name = cell.source_node_id
        cell.source_parent_id = target_parent if old_id in root_old_ids else mapping.get(old_parent, old_parent)
        cell.lineage_root_id = mother.lineage_root_id
        cell.lineage_color_rgb = mother.lineage_color_rgb
        cell.manual_lineage_linked = True
    mother.manual_lineage_linked = True
    _check_nodes(proposed)
    _parents(proposed)
    changed = _commit(cells_by_frame, proposed)
    action = "Division" if len(children) == 2 else "Continuation"
    message = f"{action}: {mother_id} → {', '.join(target_ids)}; {len(affected)} observation(s) updated."
    return LineageEditResult(bool(changed), changed, mother_id, target_ids, message)
