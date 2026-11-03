"""Compact display numbers derived from recorded identity, never from geometry.

Scientific node IDs and CSV contents stay untouched. A continued track keeps its
number; a daughter gets the next free number and names its immediate parent.
Thus ``8\u21902`` remains short even when a lineage has many generations.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping, Sequence


_DETECTION_SERIAL = re.compile(r"(?:.*_cell_\d+|[MPC]\d{3,})", re.IGNORECASE)


def _raw_value(cell, aliases) -> str:
    raw = getattr(cell, "raw", None)
    if not isinstance(raw, Mapping):
        return ""
    normalized = {re.sub(r"[^a-z0-9]", "", str(key).lower()): value
                  for key, value in raw.items()}
    for alias in aliases:
        value = normalized.get(alias)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def node_id(cell) -> str:
    """Read explicit IDs; only tracker CellRecord names imply continuity.

    Unlinked ManualCell names such as M001 repeat between frames and therefore
    must not become a made-up track. The importer stores verified node IDs in
    source_node_id; CellRecord itself represents a tracker observation.
    """
    value = str(getattr(cell, "source_node_id", "") or "").strip()
    if value:
        # Older independent GT imports copied the detector's row name into
        # source_node_id. M001 in two files does not establish continuity.
        # A recorded parent or an accepted Link provides that missing evidence.
        if (_DETECTION_SERIAL.fullmatch(value)
                and not getattr(cell, "manual_lineage_linked", False)
                and not parent_id(cell)):
            return ""
        return value
    value = _raw_value(cell, ("sourcenodeid", "nodeid", "cellid", "trackid", "id"))
    if value:
        return value
    if hasattr(cell, "raw") and not hasattr(cell, "source_node_id"):
        return str(getattr(cell, "name", "") or "").strip()
    return ""


def parent_id(cell) -> str:
    value = str(getattr(cell, "source_parent_id", "") or "").strip()
    return value or _raw_value(cell, (
        "sourceparentid", "parentid", "parenttrackid", "trackparentid",
        "motherid", "parentname", "predecessor", "parent",
    ))


def root_id(cell) -> str:
    value = str(getattr(cell, "lineage_root_id", "") or "").strip()
    return value or _raw_value(cell, ("lineageroot", "lineagerootid", "rootid", "founderid"))


def has_explicit_identity(cell) -> bool:
    return bool(node_id(cell))


def _natural(value: str):
    return tuple((1, int(part)) if part.isdigit() else (0, part.casefold())
                 for part in re.split(r"(\d+)", value))


@dataclass(frozen=True)
class CellIdentity:
    number: int
    parent_number: int | None
    node_id: str
    root_id: str

    @property
    def label(self) -> str:
        return (str(self.number) if self.parent_number is None
                else f"{self.number}\u2190{self.parent_number}")

    @property
    def description(self) -> str:
        return (f"Cell {self.number}" if self.parent_number is None
                else f"Cell {self.number}; daughter of cell {self.parent_number}")


class CellIdentityIndex:
    """One index for a whole workspace, shared by all displayed frames.

    Rebuilding from the same sequence is deterministic, including row reorder.
    Use update() on the existing index when frames arrive or links are edited:
    numbers already allocated are never reused for another track. No data,
    family colors, or inferred scientific relationships are written back.
    """

    def __init__(self):
        self._numbers: dict[tuple, int] = {}
        self._identities: dict[tuple, CellIdentity] = {}
        self._objects: dict[tuple[int, int], tuple] = {}
        self._unique_objects: dict[int, tuple] = {}
        self._observations: dict[tuple[int, str], list[tuple]] = {}
        self._next_number = 0

    @classmethod
    def from_frames(cls, cells_by_frame: Mapping[int, Sequence], *, previous=None):
        index = previous if previous is not None else cls()
        index.update(cells_by_frame)
        return index

    def _allocate(self, key):
        if key not in self._numbers:
            self._numbers[key] = self._next_number
            self._next_number += 1
        return self._numbers[key]

    def update(self, cells_by_frame: Mapping[int, Sequence]) -> None:
        records = []
        self._objects = {}
        self._unique_objects = {}
        self._observations = {}
        # Duplicate IDs within one frame are invalid lineage, not two copies
        # of one cell. Keep them visibly distinct and show no unverified edge.
        duplicate_nodes = set()
        for frame, cells in sorted(cells_by_frame.items()):
            counts: dict[str, int] = {}
            for cell in cells:
                node = node_id(cell)
                if node:
                    counts[node] = counts.get(node, 0) + 1
            duplicate_nodes.update(node for node, count in counts.items() if count > 1)
            ordered = sorted(enumerate(cells), key=lambda pair: (
                _natural(node_id(pair[1]) or str(getattr(pair[1], "name", ""))), pair[0]))
            for ordinal, cell in ordered:
                node = node_id(cell)
                name = str(getattr(cell, "name", "") or "")
                key = ("track", node) if node and node not in duplicate_nodes else (
                    "observation", int(frame), name, ordinal)
                records.append((int(frame), ordinal, cell, key, node))

        # A duplicate found in a later frame invalidates an earlier shared key.
        records = [(frame, ordinal, cell,
                    ("observation", frame, str(getattr(cell, "name", "") or ""), ordinal)
                    if node in duplicate_nodes else key, node)
                   for frame, ordinal, cell, key, node in records]
        parents: dict[str, set[str]] = {}
        roots: dict[str, str] = {}
        for frame, ordinal, cell, key, node in records:
            if key[0] == "track":
                parents.setdefault(node, set()).add(parent_id(cell))
                if root_id(cell):
                    roots.setdefault(node, root_id(cell))
            self._objects[(frame, id(cell))] = key
            self._unique_objects[id(cell)] = key
            token = node or str(getattr(cell, "name", "") or "")
            self._observations.setdefault((frame, token), []).append(key)

        # Conflicting parents and cycles are not hidden by a plausible label.
        edges = {node: next(iter(values)) for node, values in parents.items()
                 if len(values) == 1 and next(iter(values))
                 and next(iter(values)) != node
                 and next(iter(values)) not in duplicate_nodes}
        bad = set()
        for node in edges:
            seen = set()
            current = node
            while current in edges:
                if current in seen:
                    bad.update(seen)
                    break
                seen.add(current)
                current = edges[current]
        edges = {node: parent for node, parent in edges.items() if node not in bad}

        def allocate_track(node):
            chain = []
            current = node
            while current in edges and ("track", current) not in self._numbers:
                chain.append(current)
                current = edges[current]
            self._allocate(("track", current))
            for child in reversed(chain):
                self._allocate(("track", child))

        for _frame, _ordinal, _cell, key, node in records:
            if key[0] == "track":
                allocate_track(node)
            else:
                self._allocate(key)
        self._identities = {}
        for _frame, _ordinal, cell, key, node in records:
            parent = edges.get(node, "") if key[0] == "track" else ""
            root = roots.get(node, "") or root_id(cell)
            if not root and key[0] == "track":
                root = node
                while root in edges:
                    root = edges[root]
            self._identities[key] = CellIdentity(
                self._numbers[key], self._numbers.get(("track", parent)) if parent else None,
                node, root,
            )

    def for_cell(self, cell, frame_index: int | None = None) -> CellIdentity | None:
        key = (self._objects.get((int(frame_index), id(cell))) if frame_index is not None
               else self._unique_objects.get(id(cell)))
        if key is None:
            node = node_id(cell)
            if ("track", node) in self._identities:
                key = ("track", node)
            elif frame_index is not None:
                keys = self._observations.get((int(frame_index), node or str(getattr(cell, "name", "") or "")), ())
                if len(keys) == 1:
                    key = keys[0]
        return self._identities.get(key)
