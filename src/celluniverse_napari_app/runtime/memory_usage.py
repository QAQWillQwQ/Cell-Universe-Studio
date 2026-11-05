"""Live process memory and bounded, view-only attribution of known arrays.

The OS does not assign a process's RAM to application pages. Page values here
are allocation estimates for known NumPy buffers; native graphics and Python
objects remain unattributed. No array contents are read or copied.
"""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
from itertools import islice
import os
import sys

import numpy as np


@dataclass(frozen=True)
class ProcessMemory:
    bytes: int | None
    metric: str
    process_count: int = 1


@dataclass(frozen=True)
class PageMemory:
    pages: dict[str, int]
    shared_bytes: int
    known_bytes: int
    limited: bool = False


class _RusagePrefix(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_ubyte * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
            "pageins", "wired_size", "resident_size", "phys_footprint")]


def _darwin_footprint(pid: int) -> int | None:
    if sys.platform != "darwin":
        return None
    try:
        library = getattr(_darwin_footprint, "_library", None)
        if library is None:
            library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            library.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            library.proc_pid_rusage.restype = ctypes.c_int
            _darwin_footprint._library = library
        # rusage_info_v2 begins with this stable prefix. Reserve room for the
        # complete OS structure rather than letting native code overrun it.
        buffer = ctypes.create_string_buffer(4096)
        if library.proc_pid_rusage(pid, 2, ctypes.byref(buffer)) == 0:
            return int(_RusagePrefix.from_buffer(buffer).phys_footprint)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _darwin_process_ids(pid: int) -> list[int]:
    """Bounded child-job enumeration without requiring optional psutil."""
    if sys.platform != "darwin":
        return [pid]
    if getattr(_darwin_footprint, "_library", None) is None:
        _darwin_footprint(pid)
    library = getattr(_darwin_footprint, "_library", None)
    try:
        list_children = library.proc_listchildpids
        list_children.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        list_children.restype = ctypes.c_int
        result = [pid]
        seen = {pid}
        for parent in result:
            slots = (ctypes.c_int * 64)()
            length = list_children(parent, ctypes.byref(slots), ctypes.sizeof(slots))
            # Unlike proc_listpids, this convenience API returns a PID count.
            for child in slots[:max(0, min(64, length))]:
                if child > 0 and child not in seen:
                    result.append(child)
                    seen.add(child)
                    if len(result) >= 64:
                        return result
        return result
    except (AttributeError, OSError, TypeError):
        return [pid]


def process_memory() -> ProcessMemory:
    """Studio plus its live child jobs; physical footprint preferred on Mac."""
    pids = _darwin_process_ids(os.getpid())
    footprints = [_darwin_footprint(pid) for pid in pids]
    if footprints[0] is not None:
        # A short-lived child can exit between enumeration and its OS read.
        # Preserve the valid parent measurement and omit the vanished child.
        values = [value for value in footprints if value is not None]
        return ProcessMemory(sum(values), "Physical footprint", len(values))
    try:
        import psutil
        process = psutil.Process(os.getpid())
        try:
            children = process.children(recursive=True)
        except (psutil.Error, OSError):
            children = []
        processes = [process, *children[:64]]
        resident = 0
        live = 0
        for item in processes:
            try:
                resident += int(item.memory_info().rss)
                live += 1
            except (psutil.Error, OSError):
                continue
        if live:
            return ProcessMemory(resident, "Resident memory", live)
    except (ImportError, OSError, RuntimeError):
        pass
    footprint = _darwin_footprint(os.getpid())
    return ProcessMemory(footprint, "Physical footprint" if footprint is not None else "Unavailable")


def _storage(array):
    owner = array
    seen = set()
    while id(owner) not in seen:
        seen.add(id(owner))
        base = getattr(owner, "base", None)
        if base is None and isinstance(owner, memoryview):
            base = owner.obj
        if base is None:
            break
        owner = base
    size = getattr(owner, "nbytes", None)
    if size is None and isinstance(owner, (bytes, bytearray)):
        size = len(owner)
    return id(owner), max(0, int(size if size is not None else array.nbytes))


_FIELDS = (
    "volume", "_volume", "_sequence_volume", "_data", "_data_view",
    "_gallery_gt_points_tzyx", "_annotation_centers_zyx", "_annotation_labels",
    "_gallery_ring_cache_by_index", "_segmentation_gt_cache", "_cache",
    "_preview_cache", "napari_viewer", "viewer", "_synced_review_window",
    "panes", "editor", "_sequence_store", "layers", "_studio_contour_geometry",
)


def page_memory(pages, *, max_nodes=8192) -> PageMemory:
    """Deduplicate root allocations across pages and shared TIFF caches.

    Accept named objects or explicit lists/dicts of buffers from a provider.
    Inspect only known fields in model dictionaries, never arbitrary property
    getters, full object graphs, data values or lazy arrays.
    """
    pages = dict(pages)
    storage = {}
    limited = False
    # Charge every inspected reference, including duplicate references. This
    # bounds both traversal work and the combined pending/visited storage.
    # Counting only popped objects allows nested repeated lists to build a
    # quadratic queue before their duplicates are noticed.
    budget = max(0, int(max_nodes))
    for name, root in pages.items():
        pending = []
        scheduled = set()

        def enqueue(value, shared):
            nonlocal budget, limited
            if budget <= 0:
                limited = True
                return False
            budget -= 1
            key = (id(value), shared)
            if key not in scheduled:
                scheduled.add(key)
                pending.append((value, shared))
            return True

        def enqueue_children(children, count, shared):
            nonlocal limited
            limit = budget
            limited |= count > limit
            try:
                for child in islice(children, limit):
                    enqueue(child, shared)
            except RuntimeError:
                # A decoder worker can change a cache during this bounded
                # view-only scan. Do not wait for its lock or copy its data.
                limited = True

        enqueue(root, False)
        while pending:
            value, shared = pending.pop()
            if isinstance(value, np.ndarray):
                identity, size = _storage(value)
                entry = storage.setdefault(identity, [size, set(), False])
                entry[0] = max(entry[0], size)
                entry[1].add(str(name))
                entry[2] |= shared
                continue
            if isinstance(value, dict):
                enqueue_children(value.values(), len(value), shared)
            elif isinstance(value, (list, tuple)):
                enqueue_children(value, len(value), shared)
            else:
                values = getattr(value, "__dict__", {})
                for field in _FIELDS:
                    child = values.get(field)
                    if child is not None:
                        if not enqueue(child, shared or field == "_sequence_store"):
                            break
                # Napari's LayerList stores references in _list, not data.
                if type(value).__name__ == "LayerList":
                    enqueue_children(value, len(value), shared)
        if budget <= 0:
            limited |= name != next(reversed(pages))
            break
    assigned = {str(name): 0 for name in pages}
    shared_bytes = 0
    for size, owners, forced_shared in storage.values():
        if forced_shared or len(owners) > 1:
            shared_bytes += size
        else:
            assigned[next(iter(owners))] += size
    return PageMemory(assigned, shared_bytes, sum(entry[0] for entry in storage.values()), limited)


def format_memory(value: int | None) -> str:
    if value is None:
        return "—"
    if value >= 1024 ** 3:
        return f"{value / 1024 ** 3:.2f} GB"
    return f"{value / 1024 ** 2:.0f} MB"
