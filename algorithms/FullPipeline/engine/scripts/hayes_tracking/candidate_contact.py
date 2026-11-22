"""Separate native proposals where possible, retaining coincident alternatives for the tracker."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from hayes_tracking.ellipsoid_contact import _geometry
from hayes_tracking.final_contact import separate_final_ellipsoids


def separate_candidate_ellipsoids(cells):
    groups = defaultdict(list)
    for cell in cells:
        groups[tuple(cell['center_xyz'])].append(cell['cell_id'])
    deferred = [ids for ids in groups.values() if len(ids) > 1]
    if not deferred:
        separated, changes = separate_final_ellipsoids(cells)
        return separated, changes, deferred
    for cell in cells:
        _geometry(cell)
    # Each operation only contracts shapes. Processing later pairs cannot
    # reintroduce a solid intersection between two already separated centers.
    separated, changes = list(cells), []
    for i, j in combinations(range(len(cells)), 2):
        a, b = separated[i], separated[j]
        delta = np.abs(np.subtract(a['center_xyz'], b['center_xyz']))
        if not delta.any():
            continue
        if np.any(delta >= np.sqrt(np.diag(a['shape_matrix'])) + np.sqrt(np.diag(b['shape_matrix']))):
            continue
        (separated[i], separated[j]), local = separate_final_ellipsoids([a, b])
        changes.extend(local)
    return separated, changes, deferred
