"""Separate final ellipsoid interiors while retaining their centers and identities.

For an intersecting pair take the Perram-Wertheim contact normal and reduce
the support radii in that direction by the same relative factor. In each
ellipsoid's unit-ball coordinates only one direction is contracted. The new
solid is contained in its old solid, so repairing another pair cannot reopen
an earlier intersection. This geometric projection is independent of GT and
pixel values; it cannot decide whether two proposed identities should merge.
"""
from itertools import combinations

import numpy as np

from .ellipsoid_contact import _geometry, ellipsoid_contact


def _possible_pair(left, right):
    centers = np.subtract(right['center_xyz'], left['center_xyz'])
    extents = np.sqrt(np.diag(left['shape_matrix'])) + np.sqrt(np.diag(right['shape_matrix']))
    return np.all(np.abs(centers) < extents)


def _contract(body, normal, factor):
    matrix = np.asarray(body['shape_matrix'])
    chol = np.linalg.cholesky(matrix)
    direction = chol.T @ normal
    direction /= np.linalg.norm(direction)
    contracted = chol @ (np.eye(3) + (factor - 1.) * np.outer(direction, direction))
    tensor = contracted @ contracted.T
    # Reject degenerate numerical results rather than exporting a zero-volume cell.
    np.linalg.cholesky(tensor)
    return dict(body, shape_matrix=tensor.tolist())


def separate_final_ellipsoids(cells):
    """Return (cells, changed pairs). Preserve input order and do not mutate inputs.

    Geometrically coincident centers cannot be separated with positive volume
    without changing positions. The upstream body assignment must resolve them.
    """
    result = list(cells)
    for body in result:
        _geometry(body)
    conflicts = []
    for i, j in combinations(range(len(result)), 2):
        a, b = result[i], result[j]
        if not _possible_pair(a, b):
            continue
        contact = ellipsoid_contact(a, b)
        if contact['normal_xyz'] is None:
            raise ValueError(f"Coincident final centers: {a['cell_id']} and {b['cell_id']}")
        if contact['relation'] != 'separated' and contact['projection_gap'] < 0.:
            ids = tuple(sorted((a['cell_id'], b['cell_id'])))
            conflicts.append((contact['contact_value'], ids, i, j))

    changes = []
    for _, ids, i, j in sorted(conflicts):
        a, b = result[i], result[j]
        contact = ellipsoid_contact(a, b)
        if contact['relation'] == 'separated' or contact['projection_gap'] >= 0:
            continue
        normal = np.asarray(contact['normal_xyz'])
        distance = normal @ np.subtract(b['center_xyz'], a['center_xyz'])
        radii = sum(np.sqrt(normal @ body['shape_matrix'] @ normal) for body in (a, b))
        # A relative roundoff margin for the two computed plane supports.
        factor = distance / radii * (1. - 256 * np.finfo(float).eps)
        if not 0 < factor < 1:
            raise ArithmeticError(f'Invalid contact projection for {ids}: {factor}')
        result[i], result[j] = _contract(a, normal, factor), _contract(b, normal, factor)
        changes.append(dict(cells=ids, contact_before=contact['contact_value'],
                            support_scale=float(factor)))

    for i, j in combinations(range(len(result)), 2):
        if _possible_pair(result[i], result[j]):
            contact = ellipsoid_contact(result[i], result[j])
            if contact['relation'] == 'intersecting':
                raise ArithmeticError(f"Unresolved solid overlap: {result[i]['cell_id']}, {result[j]['cell_id']}")
    return result, changes
