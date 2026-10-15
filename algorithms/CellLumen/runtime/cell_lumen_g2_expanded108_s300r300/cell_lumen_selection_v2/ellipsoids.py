"""Fit brightness-supported ellipsoids without changing selected instances.

The caller supplies inherited shape settings and a raw ZYX volume. The existing
shape fitter is shared explicitly; this module reads no files or annotations.
"""
import numpy as np
from scipy.spatial import cKDTree
from cell_lumen_selection_v2.shape_fit import geometry, fit_group, SHAPE_FIELDS


def fit_selected(volume, baseline, selected, config):
    if not baseline or not selected:
        raise ValueError('Ellipsoid fitting requires baseline and selected nuclei')
    scale = float(config['z_scale'])
    if not np.isfinite(scale) or scale <= 0 or np.ndim(volume) != 3:
        raise ValueError('Invalid volume or physical Z scale')
    step = np.array([1., 1., scale])
    tree = cKDTree([geometry(row, scale)[0] for row in baseline])
    sources = [dict(row) for row in baseline]
    final, groups = [], []
    for index, selected_row in enumerate(selected, 1):
        center = np.array([float(selected_row[k]) for k in ('x', 'y', 'z')])
        if not np.isfinite(center).all():
            raise ValueError('Nonfinite selected center')
        nearest = int(tree.query(center * step)[1])
        row = dict(baseline[nearest])
        row.update({k: selected_row[k] for k in ('name', 'x', 'y', 'z')})
        final.append(row)
        original = list(selected_row['original_rows'])
        if any(i < 1 or i > len(baseline) for i in original):
            raise ValueError('Invalid original row for shape fitting')
        if not original:
            sources.append(dict(row))
            original = [len(sources)]
        groups.append(dict(group_index=index-1, original_rows=original,
                           final_row_1based=index))
    seeds = [dict(center=(np.array([float(row[k]) for k in ('x', 'y', 'z')])*step).tolist(),
                  final_row_1based=i, source_id=i)
             for i, row in enumerate(final, 1)]
    result, audit = [], []
    for row, group in zip(final, groups):
        updated, log = fit_group(volume, sources, final, group, seeds, config)
        if set(updated) != set(row) or any(updated[k] != row[k] for k in row if k not in SHAPE_FIELDS):
            raise ValueError('Shape fitting changed instance identity or center')
        geometry(updated, scale)
        # Studio interprets generic ellipsoid CSV Z as physical unless explicit.
        updated['z_raw'] = updated['z']
        result.append(updated)
        audit.append(log)
    return result, audit
