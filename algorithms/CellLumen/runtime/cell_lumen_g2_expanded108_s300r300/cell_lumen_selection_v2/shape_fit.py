"""Fallback-only shape repair preserving the existing successful fits exactly.

Pure numerical adapter: volume, baseline rows, selected rows, group membership,
and neighboring seeds are supplied by the caller. No files or GT are read.
"""
import math
import numpy as np
from cell_lumen_neural_stage.shape_fit import (
    fit_group as fit_legacy_group, geometry, SHAPE_FIELDS,
)
from cell_lumen_selection_v2.adaptive_shape_support import fit_expanded_support


def image_bounded_retries(volume_shape, baseline, group, config):
    """Bound aperture attempts by the farthest image corner, not a cell size."""
    if len(volume_shape) != 3 or min(volume_shape) <= 0:
        raise ValueError('Invalid volume shape')
    z_scale = float(config['z_scale'])
    start = float(config['mask_scale'])
    expansion = float(config['expansion'])
    if not np.isfinite([z_scale, start, expansion]).all() or z_scale <= 0 or start <= 0 or expansion <= 1:
        raise ValueError('Invalid physical scale or aperture expansion')
    corners = np.array([[x, y, z]
        for x in (0, volume_shape[2] - 1)
        for y in (0, volume_shape[1] - 1)
        for z in (0, (volume_shape[0] - 1) * z_scale)], float)
    extents = []
    for source_index in group['original_rows']:
        center, radii, basis = geometry(baseline[source_index - 1], z_scale)
        extents.append(float(np.max(np.linalg.norm((corners-center) @ basis/radii, axis=1))))
    if not extents:
        raise ValueError('Shape group has no support source')
    cover_scale = max(extents)
    needed = int(math.ceil(math.log(cover_scale/start)/math.log(expansion))) if cover_scale > start else 0
    return max(int(config['max_retries']), needed), cover_scale


def other_centers_inside(row, selected, row_index, z_scale):
    center, radii, basis = geometry(row, z_scale)
    return [i for i, other in enumerate(selected, 1)
            if i != row_index and np.linalg.norm((geometry(other, z_scale)[0]-center) @ basis/radii) <= 1.]


def accept_repair(previous, proposed, selected, row_index, z_scale):
    """Forbid a repair from newly enclosing another predicted nucleus center."""
    if not 1 <= row_index <= len(selected) or set(previous) != set(proposed):
        raise ValueError('Invalid repaired nucleus or CSV schema')
    if any(previous[k] != proposed[k] for k in previous if k not in SHAPE_FIELDS):
        raise ValueError('Shape repair changed nucleus identity or center')
    geometry(previous, z_scale)
    geometry(proposed, z_scale)
    before = other_centers_inside(previous, selected, row_index, z_scale)
    after = other_centers_inside(proposed, selected, row_index, z_scale)
    newly = sorted(set(after)-set(before))
    return not newly, dict(
        accepted=not newly,
        reason='stable_owned_support_and_no_new_neighbor_center' if not newly else 'repair_would_newly_include_neighbor_center',
        old_other_centers_inside=before, proposed_other_centers_inside=after,
        new_neighbor_centers=newly, gt_used=False,
    )


def fit_group(volume, baseline, final, group, seeds, config):
    """Same signature as legacy fit_group; successful legacy results are exact."""
    previous, legacy_audit = fit_legacy_group(volume, baseline, final, group, seeds, config)
    if legacy_audit['status'] == 'fitted':
        return previous, legacy_audit

    retries, cover_scale = image_bounded_retries(volume.shape, baseline, group, config)
    expanded = dict(config, max_retries=retries)
    proposed, proposal_audit = fit_expanded_support(volume, baseline, final, group, seeds, expanded)
    repair = dict(
        image_derived_max_retries=retries, image_corner_aperture_scale=cover_scale,
        legacy_status=legacy_audit['status'], legacy_reason=legacy_audit['reason'],
        proposal_status=proposal_audit['status'], proposal_reason=proposal_audit['reason'],
    )
    if proposal_audit['status'] != 'fitted':
        audit = dict(legacy_audit, fallback_repair=dict(repair, accepted=False, reason='no_stable_expanded_support', proposal_audit=proposal_audit))
        return previous, audit

    accepted, gate = accept_repair(previous, proposed, final, group['final_row_1based'], float(config['z_scale']))
    if not accepted:
        audit = dict(legacy_audit, fallback_repair=dict(repair, **gate, previous_shape_restored_exact=True, proposal_audit=proposal_audit))
        return previous, audit

    audit = dict(proposal_audit, fallback_repair=dict(repair, **gate, previous_shape_restored_exact=False, legacy_audit=legacy_audit))
    return proposed, audit
