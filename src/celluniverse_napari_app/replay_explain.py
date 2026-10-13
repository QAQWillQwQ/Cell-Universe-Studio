"""Human explanations for quantities recorded by the Hayes optimizer."""
TERM_HELP = {
    'residual': ('Pixel mismatch (MSE)', 'Mean squared difference between the fitted brightness image and observed normalized TIFF pixels inside the scoring region. Lower fits those pixels better; it is not biological correctness.'),
    'normalized_residual': ('Mismatch relative to background', 'Pixel MSE divided by the background-only MSE (with a numerical floor). A value below 1 improves on explaining the region as background. It is not a probability.'),
    'null_residual': ('Background-only mismatch', 'Pixel MSE when the region is explained without a cell. Baseline for normalized residual.'),
    'absolute_difference': ('Mean absolute pixel difference', 'Mean absolute fitted minus observed brightness difference in the normalized scoring region.'),
    'signed_difference': ('Mean signed pixel difference', 'Mean observed minus fitted brightness. Positive and negative errors cancel; near zero does not mean a good shape.'),
    'motion': ('Movement penalty', 'Motion weight times the squared displacement of the combined candidate center, measured using the previous ellipsoid covariance and recorded voxel spacing.'),
    'shape': ('Volume change penalty', 'Volume weight times squared log(new total ellipsoid volume / previous volume). It penalizes change; it does not measure boundary accuracy.'),
    'foreground_level': ('Fitted cell brightness', 'Mean normalized intensity inside the union of trial ellipsoids, constrained to be no dimmer than the fitted outside level.'),
    'background_level': ('Fitted background brightness', 'Mean normalized intensity outside the trial ellipsoids in this scoring region.'),
    'intensity_scale': ('Raw intensity divisor', 'ROI p99.5 intensity minus median, with floor 1. Raw intensities are median centered and divided by this value before scoring.'),
    'occupied_voxels': ('Scored pixels inside ellipsoids', 'Number of evaluated 3D voxels inside the union of trial ellipsoids. During sampled search this is a sample count, not a measured cell volume.'),
    'evaluated_voxels': ('Number of pixels evaluated', 'Total 3D voxels used for this score, inside and outside the ellipsoids.'),
    'unobserved_penalty': ('Unobserved candidate penalty', 'Recorded penalty for continuing a cell without a supporting current detection.'),
    'total': ('Decision score', 'Combined objective used to compare hypotheses, including image fit and recorded penalty terms. Smaller is preferred locally. Global ownership can select another hypothesis.'),
    'complexity': ('Extra body penalty', 'Recorded penalty for model complexity. This is a decision preference, not a measured pixel difference.'),
    'exact_full_roi': ('All region pixels scored', 'True means every voxel in this fixed 3D region was evaluated. False means a sampled search score; exact pixel reconstruction is unavailable.'),
}


def term_info(key):
    return TERM_HELP.get(key, (key.replace('_', ' ').capitalize(), 'Recorded optimizer term. See full event JSON for exact value and context.'))


def summary(event, reviewed=False):
    stage = event.get('kind', '')
    lines = [f"Frame {event['frame']} | {event.get('cell_id', 'unassigned cell')} | event {event['seq']}"]
    if stage == 'initialization':
        lines.append('Starting cell from Cell Lumen. No perturbation or pixel cost was computed for this record.')
    elif stage == 'perturb':
        op = event.get('operation', 'change')
        axis = event.get('axis')
        amount = event.get('amount')
        if isinstance(amount, (float, int)):
            amount = f'{amount:.4g}'
        label = ('xyz'[axis] if isinstance(axis, int) and 0 <= axis < 3 else str(axis))
        if op == 'axis_scale':
            label = f'principal axis {axis + 1}, shortest first' if isinstance(axis, int) else label
        lines.append(f'Trying {op.replace("_", " ")}: {label}, amount {amount}.')
        lines.append('Local change kept; final assignment may still reject it.' if event.get('decision') == 'accepted' else 'Local change rejected; the preceding retained state stays in place.')
    elif stage in ('decision', 'birth'):
        lines.append('Final assignment for this frame. This can differ from the lowest local pixel cost.' if event.get('decision') == 'accepted' else 'Global assignment rejected this alternative, even if its local fit improved.')
    else:
        lines.append('Candidate hypothesis evaluation before final assignment.')
    before, after = event.get('cost_before'), event.get('cost_after')
    if isinstance(before, (float, int)) and isinstance(after, (float, int)):
        lines.append(f'Decision score {before:.5g} -> {after:.5g} ({after-before:+.4g}). Lower is locally preferred.')
    lines.append('GT colors check center matching and explicit lineage links, not exact 3D shape.' if reviewed else 'No GT comparison loaded. Accepted by the algorithm does not mean correct.')
    return '\n'.join(lines)
