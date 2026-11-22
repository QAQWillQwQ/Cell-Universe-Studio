"""Image region proposals from the entire local three dimensional volume.

Gaussian smoothing uses calibrated XYZ spacing. Every regional maximum seeds
one watershed basin; every shared voxel face contributes to interface evidence.
The resulting basin count is not a cell count, and a saddle does not itself
accept a division. There is no peak truncation or valley depth acceptance gate.

The numerical body preserves the validated volume region implementation.
Only input validation and an isotropic default for callers omitting spacing
were added; production callers always pass dataset spacing explicitly.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import local_maxima
from skimage.segmentation import watershed


def regions(raw, sigma, spacing=(1., 1., 1.)):
    raw = np.asarray(raw)
    spacing = np.asarray(spacing, dtype=float)
    if raw.ndim != 3 or not all(raw.shape):
        raise ValueError('Region proposals require a nonempty 3D volume')
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError('Spacing must contain three finite positive XYZ values')
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('Smoothing sigma must be finite and nonnegative')
    signal = ndi.gaussian_filter(raw.astype(np.float32), sigma/spacing[::-1])
    maxima = local_maxima(signal, connectivity=3, allow_borders=True)
    markers, count = ndi.label(maxima, structure=np.ones((3, 3, 3)))
    if count == 0:
        return dict(regions=[], edges=[], note='No regional maximum in constant image'), markers
    labels = watershed(-signal, markers, connectivity=np.ones((3, 3, 3)))
    flat = markers.ravel()
    idx = np.flatnonzero(flat)
    ids, first = np.unique(flat[idx], return_index=True)
    coords = np.column_stack(np.unravel_index(idx[first], signal.shape))
    bg = float(np.quantile(signal, .1))
    peak = np.zeros(count+1)
    peak[ids] = signal[tuple(coords.T)]
    volumes = np.bincount(labels.ravel(), minlength=count+1)
    border_ids = set(np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(),
        labels[:, 0].ravel(), labels[:, -1].ravel(), labels[:, :, 0].ravel(), labels[:, :, -1].ravel()])))
    nodes = [dict(id=int(i), peak_local_xyz=c[::-1].tolist(), intensity=float(peak[i]),
                  basin_voxels=int(volumes[i]), basin_touches_roi_boundary=bool(i in border_ids),
                  peak_on_roi_boundary=bool(np.any((c == 0) | (c == np.array(signal.shape)-1))))
             for i, c in zip(ids, coords)]
    pairs, levels, areas = [], [], []
    # Every face of a curved 3D interface participates; no artificial band width.
    for axis in range(3):
        a, b = [slice(None)]*3, [slice(None)]*3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        la, lb = labels[tuple(a)], labels[tuple(b)]
        valid = la != lb
        left, right = np.minimum(la[valid], lb[valid]), np.maximum(la[valid], lb[valid])
        pairs.append(left.astype(np.int64)*(count+1)+right)
        levels.append(np.minimum(signal[tuple(a)][valid], signal[tuple(b)][valid]))
        areas.append(np.full(valid.sum(), np.prod(np.delete(spacing[::-1], axis))))
    keys, inverse = np.unique(np.concatenate(pairs), return_inverse=True)
    heights, faceareas = np.concatenate(levels), np.concatenate(areas)
    saddle = np.full(len(keys), -np.inf)
    np.maximum.at(saddle, inverse, heights)
    area = np.bincount(inverse, weights=faceareas, minlength=len(keys))
    mean = np.bincount(inverse, weights=heights*faceareas, minlength=len(keys))/np.maximum(area, 1e-30)
    edges = []
    for j, key in enumerate(keys):
        left, right = divmod(int(key), count+1)
        weak = min(peak[left], peak[right])
        denom = weak-bg
        edges.append(dict(left=left, right=right, saddle=float(saddle[j]),
             interface_area=float(area[j]), interface_mean_intensity=float(mean[j]),
             normalized_saddle_drop=float((weak-saddle[j])/denom) if denom > 0 else None))
    return dict(regions=nodes, edges=edges, background=bg,
         note='All peaks retained. Region count is not cell count. Saddle is for this adjacent pair, not all paths through other basins.'), labels
