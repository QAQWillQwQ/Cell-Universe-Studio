"""Raw-image alternatives for a single fitted body that consumed several sources.

Each native source proposes a local fluorescent lobe. A source is a search
region, not an identity. Multiple sources can propose the same image maximum.
The caller must independently compare the complete alternative against the
selected scene and resolve source ownership before accepting any change.
"""
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label


def _local_lobe(image, source, sigma_xyz):
    center = np.asarray(source["center_xyz"], dtype=float)
    shape = np.asarray(source["shape_matrix"], dtype=float)
    if (center.shape != (3,) or shape.shape != (3, 3)
            or not np.isfinite(center).all() or not np.isfinite(shape).all()
            or not np.allclose(shape, shape.T) or np.linalg.eigvalsh(shape).min() <= 0):
        raise ValueError("Source needs a finite center and positive definite shape")

    # Gaussian smoothing is at half a coarse voxel in physical units. Read
    # the full convolution halo so cropped and whole-image filtering agree.
    size = np.asarray(image.shape[::-1])
    extent = 1.8 * np.sqrt(np.diag(shape))
    lo = np.clip(np.floor(center - extent), 0, size).astype(int)
    hi = np.clip(np.ceil(center + extent) + 1, 0, size).astype(int)
    if np.any(hi <= lo):
        return None
    halo = np.floor(4 * sigma_xyz + 0.5).astype(int)
    outer_lo = np.maximum(0, lo - halo)
    outer_hi = np.minimum(size, hi + halo)
    outer = tuple(slice(a, b) for a, b in zip(outer_lo[::-1], outer_hi[::-1]))
    inner = tuple(slice(a, b) for a, b in zip((lo - outer_lo)[::-1], (hi - outer_lo)[::-1]))
    patch = gaussian_filter(image[outer], sigma_xyz[::-1], output=np.float64)[inner]
    if not np.isfinite(patch).all():
        raise ValueError("Nonfinite intensity in source neighborhood")

    z, y, x = np.ogrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    x, y, z = x - center[0], y - center[1], z - center[2]
    inv = np.linalg.inv(shape)
    radius2 = (inv[0, 0] * x*x + inv[1, 1] * y*y + inv[2, 2] * z*z
               + 2 * (inv[0, 1] * x*y + inv[0, 2] * x*z + inv[1, 2] * y*z))
    core = radius2 < 1
    shell = radius2 > 1
    if not core.any() or not shell.any():
        return None
    background = float(np.median(patch[shell]))
    peak = float(patch[core].max())
    if peak <= background:
        return None

    # A maximum clipped by the source ellipsoid can be a shoulder of another
    # body. Require a genuine 26-neighbor maximum, with a single plateau.
    adjacent = np.ones((3, 3, 3), dtype=bool)
    plateaus, _ = label(patch == peak, adjacent)
    peaks = np.unique(plateaus[core & (patch == peak)])
    if len(peaks) != 1:
        return None
    mask = plateaus == peaks[0]
    plateau = np.argwhere(mask)
    if (np.any(plateau.min(0) == 0) or np.any(plateau.max(0) + 1 == patch.shape)
            or patch[binary_dilation(mask, adjacent)].max() > peak):
        return None
    anchor = tuple((plateau[0][::-1] + lo).tolist())

    # The quarter-contrast contour proposes a broader lobe than a peak alone.
    # Restrict its reach to the source support; only the connected component
    # of the verified maximum contributes geometry.
    foreground = (patch >= background + (peak - background) * 0.25) & (radius2 < 1.5**2)
    components, _ = label(foreground, adjacent)
    component = components[tuple(plateau[0])]
    if not component:
        return None
    voxels = np.argwhere(components == component)[:, ::-1] + lo
    if np.any(voxels.min(0) == 0) or np.any(voxels.max(0) + 1 == size):
        return None  # A contour truncated by the TIFF has incomplete moments.
    centroid = voxels.mean(axis=0)
    offsets = voxels - centroid
    # A voxel contributes its own unit-cube covariance in raw coordinates.
    # The second moment of a uniformly filled solid ellipsoid is Q / 5.
    tensor = 5 * (offsets.T @ offsets / len(voxels) + np.eye(3) / 12)
    body = dict(center_xyz=centroid.tolist(), shape_matrix=tensor.tolist())
    # If duplicate native sources see the same peak, use the source whose
    # center is closest in ellipsoid units. Geometry breaks exact source ties.
    delta = np.asarray(anchor) - center
    rank = (float(delta @ inv @ delta), tuple(center), tuple(shape.ravel()))
    return anchor, rank, body


def source_basin_proposal(image, sources, spacing):
    """Return peak-sorted bodies and the indices of the sources backing each.

    Abstain if any source has no measurable lobe, or if all sources describe
    one maximum. No parent, class or lineage relationship is inferred.
    """
    image = np.asarray(image)
    spacing = np.asarray(spacing, dtype=float)
    if (image.ndim != 3 or not image.size or not np.issubdtype(image.dtype, np.number)
            or np.iscomplexobj(image) or spacing.shape != (3,)
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError("Expected a real ZYX image and positive finite XYZ spacing")
    if len(sources) < 2:
        return None
    sigma_xyz = 0.5 * spacing.max() / spacing
    groups = {}
    for index, source in enumerate(sources):
        lobe = _local_lobe(image, source, sigma_xyz)
        if lobe is None:
            return None
        anchor, rank, body = lobe
        groups.setdefault(anchor, []).append((rank, index, body))
    if len(groups) < 2:
        return None
    peaks = sorted(groups)
    return dict(bodies=[min(groups[p], key=lambda item: item[0])[2] for p in peaks],
                source_groups=[[item[1] for item in groups[p]] for p in peaks],
                peaks_xyz=[list(p) for p in peaks])
