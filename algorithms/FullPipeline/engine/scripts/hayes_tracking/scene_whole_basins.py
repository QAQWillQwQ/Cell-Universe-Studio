"""Propose separate image bodies anywhere within a merged observation's neighborhood.

Native candidates provide the smoothing scale and account for the source tokens.
The TIFF supplies the peaks, watershed basins, centroids and oriented moments.
The caller must compare the complete scene and check temporal ownership.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed


def _geometry(body):
    center = np.asarray(body['center_xyz'], dtype=float)
    shape = np.asarray(body['shape_matrix'], dtype=float)
    if (center.shape != (3,) or shape.shape != (3, 3) or not np.isfinite(center).all()
            or not np.isfinite(shape).all() or not np.allclose(shape, shape.T)
            or np.linalg.eigvalsh(shape).min() <= 0):
        raise ValueError('Expected finite XYZ center and positive definite shape')
    return center, shape


def _radius_squared(axes, center, shape):
    x, y, z = (axis - value for axis, value in zip(axes, center))
    inv = np.linalg.inv(shape)
    return (inv[0, 0]*x*x + inv[1, 1]*y*y + inv[2, 2]*z*z
            + 2*(inv[0, 1]*x*y + inv[0, 2]*x*z + inv[1, 2]*y*z))


def whole_basin_proposal(image, sources, spacing, merged, *, neighbors=()):
    """Return fitted bodies, their source indices, and measured XYZ peaks.

    An admissible source center must lie in a foreground basin that also owns
    more of that source's foreground voxels than every other basin combined.
    Every measured peak must receive at least one such source. Ambiguous or
    incomplete measurements leave the original choice available to the caller.
    """
    image = np.asarray(image)
    spacing = np.asarray(spacing, dtype=float)
    if (image.ndim != 3 or not image.size or not np.issubdtype(image.dtype, np.number)
            or np.iscomplexobj(image) or spacing.shape != (3,) or np.any(spacing <= 0)
            or not np.isfinite(spacing).all()):
        raise ValueError('Expected a real ZYX image and positive finite XYZ spacing')
    if len(sources) < 2:
        return None
    center, shape = _geometry(merged)
    source_shapes = [_geometry(source) for source in sources]
    extent = np.sqrt(np.diag(shape))
    size = np.array(image.shape[::-1])
    lo = np.maximum(0, np.floor(center - 2.25*extent - 3).astype(int))
    hi = np.minimum(size, np.ceil(center + 2.25*extent + 4).astype(int))
    if np.any(hi <= lo):
        return None
    patch = image[tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))]
    if not np.isfinite(patch).all():
        raise ValueError('Nonfinite intensity in merged neighborhood')
    z, y, x = np.ogrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    axes = (x, y, z)
    merged_radius = _radius_squared(axes, center, shape)
    search = merged_radius < 3
    for neighbor in neighbors:
        neighbor_center, neighbor_shape = _geometry(neighbor)
        if np.all(np.abs(neighbor_center-center) < 2.25*extent+2*np.sqrt(np.diag(neighbor_shape))):
            search &= _radius_squared(axes, neighbor_center, neighbor_shape) > 1
    shell = (merged_radius > 1.5**2) & (merged_radius < 2**2)
    if not np.any(shell) or not np.any(search):
        return None

    # Base smoothing on the smaller native objects to retain nearby lobes.
    # sqrt(5) converts a uniform ellipsoid radius to its coordinate deviation.
    radii = [np.cbrt(np.sqrt(np.linalg.det(q))*np.prod(spacing)) for _, q in source_shapes]
    sigma = max(1.5*min(spacing), np.percentile(radii, 25)*0.65/np.sqrt(5))
    smooth = ndi.gaussian_filter(patch, (sigma / spacing)[::-1], output=np.float64)
    sky = smooth[shell]
    background = np.median(sky)
    resolution = (1. if np.issubdtype(image.dtype, np.integer)
                  else np.finfo(float).eps*max(1., np.max(np.abs(sky))))
    noise = max(1.4826*np.median(np.abs(sky-background)), resolution)
    # Require a peak to rise above local noise and the region's dynamic range.
    height = max(3*noise, np.ptp(smooth[search])*0.05)
    plateau, count = ndi.label(h_maxima(smooth, height), np.ones((3, 3, 3)))
    if not count:
        return None
    positions = ndi.maximum_position(smooth, plateau, index=np.arange(1, count+1))
    peaks = sorted(tuple(p) for p in positions if search[p] and merged_radius[p] <= 1.6**2
                   and smooth[p] > background + 5*noise)
    if len(peaks) < 2 or len(peaks) > len(sources):
        return None
    markers = np.zeros(patch.shape, dtype=np.int32)
    for number, peak in enumerate(peaks, 1):
        markers[peak] = number
    basins = watershed(-smooth, markers, mask=search & (smooth > background + 2*noise))
    groups = [[] for _ in peaks]
    for index, (source_center, source_shape) in enumerate(source_shapes):
        point = np.rint(source_center).astype(int) - lo
        if np.any(point < 0) or np.any(point >= hi-lo):
            return None
        owner = basins[tuple(point[::-1])]
        if not owner:
            return None
        core = _radius_squared(axes, source_center, source_shape) <= 1
        counts = np.bincount(basins[core], minlength=len(peaks)+1)
        if 2*counts[owner] <= counts[1:].sum():
            return None
        groups[owner-1].append(index)
    if any(not group for group in groups):
        return None

    bodies = []
    peaks_xyz = []
    for number, peak in enumerate(peaks, 1):
        # The same quarter-contrast rule applies independently to bright and dim bodies.
        mask = (basins == number) & (smooth > background + 0.25*(smooth[peak]-background))
        voxels = np.argwhere(mask)[:, ::-1] + lo
        if len(voxels) < 8 or np.any(voxels.min(0) == 0) or np.any(voxels.max(0) == size-1):
            return None
        centroid = voxels.mean(0)
        rel = voxels - centroid
        tensor = 5*(rel.T @ rel / len(voxels) + np.eye(3)/12)
        bodies.append(dict(center_xyz=centroid.tolist(), shape_matrix=tensor.tolist()))
        peaks_xyz.append((np.asarray(peak)[::-1]+lo).tolist())
    return dict(bodies=bodies, source_groups=groups, peaks_xyz=peaks_xyz)
