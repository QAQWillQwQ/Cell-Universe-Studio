"""Optional, bounded image evidence for automatic lineage proposals.

The CSV geometry alone cannot establish an image intensity valley. This module
samples several calibrated three dimensional cross sections between proposed
daughters in the *next* TIFF frame. It measures local bridge contrast, not a
segmentation mask, proof of mitosis, or a complete dark-valley morphology test.
No Qt, detector, ML model, or ground truth is used here.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field, fields
import math
from typing import Callable, Mapping

import numpy as np


def _control(default, label, help_text, minimum, maximum):
    return field(default=default, metadata={"label": label, "help": help_text,
                                          "min": minimum, "max": maximum})


@dataclass(frozen=True)
class ValleySamplingConfig:
    """Sampling controls, in the same calibrated XY pixel units as geometry."""

    axial_samples: int = _control(41, "Bridge cross sections", "Number of cross sections between daughter centers.", 9, 257)
    radial_rings: int = _control(2, "Sampling rings per section", "Concentric rings in each calibrated disk, plus the center point.", 1, 6)
    samples_per_ring: int = _control(8, "Samples per ring", "Equally spaced samples around each disk ring.", 4, 32)
    cylinder_radius_fraction: float = _control(.30, "Cylinder width fraction", "Sampling radius as a fraction of the smaller daughter semiaxis.", .001, 2.)
    min_cylinder_radius: float = _control(.75, "Minimum cylinder radius", "Calibrated XY pixel units, not micrometers; spacing is normalized by mean XY spacing.", .001, 64.)
    max_cylinder_radius: float = _control(8., "Maximum cylinder radius", "Maximum sampling radius in calibrated XY pixel units.", .001, 64.)
    edge_fraction: float = _control(.20, "Daughter edge fraction", "Profile fraction at each end used to estimate daughter brightness.", .001, .49)
    bridge_start_fraction: float = _control(.30, "Bridge start fraction", "Start of the middle profile interval; must follow the first daughter interval.", .001, .99)
    bridge_end_fraction: float = _control(.70, "Bridge end fraction", "End of the middle interval; must precede the second daughter interval.", .001, .999)
    background_percentile: float = _control(10., "Local background percentile", "Percentile over all sampled intensities for shared background subtraction.", 0., 100.)
    edge_percentile: float = _control(80., "Daughter brightness percentile", "Percentile of each end's disk median profile.", 0., 100.)
    bridge_percentile: float = _control(25., "Bridge brightness percentile", "Low percentile of the middle disk median profile, not one isolated voxel.", 0., 100.)
    min_relative_contrast: float = _control(.01, "Minimum relative signal", "Both daughters need contrast above background as a fraction of sampled intensity range.", 0., 1.)
    min_absolute_contrast: float = _control(1.e-9, "Minimum absolute signal", "Additional signal floor in original image intensity units. Zero leaves the numerical precision guard active.", 0., 1.e9)
    max_pair_cache: int = _control(1024, "Pair cache per frame", "Bounded memoization; only the current TIFF is retained.", 1, 8192)

    def __post_init__(self):
        for key, low, high in (("axial_samples", 9, 257), ("radial_rings", 1, 6),
                               ("samples_per_ring", 4, 32), ("max_pair_cache", 1, 8192)):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{key} must be an integer between {low} and {high}")
        for field in fields(self):
            value = getattr(self, field.name)
            if not math.isfinite(value):
                raise ValueError(f"{field.name} must be finite")
        if not 0 < self.cylinder_radius_fraction <= 2:
            raise ValueError("cylinder_radius_fraction must be positive and at most 2")
        if not 0 < self.min_cylinder_radius <= self.max_cylinder_radius <= 64:
            raise ValueError("Cylinder radius bounds must be positive, ordered, and at most 64")
        if not 0 < self.edge_fraction < self.bridge_start_fraction < self.bridge_end_fraction < 1-self.edge_fraction:
            raise ValueError("Edge and bridge sampling fractions must be separate and ordered")
        positions = np.linspace(0., 1., self.axial_samples)
        if np.count_nonzero((positions >= self.bridge_start_fraction) &
                            (positions <= self.bridge_end_fraction)) < 2:
            raise ValueError("The bridge interval must contain at least two sampled cross sections")
        for key in ("background_percentile", "edge_percentile", "bridge_percentile"):
            if not 0 <= getattr(self, key) <= 100:
                raise ValueError(f"{key} must be between 0 and 100")
        if not 0 <= self.min_relative_contrast <= 1 or self.min_absolute_contrast < 0:
            raise ValueError("Contrast limits must be nonnegative and relative contrast at most 1")

    def to_dict(self) -> dict:
        return asdict(self)


class EvidenceCancelled(RuntimeError):
    """Raised before or after a TIFF read or bounded sampling operation."""


def unavailable_evidence(reason: str) -> dict:
    """Unavailable is distinct from measured zero valley depth."""
    return {"available": False, "valley_score": None, "valley_depth": None, "valley_ratio": None,
            "reason": reason, "sample_count": 0,
            "method": "calibrated_3d_bridge_cross_sections"}


def _sampling_scale(z_scale: float, scale_zyx) -> np.ndarray:
    values = np.asarray(scale_zyx if scale_zyx is not None else (z_scale, 1., 1.), dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Voxel spacing Z, Y, X must have three positive finite values")
    scale_xyz = values[::-1]
    return scale_xyz / (.5*(scale_xyz[0]+scale_xyz[1]))


def _cell_values(cell, scale_xyz: np.ndarray) -> tuple[np.ndarray, float]:
    center = np.asarray((cell.x, cell.y, cell.z), dtype=np.float64) * scale_xyz
    radii = np.asarray((cell.a, cell.b, cell.c), dtype=np.float64) * scale_xyz
    if not np.isfinite(center).all() or not np.isfinite(radii).all() or np.min(radii) <= 0:
        raise ValueError("Daughter centers and radii must be finite with positive radii")
    return center, float(np.min(radii))


def _trilinear(volume: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
    """Gather only the bounded sample points; never cast the full TIFF volume."""
    points = points_xyz[:, ::-1]
    lower = np.floor(points).astype(np.int64)
    upper = np.minimum(lower + 1, np.asarray(volume.shape, dtype=np.int64)-1)
    fraction = points-lower
    result = np.zeros(len(points), dtype=np.float64)
    # Volume dtype stays untouched. Only these small gathered arrays are cast.
    for z in (0, 1):
        for y in (0, 1):
            for x in (0, 1):
                index = np.column_stack(tuple(upper[:, axis] if high else lower[:, axis]
                                              for axis, high in enumerate((z, y, x))))
                weights = np.prod(np.column_stack(tuple(fraction[:, axis] if high else 1-fraction[:, axis]
                                                        for axis, high in enumerate((z, y, x)))), axis=1)
                values = np.asarray(volume[tuple(index.T)], dtype=np.float64)
                result += weights * values
    return result


def measure_bridge_valley(
    volume: np.ndarray, daughters: tuple, *, z_scale: float = 1.0, scale_zyx=None,
    config: ValleySamplingConfig | None = None,
    cancel: Callable[[], bool] | None = None,
) -> dict:
    """Measure one daughter pair; unavailable data never becomes a zero score.

    The profile is the median of each calibrated disk cross section. Its middle
    low percentile is compared with the brighter daughter side, after a shared
    local background subtraction. This ratio is invariant to positive linear
    intensity scaling and tolerates unequal daughter brightness. Both daughter
    sides still need measurable signal above that local background.
    """
    cfg = config or ValleySamplingConfig()
    if cancel is not None and cancel():
        raise EvidenceCancelled("Image evidence cancelled")
    if not math.isfinite(z_scale) or z_scale <= 0:
        raise ValueError("z_scale must be positive and finite")
    scale_xyz = _sampling_scale(z_scale, scale_zyx)
    if not isinstance(volume, np.ndarray) or np.ma.isMaskedArray(volume) or volume.ndim != 3 or volume.dtype.kind not in "uif":
        return unavailable_evidence("A numeric three dimensional TIFF volume is required")
    if any(size < 2 for size in volume.shape):
        return unavailable_evidence("The TIFF volume has an empty or singleton spatial axis")
    if len(daughters) != 2:
        raise ValueError("Image valley evidence requires exactly two daughters")
    try:
        first, radius_first = _cell_values(daughters[0], scale_xyz)
        second, radius_second = _cell_values(daughters[1], scale_xyz)
    except (AttributeError, TypeError, ValueError) as exc:
        return unavailable_evidence(str(exc))
    displacement = second-first
    separation = float(np.linalg.norm(displacement))
    if separation <= np.finfo(float).eps * max(1., float(np.max(np.abs(first)))):
        return unavailable_evidence("Daughter centers coincide")
    direction = displacement / separation
    reference = np.eye(3)[int(np.argmin(np.abs(direction)))]
    transverse_a = np.cross(direction, reference)
    transverse_a /= np.linalg.norm(transverse_a)
    transverse_b = np.cross(direction, transverse_a)
    radius = float(np.clip(min(radius_first, radius_second)*cfg.cylinder_radius_fraction,
                           cfg.min_cylinder_radius, cfg.max_cylinder_radius))
    offsets = [np.zeros(3)]
    for ring in range(1, cfg.radial_rings+1):
        for spoke in range(cfg.samples_per_ring):
            angle = 2*math.pi*spoke/cfg.samples_per_ring
            offsets.append(radius*ring/cfg.radial_rings *
                           (math.cos(angle)*transverse_a + math.sin(angle)*transverse_b))
    fractions = np.linspace(0., 1., cfg.axial_samples)
    centers = first[None, :] + fractions[:, None]*displacement[None, :]
    samples = centers[:, None, :] + np.asarray(offsets)[None, :, :]
    samples /= scale_xyz[None, None, :]
    flat_samples = samples.reshape(-1, 3)
    limits = np.asarray(volume.shape[::-1], dtype=float)-1
    if np.any(flat_samples < 0) or np.any(flat_samples > limits):
        return unavailable_evidence("The calibrated daughter bridge sampling region leaves the TIFF bounds")
    values = _trilinear(volume, flat_samples).reshape(cfg.axial_samples, len(offsets))
    if cancel is not None and cancel():
        raise EvidenceCancelled("Image evidence cancelled")
    if not np.isfinite(values).all():
        return unavailable_evidence("The TIFF bridge region contains nonfinite intensities")
    profile = np.median(values, axis=1)
    background = float(np.percentile(values, cfg.background_percentile))
    first_peak = float(np.percentile(profile[fractions <= cfg.edge_fraction], cfg.edge_percentile))
    second_peak = float(np.percentile(profile[fractions >= 1-cfg.edge_fraction], cfg.edge_percentile))
    bridge = float(np.percentile(profile[(fractions >= cfg.bridge_start_fraction) &
                                         (fractions <= cfg.bridge_end_fraction)], cfg.bridge_percentile))
    dynamic_range = float(np.max(values)-np.min(values))
    required_contrast = max(cfg.min_absolute_contrast, cfg.min_relative_contrast*dynamic_range,
                            32*np.finfo(float).eps*max(1., float(np.max(np.abs(values)))))
    first_signal, second_signal = first_peak-background, second_peak-background
    if min(first_signal, second_signal) <= required_contrast:
        return unavailable_evidence("Insufficient local daughter intensity contrast (flat or missing signal)")
    valley_ratio = float(np.clip((bridge-background)/max(first_signal, second_signal), 0., 1.))
    return {"available": True, "valley_score": 1-valley_ratio,
            "valley_depth": 1-valley_ratio, "valley_ratio": valley_ratio,
            "reason": "Measured 3D bridge contrast; not a complete division morphology test",
            "sample_count": int(values.size), "axial_samples": cfg.axial_samples,
            "cross_section_samples": len(offsets), "cylinder_radius": radius,
            "background": background, "daughter_peak_1": first_peak,
            "daughter_peak_2": second_peak, "bridge_intensity": bridge,
            "method": "calibrated_3d_bridge_cross_sections"}


class ImageValleyEvidence:
    """Callable evidence source retaining at most one TIFF and bounded pairs.

    ``volume_provider(frame)`` must resolve the *actual dataset frame number*,
    not a selected-file list index, and return a Z,Y,X numpy array. Read errors
    are reported once per loaded frame; candidates still use geometry only.
    """

    def __init__(self, volume_provider: Callable[[int], np.ndarray], *, z_scale: float = 1.0,
                 scale_zyx=None,
                 config: ValleySamplingConfig | None = None,
                 cancel: Callable[[], bool] | None = None,
                 log: Callable[[str], None] | None = None):
        if not callable(volume_provider):
            raise TypeError("volume_provider must be callable")
        if not math.isfinite(z_scale) or z_scale <= 0:
            raise ValueError("z_scale must be positive and finite")
        self.volume_provider = volume_provider
        self.z_scale = float(z_scale)
        _sampling_scale(self.z_scale, scale_zyx)
        self.scale_zyx = tuple(float(value) for value in scale_zyx) if scale_zyx is not None else None
        self.config = config or ValleySamplingConfig()
        self.cancel = cancel
        self.log = log
        self._frame: int | None = None
        self._volume: np.ndarray | None = None
        self._load_error = ""
        self._cache: OrderedDict[tuple, dict] = OrderedDict()
        self._logged_reasons: set[str] = set()

    def clear(self) -> None:
        self._frame, self._volume, self._load_error = None, None, ""
        self._cache.clear()
        self._logged_reasons.clear()

    def metadata(self) -> dict:
        return {"method": "calibrated_3d_bridge_cross_sections",
                "z_scale": float(_sampling_scale(self.z_scale, self.scale_zyx)[2]),
                "voxel_spacing_zyx": self.scale_zyx,
                "sampling": self.config.to_dict(), "requires_raw_tiff": True,
                "limitations": "Local bridge contrast only; not a full 3D valley morphology or mitosis proof"}

    def _check_cancel(self) -> None:
        if self.cancel is not None and self.cancel():
            raise EvidenceCancelled("Image evidence cancelled")

    def _log_unavailable(self, frame: int, reason: str) -> None:
        if reason not in self._logged_reasons:
            self._logged_reasons.add(reason)
            if self.log is not None:
                self.log(f"Frame {frame}: image bridge evidence unavailable ({reason}); geometry only for this candidate.")

    def __call__(self, frame_from: int, frame_to: int, parent, daughter_a, daughter_b) -> Mapping:
        del frame_from, parent  # This evidence is deliberately image-only.
        daughters = (daughter_a, daughter_b)
        self._check_cancel()
        if self._frame != frame_to:
            self.clear()
            self._frame = frame_to
            try:
                self._volume = self.volume_provider(frame_to)
            except EvidenceCancelled:
                raise
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
            self._check_cancel()
        if self._load_error:
            self._log_unavailable(frame_to, self._load_error)
            return unavailable_evidence(self._load_error)
        try:
            # Preserve endpoint order so the reported first/second brightness
            # still describes the requested daughter, including asymmetric pairs.
            key = tuple(tuple(float(getattr(cell, field)) for field in ("x", "y", "z", "a", "b", "c"))
                        for cell in daughters)
        except (AttributeError, TypeError, ValueError):
            key = ()
        if key and key in self._cache:
            return dict(self._cache[key])
        result = measure_bridge_valley(self._volume, daughters, z_scale=self.z_scale,
                                      scale_zyx=self.scale_zyx,
                                      config=self.config, cancel=self.cancel)
        if key:
            self._cache[key] = dict(result)
            if len(self._cache) > self.config.max_pair_cache:
                self._cache.popitem(last=False)
        if not result["available"]:
            self._log_unavailable(frame_to, result["reason"])
        return result


# UI-facing names keep all optional sampling controls discoverable as a dataclass.
ValleyOptions = ValleySamplingConfig


class TiffValleyEvidence(ImageValleyEvidence):
    def __init__(self, reader_by_actual_frame, *, scale_zyx=(1., 1., 1.),
                 options=None, cancelled=None, log=None):
        super().__init__(reader_by_actual_frame, scale_zyx=scale_zyx,
                         config=options, cancel=cancelled, log=log)
