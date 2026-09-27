from __future__ import annotations

import csv
import colorsys
import copy
import hashlib
import io
import json
import math
from functools import lru_cache
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from . import paths
from .biohub_best_runtime import (
    BiohubBestError,
    BiohubSampleMismatchError,
    FrozenBestFrame,
    inspect_auto_detection_config,
    load_merged_yaml,
    locate_frozen_best_frame,
)
from .geometry import (
    make_cell_rings,
    physical_ellipsoid_to_raw_coordinates,
    raw_world_vector_to_local_raw,
    rotate_local_raw_vectors_in_physical_space,
    rotation_matrix,
)
from .file_dialog_history import (
    choose_directory,
    choose_open_file,
    choose_open_files,
    choose_save_file,
    remember_path_parent,
)
from .lineage import lineage_parent, lineage_root
from .diagnostic_dialog import DiagnosticLabelDialog
from .diagnostics import (
    DiagnosticCell,
    note_color,
    notes_from_payload,
    save_report_to,
    DiagnosticNote,
    DiagnosticReport,
    load_report,
    report_path,
    save_report,
)
from .liquid_glass import (
    GlassDragDeformation,
    paint_glass_tool_button,
    paint_liquid_glass,
    refract_backdrop,
    widget_uses_dark_glass as _widget_uses_dark_glass,
)
from .native_glass import (
    apply_macos_vibrancy,
    dump_macos_glass_diagnostics,
    remove_macos_vibrancy,
    set_native_glass_state,
    synchronize_macos_vibrancy,
)
from .native_runtime import CellLumenRuntime, discover_cell_lumen_runtime
from .ui_activity import ui_activity_monitor
from .output_storage import (
    MANUAL_FOLDER_NAME,
    PendingAutoResult,
    create_transient_result,
    directory_size,
    discard_result,
    human_size,
    infer_dataset_name,
    output_root,
    persist_result,
    result_basename,
)

os.environ.setdefault("XDG_CACHE_HOME", "/tmp/celluniverse_local_python_app_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/celluniverse_local_python_app_numba_cache")


def _redirect_napari_appdirs_to_tmp() -> None:
    try:
        import appdirs
    except Exception:
        return
    if getattr(appdirs, "_celluniverse_redirected", False):
        return

    base = Path("/tmp/celluniverse_local_python_app_napari")
    base.mkdir(parents=True, exist_ok=True)
    original = {
        "user_cache_dir": appdirs.user_cache_dir,
        "user_config_dir": appdirs.user_config_dir,
        "user_data_dir": appdirs.user_data_dir,
        "user_state_dir": appdirs.user_state_dir,
        "user_log_dir": appdirs.user_log_dir,
    }

    def redirected(kind: str, fallback):
        def inner(appname=None, appauthor=None, version=None, *args, **kwargs):
            if appname == "napari":
                marker = str(version or "default")
                path = base / kind / marker
                path.mkdir(parents=True, exist_ok=True)
                return str(path)
            return fallback(appname, appauthor, version, *args, **kwargs)

        return inner

    for key, fallback in original.items():
        setattr(appdirs, key, redirected(key.replace("user_", "").replace("_dir", ""), fallback))
    appdirs._celluniverse_redirected = True


if os.environ.get("CELL_GENESIS_USE_TMP_NAPARI_DIRS") == "1":
    _redirect_napari_appdirs_to_tmp()

try:
    import cv2
except ImportError:
    cv2 = None


CATEGORY_LABELS = {
    "mature": "mature cell",
    "split": "newly divided daughter pair",
    "pre_split": "pre division cell",
}


CATEGORY_DISPLAY = {
    "none": "Non Selected",
    "mature": "Mature cell",
    "split": "Newly divided daughter pair",
    "pre_split": "Pre division cell",
}


COLORMAP_OPTIONS = ["viridis", "gray", "magma", "inferno", "plasma", "cyan", "green", "red"]


CATEGORY_COLORS_BGR = {
    "mature": (40, 210, 70),
    "split": (220, 70, 255),
    "pre_split": (30, 210, 255),
}


AUTO_DETECT_NOTE = "auto detected by Cell Lumen and PCA"
DEFAULT_ELLIPSOID_OPACITY = 0.15
DEFAULT_FINE_SHAPE_OPACITY = 0.5
# Viridis makes the fluorescence body predominantly green.  A vivid purple
# mesh stays readable against that source volume from both XY and side views.
DEFAULT_FINE_SHAPE_SURFACE_COLOR = "#D946EF"
DEFAULT_CENTER_POINT_SIZE = 5
DEFAULT_SHELL_CONTROL_COLOR = "#34D6C7"
DEFAULT_SEGMENTATION_CONTROL_COLOR = "#22C55E"
DEFAULT_CENTER_CONTROL_COLOR = "#F5C542"
DISPLAY_COLOR_SETTING_KEYS = {
    "shell": "initializer/display_default_shell_color",
    "fine_shape": "initializer/display_default_fine_shape_color",
    "segmentation": "initializer/display_default_segmentation_color",
    "center": "initializer/display_default_center_color",
}
DEFAULT_UNCALIBRATED_VOXEL_SIZE = (1.0, 1.0, 7.0)
BACKGROUND_RING_SEGMENTS = 24
BACKGROUND_RINGS_PER_AXIS = 1
BACKGROUND_CELLS_PER_LAYER = 64
DENSE_SCENE_CELL_THRESHOLD = 1500
DENSE_SCENE_SHELL_BUDGET = 256
SELECTED_RING_SEGMENTS = 48
SELECTED_RINGS_PER_AXIS = 3
DRAG_RING_SEGMENTS = 16
DRAG_RINGS_PER_AXIS = 1
DRAG_REFRESH_FPS = 60.0
SELECTED_AXIS_WIDTH = 0.16
# Centroid only annotations carry no shape, so they get a small marker
# sphere rather than being refused for having no ellipsoid.
DEFAULT_ANNOTATION_MARKER_RADIUS = 2.0
MANUAL_CENTER_LAYER_NAME = "manual cell centers"
ANNOTATION_CENTER_LAYER_NAME = "reference annotation centers"
GALLERY_GT_LAYER_NAME = "ground truth cell centers"
GALLERY_CELLS_CENTER_LAYER_NAME = "cells.csv result centers"
GALLERY_CELLS_RING_LAYER_NAME = "cells.csv 3D ellipsoid outlines"
SEGMENTATION_GT_LAYER_NAME = "segmentation GT outlines"
LEGACY_FINALIZED_CENTER_LAYER_NAME = "finalized cell centers"
FINE_SHAPE_LAYER_NAME = "FineShape 3D cell topology"
FINE_SHAPE_SURFACE_LAYER_NAME = "FineShape 3D triangle surface"
DIAGNOSTIC_SELECTION_LAYER_NAME = "diagnostic selection"
DIAGNOSTIC_LABELLED_LAYER_NAME = "diagnostic labelled cells"
DIAGNOSTIC_NUMBER_LAYER_NAME = "diagnostic cell numbers"
DIAGNOSTIC_SPHERE_LAYER_NAME = "diagnostic center spheres"


@lru_cache(maxsize=4)
def unit_sphere_mesh(subdivisions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Unit sphere as (vertices, faces), by subdividing an octahedron.

    Real triangles, because a Points marker cannot be this. Points are drawn
    as GL point sprites and this machine reports
    GL_ALIASED_POINT_SIZE_RANGE = (1, 64), so a dot stops growing at 64 device
    pixels no matter what size or zoom asks for. A mesh has no such ceiling.
    """

    verts = np.array(
        [
            (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            (0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
            (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5),
        ],
        dtype=np.int64,
    )
    for _ in range(max(0, int(subdivisions))):
        midpoints: dict[tuple[int, int], int] = {}
        vert_list = list(verts)

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key not in midpoints:
                middle = (vert_list[a] + vert_list[b]) / 2.0
                norm = np.linalg.norm(middle)
                vert_list.append(middle / norm if norm else middle)
                midpoints[key] = len(vert_list) - 1
            return midpoints[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        verts = np.asarray(vert_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)
    return verts, faces
TIFF_EXTENSIONS = {".tif", ".tiff"}
NAPARI_CLIPBOARD_IMAGE_ACTION_ID = "napari.window.file._image_from_clipboard"
SEQUENCE_CACHE_SIZE = 4
SEQUENCE_CACHE_BUDGET_BYTES = 256 * 1024 * 1024
GALLERY_GT_CACHE_SIZE = 128
GALLERY_GT_CACHE_BUDGET_BYTES = 512 * 1024 * 1024
GALLERY_GT_MIN_FREE_HEADROOM_BYTES = 1536 * 1024 * 1024
GALLERY_RING_CACHE_FRAMES = 6
SEQUENCE_PLAY_INTERVAL_MS = 200
SEQUENCE_LOAD_DEBOUNCE_MS = 35
SEQUENCE_PREVIEW_CACHE_SIZE = 128
SEQUENCE_PREVIEW_CACHE_BUDGET_BYTES = 128 * 1024 * 1024
SEQUENCE_PREVIEW_PREFETCH_COUNT = 3
SEQUENCE_PREVIEW_LAYER_NAME = "sequence playback preview"
INITIALIZER_RECOVERY_VERSION = 1
# Keep drag and rotation drawing on the fast path.  Edits become dirty right
# away, then the small recovery JSON is written once interaction has been idle
# briefly instead of being written for every mouse-move event.
INITIALIZER_RECOVERY_DEBOUNCE_MS = 2000
AUTO_CONFIG_SETTINGS_KEY = "initial_state/last_auto_config"
AUTO_CONFIG_HISTORY_SETTINGS_KEY = "initial_state/recent_auto_configs"
RECENT_TIFF_SETTINGS_KEY = "initial_state/recent_tiff_sources"
RECENT_TIFF_LIMIT = 8
DROSOPHILA_ANNOTATION_SETTINGS_KEY = "initial_state/drosophila_annotation_source"
DROSOPHILA_DEFAULT_ANNOTATION_SOURCE = (
    paths.data_root()
    / "In_Use"
    / "Developing Drosophila Melanogaster embryo 7.08G"
    / "01_GT"
    / "TRA"
    / "man_track.txt"
)


@dataclass(frozen=True)
class FineTopologyPrototypeSpec:
    """Studio-only settings for the opt-in topology review layers."""

    name: str
    signal_sigma: float
    background_sigma: float
    high_percentile: float
    low_percentile: float
    anchor_distance: float
    boundary_detail_distance: float
    min_high_voxels: int
    min_far_voxels: int
    min_far_linearity: float
    connectivity_mode: str
    axial_margin_voxels: float
    z_scale: float
    v2_enabled: bool
    center_only_enabled: bool
    soft_bound_v5_enabled: bool
    # Multi-instance segmentation is a separate, default-off path. It never
    # changes the frozen A549 V1-V5 scripts or the validated Cell Lumen CSV.
    multi_instance_enabled: bool
    competitive_ownership_enabled: bool
    reconciliation_enabled: bool
    reconciliation_diagnostic_only: bool
    reconciliation_apply_enabled: bool
    reconciliation_min_evidence_iou: float
    reconciliation_min_evidence_containment: float
    irregular_support_sidecar_enabled: bool
    irregular_support_halo_completion_enabled: bool
    shrinkable_ellipsoid_upper_bound_scale: float
    use_viewer_voxel_spacing: bool
    local_density_radius: int
    min_lateral_support_voxels: int
    strong_local_min_high_voxels: int
    strong_local_min_high_fraction: float
    max_weak_distance: float
    cross_z_radius: int
    cross_z_min_overlap: float
    cross_z_min_high_voxels: int
    cross_z_min_high_fraction: float
    cross_z_min_correlation: float
    cross_z_min_axial_profile_fraction: float
    cross_z_max_centroid_shift: float
    cross_z_min_area_ratio: float
    cross_z_max_area_ratio: float
    center_body_close_radius_pixels: int
    center_body_min_slice_area: int
    center_body_seed_tolerance_pixels: float
    center_body_propagation_dilation_pixels: int
    center_body_min_overlap: float
    center_body_min_area_ratio: float
    center_body_max_area_ratio: float
    center_body_min_axial_evidence_fraction: float
    # A weak center Z slice must not make one late-frame candidate discard an
    # otherwise complete multi-instance result. This retry remains default-off
    # and changes only the axial gate after that exact candidate failure.
    candidate_axial_seed_fallback_enabled: bool
    candidate_axial_seed_fallback_fraction: float
    # A frame-wide contrast percentile can be dominated by a remote camera
    # edge in low-quality data. This separate retry measures thresholds only
    # inside the candidate PCA neighborhood and remains default-off.
    candidate_local_evidence_fallback_enabled: bool
    candidate_local_evidence_roi_scale: float
    candidate_local_evidence_low_percentile: float
    candidate_local_evidence_high_percentile: float
    candidate_local_evidence_min_positive_voxels: int
    candidate_local_evidence_min_slice_area_fraction: float
    # Underfilled candidates may descend one finite evidence ladder using only
    # their own occupancy, leakage and overlap ratios. The controller remains
    # default-off and receives no dataset name or annotation input.
    candidate_adaptive_evidence_controller_enabled: bool
    candidate_adaptive_evidence_target_prior_occupancy: float
    candidate_adaptive_evidence_min_occupancy_gain: float
    candidate_adaptive_evidence_max_shell_leakage: float
    candidate_adaptive_evidence_min_interior_contrast_support: float
    candidate_adaptive_evidence_max_added_neighbor_overlap: float
    # If a known measured-body gate still rejects one valid detector row, this
    # separate last-resort switch can preserve that candidate with an audited,
    # low-confidence rotated PCA proposal. It is never enabled implicitly.
    candidate_safe_geometry_fallback_enabled: bool
    candidate_safe_geometry_fallback_scale: float
    # Some bright bodies have dim rims with negative local contrast. This
    # separate default-off pass measures a candidate-local raw histogram and
    # may complete only the original PCA-bounded body.
    candidate_raw_intensity_completion_enabled: bool
    candidate_raw_intensity_completion_xy_sigma: float
    candidate_raw_intensity_completion_z_sigma: float
    candidate_raw_intensity_completion_prior_scale: float
    candidate_raw_intensity_completion_shell_scale: float
    candidate_raw_intensity_completion_close_radius_pixels: int
    # A final-instance axial area profile may reveal weak PCA tail slices. This
    # GT-blind Otsu cleanup remains a separate default-off option.
    ownership_axial_tail_trim_enabled: bool
    # The triangle rule sits above a crowded embryo's real membrane, so matched
    # cells came out about fourteen percent too small. These default-off
    # options let the completion use each candidate's own core to halo half
    # maximum instead, and round the artificial flat cap on the two end slices.
    candidate_raw_intensity_completion_half_max_enabled: bool
    candidate_raw_intensity_completion_half_max_fraction: float
    candidate_raw_intensity_completion_core_percentile: float
    candidate_raw_intensity_completion_background_percentile: float
    ownership_axial_taper_enabled: bool
    ownership_axial_taper_all_slices: bool
    candidate_adaptive_evidence_core_quality_gate_enabled: bool
    # A watershed can cut one irregular cell into several centers. This
    # default off switch puts every candidate sharing one connected bright
    # body into a single instance, with no shape assumption.
    reconciliation_connected_body_enabled: bool
    surface_enabled: bool
    surface_step_size: int
    surface_show_labels: bool
    surface_wireframe_enabled: bool
    surface_min_component_voxels: int
    surface_subvoxel_enabled: bool
    surface_z_upsample_factor: int
    surface_subvoxel_interpolation_order: int
    surface_body_smoothing_microns: float
    surface_protrusion_smoothing_microns: float
    surface_automatic_body_curvature_enabled: bool
    surface_body_upper_bound_intersection_enabled: bool
    # This separate, default-off display path refines each integer instance in
    # isolation. It never rewrites the scientific label TIFF or candidate CSV.
    multi_instance_surface_subvoxel_v2_enabled: bool
    multi_instance_surface_continuous_bound_v3_enabled: bool
    multi_instance_surface_evidence_only_enabled: bool
    multi_instance_surface_z_upsample_factor: int
    multi_instance_surface_interpolation_order: int
    multi_instance_surface_smoothing_microns: float


@dataclass(frozen=True)
class FineTopologySurfaceMesh:
    """Physical-space triangle mesh plus review diagnostics."""

    vertices: np.ndarray
    faces: np.ndarray
    values: np.ndarray
    method: str
    z_upsample_factor: int
    automatic_body_curvature_used: bool


@dataclass(frozen=True)
class FineTopologyContinuousBoundV3Sidecar:
    """Validated compact operands for the display-only continuous V3 mesh."""

    rois: np.ndarray
    evidence_shapes: np.ndarray
    evidence_offsets: np.ndarray
    evidence_packed: np.ndarray
    geometry: np.ndarray
    group_label_ids: np.ndarray
    group_offsets: np.ndarray
    group_source_positions: np.ndarray
    z_scale: float
    upper_bound_scale: float
    format_version: int
    evidence_only_flags: np.ndarray
    raw_intensity_flags: np.ndarray
    raw_thresholds: np.ndarray
    raw_backgrounds: np.ndarray
    raw_xy_sigma: float
    raw_z_sigma: float


def _fine_topology_surface_spacing(spacing: Iterable[float]) -> np.ndarray:
    values = np.asarray(tuple(float(value) for value in spacing), dtype=np.float64)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError(
            "FineShape surface spacing must contain three positive finite ZYX values."
        )
    return values


def _fine_topology_signed_distance(
    mask: np.ndarray,
    spacing: np.ndarray,
    smoothing_microns: float,
) -> np.ndarray:
    """Return a physical signed distance with positive values inside the mask."""

    from scipy.ndimage import distance_transform_edt, gaussian_filter

    binary = np.asarray(mask, dtype=bool)
    # Padding gives distance_transform_edt an explicit exterior even when an
    # experimental mask touches a TIFF boundary.  The padding is removed again
    # before meshing, so this never changes the saved scientific mask.
    padded = np.pad(binary, 1, mode="constant")
    inside = distance_transform_edt(padded, sampling=tuple(spacing))[1:-1, 1:-1, 1:-1]
    outside = distance_transform_edt(~padded, sampling=tuple(spacing))[1:-1, 1:-1, 1:-1]
    field = inside - outside
    if smoothing_microns > 0.0:
        sigma = np.asarray([smoothing_microns] * 3, dtype=np.float64) / spacing
        field = gaussian_filter(field, sigma=tuple(sigma), mode="nearest")
    return np.asarray(field, dtype=np.float32)


def _fine_topology_resample_z(
    field: np.ndarray,
    factor: int,
    interpolation_order: int,
) -> np.ndarray:
    """Interpolate between measured Z centers without changing XY sampling."""

    if factor <= 1 or field.shape[0] <= 1:
        return np.asarray(field, dtype=np.float32)
    from scipy.ndimage import zoom

    # (Z - 1) * factor + 1 preserves the first and last measured slice centers.
    # scipy.zoom maps those endpoints exactly when grid_mode is false.  This
    # avoids the half-voxel origin drift produced by a simple Z repeat.
    target_z = (int(field.shape[0]) - 1) * int(factor) + 1
    zoom_ratio = float(target_z) / float(field.shape[0])
    refined = zoom(
        field,
        zoom=(zoom_ratio, 1.0, 1.0),
        order=int(interpolation_order),
        mode="nearest",
        prefilter=interpolation_order > 1,
        grid_mode=False,
    )
    if refined.shape[0] != target_z:
        # The ratio above normally gives the exact requested count.  Keeping a
        # deterministic trim here protects physical coordinates across scipy
        # versions that round an almost-integer output size differently.
        refined = refined[:target_z]
        if refined.shape[0] < target_z:
            refined = np.pad(
                refined,
                ((0, target_z - refined.shape[0]), (0, 0), (0, 0)),
                mode="edge",
            )
    return np.asarray(refined, dtype=np.float32)


def _fine_topology_smooth_raw_intensity(
    raw: np.ndarray,
    xy_sigma: float,
    z_sigma: float,
) -> np.ndarray:
    """Reproduce the detector's anisotropic raw blur for a display surface."""

    volume = np.asarray(raw)
    if xy_sigma > 0.0:
        try:
            import cv2
        except (ImportError, ValueError):
            # The Napari runtime deliberately stays small and may not bundle
            # OpenCV even though the separate FineTopology worker does.  Keep
            # the display path usable by reproducing OpenCV's auto-sized
            # float Gaussian kernel and BORDER_REPLICATE with scipy.  This is
            # a numerical fallback only; it does not change the image-derived
            # threshold saved by the detector-side worker.
            smoothed_xy = _fine_topology_gaussian_blur_xy_without_cv2(
                volume,
                float(xy_sigma),
            )
        else:
            smoothed_xy = np.stack([
                cv2.GaussianBlur(
                    raw_slice.astype(np.float32),
                    (0, 0),
                    float(xy_sigma),
                    float(xy_sigma),
                    borderType=cv2.BORDER_REPLICATE,
                )
                for raw_slice in volume
            ])
    else:
        smoothed_xy = volume.astype(np.float32)
    if z_sigma <= 0.0 or volume.shape[0] <= 1:
        return smoothed_xy

    radius = max(1, int(np.ceil(4.0 * float(z_sigma))))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * np.square(offsets / float(z_sigma)))
    weights /= np.sum(weights)
    padded = np.pad(
        smoothed_xy,
        ((radius, radius), (0, 0), (0, 0)),
        mode="reflect" if volume.shape[0] > 1 else "edge",
    )
    smoothed = np.zeros_like(smoothed_xy, dtype=np.float32)
    for offset, weight in enumerate(weights):
        smoothed += np.float32(weight) * padded[offset:offset + volume.shape[0]]
    return smoothed


def _fine_topology_gaussian_blur_xy_without_cv2(
    raw: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Match OpenCV's float GaussianBlur auto kernel without importing cv2."""

    from scipy.ndimage import correlate1d

    volume = np.asarray(raw, dtype=np.float32)
    sigma_value = float(sigma)
    if not math.isfinite(sigma_value) or sigma_value <= 0.0:
        return volume.copy()
    # OpenCV chooses cvRound(sigma * 4 * 2 + 1) | 1 for float input when
    # ksize=(0, 0). np.rint uses the same nearest-even tie behavior here.
    kernel_size = max(1, int(np.rint(sigma_value * 8.0 + 1.0)) | 1)
    radius = kernel_size // 2
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * np.square(offsets / sigma_value))
    kernel /= np.sum(kernel)
    blurred = correlate1d(
        volume,
        kernel,
        axis=2,
        mode="nearest",
        output=np.float32,
    )
    blurred = correlate1d(
        blurred,
        kernel,
        axis=1,
        mode="nearest",
        output=np.float32,
    )
    return np.asarray(blurred, dtype=np.float32)


def _fine_topology_automatic_ellipsoid_field(
    body_mask: np.ndarray,
    spacing: np.ndarray,
    z_upsample_factor: int,
) -> np.ndarray | None:
    """Recover a continuous ellipsoid from the automatically detected body mask.

    The body mask was created by Cell Lumen without the manual initial CSV.  A
    physical moment fit reconstructs that same automatic body between sparse Z
    slices; it does not introduce a fixed A549 radius or a manual size prior.
    """

    coordinates = np.argwhere(np.asarray(body_mask, dtype=bool))
    if len(coordinates) < 32:
        return None
    physical = coordinates.astype(np.float64) * spacing[None, :]
    center = physical.mean(axis=0)
    centered = physical - center[None, :]
    covariance = centered.T @ centered / float(len(centered))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if not np.isfinite(eigenvalues).all() or float(eigenvalues.min()) <= 1e-9:
        return None

    # For a uniformly filled ellipsoid, covariance eigenvalues equal a^2 / 5.
    # Matching the detected body volume removes the small scale bias caused by
    # fitting a continuous surface to discrete voxel centers.
    radii = np.sqrt(5.0 * eigenvalues)
    detected_volume = float(len(coordinates)) * float(np.prod(spacing))
    fitted_volume = 4.0 * math.pi * float(np.prod(radii)) / 3.0
    if fitted_volume <= 0.0 or not math.isfinite(fitted_volume):
        return None
    radii *= (detected_volume / fitted_volume) ** (1.0 / 3.0)
    if not np.isfinite(radii).all() or float(radii.min()) <= 0.0:
        return None

    source_shape = np.asarray(body_mask.shape, dtype=np.int64)
    refined_z = (int(source_shape[0]) - 1) * int(z_upsample_factor) + 1
    z_coordinates = (
        np.arange(refined_z, dtype=np.float64)
        * float(spacing[0])
        / float(z_upsample_factor)
    )
    y_coordinates = np.arange(source_shape[1], dtype=np.float64) * float(spacing[1])
    x_coordinates = np.arange(source_shape[2], dtype=np.float64) * float(spacing[2])
    delta_y = y_coordinates[:, None] - center[1]
    delta_x = x_coordinates[None, :] - center[2]
    plane_terms = [
        eigenvectors[1, axis] * delta_y + eigenvectors[2, axis] * delta_x
        for axis in range(3)
    ]
    field = np.empty(
        (refined_z, int(source_shape[1]), int(source_shape[2])),
        dtype=np.float32,
    )
    distance_scale = float(radii.min())
    for z_index, z_coordinate in enumerate(z_coordinates):
        quadratic = np.zeros(field.shape[1:], dtype=np.float64)
        delta_z = z_coordinate - center[0]
        for axis in range(3):
            local = plane_terms[axis] + eigenvectors[0, axis] * delta_z
            quadratic += np.square(local / radii[axis])
        # This is an approximate signed physical distance.  Its zero set is
        # the fitted ellipsoid, which is all Marching Cubes needs for geometry.
        field[z_index] = distance_scale * (1.0 - np.sqrt(quadratic))
    return field


def build_fine_topology_surface_mesh(
    union_mask: np.ndarray,
    spacing: Iterable[float],
    *,
    step_size: int = 1,
    subvoxel_enabled: bool = False,
    z_upsample_factor: int = 1,
    interpolation_order: int = 1,
    body_smoothing_microns: float = 0.0,
    protrusion_smoothing_microns: float = 0.0,
    automatic_body_curvature_enabled: bool = False,
    body_upper_bound_intersection_enabled: bool = False,
    body_mask: np.ndarray | None = None,
    protrusion_mask: np.ndarray | None = None,
    body_evidence_mask: np.ndarray | None = None,
    body_upper_bound_mask: np.ndarray | None = None,
) -> FineTopologySurfaceMesh:
    """Build either the frozen direct mesh or an opt-in subvoxel review mesh.

    The returned vertices already use physical ZYX coordinates.  The function
    never mutates or writes the input masks; subvoxel interpolation only affects
    the independent Surface layer used for visual inspection.
    """

    from skimage.measure import marching_cubes

    binary_union = np.asarray(union_mask, dtype=bool)
    if binary_union.ndim != 3 or min(binary_union.shape) < 2:
        raise ValueError(
            f"FineShape surface mask must be a 3D stack with size >= 2, found {binary_union.shape}."
        )
    if not np.any(binary_union):
        raise ValueError("FineShape surface mask contains no foreground voxels.")
    physical_spacing = _fine_topology_surface_spacing(spacing)
    safe_step_size = max(1, int(step_size))

    if not subvoxel_enabled:
        padded = np.pad(binary_union.astype(np.float32), 1, mode="constant")
        vertices, faces, _normals, values = marching_cubes(
            padded,
            level=0.5,
            spacing=tuple(float(value) for value in physical_spacing),
            step_size=safe_step_size,
            allow_degenerate=False,
        )
        vertices -= physical_spacing[None, :]
        return FineTopologySurfaceMesh(
            vertices=np.asarray(vertices, dtype=np.float32),
            faces=np.asarray(faces, dtype=np.int32),
            values=np.asarray(values, dtype=np.float32),
            method="direct_binary_marching_cubes",
            z_upsample_factor=1,
            automatic_body_curvature_used=False,
        )

    safe_factor = min(16, max(1, int(z_upsample_factor)))
    safe_order = min(3, max(1, int(interpolation_order)))
    body_smoothing = max(0.0, float(body_smoothing_microns))
    protrusion_smoothing = max(0.0, float(protrusion_smoothing_microns))

    valid_body: np.ndarray | None = None
    if body_mask is not None:
        candidate = np.asarray(body_mask, dtype=bool)
        if candidate.shape != binary_union.shape:
            raise ValueError(
                f"FineShape body mask shape {candidate.shape} does not match union {binary_union.shape}."
            )
        candidate &= binary_union
        if np.any(candidate):
            valid_body = candidate

    valid_protrusions: np.ndarray | None = None
    if protrusion_mask is not None:
        candidate = np.asarray(protrusion_mask, dtype=bool)
        if candidate.shape != binary_union.shape:
            raise ValueError(
                "FineShape protrusion mask shape "
                f"{candidate.shape} does not match union {binary_union.shape}."
            )
        candidate &= binary_union
        if np.any(candidate):
            valid_protrusions = candidate

    valid_body_evidence: np.ndarray | None = None
    valid_body_upper_bound: np.ndarray | None = None
    if body_upper_bound_intersection_enabled:
        # V5 needs the two original operands of its implicit intersection.
        # Never clip either operand to union_mask here: doing so converts the
        # continuous min(field_evidence, field_ellipsoid) operation back into
        # a hard binary intersection and recreates broad flat Z end caps.
        if body_evidence_mask is None or body_upper_bound_mask is None:
            raise ValueError(
                "FineShape shrinkable body surface requires both "
                "body_evidence_mask and body_upper_bound_mask."
            )
        evidence_candidate = np.asarray(body_evidence_mask, dtype=bool)
        upper_bound_candidate = np.asarray(body_upper_bound_mask, dtype=bool)
        if evidence_candidate.shape != binary_union.shape:
            raise ValueError(
                "FineShape body evidence mask shape "
                f"{evidence_candidate.shape} does not match union {binary_union.shape}."
            )
        if upper_bound_candidate.shape != binary_union.shape:
            raise ValueError(
                "FineShape body upper bound mask shape "
                f"{upper_bound_candidate.shape} does not match union {binary_union.shape}."
            )
        if not np.any(evidence_candidate):
            raise ValueError("FineShape body evidence mask contains no foreground voxels.")
        if not np.any(upper_bound_candidate):
            raise ValueError("FineShape body upper bound mask contains no foreground voxels.")
        valid_body_evidence = evidence_candidate
        valid_body_upper_bound = upper_bound_candidate

    if valid_body is not None:
        # Preserve any union evidence not named by the companion masks.  This
        # avoids losing a real branch because an older prototype wrote only a
        # body mask and union mask.
        residual = binary_union & ~valid_body
        if valid_protrusions is not None:
            residual &= ~valid_protrusions
            valid_protrusions = valid_protrusions | residual
        elif np.any(residual):
            valid_protrusions = residual

    fields: list[np.ndarray] = []
    automatic_body_used = False
    body_upper_bound_intersection_used = False
    if body_upper_bound_intersection_enabled:
        assert valid_body_evidence is not None
        assert valid_body_upper_bound is not None
        evidence_field = _fine_topology_signed_distance(
            valid_body_evidence,
            physical_spacing,
            body_smoothing,
        )
        evidence_field = _fine_topology_resample_z(
            evidence_field,
            safe_factor,
            safe_order,
        )
        upper_bound_field = _fine_topology_automatic_ellipsoid_field(
            valid_body_upper_bound,
            physical_spacing,
            safe_factor,
        )
        if upper_bound_field is None:
            raise ValueError(
                "FineShape body upper bound is too small or degenerate for a "
                "continuous automatic ellipsoid field."
            )
        # Positive values mean inside. The minimum is therefore the implicit
        # intersection: measured evidence may carve any inward concavity, but
        # the main body can never cross the automatic ellipsoid upper bound.
        # Protrusions are combined separately below with maximum, so validated
        # thin branches remain free to extend outside the main body bound.
        fields.append(np.minimum(upper_bound_field, evidence_field))
        automatic_body_used = True
        body_upper_bound_intersection_used = True
        if valid_protrusions is not None:
            protrusion_field = _fine_topology_signed_distance(
                valid_protrusions,
                physical_spacing,
                protrusion_smoothing,
            )
            fields.append(
                _fine_topology_resample_z(
                    protrusion_field,
                    safe_factor,
                    safe_order,
                )
            )
    elif valid_body is not None:
        body_field = None
        if automatic_body_curvature_enabled:
            body_field = _fine_topology_automatic_ellipsoid_field(
                valid_body,
                physical_spacing,
                safe_factor,
            )
            automatic_body_used = body_field is not None
        if body_field is None:
            body_field = _fine_topology_signed_distance(
                valid_body,
                physical_spacing,
                body_smoothing,
            )
            body_field = _fine_topology_resample_z(
                body_field,
                safe_factor,
                safe_order,
            )
        fields.append(body_field)
        if valid_protrusions is not None:
            protrusion_field = _fine_topology_signed_distance(
                valid_protrusions,
                physical_spacing,
                protrusion_smoothing,
            )
            fields.append(
                _fine_topology_resample_z(
                    protrusion_field,
                    safe_factor,
                    safe_order,
                )
            )
    else:
        union_field = _fine_topology_signed_distance(
            binary_union,
            physical_spacing,
            body_smoothing,
        )
        fields.append(
            _fine_topology_resample_z(
                union_field,
                safe_factor,
                safe_order,
            )
        )

    field = np.maximum.reduce(fields)
    refined_spacing = physical_spacing.copy()
    refined_spacing[0] /= float(safe_factor)
    # A negative scalar border closes the zero set.  It exists only in memory
    # and is removed from the returned physical coordinates after meshing.
    outside_value = min(float(field.min()), -float(refined_spacing.max()))
    padded_field = np.pad(
        field,
        1,
        mode="constant",
        constant_values=outside_value,
    )
    vertices, faces, _normals, values = marching_cubes(
        padded_field,
        level=0.0,
        spacing=tuple(float(value) for value in refined_spacing),
        step_size=safe_step_size,
        allow_degenerate=False,
    )
    vertices -= refined_spacing[None, :]
    return FineTopologySurfaceMesh(
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        values=np.asarray(values, dtype=np.float32),
        method=(
            "subvoxel_evidence_intersect_automatic_upper_bound"
            if body_upper_bound_intersection_used
            else (
                "subvoxel_automatic_body_plus_signed_distance"
                if automatic_body_used
                else "subvoxel_signed_distance"
            )
        ),
        z_upsample_factor=safe_factor,
        automatic_body_curvature_used=automatic_body_used,
    )


def _fine_topology_instance_subvoxel_surface_mesh(
    mask: np.ndarray,
    spacing: np.ndarray,
    *,
    step_size: int,
    z_upsample_factor: int,
    interpolation_order: int,
    smoothing_microns: float,
) -> FineTopologySurfaceMesh:
    """Build one display-only mesh from a physical signed-distance field."""

    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    safe_factor = min(16, max(1, int(z_upsample_factor)))
    safe_order = min(3, max(1, int(interpolation_order)))
    safe_step_size = max(1, int(step_size))
    smoothing = float(smoothing_microns)
    if not math.isfinite(smoothing) or smoothing < 0.0:
        raise ValueError(
            "FineShape multi-instance surface smoothing must be finite and nonnegative."
        )

    # Distance values are measured in physical units before interpolation. This
    # prevents a sparse Z index from being treated like one high-resolution XY
    # pixel and keeps the derived surface calibrated to acquisition spacing.
    field = _fine_topology_signed_distance(mask, spacing, 0.0)
    field = _fine_topology_resample_z(field, safe_factor, safe_order)
    refined_spacing = spacing.copy()
    refined_spacing[0] /= float(safe_factor)
    if smoothing > 0.0:
        # Smoothing occurs after Z refinement so the same physical sigma is used
        # along every axis. It changes only this in-memory display field; the
        # integer instance_labels TIFF and ownership decisions remain untouched.
        sigma = np.asarray([smoothing] * 3, dtype=np.float64) / refined_spacing
        field = gaussian_filter(field, sigma=tuple(sigma), mode="nearest")

    outside_value = min(float(field.min()), -float(refined_spacing.max()))
    padded_field = np.pad(
        field,
        1,
        mode="constant",
        constant_values=outside_value,
    )
    vertices, faces, _normals, values = marching_cubes(
        padded_field,
        level=0.0,
        spacing=tuple(float(value) for value in refined_spacing),
        step_size=safe_step_size,
        allow_degenerate=False,
    )
    vertices -= refined_spacing[None, :]
    return FineTopologySurfaceMesh(
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        values=np.asarray(values, dtype=np.float32),
        method="per_instance_subvoxel_signed_distance_marching_cubes",
        z_upsample_factor=safe_factor,
        automatic_body_curvature_used=False,
    )


def load_fine_topology_continuous_bound_v3_sidecar(
    path: Path,
    volume_shape: Iterable[int],
    expected_label_ids: Iterable[int],
) -> FineTopologyContinuousBoundV3Sidecar:
    """Load the fixed numeric NPZ protocol without allowing pickle payloads."""

    base_keys = {
        "format_version",
        "rois",
        "evidence_shapes",
        "evidence_offsets",
        "evidence_packed",
        "geometry",
        "group_label_ids",
        "group_offsets",
        "group_source_positions",
        "z_scale",
        "upper_bound_scale",
    }
    version_two_keys = {
        "evidence_only_flags",
        "raw_intensity_flags",
        "raw_thresholds",
        "raw_backgrounds",
        "raw_xy_sigma",
        "raw_z_sigma",
    }
    # NPZ is a ZIP container. Check declared uncompressed sizes before numpy
    # materializes any member so a damaged or substituted sidecar cannot turn
    # a small compressed file into an unbounded allocation inside Studio.
    sidecar_path = Path(path)
    try:
        if sidecar_path.stat().st_size > 256 * 1024 * 1024:
            raise ValueError("FineShape V3 sidecar exceeds 256 MiB on disk.")
        with zipfile.ZipFile(sidecar_path) as container:
            members = container.infolist()
            member_names = [member.filename for member in members]
            if len(member_names) != len(set(member_names)):
                raise ValueError("FineShape V3 sidecar contains duplicate ZIP members.")
            total_uncompressed = sum(member.file_size for member in members)
            if total_uncompressed > 256 * 1024 * 1024:
                raise ValueError(
                    "FineShape V3 sidecar exceeds 256 MiB after decompression."
                )
            if any(member.file_size > 128 * 1024 * 1024 for member in members):
                raise ValueError(
                    "FineShape V3 sidecar contains an array larger than 128 MiB."
                )
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Cannot inspect FineShape V3 sidecar {path}: {exc}") from exc
    try:
        archive = np.load(sidecar_path, allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Cannot read FineShape V3 sidecar {path}: {exc}") from exc
    with archive:
        found_keys = set(archive.files)
        if found_keys not in (base_keys, base_keys | version_two_keys):
            expected = (
                base_keys | version_two_keys
                if found_keys & version_two_keys
                else base_keys
            )
            missing = sorted(expected - found_keys)
            extra = sorted(found_keys - expected)
            raise ValueError(
                f"FineShape V3 sidecar keys mismatch; missing={missing}, extra={extra}."
            )
        arrays = {name: np.asarray(archive[name]) for name in found_keys}

    for name, array in arrays.items():
        if array.dtype.hasobject:
            raise ValueError(f"FineShape V3 sidecar array {name} must not contain objects.")

    version = arrays["format_version"]
    if version.ndim != 0 or not np.issubdtype(version.dtype, np.integer):
        raise ValueError("FineShape V3 sidecar format_version must be an integer scalar.")
    format_version = int(version)
    if format_version == 1 and arrays.keys() & version_two_keys:
        raise ValueError("FineShape V3 version 1 must not contain version 2 fields.")
    if format_version == 2 and not version_two_keys.issubset(arrays.keys()):
        raise ValueError("FineShape V3 version 2 requires all adaptive evidence fields.")
    if format_version not in (1, 2):
        raise ValueError("FineShape V3 sidecar format_version must be 1 or 2.")

    shape = np.asarray(tuple(volume_shape), dtype=np.int64)
    if shape.shape != (3,) or np.any(shape < 2):
        raise ValueError(f"FineShape V3 volume shape must be three values >= 2, found {shape}.")

    rois = arrays["rois"]
    evidence_shapes = arrays["evidence_shapes"]
    geometry = arrays["geometry"]
    if not np.issubdtype(rois.dtype, np.integer) or rois.ndim != 2 or rois.shape[1:] != (6,):
        raise ValueError("FineShape V3 rois must be an N by 6 integer array.")
    source_count = int(rois.shape[0])
    if source_count == 0:
        raise ValueError("FineShape V3 sidecar contains no sources.")
    if (
        not np.issubdtype(evidence_shapes.dtype, np.integer)
        or evidence_shapes.shape != (source_count, 3)
    ):
        raise ValueError("FineShape V3 evidence_shapes must be an N by 3 integer array.")
    if geometry.shape != (source_count, 9) or not np.issubdtype(geometry.dtype, np.number):
        raise ValueError("FineShape V3 geometry must be an N by 9 numeric array.")
    geometry = np.asarray(geometry, dtype=np.float64)
    if not np.isfinite(geometry).all() or np.any(geometry[:, 3:6] <= 0.0):
        raise ValueError("FineShape V3 geometry must be finite with positive radii.")
    if format_version == 1:
        evidence_only_flags = np.zeros(source_count, dtype=bool)
        raw_intensity_flags = np.zeros(source_count, dtype=bool)
        raw_thresholds = np.full(source_count, np.nan, dtype=np.float64)
        raw_backgrounds = np.full(source_count, np.nan, dtype=np.float64)
        raw_xy_sigma = 0.0
        raw_z_sigma = 0.0
    else:
        raw_flags = arrays["evidence_only_flags"]
        if (
            raw_flags.shape != (source_count,)
            or raw_flags.dtype != np.uint8
            or np.any((raw_flags != 0) & (raw_flags != 1))
        ):
            raise ValueError(
                "FineShape V3 evidence_only_flags must be N uint8 values in {0, 1}."
            )
        evidence_only_flags = np.asarray(raw_flags, dtype=bool)
        raw_surface_flags = arrays["raw_intensity_flags"]
        if (
            raw_surface_flags.shape != (source_count,)
            or raw_surface_flags.dtype != np.uint8
            or np.any((raw_surface_flags != 0) & (raw_surface_flags != 1))
        ):
            raise ValueError(
                "FineShape V3 raw_intensity_flags must be N uint8 values in {0, 1}."
            )
        raw_intensity_flags = np.asarray(raw_surface_flags, dtype=bool)
        if np.any(raw_intensity_flags & ~evidence_only_flags):
            raise ValueError(
                "FineShape V3 raw-intensity sources must also be evidence-only sources."
            )
        raw_thresholds = np.asarray(arrays["raw_thresholds"], dtype=np.float64)
        raw_backgrounds = np.asarray(arrays["raw_backgrounds"], dtype=np.float64)
        if raw_thresholds.shape != (source_count,) or raw_backgrounds.shape != (source_count,):
            raise ValueError(
                "FineShape V3 raw thresholds/backgrounds must contain N numeric values."
            )
        if (
            np.any(~np.isfinite(raw_thresholds[raw_intensity_flags]))
            or np.any(~np.isfinite(raw_backgrounds[raw_intensity_flags]))
            or np.any(
                raw_thresholds[raw_intensity_flags]
                <= raw_backgrounds[raw_intensity_flags]
            )
            or np.any(~np.isnan(raw_thresholds[~raw_intensity_flags]))
            or np.any(~np.isnan(raw_backgrounds[~raw_intensity_flags]))
        ):
            raise ValueError(
                "FineShape V3 raw fields require threshold > background for enabled "
                "sources and NaN placeholders for disabled sources."
            )

        def nonnegative_scalar(name: str) -> float:
            value = arrays[name]
            if value.ndim != 0 or not np.issubdtype(value.dtype, np.number):
                raise ValueError(f"FineShape V3 {name} must be a numeric scalar.")
            result = float(value)
            if not math.isfinite(result) or result < 0.0:
                raise ValueError(f"FineShape V3 {name} must be finite and nonnegative.")
            return result

        raw_xy_sigma = nonnegative_scalar("raw_xy_sigma")
        raw_z_sigma = nonnegative_scalar("raw_z_sigma")

    rois = np.asarray(rois, dtype=np.int64)
    evidence_shapes = np.asarray(evidence_shapes, dtype=np.int64)
    lower = rois[:, (0, 2, 4)]
    upper = rois[:, (1, 3, 5)]
    if (
        np.any(lower < 0)
        or np.any(upper > shape[None, :])
        or np.any(lower >= upper)
        or not np.array_equal(upper - lower, evidence_shapes)
    ):
        raise ValueError("FineShape V3 ROI bounds and evidence shapes are inconsistent.")

    offsets = arrays["evidence_offsets"]
    packed = arrays["evidence_packed"]
    if (
        not np.issubdtype(offsets.dtype, np.integer)
        or offsets.shape != (source_count + 1,)
        or int(offsets[0]) != 0
        or np.any(np.diff(offsets) < 0)
    ):
        raise ValueError("FineShape V3 evidence_offsets must be monotonic N+1 integers from zero.")
    if packed.ndim != 1 or packed.dtype != np.uint8:
        raise ValueError("FineShape V3 evidence_packed must be a one dimensional uint8 array.")
    offsets = np.asarray(offsets, dtype=np.int64)
    if int(offsets[-1]) != int(packed.size):
        raise ValueError("FineShape V3 evidence_offsets do not cover evidence_packed exactly.")
    expected_bytes = (np.prod(evidence_shapes, axis=1, dtype=np.int64) + 7) // 8
    if not np.array_equal(np.diff(offsets), expected_bytes):
        raise ValueError("FineShape V3 each source must use independent big-endian bit padding.")

    label_ids = arrays["group_label_ids"]
    group_offsets = arrays["group_offsets"]
    source_positions = arrays["group_source_positions"]
    if (
        not np.issubdtype(label_ids.dtype, np.integer)
        or label_ids.ndim != 1
        or label_ids.size == 0
        or np.any(label_ids <= 0)
        or np.unique(label_ids).size != label_ids.size
    ):
        raise ValueError("FineShape V3 group_label_ids must contain unique positive integers.")
    group_count = int(label_ids.size)
    if (
        not np.issubdtype(group_offsets.dtype, np.integer)
        or group_offsets.shape != (group_count + 1,)
        or int(group_offsets[0]) != 0
        or np.any(np.diff(group_offsets) <= 0)
    ):
        raise ValueError("FineShape V3 every group must have one or more source positions.")
    if (
        not np.issubdtype(source_positions.dtype, np.integer)
        or source_positions.ndim != 1
        or int(group_offsets[-1]) != int(source_positions.size)
        or np.any(source_positions < 0)
        or np.any(source_positions >= source_count)
        or np.unique(source_positions).size != source_count
        or source_positions.size != source_count
    ):
        raise ValueError("FineShape V3 group sources must cover every source exactly once.")
    expected = np.sort(np.asarray(tuple(expected_label_ids), dtype=np.int64))
    if expected.ndim != 1 or not np.array_equal(np.sort(label_ids.astype(np.int64)), expected):
        raise ValueError("FineShape V3 groups do not exactly cover scientific label IDs.")

    def positive_scalar(name: str) -> float:
        value = arrays[name]
        if value.ndim != 0 or not np.issubdtype(value.dtype, np.number):
            raise ValueError(f"FineShape V3 {name} must be a numeric scalar.")
        result = float(value)
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError(f"FineShape V3 {name} must be finite and positive.")
        return result

    return FineTopologyContinuousBoundV3Sidecar(
        rois=rois,
        evidence_shapes=evidence_shapes,
        evidence_offsets=offsets,
        evidence_packed=np.asarray(packed, dtype=np.uint8),
        geometry=geometry,
        group_label_ids=np.asarray(label_ids, dtype=np.int64),
        group_offsets=np.asarray(group_offsets, dtype=np.int64),
        group_source_positions=np.asarray(source_positions, dtype=np.int64),
        z_scale=positive_scalar("z_scale"),
        upper_bound_scale=positive_scalar("upper_bound_scale"),
        format_version=format_version,
        evidence_only_flags=evidence_only_flags,
        raw_intensity_flags=raw_intensity_flags,
        raw_thresholds=raw_thresholds,
        raw_backgrounds=raw_backgrounds,
        raw_xy_sigma=raw_xy_sigma,
        raw_z_sigma=raw_z_sigma,
    )


def _fine_topology_v3_evidence(sidecar: FineTopologyContinuousBoundV3Sidecar, source: int) -> np.ndarray:
    """Decode one independently padded C-order evidence mask."""

    start = int(sidecar.evidence_offsets[source])
    stop = int(sidecar.evidence_offsets[source + 1])
    size = int(np.prod(sidecar.evidence_shapes[source], dtype=np.int64))
    bits = np.unpackbits(sidecar.evidence_packed[start:stop], bitorder="big")[:size]
    return bits.reshape(tuple(int(value) for value in sidecar.evidence_shapes[source])).astype(bool)


def _fine_topology_v3_rotation_matrix(angles: np.ndarray) -> np.ndarray:
    theta_x, theta_y, theta_z = (float(value) for value in angles)
    cx, sx = math.cos(theta_x), math.sin(theta_x)
    cy, sy = math.cos(theta_y), math.sin(theta_y)
    cz, sz = math.cos(theta_z), math.sin(theta_z)
    return np.asarray(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )


def _fine_topology_v3_score_field(
    geometry: np.ndarray,
    roi: np.ndarray,
    refined_shape: tuple[int, int, int],
    factor: int,
    z_scale: float,
    upper_bound_scale: float,
) -> np.ndarray:
    """Evaluate the detector's analytic rotated PCA score on a refined ROI."""

    z0, _z1, y0, _y1, x0, _x1 = (int(value) for value in roi)
    center_x, center_y, center_z = geometry[:3]
    radii = geometry[3:6] * float(upper_bound_scale)
    rotation = _fine_topology_v3_rotation_matrix(geometry[6:9])
    zz = z0 + np.arange(refined_shape[0], dtype=np.float64) / float(factor)
    yy = y0 + np.arange(refined_shape[1], dtype=np.float64)
    xx = x0 + np.arange(refined_shape[2], dtype=np.float64)
    delta_y = yy[:, None] - center_y
    delta_x = xx[None, :] - center_x
    plane_terms = [rotation[0, axis] * delta_x + rotation[1, axis] * delta_y for axis in range(3)]
    score = np.empty(refined_shape, dtype=np.float32)
    for z_index, z_coordinate in enumerate(zz):
        delta_z = (z_coordinate - center_z) * float(z_scale)
        quadratic = np.zeros(refined_shape[1:], dtype=np.float64)
        for axis in range(3):
            local = plane_terms[axis] + rotation[2, axis] * delta_z
            quadratic += np.square(local / radii[axis])
        score[z_index] = np.sqrt(quadratic)
    return score


def build_fine_topology_instance_continuous_bound_v3_surface_mesh(
    instance_labels: np.ndarray,
    spacing: Iterable[float],
    sidecar_path: Path,
    *,
    raw_intensity: np.ndarray | None = None,
    step_size: int = 1,
    z_upsample_factor: int = 4,
    interpolation_order: int = 1,
    smoothing_microns: float = 0.08,
) -> FineTopologySurfaceMesh:
    """Mesh continuous evidence/PCA intersections without changing label data."""

    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    labels = np.asarray(instance_labels)
    if labels.ndim != 3 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("FineShape V3 instance labels must be a 3D integer stack.")
    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0].astype(np.int64)
    if not label_ids.size:
        raise ValueError("FineShape V3 instance labels contain no positive IDs.")
    physical_spacing = _fine_topology_surface_spacing(spacing)
    factor = min(16, max(1, int(z_upsample_factor)))
    order = min(3, max(1, int(interpolation_order)))
    smoothing = float(smoothing_microns)
    if not math.isfinite(smoothing) or smoothing < 0.0:
        raise ValueError("FineShape V3 smoothing must be finite and nonnegative.")
    sidecar = load_fine_topology_continuous_bound_v3_sidecar(
        Path(sidecar_path), labels.shape, label_ids
    )
    smoothed_raw: np.ndarray | None = None
    if np.any(sidecar.raw_intensity_flags):
        if raw_intensity is None:
            raise ValueError(
                "FineShape V3 raw-intensity surface sources require the original volume."
            )
        source_raw = np.asarray(raw_intensity)
        if (
            source_raw.shape != labels.shape
            or not np.issubdtype(source_raw.dtype, np.number)
            or not np.isfinite(source_raw).all()
        ):
            raise ValueError(
                "FineShape V3 original volume must be finite numeric data matching labels."
            )
        smoothed_raw = _fine_topology_smooth_raw_intensity(
            source_raw,
            sidecar.raw_xy_sigma,
            sidecar.raw_z_sigma,
        )
    source_to_label = np.empty(len(sidecar.rois), dtype=np.int64)
    for group_index, label_id in enumerate(sidecar.group_label_ids):
        start = int(sidecar.group_offsets[group_index])
        stop = int(sidecar.group_offsets[group_index + 1])
        source_to_label[sidecar.group_source_positions[start:stop]] = int(label_id)

    def source_continuous_field(source: int) -> tuple[np.ndarray, np.ndarray]:
        """Build one compact source field and release it after its group."""

        evidence = _fine_topology_v3_evidence(sidecar, source)
        if bool(sidecar.raw_intensity_flags[source]):
            if smoothed_raw is None:  # guarded above; keeps type narrowing local
                raise RuntimeError("FineShape V3 raw intensity was not prepared.")
            roi = sidecar.rois[source]
            local_raw = smoothed_raw[
                int(roi[0]):int(roi[1]),
                int(roi[2]):int(roi[3]),
                int(roi[4]):int(roi[5]),
            ]
            threshold = float(sidecar.raw_thresholds[source])
            background = float(sidecar.raw_backgrounds[source])
            contrast_scale = max(
                threshold - background,
                np.finfo(np.float32).eps * max(abs(threshold), 1.0),
            )
            # Zero is the detector's image-derived halo threshold. The binary
            # support is used only as a connectivity guard: positive raw
            # islands that were not connected to this cell remain outside,
            # while the inside/outside magnitudes still place the Marching
            # Cubes crossing from the real core-to-halo intensity falloff.
            raw_field = (local_raw - np.float32(threshold)) / np.float32(
                contrast_scale
            )
            negative_epsilon = np.float32(-max(
                np.finfo(np.float32).eps,
                1.0e-4,
            ))
            raw_field = np.where(
                evidence,
                raw_field,
                np.minimum(raw_field, negative_epsilon),
            )
            raw_field *= np.float32(np.min(physical_spacing))
            evidence_field = _fine_topology_resample_z(raw_field, factor, order)
        else:
            evidence_field = _fine_topology_signed_distance(
                evidence, physical_spacing, 0.0
            )
            evidence_field = _fine_topology_resample_z(
                evidence_field, factor, order
            )
        score = _fine_topology_v3_score_field(
            sidecar.geometry[source],
            sidecar.rois[source],
            evidence_field.shape,
            factor,
            sidecar.z_scale,
            sidecar.upper_bound_scale,
        )
        if bool(sidecar.evidence_only_flags[source]):
            # The detector already validated this connected irregular/raw-halo
            # support. PCA remains a deterministic overlap score only; it is
            # no longer a shape gate that cuts a curved branch into a tile.
            return evidence_field, score
        xy_microns = 0.5 * float(physical_spacing[1] + physical_spacing[2])
        distance_scale = (
            float(np.min(sidecar.geometry[source, 3:6]))
            * sidecar.upper_bound_scale
            * xy_microns
        )
        ellipsoid_field = distance_scale * (1.0 - score)
        return np.minimum(evidence_field, ellipsoid_field), score

    refined_spacing = physical_spacing.copy()
    refined_spacing[0] /= float(factor)
    refined_volume_shape = (
        (int(labels.shape[0]) - 1) * factor + 1,
        int(labels.shape[1]),
        int(labels.shape[2]),
    )
    ownership_bytes = int(np.prod(refined_volume_shape, dtype=np.int64)) * 8
    if ownership_bytes > 768 * 1024 * 1024:
        raise ValueError(
            "FineShape V3 continuous ownership would exceed 768 MiB; reduce "
            "Z upsample before building this display mesh."
        )
    # First streaming pass reproduces competitive ownership on continuous
    # positive source fields. float32 is required for deterministic score ties;
    # each source field is released before decoding the next source.
    best_score = np.full(refined_volume_shape, np.inf, dtype=np.float32)
    continuous_owner = np.zeros(refined_volume_shape, dtype=np.uint32)
    for source, roi in enumerate(sidecar.rois):
        field, score = source_continuous_field(source)
        target = (
            slice(int(roi[0]) * factor, (int(roi[1]) - 1) * factor + 1),
            slice(int(roi[2]), int(roi[3])),
            slice(int(roi[4]), int(roi[5])),
        )
        local_best = best_score[target]
        local_owner = continuous_owner[target]
        label_id = int(source_to_label[source])
        positive = field > 0.0
        take = positive & (
            (score < local_best)
            | ((score == local_best) & ((local_owner == 0) | (label_id < local_owner)))
        )
        local_best[take] = score[take]
        local_owner[take] = label_id

    del best_score
    # A derived display is never allowed to erase an accepted detector center.
    # Preserve one compact center anchor per source before filling ownership
    # between slices. Using every scientific label voxel here would retain
    # small disconnected ownership crumbs as floating display surfaces.
    preserve_scientific_anchors = bool(
        sidecar.format_version >= 2 and np.any(sidecar.evidence_only_flags)
    )
    if preserve_scientific_anchors:
        for source, geometry in enumerate(sidecar.geometry):
            anchor_z = min(
                refined_volume_shape[0] - 1,
                max(0, int(round(float(geometry[2]) * factor))),
            )
            anchor_y = min(
                refined_volume_shape[1] - 1,
                max(0, int(round(float(geometry[1])))),
            )
            anchor_x = min(
                refined_volume_shape[2] - 1,
                max(0, int(round(float(geometry[0])))),
            )
            continuous_owner[anchor_z, anchor_y, anchor_x] = int(
                source_to_label[source]
            )

    all_vertices: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_values: list[np.ndarray] = []
    degenerate_label_ids: list[int] = []
    vertex_offset = 0
    for group_index, label_id_value in enumerate(sidecar.group_label_ids):
        label_id = int(label_id_value)
        member_start = int(sidecar.group_offsets[group_index])
        member_stop = int(sidecar.group_offsets[group_index + 1])
        members = sidecar.group_source_positions[member_start:member_stop]
        member_rois = sidecar.rois[members]
        group_roi = np.asarray(
            [
                member_rois[:, 0].min(), member_rois[:, 1].max(),
                member_rois[:, 2].min(), member_rois[:, 3].max(),
                member_rois[:, 4].min(), member_rois[:, 5].max(),
            ],
            dtype=np.int64,
        )
        group_shape = (
            (int(group_roi[1] - group_roi[0]) - 1) * factor + 1,
            int(group_roi[3] - group_roi[2]),
            int(group_roi[5] - group_roi[4]),
        )
        estimated_working_bytes = int(np.prod(group_shape, dtype=np.int64)) * 24
        if estimated_working_bytes > 512 * 1024 * 1024:
            raise ValueError(
                f"FineShape V3 label {label_id} local mesh would exceed 512 MiB "
                "working memory; reduce Z upsample or inspect reconciliation group."
            )
        group_field = np.full(group_shape, -np.inf, dtype=np.float32)
        for source in members:
            source = int(source)
            roi = sidecar.rois[source]
            field, _score = source_continuous_field(source)
            z0 = int((roi[0] - group_roi[0]) * factor)
            z1 = z0 + field.shape[0]
            target = (
                slice(z0, z1),
                slice(int(roi[2] - group_roi[2]), int(roi[3] - group_roi[2])),
                slice(int(roi[4] - group_roi[4]), int(roi[5] - group_roi[4])),
            )
            np.maximum(group_field[target], field, out=group_field[target])
        owner_target = (
            slice(int(group_roi[0]) * factor, (int(group_roi[1]) - 1) * factor + 1),
            slice(int(group_roi[2]), int(group_roi[3])),
            slice(int(group_roi[4]), int(group_roi[5])),
        )
        owner_crop = continuous_owner[owner_target]
        group_allowed = owner_crop == label_id

        finite_floor = min(
            float(group_field[np.isfinite(group_field)].min()),
            -float(refined_spacing.max()),
        )
        group_field = np.where(np.isfinite(group_field), group_field, finite_floor)
        if smoothing > 0.0:
            sigma = np.asarray([smoothing] * 3, dtype=np.float64) / refined_spacing
            group_field = gaussian_filter(group_field, sigma=tuple(sigma), mode="nearest")
        # Reapply competition after smoothing so positive values cannot blur
        # back into a voxel owned by another final group. At a direct interface
        # both cells receive the same positive/negative magnitude on opposite
        # grid points, placing their independent zero crossings on one shared
        # midpoint instead of allowing asymmetric fields to cross each other.
        group_field[~group_allowed] = finite_floor
        competitor = (owner_crop != 0) & ~group_allowed
        if np.any(competitor):
            from scipy.ndimage import binary_dilation, generate_binary_structure

            interface_value = float(refined_spacing.min())
            interface_inside = group_allowed & binary_dilation(
                competitor,
                structure=generate_binary_structure(3, 1),
            )
            group_field[competitor] = -interface_value
            group_field[interface_inside] = interface_value
        else:
            interface_value = float(refined_spacing.min())
        # Keep the zero surface outside, but force the field to remain positive
        # at each automatic center. The continuous mesh may add subvoxel detail
        # around those anchors; it may not delete an accepted center.
        if preserve_scientific_anchors:
            center_anchors = np.zeros(group_shape, dtype=bool)
            for source in members:
                geometry = sidecar.geometry[int(source)]
                anchor_z = min(
                    group_shape[0] - 1,
                    max(
                        0,
                        int(round(
                            (float(geometry[2]) - float(group_roi[0])) * factor
                        )),
                    ),
                )
                anchor_y = min(
                    group_shape[1] - 1,
                    max(0, int(round(float(geometry[1]) - float(group_roi[2])))),
                )
                anchor_x = min(
                    group_shape[2] - 1,
                    max(0, int(round(float(geometry[0]) - float(group_roi[4])))),
                )
                center_anchors[anchor_z, anchor_y, anchor_x] = True
            group_field[center_anchors] = np.maximum(
                    group_field[center_anchors],
                    np.float32(interface_value),
            )
            # Cubic Z interpolation can overshoot around isolated negative
            # samples. Keep only positive 26-connected components that reach an
            # accepted center, preventing tiny floating display shells while
            # retaining curved and branched bodies connected to their source.
            from scipy.ndimage import generate_binary_structure, label as nd_label

            positive_components, component_count = nd_label(
                group_field > 0.0,
                structure=generate_binary_structure(3, 3),
            )
            if component_count > 0:
                anchored_components = np.unique(
                    positive_components[center_anchors]
                )
                anchored_components = anchored_components[anchored_components > 0]
                if anchored_components.size:
                    disconnected_positive = (
                        (positive_components > 0)
                        & ~np.isin(positive_components, anchored_components)
                    )
                    group_field[disconnected_positive] = finite_floor
        if not np.any(group_field > 0.0):
            # A crowded late frame can leave one instance whose continuous
            # field is entirely non-positive, for example after the positive
            # component filter above drops everything that never reached an
            # accepted center. Raising here used to abort the whole frame, so a
            # single degenerate instance out of several hundred returned zero
            # triangles and the viewer fell back to drawing only Cell Lumen
            # shells. Skipping just that instance keeps every other measured
            # body renderable; the case where no instance at all survives is
            # still a real failure and is reported after the loop.
            degenerate_label_ids.append(label_id)
            continue
        outside_value = min(float(np.nanmin(group_field)), -float(refined_spacing.max()))
        padded = np.pad(group_field, 1, mode="constant", constant_values=outside_value)
        vertices, faces, _normals, _values = marching_cubes(
            padded,
            level=0.0,
            spacing=tuple(float(value) for value in refined_spacing),
            step_size=max(1, int(step_size)),
            allow_degenerate=False,
        )
        vertices -= refined_spacing[None, :]
        origin = np.asarray(
            [group_roi[0] * physical_spacing[0], group_roi[2] * physical_spacing[1], group_roi[4] * physical_spacing[2]],
            dtype=np.float32,
        )
        vertices = np.asarray(vertices, dtype=np.float32) + origin[None, :]
        faces = np.asarray(faces, dtype=np.int32) + vertex_offset
        values = np.full(len(vertices), float(label_id), dtype=np.float32)
        all_vertices.append(vertices)
        all_faces.append(faces)
        all_values.append(values)
        vertex_offset += len(vertices)

    if degenerate_label_ids and not all_vertices:
        raise ValueError(
            "FineShape V3 produced no positive continuous field for any label: "
            + ", ".join(str(value) for value in degenerate_label_ids)
        )
    if degenerate_label_ids:
        print(
            "FineShape V3 surface skipped "
            f"{len(degenerate_label_ids)} instance(s) without a positive "
            f"continuous field: "
            + ", ".join(str(value) for value in degenerate_label_ids[:16])
            + ("..." if len(degenerate_label_ids) > 16 else ""),
            flush=True,
        )

    return FineTopologySurfaceMesh(
        vertices=np.concatenate(all_vertices),
        faces=np.concatenate(all_faces),
        values=np.concatenate(all_values),
        method=(
            "per_instance_continuous_raw_intensity_v4"
            if np.any(sidecar.raw_intensity_flags)
            else "per_instance_continuous_adaptive_evidence_v4"
            if np.any(sidecar.evidence_only_flags)
            else "per_instance_continuous_evidence_pca_bound_v3"
        ),
        z_upsample_factor=factor,
        automatic_body_curvature_used=True,
    )


def build_fine_topology_instance_surface_mesh(
    instance_labels: np.ndarray,
    spacing: Iterable[float],
    *,
    step_size: int = 1,
    subvoxel_enabled: bool = False,
    z_upsample_factor: int = 1,
    interpolation_order: int = 1,
    smoothing_microns: float = 0.0,
) -> FineTopologySurfaceMesh:
    """Mesh every positive instance independently, then combine the components.

    Touching cell labels must not be converted to one binary union before
    Marching Cubes: that would erase the shared ownership boundary and create a
    single fused surface. The default path preserves the frozen direct mesh.
    The explicitly enabled V2 path refines a separate physical signed-distance
    field per label without mutating the input label volume.
    """

    labels = np.asarray(instance_labels)
    if labels.ndim != 3 or min(labels.shape) < 2:
        raise ValueError(
            f"FineShape instance labels must be a 3D stack with size >= 2, found {labels.shape}."
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("FineShape instance labels must use an integer dtype.")
    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]
    if label_ids.size == 0:
        raise ValueError("FineShape instance labels contain no positive instance ID.")

    physical_spacing = _fine_topology_surface_spacing(spacing)
    smoothing = float(smoothing_microns)
    if not math.isfinite(smoothing) or smoothing < 0.0:
        raise ValueError(
            "FineShape multi-instance surface smoothing must be finite and nonnegative."
        )
    if subvoxel_enabled:
        # Four Gaussian sigmas plus one exterior voxel keep the local field
        # independent of its tight crop while avoiding a full-frame float field
        # for every cell. At zero smoothing this reduces to a one-voxel halo.
        halo = np.maximum(
            1,
            np.ceil(4.0 * smoothing / physical_spacing).astype(np.int64) + 1,
        )
        safe_factor = min(16, max(1, int(z_upsample_factor)))
    else:
        halo = np.ones(3, dtype=np.int64)
        safe_factor = 1

    all_vertices: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_values: list[np.ndarray] = []
    vertex_offset = 0
    volume_shape = np.asarray(labels.shape, dtype=np.int64)
    for label_id_value in label_ids:
        label_id = int(label_id_value)
        coordinates = np.argwhere(labels == label_id)
        lower = np.maximum(coordinates.min(axis=0) - halo, 0)
        upper = np.minimum(coordinates.max(axis=0) + halo + 1, volume_shape)
        slices = tuple(slice(int(lower[axis]), int(upper[axis])) for axis in range(3))
        local_mask = labels[slices] == label_id
        if subvoxel_enabled:
            # Each label receives its own scalar field and Marching Cubes call.
            # Faces can therefore never bridge two ownership IDs, even when the
            # scientific masks touch along an entire voxel face.
            local_mesh = _fine_topology_instance_subvoxel_surface_mesh(
                local_mask,
                physical_spacing,
                step_size=step_size,
                z_upsample_factor=safe_factor,
                interpolation_order=interpolation_order,
                smoothing_microns=smoothing,
            )
        else:
            local_mesh = build_fine_topology_surface_mesh(
                local_mask,
                physical_spacing,
                step_size=step_size,
                subvoxel_enabled=False,
            )
        vertices = (
            local_mesh.vertices
            + lower.astype(np.float32)[None, :] * physical_spacing[None, :]
        )
        faces = local_mesh.faces + vertex_offset
        # Surface values carry stable instance IDs so a future categorical
        # colormap can distinguish cells without changing geometry or layers.
        values = np.full(len(vertices), float(label_id), dtype=np.float32)
        all_vertices.append(np.asarray(vertices, dtype=np.float32))
        all_faces.append(np.asarray(faces, dtype=np.int32))
        all_values.append(values)
        vertex_offset += len(vertices)

    return FineTopologySurfaceMesh(
        vertices=np.concatenate(all_vertices, axis=0),
        faces=np.concatenate(all_faces, axis=0),
        values=np.concatenate(all_values, axis=0),
        method=(
            "per_instance_subvoxel_signed_distance_marching_cubes"
            if subvoxel_enabled
            else "per_instance_direct_binary_marching_cubes"
        ),
        z_upsample_factor=safe_factor,
        automatic_body_curvature_used=False,
    )


def _mapping_containing_key(document: object, key: str) -> dict | None:
    if not isinstance(document, dict):
        return None
    if key in document:
        return document
    for value in document.values():
        nested = _mapping_containing_key(value, key)
        if nested is not None:
            return nested
    return None


_RUNTIME_PROFILE_SELECTION_PATTERN = re.compile(
    r"^\[CellLumen Standalone Runtime Profile Selector\]"
    r".*\bselected=(?P<profile>[^\s]+)"
    r".*\bambiguous=0\b"
    r".*\breason=unique_(?:exact|soft)_evidence_match\b",
    re.MULTILINE,
)


def selected_runtime_profile_from_output(output: str) -> str | None:
    """Return the last unique pixel-selected profile reported by Cell Lumen."""

    matches = tuple(_RUNTIME_PROFILE_SELECTION_PATTERN.finditer(output))
    if not matches:
        return None
    profile = matches[-1].group("profile").strip()
    return profile if profile and profile != "none" else None


def fine_topology_prototype_spec(
    config_path: Path,
    runtime_profile: str | None = None,
) -> FineTopologyPrototypeSpec | None:
    """Read an explicit default-off FineTopology switch from a merged YAML.

    When Cell Lumen selected a unified runtime profile from raw pixel evidence,
    read FineShape from that exact profile as well. This prevents the Studio
    stage from silently using the first unrelated profile in a large YAML.
    """

    document = load_merged_yaml(config_path)
    if runtime_profile is not None:
        profiles = document.get("profiles")
        if not isinstance(profiles, dict) or runtime_profile not in profiles:
            return None
        profile = profiles[runtime_profile]
        if not isinstance(profile, dict):
            return None
        document = profile.get("expanded_config")
        if not isinstance(document, dict):
            return None
    section = _mapping_containing_key(document, "fineTopologyPrototypeEnabled")
    if section is None or section.get("fineTopologyPrototypeEnabled") is not True:
        return None

    def number(name: str, default: float, cast=float):
        try:
            return cast(section.get(name, default))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid FineTopology value for {name}: {section.get(name)!r}") from exc

    def boolean(name: str, default: bool) -> bool:
        value = section.get(name, default)
        if isinstance(value, bool):
            return value
        raise ValueError(f"Invalid FineTopology value for {name}: {value!r}")

    def unit_interval_number(name: str, default: float) -> float:
        """Read a finite [0, 1] score threshold from the dataset YAML."""

        value = number(name, default)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"FineTopology value for {name} must be finite and between "
                f"zero and one, found {value!r}."
            )
        return value

    def bounded_integer(name: str, default: int, minimum: int, maximum: int) -> int:
        """Read an exact integer without silently truncating a YAML float."""

        raw_value = section.get(name, default)
        if isinstance(raw_value, bool):
            raise ValueError(f"Invalid FineTopology integer for {name}: {raw_value!r}")
        try:
            numeric_value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid FineTopology integer for {name}: {raw_value!r}"
            ) from exc
        if not math.isfinite(numeric_value) or not numeric_value.is_integer():
            raise ValueError(f"Invalid FineTopology integer for {name}: {raw_value!r}")
        value = int(numeric_value)
        if not minimum <= value <= maximum:
            raise ValueError(
                f"FineTopology value for {name} must be between {minimum} and "
                f"{maximum}, found {value!r}."
            )
        return value

    def bounded_finite_number(
        name: str,
        default: float,
        minimum: float,
        maximum: float,
    ) -> float:
        """Read a finite physical display parameter with explicit bounds."""

        value = number(name, default)
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(
                f"FineTopology value for {name} must be finite and between "
                f"{minimum} and {maximum}, found {value!r}."
            )
        return value

    connectivity = str(section.get("fineTopologyConnectivityMode", "six3d"))
    if connectivity not in {"six3d", "slice2d"}:
        raise ValueError(
            "fineTopologyConnectivityMode must be either 'six3d' or 'slice2d', "
            f"found {connectivity!r}."
        )
    v2_enabled = boolean("fineTopologyV2Enabled", False)
    center_only_enabled = boolean("fineTopologyCenterOnlyEnabled", False)
    soft_bound_v5_enabled = boolean(
        "fineTopologyShrinkableEllipsoidEnabled",
        False,
    )
    multi_instance_enabled = boolean("fineTopologyMultiInstanceEnabled", False)
    competitive_ownership_enabled = boolean(
        "fineTopologyCompetitiveOwnershipEnabled",
        False,
    )
    reconciliation_enabled = boolean(
        "fineTopologyCandidateReconciliationEnabled",
        False,
    )
    reconciliation_diagnostic_only = boolean(
        "fineTopologyCandidateReconciliationDiagnosticOnly",
        True,
    )
    reconciliation_apply_enabled = boolean(
        "fineTopologyCandidateReconciliationApplyEnabled",
        False,
    )
    irregular_support_sidecar_enabled = boolean(
        "fineTopologyIrregularSupportSidecarEnabled",
        False,
    )
    irregular_support_halo_completion_enabled = boolean(
        "fineTopologyIrregularSupportHaloCompletionEnabled",
        False,
    )
    if multi_instance_enabled and not v2_enabled:
        raise ValueError(
            "fineTopologyMultiInstanceEnabled requires fineTopologyV2Enabled because "
            "the generic path reuses the spacing-aware evidence helpers."
        )
    if competitive_ownership_enabled and not multi_instance_enabled:
        raise ValueError(
            "fineTopologyCompetitiveOwnershipEnabled requires fineTopologyMultiInstanceEnabled."
        )
    if reconciliation_enabled and not multi_instance_enabled:
        raise ValueError(
            "fineTopologyCandidateReconciliationEnabled requires fineTopologyMultiInstanceEnabled."
        )
    if reconciliation_apply_enabled and (
        not reconciliation_enabled or reconciliation_diagnostic_only
    ):
        raise ValueError(
            "FineTopology reconciliation apply requires reconciliation enabled and "
            "fineTopologyCandidateReconciliationDiagnosticOnly: false."
        )
    if irregular_support_sidecar_enabled and (
        not multi_instance_enabled or not competitive_ownership_enabled
    ):
        raise ValueError(
            "fineTopologyIrregularSupportSidecarEnabled requires both "
            "fineTopologyMultiInstanceEnabled and "
            "fineTopologyCompetitiveOwnershipEnabled."
        )
    if irregular_support_halo_completion_enabled and (
        not multi_instance_enabled or not competitive_ownership_enabled
    ):
        raise ValueError(
            "fineTopologyIrregularSupportHaloCompletionEnabled requires both "
            "fineTopologyMultiInstanceEnabled and "
            "fineTopologyCompetitiveOwnershipEnabled."
        )
    if center_only_enabled and not v2_enabled:
        raise ValueError(
            "fineTopologyCenterOnlyEnabled requires fineTopologyV2Enabled because "
            "it reuses the spacing-aware V2 protrusion growth stage."
        )
    if soft_bound_v5_enabled and not v2_enabled:
        raise ValueError(
            "fineTopologyShrinkableEllipsoidEnabled requires fineTopologyV2Enabled "
            "because it reuses V2 physical-space protrusion validation."
        )
    shrinkable_upper_bound_scale = number(
        "fineTopologyShrinkableEllipsoidUpperBoundScale",
        1.0,
    )
    if not math.isfinite(shrinkable_upper_bound_scale) or shrinkable_upper_bound_scale <= 0.0:
        raise ValueError(
            "fineTopologyShrinkableEllipsoidUpperBoundScale must be finite and positive, "
            f"found {shrinkable_upper_bound_scale!r}."
        )
    reconciliation_min_evidence_iou = unit_interval_number(
        "fineTopologyReconciliationMinEvidenceIoU",
        0.95,
    )
    reconciliation_min_evidence_containment = unit_interval_number(
        "fineTopologyReconciliationMinEvidenceContainment",
        0.98,
    )
    surface_enabled = boolean("fineTopologySurfaceEnabled", False)
    multi_instance_surface_subvoxel_v2_enabled = boolean(
        "fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled",
        False,
    )
    multi_instance_surface_continuous_bound_v3_enabled = boolean(
        "fineTopologyMultiInstanceSurfaceContinuousBoundV3Enabled",
        False,
    )
    multi_instance_surface_evidence_only_enabled = boolean(
        "fineTopologyMultiInstanceSurfaceEvidenceOnlyEnabled",
        False,
    )
    multi_instance_surface_z_upsample_factor = bounded_integer(
        "fineTopologyMultiInstanceSurfaceZUpsampleFactor",
        4,
        2,
        16,
    )
    multi_instance_surface_interpolation_order = bounded_integer(
        "fineTopologyMultiInstanceSurfaceInterpolationOrder",
        1,
        1,
        3,
    )
    multi_instance_surface_smoothing_microns = bounded_finite_number(
        "fineTopologyMultiInstanceSurfaceSmoothingMicrons",
        0.08,
        0.0,
        0.5,
    )
    candidate_axial_seed_fallback_enabled = boolean(
        "fineTopologyCandidateAxialSeedFallbackEnabled",
        False,
    )
    candidate_axial_seed_fallback_fraction = unit_interval_number(
        "fineTopologyCandidateAxialSeedFallbackFraction",
        0.20,
    )
    candidate_local_evidence_fallback_enabled = boolean(
        "fineTopologyCandidateLocalEvidenceFallbackEnabled",
        False,
    )
    candidate_local_evidence_roi_scale = bounded_finite_number(
        "fineTopologyCandidateLocalEvidenceRoiScale",
        1.50,
        1.0,
        4.0,
    )
    candidate_local_evidence_low_percentile = bounded_finite_number(
        "fineTopologyCandidateLocalEvidenceLowPercentile",
        65.0,
        0.0,
        100.0,
    )
    candidate_local_evidence_high_percentile = bounded_finite_number(
        "fineTopologyCandidateLocalEvidenceHighPercentile",
        90.0,
        0.0,
        100.0,
    )
    candidate_local_evidence_min_positive_voxels = bounded_integer(
        "fineTopologyCandidateLocalEvidenceMinPositiveVoxels",
        8,
        1,
        100000000,
    )
    candidate_local_evidence_min_slice_area_fraction = bounded_finite_number(
        "fineTopologyCandidateLocalEvidenceMinSliceAreaFraction",
        0.08,
        0.0,
        1.0,
    )
    candidate_adaptive_evidence_controller_enabled = boolean(
        "fineTopologyCandidateAdaptiveEvidenceControllerEnabled",
        False,
    )
    candidate_adaptive_evidence_target_prior_occupancy = unit_interval_number(
        "fineTopologyCandidateAdaptiveEvidenceTargetPriorOccupancy",
        0.75,
    )
    candidate_adaptive_evidence_min_occupancy_gain = unit_interval_number(
        "fineTopologyCandidateAdaptiveEvidenceMinOccupancyGain",
        0.03,
    )
    candidate_adaptive_evidence_max_shell_leakage = unit_interval_number(
        "fineTopologyCandidateAdaptiveEvidenceMaxShellLeakage",
        0.95,
    )
    candidate_adaptive_evidence_min_interior_contrast_support = unit_interval_number(
        "fineTopologyCandidateAdaptiveEvidenceMinInteriorContrastSupport",
        0.05,
    )
    candidate_adaptive_evidence_max_added_neighbor_overlap = unit_interval_number(
        "fineTopologyCandidateAdaptiveEvidenceMaxAddedNeighborOverlap",
        0.35,
    )
    candidate_safe_geometry_fallback_enabled = boolean(
        "fineTopologyCandidateSafeGeometryFallbackEnabled",
        False,
    )
    candidate_safe_geometry_fallback_scale = bounded_finite_number(
        "fineTopologyCandidateSafeGeometryFallbackScale",
        0.60,
        0.0,
        1.0,
    )
    candidate_raw_intensity_completion_enabled = boolean(
        "fineTopologyCandidateRawIntensityCompletionEnabled",
        False,
    )
    candidate_raw_intensity_completion_xy_sigma = bounded_finite_number(
        "fineTopologyCandidateRawIntensityCompletionXYSigma",
        1.20,
        0.0,
        100.0,
    )
    candidate_raw_intensity_completion_z_sigma = bounded_finite_number(
        "fineTopologyCandidateRawIntensityCompletionZSigma",
        0.60,
        0.0,
        100.0,
    )
    candidate_raw_intensity_completion_prior_scale = bounded_finite_number(
        "fineTopologyCandidateRawIntensityCompletionPriorScale",
        1.00,
        0.0,
        10.0,
    )
    candidate_raw_intensity_completion_shell_scale = bounded_finite_number(
        "fineTopologyCandidateRawIntensityCompletionShellScale",
        1.35,
        0.0,
        10.0,
    )
    candidate_raw_intensity_completion_close_radius_pixels = bounded_integer(
        "fineTopologyCandidateRawIntensityCompletionCloseRadiusPixels",
        1,
        0,
        100,
    )
    ownership_axial_tail_trim_enabled = boolean(
        "fineTopologyOwnershipAxialTailTrimEnabled",
        False,
    )
    candidate_raw_intensity_completion_half_max_enabled = boolean(
        "fineTopologyCandidateRawIntensityCompletionHalfMaxEnabled",
        False,
    )
    candidate_raw_intensity_completion_half_max_fraction = bounded_finite_number(
        "fineTopologyCandidateRawIntensityCompletionHalfMaxFraction",
        0.5,
        0.01,
        0.99,
    )
    candidate_raw_intensity_completion_core_percentile = bounded_finite_number(
        "fineTopologyCandidateRawIntensityCompletionCorePercentile",
        50.0,
        0.0,
        100.0,
    )
    candidate_raw_intensity_completion_background_percentile = bounded_finite_number(
        "fineTopologyCandidateRawIntensityCompletionBackgroundPercentile",
        25.0,
        0.0,
        100.0,
    )
    ownership_axial_taper_enabled = boolean(
        "fineTopologyOwnershipAxialTaperEnabled",
        False,
    )
    ownership_axial_taper_all_slices = boolean(
        "fineTopologyOwnershipAxialTaperAllSlices",
        False,
    )
    candidate_adaptive_evidence_core_quality_gate_enabled = boolean(
        "fineTopologyCandidateAdaptiveEvidenceCoreQualityGateEnabled",
        False,
    )
    reconciliation_connected_body_enabled = boolean(
        "fineTopologyCandidateReconciliationConnectedBodyEnabled",
        False,
    )
    center_body_min_axial_evidence_fraction = number(
        "fineTopologyCenterBodyMinAxialEvidenceFraction",
        0.30,
    )
    if candidate_axial_seed_fallback_enabled and not multi_instance_enabled:
        raise ValueError(
            "fineTopologyCandidateAxialSeedFallbackEnabled requires "
            "fineTopologyMultiInstanceEnabled."
        )
    if candidate_axial_seed_fallback_enabled and (
        not math.isfinite(center_body_min_axial_evidence_fraction)
        or candidate_axial_seed_fallback_fraction
        >= center_body_min_axial_evidence_fraction
    ):
        raise ValueError(
            "fineTopologyCandidateAxialSeedFallbackFraction must be lower than "
            "fineTopologyCenterBodyMinAxialEvidenceFraction."
        )
    if candidate_local_evidence_fallback_enabled and not multi_instance_enabled:
        raise ValueError(
            "fineTopologyCandidateLocalEvidenceFallbackEnabled requires "
            "fineTopologyMultiInstanceEnabled."
        )
    if candidate_local_evidence_fallback_enabled and (
        candidate_local_evidence_low_percentile
        >= candidate_local_evidence_high_percentile
    ):
        raise ValueError(
            "fineTopologyCandidateLocalEvidenceLowPercentile must be lower than "
            "fineTopologyCandidateLocalEvidenceHighPercentile."
        )
    if (
        candidate_local_evidence_fallback_enabled
        and candidate_local_evidence_min_slice_area_fraction <= 0.0
    ):
        raise ValueError(
            "fineTopologyCandidateLocalEvidenceMinSliceAreaFraction must be "
            "greater than zero."
        )
    if candidate_adaptive_evidence_controller_enabled and not multi_instance_enabled:
        raise ValueError(
            "fineTopologyCandidateAdaptiveEvidenceControllerEnabled requires "
            "fineTopologyMultiInstanceEnabled."
        )
    if (
        candidate_adaptive_evidence_controller_enabled
        and candidate_adaptive_evidence_target_prior_occupancy <= 0.0
    ):
        raise ValueError(
            "fineTopologyCandidateAdaptiveEvidenceTargetPriorOccupancy must be "
            "greater than zero."
        )
    if candidate_safe_geometry_fallback_enabled and not multi_instance_enabled:
        raise ValueError(
            "fineTopologyCandidateSafeGeometryFallbackEnabled requires "
            "fineTopologyMultiInstanceEnabled."
        )
    if (
        candidate_safe_geometry_fallback_enabled
        and candidate_safe_geometry_fallback_scale <= 0.0
    ):
        raise ValueError(
            "fineTopologyCandidateSafeGeometryFallbackScale must be greater "
            "than zero when the fallback is enabled."
        )
    if candidate_raw_intensity_completion_enabled and not multi_instance_enabled:
        raise ValueError(
            "fineTopologyCandidateRawIntensityCompletionEnabled requires "
            "fineTopologyMultiInstanceEnabled."
        )
    if candidate_raw_intensity_completion_enabled and (
        candidate_raw_intensity_completion_prior_scale <= 0.0
        or candidate_raw_intensity_completion_shell_scale
        <= candidate_raw_intensity_completion_prior_scale
    ):
        raise ValueError(
            "fineTopologyCandidateRawIntensityCompletionShellScale must be "
            "larger than the positive completion prior scale."
        )
    if ownership_axial_tail_trim_enabled and not multi_instance_enabled:
        raise ValueError(
            "fineTopologyOwnershipAxialTailTrimEnabled requires "
            "fineTopologyMultiInstanceEnabled."
        )
    if multi_instance_surface_subvoxel_v2_enabled and not multi_instance_enabled:
        raise ValueError(
            "fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled requires "
            "fineTopologyMultiInstanceEnabled."
        )
    if multi_instance_surface_subvoxel_v2_enabled and not surface_enabled:
        raise ValueError(
            "fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled requires "
            "fineTopologySurfaceEnabled."
        )
    if (
        multi_instance_surface_continuous_bound_v3_enabled
        and not multi_instance_surface_subvoxel_v2_enabled
    ):
        raise ValueError(
            "fineTopologyMultiInstanceSurfaceContinuousBoundV3Enabled requires "
            "fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled."
        )
    if (
        multi_instance_surface_evidence_only_enabled
        and not multi_instance_surface_continuous_bound_v3_enabled
    ):
        raise ValueError(
            "fineTopologyMultiInstanceSurfaceEvidenceOnlyEnabled requires "
            "fineTopologyMultiInstanceSurfaceContinuousBoundV3Enabled."
        )
    return FineTopologyPrototypeSpec(
        name=str(section.get("fineTopologyPrototypeName", "body_anchored_local_contrast")),
        signal_sigma=number("fineTopologySignalSigma", 4.0),
        background_sigma=number("fineTopologyBackgroundSigma", 35.0),
        high_percentile=number("fineTopologyHighPercentile", 94.0),
        low_percentile=number("fineTopologyLowPercentile", 88.0),
        anchor_distance=number("fineTopologyAnchorDistance", 2.5),
        boundary_detail_distance=number("fineTopologyBoundaryDetailDistance", 6.0),
        min_high_voxels=number("fineTopologyMinHighVoxels", 3, int),
        min_far_voxels=number("fineTopologyMinFarVoxels", 5, int),
        min_far_linearity=number("fineTopologyMinFarLinearity", 1.6),
        connectivity_mode=connectivity,
        axial_margin_voxels=number("fineTopologyAxialMarginVoxels", -1.0),
        # Seven is the acquisition-space Z scale used to develop the visual
        # prototype. Future datasets can override it explicitly in their YAML.
        z_scale=number("fineTopologyZScale", 7.0),
        # V2 is a separate executable path.  All defaults preserve the frozen
        # V1 behavior unless a dataset YAML explicitly enables the new method.
        v2_enabled=v2_enabled,
        # V4 keeps the V2 protrusion growth but replaces its ellipsoid body with
        # slice contours selected from x/y/z center identity and TIFF evidence.
        # It remains a separate default-off executable so V1/V2/V3 stay frozen.
        center_only_enabled=center_only_enabled,
        # V5 keeps the raw center-selected evidence, intersects it with a
        # data-derived ellipsoid upper bound, then grows validated protrusions
        # independently. Its executable and switch are both default off.
        soft_bound_v5_enabled=soft_bound_v5_enabled,
        multi_instance_enabled=multi_instance_enabled,
        competitive_ownership_enabled=competitive_ownership_enabled,
        reconciliation_enabled=reconciliation_enabled,
        reconciliation_diagnostic_only=reconciliation_diagnostic_only,
        reconciliation_apply_enabled=reconciliation_apply_enabled,
        reconciliation_min_evidence_iou=reconciliation_min_evidence_iou,
        reconciliation_min_evidence_containment=(
            reconciliation_min_evidence_containment
        ),
        irregular_support_sidecar_enabled=irregular_support_sidecar_enabled,
        irregular_support_halo_completion_enabled=(
            irregular_support_halo_completion_enabled
        ),
        shrinkable_ellipsoid_upper_bound_scale=shrinkable_upper_bound_scale,
        use_viewer_voxel_spacing=boolean("fineTopologyUseViewerVoxelSpacing", False),
        local_density_radius=number("fineTopologyV2LocalDensityRadius", 1, int),
        min_lateral_support_voxels=number("fineTopologyV2MinLateralSupportVoxels", 2, int),
        strong_local_min_high_voxels=number("fineTopologyV2StrongLocalMinHighVoxels", 2, int),
        strong_local_min_high_fraction=number("fineTopologyV2StrongLocalMinHighFraction", 0.10),
        max_weak_distance=number("fineTopologyV2MaxWeakDistanceMicrons", 1.0),
        cross_z_radius=number("fineTopologyV2CrossZRadius", 2, int),
        cross_z_min_overlap=number("fineTopologyV2CrossZMinOverlap", 0.25),
        cross_z_min_high_voxels=number("fineTopologyV2CrossZMinHighVoxels", 2, int),
        cross_z_min_high_fraction=number("fineTopologyV2CrossZMinHighFraction", 0.10),
        cross_z_min_correlation=number("fineTopologyV2CrossZMinCorrelation", 0.40),
        cross_z_min_axial_profile_fraction=number(
            "fineTopologyV2CrossZMinAxialProfileFraction", 0.35
        ),
        cross_z_max_centroid_shift=number(
            "fineTopologyV2CrossZMaxCentroidShiftMicrons", 0.50
        ),
        cross_z_min_area_ratio=number("fineTopologyV2CrossZMinAreaRatio", 0.33),
        cross_z_max_area_ratio=number("fineTopologyV2CrossZMaxAreaRatio", 3.0),
        center_body_close_radius_pixels=max(
            0, number("fineTopologyCenterBodyCloseRadiusPixels", 2, int)
        ),
        center_body_min_slice_area=max(
            1, number("fineTopologyCenterBodyMinSliceArea", 20, int)
        ),
        center_body_seed_tolerance_pixels=max(
            0.0, number("fineTopologyCenterBodySeedTolerancePixels", 20.0)
        ),
        center_body_propagation_dilation_pixels=max(
            0, number("fineTopologyCenterBodyPropagationDilationPixels", 3, int)
        ),
        center_body_min_overlap=number("fineTopologyCenterBodyMinOverlap", 0.12),
        center_body_min_area_ratio=number("fineTopologyCenterBodyMinAreaRatio", 0.15),
        center_body_max_area_ratio=number("fineTopologyCenterBodyMaxAreaRatio", 4.0),
        center_body_min_axial_evidence_fraction=(
            center_body_min_axial_evidence_fraction
        ),
        candidate_axial_seed_fallback_enabled=(
            candidate_axial_seed_fallback_enabled
        ),
        candidate_axial_seed_fallback_fraction=(
            candidate_axial_seed_fallback_fraction
        ),
        candidate_local_evidence_fallback_enabled=(
            candidate_local_evidence_fallback_enabled
        ),
        candidate_local_evidence_roi_scale=(
            candidate_local_evidence_roi_scale
        ),
        candidate_local_evidence_low_percentile=(
            candidate_local_evidence_low_percentile
        ),
        candidate_local_evidence_high_percentile=(
            candidate_local_evidence_high_percentile
        ),
        candidate_local_evidence_min_positive_voxels=(
            candidate_local_evidence_min_positive_voxels
        ),
        candidate_local_evidence_min_slice_area_fraction=(
            candidate_local_evidence_min_slice_area_fraction
        ),
        candidate_adaptive_evidence_controller_enabled=(
            candidate_adaptive_evidence_controller_enabled
        ),
        candidate_adaptive_evidence_target_prior_occupancy=(
            candidate_adaptive_evidence_target_prior_occupancy
        ),
        candidate_adaptive_evidence_min_occupancy_gain=(
            candidate_adaptive_evidence_min_occupancy_gain
        ),
        candidate_adaptive_evidence_max_shell_leakage=(
            candidate_adaptive_evidence_max_shell_leakage
        ),
        candidate_adaptive_evidence_min_interior_contrast_support=(
            candidate_adaptive_evidence_min_interior_contrast_support
        ),
        candidate_adaptive_evidence_max_added_neighbor_overlap=(
            candidate_adaptive_evidence_max_added_neighbor_overlap
        ),
        candidate_safe_geometry_fallback_enabled=(
            candidate_safe_geometry_fallback_enabled
        ),
        candidate_safe_geometry_fallback_scale=(
            candidate_safe_geometry_fallback_scale
        ),
        candidate_raw_intensity_completion_enabled=(
            candidate_raw_intensity_completion_enabled
        ),
        candidate_raw_intensity_completion_xy_sigma=(
            candidate_raw_intensity_completion_xy_sigma
        ),
        candidate_raw_intensity_completion_z_sigma=(
            candidate_raw_intensity_completion_z_sigma
        ),
        candidate_raw_intensity_completion_prior_scale=(
            candidate_raw_intensity_completion_prior_scale
        ),
        candidate_raw_intensity_completion_shell_scale=(
            candidate_raw_intensity_completion_shell_scale
        ),
        candidate_raw_intensity_completion_close_radius_pixels=(
            candidate_raw_intensity_completion_close_radius_pixels
        ),
        ownership_axial_tail_trim_enabled=ownership_axial_tail_trim_enabled,
        candidate_raw_intensity_completion_half_max_enabled=(
            candidate_raw_intensity_completion_half_max_enabled
        ),
        candidate_raw_intensity_completion_half_max_fraction=(
            candidate_raw_intensity_completion_half_max_fraction
        ),
        candidate_raw_intensity_completion_core_percentile=(
            candidate_raw_intensity_completion_core_percentile
        ),
        candidate_raw_intensity_completion_background_percentile=(
            candidate_raw_intensity_completion_background_percentile
        ),
        ownership_axial_taper_enabled=ownership_axial_taper_enabled,
        ownership_axial_taper_all_slices=ownership_axial_taper_all_slices,
        candidate_adaptive_evidence_core_quality_gate_enabled=(
            candidate_adaptive_evidence_core_quality_gate_enabled
        ),
        reconciliation_connected_body_enabled=reconciliation_connected_body_enabled,
        surface_enabled=surface_enabled,
        surface_step_size=max(1, number("fineTopologySurfaceStepSize", 1, int)),
        surface_show_labels=boolean("fineTopologySurfaceShowLabels", False),
        surface_wireframe_enabled=boolean(
            "fineTopologySurfaceWireframeEnabled", False
        ),
        surface_min_component_voxels=max(
            0,
            number("fineTopologySurfaceMinComponentVoxels", 0, int),
        ),
        # The direct binary mesh remains the default.  These values are read
        # only when a dataset YAML explicitly opts into subvoxel visualization.
        surface_subvoxel_enabled=boolean(
            "fineTopologySurfaceSubvoxelEnabled", False
        ),
        surface_z_upsample_factor=min(
            16,
            max(1, number("fineTopologySurfaceZUpsampleFactor", 1, int)),
        ),
        surface_subvoxel_interpolation_order=min(
            3,
            max(
                1,
                number("fineTopologySurfaceSubvoxelInterpolationOrder", 1, int),
            ),
        ),
        surface_body_smoothing_microns=max(
            0.0,
            number("fineTopologySurfaceBodySmoothingMicrons", 0.0),
        ),
        surface_protrusion_smoothing_microns=max(
            0.0,
            number("fineTopologySurfaceProtrusionSmoothingMicrons", 0.0),
        ),
        surface_automatic_body_curvature_enabled=boolean(
            "fineTopologySurfaceAutomaticBodyCurvatureEnabled", False
        ),
        surface_body_upper_bound_intersection_enabled=boolean(
            "fineTopologySurfaceBodyUpperBoundIntersectionEnabled", False
        ),
        multi_instance_surface_subvoxel_v2_enabled=(
            multi_instance_surface_subvoxel_v2_enabled
        ),
        multi_instance_surface_continuous_bound_v3_enabled=(
            multi_instance_surface_continuous_bound_v3_enabled
        ),
        multi_instance_surface_evidence_only_enabled=(
            multi_instance_surface_evidence_only_enabled
        ),
        multi_instance_surface_z_upsample_factor=(
            multi_instance_surface_z_upsample_factor
        ),
        multi_instance_surface_interpolation_order=(
            multi_instance_surface_interpolation_order
        ),
        multi_instance_surface_smoothing_microns=(
            multi_instance_surface_smoothing_microns
        ),
    )


def discover_fine_topology_script(
    bundled_scripts_dir: Path | None = None,
    *,
    v2_enabled: bool = False,
    center_only_enabled: bool = False,
    soft_bound_v5_enabled: bool = False,
    multi_instance_enabled: bool = False,
) -> Path:
    """Locate the review prototype without placing developer paths in the UI."""

    candidates: list[Path] = []
    if multi_instance_enabled:
        script_name = "prototype_cell_lumen_fine_shape_multi_instance_v1.py"
    elif soft_bound_v5_enabled:
        script_name = "prototype_a549_fine_shape_soft_bound_v5.py"
    elif center_only_enabled:
        script_name = "prototype_a549_fine_shape_center_only_v4.py"
    elif v2_enabled:
        script_name = "prototype_a549_fine_shape_v2.py"
    else:
        script_name = "prototype_a549_fine_shape.py"
    # Keep V1 and V2 overrides separate. A developer's old V1 override must not
    # receive V2 command line arguments that it cannot understand.
    if multi_instance_enabled:
        override_name = "CELL_GENESIS_FINE_TOPOLOGY_MULTI_INSTANCE_SCRIPT"
    elif soft_bound_v5_enabled:
        override_name = "CELL_GENESIS_FINE_TOPOLOGY_SOFT_BOUND_V5_SCRIPT"
    elif center_only_enabled:
        override_name = "CELL_GENESIS_FINE_TOPOLOGY_CENTER_ONLY_SCRIPT"
    elif v2_enabled:
        override_name = "CELL_GENESIS_FINE_TOPOLOGY_V2_SCRIPT"
    else:
        override_name = "CELL_GENESIS_FINE_TOPOLOGY_SCRIPT"
    override = os.environ.get(override_name, "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    if bundled_scripts_dir is not None:
        candidates.append(
            Path(bundled_scripts_dir).expanduser() / script_name
        )
    candidates.append(
        Path(__file__).resolve().parents[3]
        / f"C++/config/A549 lung cancer/cell_illuminate_Tuning/tools/{script_name}"
    )
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved.is_file():
            return resolved
    searched = "\n".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Cannot find the FineTopology prototype script. Searched:\n{searched}")


def discover_fine_topology_python(*, require_pillow: bool = False) -> Path:
    """Find a Python runtime with the dependencies used by the selected prototype."""

    candidates: list[Path] = []
    override = os.environ.get("CELL_GENESIS_FINE_TOPOLOGY_PYTHON", "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(Path(sys.executable))
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        prefix = Path(conda_prefix).expanduser()
        candidates.extend(
            (
                prefix / "bin/python3",
                prefix / "bin/python",
                prefix.parent.parent / "bin/python3",
                prefix.parent.parent / "bin/python",
            )
        )
    candidates.extend((Path("/opt/anaconda3/bin/python3"), Path("/opt/anaconda3/bin/python")))
    for executable_name in ("python3", "python"):
        discovered = shutil.which(executable_name)
        if discovered:
            candidates.append(Path(discovered))

    attempted: list[str] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            imports = "import cv2, numpy; from PIL import Image" if require_pillow else "import cv2, numpy"
            check = subprocess.run(
                [str(resolved), "-c", imports],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=6,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            attempted.append(f"{resolved}: {exc}")
            continue
        if check.returncode == 0:
            return resolved
        error = (check.stderr or "dependency check failed").strip().splitlines()[-1]
        attempted.append(f"{resolved}: {error}")
    detail = "\n".join(attempted) if attempted else "No Python executable candidates exist."
    raise RuntimeError(
        "FineShape requires a Python runtime that can import cv2 and numpy. "
        "Set CELL_GENESIS_FINE_TOPOLOGY_PYTHON to a compatible interpreter.\n"
        f"Checks:\n{detail}"
    )


def _forward_wheel_to_parent_scroll_area(widget: QtWidgets.QWidget, event: QtGui.QWheelEvent) -> None:
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, QtWidgets.QAbstractScrollArea):
        parent = parent.parentWidget()
    if parent is None:
        event.ignore()
        return

    viewport = parent.viewport()
    local_position = viewport.mapFromGlobal(event.globalPos())
    forwarded = QtGui.QWheelEvent(
        QtCore.QPointF(local_position),
        event.globalPosF(),
        event.pixelDelta(),
        event.angleDelta(),
        event.buttons(),
        event.modifiers(),
        event.phase(),
        event.inverted(),
        event.source(),
    )
    QtWidgets.QApplication.sendEvent(viewport, forwarded)
    event.setAccepted(forwarded.isAccepted())


class WheelSafeSpinBox(QtWidgets.QSpinBox):
    """Keep wheel gestures available for scrolling the surrounding panel."""

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _forward_wheel_to_parent_scroll_area(self, event)


class WheelSafeDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    """Prevent a trackpad scroll from changing a floating point value."""

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _forward_wheel_to_parent_scroll_area(self, event)


class WheelSafeSlider(QtWidgets.QSlider):
    """Prevent wheel gestures from changing a value while the panel scrolls."""

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _forward_wheel_to_parent_scroll_area(self, event)


def _compact_float_text(value: float) -> str:
    """Format a live display value without wasting slider label space."""

    absolute = abs(float(value))
    if absolute >= 10000.0:
        return f"{value:.0f}"
    if absolute >= 1000.0:
        return f"{value:.1f}"
    return f"{value:.3f}"


class DatasetContrastRangeSlider(QtWidgets.QWidget):
    """Small two handle float slider with live values below both handles."""

    valuesChanged = QtCore.pyqtSignal(float, float)
    interactionFinished = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._minimum = 0.0
        self._maximum = 1.0
        self._low = 0.0
        self._high = 1.0
        self._active_handle: str | None = None
        self.setMinimumSize(210, 43)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAccessibleName("Contrast limits")

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(250, 43)

    def setRange(self, minimum: float, maximum: float) -> None:
        minimum = float(minimum)
        maximum = float(maximum)
        if not math.isfinite(minimum) or not math.isfinite(maximum) or maximum <= minimum:
            minimum, maximum = 0.0, 1.0
        self._minimum = minimum
        self._maximum = maximum
        self.setValues(self._low, self._high, emit=False)

    def setValues(self, low: float, high: float, *, emit: bool = False) -> None:
        low = float(np.clip(float(low), self._minimum, self._maximum))
        high = float(np.clip(float(high), self._minimum, self._maximum))
        gap = self._minimum_gap()
        if high <= low:
            if low + gap <= self._maximum:
                high = low + gap
            else:
                low = max(self._minimum, high - gap)
        changed = not math.isclose(low, self._low) or not math.isclose(high, self._high)
        self._low, self._high = low, high
        self.update()
        if emit and changed:
            self.valuesChanged.emit(low, high)

    def lowValue(self) -> float:
        return self._low

    def highValue(self) -> float:
        return self._high

    def _minimum_gap(self) -> float:
        return max((self._maximum - self._minimum) * 1.0e-9, 1.0e-12)

    def _track_geometry(self) -> tuple[float, float, float]:
        return 10.0, max(11.0, float(self.width()) - 10.0), 12.0

    def _position_for_value(self, value: float) -> float:
        left, right, _track_y = self._track_geometry()
        ratio = (float(value) - self._minimum) / (self._maximum - self._minimum)
        return left + float(np.clip(ratio, 0.0, 1.0)) * (right - left)

    def _value_for_position(self, x: float) -> float:
        left, right, _track_y = self._track_geometry()
        ratio = float(np.clip((float(x) - left) / max(1.0, right - left), 0.0, 1.0))
        return self._minimum + ratio * (self._maximum - self._minimum)

    def _set_active_position(self, x: float) -> None:
        value = self._value_for_position(x)
        gap = self._minimum_gap()
        if self._active_handle == "low":
            self.setValues(min(value, self._high - gap), self._high, emit=True)
        else:
            self.setValues(self._low, max(value, self._low + gap), emit=True)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return
        x = float(event.localPos().x())
        low_distance = abs(x - self._position_for_value(self._low))
        high_distance = abs(x - self._position_for_value(self._high))
        if math.isclose(low_distance, high_distance, abs_tol=1.0):
            midpoint = (self._position_for_value(self._low) + self._position_for_value(self._high)) * 0.5
            self._active_handle = "low" if x <= midpoint else "high"
        else:
            self._active_handle = "low" if low_distance < high_distance else "high"
        self.setFocus(QtCore.Qt.MouseFocusReason)
        self._set_active_position(x)
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._active_handle is None or not (event.buttons() & QtCore.Qt.LeftButton):
            super().mouseMoveEvent(event)
            return
        self._set_active_position(float(event.localPos().x()))
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or self._active_handle is None:
            super().mouseReleaseEvent(event)
            return
        self._set_active_position(float(event.localPos().x()))
        self._active_handle = None
        self.update()
        self.interactionFinished.emit()
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() not in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right):
            super().keyPressEvent(event)
            return
        if self._active_handle is None:
            self._active_handle = "low"
        step = (self._maximum - self._minimum) / 1000.0
        if event.modifiers() & QtCore.Qt.ShiftModifier:
            step *= 10.0
        direction = -1.0 if event.key() == QtCore.Qt.Key_Left else 1.0
        current = self._low if self._active_handle == "low" else self._high
        self._set_active_position(self._position_for_value(current + direction * step))
        self.interactionFinished.emit()
        event.accept()

    def _value_label_rects(
        self,
        painter: QtGui.QPainter,
        low_x: float,
        high_x: float,
        low_text: str,
        high_text: str,
    ) -> tuple[QtCore.QRectF, QtCore.QRectF]:
        metrics = painter.fontMetrics()
        low_width = max(48.0, float(metrics.horizontalAdvance(low_text)) + 10.0)
        high_width = max(48.0, float(metrics.horizontalAdvance(high_text)) + 10.0)
        low_left = float(np.clip(low_x - low_width / 2.0, 0.0, self.width() - low_width))
        high_left = float(np.clip(high_x - high_width / 2.0, 0.0, self.width() - high_width))
        if low_left + low_width + 4.0 > high_left:
            midpoint = (low_x + high_x) * 0.5
            low_left = max(0.0, midpoint - 3.0 - low_width)
            high_left = min(self.width() - high_width, midpoint + 3.0)
        return (
            QtCore.QRectF(low_left, 25.0, low_width, 16.0),
            QtCore.QRectF(high_left, 25.0, high_width, 16.0),
        )

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        left, right, track_y = self._track_geometry()
        low_x = self._position_for_value(self._low)
        high_x = self._position_for_value(self._high)
        track = QtGui.QColor(151, 163, 180, 95)
        active = self.palette().color(QtGui.QPalette.Highlight)
        handle = QtGui.QColor(224, 231, 239, 245)
        outline = QtGui.QColor(7, 12, 20, 190)

        painter.setPen(QtGui.QPen(track, 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(right, track_y))
        painter.setPen(QtGui.QPen(active, 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(low_x, track_y), QtCore.QPointF(high_x, track_y))
        for name, x in (("low", low_x), ("high", high_x)):
            radius = 7.5 if self._active_handle == name else 6.5
            painter.setPen(QtGui.QPen(outline, 1.4))
            painter.setBrush(handle if self._active_handle != name else active)
            painter.drawEllipse(QtCore.QPointF(x, track_y), radius, radius)

        label_font = QtGui.QFont(self.font())
        label_font.setPointSizeF(max(8.0, label_font.pointSizeF() - 1.0))
        label_font.setBold(True)
        painter.setFont(label_font)
        low_text = _compact_float_text(self._low)
        high_text = _compact_float_text(self._high)
        low_rect, high_rect = self._value_label_rects(
            painter, low_x, high_x, low_text, high_text
        )
        for rect, text in ((low_rect, low_text), (high_rect, high_text)):
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(7, 11, 18, 150))
            painter.drawRoundedRect(rect, 5.0, 5.0)
            painter.setPen(QtGui.QColor(240, 244, 249, 240))
            painter.drawText(rect, QtCore.Qt.AlignCenter, text)


class DatasetGammaSlider(QtWidgets.QWidget):
    """Compact gamma slider that keeps its current numeric value visible."""

    valueChanged = QtCore.pyqtSignal(float)
    interactionFinished = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._minimum = 0.05
        self._maximum = 5.0
        self._value = 1.0
        self._dragging = False
        self._accent_color: QtGui.QColor | None = None
        self._deformation = GlassDragDeformation(self)
        self.setMinimumSize(210, 43)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAccessibleName("Gamma")

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(250, 43)

    def setValue(self, value: float, *, emit: bool = False) -> None:
        value = float(np.clip(float(value), self._minimum, self._maximum))
        changed = not math.isclose(value, self._value)
        self._value = value
        self.update()
        if emit and changed:
            self.valueChanged.emit(value)

    def value(self) -> float:
        return self._value

    def setAccentColor(self, color: QtGui.QColor | str | None) -> None:
        candidate = QtGui.QColor(color) if color is not None else QtGui.QColor()
        self._accent_color = candidate if candidate.isValid() else None
        self.update()

    def accentColor(self) -> QtGui.QColor:
        if self._accent_color is not None:
            return QtGui.QColor(self._accent_color)
        return self.palette().color(QtGui.QPalette.Highlight)

    def _format_value(self) -> str:
        return f"{self._value:.3f}"

    def _track_geometry(self) -> tuple[float, float, float]:
        return 10.0, max(11.0, float(self.width()) - 10.0), 12.0

    def _position_for_value(self, value: float) -> float:
        left, right, _track_y = self._track_geometry()
        ratio = (float(value) - self._minimum) / (self._maximum - self._minimum)
        return left + float(np.clip(ratio, 0.0, 1.0)) * (right - left)

    def _set_position(self, x: float) -> None:
        left, right, _track_y = self._track_geometry()
        ratio = float(np.clip((float(x) - left) / max(1.0, right - left), 0.0, 1.0))
        self.setValue(self._minimum + ratio * (self._maximum - self._minimum), emit=True)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self._dragging = True
        self.setFocus(QtCore.Qt.MouseFocusReason)
        self._deformation.begin(float(event.localPos().x()))
        self._set_position(float(event.localPos().x()))
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._dragging or not (event.buttons() & QtCore.Qt.LeftButton):
            super().mouseMoveEvent(event)
            return
        self._deformation.track(float(event.localPos().x()))
        self._set_position(float(event.localPos().x()))
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or not self._dragging:
            super().mouseReleaseEvent(event)
            return
        self._set_position(float(event.localPos().x()))
        self._dragging = False
        self._deformation.release()
        self.update()
        self.interactionFinished.emit()
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() not in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right):
            super().keyPressEvent(event)
            return
        step = 0.01 if not (event.modifiers() & QtCore.Qt.ShiftModifier) else 0.1
        direction = -1.0 if event.key() == QtCore.Qt.Key_Left else 1.0
        self.setValue(self._value + direction * step, emit=True)
        self.interactionFinished.emit()
        event.accept()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Reserve trackpad wheels for a surrounding scrollable panel."""

        _forward_wheel_to_parent_scroll_area(self, event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        widget_painter = QtGui.QPainter(self)
        widget_painter.setRenderHint(QtGui.QPainter.Antialiasing)
        left, right, track_y = self._track_geometry()
        value_x = self._position_for_value(self._value)
        track = QtGui.QColor(151, 163, 180, 95)
        active = self.accentColor()

        # Same idea as the timeline: the coloured track goes onto its own
        # layer so the handle has something real to bend. A radial gradient
        # ball cannot react to the track colour under it, which is why these
        # handles read as plastic beads.
        ratio = float(self.devicePixelRatioF())
        layer = QtGui.QImage(
            max(1, int(round(self.width() * ratio))),
            max(1, int(round(self.height() * ratio))),
            QtGui.QImage.Format_ARGB32,
        )
        layer.setDevicePixelRatio(ratio)
        layer.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(layer)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(track, 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(right, track_y))
        painter.setPen(QtGui.QPen(active, 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(value_x, track_y))
        painter.end()

        widget_painter.drawImage(0, 0, layer)
        painter = widget_painter

        radius = 9.5 if self._dragging else 8.0
        body = self._deformation.apply(
            QtCore.QRectF(
                value_x - radius, track_y - radius, radius * 2.0, radius * 2.0
            )
        )
        cast = QtGui.QColor(active)
        cast.setAlpha(96 if self._dragging else 64)
        paint_liquid_glass(
            painter,
            body,
            body.height() / 2.0,
            dark=_widget_uses_dark_glass(self),
            backdrop=layer,
            tint=cast,
            pressed=self._dragging,
        )

        label_font = QtGui.QFont(self.font())
        label_font.setPointSizeF(max(8.0, label_font.pointSizeF() - 1.0))
        label_font.setBold(True)
        painter.setFont(label_font)
        value_text = self._format_value()
        width = max(50.0, float(painter.fontMetrics().horizontalAdvance(value_text)) + 10.0)
        left_edge = float(np.clip(value_x - width / 2.0, 0.0, self.width() - width))
        rect = QtCore.QRectF(left_edge, 25.0, width, 16.0)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(7, 11, 18, 150))
        painter.drawRoundedRect(rect, 5.0, 5.0)
        painter.setPen(QtGui.QColor(240, 244, 249, 240))
        painter.drawText(rect, QtCore.Qt.AlignCenter, value_text)


class MeasuredIntegerSlider(DatasetGammaSlider):
    """Integer control drawn with a compact live measurement below its handle."""

    valueChanged = QtCore.pyqtSignal(int)

    def __init__(
        self,
        *,
        display_scale: float = 1.0,
        decimals: int = 0,
        accessible_name: str = "Value",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._display_scale = max(1.0e-12, float(display_scale))
        self._display_decimals = max(0, int(decimals))
        self.setAccessibleName(accessible_name)

    def setRange(self, minimum: int, maximum: int) -> None:
        self._minimum = float(int(minimum))
        self._maximum = float(max(int(minimum) + 1, int(maximum)))
        self.setValue(int(round(self._value)))

    def setValue(self, value: float, *, emit: bool = False) -> None:
        value = float(int(round(np.clip(float(value), self._minimum, self._maximum))))
        changed = not math.isclose(value, self._value)
        self._value = value
        self.update()
        if emit and changed:
            self.valueChanged.emit(int(value))

    def value(self) -> int:
        return int(round(self._value))

    def _format_value(self) -> str:
        value = self._value / self._display_scale
        return f"{value:.{self._display_decimals}f}"


class LiquidDisplayToggle(QtWidgets.QPushButton):
    """Small glass switch with an explicit green/red state."""

    def __init__(
        self,
        checked: bool = True,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("LiquidDisplayToggle")
        self.setCheckable(True)
        self.setChecked(bool(checked))
        self.setFixedSize(78, 32)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        bounds = QtCore.QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        on = self.isChecked()
        state_color = QtGui.QColor("#19A85B" if on else "#E13B22")
        if not self.isEnabled():
            # Keep the ON/OFF meaning visible even before a layer is available.
            # Disabled controls are quieter, but OFF must still read as red.
            state_color.setAlpha(145)
        fill = QtGui.QColor(state_color)
        fill.setAlpha(54 if self.isEnabled() else 25)
        painter.setPen(QtGui.QPen(state_color, 2.0))
        painter.setBrush(fill)
        painter.drawRoundedRect(bounds, bounds.height() / 2.0, bounds.height() / 2.0)

        knob_radius = 11.0
        knob_x = bounds.right() - 13.0 if on else bounds.left() + 13.0
        knob_gradient = QtGui.QRadialGradient(
            QtCore.QPointF(knob_x - 3.0, bounds.center().y() - 4.0),
            knob_radius * 1.5,
        )
        knob_gradient.setColorAt(0.0, QtGui.QColor(255, 255, 255, 235))
        edge = QtGui.QColor(state_color)
        edge.setAlpha(215)
        knob_gradient.setColorAt(1.0, edge)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 175), 1.0))
        painter.setBrush(knob_gradient)
        painter.drawEllipse(
            QtCore.QPointF(knob_x, bounds.center().y()),
            knob_radius,
            knob_radius,
        )

        font = QtGui.QFont(self.font())
        font.setBold(True)
        font.setPointSizeF(max(8.5, font.pointSizeF() - 0.5))
        painter.setFont(font)
        painter.setPen(
            QtGui.QColor(255, 255, 255, 235 if self.isEnabled() else 190)
        )
        text_rect = QtCore.QRectF(bounds)
        if on:
            text_rect.setRight(knob_x - knob_radius - 1.0)
            text = "ON"
        else:
            text_rect.setLeft(knob_x + knob_radius + 1.0)
            text = "OFF"
        painter.drawText(text_rect, QtCore.Qt.AlignCenter, text)


class DisplayColorSwatchButton(QtWidgets.QToolButton):
    """Circular color menu used by the four compact display rows."""

    def __init__(
        self,
        color: str,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._swatch_color = QtGui.QColor(color)
        self.setObjectName("DisplayColorSwatchButton")
        self.setFixedSize(34, 34)
        self.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAccessibleName("Display color")

    def setSwatchColor(self, color: QtGui.QColor | str) -> None:
        candidate = QtGui.QColor(color)
        if candidate.isValid():
            self._swatch_color = candidate
            self.update()

    def swatchColor(self) -> QtGui.QColor:
        return QtGui.QColor(self._swatch_color)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        widget_painter = QtGui.QPainter(self)
        widget_painter.setRenderHint(QtGui.QPainter.Antialiasing)
        color = QtGui.QColor(self._swatch_color)
        if not self.isEnabled():
            color.setAlpha(85)

        # The colour disc goes to its own layer so the glass above it has
        # something real to bend, same as the timeline knob. The old version
        # was a radial gradient pretending to be glass, which is why it read
        # as a plastic bead.
        ratio = float(self.devicePixelRatioF())
        layer = QtGui.QImage(
            max(1, int(round(self.width() * ratio))),
            max(1, int(round(self.height() * ratio))),
            QtGui.QImage.Format_ARGB32,
        )
        layer.setDevicePixelRatio(ratio)
        layer.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(layer)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        # Centred now. The old centre was pushed 1.5px left to make room for
        # the arrow that is gone.
        center = QtCore.QPointF(self.width() / 2.0, self.height() / 2.0)
        radius = 12.0
        disc = QtGui.QRadialGradient(
            QtCore.QPointF(center.x() - radius * 0.28, center.y() - radius * 0.32),
            radius * 1.7,
        )
        disc.setColorAt(0.0, QtGui.QColor(color).lighter(132))
        disc.setColorAt(0.58, color)
        disc.setColorAt(1.0, QtGui.QColor(color).darker(142))
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(disc)
        painter.drawEllipse(center, radius, radius)
        painter.end()

        widget_painter.drawImage(0, 0, layer)

        body = QtCore.QRectF(
            center.x() - radius, center.y() - radius, radius * 2.0, radius * 2.0
        )
        cast = QtGui.QColor(color)
        cast.setAlpha(104 if self.isDown() else 68)
        paint_liquid_glass(
            widget_painter,
            body,
            radius,
            dark=_widget_uses_dark_glass(self),
            backdrop=layer,
            tint=cast,
            pressed=self.isDown(),
        )

        # No dropdown marker of any kind. The ball is the control: clicking it
        # opens the colour list, and a 4px triangle parked off its edge only
        # ever read as a stray white speck.


class WheelSafeComboBox(QtWidgets.QComboBox):
    """Keep accidental panel scrolling from selecting a different option."""

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _forward_wheel_to_parent_scroll_area(self, event)


class ConfigHistoryComboBox(WheelSafeComboBox):
    """Show short YAML names while retaining complete paths for execution."""

    pathSelected = QtCore.pyqtSignal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(18)
        self.currentIndexChanged.connect(self._emit_selected_path)

    def text(self) -> str:
        data = self.currentData(QtCore.Qt.UserRole)
        return str(data or "")

    def setText(self, value: str) -> None:
        path = Path(value).expanduser().resolve(strict=False)
        text = str(path)
        index = self.findData(text, role=QtCore.Qt.UserRole)
        if index < 0:
            self.insertItem(0, path.name, text)
            index = 0
        self.blockSignals(True)
        self.setCurrentIndex(index)
        self.blockSignals(False)
        self.setToolTip(text)

    def set_paths(self, paths: list[Path], current: Path) -> None:
        current_text = str(current.expanduser().resolve(strict=False))
        self.blockSignals(True)
        self.clear()
        for path in paths:
            resolved = path.expanduser().resolve(strict=False)
            self.addItem(resolved.name, str(resolved))
            self.setItemData(
                self.count() - 1,
                str(resolved),
                QtCore.Qt.ToolTipRole,
            )
        self.blockSignals(False)
        self.setText(current_text)

    def _emit_selected_path(self, index: int) -> None:
        if index < 0:
            return
        path = str(self.itemData(index, QtCore.Qt.UserRole) or "")
        if path:
            self.setToolTip(path)
            self.pathSelected.emit(path)


def _collapse_hidden_form_rows(form: QtWidgets.QFormLayout) -> int:
    """Take hidden rows out of a form so they stop reserving height.

    Hiding a widget inside a QFormLayout does not give its row back. The row
    keeps its slot and its vertical spacing, so a form of hidden legacy
    controls still pushes everything below it down. That is where the empty
    band at the top of the Voxel panel came from, 56px of reserved nothing
    above the first visible row.

    takeRow is used rather than removeRow because the widgets are still live
    model state, read and written by the calibration code. They keep their
    parent, so taking the row only detaches them from the layout.
    """

    removed = 0
    for row in range(form.rowCount() - 1, -1, -1):
        entries = [
            form.itemAt(row, role)
            for role in (
                QtWidgets.QFormLayout.LabelRole,
                QtWidgets.QFormLayout.FieldRole,
                QtWidgets.QFormLayout.SpanningRole,
            )
        ]
        widgets = [item.widget() for item in entries if item is not None]
        widgets = [widget for widget in widgets if widget is not None]
        if not widgets or any(not widget.isHidden() for widget in widgets):
            continue
        form.takeRow(row)
        removed += 1
    return removed


class SequenceStepButton(QtWidgets.QPushButton):
    """Compact previous or next frame button drawn as a clear triangle."""

    def __init__(self, direction: int, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.direction = -1 if direction < 0 else 1
        self.setFixedSize(34, 52)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        label = "Previous frame" if self.direction < 0 else "Next frame"
        self.setToolTip(label)
        self.setAccessibleName(label)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        color = self.palette().color(QtGui.QPalette.ButtonText)
        if not self.isEnabled():
            color.setAlpha(90)
        elif self.underMouse():
            color = self.palette().color(QtGui.QPalette.Highlight)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        center = QtCore.QPointF(self.width() / 2.0, self.height() / 2.0)
        half_width = 9.0
        half_height = 12.0
        if self.direction < 0:
            points = (
                QtCore.QPointF(center.x() - half_width, center.y()),
                QtCore.QPointF(center.x() + half_width, center.y() - half_height),
                QtCore.QPointF(center.x() + half_width, center.y() + half_height),
            )
        else:
            points = (
                QtCore.QPointF(center.x() + half_width, center.y()),
                QtCore.QPointF(center.x() - half_width, center.y() - half_height),
                QtCore.QPointF(center.x() - half_width, center.y() + half_height),
            )
        painter.drawPolygon(QtGui.QPolygonF(points))


class SequencePlayButton(QtWidgets.QPushButton):
    """Circular playback button with play, pause, and loading glyphs."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        self._playback_state = "play"
        super().__init__("Play", parent)
        self.setFixedSize(54, 54)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self._sync_accessibility()

    def setText(self, text: str) -> None:
        lowered = str(text).strip().lower()
        if lowered == "pause":
            state = "pause"
        elif lowered.startswith(("loading", "preparing")):
            state = "loading"
        else:
            state = "play"
        self.set_playback_state(state)

    def set_playback_state(self, state: str) -> None:
        state = state if state in {"play", "pause", "loading"} else "play"
        self._playback_state = state
        visible_text = {"play": "Play", "pause": "Pause", "loading": "Loading..."}[state]
        QtWidgets.QPushButton.setText(self, visible_text)
        self._sync_accessibility()
        self.update()

    def _sync_accessibility(self) -> None:
        if not hasattr(self, "setAccessibleName"):
            return
        state = self._playback_state
        label = "Pause sequence" if state == "pause" else "Play sequence"
        if state == "loading":
            label = "Loading full resolution frame"
        self.setToolTip(label)
        self.setAccessibleName(label)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        bounds = QtCore.QRectF(3.0, 3.0, self.width() - 6.0, self.height() - 6.0)
        dark = _widget_uses_dark_glass(self)
        # The accent colour bleeding into the glass is the refraction the
        # button was missing. It brightens on hover and press so the light
        # looks like it is actually bending around the control.
        cast = self.palette().color(QtGui.QPalette.Highlight)
        cast.setAlpha(56)
        if self.underMouse() and self.isEnabled():
            cast.setAlpha(104)
        if self.isDown():
            cast.setAlpha(168)
        if not self.isEnabled():
            cast.setAlpha(24)
        paint_liquid_glass(
            painter,
            bounds,
            bounds.height() / 2.0,
            dark=dark,
            tint=cast,
            pressed=self.isDown(),
        )

        glyph = self.palette().color(QtGui.QPalette.ButtonText)
        if self.isDown():
            glyph = self.palette().color(QtGui.QPalette.HighlightedText)
        if not self.isEnabled():
            glyph.setAlpha(90)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(glyph)
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        if self._playback_state == "pause":
            painter.drawRoundedRect(QtCore.QRectF(cx - 9.0, cy - 12.0, 6.0, 24.0), 2.0, 2.0)
            painter.drawRoundedRect(QtCore.QRectF(cx + 3.0, cy - 12.0, 6.0, 24.0), 2.0, 2.0)
        elif self._playback_state == "loading":
            for offset in (-8.0, 0.0, 8.0):
                painter.drawEllipse(QtCore.QPointF(cx + offset, cy), 2.6, 2.6)
        else:
            painter.drawPolygon(
                QtGui.QPolygonF(
                    (
                        QtCore.QPointF(cx - 7.0, cy - 12.0),
                        QtCore.QPointF(cx + 12.0, cy),
                        QtCore.QPointF(cx - 7.0, cy + 12.0),
                    )
                )
            )


class SequenceTimelineSlider(WheelSafeSlider):
    """Timeline slider with frame ticks and start, current, and end values."""

    playPauseRequested = QtCore.pyqtSignal()
    previousFrameRequested = QtCore.pyqtSignal()
    nextFrameRequested = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(QtCore.Qt.Horizontal, parent)
        self._frame_numbers: list[int] = []
        # Keep the timeline easy to use while giving more vertical room to the viewer.
        self.setMinimumHeight(46)
        self.setTracking(True)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        # The current-frame bubble is drawn by this widget's own paintEvent.
        # It deliberately has no child overlay widget of its own: a separate
        # translucent child is a second composited surface, and this slider
        # lives inside SequenceControls, which is both a native window
        # (WA_NativeWindow, for the Cocoa glass sibling) and the source of a
        # QGraphicsDropShadowEffect. Qt renders an effect's source subtree
        # into a cached offscreen pixmap and invalidates only the sub-rect a
        # child reports dirty, so the previously drawn bubble stayed in that
        # cache and composited alongside the new one -- two frame labels on
        # one bar, surviving both update() and repaint() on the child.
        # Painting the bubble here means one widget, one surface, one bubble.
        self._bubble_text = ""
        self._bubble_rect = QtCore.QRect()
        self._deformation = GlassDragDeformation(self)
        self.valueChanged.connect(self._position_value_bubble)
        self.rangeChanged.connect(self._position_value_bubble)
        QtCore.QTimer.singleShot(0, self._position_value_bubble)

    def set_frame_numbers(self, numbers: list[int]) -> None:
        self._frame_numbers = [int(number) for number in numbers]
        self._position_value_bubble()
        self.update()

    def displayed_frame_number(self, index: int | None = None) -> int:
        value = self.value() if index is None else int(index)
        if self._frame_numbers:
            position = min(max(0, value), len(self._frame_numbers) - 1)
            return self._frame_numbers[position]
        return value

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(520, 46)

    def _track_geometry(self) -> tuple[float, float, float]:
        left = 10.0
        right = max(left + 1.0, float(self.width()) - 10.0)
        return left, right, 21.0

    def _position_for_value(self, value: int) -> float:
        left, right, _ = self._track_geometry()
        span = max(1, self.maximum() - self.minimum())
        ratio = (int(value) - self.minimum()) / float(span)
        return left + np.clip(ratio, 0.0, 1.0) * (right - left)

    def _value_for_position(self, x: float) -> int:
        left, right, _ = self._track_geometry()
        if right <= left:
            return self.minimum()
        ratio = np.clip((float(x) - left) / (right - left), 0.0, 1.0)
        return int(round(self.minimum() + ratio * (self.maximum() - self.minimum())))

    def bubble_rect(self) -> QtCore.QRect:
        return QtCore.QRect(self._bubble_rect)

    def bubble_center_x(self) -> int:
        return self._bubble_rect.center().x()

    def bubble_text(self) -> str:
        return self._bubble_text

    def _position_value_bubble(self, *_args) -> None:
        if not hasattr(self, "_bubble_rect"):
            return
        current_text = str(self.displayed_frame_number())
        knob_font = QtGui.QFont(self.font())
        knob_font.setBold(True)
        metrics = QtGui.QFontMetrics(knob_font)
        bubble_width = max(46, metrics.horizontalAdvance(current_text) + 28)
        bubble_height = 28
        _left, _right, track_y = self._track_geometry()
        current_x = self._position_for_value(self.value())
        bubble_x = int(
            round(
                min(
                    max(2.0, current_x - bubble_width / 2.0),
                    max(2.0, float(self.width() - bubble_width - 2)),
                )
            )
        )
        # The knob straddles the track the way the iOS volume handle does,
        # so the live frame number rides inside the glass instead of
        # floating in a separate tag above it.
        bubble_y = int(round(track_y - bubble_height / 2.0))
        bubble_rect = QtCore.QRect(bubble_x, bubble_y, bubble_width, bubble_height)
        if current_text == self._bubble_text and bubble_rect == self._bubble_rect:
            return
        self._bubble_text = current_text
        self._bubble_rect = bubble_rect
        # Always invalidate the whole slider, never just the bubble's own
        # rectangle. A partial dirty region is what let a stale bubble
        # survive inside the parent's cached graphics-effect pixmap.
        self.update()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._position_value_bubble()

    def sliderChange(self, change: QtWidgets.QAbstractSlider.SliderChange) -> None:
        super().sliderChange(change)
        if not hasattr(self, "_bubble_rect"):
            return
        if change in (
            QtWidgets.QAbstractSlider.SliderValueChange,
            QtWidgets.QAbstractSlider.SliderRangeChange,
        ):
            # Playback blocks valueChanged while it synchronizes Napari. The
            # bubble still must follow the slider's authoritative value.
            self._position_value_bubble()
            self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self.setFocus(QtCore.Qt.MouseFocusReason)
        self.setSliderDown(True)
        self._deformation.begin(event.localPos().x())
        self.setSliderPosition(self._value_for_position(event.localPos().x()))
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self.isSliderDown():
            super().mouseMoveEvent(event)
            return
        self._deformation.track(event.localPos().x())
        self.setSliderPosition(self._value_for_position(event.localPos().x()))
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or not self.isSliderDown():
            super().mouseReleaseEvent(event)
            return
        self.setSliderPosition(self._value_for_position(event.localPos().x()))
        self.setSliderDown(False)
        self._deformation.release()
        self._position_value_bubble()
        self.update()
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.modifiers() not in (QtCore.Qt.NoModifier, QtCore.Qt.KeypadModifier):
            super().keyPressEvent(event)
            return
        key = event.key()
        if key == QtCore.Qt.Key_Space:
            if not event.isAutoRepeat():
                self.playPauseRequested.emit()
            event.accept()
            return
        if key in (QtCore.Qt.Key_A, QtCore.Qt.Key_Left):
            self.previousFrameRequested.emit()
            event.accept()
            return
        if key in (QtCore.Qt.Key_D, QtCore.Qt.Key_Right):
            self.nextFrameRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        widget_painter = QtGui.QPainter(self)
        # This widget paints over translucent native glass. Clear its previous
        # backing-store pixels first or the old value bubble remains visible
        # after the handle moves (for example both frame 0 and frame 7).
        widget_painter.setCompositionMode(QtGui.QPainter.CompositionMode_Source)
        widget_painter.fillRect(self.rect(), QtCore.Qt.transparent)
        widget_painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceOver)

        # Everything under the knob goes to its own layer first. The knob then
        # has something real to bend, which is what separates glass from a
        # gradient painted to look like glass.
        ratio = float(self.devicePixelRatioF())
        layer = QtGui.QImage(
            max(1, int(round(self.width() * ratio))),
            max(1, int(round(self.height() * ratio))),
            QtGui.QImage.Format_ARGB32,
        )
        layer.setDevicePixelRatio(ratio)
        layer.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(layer)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        left, right, track_y = self._track_geometry()
        active = self.palette().color(QtGui.QPalette.Highlight)
        track = self.palette().color(QtGui.QPalette.Mid)
        text = self.palette().color(QtGui.QPalette.WindowText)
        muted = self.palette().color(QtGui.QPalette.Mid)
        background = self.palette().color(QtGui.QPalette.Base)
        current_x = self._position_for_value(self.value())

        painter.setPen(QtGui.QPen(track, 2.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(right, track_y))
        painter.setPen(QtGui.QPen(active, 3.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(QtCore.QPointF(left, track_y), QtCore.QPointF(current_x, track_y))

        knob = QtCore.QRectF(self._bubble_rect)
        range_size = max(0, self.maximum() - self.minimum())
        tick_count = min(10, range_size)
        if tick_count > 0:
            label_every = 2 if (right - left) / tick_count >= 42.0 else 0
            tick_font = QtGui.QFont(self.font())
            tick_font.setPointSizeF(max(8.0, tick_font.pointSizeF() - 2.0))
            painter.setFont(tick_font)
            for tick in range(tick_count + 1):
                index = int(round(self.minimum() + range_size * tick / tick_count))
                x = self._position_for_value(index)
                painter.setPen(QtGui.QPen(muted, 1.0))
                painter.drawLine(QtCore.QPointF(x, track_y - 5.0), QtCore.QPointF(x, track_y + 5.0))
                if tick in (0, tick_count) or not label_every or tick % label_every:
                    continue
                label_box = QtCore.QRectF(x - 24.0, track_y + 11.0, 48.0, 14.0)
                # The knob carries the live number, so a scale label it
                # covers is just clutter fighting the glass for the pixel.
                if not knob.isEmpty() and knob.adjusted(-3, -3, 3, 3).intersects(label_box):
                    continue
                label = str(self.displayed_frame_number(index))
                painter.setPen(muted)
                painter.drawText(
                    label_box,
                    QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop,
                    label,
                )

        edge_font = QtGui.QFont(self.font())
        edge_font.setBold(True)
        painter.setFont(edge_font)
        painter.setPen(text)
        end_text = str(self.displayed_frame_number(self.maximum()))
        # The moving bubble already shows the current frame. Drawing minimum at
        # the same x position left a second stale-looking "0" after dragging.
        painter.drawText(
            QtCore.QRectF(right - 24.0, track_y - 8.0, 48.0, 16.0),
            QtCore.Qt.AlignHCenter | QtCore.Qt.AlignVCenter,
            end_text,
        )

        painter.end()

        # Bar first, then the knob refracting the bar that is now behind it.
        widget_painter.drawImage(0, 0, layer)
        widget_painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self._paint_value_knob(widget_painter, layer, track_y, active)

    def _paint_value_knob(
        self,
        painter: QtGui.QPainter,
        layer: QtGui.QImage,
        track_y: float,
        active: QtGui.QColor,
    ) -> None:
        """Draw the glass handle carrying the current frame number.

        This shares the slider's one paintEvent, so the knob cannot outlive
        the surface it was drawn on: the whole widget rect is repainted every
        time, and the previous position is overwritten rather than left
        behind in a separate child surface or a cached effect pixmap.
        """

        if not self._bubble_rect or self._bubble_rect.isEmpty():
            return
        dark = _widget_uses_dark_glass(self)
        body = QtCore.QRectF(self._bubble_rect)
        if self.isSliderDown():
            body = body.adjusted(-1.0, -1.0, 1.0, 1.0)
        body = self._deformation.apply(body)
        radius = body.height() / 2.0

        cast = QtGui.QColor(active)
        cast.setAlpha(72 if self.isSliderDown() else 46)
        paint_liquid_glass(
            painter,
            body,
            radius,
            dark=dark,
            backdrop=layer,
            tint=cast,
            pressed=self.isSliderDown(),
        )

        knob_font = QtGui.QFont(self.font())
        knob_font.setBold(True)
        painter.setFont(knob_font)
        # Dark glass stays translucent, so the number needs a legible shadow
        # rather than a solid plate behind it.
        painter.setPen(QtGui.QColor(0, 0, 0, 120 if dark else 46))
        painter.drawText(
            body.adjusted(0.0, 1.0, 0.0, 1.0),
            QtCore.Qt.AlignCenter,
            self._bubble_text,
        )
        painter.setPen(
            QtGui.QColor(255, 255, 255, 246) if dark else QtGui.QColor(23, 32, 51)
        )
        painter.drawText(body, QtCore.Qt.AlignCenter, self._bubble_text)


class SliceTimelineSlider(SequenceTimelineSlider):
    """A shorter timeline used for the spatial Z slice in 2D view."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(46)
        self.setMaximumHeight(46)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(520, 46)

    def _track_geometry(self) -> tuple[float, float, float]:
        left = 10.0
        right = max(left + 1.0, float(self.width()) - 10.0)
        return left, right, 21.0

    def displayed_frame_number(self, index: int | None = None) -> int:
        return (self.value() if index is None else int(index)) + 1


class GuardedHorizontalRow(QtWidgets.QWidget):
    """A compact row that always reserves paint clearance around its controls.

    Styled buttons can paint a border a little beyond the text metrics used by
    a parent form layout.  A plain QWidget row therefore becomes fragile when
    the platform style or application font changes.  This row makes the safe
    space part of its own size hint, so the following form row cannot move into
    the controls' painted area.
    """

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        vertical_clearance: int = 10,
        spacing: int = 8,
    ) -> None:
        super().__init__(parent)
        self._vertical_clearance = max(0, int(vertical_clearance))
        self.content_layout = QtWidgets.QHBoxLayout(self)
        self.content_layout.setContentsMargins(
            0,
            self._vertical_clearance,
            0,
            self._vertical_clearance,
        )
        self.content_layout.setSpacing(max(0, int(spacing)))
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )

    @property
    def vertical_clearance(self) -> int:
        return self._vertical_clearance

    def _guarded_size_hint(self, base_hint: QtCore.QSize) -> QtCore.QSize:
        layout_hint = self.content_layout.sizeHint().expandedTo(
            self.content_layout.minimumSize()
        )
        child_height = 0
        for index in range(self.content_layout.count()):
            widget = self.content_layout.itemAt(index).widget()
            if widget is None:
                continue
            child_height = max(
                child_height,
                widget.minimumHeight(),
                widget.minimumSizeHint().height(),
                widget.sizeHint().height(),
            )
        required_height = child_height + (2 * self._vertical_clearance)
        return QtCore.QSize(
            max(base_hint.width(), layout_hint.width()),
            max(base_hint.height(), layout_hint.height(), required_height),
        )

    def sizeHint(self) -> QtCore.QSize:
        return self._guarded_size_hint(super().sizeHint())

    def minimumSizeHint(self) -> QtCore.QSize:
        return self._guarded_size_hint(super().minimumSizeHint())

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (
            QtCore.QEvent.FontChange,
            QtCore.QEvent.StyleChange,
            QtCore.QEvent.ApplicationFontChange,
        ):
            self.content_layout.invalidate()
            self.updateGeometry()


class CollapsibleSection(QtWidgets.QFrame):
    """A compact control section whose body can be hidden without rebuilding it."""

    expandedChanged = QtCore.pyqtSignal(bool)

    def __init__(self, title: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._expanded = True
        self.setObjectName("CollapsibleSection")

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.header = QtWidgets.QFrame(self)
        self.header.setObjectName("SectionHeader")
        header_layout = QtWidgets.QHBoxLayout(self.header)
        header_layout.setContentsMargins(12, 7, 7, 7)
        header_layout.setSpacing(8)

        self.title_label = QtWidgets.QLabel(title, self.header)
        self.title_label.setObjectName("SectionTitle")
        header_layout.addWidget(self.title_label, 1)

        self.toggle_button = QtWidgets.QToolButton(self.header)
        self.toggle_button.setObjectName("SectionToggleButton")
        self.toggle_button.setFixedSize(24, 24)
        self.toggle_button.setAutoRaise(True)
        self.toggle_button.clicked.connect(self.toggle)
        header_layout.addWidget(self.toggle_button)
        outer.addWidget(self.header)

        self.body = QtWidgets.QWidget(self)
        self.body.setObjectName("SectionBody")
        outer.addWidget(self.body)
        self._refresh_toggle_button()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.body.setVisible(expanded)
        self.updateGeometry()
        self._refresh_toggle_button()
        self.expandedChanged.emit(expanded)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def _refresh_toggle_button(self) -> None:
        if self._expanded:
            self.toggle_button.setArrowType(QtCore.Qt.DownArrow)
            action = "Collapse"
        else:
            self.toggle_button.setArrowType(QtCore.Qt.RightArrow)
            action = "Expand"
        title = self.title_label.text()
        self.toggle_button.setToolTip(f"{action} {title}")
        self.toggle_button.setAccessibleName(f"{action} {title}")


class PanelHeightResizeHandle(QtWidgets.QWidget):
    """Small bottom-edge handle used to resize an in-canvas control panel."""

    heightRequested = QtCore.pyqtSignal(int)
    resizeFinished = QtCore.pyqtSignal(int)

    def __init__(
        self,
        target: QtWidgets.QWidget,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._target = target
        self._drag_start_y: int | None = None
        self._drag_start_height = 0
        self.setObjectName("PanelHeightResizeHandle")
        self.setFixedHeight(10)
        self.setCursor(QtCore.Qt.SizeVerCursor)
        self.setToolTip("Drag to resize this panel")
        self.setAccessibleName("Resize voxel and display panel")
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )

    def _requested_height(self, event: QtGui.QMouseEvent) -> int:
        if self._drag_start_y is None:
            return self._target.height()
        return self._drag_start_height + event.globalPos().y() - self._drag_start_y

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self._drag_start_y = event.globalPos().y()
        self._drag_start_height = self._target.height()
        self.grabMouse()
        self.update()
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_start_y is None or not (event.buttons() & QtCore.Qt.LeftButton):
            super().mouseMoveEvent(event)
            return
        self.heightRequested.emit(self._requested_height(event))
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or self._drag_start_y is None:
            super().mouseReleaseEvent(event)
            return
        requested_height = self._requested_height(event)
        self.heightRequested.emit(requested_height)
        self._drag_start_y = None
        self.releaseMouse()
        self.update()
        self.resizeFinished.emit(requested_height)
        event.accept()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        color = QtGui.QColor(235, 241, 249, 155 if self._drag_start_y is not None else 90)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        width = min(74.0, max(34.0, float(self.width()) * 0.18))
        rect = QtCore.QRectF(
            (float(self.width()) - width) * 0.5,
            (float(self.height()) - 3.0) * 0.5,
            width,
            3.0,
        )
        painter.drawRoundedRect(rect, 1.5, 1.5)


class ViewerHostFrame(QtWidgets.QFrame):
    """Keep compact corner actions above the embedded napari widget."""

    resized = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._corner_widgets: list[QtWidgets.QWidget] = []
        self._center_overlay_widget: QtWidgets.QWidget | None = None
        self._top_right_panel_widget: QtWidgets.QWidget | None = None
        self._top_left_button_widget: QtWidgets.QWidget | None = None
        self._top_left_mode_widget: QtWidgets.QWidget | None = None
        self._top_left_panel_widget: QtWidgets.QWidget | None = None
        self._bottom_overlay_widget: QtWidgets.QWidget | None = None
        self._bottom_overlay_toggle: QtWidgets.QWidget | None = None
        self._top_left_x_offset = 0

    def set_corner_widget(self, widget: QtWidgets.QWidget) -> None:
        self.set_corner_widgets(widget)

    def set_corner_widgets(self, *widgets: QtWidgets.QWidget) -> None:
        self._corner_widgets = list(widgets)
        for widget in self._corner_widgets:
            widget.setParent(self)
        self.position_corner_widget()

    def position_corner_widget(self) -> None:
        if not self._corner_widgets:
            return
        margin = 10
        spacing = 6
        total_width = sum(widget.width() for widget in self._corner_widgets)
        total_width += spacing * max(0, len(self._corner_widgets) - 1)
        x = max(margin, self.width() - total_width - margin)
        for widget in self._corner_widgets:
            widget.move(x, margin)
            widget.raise_()
            x += widget.width() + spacing

    def set_center_overlay_widget(self, widget: QtWidgets.QWidget) -> None:
        self._center_overlay_widget = widget
        widget.setParent(self)
        self.position_center_overlay_widget()

    def position_center_overlay_widget(self) -> None:
        widget = self._center_overlay_widget
        if widget is None:
            return
        widget.adjustSize()
        widget.move(max(10, (self.width() - widget.width()) // 2), 16)
        widget.raise_()

    def set_top_right_panel_widget(self, widget: QtWidgets.QWidget) -> None:
        self._top_right_panel_widget = widget
        widget.setParent(self)
        self.position_top_right_panel_widget()

    def position_top_right_panel_widget(self) -> None:
        widget = self._top_right_panel_widget
        if widget is None:
            return
        widget.adjustSize()
        margin = 10
        widget.move(max(margin, self.width() - widget.width() - margin), 50)
        widget.raise_()

    def set_top_left_widgets(
        self,
        button: QtWidgets.QWidget,
        panel: QtWidgets.QWidget,
        mode_button: QtWidgets.QWidget | None = None,
    ) -> None:
        self._top_left_button_widget = button
        self._top_left_mode_widget = mode_button
        self._top_left_panel_widget = panel
        button.setParent(self)
        if mode_button is not None:
            mode_button.setParent(self)
        panel.setParent(self)
        self.position_top_left_widgets()

    def set_top_left_x_offset(self, offset: int) -> None:
        """Move canvas controls aside when another overlay occupies the corner."""

        self._top_left_x_offset = max(0, int(offset))
        self.position_top_left_widgets()

    def position_top_left_widgets(self) -> None:
        button = self._top_left_button_widget
        panel = self._top_left_panel_widget
        if button is None or panel is None:
            return
        margin = 10
        x = margin + self._top_left_x_offset
        button.move(x, margin)
        mode_button = self._top_left_mode_widget
        if mode_button is not None:
            mode_button.move(x + button.width() + 6, margin)
            mode_button.raise_()
        if not panel.property("userResizablePanel"):
            panel.adjustSize()
        panel.move(x, margin + button.height() + 10)
        button.raise_()
        panel.raise_()

    def set_bottom_overlay_widgets(
        self,
        panel: QtWidgets.QWidget,
        toggle: QtWidgets.QWidget,
    ) -> None:
        self._bottom_overlay_widget = panel
        self._bottom_overlay_toggle = toggle
        panel.setParent(self)
        toggle.setParent(self)
        self.position_bottom_overlay_widgets()

    def position_bottom_overlay_widgets(self) -> None:
        panel = self._bottom_overlay_widget
        toggle = self._bottom_overlay_toggle
        if panel is None or toggle is None:
            return
        margin = 10
        # Reserve a real lane for the collapse button so it cannot cover the
        # final frame value at the right edge of either slider.
        panel_width = max(260, self.width() - margin * 2 - 40)
        panel.setFixedWidth(panel_width)
        panel.adjustSize()
        panel.move(margin, max(margin, self.height() - panel.height() - margin))
        toggle.move(
            max(margin, self.width() - toggle.width() - margin - 6),
            max(margin, self.height() - toggle.height() - margin - 6),
        )
        panel.raise_()
        toggle.raise_()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self.position_corner_widget()
        self.position_center_overlay_widget()
        self.position_top_right_panel_widget()
        self.position_top_left_widgets()
        self.position_bottom_overlay_widgets()
        self.resized.emit()


class DimensionModeToolButton(QtWidgets.QToolButton):
    """Studio 2D and 3D switch with a small stacked-slice icon."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        # Glass plate instead of the stylesheet rectangle. These float
        # over the 3D canvas, where a flat chip reads as pasted on.
        glass_painter = QtGui.QPainter(self)
        paint_glass_tool_button(self, glass_painter)
        glass_painter.end()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        color = self.palette().color(QtGui.QPalette.ButtonText)
        color.setAlpha(225 if self.isChecked() else 165)
        painter.setPen(QtGui.QPen(color, 1.5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.setBrush(QtCore.Qt.NoBrush)
        center = QtCore.QPointF(self.width() / 2.0, self.height() / 2.0)
        if self.isChecked():
            for offset in (-4.0, 0.0, 4.0):
                painter.drawRoundedRect(
                    QtCore.QRectF(center.x() - 7.0, center.y() - 4.0 + offset, 14.0, 8.0),
                    2.0,
                    2.0,
                )
        else:
            painter.drawRoundedRect(
                QtCore.QRectF(center.x() - 7.5, center.y() - 6.0, 15.0, 12.0),
                2.0,
                2.0,
            )
            painter.drawLine(
                QtCore.QPointF(center.x() - 4.0, center.y()),
                QtCore.QPointF(center.x() + 4.0, center.y()),
            )

class FullscreenToolButton(QtWidgets.QToolButton):
    """Draw a high contrast full screen icon that follows the active palette."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._exit_mode = False

    def set_exit_mode(self, enabled: bool) -> None:
        self._exit_mode = bool(enabled)
        self.update()

    def is_exit_mode(self) -> bool:
        return self._exit_mode

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        # Glass plate instead of the stylesheet rectangle. These float
        # over the 3D canvas, where a flat chip reads as pasted on.
        glass_painter = QtGui.QPainter(self)
        paint_glass_tool_button(self, glass_painter)
        glass_painter.end()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        color = self.palette().color(QtGui.QPalette.ButtonText)
        if not self.isEnabled():
            color.setAlpha(110)
        pen = QtGui.QPen(color, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
        painter.setPen(pen)

        cx = self.width() * 0.5
        cy = self.height() * 0.5
        if self._exit_mode:
            corners = (
                ((cx - 7, cy - 2), (cx - 2, cy - 2), (cx - 2, cy - 7)),
                ((cx + 7, cy - 2), (cx + 2, cy - 2), (cx + 2, cy - 7)),
                ((cx - 7, cy + 2), (cx - 2, cy + 2), (cx - 2, cy + 7)),
                ((cx + 7, cy + 2), (cx + 2, cy + 2), (cx + 2, cy + 7)),
            )
        else:
            corners = (
                ((cx - 2, cy - 7), (cx - 7, cy - 7), (cx - 7, cy - 2)),
                ((cx + 2, cy - 7), (cx + 7, cy - 7), (cx + 7, cy - 2)),
                ((cx - 2, cy + 7), (cx - 7, cy + 7), (cx - 7, cy + 2)),
                ((cx + 2, cy + 7), (cx + 7, cy + 7), (cx + 7, cy + 2)),
            )
        for start, corner, end in corners:
            path = QtGui.QPainterPath(QtCore.QPointF(*start))
            path.lineTo(QtCore.QPointF(*corner))
            path.lineTo(QtCore.QPointF(*end))
            painter.drawPath(path)


class CameraViewToolButton(QtWidgets.QToolButton):
    """Draw a compact eye that shows the safe 3D camera mode."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        # Glass plate instead of the stylesheet rectangle. These float
        # over the 3D canvas, where a flat chip reads as pasted on.
        glass_painter = QtGui.QPainter(self)
        paint_glass_tool_button(self, glass_painter)
        glass_painter.end()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        outline = self.palette().color(QtGui.QPalette.ButtonText)
        outline.setAlpha(210 if self.isChecked() else 155)
        if not self.isEnabled():
            outline.setAlpha(90)
        painter.setPen(
            QtGui.QPen(
                outline,
                1.7,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
                QtCore.Qt.RoundJoin,
            )
        )
        painter.setBrush(QtCore.Qt.NoBrush)

        cx = self.width() * 0.5
        cy = self.height() * 0.5
        eye = QtGui.QPainterPath(QtCore.QPointF(cx - 8.0, cy))
        eye.cubicTo(cx - 4.8, cy - 5.0, cx + 4.8, cy - 5.0, cx + 8.0, cy)
        eye.cubicTo(cx + 4.8, cy + 5.0, cx - 4.8, cy + 5.0, cx - 8.0, cy)
        painter.drawPath(eye)

        iris = self.palette().color(QtGui.QPalette.Highlight)
        iris.setAlpha(220 if self.isChecked() else 145)
        if not self.isEnabled():
            iris.setAlpha(75)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(iris)
        painter.drawEllipse(QtCore.QPointF(cx, cy), 3.0, 3.0)

        pupil = self.palette().color(QtGui.QPalette.ButtonText)
        pupil.setAlpha(225 if self.isEnabled() else 90)
        painter.setBrush(pupil)
        painter.drawEllipse(QtCore.QPointF(cx, cy), 1.25, 1.25)


class NapariToolsButton(QtWidgets.QToolButton):
    """Draw a compact wrench for the optional native napari panels."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        # Glass plate instead of the stylesheet rectangle. These float
        # over the 3D canvas, where a flat chip reads as pasted on.
        glass_painter = QtGui.QPainter(self)
        paint_glass_tool_button(self, glass_painter)
        glass_painter.end()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        color = self.palette().color(QtGui.QPalette.ButtonText)
        color.setAlpha(220 if self.isChecked() else 155)
        if not self.isEnabled():
            color.setAlpha(90)
        painter.setPen(
            QtGui.QPen(
                color,
                2.0,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
                QtCore.Qt.RoundJoin,
            )
        )
        painter.setBrush(QtCore.Qt.NoBrush)

        center = QtCore.QPointF(self.width() * 0.5, self.height() * 0.5)
        painter.save()
        painter.translate(center)
        painter.rotate(-42.0)
        painter.drawLine(QtCore.QPointF(0.0, -1.5), QtCore.QPointF(0.0, 8.0))
        painter.drawEllipse(QtCore.QPointF(0.0, 10.0), 2.2, 2.2)
        jaw = QtGui.QPainterPath(QtCore.QPointF(-4.5, -9.0))
        jaw.cubicTo(-5.2, -4.0, -2.5, -1.0, 0.0, -1.0)
        jaw.cubicTo(2.5, -1.0, 5.2, -4.0, 4.5, -9.0)
        jaw.lineTo(QtCore.QPointF(1.7, -6.3))
        jaw.lineTo(QtCore.QPointF(-1.7, -6.3))
        jaw.closeSubpath()
        painter.drawPath(jaw)
        painter.restore()


class DiagnosticModeToolButton(QtWidgets.QToolButton):
    """Overlay toggle for diagnostic mode, drawn as a magnifier with a dot."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        paint_glass_tool_button(self, painter)
        # On used to be HighlightedText against ButtonText at alpha 190, a
        # difference you had to already know about to see. On now fills the
        # plate with the same green the display toggles use and inverts the
        # glass, so the state reads from across the window.
        on = self.isChecked() and self.isEnabled()
        if on:
            # Same body as the glass plate underneath, so the green fills it
            # rather than sitting on it as a circle with the plate's corners
            # showing around the outside.
            plate = QtCore.QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
            corner = min(11.0, plate.height() / 2.0)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(25, 168, 91, 248))
            painter.drawRoundedRect(plate, corner, corner)
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 205), 1.2))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRoundedRect(plate, corner, corner)

        color = self.palette().color(QtGui.QPalette.ButtonText)
        if not self.isEnabled():
            color.setAlpha(90)
        elif on:
            # Dark glass over the green, so the lens reads as cut out of it.
            color = QtGui.QColor(12, 30, 20, 255)
        else:
            color.setAlpha(190)
        center = QtCore.QPointF(self.width() / 2.0 - 1.5, self.height() / 2.0 - 1.5)
        painter.setPen(
            QtGui.QPen(color, 2.1 if on else 1.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        )
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawEllipse(center, 5.6, 5.6)
        painter.drawLine(
            QtCore.QPointF(center.x() + 4.2, center.y() + 4.2),
            QtCore.QPointF(center.x() + 8.4, center.y() + 8.4),
        )
        # The dot inside the lens is the cell being looked at.
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(center, 1.9, 1.9)


class OverlayVisibilityButton(QtWidgets.QToolButton):
    """Draw a compact icon for comparing the image with its cell overlays."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._observation_mode = ""

    def set_observation_mode(self, mode: str) -> None:
        self._observation_mode = str(mode)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        # Glass plate instead of the stylesheet rectangle. These float
        # over the 3D canvas, where a flat chip reads as pasted on.
        glass_painter = QtGui.QPainter(self)
        paint_glass_tool_button(self, glass_painter)
        glass_painter.end()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        mode_colors = {
            "edit": QtGui.QColor(184, 94, 255),
            "centers": QtGui.QColor(62, 224, 132),
            "combined": QtGui.QColor(81, 183, 255),
        }
        color = mode_colors.get(
            self._observation_mode,
            self.palette().color(QtGui.QPalette.ButtonText),
        )
        color.setAlpha(235 if self._observation_mode else 175)
        if not self.isEnabled():
            color.setAlpha(90)
        painter.setPen(QtGui.QPen(color, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.setBrush(QtCore.Qt.NoBrush)
        center = QtCore.QPointF(self.width() * 0.5, self.height() * 0.5)
        painter.drawEllipse(center, 7.5, 5.0)
        painter.drawEllipse(center, 3.0, 2.2)
        painter.drawLine(QtCore.QPointF(center.x() - 8.5, center.y() + 8.0),
                         QtCore.QPointF(center.x() + 8.5, center.y() - 8.0))


class NewViewerToolButton(QtWidgets.QToolButton):
    """Single-click choices for synchronized or independent 3D workspaces."""

    doubleClicked = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setText("+")
        self.setToolTip("Single click: synchronized views. Double click: independent window.")
        self.setAccessibleName("3D view layout")
        self._ignore_double_release = False
        self._single_click_timer = QtCore.QTimer(self)
        self._single_click_timer.setSingleShot(True)
        self._single_click_timer.timeout.connect(lambda: self.clicked.emit())
        self.clicked.connect(self._show_layout_menu)

    def _show_layout_menu(self) -> None:
        if self.menu() is not None:
            self.menu().popup(self.mapToGlobal(QtCore.QPoint(0, self.height())))

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.setDown(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.setDown(False)
            if self._ignore_double_release:
                self._ignore_double_release = False
            elif self.rect().contains(event.pos()):
                self._single_click_timer.start(QtWidgets.QApplication.doubleClickInterval())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self._single_click_timer.stop()
            self.setDown(False)
            self._ignore_double_release = True
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


TIFF_FRAME_PATTERNS = (
    re.compile(r"(?:^|[^a-z0-9])(?:frame|timepoint|time|tp)[\s_.-]*(\d+)(?=$|[^0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])t[\s_.-]*(\d+)(?=$|[^0-9])", re.IGNORECASE),
)


def infer_tiff_frame_number(path: Path) -> int | None:
    """Find the frame number without confusing later channel or Z numbers."""

    stem = Path(path).stem
    for pattern in TIFF_FRAME_PATTERNS:
        match = pattern.search(stem)
        if match is not None:
            return int(match.group(1))
    trailing = re.search(r"(\d+)$", stem)
    if trailing is not None:
        return int(trailing.group(1))
    numbers = re.findall(r"\d+", stem)
    return int(numbers[-1]) if numbers else None


def natural_tiff_sort_key(path: Path) -> tuple[object, ...]:
    """Return a stable key that orders TIFF names by their numeric parts."""

    parts = re.split(r"(\d+)", path.name.casefold())
    tokens = tuple((1, int(part)) if part.isdigit() else (0, part) for part in parts if part)
    frame = infer_tiff_frame_number(path)
    return (0, frame, tokens, path.name.casefold(), path.name) if frame is not None else (
        1,
        0,
        tokens,
        path.name.casefold(),
        path.name,
    )


def is_tiff_input_file(path: Path) -> bool:
    """Return true only for real TIFF inputs, not hidden macOS sidecar files."""

    candidate = Path(path)
    return (
        candidate.is_file()
        and candidate.suffix.lower() in TIFF_EXTENSIONS
        and not candidate.name.startswith(".")
    )


def discover_tiff_sequence(directory: Path) -> list[Path]:
    """Return the TIFF files directly inside a directory in natural frame order."""

    root = Path(directory).expanduser()
    if not root.is_dir():
        return []
    paths = [path for path in root.iterdir() if is_tiff_input_file(path)]
    return sorted(paths, key=natural_tiff_sort_key)


def _frame_number_from_path(path: Path, fallback: int = 0) -> int:
    frame = infer_tiff_frame_number(path)
    return frame if frame is not None else int(fallback)


def dataset_voxel_size_fallback(
    path: Path,
) -> tuple[tuple[float, float, float], str] | None:
    """Return a conservative fallback only for datasets we can identify safely."""

    normalized = str(Path(path).expanduser()).casefold()
    if "pavak_2026" in normalized or "pavac_2026" in normalized:
        # CleanData is a channel crop of the Pavac acquisition and keeps the
        # original XY/Z sampling. Its TIFF pages do not carry calibration and
        # the authoritative XML lives in a sibling original-data directory, so
        # the generic nearby-XML search cannot discover it. This explicit
        # dataset profile keeps viewer ellipsoids, geodesic distances and mesh
        # physical coordinates on the same 4:1 Z/XY scale used by Cell Lumen.
        return (0.1625, 0.1625, 0.65), "Pavac PAVAK_2026 acquisition fallback"
    # The Cell Tracking Challenge distributes this simulated HL-60 dataset as
    # Fluo-N3DH-SIM+. Its TIFF frames do not contain the published calibration,
    # so the otherwise safe manual fallback of z=7 would stretch this volume.
    if "fluo-n3dh-sim+" in normalized or "hl60" in normalized or "hl-60" in normalized:
        return (0.125, 0.125, 0.2), "HL-60 Fluo-N3DH-SIM+ dataset fallback"
    if "fluo-c3dh-a549" in normalized or "a549 lung cancer" in normalized:
        return (0.126, 0.126, 1.0), "A549 Fluo-C3DH-A549 dataset fallback"
    if "fluo-n3dl-dro" in normalized or "drosophila melanogaster" in normalized:
        return (0.406, 0.406, 2.03), "Drosophila Fluo-N3DL-DRO dataset fallback"
    if "c.elegans" in normalized or "fluo-n3dh-ce" in normalized:
        return (1.0, 1.0, 7.0), "C. elegans dataset fallback"
    if "biohub - cell tracking during development" in normalized:
        return (0.40625, 0.40625, 1.625), "Biohub dataset fallback"
    return None


def _positive_float(value: object) -> float | None:
    """Return a positive TIFF metadata value, including rational tag values."""

    try:
        if isinstance(value, tuple) and len(value) == 2:
            number = float(value[0]) / float(value[1])
        else:
            number = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _micrometres_per_unit(unit: object | None) -> float | None:
    """Convert common microscopy length units to micrometres."""

    normalized = str(unit or "µm").strip().casefold().replace("μ", "µ")
    factors = {
        "µm": 1.0,
        "um": 1.0,
        "micrometer": 1.0,
        "micrometre": 1.0,
        "micron": 1.0,
        "microns": 1.0,
        "nm": 0.001,
        "nanometer": 0.001,
        "nanometre": 0.001,
        "mm": 1000.0,
        "millimeter": 1000.0,
        "millimetre": 1000.0,
        "m": 1_000_000.0,
        "meter": 1_000_000.0,
        "metre": 1_000_000.0,
    }
    return factors.get(normalized)


def _value_in_micrometres(value: object, unit: object | None) -> float | None:
    number = _positive_float(value)
    factor = _micrometres_per_unit(unit)
    return number * factor if number is not None and factor is not None else None


def _tiff_resolution_micrometres(tif: object) -> dict[str, tuple[float, str]]:
    """Read standard TIFF XY and verified CTC Z resolution tags."""

    try:
        page = tif.pages[0]
        tags = page.tags
        raw_unit = tags["ResolutionUnit"].value
        try:
            unit_code = int(raw_unit)
        except (TypeError, ValueError):
            unit_code = 0
        unit_text = str(raw_unit).casefold()
        if unit_code == 2 or "inch" in unit_text:
            micrometres_per_resolution_unit = 25_400.0
        elif unit_code == 3 or "centimeter" in unit_text or "centimetre" in unit_text:
            micrometres_per_resolution_unit = 10_000.0
        else:
            return {}
        values: dict[str, tuple[float, str]] = {}
        for axis, tag_name in (("x", "XResolution"), ("y", "YResolution")):
            pixels_per_unit = _positive_float(tags[tag_name].value)
            if pixels_per_unit is not None:
                value = micrometres_per_resolution_unit / pixels_per_unit
                values[axis] = (value, f"{axis}={value:.4g} from TIFF resolution")

        # Cell Tracking Challenge TIFFs use the private rational tag 65001 for
        # Z pixels per resolution unit.  Require the companion zero-valued tag
        # 65000 before interpreting it so unrelated private TIFF tags are not
        # mistaken for a voxel calibration.
        ctc_marker = tags.get(65000)
        ctc_z_resolution = tags.get(65001)
        marker_value: float | None = None
        if ctc_marker is not None:
            raw_marker = ctc_marker.value
            try:
                if isinstance(raw_marker, tuple) and len(raw_marker) == 2:
                    marker_value = float(raw_marker[0]) / float(raw_marker[1])
                else:
                    marker_value = float(raw_marker)
            except (TypeError, ValueError, ZeroDivisionError):
                marker_value = None
        if marker_value == 0.0 and ctc_z_resolution is not None:
            pixels_per_unit = _positive_float(ctc_z_resolution.value)
            if pixels_per_unit is not None:
                value = micrometres_per_resolution_unit / pixels_per_unit
                values["z"] = (
                    value,
                    f"z={value:.4g} from CTC TIFF resolution tag",
                )
        return values
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return {}


def _nearby_xml_voxel_size(path: Path) -> dict[str, tuple[float, str]]:
    """Read one unambiguous XYZ calibration from nearby dataset XML files."""

    parent = Path(path).expanduser().parent
    candidates = sorted(
        {
            *parent.glob("*.xml"),
            *parent.glob("*/*.xml"),
        }
    )
    calibrations: dict[tuple[float, float], list[Path]] = {}
    for candidate in candidates:
        try:
            root = ET.parse(candidate).getroot()
        except (ET.ParseError, OSError):
            continue
        for element in root.iter():
            if element.tag.rsplit("}", 1)[-1].casefold() != "resolution":
                continue
            xy_value = _positive_float(element.attrib.get("xyRes"))
            z_value = _positive_float(element.attrib.get("zRes"))
            if xy_value is None or z_value is None:
                continue
            key = (round(xy_value, 12), round(z_value, 12))
            calibrations.setdefault(key, []).append(candidate)

    # Conflicting sidecars are not safe to guess between.  A repeated value in
    # original and edited XML files is still one unambiguous calibration.
    if len(calibrations) != 1:
        return {}
    (xy_value, z_value), sources = next(iter(calibrations.items()))
    source_name = sorted(sources)[0].name
    return {
        "x": (xy_value, f"x={xy_value:.4g} from dataset XML {source_name}"),
        "y": (xy_value, f"y={xy_value:.4g} from dataset XML {source_name}"),
        "z": (z_value, f"z={z_value:.4g} from dataset XML {source_name}"),
    }


def read_tiff_voxel_size_metadata(path: Path) -> dict[str, tuple[float, str]]:
    """Read calibrated TIFF or nearby dataset voxel sizes without guessing."""

    metadata_values: dict[str, tuple[float, str]] = {}
    try:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            imagej = tif.imagej_metadata or {}
            if isinstance(imagej, dict) and imagej.get("spacing") is not None:
                value = _value_in_micrometres(imagej["spacing"], imagej.get("unit"))
                if value is not None:
                    metadata_values["z"] = (value, f"z={value:.4g} from ImageJ spacing")

            ome = tif.ome_metadata or ""
            for axis in ("X", "Y", "Z"):
                match = re.search(rf'PhysicalSize{axis}="([^"]+)"', ome)
                if match is None:
                    continue
                unit_match = re.search(rf'PhysicalSize{axis}Unit="([^"]+)"', ome)
                value = _value_in_micrometres(
                    match.group(1),
                    unit_match.group(1) if unit_match is not None else "µm",
                )
                if value is not None:
                    metadata_values[axis.lower()] = (value, f"{axis.lower()}={value:.4g} from OME")

            for axis, value in _tiff_resolution_micrometres(tif).items():
                metadata_values.setdefault(axis, value)
    except Exception:
        return {}
    for axis, value in _nearby_xml_voxel_size(path).items():
        metadata_values.setdefault(axis, value)
    return metadata_values


def resolve_tiff_voxel_size(
    path: Path,
    *,
    manual_override: tuple[float, float, float] | None = None,
) -> tuple[dict[str, tuple[float, str]], str]:
    """Resolve one complete XYZ voxel triplet without inheriting old auto values."""

    metadata_values = read_tiff_voxel_size_metadata(path)
    selected_values = dict(metadata_values)
    fallback = dataset_voxel_size_fallback(path)
    if fallback is not None:
        fallback_values, fallback_label = fallback
        for axis, value in zip(("x", "y", "z"), fallback_values):
            metadata_note = metadata_values.get(axis, (0.0, ""))[1]
            low_priority_tiff_value = (
                "from TIFF resolution" in metadata_note
                or "from CTC TIFF resolution tag" in metadata_note
            )
            # Published dataset profiles fill missing axes and replace the
            # rounded resolution tags shipped by known CTC datasets. OME and
            # ImageJ physical-size metadata remain authoritative.
            if axis not in metadata_values or low_priority_tiff_value:
                selected_values[axis] = (
                    value,
                    f"{axis}={value:.4g} from {fallback_label}",
                )

    missing_axes = [axis for axis in ("x", "y", "z") if axis not in selected_values]
    if not missing_axes:
        return selected_values, "automatic"

    if manual_override is not None:
        return {
            axis: (value, f"{axis}={value:.4g} from manual override")
            for axis, value in zip(("x", "y", "z"), manual_override)
        }, "manual"

    known_values = [selected_values[axis][0] for axis in ("x", "y", "z") if axis in selected_values]
    if known_values:
        inferred_value = float(sum(known_values) / len(known_values))
        for axis in missing_axes:
            selected_values[axis] = (
                inferred_value,
                f"{axis}={inferred_value:.4g} from isotropic missing-axis fallback",
            )
        return selected_values, "automatic inferred"

    return {
        axis: (value, f"{axis}={value:.4g} from uncalibrated isotropic default")
        for axis, value in zip(("x", "y", "z"), DEFAULT_UNCALIBRATED_VOXEL_SIZE)
    }, "automatic default"


@dataclass
class ManualCell:
    name: str
    frame: int
    category: str
    x: float
    y: float
    z: float
    a: float = 13.0
    b: float = 13.0
    c: float = 8.0
    theta_x: float = 0.0
    theta_y: float = 0.0
    theta_z: float = 0.0
    pair_id: str = ""
    pair_role: str = ""
    finalized: bool = False
    notes: str = ""
    order: int = 0
    source_csv_row: int = -1
    source_template_csv_row: int = -1
    source_node_id: str = ""
    source_parent_id: str = ""
    lineage_root_id: str = ""
    lineage_color_rgb: tuple[float, float, float] | None = None
    lineage_age: int = 0
    lineage_cell_type: str = ""
    manual_lineage_linked: bool = False

    @property
    def cell_type(self) -> str:
        if self.category == "split":
            return "Cell type 2"
        if self.category == "pre_split":
            return "Cell type 3"
        return "Cell type 1"


def read_volume(path: Path) -> np.ndarray:
    try:
        import tifffile

        data = np.asarray(tifffile.imread(path))
    except Exception:
        data = None

    if data is not None:
        if data.ndim == 2:
            return data[None, :, :]
        if data.ndim == 3 and data.shape[-1] in (3, 4):
            if cv2 is not None:
                gray = cv2.cvtColor(data[..., :3], cv2.COLOR_RGB2GRAY)
            else:
                gray = np.mean(data[..., :3], axis=-1)
            return np.asarray(gray)[None, :, :]
        if data.ndim == 4 and data.shape[-1] in (3, 4):
            return np.mean(data[..., :3], axis=-1).astype(np.float32)
        return data

    if cv2 is not None:
        ok, pages = cv2.imreadmulti(str(path), [], cv2.IMREAD_UNCHANGED)
    else:
        ok, pages = False, []
    if ok and pages and cv2 is not None:
        gray_pages: list[np.ndarray] = []
        for page in pages:
            if page.ndim == 3:
                if page.shape[-1] == 4:
                    page = page[..., :3]
                page = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
            gray_pages.append(np.asarray(page))
        if len(gray_pages) == 1:
            return gray_pages[0][None, :, :]
        return np.stack(gray_pages, axis=0)

    raise ValueError(f"Cannot read TIFF stack: {path}")


def is_drosophila_embryo_path(path: Path | str | None) -> bool:
    if path is None:
        return False
    normalized = str(path).lower().replace("_", " ").replace("-", " ")
    return "drosophila" in normalized and "embryo" in normalized


def resolve_annotation_mask_path(source: Path | str, frame: int) -> Path:
    """Resolve a TRA directory, man_track.txt, or mask TIFF to one frame mask."""
    path = Path(source).expanduser()
    if path.is_dir():
        directory = path
    elif path.suffix.lower() == ".txt":
        directory = path.parent
    elif path.suffix.lower() in TIFF_EXTENSIONS:
        match = re.fullmatch(r"man_track(\d+)", path.stem, flags=re.IGNORECASE)
        if match and int(match.group(1)) == int(frame):
            return path
        directory = path.parent
    else:
        directory = path.parent
    return directory / f"man_track{int(frame):03d}.tif"


def annotation_centroids_from_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return nonzero label ids and their centroids in raw ZYX voxel coordinates."""
    labels_volume = np.asarray(mask)
    if labels_volume.ndim != 3:
        raise ValueError(f"Annotation mask must be a 3D stack, got shape={labels_volume.shape}.")
    positions = np.nonzero(labels_volume)
    if len(positions[0]) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float32)
    voxel_labels = labels_volume[positions].astype(np.int64, copy=False)
    max_label = int(voxel_labels.max())
    counts = np.bincount(voxel_labels, minlength=max_label + 1)
    label_ids = np.flatnonzero(counts)
    label_ids = label_ids[label_ids != 0]
    if len(label_ids) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float32)
    coordinate_sums = [
        np.bincount(voxel_labels, weights=axis, minlength=max_label + 1)
        for axis in positions
    ]
    centroids = np.column_stack(
        [axis_sums[label_ids] / counts[label_ids] for axis_sums in coordinate_sums]
    ).astype(np.float32)
    return label_ids.astype(np.int64, copy=False), centroids


def _normalized_csv_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _csv_alias_value(row: dict[str, str], aliases: tuple[str, ...]) -> str:
    wanted = {_normalized_csv_key(alias) for alias in aliases}
    for key, value in row.items():
        if _normalized_csv_key(key) not in wanted:
            continue
        text = str(value or "").strip()
        if text:
            return text
    return ""


def _valid_lineage_reference(value: str) -> bool:
    return str(value).strip().casefold() not in {
        "",
        "-1",
        "none",
        "null",
        "nan",
        "no_parent",
        "noparent",
    }


def lineage_metadata_for_csv_rows(
    rows: list[dict[str, str]],
) -> list[tuple[str, str, str, tuple[float, float, float]]]:
    """Resolve node, parent, founder, and stable RGB color for every CSV row."""

    node_aliases = (
        "node_id",
        "nodeId",
        "cell_id",
        "cellId",
        "track_id",
        "trackId",
        "id",
    )
    parent_aliases = (
        "parent_id",
        "parentId",
        "parent_track_id",
        "parentTrackId",
        "track_parent_id",
        "trackParentId",
        "mother_id",
        "motherId",
        "parent_name",
        "parentName",
        "predecessor",
        "parent",
    )
    root_aliases = (
        "lineage_root",
        "lineageRoot",
        "lineage_id",
        "lineageId",
        "lineage",
        "root_id",
        "rootId",
        "root_track_id",
        "rootTrackId",
        "founder_id",
        "founderId",
        "founder",
        "family_id",
        "familyId",
        "family",
    )

    node_ids: list[str] = []
    parent_ids: list[str] = []
    explicit_roots: list[str] = []
    names: list[str] = []
    parent_by_node: dict[str, str] = {}
    for row_index, row in enumerate(rows):
        name = _csv_alias_value(row, CSV_COLUMN_ALIASES["name"])
        node_id = _csv_alias_value(row, node_aliases) or name or f"row_{row_index + 2}"
        parent_id = _csv_alias_value(row, parent_aliases)
        if not _valid_lineage_reference(parent_id) or parent_id == node_id:
            parent_id = ""
        manual_schema = bool(_csv_alias_value(row, ("manualLineageLinked",)))
        if not parent_id and name and not manual_schema:
            parent_id = lineage_parent(name) or ""
        explicit_root = _csv_alias_value(row, root_aliases)
        node_ids.append(node_id)
        parent_ids.append(parent_id)
        explicit_roots.append(explicit_root)
        names.append(name)
        if parent_id:
            parent_by_node.setdefault(node_id, parent_id)

    roots: list[str] = []
    for node_id, parent_id, explicit_root, name in zip(
        node_ids,
        parent_ids,
        explicit_roots,
        names,
    ):
        if _valid_lineage_reference(explicit_root):
            root_id = explicit_root
        elif parent_id:
            current = node_id
            visited: set[str] = set()
            while current in parent_by_node and current not in visited:
                visited.add(current)
                current = parent_by_node[current]
            root_id = current
        else:
            root_id = lineage_root(name) if name else node_id
        roots.append(root_id)

    root_order = list(dict.fromkeys(roots))
    root_colors = {
        root_id: colorsys.hsv_to_rgb((0.08 + index * 0.61803398875) % 1.0, 0.72, 1.0)
        for index, root_id in enumerate(root_order)
    }
    metadata: list[tuple[str, str, str, tuple[float, float, float]]] = []
    for row, node_id, parent_id, root_id in zip(rows, node_ids, parent_ids, roots):
        stored_color = _csv_alias_value(row, ("lineageColor", "lineage_color"))
        color = root_colors[root_id]
        if re.fullmatch(r"#[0-9a-fA-F]{6}", stored_color):
            color = tuple(int(stored_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
        metadata.append((node_id, parent_id, root_id, color))
    return metadata


def normalize_csv_field(name: str) -> str:
    """Fold a header to letters and digits so spelling stops mattering."""

    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


# Roles, each with the spellings seen in the wild, most specific first. Three
# ground truth files sitting in one folder used three different names for the
# same three things, so nothing here may be a single hardcoded column.
CSV_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "file": ("file", "filename", "sourcefile", "sourceimage", "image", "imagefile", "tif", "tiff", "imagepath", "path"),
    "frame": ("frame", "frameindex", "framenumber", "timepoint", "timeindex", "time", "t"),
    "name": ("name", "cellname", "cellid", "labelid", "gtlabel", "trackid", "label", "track", "cell", "id"),
    "x": ("x", "displayx", "fixedx", "centroidx", "centerx", "xcenter", "posx", "xpos", "cx"),
    "y": ("y", "displayy", "fixedy", "centroidy", "centery", "ycenter", "posy", "ypos", "cy"),
    # Bare z is format dependent; explicit raw columns must take precedence.
    "z": ("z", "displayz", "zraw", "zrawslice", "zslice", "sliceindex", "centroidz", "centerz", "zcenter", "posz", "zpos", "cz"),
    "z_raw": ("displayz", "rawz", "voxelz", "zraw", "zrawslice", "zslice", "sliceindex"),
    # Already multiplied by the display scale, so these get divided back out.
    "z_scaled": ("zinterp", "fixedzinterp", "zscaledforcelluniverse", "zscaled", "zdisplay", "zphysical"),
    "a": ("majorradius", "aradius", "radiusa", "semiaxisa", "axisa", "ra"),
    "b": ("bradius", "middleradius", "radiusb", "semiaxisb", "axisb", "rb"),
    "c": ("minorradius", "cradius", "radiusc", "semiaxisc", "axisc", "rc"),
    "display_c": ("displaycradius",),
    "theta_x": ("thetax", "anglex", "rotationx", "rotx"),
    "theta_y": ("thetay", "angley", "rotationy", "roty"),
    "theta_z": ("thetaz", "anglez", "rotationz", "rotz"),
    "bbox_x_min": ("bboxxmin", "xmin", "minx"),
    "bbox_x_max": ("bboxxmax", "xmax", "maxx"),
    "bbox_y_min": ("bboxymin", "ymin", "miny"),
    "bbox_y_max": ("bboxymax", "ymax", "maxy"),
    "bbox_z_min": ("bboxzmin", "zmin", "minz"),
    "bbox_z_max": ("bboxzmax", "zmax", "maxz"),
}


def resolve_csv_columns(fieldnames) -> dict[str, str]:
    """Map each role to the column that fills it, by folded name.

    Returns only the roles the file actually has, so callers decide what is
    required rather than every reader insisting on one house spelling.
    """

    lookup: dict[str, str] = {}
    for field in fieldnames or ():
        folded = normalize_csv_field(field)
        # First column wins a name, so a duplicate header cannot shadow it.
        lookup.setdefault(folded, field)
    resolved: dict[str, str] = {}
    for role, aliases in CSV_COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lookup:
                resolved[role] = lookup[alias]
                break
    return resolved


def _csv_row_z_scale(row: dict[str, str], fallback: float) -> float:
    """Use a file's calibration when decoding/rewriting its scaled columns.

    Raw slice coordinates do not depend on today's display settings. Older
    Pavac review files used 0.163 XY spacing, whereas current TIFFs use 0.1625.
    Replacing the saved scale would silently change the annotation on save.
    """
    values = {normalize_csv_field(key): value for key, value in row.items()}
    try:
        x, y, z = (float(values[f"voxelsize{axis}"]) for axis in "xyz")
        if all(math.isfinite(value) and value > 0 for value in (x, y, z)):
            return z / (0.5 * (x + y))
    except (KeyError, TypeError, ValueError):
        pass
    return max(1.0e-6, float(fallback))


def result_cells_from_csv_for_sequence(
    source: Path | str,
    volume_paths: list[Path],
    z_display_scale: float,
    *, allow_empty: bool = False,
) -> list[tuple[int, ManualCell]]:
    """Read a CellUniverse cells.csv and map every row to one TIFF time index."""
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"The cells.csv file does not exist: {path}")
    if not volume_paths:
        raise ValueError("Open a TIFF sequence before importing cells.csv.")

    name_to_index = {item.name.casefold(): index for index, item in enumerate(volume_paths)}
    frame_to_indices: dict[int, list[int]] = {}
    for index, item in enumerate(volume_paths):
        frame_number = infer_tiff_frame_number(item)
        if frame_number is not None:
            frame_to_indices.setdefault(int(frame_number), []).append(index)

    scale = max(1.0e-6, float(z_display_scale))
    results: list[tuple[int, ManualCell]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = resolve_csv_columns(reader.fieldnames)
        found = ", ".join(reader.fieldnames or ()) or "none"
        if "x" not in columns or "y" not in columns:
            raise ValueError(
                "This file needs a column for x and one for y. Names like "
                "centroid_x or pos_x are understood too.\n\nColumns found: "
                f"{found}"
            )
        if not {"z", "z_raw", "z_scaled"}.intersection(columns):
            raise ValueError(
                "This file needs a column for z. z_raw, z_slice, z_interp and "
                "z_scaled_for_celluniverse are all understood.\n\nColumns "
                f"found: {found}"
            )
        if "file" not in columns and "frame" not in columns:
            raise ValueError(
                "This file needs either a file column naming each TIFF or a "
                f"frame column numbering them.\n\nColumns found: {found}"
            )
        # Radii stay optional. A ground truth is often centroids only, and
        # refusing to draw one because it carries no ellipsoid was the reason
        # this reader could not open its own project's annotations.
        has_radii = {"a", "c"} <= columns.keys()
        has_bbox = {"bbox_x_min", "bbox_x_max"} <= columns.keys()

        rows = list(reader)
        lineage_metadata = lineage_metadata_for_csv_rows(rows)
        for source_row, (row, lineage_data) in enumerate(zip(rows, lineage_metadata)):
            row_number = source_row + 2
            # Merged files may contain rows from different CSV schemas. A
            # blank canonical header must not hide a populated legacy alias.
            row_columns = resolve_csv_columns(
                key for key, value in row.items() if str(value or "").strip()
            )
            schema_fields = list(reader.fieldnames or ())
            saved_schema = _csv_alias_value(row, ("annotationGeometrySchema",))
            if saved_schema:
                try:
                    candidate = json.loads(saved_schema)
                    if isinstance(candidate, list) and all(isinstance(key, str) for key in candidate):
                        schema_fields = candidate
                except (ValueError, TypeError):
                    pass
            schema_columns = resolve_csv_columns(schema_fields)
            has_radii = {"a", "c"} <= schema_columns.keys()
            has_bbox = {"bbox_x_min", "bbox_x_max"} <= schema_columns.keys()
            file_value = (
                str(row.get(row_columns["file"], "")).strip() if "file" in row_columns else ""
            )
            file_value = file_value.replace("\\", "/")
            time_index = name_to_index.get(Path(file_value).name.casefold())
            if time_index is None and file_value:
                frame_number = infer_tiff_frame_number(Path(file_value))
                candidates = frame_to_indices.get(int(frame_number), []) if frame_number is not None else []
                if len(candidates) == 1:
                    time_index = candidates[0]
                elif len(candidates) > 1:
                    # t001.tif may refer to SPIMA_t001.tif alongside an
                    # auxiliary SPIMA_t001_left_half.tif. Prefer the complete
                    # frame stem, never an arbitrary crop/channel candidate.
                    stem = Path(file_value).stem.casefold()
                    suffix_matches = [index for index in candidates if
                        volume_paths[index].stem.casefold().endswith("_" + stem)]
                    canonical = [index for index in candidates if re.search(
                        rf"(?:^|[^a-z0-9])(?:frame|timepoint|time|tp|t)[\s_.-]*0*{frame_number}$",
                        volume_paths[index].stem, re.IGNORECASE)]
                    generic_frame_name = re.fullmatch(r"(?:frame|timepoint|time|tp|t)[\s_.-]*\d+", stem)
                    preferred = suffix_matches or (canonical if generic_frame_name else [])
                    if len(preferred) == 1:
                        time_index = preferred[0]
                    else:
                        raise ValueError(
                            f"Ambiguous TIFF match for CSV row {row_number}: {file_value}. "
                            "Use the exact TIFF filename in the file column. Candidates: "
                            + ", ".join(volume_paths[index].name for index in candidates)
                        )
            if time_index is None and "frame" in row_columns:
                # A file column is not always there. A frame number is enough
                # to place the row, either against the numbers read off the
                # TIFF names or, failing that, as a plain sequence position.
                try:
                    frame_number = int(float(row.get(row_columns["frame"], "")))
                except (TypeError, ValueError):
                    frame_number = None
                if frame_number is not None:
                    candidates = frame_to_indices.get(frame_number, [])
                    if len(candidates) == 1:
                        time_index = candidates[0]
                    elif len(candidates) > 1:
                        canonical = [index for index in candidates if re.search(
                            rf"(?:^|[^a-z0-9])(?:frame|timepoint|time|tp|t)[\s_.-]*0*{frame_number}$",
                            volume_paths[index].stem, re.IGNORECASE)]
                        if len(canonical) != 1:
                            raise ValueError(f"Ambiguous frame {frame_number} on CSV row {row_number}; specify an exact TIFF filename.")
                        time_index = canonical[0]
                    elif not frame_to_indices and 0 <= frame_number < len(volume_paths):
                        time_index = frame_number
            if time_index is None:
                continue

            # A header can be present but blank on an individual row. Resolve
            # populated aliases per row so an empty displayZ never masks rawZ
            # or a valid scaled fallback. Keep schema columns for unit rules.
            row_columns = resolve_csv_columns(
                key for key, value in row.items() if str(value or "").strip()
            )

            def number(*roles: str, default: float = 0.0) -> float:
                for role in roles:
                    key = row_columns.get(role)
                    if key is None:
                        continue
                    value = row.get(key)
                    if value not in (None, ""):
                        try:
                            result = float(value)
                        except (TypeError, ValueError):
                            break
                        if math.isfinite(result):
                            return result
                        break
                return float(default)

            x = number("x")
            y = number("y")
            minor_key = row_columns.get("c")
            physical_output = (
                minor_key is not None
                and normalize_csv_field(minor_key) == "minorradius"
                and row.get(minor_key) not in (None, "")
            )
            row_scale = _csv_row_z_scale(row, scale)
            if "z_raw" in row_columns:
                # displayZ is a raw slice index in our review CSV, even when
                # z appears first in the header and contains the scaled value.
                z = number("z_raw")
            elif "z" in row_columns:
                review_output = "display_c" in schema_columns or any(
                    normalize_csv_field(key) == "displayz" for key in schema_fields
                )
                z = number("z") / row_scale if physical_output or review_output else number("z")
            else:
                # Only a pre scaled column, so the display scale comes back out.
                z = number("z_scaled") / row_scale
            theta_x = number("theta_x")
            theta_y = number("theta_y")
            theta_z = number("theta_z")
            if has_radii:
                a = number("a", default=1.0)
                b = number("b", default=a)
                c = number("c", default=1.0)
            elif has_bbox:
                # No ellipsoid in the file, so the bounding box is the only
                # extent it states. Half of it, floored so nothing collapses.
                a = max(0.5, (number("bbox_x_max") - number("bbox_x_min")) / 2.0)
                b = max(0.5, (number("bbox_y_max") - number("bbox_y_min")) / 2.0)
                c = max(0.5, (number("bbox_z_max") - number("bbox_z_min")) / 2.0)
            else:
                a = b = c = DEFAULT_ANNOTATION_MARKER_RADIUS
            if "display_c" in row_columns:
                c = number("display_c", default=c)
            elif physical_output:
                a, b, c, theta_x, theta_y, theta_z = physical_ellipsoid_to_raw_coordinates(
                    a,
                    b,
                    c,
                    theta_x,
                    theta_y,
                    theta_z,
                    row_scale,
                )
            elif has_radii and "display_c" in schema_columns:
                c /= row_scale
            if min(a, b, c) <= 0.0:
                raise ValueError(f"Invalid ellipsoid radius on cells.csv row {row_number}.")
            results.append(
                (
                    int(time_index),
                    ManualCell(
                        name=(
                            str(row.get(row_columns["name"], "")).strip()
                            if "name" in row_columns
                            else ""
                        )
                        or f"row_{row_number}",
                        frame=_frame_number_from_path(volume_paths[time_index], time_index),
                        category="mature",
                        x=x,
                        y=y,
                        z=z,
                        a=a,
                        b=b,
                        c=c,
                        theta_x=theta_x,
                        theta_y=theta_y,
                        theta_z=theta_z,
                        finalized=True,
                        notes=f"editable cells.csv import from {path.name}",
                        source_csv_row=source_row,
                        source_node_id=lineage_data[0],
                        source_parent_id=lineage_data[1],
                        lineage_root_id=lineage_data[2],
                        lineage_color_rgb=lineage_data[3],
                        manual_lineage_linked=_csv_alias_value(row, ("manualLineageLinked",)).lower() in {"1", "true", "yes"},
                    ),
                )
            )
    if not results and not allow_empty:
        raise ValueError(
            f"No annotation rows in {path.name} matched the opened TIFF sequence. "
            "Check the file/frame columns against TIFF names such as: "
            + ", ".join(item.name for item in volume_paths[:5])
        )
    return results


def unique_nearest_detection_matches(
    annotation_zyx: np.ndarray,
    detection_zyx: np.ndarray,
    scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> list[tuple[int, int, float]]:
    """Match every annotation to one unused detection, prioritizing clear close matches."""
    annotations = np.asarray(annotation_zyx, dtype=np.float32)
    detections = np.asarray(detection_zyx, dtype=np.float32)
    if annotations.ndim != 2 or annotations.shape[1:] != (3,):
        raise ValueError("Annotation centers must have shape (N, 3) in ZYX order.")
    if detections.ndim != 2 or detections.shape[1:] != (3,):
        raise ValueError("Detection centers must have shape (N, 3) in ZYX order.")
    if len(annotations) == 0 or len(detections) == 0:
        return []

    scale = np.asarray(scale_zyx, dtype=np.float32)
    delta = (annotations[:, None, :] - detections[None, :, :]) * scale[None, None, :]
    squared_distances = np.einsum("ijk,ijk->ij", delta, delta, optimize=True)
    annotation_priority = np.argsort(np.min(squared_distances, axis=1), kind="stable")
    used_detections = np.zeros(len(detections), dtype=bool)
    matches: list[tuple[int, int, float]] = []
    for annotation_index in annotation_priority:
        available_distances = squared_distances[annotation_index].copy()
        available_distances[used_detections] = np.inf
        detection_index = int(np.argmin(available_distances))
        distance_squared = float(available_distances[detection_index])
        if not math.isfinite(distance_squared):
            continue
        used_detections[detection_index] = True
        matches.append((int(annotation_index), detection_index, math.sqrt(distance_squared)))
    matches.sort(key=lambda item: item[0])
    return matches


def _read_compatible_sequence_frame(path: Path, shape: tuple[int, int, int], dtype_name: str) -> np.ndarray:
    volume = np.asarray(read_volume(path))
    if volume.ndim != 3:
        raise ValueError(f"{path.name} is not a 3D TIFF stack after loading: shape={volume.shape}")
    if tuple(volume.shape) != tuple(shape):
        raise ValueError(
            f"All TIFF frames in one folder must have the same shape. "
            f"Expected {shape}, but {path.name} has {tuple(volume.shape)}."
        )
    expected_dtype = np.dtype(dtype_name)
    if volume.dtype != expected_dtype:
        raise ValueError(
            f"All TIFF frames in one folder must have the same data type. "
            f"Expected {expected_dtype}, but {path.name} uses {volume.dtype}."
        )
    return volume


def _compatible_tiff_sequence_paths(
    paths: list[Path], shape: tuple[int, int, int], dtype: np.dtype
) -> list[Path]:
    """Ignore incomplete TIFF frames without preventing the usable sequence from opening."""
    import tifffile

    compatible: list[Path] = []
    for path in paths:
        try:
            with tifffile.TiffFile(path) as tif:
                series = tif.series[0]
                candidate_shape = tuple(int(value) for value in series.shape)
                if len(candidate_shape) == 2:
                    candidate_shape = (1, *candidate_shape)
                candidate_dtype = np.dtype(series.dtype)
            if candidate_shape == tuple(shape) and candidate_dtype == np.dtype(dtype):
                compatible.append(path)
        except Exception:
            continue
    return compatible


def sequence_preview_steps(
    shape: tuple[int, int, int],
    dtype: np.dtype,
) -> tuple[int, int, int]:
    """Keep every source voxel when a TIFF sequence is shown in Napari."""
    del shape, dtype
    return (1, 1, 1)


def sequence_preview_factor(shape: tuple[int, int, int], dtype: np.dtype) -> int:
    """Return the largest adaptive playback preview step."""

    return max(sequence_preview_steps(shape, dtype))


def _normalize_preview_steps(factor: int | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(factor, tuple):
        if len(factor) != 3:
            raise ValueError("A TIFF playback preview needs three ZYX steps.")
        return tuple(max(1, int(value)) for value in factor)
    step = max(1, int(factor))
    return (step, step, step)


def _preview_shape(
    shape: tuple[int, int, int],
    factor: int | tuple[int, int, int],
) -> tuple[int, int, int]:
    steps = _normalize_preview_steps(factor)
    return tuple(
        (int(size) + step - 1) // step
        for size, step in zip(shape, steps)
    )


def _read_sequence_preview(
    path: Path,
    shape: tuple[int, int, int],
    dtype_name: str,
    factor: int | tuple[int, int, int],
) -> np.ndarray:
    """Read only the TIFF pages needed by the playback preview when possible."""

    steps = _normalize_preview_steps(factor)
    z_step, y_step, x_step = steps
    if steps == (1, 1, 1):
        return _read_compatible_sequence_frame(path, shape, dtype_name)

    volume: np.ndarray | None = None
    try:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            pages = series.pages
            if tuple(int(value) for value in series.shape) == tuple(shape) and len(pages) == shape[0]:
                selected_pages = list(range(0, shape[0], z_step))
                volume = np.asarray(tif.asarray(key=selected_pages, series=0))
                if volume.ndim == 2:
                    volume = volume[None, :, :]
                volume = volume[:, ::y_step, ::x_step]
    except Exception:
        volume = None

    if volume is None:
        full_volume = _read_compatible_sequence_frame(path, shape, dtype_name)
        volume = full_volume[::z_step, ::y_step, ::x_step]

    expected_dtype = np.dtype(dtype_name)
    expected_shape = _preview_shape(shape, steps)
    if tuple(volume.shape) != expected_shape or volume.dtype != expected_dtype:
        raise ValueError(
            f"Cannot build a playback preview for {path.name}. "
            f"Expected {expected_shape} {expected_dtype}, got {tuple(volume.shape)} {volume.dtype}."
        )
    return np.ascontiguousarray(volume)


class TiffSequenceStore:
    """Load TIFF frames once and share a bounded cache with napari and the editor."""

    def __init__(
        self,
        paths: list[Path],
        first_volume: np.ndarray,
        *,
        preview_factor: int | None = None,
    ) -> None:
        self.paths = tuple(paths)
        self.shape = tuple(int(value) for value in first_volume.shape)
        self.dtype = first_volume.dtype
        self.preview_steps = (
            _normalize_preview_steps(preview_factor)
            if preview_factor is not None
            else sequence_preview_steps(self.shape, self.dtype)
        )
        self.preview_factor = max(self.preview_steps)
        self.preview_shape = _preview_shape(self.shape, self.preview_steps)
        self._lock = threading.RLock()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        self._cache_size_limit = SEQUENCE_CACHE_SIZE
        self._cache_budget_bytes = SEQUENCE_CACHE_BUDGET_BYTES
        self._idle_keep_index: int | None = None
        self._loads_in_progress: dict[int, threading.Event] = {}
        self._preview_lock = threading.RLock()
        self._preview_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._preview_cache_bytes = 0
        self._put_locked(0, first_volume)
        self.remember_preview(0, first_volume)

    @staticmethod
    def _safe_gallery_cache_budget() -> int:
        """Use spare RAM for playback without deliberately pushing macOS into swap."""
        total_bytes = 0
        try:
            total_bytes = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        except (OSError, TypeError, ValueError):
            pass
        available_bytes = 0
        try:
            import psutil

            available_bytes = int(psutil.virtual_memory().available)
        except (ImportError, AttributeError, OSError, RuntimeError):
            pass
        total_limit = int(total_bytes * 0.06) if total_bytes > 0 else SEQUENCE_CACHE_BUDGET_BYTES
        available_limit = (
            min(
                int(available_bytes * 0.25),
                max(0, available_bytes - GALLERY_GT_MIN_FREE_HEADROOM_BYTES),
            )
            if available_bytes > 0
            else SEQUENCE_CACHE_BUDGET_BYTES
        )
        return max(
            64 * 1024 * 1024,
            min(GALLERY_GT_CACHE_BUDGET_BYTES, total_limit, available_limit),
        )

    def prepare_gallery_playback_cache(self, indices: Iterable[int]) -> tuple[int, int, int]:
        """Expand the raw frame cache only when all requested GT frames safely fit."""
        requested = tuple(
            sorted({int(index) for index in indices if 0 <= int(index) < len(self.paths)})
        )
        frame_bytes = int(np.prod(self.shape, dtype=np.int64)) * int(self.dtype.itemsize)
        required_bytes = frame_bytes * len(requested)
        safe_budget = self._safe_gallery_cache_budget()
        if requested and required_bytes <= safe_budget:
            self._cache_size_limit = max(SEQUENCE_CACHE_SIZE, len(requested))
            self._cache_budget_bytes = max(64 * 1024 * 1024, required_bytes)
            return len(requested), required_bytes, safe_budget
        self._cache_size_limit = min(
            GALLERY_GT_CACHE_SIZE,
            max(SEQUENCE_CACHE_SIZE, safe_budget // max(1, frame_bytes)),
        )
        self._cache_budget_bytes = safe_budget
        return 0, required_bytes, safe_budget

    @property
    def preview_enabled(self) -> bool:
        return self.preview_steps != (1, 1, 1)

    def peek(self, index: int) -> np.ndarray | None:
        if not self._lock.acquire(blocking=False):
            return None
        try:
            volume = self._cache.pop(index, None)
            if volume is not None:
                self._cache[index] = volume
            return volume
        finally:
            self._lock.release()

    def load(self, index: int) -> np.ndarray:
        while True:
            with self._lock:
                cached = self._cache.pop(index, None)
                if cached is not None:
                    self._cache[index] = cached
                    return cached
                waiting = self._loads_in_progress.get(index)
                if waiting is None:
                    waiting = threading.Event()
                    self._loads_in_progress[index] = waiting
                    break
            waiting.wait()
        try:
            volume = _read_compatible_sequence_frame(
                self.paths[index],
                self.shape,
                self.dtype.str,
            )
        except Exception:
            with self._lock:
                finished = self._loads_in_progress.pop(index, None)
                if finished is not None:
                    finished.set()
            raise
        with self._lock:
            self._put_locked(index, volume)
            finished = self._loads_in_progress.pop(index, None)
            if finished is not None:
                finished.set()
            return volume

    def _put_locked(self, index: int, volume: np.ndarray) -> None:
        # A decode already in flight may finish after entering idle mode.
        # Return it to its caller, but do not refill the evicted read cache.
        if self._idle_keep_index is not None and index != self._idle_keep_index:
            return
        previous = self._cache.pop(index, None)
        if previous is not None:
            self._cache_bytes -= int(previous.nbytes)
        self._cache[index] = volume
        self._cache_bytes += int(volume.nbytes)
        while len(self._cache) > 1 and (
            len(self._cache) > self._cache_size_limit
            or self._cache_bytes > self._cache_budget_bytes
        ):
            _, removed = self._cache.popitem(last=False)
            self._cache_bytes -= int(removed.nbytes)

    def set_idle(self, idle: bool, current_index: int) -> None:
        """Release spare decoded frames, never the editor's current volume.

        These are read caches, not annotations or edits. Normal cache limits
        resume on interaction/playback; source resolution stays unchanged.
        """
        with self._lock, self._preview_lock:
            self._idle_keep_index = int(current_index) if idle else None
            if not idle:
                return
            for cache in (self._cache, self._preview_cache):
                for index in tuple(cache):
                    if index != self._idle_keep_index:
                        del cache[index]
            self._cache_bytes = sum(int(v.nbytes) for v in self._cache.values())
            self._preview_cache_bytes = sum(int(v.nbytes) for v in self._preview_cache.values())

    def peek_preview(self, index: int) -> np.ndarray | None:
        if not self.preview_enabled:
            return self.peek(index)
        if not self._preview_lock.acquire(blocking=False):
            return None
        try:
            volume = self._preview_cache.pop(index, None)
            if volume is not None:
                self._preview_cache[index] = volume
            return volume
        finally:
            self._preview_lock.release()

    def load_preview(self, index: int) -> np.ndarray:
        if not self.preview_enabled:
            return self.load(index)
        with self._preview_lock:
            cached = self._preview_cache.pop(index, None)
            if cached is not None:
                self._preview_cache[index] = cached
                return cached
        volume = _read_sequence_preview(
            self.paths[index],
            self.shape,
            self.dtype.str,
            self.preview_steps,
        )
        with self._preview_lock:
            cached = self._preview_cache.pop(index, None)
            if cached is not None:
                self._preview_cache[index] = cached
                return cached
            self._put_preview_locked(index, volume)
            return volume

    def remember_preview(self, index: int, full_volume: np.ndarray) -> None:
        if not self.preview_enabled:
            return
        z_step, y_step, x_step = self.preview_steps
        preview = np.ascontiguousarray(
            full_volume[
                ::z_step,
                ::y_step,
                ::x_step,
            ]
        )
        with self._preview_lock:
            self._put_preview_locked(index, preview)

    def _put_preview_locked(self, index: int, volume: np.ndarray) -> None:
        if self._idle_keep_index is not None and index != self._idle_keep_index:
            return
        previous = self._preview_cache.pop(index, None)
        if previous is not None:
            self._preview_cache_bytes -= int(previous.nbytes)
        self._preview_cache[index] = volume
        self._preview_cache_bytes += int(volume.nbytes)
        while len(self._preview_cache) > 1 and (
            len(self._preview_cache) > SEQUENCE_PREVIEW_CACHE_SIZE
            or self._preview_cache_bytes > SEQUENCE_PREVIEW_CACHE_BUDGET_BYTES
        ):
            _, removed = self._preview_cache.popitem(last=False)
            self._preview_cache_bytes -= int(removed.nbytes)


class _SequenceFrameLoadSignals(QtCore.QObject):
    finished = QtCore.pyqtSignal(int, int, object, object)


class _SequenceFrameLoadTask(QtCore.QRunnable):
    def __init__(
        self,
        store: TiffSequenceStore,
        generation: int,
        index: int,
        signals: _SequenceFrameLoadSignals,
    ) -> None:
        super().__init__()
        self.store = store
        self.generation = generation
        self.index = index
        self.signals = signals

    @QtCore.pyqtSlot()
    def run(self) -> None:
        try:
            volume = self.store.load(self.index)
        except Exception as exc:
            try:
                self.signals.finished.emit(self.generation, self.index, None, exc)
            except RuntimeError:
                pass
            return
        try:
            self.signals.finished.emit(self.generation, self.index, volume, None)
        except RuntimeError:
            pass


class _SequencePreviewLoadSignals(QtCore.QObject):
    finished = QtCore.pyqtSignal(int, int, int, object, object)


class _SequencePreviewLoadTask(QtCore.QRunnable):
    def __init__(
        self,
        store: TiffSequenceStore,
        generation: int,
        session: int,
        index: int,
        signals: _SequencePreviewLoadSignals,
    ) -> None:
        super().__init__()
        self.store = store
        self.generation = generation
        self.session = session
        self.index = index
        self.signals = signals

    @QtCore.pyqtSlot()
    def run(self) -> None:
        try:
            volume = self.store.load_preview(self.index)
        except Exception as exc:
            try:
                self.signals.finished.emit(
                    self.generation,
                    self.session,
                    self.index,
                    None,
                    exc,
                )
            except RuntimeError:
                pass
            return
        try:
            self.signals.finished.emit(
                self.generation,
                self.session,
                self.index,
                volume,
                None,
            )
        except RuntimeError:
            pass


def native_contrast_limits(volume: np.ndarray) -> tuple[float, float]:
    data = np.asarray(volume)
    finite = data[np.isfinite(data)] if np.issubdtype(data.dtype, np.floating) else data
    if finite.size == 0:
        return 0.0, 1.0
    low = float(np.min(finite))
    high = float(np.max(finite))
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        return low, low + 1.0
    return low, high


def normalize_u8(image: np.ndarray) -> np.ndarray:
    data = np.asarray(image, dtype=np.float32)
    low, high = np.percentile(data, [1.0, 99.7])
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
        low = float(data.min())
        high = float(data.max())
    if high <= low:
        high = low + 1.0
    return np.clip((data - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)


def qimage_from_bgr(image: np.ndarray) -> QtGui.QImage:
    if cv2 is not None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        rgb = image[..., ::-1].copy()
    height, width = rgb.shape[:2]
    return QtGui.QImage(rgb.data, width, height, width * 3, QtGui.QImage.Format_RGB888).copy()


def gray_to_bgr(gray: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return np.repeat(gray[..., None], 3, axis=2)


def resize_gray_height(gray: np.ndarray, height: int) -> np.ndarray:
    height = max(1, int(height))
    if cv2 is not None:
        return cv2.resize(gray, (gray.shape[1], height), interpolation=cv2.INTER_LINEAR)
    if height == gray.shape[0]:
        return gray
    source_y = np.linspace(0, gray.shape[0] - 1, height)
    low = np.floor(source_y).astype(int)
    high = np.clip(low + 1, 0, gray.shape[0] - 1)
    weight = (source_y - low)[:, None]
    return ((1.0 - weight) * gray[low, :] + weight * gray[high, :]).astype(gray.dtype)


def draw_line(image: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], thickness: int = 1) -> None:
    if cv2 is not None:
        cv2.line(image, p1, p2, color, thickness, cv2.LINE_AA)
        return
    x1, y1 = p1
    x2, y2 = p2
    steps = max(1, int(math.hypot(x2 - x1, y2 - y1)))
    for t in np.linspace(0.0, 1.0, steps + 1):
        x = int(round(x1 + (x2 - x1) * t))
        y = int(round(y1 + (y2 - y1) * t))
        draw_circle(image, (x, y), max(1, thickness), color, filled=True)


def draw_circle(
    image: np.ndarray,
    center: tuple[int, int],
    radius: int,
    color: tuple[int, int, int],
    *,
    filled: bool,
) -> None:
    if cv2 is not None:
        cv2.circle(image, center, radius, color, -1 if filled else 1, cv2.LINE_AA)
        return
    cx, cy = center
    radius = max(1, int(radius))
    y0 = max(0, cy - radius)
    y1 = min(image.shape[0], cy + radius + 1)
    x0 = max(0, cx - radius)
    x1 = min(image.shape[1], cx + radius + 1)
    if y0 >= y1 or x0 >= x1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = (xx - cx) ** 2 + (yy - cy) ** 2
    if filled:
        mask = dist <= radius * radius
    else:
        inner = max(0, radius - 1)
        mask = (dist <= radius * radius) & (dist >= inner * inner)
    image[y0:y1, x0:x1][mask] = color


def draw_ellipse_outline(
    image: np.ndarray,
    center: tuple[int, int],
    axes: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    if cv2 is not None:
        cv2.ellipse(image, center, axes, 0, 0, 360, color, thickness, cv2.LINE_AA)
        return
    cx, cy = center
    rx, ry = max(1, axes[0]), max(1, axes[1])
    previous: tuple[int, int] | None = None
    for angle in np.linspace(0.0, 2.0 * math.pi, 181):
        point = (int(round(cx + rx * math.cos(angle))), int(round(cy + ry * math.sin(angle))))
        if previous is not None:
            draw_line(image, previous, point, color, thickness)
        previous = point


def blend_overlay(base: np.ndarray, overlay: np.ndarray, alpha: float) -> None:
    if cv2 is not None:
        cv2.addWeighted(overlay, alpha, base, 1.0 - alpha, 0, base)
        return
    base[:] = np.clip(overlay.astype(np.float32) * alpha + base.astype(np.float32) * (1.0 - alpha), 0, 255).astype(
        np.uint8
    )


class ProjectionCanvas(QtWidgets.QLabel):
    coordinatePicked = QtCore.pyqtSignal(str, float, float, str)

    def __init__(self, plane: str, title: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.plane = plane
        self.title = title
        self._image_shape: tuple[int, int] = (1, 1)
        self._source_pixmap: QtGui.QPixmap | None = None
        self._dragging = False
        self.setMinimumSize(260, 190)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setStyleSheet("QLabel { background: #090909; border: 1px solid #333; }")
        self.setMouseTracking(True)

    def set_bgr(self, image: np.ndarray) -> None:
        self._image_shape = image.shape[:2]
        self._source_pixmap = QtGui.QPixmap.fromImage(qimage_from_bgr(image))
        self._set_scaled_pixmap()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        self._set_scaled_pixmap()
        super().resizeEvent(event)

    def _set_scaled_pixmap(self) -> None:
        if self._source_pixmap is None:
            return
        self.setPixmap(
            self._source_pixmap.scaled(
                self.size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
        )

    def _event_to_image_xy(self, event: QtGui.QMouseEvent) -> tuple[float, float] | None:
        pixmap = self.pixmap()
        if pixmap is None:
            return None
        label_w, label_h = max(1, self.width()), max(1, self.height())
        image_h, image_w = self._image_shape
        scale = min(label_w / image_w, label_h / image_h)
        draw_w = image_w * scale
        draw_h = image_h * scale
        offset_x = (label_w - draw_w) * 0.5
        offset_y = (label_h - draw_h) * 0.5
        x = (event.x() - offset_x) / max(1e-6, scale)
        y = (event.y() - offset_y) / max(1e-6, scale)
        if x < 0 or y < 0 or x >= image_w or y >= image_h:
            return None
        return x, y

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self._dragging = True
            point = self._event_to_image_xy(event)
            if point is not None:
                self.coordinatePicked.emit(self.plane, point[0], point[1], "press")

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging:
            point = self._event_to_image_xy(event)
            if point is not None:
                self.coordinatePicked.emit(self.plane, point[0], point[1], "drag")

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            point = self._event_to_image_xy(event)
            if point is not None:
                self.coordinatePicked.emit(self.plane, point[0], point[1], "release")
            self._dragging = False


class _CanvasPaintProbe(QtCore.QObject):
    """Count paint traffic on the Vispy canvas, touching nothing.

    A stale 3D view has two causes that need opposite fixes. Either Qt stopped
    delivering paint events, or paints keep arriving and the GL drawable is
    what went stale. Only counting separates them.

    This probe is deliberately passive. An earlier version scheduled timers
    and called winId(), and that version made the bug disappear while it was
    running, which measured the probe rather than the bug. So there are no
    timers here and nothing is queried off the widget: every line is written
    from an event that was already on its way, throttled by wall clock alone.
    """

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self.paints = 0
        self.update_requests = 0
        self.resizes = 0
        self.shows = 0
        self.hides = 0
        self.mouse = 0
        self._last_log = 0.0
        self._marker = ""

    def mark(self, marker: str) -> None:
        """Label the traffic that follows, for example a dataset switch."""

        self._marker = marker
        self._write(f"mark:{marker}", force=True)

    def snapshot(self) -> str:
        return (
            f"paints={self.paints} updateRequests={self.update_requests} "
            f"resizes={self.resizes} shows={self.shows} hides={self.hides} "
            f"mouse={self.mouse}"
        )

    def _write(self, reason: str, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_log < 0.5:
            return
        self._last_log = now
        print(
            f"[canvas-probe] {reason} since={self._marker} {self.snapshot()}",
            file=sys.stderr,
            flush=True,
        )

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        kind = event.type()
        if kind == QtCore.QEvent.Paint:
            self.paints += 1
        elif kind == QtCore.QEvent.UpdateRequest:
            self.update_requests += 1
        elif kind == QtCore.QEvent.Resize:
            self.resizes += 1
            self._write("resize", force=True)
            return False
        elif kind == QtCore.QEvent.Show:
            self.shows += 1
            self._write("show", force=True)
            return False
        elif kind == QtCore.QEvent.Hide:
            self.hides += 1
            self._write("hide", force=True)
            return False
        elif kind in (
            QtCore.QEvent.MouseButtonPress,
            QtCore.QEvent.MouseMove,
            QtCore.QEvent.MouseButtonRelease,
        ):
            self.mouse += 1
        else:
            return False
        self._write("tick")
        return False


class InitialStateBuilder(QtWidgets.QWidget):
    newViewerRequested = QtCore.pyqtSignal()

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        settings: QtCore.QSettings | None = None,
        workspace_id: str = "main",
    ) -> None:
        super().__init__(parent)
        self._workspace_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", workspace_id) or "main"
        self.settings = (
            settings
            if settings is not None
            else QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        )
        self.volume: np.ndarray | None = None
        self.volume_path: Path | None = None
        self.volume_source_path: Path | None = None
        self.volume_paths: list[Path] = []
        self.current_volume_index = 0
        self._sequence_volume = None
        self._sequence_store: TiffSequenceStore | None = None
        self._sequence_shape: tuple[int, int, int] | None = None
        self._sequence_dtype: np.dtype | None = None
        self._volume_contrast_limits: tuple[float, float] | None = None
        self._dataset_display_native_range = (0.0, 1.0)
        self._volume_gamma = 1.0
        self._applying_dataset_display = False
        self._napari_display_event_layer_ids: set[int] = set()
        self._loaded_volume_index = 0
        self._sequence_load_generation = 0
        self._requested_sequence_index: int | None = None
        self._pending_sequence_loads: set[tuple[int, int]] = set()
        self._sequence_load_signals = _SequenceFrameLoadSignals()
        self._sequence_load_signals.finished.connect(self._on_sequence_frame_loaded)
        self._sequence_thread_pool = QtCore.QThreadPool(self)
        self._sequence_thread_pool.setMaxThreadCount(2)
        self._sequence_preview_session = 0
        self._sequence_playback_active = False
        self._sequence_preview_visible = False
        self._sequence_preview_waiting_index: int | None = None
        self._sequence_preview_frame_index: int | None = None
        self._sequence_restore_request: tuple[int, int, int] | None = None
        self._pending_sequence_preview_loads: set[tuple[int, int, int]] = set()
        self._sequence_preview_load_signals = _SequencePreviewLoadSignals()
        self._sequence_preview_load_signals.finished.connect(
            self._on_sequence_preview_loaded
        )
        self._sequence_preview_thread_pool = QtCore.QThreadPool(self)
        self._sequence_preview_thread_pool.setMaxThreadCount(2)
        self._gallery_cache_warm_thread_pool = QtCore.QThreadPool(self)
        self._gallery_cache_warm_thread_pool.setMaxThreadCount(2)
        self._gallery_cache_warm_pending: set[int] = set()
        self._gallery_cache_warm_total = 0
        self._gallery_cache_warm_failures = 0
        self._syncing_sequence_step = False
        self._sequence_dataset_loading = False
        self._napari_dims_event_viewer = None
        self._napari_ndisplay_event_viewer = None
        self.cells: list[ManualCell] = []
        self.selected_index: int = -1
        self._pair_counter = 1
        self._cell_counter = 1
        self._updating_controls = False
        self._cached_base: dict[str, np.ndarray] = {}
        self._drag_mode: tuple[str, str] | None = None
        self._dragging_control_point: int | None = None
        self._control_drag_callback_installed = False
        self._control_drag_layer = None
        self.napari_viewer = None
        self._napari_volume_path: Path | None = None
        self._napari_volume_data_id: int | None = None
        self._napari_volume_layer_name: str | None = None
        self._syncing_napari = False
        self._napari_keys_bound = False
        self._last_control_data: np.ndarray | None = None
        self._embedded_napari_widget: QtWidgets.QWidget | None = None
        self._napari_native_tools_visible = False
        self._creating_candidate = False
        self._drop_event_filter_installed = False
        self._display_refresh_pending = False
        self._display_window_handle: QtGui.QWindow | None = None
        self._interaction_mode = "view"
        self._camera_rotation_forced = False
        self._observation_mode_index = -1
        self._center_point_opacity = 0.94
        self._observation_saved_fine_shape_visible = False
        self._cell_rotation_mode = False
        self._cell_rotation_drag_active = False
        self._rotation_locked_cell_state: tuple[float, float, float, float, float, float] | None = None
        self._napari_rotation_canvas: QtCore.QObject | None = None
        self._napari_rotation_canvas_bound = False
        self._glass_diagnostic_generation = 0
        self._cell_rotation_drag_start_pos: np.ndarray | None = None
        self._cell_rotation_drag_start_matrix: np.ndarray | None = None
        self._cell_rotation_drag_right_xyz: np.ndarray | None = None
        self._cell_rotation_drag_up_xyz: np.ndarray | None = None
        self._napari_auto_mouse_bound = False
        self._napari_centered_double_click_bound = False
        self._background_rings_dirty = True
        self._background_selected_cell_id: str | None = None
        self._background_selected_cell_index: int | None = None
        self._background_ring_layer_cells: dict[str, list[str]] = {}
        self._background_ring_subset_indices: tuple[int, ...] = ()
        self._manual_ring_cell_ids: list[str] = []
        self._center_layer_cell_indices: list[int] = []
        self._annotation_labels = np.empty((0,), dtype=np.int64)
        self._annotation_centers_zyx = np.empty((0, 3), dtype=np.float32)
        self._annotation_mask_path: Path | None = None
        self._annotation_match_active = False
        self._gallery_gt_points_tzyx = np.empty((0, 4), dtype=np.float32)
        self._gallery_gt_node_ids = np.empty((0,), dtype=np.uint64)
        self._gallery_gt_source: Path | None = None
        self._segmentation_gt_source: Path | None = None
        self._segmentation_gt_by_frame: dict[
            int, tuple[tuple[Path, int | None], ...]
        ] = {}
        self._segmentation_gt_cache: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._pending_segmentation_jump: tuple[int, int, int | None] | None = None
        self._segmentation_gt_opacity = 0.42
        self._segmentation_gt_visible = True
        self._mesh_edges_visible = True
        # The Faces row used to own the whole triangle layer, so turning it
        # off hid the wireframe as well and the viewer looked like the 3D
        # model had failed to build. Faces and Edges are tracked separately
        # now: the layer stays on screen while either one is on.
        self._mesh_faces_visible = True
        # 1px by default. 2 was thick enough to cover the boundary detail
        # the outline exists to let you check.
        self._fine_shape_contour_width = 1
        self._fine_shape_contour_opacity = 1.0
        self._diagnostic_center_opacity = 0.5
        self._diagnostic_number_opacity = 1.0
        # World units, not screen points. See _diagnostic_number_text_size.
        self._diagnostic_number_size = 4.0
        self._diagnostic_centers_visible = True
        self._diagnostic_numbers_visible = True
        self._segmentation_gt_color_hex: str | None = self._saved_display_default_color(
            "segmentation"
        )
        self._gallery_result_cells: list[tuple[int, ManualCell]] = []
        self._gallery_result_source: Path | None = None
        self._gallery_csv_sources: dict[Path, tuple[list[str], list[dict[str, str]]]] = {}
        self._gallery_row_sources: dict[int, tuple[Path, int]] = {}
        self._gallery_source_restore_conflict = False
        self._gt_annotation_visible = True
        self._gallery_result_frame_indices: tuple[int, ...] = ()
        self._gallery_result_csv_fieldnames: list[str] = []
        self._gallery_result_csv_rows: list[dict[str, str]] = []
        self._gallery_result_original_geometry: dict[int, tuple[float, ...]] = {}
        self._gallery_result_original_identity: dict[int, tuple[object, ...]] = {}
        self._gallery_source_row_frame_index: dict[int, int] = {}
        self._gallery_result_divisions_by_index: dict[int, int] = {}
        self._gallery_deleted_source_rows: set[int] = set()
        self._lineage_repair_undo_stack: list[dict[str, object]] = []
        self._lineage_repair_messages: list[str] = []
        self._gallery_lineage_editable = False
        self._gallery_lineage_reason = "No multi frame lineage CSV loaded"
        self._manual_lineage_mode = False
        self._synced_review_window = None
        self._lineage_columns_need_save = False
        self._sequence_editable_cells_by_index: dict[int, list[ManualCell]] = {}
        self._sequence_selected_cell_by_index: dict[int, int] = {}
        self._gallery_ring_cache_by_index: dict[
            int,
            tuple[
                tuple[float, float, float],
                tuple[tuple[float, ...], ...],
                tuple[tuple[np.ndarray, ...], ...],
            ],
        ] = {}
        self._last_auto_import_total_rows = 0
        self._last_auto_import_matched_rows = 0
        self._busy_dialog: QtWidgets.QDialog | None = None
        self._busy_log_widget: QtWidgets.QPlainTextEdit | None = None
        self._busy_status_label: QtWidgets.QLabel | None = None
        self._busy_title_label: QtWidgets.QLabel | None = None
        self._busy_stage_labels: list[QtWidgets.QLabel] = []
        self._busy_cancel_button: QtWidgets.QPushButton | None = None
        self._busy_stage_index = -1
        self._native_glass_controls: dict[QtWidgets.QWidget, tuple[int, int]] = {}
        self._recent_tiff_native_glass_result = 0
        self._recent_tiff_native_glass_attempts = 0
        self._auto_detect_log_lines: list[str] = []
        self._diagnostic_mode = False
        self._diagnostic_selection: list[int] = []
        self._diagnostic_notes: list[DiagnosticNote] = []
        self._diagnostic_report_path: Path | None = None
        self._auto_detect_log_path: Path | None = None
        self._auto_detect_after_sequence_restore = False
        self._cell_lumen_runtime: CellLumenRuntime = discover_cell_lumen_runtime()
        self._auto_detect_preset_config = self._saved_auto_detect_config_path()
        # An editable GT CSV must be chosen for the current dataset session.
        # Restoring an old path here made its cells leak into unrelated Gallery datasets.
        self._annotation_source: Path | None = None
        self.auto_process: QtCore.QProcess | None = None
        self._auto_detect_csv: Path | None = None
        self._auto_detect_input_path: Path | None = None
        self._auto_detect_config_path: Path | None = None
        self._auto_process_output_text = ""
        self._active_auto_result: PendingAutoResult | None = None
        self._pending_auto_result: PendingAutoResult | None = None
        self._fine_topology_spec: FineTopologyPrototypeSpec | None = None
        self._fine_topology_output_dir: Path | None = None
        self._fine_topology_mask_path: Path | None = None
        self._fine_shape_surface_color_hex = (
            self._saved_display_default_color("fine_shape")
            or DEFAULT_FINE_SHAPE_SURFACE_COLOR
        )
        # None preserves the established category or lineage shell colors.
        # A user color is kept separately so changing display style never
        # rewrites biological cell metadata or saved detection CSV values.
        self._ellipsoid_shell_color_hex: str | None = self._saved_display_default_color(
            "shell"
        )
        self._center_point_color_hex: str | None = self._saved_display_default_color(
            "center"
        )
        self._auto_completion_detail = ""
        self._auto_process_description = "Cell Lumen"
        self._control_panel_visible = False
        self._workspace_fullscreen = False
        self._control_panel_visible_before_fullscreen = True
        self._window_was_fullscreen = False
        self._window_was_maximized = False
        self._toolbar_visibility_before_fullscreen: list[tuple[QtWidgets.QToolBar, bool]] = []
        self._drag_update_enabled = False
        self._pending_drag_moved_index: int | None = None
        self._last_world_click_position: tuple[float, float, float] | None = None
        self._copied_cell: ManualCell | None = None
        self._voxel_scale_origin = "default"
        self._manual_voxel_axes: set[str] = set()
        self._initializer_saved_fingerprint = ""
        self._last_recovery_draft_fingerprint = ""
        self._recovery_write_error_fingerprint = ""
        self._initializer_dirty_pending = False
        # Automatic detection, display controls and frame navigation all
        # change the recovery snapshot, but none of those actions represent
        # hand-edited cell geometry.  Replacement warnings are intentionally
        # gated by this sticky edit bit instead of snapshot inequality alone.
        self._manual_cell_edits_pending = False
        self._recovery_restore_in_progress = False
        self._close_approved = False
        self._recovery_prompt_visible = False
        self._recovery_prompt_handled = False
        self._recovery_application: QtWidgets.QApplication | None = None
        self._opening_recent_tiff = False
        self._recent_tiff_panel_signature: tuple[tuple[str, bool, int], ...] | None = None
        self._build_ui()
        self._napari_sync_timer = QtCore.QTimer(self)
        self._napari_sync_timer.setSingleShot(True)
        self._napari_sync_timer.timeout.connect(self.sync_napari)
        self._background_ring_refresh_timer = QtCore.QTimer(self)
        self._background_ring_refresh_timer.setSingleShot(True)
        self._background_ring_refresh_timer.timeout.connect(self._refresh_background_ring_layer)
        self._drag_feedback_timer = QtCore.QTimer(self)
        self._drag_feedback_timer.setSingleShot(True)
        self._drag_feedback_timer.setInterval(max(1, int(round(1000.0 / DRAG_REFRESH_FPS))))
        self._drag_feedback_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._drag_feedback_timer.timeout.connect(self._flush_pending_drag_feedback)
        self._rotation_drag_refresh_pending = False
        self._rotation_drag_refresh_timer = QtCore.QTimer(self)
        self._rotation_drag_refresh_timer.setSingleShot(True)
        self._rotation_drag_refresh_timer.setInterval(
            max(1, int(round(1000.0 / DRAG_REFRESH_FPS)))
        )
        self._rotation_drag_refresh_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._rotation_drag_refresh_timer.timeout.connect(
            self._flush_rotation_drag_refresh
        )
        self._rotation_feedback_timer = QtCore.QTimer(self)
        self._rotation_feedback_timer.setSingleShot(True)
        self._rotation_feedback_timer.timeout.connect(self.rotation_mode_feedback.hide)
        self.sequence_play_timer = QtCore.QTimer(self)
        self.sequence_play_timer.setInterval(SEQUENCE_PLAY_INTERVAL_MS)
        self.sequence_play_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.sequence_play_timer.timeout.connect(self._advance_sequence_playback)
        self._sequence_frame_request_timer = QtCore.QTimer(self)
        self._sequence_frame_request_timer.setSingleShot(True)
        self._sequence_frame_request_timer.setInterval(SEQUENCE_LOAD_DEBOUNCE_MS)
        self._sequence_frame_request_timer.timeout.connect(self._start_requested_sequence_frame_load)
        self._recovery_autosave_timer = QtCore.QTimer(self)
        self._recovery_autosave_timer.setSingleShot(True)
        self._recovery_autosave_timer.setInterval(INITIALIZER_RECOVERY_DEBOUNCE_MS)
        self._recovery_autosave_timer.timeout.connect(self._flush_initializer_recovery_draft)
        self._recent_tiff_position_timer = QtCore.QTimer(self)
        self._recent_tiff_position_timer.setSingleShot(True)
        self._recent_tiff_position_timer.setInterval(700)
        self._recent_tiff_position_timer.timeout.connect(
            self._save_current_recent_tiff_position
        )
        self._recent_tiff_availability_timer = QtCore.QTimer(self)
        self._recent_tiff_availability_timer.setInterval(2000)
        self._recent_tiff_availability_timer.timeout.connect(
            self._refresh_recent_tiff_panel
        )
        self._ui_activity = ui_activity_monitor()
        self._ui_activity.activityChanged.connect(self._sync_idle_resources)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            self._recovery_application = app
            app.aboutToQuit.connect(self._flush_initializer_recovery_draft)
            app.aboutToQuit.connect(self._save_current_recent_tiff_position)
            state_signal = getattr(app, "applicationStateChanged", None)
            if state_signal is not None:
                state_signal.connect(self._flush_initializer_recovery_when_inactive)
        self._mark_initializer_saved()
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setAcceptDrops(True)
        self._install_drop_event_filter()
        QtCore.QTimer.singleShot(0, self._offer_initializer_recovery)

    def _saved_display_default_color(self, kind: str) -> str | None:
        key = DISPLAY_COLOR_SETTING_KEYS.get(kind)
        if key is None:
            return None
        text = str(self.settings.value(key, "") or "").strip()
        color = QtGui.QColor(text)
        return color.name(QtGui.QColor.HexRgb).upper() if color.isValid() else None

    def _build_ui(self) -> None:
        main = QtWidgets.QHBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)

        self.control_panel = QtWidgets.QFrame(self)
        self.control_panel.setObjectName("ControlPanel")
        self.control_panel.setMinimumWidth(460)
        self.control_panel.setMaximumWidth(540)
        control_panel_layout = QtWidgets.QVBoxLayout(self.control_panel)
        control_panel_layout.setContentsMargins(0, 0, 0, 0)
        control_panel_layout.setSpacing(0)

        controls_header = QtWidgets.QFrame(self.control_panel)
        controls_header.setObjectName("ControlsHeader")
        controls_header_layout = QtWidgets.QHBoxLayout(controls_header)
        controls_header_layout.setContentsMargins(16, 7, 42, 7)
        controls_header_layout.setSpacing(8)
        controls_title = QtWidgets.QLabel("Controls", controls_header)
        controls_title.setObjectName("ControlsTitle")
        controls_header_layout.addWidget(controls_title, 1)
        self.sections_toggle_button = QtWidgets.QToolButton(controls_header)
        self.sections_toggle_button.setObjectName("AllSectionsToggleButton")
        self.sections_toggle_button.setFixedSize(26, 26)
        self.sections_toggle_button.setAutoRaise(True)
        self.sections_toggle_button.clicked.connect(self.toggle_all_control_sections)
        controls_header_layout.addWidget(self.sections_toggle_button)
        control_panel_layout.addWidget(controls_header)

        controls_container = QtWidgets.QWidget()
        controls_container.setObjectName("ControlPanelContents")
        controls_container.setMinimumWidth(440)
        controls = QtWidgets.QVBoxLayout()
        controls_container.setLayout(controls)
        controls.setContentsMargins(12, 8, 12, 12)
        controls.setSpacing(8)

        self.controls_scroll = QtWidgets.QScrollArea()
        self.controls_scroll.setObjectName("ControlsScroll")
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.controls_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.controls_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.controls_scroll.setWidget(controls_container)
        control_panel_layout.addWidget(self.controls_scroll, 1)
        main.addWidget(self.control_panel, 0)

        self.control_panel_toggle_button = QtWidgets.QToolButton(self)
        self.control_panel_toggle_button.setObjectName("ControlPanelToggleButton")
        self.control_panel_toggle_button.setArrowType(QtCore.Qt.LeftArrow)
        self.control_panel_toggle_button.setToolTip("Hide controls")
        self.control_panel_toggle_button.setAccessibleName("Hide controls")
        self.control_panel_toggle_button.setFixedSize(28, 28)
        self.control_panel_toggle_button.setAutoRaise(True)
        self.control_panel_toggle_button.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Fixed,
        )
        self.control_panel_toggle_button.clicked.connect(self.toggle_control_panel)
        self.control_panel_toggle_button.raise_()

        self.control_sections: OrderedDict[str, CollapsibleSection] = OrderedDict()

        def add_section(key: str, title: str) -> CollapsibleSection:
            section = CollapsibleSection(title, controls_container)
            section.setProperty("sectionKey", key)
            section.expandedChanged.connect(self._sync_sections_toggle_button)
            self.control_sections[key] = section
            controls.addWidget(section)
            return section

        load_group = add_section("frame_input", "Frame input")
        load_layout = QtWidgets.QVBoxLayout(load_group.body)
        load_layout.setContentsMargins(10, 8, 10, 10)
        load_layout.setSpacing(6)
        self.frame_spin = WheelSafeSpinBox()
        self.frame_spin.setRange(0, 9999)
        self.frame_spin.setValue(0)
        self.frame_spin.setFixedWidth(82)
        self.tif_path = QtWidgets.QLineEdit()
        self.tif_path.setPlaceholderText("Choose one TIFF stack or a folder of TIFF frames")
        frame_path_row = QtWidgets.QHBoxLayout()
        frame_path_row.setContentsMargins(0, 0, 0, 0)
        frame_path_row.setSpacing(7)
        frame_label = QtWidgets.QLabel("frame")
        frame_path_row.addWidget(frame_label)
        frame_path_row.addWidget(self.frame_spin)
        frame_path_row.addWidget(self.tif_path, 1)
        choose_tif = QtWidgets.QPushButton("Open one TIFF")
        choose_tif.clicked.connect(self.choose_tif)
        choose_tiff_folder = QtWidgets.QPushButton("Open TIFF folder")
        choose_tiff_folder.clicked.connect(self.choose_tiff_folder)
        input_buttons_layout = QtWidgets.QHBoxLayout()
        input_buttons_layout.setContentsMargins(0, 0, 0, 0)
        input_buttons_layout.setSpacing(7)
        input_buttons_layout.addWidget(choose_tif)
        input_buttons_layout.addWidget(choose_tiff_folder)
        load_initial = QtWidgets.QPushButton("Import Initial CSV")
        load_initial.setToolTip(
            "Import a saved Initial CSV, redraw its editable 3D ellipsoids, and correct it against the loaded TIFF frame."
        )
        load_initial.clicked.connect(self.choose_initial_csv)
        recovery_list = QtWidgets.QPushButton("Recovery drafts")
        recovery_list.setToolTip("Review, load, or discard saved Initializer recovery copies")
        recovery_list.clicked.connect(self.show_recovery_drafts)
        open_napari = QtWidgets.QPushButton("Open 3D Napari")
        open_napari.setToolTip("Open the loaded TIFF data inside the 3D Napari adjuster")
        open_napari.clicked.connect(self.open_napari_adjuster)
        compact_action_layout = QtWidgets.QHBoxLayout()
        compact_action_layout.setContentsMargins(0, 0, 0, 0)
        compact_action_layout.setSpacing(7)
        for button in (load_initial, recovery_list, open_napari):
            button.setObjectName("FrameInputCompactButton")
            button.setStyleSheet(
                "QPushButton#FrameInputCompactButton { padding-left: 6px; "
                "padding-right: 6px; font-size: 11px; }"
            )
            compact_action_layout.addWidget(button, 1)
        load_layout.addLayout(frame_path_row)
        load_layout.addLayout(input_buttons_layout)
        load_layout.addLayout(compact_action_layout)

        voxel_group = add_section("voxel_display", "Voxel and display")
        voxel_form = QtWidgets.QFormLayout(voxel_group.body)
        voxel_form.setVerticalSpacing(10)
        voxel_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.voxel_x = self._double_spin(0.01, 100.0, 1.0, 0.1)
        self.voxel_y = self._double_spin(0.01, 100.0, 1.0, 0.1)
        self.voxel_z = self._double_spin(0.01, 100.0, 7.0, 0.1)
        # Dataset XML commonly stores sub-micron calibration such as 0.1625.
        # Three UI decimals changed its Z/XY ratio before a rotated physical
        # ellipsoid was converted to raw TIFF coordinates, so retain enough
        # precision for the covariance transform and napari layer scale.
        for voxel_spin in (self.voxel_x, self.voxel_y, self.voxel_z):
            voxel_spin.setDecimals(6)
        self.colormap_combo = WheelSafeComboBox()
        self.colormap_combo.addItems(COLORMAP_OPTIONS)
        self.colormap_combo.setCurrentText("viridis")
        self.colormap_combo.currentTextChanged.connect(self.apply_colormap_to_volume)
        self.ellipsoid_opacity = self._double_spin(0.0, 1.0, DEFAULT_ELLIPSOID_OPACITY, 0.02)
        self.ellipsoid_opacity.valueChanged.connect(self.set_ellipsoid_opacity_from_spin)
        self.ellipsoid_opacity_slider = MeasuredIntegerSlider(
            display_scale=100.0,
            decimals=3,
            accessible_name="Shell opacity",
        )
        self.ellipsoid_opacity_slider.setRange(0, 100)
        self.ellipsoid_opacity_slider.setMaximumWidth(300)
        self.ellipsoid_opacity_slider.setValue(int(round(DEFAULT_ELLIPSOID_OPACITY * 100)))
        self.ellipsoid_opacity_slider.setAccentColor(
            self._ellipsoid_shell_color_hex or DEFAULT_SHELL_CONTROL_COLOR
        )
        self.ellipsoid_opacity_slider.valueChanged.connect(self.set_ellipsoid_opacity_from_slider)
        opacity_widget = QtWidgets.QWidget()
        opacity_widget.setObjectName("FullWidthControl")
        opacity_layout = QtWidgets.QHBoxLayout(opacity_widget)
        opacity_layout.setContentsMargins(0, 0, 0, 0)
        opacity_layout.setSpacing(8)
        opacity_title = QtWidgets.QLabel("shell opacity")
        opacity_title.setObjectName("MutedLabel")
        opacity_title.setFixedWidth(112)
        self.ellipsoid_opacity.setMinimumWidth(96)
        self.ellipsoid_opacity.setMaximumWidth(120)
        self.ellipsoid_opacity.hide()
        opacity_layout.addWidget(opacity_title)
        opacity_layout.addWidget(self.ellipsoid_opacity_slider, 1)
        self.ellipsoid_visibility_button = LiquidDisplayToggle(True)
        self.ellipsoid_visibility_button.clicked.connect(self.toggle_ellipsoid_shells)
        shell_visibility_widget = QtWidgets.QWidget()
        shell_visibility_layout = QtWidgets.QHBoxLayout(shell_visibility_widget)
        shell_visibility_layout.setContentsMargins(0, 0, 0, 0)
        shell_visibility_layout.setSpacing(8)
        shell_visibility_layout.addWidget(QtWidgets.QLabel("Shell"))
        shell_visibility_layout.addWidget(self.ellipsoid_visibility_button)
        self.selected_shell_when_hidden_button = QtWidgets.QCheckBox(
            "Show selected shell when hidden"
        )
        self.selected_shell_when_hidden_button.setChecked(True)
        self.selected_shell_when_hidden_button.setToolTip(
            "Keep only the selected cell outline visible while other ellipsoid shells are hidden."
        )
        self.selected_shell_when_hidden_button.toggled.connect(
            self.toggle_selected_shell_when_hidden
        )
        self.center_visibility_button = LiquidDisplayToggle(True)
        self.center_visibility_button.clicked.connect(self.toggle_cell_centers)
        center_visibility_widget = QtWidgets.QWidget()
        center_visibility_layout = QtWidgets.QHBoxLayout(center_visibility_widget)
        center_visibility_layout.setContentsMargins(0, 0, 0, 0)
        center_visibility_layout.setSpacing(8)
        center_visibility_layout.addWidget(QtWidgets.QLabel("Centers"))
        center_visibility_layout.addWidget(self.center_visibility_button)
        self.center_point_size = WheelSafeSpinBox()
        self.center_point_size.setRange(1, 40)
        self.center_point_size.setValue(DEFAULT_CENTER_POINT_SIZE)
        self.center_point_size.setMinimumWidth(96)
        self.center_point_size.setMaximumWidth(120)
        self.center_point_size.valueChanged.connect(self.set_center_point_size_from_spin)
        self.center_point_size_slider = MeasuredIntegerSlider(
            display_scale=1.0,
            decimals=0,
            accessible_name="Center size",
        )
        self.center_point_size_slider.setRange(1, 10)
        self.center_point_size_slider.setMaximumWidth(300)
        self.center_point_size_slider.setValue(DEFAULT_CENTER_POINT_SIZE)
        self.center_point_size_slider.setAccentColor(
            self._center_point_color_hex or DEFAULT_CENTER_CONTROL_COLOR
        )
        self.center_point_size_slider.valueChanged.connect(self.set_center_point_size_from_slider)
        center_size_widget = QtWidgets.QWidget()
        center_size_widget.setObjectName("FullWidthControl")
        center_size_layout = QtWidgets.QHBoxLayout(center_size_widget)
        center_size_layout.setContentsMargins(0, 0, 0, 0)
        center_size_layout.setSpacing(8)
        center_size_title = QtWidgets.QLabel("center size")
        center_size_title.setObjectName("MutedLabel")
        center_size_title.setFixedWidth(112)
        self.center_point_size.hide()
        center_size_layout.addWidget(center_size_title)
        center_size_layout.addWidget(self.center_point_size_slider, 1)
        self.voxel_status = QtWidgets.QLabel("TIFF metadata not loaded yet.")
        self.voxel_status.setWordWrap(True)
        self.voxel_status.setObjectName("MutedLabel")
        for axis, spin in zip(("x", "y", "z"), (self.voxel_x, self.voxel_y, self.voxel_z)):
            spin.valueChanged.connect(
                lambda value, changed_axis=axis: self._on_voxel_value_changed(
                    changed_axis,
                    value,
                )
            )
        voxel_compact_widget = QtWidgets.QWidget()
        voxel_compact_widget.setObjectName("CompactRow")
        voxel_compact_layout = QtWidgets.QGridLayout(voxel_compact_widget)
        voxel_compact_layout.setContentsMargins(0, 0, 0, 0)
        voxel_compact_layout.setHorizontalSpacing(12)
        voxel_compact_layout.setVerticalSpacing(6)
        x_voxel_label = QtWidgets.QLabel("x voxel")
        y_voxel_label = QtWidgets.QLabel("y voxel")
        z_voxel_label = QtWidgets.QLabel("z voxel")
        colormap_label = QtWidgets.QLabel("colormap")
        voxel_compact_layout.addWidget(x_voxel_label, 0, 0)
        voxel_compact_layout.addWidget(self.voxel_x, 1, 0)
        voxel_compact_layout.addWidget(y_voxel_label, 0, 1)
        voxel_compact_layout.addWidget(self.voxel_y, 1, 1)
        voxel_compact_layout.addWidget(z_voxel_label, 0, 2)
        voxel_compact_layout.addWidget(self.voxel_z, 1, 2)
        voxel_compact_layout.addWidget(colormap_label, 0, 3)
        voxel_compact_layout.addWidget(self.colormap_combo, 1, 3)
        voxel_compact_layout.setColumnStretch(0, 1)
        voxel_compact_layout.setColumnStretch(1, 1)
        voxel_compact_layout.setColumnStretch(2, 1)
        voxel_compact_layout.setColumnStretch(3, 1)
        voxel_form.addRow(opacity_widget)
        voxel_form.addRow("selected shell", self.selected_shell_when_hidden_button)
        shell_color_widget = QtWidgets.QWidget()
        shell_color_layout = QtWidgets.QHBoxLayout(shell_color_widget)
        shell_color_layout.setContentsMargins(0, 0, 0, 0)
        shell_color_layout.setSpacing(8)
        self.ellipsoid_shell_color_button = DisplayColorSwatchButton(
            self._ellipsoid_shell_color_hex or DEFAULT_SHELL_CONTROL_COLOR
        )
        self.ellipsoid_shell_color_button.setAccessibleName("Ellipsoid shell color")
        self.ellipsoid_shell_color_button.setToolTip(
            "Choose one display color for all 3D ellipsoid outlines. Cell type and lineage "
            "colors remain the default until a custom color is chosen."
        )
        self._configure_display_color_menu(self.ellipsoid_shell_color_button, "shell")
        self.ellipsoid_shell_color_reset_button = QtWidgets.QPushButton("Use defaults")
        self.ellipsoid_shell_color_reset_button.setToolTip(
            "Restore each outline to its original cell type or lineage color."
        )
        self.ellipsoid_shell_color_reset_button.clicked.connect(
            self.reset_ellipsoid_shell_color
        )
        shell_color_layout.addWidget(self.ellipsoid_shell_color_button, 1)
        shell_color_layout.addWidget(self.ellipsoid_shell_color_reset_button)
        self._refresh_ellipsoid_shell_color_buttons()
        voxel_form.addRow("shell color", shell_color_widget)
        self.fine_shape_visibility_button = LiquidDisplayToggle(False)
        self.fine_shape_visibility_button.setEnabled(False)
        self.fine_shape_visibility_button.setToolTip(
            "Run a YAML with fineTopologyPrototypeEnabled: true to create this independent 3D layer."
        )
        self.fine_shape_visibility_button.clicked.connect(self.toggle_fine_shape_visibility)
        fine_shape_visibility_widget = QtWidgets.QWidget()
        fine_shape_visibility_layout = QtWidgets.QHBoxLayout(fine_shape_visibility_widget)
        fine_shape_visibility_layout.setContentsMargins(0, 0, 0, 0)
        fine_shape_visibility_layout.setSpacing(8)
        fine_shape_visibility_layout.addWidget(QtWidgets.QLabel("FineShape"))
        fine_shape_visibility_layout.addWidget(self.fine_shape_visibility_button)
        self.fine_shape_opacity = self._double_spin(
            0.0,
            1.0,
            DEFAULT_FINE_SHAPE_OPACITY,
            0.02,
        )
        self.fine_shape_opacity.valueChanged.connect(self.set_fine_shape_opacity_from_spin)
        self.fine_shape_opacity_slider = MeasuredIntegerSlider(
            display_scale=100.0,
            decimals=3,
            accessible_name="Triangle face fill",
        )
        self.fine_shape_opacity_slider.setRange(0, 100)
        self.fine_shape_opacity_slider.setMaximumWidth(300)
        self.fine_shape_opacity_slider.setValue(int(round(DEFAULT_FINE_SHAPE_OPACITY * 100)))
        self.fine_shape_opacity_slider.setAccentColor(
            self._fine_shape_surface_color_hex
        )
        self.fine_shape_opacity_slider.valueChanged.connect(
            self.set_fine_shape_opacity_from_slider
        )
        fine_shape_opacity_widget = QtWidgets.QWidget()
        fine_shape_opacity_widget.setObjectName("FullWidthControl")
        fine_shape_opacity_layout = QtWidgets.QHBoxLayout(fine_shape_opacity_widget)
        fine_shape_opacity_layout.setContentsMargins(0, 0, 0, 0)
        fine_shape_opacity_layout.setSpacing(8)
        self.fine_shape_opacity_title = QtWidgets.QLabel("Face fill")
        self.fine_shape_opacity_title.setObjectName("MutedLabel")
        self.fine_shape_opacity_title.setMinimumWidth(132)
        self.fine_shape_opacity_title.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Preferred,
        )
        self.fine_shape_opacity.setMinimumWidth(96)
        self.fine_shape_opacity.setMaximumWidth(120)
        self.fine_shape_opacity.hide()
        fine_shape_opacity_layout.addWidget(self.fine_shape_opacity_title)
        fine_shape_opacity_layout.addWidget(self.fine_shape_opacity_slider, 1)
        voxel_form.addRow(fine_shape_opacity_widget)
        self.voxel_display_switches_row = GuardedHorizontalRow(
            vertical_clearance=10,
            spacing=14,
        )
        self.voxel_display_switches_row.setObjectName("VoxelDisplaySwitchesRow")
        display_switches_layout = self.voxel_display_switches_row.content_layout
        display_switches_layout.addWidget(shell_visibility_widget)
        display_switches_layout.addWidget(center_visibility_widget)
        display_switches_layout.addWidget(fine_shape_visibility_widget)
        display_switches_layout.addStretch(1)
        voxel_form.addRow(self.voxel_display_switches_row)
        self.fine_shape_surface_color_button = DisplayColorSwatchButton(
            self._fine_shape_surface_color_hex
        )
        self.fine_shape_surface_color_button.setAccessibleName("FineShape mesh color")
        self.fine_shape_surface_color_button.setToolTip(
            "Choose the triangle face fill color. The edge cage has its own color on the "
            "Edges row. Bright purple is the default because it contrasts with the "
            "viridis fluorescence volume."
        )
        self.fine_shape_surface_color_button.setEnabled(True)
        self._configure_display_color_menu(
            self.fine_shape_surface_color_button,
            "fine_shape",
        )
        self._refresh_fine_shape_surface_color_button()
        voxel_form.addRow("mesh color", self.fine_shape_surface_color_button)
        self.segmentation_gt_opacity_slider = MeasuredIntegerSlider(
            display_scale=100.0,
            decimals=3,
            accessible_name="Mesh edge opacity",
        )
        self.segmentation_gt_opacity_slider.setRange(0, 100)
        self.segmentation_gt_opacity_slider.setMaximumWidth(300)
        self.segmentation_gt_opacity_slider.setValue(
            int(round(self._segmentation_gt_opacity * 100.0))
        )
        self.segmentation_gt_opacity_slider.setAccentColor(
            self._segmentation_gt_color_hex or DEFAULT_SEGMENTATION_CONTROL_COLOR
        )
        self.segmentation_gt_opacity_slider.valueChanged.connect(
            self.set_segmentation_gt_opacity
        )
        self.segmentation_gt_opacity_slider.setToolTip(
            "Opacity of every outline: the FineShape triangle cage and the imported segmentation mesh"
        )
        segmentation_opacity_widget = QtWidgets.QWidget()
        segmentation_opacity_widget.setObjectName("FullWidthControl")
        segmentation_opacity_layout = QtWidgets.QHBoxLayout(segmentation_opacity_widget)
        segmentation_opacity_layout.setContentsMargins(0, 0, 0, 0)
        segmentation_opacity_layout.setSpacing(8)
        segmentation_opacity_title = QtWidgets.QLabel("Edge opacity")
        segmentation_opacity_title.setObjectName("MutedLabel")
        segmentation_opacity_title.setFixedWidth(112)
        segmentation_opacity_layout.addWidget(segmentation_opacity_title)
        segmentation_opacity_layout.addWidget(self.segmentation_gt_opacity_slider, 1)
        self.segmentation_gt_color_button = DisplayColorSwatchButton(
            self._segmentation_gt_color_hex or DEFAULT_SEGMENTATION_CONTROL_COLOR
        )
        self.segmentation_gt_color_button.setToolTip(
            "Use distinct label colors or choose one display color for every segmentation region"
        )
        self._configure_display_color_menu(
            self.segmentation_gt_color_button,
            "segmentation",
        )
        self.segmentation_gt_color_reset_button = QtWidgets.QPushButton("Label colors")
        self.segmentation_gt_color_reset_button.clicked.connect(
            self.reset_segmentation_gt_color
        )
        self.segmentation_gt_color_reset_button.setVisible(False)
        segmentation_color_widget = QtWidgets.QWidget()
        segmentation_color_layout = QtWidgets.QHBoxLayout(segmentation_color_widget)
        segmentation_color_layout.setContentsMargins(0, 0, 0, 0)
        segmentation_color_layout.setSpacing(6)
        segmentation_color_layout.addWidget(self.segmentation_gt_color_button, 1)
        segmentation_color_layout.addWidget(self.segmentation_gt_color_reset_button)
        voxel_form.addRow(segmentation_opacity_widget)
        voxel_form.addRow("SEG color", segmentation_color_widget)
        voxel_form.addRow(center_size_widget)

        self.segmentation_visibility_button = LiquidDisplayToggle(False)
        self.segmentation_visibility_button.setEnabled(False)
        self.segmentation_visibility_button.setToolTip(
            "Load segmentation ground truth to enable this layer"
        )
        self.segmentation_visibility_button.clicked.connect(
            self.toggle_segmentation_ground_truth
        )
        self.center_point_color_button = DisplayColorSwatchButton(
            self._center_point_color_hex or DEFAULT_CENTER_CONTROL_COLOR
        )
        self.center_point_color_button.setAccessibleName("Center point color")
        self._configure_display_color_menu(
            self.center_point_color_button,
            "center",
        )

        # The design's common controls live in one compact matrix.  Reparenting
        # the live widgets preserves their existing layer logic while removing
        # the old one-control-per-row form that made the panel unnecessarily
        # tall and visually fragmented.
        legacy_display_rows = (
            opacity_widget,
            self.selected_shell_when_hidden_button,
            shell_color_widget,
            fine_shape_opacity_widget,
            self.voxel_display_switches_row,
            self.fine_shape_surface_color_button,
            segmentation_opacity_widget,
            segmentation_color_widget,
            center_size_widget,
        )
        for legacy_widget in legacy_display_rows:
            label = voxel_form.labelForField(legacy_widget)
            if label is not None:
                label.hide()
            legacy_widget.hide()
        self.ellipsoid_shell_color_reset_button.hide()
        self.segmentation_gt_color_reset_button.hide()

        self.compact_display_controls = QtWidgets.QWidget(voxel_group.body)
        self.compact_display_controls.setObjectName("CompactDisplayControls")
        compact_display_layout = QtWidgets.QGridLayout(self.compact_display_controls)
        compact_display_layout.setContentsMargins(0, 0, 0, 2)
        compact_display_layout.setHorizontalSpacing(7)
        compact_display_layout.setVerticalSpacing(3)
        opacity_hint = QtWidgets.QLabel("Opacity")
        opacity_hint.setObjectName("DisplayOpacityHint")
        opacity_hint.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        compact_display_layout.addWidget(opacity_hint, 0, 2)
        display_rows = (
            (
                "Shell",
                self.ellipsoid_shell_color_button,
                self.ellipsoid_opacity_slider,
                self.ellipsoid_visibility_button,
            ),
            (
                # Says what it drives: the fill of each triangle face.
                "Faces",
                self.fine_shape_surface_color_button,
                self.fine_shape_opacity_slider,
                self.fine_shape_visibility_button,
            ),
            (
                # Every outline in the scene: the FineShape triangle cage and
                # the annotation mesh both live on this row.
                "Edges",
                self.segmentation_gt_color_button,
                self.segmentation_gt_opacity_slider,
                self.segmentation_visibility_button,
            ),
            (
                "Center Size",
                self.center_point_color_button,
                self.center_point_size_slider,
                self.center_visibility_button,
            ),
        )
        # Outline controls only mean something while a Z plane is on screen,
        # so they live in the same grid and are shown by the mode switch.
        self.outline_opacity_slider = MeasuredIntegerSlider(
            display_scale=100.0,
            decimals=2,
            accessible_name="Outline opacity",
        )
        self.outline_opacity_slider.setRange(0, 100)
        self.outline_opacity_slider.setMaximumWidth(300)
        self.outline_opacity_slider.setValue(
            int(round(self._fine_shape_contour_opacity * 100.0))
        )
        self.outline_opacity_slider.setAccentColor(
            self._segmentation_gt_color_hex or DEFAULT_SEGMENTATION_CONTROL_COLOR
        )
        self.outline_opacity_slider.valueChanged.connect(self.set_outline_opacity)
        self.outline_opacity_slider.setToolTip(
            "How solid the 2D cell outlines are drawn"
        )
        self.outline_width_slider = MeasuredIntegerSlider(
            display_scale=1.0,
            decimals=0,
            accessible_name="Outline width",
        )
        self.outline_width_slider.setRange(1, 5)
        self.outline_width_slider.setMaximumWidth(300)
        self.outline_width_slider.setValue(int(self._fine_shape_contour_width))
        self.outline_width_slider.setAccentColor(
            self._segmentation_gt_color_hex or DEFAULT_SEGMENTATION_CONTROL_COLOR
        )
        self.outline_width_slider.valueChanged.connect(self.set_outline_width)
        self.outline_width_slider.setToolTip("Outline thickness in pixels")

        slice_rows = (
            (
                "Outline",
                self.outline_opacity_slider,
                self.segmentation_gt_color_button,
            ),
            ("Outline px", self.outline_width_slider, None),
        )

        # Diagnostic only rows, built exactly like the others so the panel
        # reads as one thing. The spheres were fixed size and fully opaque,
        # which buried the very numbers they sit next to.
        self.diagnostic_center_color_button = DisplayColorSwatchButton(
            self._center_point_color_hex or DEFAULT_CENTER_CONTROL_COLOR
        )
        self.diagnostic_center_color_button.setAccessibleName("Diagnostic center color")
        self.diagnostic_center_opacity_slider = MeasuredIntegerSlider(
            display_scale=100.0,
            decimals=2,
            accessible_name="Diagnostic center opacity",
        )
        self.diagnostic_center_opacity_slider.setRange(0, 100)
        self.diagnostic_center_opacity_slider.setMaximumWidth(300)
        self.diagnostic_center_opacity_slider.setValue(
            int(round(self._diagnostic_center_opacity * 100.0))
        )
        self.diagnostic_center_opacity_slider.valueChanged.connect(
            self.set_diagnostic_center_opacity
        )
        self.diagnostic_center_opacity_slider.setToolTip(
            "How solid every center marker is drawn"
        )
        self.diagnostic_center_visibility_button = LiquidDisplayToggle(True)
        self.diagnostic_center_visibility_button.clicked.connect(
            self.toggle_diagnostic_centers
        )

        self.diagnostic_number_color_button = DisplayColorSwatchButton("#FFFFFF")
        self.diagnostic_number_color_button.setAccessibleName("Cell number color")
        # Opacity only. Size has its own row below, because tying it to
        # Center Size meant one slider silently drove two unrelated things.
        self.diagnostic_number_size_slider = MeasuredIntegerSlider(
            display_scale=100.0,
            decimals=2,
            accessible_name="Cell number opacity",
        )
        self.diagnostic_number_size_slider.setRange(0, 100)
        self.diagnostic_number_size_slider.setMaximumWidth(300)
        self.diagnostic_number_size_slider.setValue(
            int(round(self._diagnostic_number_opacity * 100.0))
        )
        self.diagnostic_number_size_slider.valueChanged.connect(
            self.set_diagnostic_number_opacity
        )
        self.diagnostic_number_size_slider.setToolTip(
            "How solid the cell numbers are drawn"
        )
        self.diagnostic_number_visibility_button = LiquidDisplayToggle(True)
        self.diagnostic_number_visibility_button.clicked.connect(
            self.toggle_diagnostic_numbers
        )

        # Number size is a world measurement now, so this reads in the same
        # units as Center Size and the two can be matched by eye.
        self.diagnostic_number_scale_slider = MeasuredIntegerSlider(
            display_scale=1.0,
            decimals=0,
            accessible_name="Cell number size",
        )
        # World units now, so the useful band is much lower than it was
        # when this counted screen pixels.
        self.diagnostic_number_scale_slider.setRange(1, 24)
        self.diagnostic_number_scale_slider.setMaximumWidth(300)
        self.diagnostic_number_scale_slider.setValue(
            int(round(self._diagnostic_number_size))
        )
        self.diagnostic_number_scale_slider.valueChanged.connect(
            self.set_diagnostic_number_size
        )
        self.diagnostic_number_scale_slider.setToolTip(
            "How big the cell numbers are drawn, independent of Center Size"
        )

        diagnostic_rows = (
            (
                "Centers",
                self.diagnostic_center_color_button,
                self.diagnostic_center_opacity_slider,
                self.diagnostic_center_visibility_button,
            ),
            (
                "Numbers",
                self.diagnostic_number_color_button,
                self.diagnostic_number_size_slider,
                self.diagnostic_number_visibility_button,
            ),
            (
                "Number Size",
                None,
                self.diagnostic_number_scale_slider,
                None,
            ),
        )

        self.compact_display_row_labels: list[QtWidgets.QLabel] = []
        self.slice_only_widgets: list[QtWidgets.QWidget] = []
        self.diagnostic_only_widgets: list[QtWidgets.QWidget] = []
        for row_index, (title, swatch, slider, toggle) in enumerate(
            display_rows,
            start=1,
        ):
            label = QtWidgets.QLabel(title)
            label.setObjectName("CompactDisplayRowLabel")
            label.setMinimumWidth(92)
            self.compact_display_row_labels.append(label)
            slider.setMinimumWidth(150)
            slider.setMaximumWidth(235)
            compact_display_layout.addWidget(label, row_index, 0)
            compact_display_layout.addWidget(swatch, row_index, 1)
            compact_display_layout.addWidget(slider, row_index, 2)
            compact_display_layout.addWidget(toggle, row_index, 3)
            swatch.show()
            slider.show()
            toggle.show()
        for offset, (title, slider, swatch) in enumerate(slice_rows):
            row_index = len(display_rows) + 1 + offset
            label = QtWidgets.QLabel(title)
            label.setObjectName("CompactDisplayRowLabel")
            label.setMinimumWidth(92)
            slider.setMinimumWidth(150)
            slider.setMaximumWidth(235)
            compact_display_layout.addWidget(label, row_index, 0)
            compact_display_layout.addWidget(slider, row_index, 2)
            self.slice_only_widgets.extend((label, slider))
            if swatch is None:
                continue
        for offset, (title, swatch, slider, toggle) in enumerate(diagnostic_rows):
            row_index = len(display_rows) + len(slice_rows) + 1 + offset
            label = QtWidgets.QLabel(title)
            label.setObjectName("CompactDisplayRowLabel")
            label.setMinimumWidth(92)
            slider.setMinimumWidth(150)
            slider.setMaximumWidth(235)
            compact_display_layout.addWidget(label, row_index, 0)
            if swatch is not None:
                compact_display_layout.addWidget(swatch, row_index, 1)
            compact_display_layout.addWidget(slider, row_index, 2)
            if toggle is not None:
                compact_display_layout.addWidget(toggle, row_index, 3)
            self.diagnostic_only_widgets.extend(
                w for w in (label, swatch, slider, toggle) if w is not None
            )
        compact_display_layout.setColumnStretch(2, 1)
        voxel_form.addRow(self.compact_display_controls)
        self._sync_slice_only_controls()
        self._sync_diagnostic_only_controls()

        self.voxel_advanced_section = CollapsibleSection("Advanced", voxel_group.body)
        self.voxel_advanced_section.setObjectName("VoxelAdvancedSection")
        advanced_layout = QtWidgets.QVBoxLayout(self.voxel_advanced_section.body)
        advanced_layout.setContentsMargins(10, 6, 10, 9)
        advanced_layout.setSpacing(8)
        advanced_layout.addWidget(self.selected_shell_when_hidden_button)
        self.selected_shell_when_hidden_button.show()
        advanced_layout.addWidget(voxel_compact_widget)
        metadata_row = QtWidgets.QWidget(self.voxel_advanced_section.body)
        metadata_layout = QtWidgets.QHBoxLayout(metadata_row)
        metadata_layout.setContentsMargins(0, 0, 0, 0)
        metadata_layout.setSpacing(12)
        metadata_label = QtWidgets.QLabel("metadata")
        metadata_label.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        metadata_label.setMinimumWidth(72)
        metadata_layout.addWidget(metadata_label, 0)
        metadata_layout.addWidget(self.voxel_status, 1)
        advanced_layout.addWidget(metadata_row)
        self.voxel_advanced_section.set_expanded(False)
        voxel_form.addRow(self.voxel_advanced_section)

        auto_group = add_section("auto_detection", "Auto detection")
        auto_layout = QtWidgets.QVBoxLayout(auto_group.body)
        auto_config_row = QtWidgets.QHBoxLayout()
        self.auto_config_path = ConfigHistoryComboBox()
        self.auto_config_path.set_paths(
            self._recent_auto_config_paths(),
            self._auto_detect_preset_config,
        )
        self.auto_config_path.pathSelected.connect(
            lambda path: self._set_auto_detect_config_path(Path(path))
        )
        choose_auto_config = QtWidgets.QPushButton("Choose config")
        choose_auto_config.clicked.connect(self.choose_auto_config)
        auto_config_row.addWidget(self.auto_config_path, 1)
        auto_config_row.addWidget(choose_auto_config)
        self.auto_detect_button = QtWidgets.QPushButton("Auto Detect(Cell Lumen)")
        self.auto_detect_button.setObjectName("AutoDetectButton")
        self.auto_detect_button.setMinimumHeight(34)
        self.auto_detect_button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.auto_detect_button.clicked.connect(self.run_auto_detect_cells)
        self.clean_auto_button = QtWidgets.QPushButton("Clean Auto Detect")
        self.clean_auto_button.setObjectName("CleanAutoButton")
        self.clean_auto_button.setMinimumHeight(34)
        self.clean_auto_button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.clean_auto_button.clicked.connect(self.clean_auto_detected_cells)
        self.auto_detect_config_button = QtWidgets.QToolButton()
        self.auto_detect_config_button.setObjectName("AutoDetectConfigMenu")
        self.auto_detect_config_button.setText("▼")
        self.auto_detect_config_button.setToolTip("Pick an auto-detect config")
        self.auto_detect_config_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.auto_detect_config_button.setMinimumHeight(34)
        self.auto_detect_config_button.setFixedWidth(32)
        self.auto_detect_config_button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self._refresh_auto_detect_config_menu()
        self.auto_config_status = QtWidgets.QLabel()
        self.auto_config_status.setObjectName("MutedLabel")
        self.auto_config_status.setWordWrap(True)
        annotation_source_row = QtWidgets.QHBoxLayout()
        self.annotation_source_path = QtWidgets.QLineEdit("")
        self.annotation_source_path.setPlaceholderText(
            "cells.csv, TRA folder, man_track.txt, or man_trackNNN.tif"
        )
        choose_annotation_source = QtWidgets.QPushButton("Choose annotations")
        choose_annotation_source.clicked.connect(self.choose_annotation_source)
        self.close_annotation_source_button = QtWidgets.QPushButton("Close GT")
        self.close_annotation_source_button.setMinimumWidth(100)
        self.close_annotation_source_button.setMaximumWidth(112)
        self.close_annotation_source_button.setSizePolicy(
            QtWidgets.QSizePolicy.Minimum,
            QtWidgets.QSizePolicy.Fixed,
        )
        self.close_annotation_source_button.setToolTip(
            "Unload imported GT centers and ellipsoid shells from this dataset"
        )
        self.close_annotation_source_button.clicked.connect(self.close_annotation_source)
        annotation_source_row.addWidget(self.annotation_source_path, 1)
        annotation_source_row.addWidget(choose_annotation_source)
        annotation_source_row.addWidget(self.close_annotation_source_button)
        self.annotation_match_checkbox = QtWidgets.QCheckBox(
            "Import one nearest Cell Lumen detection per annotated cell"
        )
        self.annotation_match_checkbox.setToolTip(
            "This filters only the editable review display. The complete Cell Lumen CSV is preserved."
        )
        self.annotation_source_status = QtWidgets.QLabel()
        self.annotation_source_status.setObjectName("MutedLabel")
        self.annotation_source_status.setWordWrap(True)
        auto_button_row = QtWidgets.QHBoxLayout()
        auto_button_row.addWidget(self.auto_detect_button, 1)
        auto_button_row.addWidget(self.auto_detect_config_button)
        auto_button_row.addWidget(self.clean_auto_button)
        auto_layout.addLayout(auto_config_row)
        auto_layout.addWidget(self.auto_config_status)
        auto_layout.addWidget(self.annotation_match_checkbox)
        auto_layout.addLayout(annotation_source_row)
        auto_layout.addWidget(self.annotation_source_status)
        auto_layout.addLayout(auto_button_row)
        self.auto_detection_overlay_body = auto_group.body
        self.annotation_source_path.editingFinished.connect(self._annotation_source_edited)
        self.annotation_match_checkbox.toggled.connect(self._update_annotation_source_status)
        self._update_auto_detect_config_status()
        self._update_annotation_source_status()
        self._refresh_gt_visibility_button()

        add_group = add_section("manual_cell", "Manual cell")
        add_form = QtWidgets.QFormLayout(add_group.body)
        self.category_combo = WheelSafeComboBox()
        for key in ("none", "mature", "split", "pre_split"):
            self.category_combo.addItem(CATEGORY_DISPLAY[key], key)
        self.category_combo.setCurrentIndex(0)
        self.category_combo.currentIndexChanged.connect(self.prepare_candidate_for_selected_category)
        new_cell = QtWidgets.QPushButton("New cell / pair")
        new_cell.clicked.connect(self.add_cell_or_pair)
        finish = QtWidgets.QPushButton("Finish Adjust / Enter")
        finish.clicked.connect(self.finish_selected)
        mode_widget = QtWidgets.QWidget()
        mode_layout = QtWidgets.QHBoxLayout(mode_widget)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.setSpacing(6)
        self.view_mode_button = QtWidgets.QPushButton("View / Rotate")
        self.edit_mode_button = QtWidgets.QPushButton("Edit Ellipsoid")
        self.view_mode_button.setCheckable(True)
        self.edit_mode_button.setCheckable(True)
        self.view_mode_button.clicked.connect(self.activate_camera_rotation_mode)
        self.edit_mode_button.clicked.connect(lambda: self.set_interaction_mode("edit"))
        mode_layout.addWidget(self.view_mode_button)
        mode_layout.addWidget(self.edit_mode_button)
        add_form.addRow("cell kind", self.category_combo)
        add_form.addRow("mouse mode", mode_widget)
        add_form.addRow(new_cell)
        add_form.addRow(finish)

        shape_group = add_section("selected_ellipsoid", "Selected ellipsoid")
        shape_form = QtWidgets.QFormLayout(shape_group.body)
        self.x_spin = self._double_spin(0, 10000, 100, 0.5)
        self.y_spin = self._double_spin(0, 10000, 100, 0.5)
        self.z_spin = self._double_spin(0, 10000, 10, 0.5)
        self.a_spin = self._double_spin(1, 300, 13, 0.5)
        self.b_spin = self._double_spin(1, 300, 13, 0.5)
        self.c_spin = self._double_spin(1, 300, 8, 0.5)
        for spin in (self.x_spin, self.y_spin, self.z_spin, self.a_spin, self.b_spin, self.c_spin):
            spin.valueChanged.connect(self._controls_to_cell)
        shape_compact_widget = QtWidgets.QWidget()
        shape_compact_layout = QtWidgets.QGridLayout(shape_compact_widget)
        shape_compact_layout.setContentsMargins(0, 0, 0, 0)
        shape_compact_layout.setHorizontalSpacing(12)
        shape_compact_layout.setVerticalSpacing(6)
        x_center_label = QtWidgets.QLabel("x center")
        y_center_label = QtWidgets.QLabel("y center")
        z_center_label = QtWidgets.QLabel("z center")
        radius_x_label = QtWidgets.QLabel("x radius a")
        radius_y_label = QtWidgets.QLabel("y radius b")
        radius_z_label = QtWidgets.QLabel("z radius c")
        shape_compact_layout.addWidget(x_center_label, 0, 0)
        shape_compact_layout.addWidget(self.x_spin, 1, 0)
        shape_compact_layout.addWidget(y_center_label, 0, 1)
        shape_compact_layout.addWidget(self.y_spin, 1, 1)
        shape_compact_layout.addWidget(z_center_label, 2, 0)
        shape_compact_layout.addWidget(self.z_spin, 3, 0)
        shape_compact_layout.addWidget(radius_x_label, 2, 1)
        shape_compact_layout.addWidget(self.a_spin, 3, 1)
        shape_compact_layout.addWidget(radius_y_label, 4, 0)
        shape_compact_layout.addWidget(self.b_spin, 5, 0)
        shape_compact_layout.addWidget(radius_z_label, 4, 1)
        shape_compact_layout.addWidget(self.c_spin, 5, 1)
        shape_compact_layout.setColumnStretch(0, 1)
        shape_compact_layout.setColumnStretch(1, 1)
        shape_form.addRow(shape_compact_widget)

        list_group = add_section("cell_list", "Cell list")
        list_layout = QtWidgets.QVBoxLayout(list_group.body)
        actions = QtWidgets.QHBoxLayout()
        delete_btn = QtWidgets.QPushButton("Delete")
        delete_btn.clicked.connect(self.delete_selected)
        prev_btn = QtWidgets.QPushButton("Prev")
        prev_btn.clicked.connect(lambda: self.select_relative(-1))
        next_btn = QtWidgets.QPushButton("Next")
        next_btn.clicked.connect(lambda: self.select_relative(1))
        actions.addWidget(prev_btn)
        actions.addWidget(next_btn)
        actions.addWidget(delete_btn)
        list_layout.addLayout(actions)

        self.cell_list = QtWidgets.QListWidget()
        self.cell_list.setMinimumHeight(112)
        self.cell_list.currentRowChanged.connect(self.select_cell)
        list_layout.addWidget(self.cell_list)

        save_group = add_section("save", "Save")
        save_layout = QtWidgets.QVBoxLayout(save_group.body)
        default_output_dir = output_root(self.settings) / MANUAL_FOLDER_NAME
        self.output_dir = QtWidgets.QLineEdit(str(default_output_dir))
        self.choose_output_button = QtWidgets.QPushButton("Choose folder")
        self.choose_output_button.setMaximumWidth(118)
        self.choose_output_button.clicked.connect(self.choose_output_dir)
        self.normal_save_button = QtWidgets.QPushButton("Save Full Initial CSV")
        self.normal_save_button.setMaximumWidth(210)
        self.normal_save_button.clicked.connect(self.save_csv)
        save_path_row = QtWidgets.QHBoxLayout()
        save_path_row.addWidget(self.output_dir, 1)
        save_path_row.addWidget(self.choose_output_button)
        save_layout.addLayout(save_path_row)
        self.normal_save_button_row = QtWidgets.QWidget()
        normal_save_layout = QtWidgets.QHBoxLayout(self.normal_save_button_row)
        normal_save_layout.setContentsMargins(0, 0, 0, 0)
        normal_save_layout.addStretch(1)
        normal_save_layout.addWidget(self.normal_save_button)
        save_layout.addWidget(self.normal_save_button_row)

        self.multi_frame_save_widget = QtWidgets.QFrame()
        self.multi_frame_save_widget.setObjectName("MultiFrameSaveWidget")
        self.multi_frame_save_widget.setStyleSheet(
            "QFrame#MultiFrameSaveWidget { background-color: rgba(72, 92, 122, 34); "
            "border: 1px solid rgba(120, 154, 205, 72); border-radius: 7px; }"
        )
        multi_save_layout = QtWidgets.QVBoxLayout(self.multi_frame_save_widget)
        multi_save_layout.setContentsMargins(8, 7, 8, 7)
        multi_save_layout.setSpacing(6)
        multi_title = QtWidgets.QLabel("Multi frame GT save")
        multi_title.setStyleSheet("font-weight: 650;")
        self.multi_frame_save_source_label = QtWidgets.QLabel("")
        self.multi_frame_save_source_label.setObjectName("MutedLabel")
        self.multi_frame_save_source_label.setWordWrap(True)
        self.multi_frame_save_mode_combo = WheelSafeComboBox()
        self.multi_frame_save_mode_combo.addItem("Overwrite imported CSV", "overwrite")
        self.multi_frame_save_mode_combo.setCurrentIndex(0)
        self.multi_frame_save_mode_combo.hide()
        self.multi_frame_save_mode_combo.currentIndexChanged.connect(
            self._refresh_multi_frame_save_mode_ui
        )
        self.multi_frame_save_description = QtWidgets.QLabel("")
        self.multi_frame_save_description.setObjectName("MutedLabel")
        self.multi_frame_save_description.setWordWrap(True)
        self.multi_frame_save_button = QtWidgets.QPushButton("Save current frame")
        self.multi_frame_save_button.clicked.connect(self.save_multi_frame_gt)
        lineage_row = QtWidgets.QHBoxLayout()
        lineage_row.setContentsMargins(0, 0, 0, 0)
        self.lineage_repair_status = QtWidgets.QLabel("Lineage repair unavailable")
        self.lineage_repair_status.setObjectName("MutedLabel")
        self.lineage_repair_status.setWordWrap(True)
        self.lineage_repair_undo_button = QtWidgets.QPushButton("Undo edit")
        self.lineage_repair_undo_button.setToolTip("Undo the last geometry or lineage edit (Ctrl/Command+Z)")
        self.lineage_repair_undo_button.setMaximumWidth(156)
        self.lineage_repair_undo_button.setEnabled(False)
        self.lineage_repair_undo_button.clicked.connect(self.undo_last_lineage_repair)
        lineage_row.addWidget(self.lineage_repair_status, 1)
        lineage_row.addWidget(self.lineage_repair_undo_button)
        multi_action_row = QtWidgets.QHBoxLayout()
        multi_action_row.setContentsMargins(0, 0, 0, 0)
        multi_action_row.addWidget(self.multi_frame_save_mode_combo, 1)
        multi_action_row.addWidget(self.multi_frame_save_button)
        multi_save_layout.addWidget(multi_title)
        multi_save_layout.addWidget(self.multi_frame_save_source_label)
        multi_save_layout.addLayout(lineage_row)
        multi_save_layout.addLayout(multi_action_row)
        multi_save_layout.addWidget(self.multi_frame_save_description)
        self.multi_frame_save_widget.hide()
        save_layout.addWidget(self.multi_frame_save_widget)
        self._refresh_multi_frame_save_mode_ui()

        # Voxel controls live inside the canvas overlay. Keep the left Auto
        # detection section as a compact fallback, then mirror its live widgets
        # into the same floating panel when that panel is open.
        self.voxel_display_overlay_body = voxel_group.body
        self.voxel_display_overlay_body.setParent(self)
        self.voxel_display_overlay_body.hide()
        controls.removeWidget(voxel_group)
        voxel_group.hide()
        self.control_sections.pop("voxel_display", None)
        controls.addStretch(1)
        for section_key in ("manual_cell", "selected_ellipsoid", "cell_list"):
            self.control_sections[section_key].set_expanded(False)
        self._sync_sections_toggle_button()

        # The canvas is self explanatory, so do not spend a row on a duplicate title.
        self.workspace_panel = QtWidgets.QGroupBox("")
        self.workspace_panel.setObjectName("WorkspacePanel")
        self.workspace_layout = QtWidgets.QVBoxLayout(self.workspace_panel)
        self.workspace_layout.setContentsMargins(2, 2, 2, 2)
        self.workspace_status = QtWidgets.QLabel("Recent TIFF")
        self.workspace_status.setWordWrap(True)
        self.workspace_status.setAlignment(QtCore.Qt.AlignCenter)
        self.workspace_status.setObjectName("RecentTiffTitle")
        self.viewer_host = ViewerHostFrame()
        self.viewer_host.setObjectName("ViewerHost")
        self.viewer_host.setAcceptDrops(True)
        self.viewer_host.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.viewer_host_layout = QtWidgets.QVBoxLayout(self.viewer_host)
        self.viewer_host_layout.setContentsMargins(0, 0, 0, 0)
        self.workspace_empty_page = QtWidgets.QWidget(self.viewer_host)
        empty_page_layout = QtWidgets.QVBoxLayout(self.workspace_empty_page)
        empty_page_layout.setContentsMargins(56, 44, 56, 44)
        empty_page_layout.addStretch(1)
        self.recent_tiff_panel = QtWidgets.QFrame(self.workspace_empty_page)
        self.recent_tiff_panel.setObjectName("RecentTiffPanel")
        self.recent_tiff_panel.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.recent_tiff_panel.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        self.recent_tiff_panel.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.recent_tiff_panel.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        self.recent_tiff_panel.setAutoFillBackground(False)
        self.recent_tiff_panel.setMinimumWidth(620)
        self.recent_tiff_panel.setMaximumWidth(820)
        # Theme owns the complete panel style. Keeping a dark local stylesheet here
        # made System/Light switch only recolor part of the initializer.
        self.recent_tiff_panel.setStyleSheet("")
        recent_panel_layout = QtWidgets.QVBoxLayout(self.recent_tiff_panel)
        recent_panel_layout.setContentsMargins(24, 22, 24, 24)
        recent_panel_layout.setSpacing(10)
        recent_header = QtWidgets.QWidget(self.recent_tiff_panel)
        recent_header_layout = QtWidgets.QHBoxLayout(recent_header)
        recent_header_layout.setContentsMargins(0, 0, 0, 0)
        recent_header_layout.setSpacing(8)
        recent_header_layout.addWidget(self.workspace_status, 1)
        self.recent_tiff_expand_button = QtWidgets.QToolButton(recent_header)
        self.recent_tiff_expand_button.setObjectName("RecentTiffExpandButton")
        self.recent_tiff_expand_button.setCheckable(True)
        self.recent_tiff_expand_button.setFixedSize(30, 30)
        self.recent_tiff_expand_button.setToolTip("Show recent TIFF history")
        recent_header_layout.addWidget(self.recent_tiff_expand_button)
        recent_panel_layout.addWidget(recent_header)
        self.recent_tiff_details = QtWidgets.QWidget(self.recent_tiff_panel)
        recent_details_layout = QtWidgets.QVBoxLayout(self.recent_tiff_details)
        recent_details_layout.setContentsMargins(0, 0, 0, 0)
        recent_details_layout.setSpacing(10)
        recent_hint = QtWidgets.QLabel(
            "Open a recent TIFF frame or sequence. You can also drag TIFF data anywhere here."
        )
        recent_hint.setObjectName("RecentTiffHint")
        recent_hint.setAlignment(QtCore.Qt.AlignCenter)
        recent_hint.setWordWrap(True)
        recent_details_layout.addWidget(recent_hint)
        recent_list_host = QtWidgets.QWidget(self.recent_tiff_details)
        self.recent_tiff_list_layout = QtWidgets.QVBoxLayout()
        self.recent_tiff_list_layout.setContentsMargins(0, 0, 0, 0)
        self.recent_tiff_list_layout.setSpacing(8)
        recent_list_host.setLayout(self.recent_tiff_list_layout)
        recent_details_layout.addWidget(recent_list_host)
        recent_panel_layout.addWidget(self.recent_tiff_details)
        recent_expanded = str(
            self.settings.value("initializer/recent_tiff_expanded", "false")
        ).lower() not in {"0", "false", "no"}
        self.recent_tiff_expand_button.toggled.connect(
            self.set_recent_tiff_expanded
        )
        self.set_recent_tiff_expanded(recent_expanded, persist=False)
        empty_page_layout.addWidget(self.recent_tiff_panel, 0, QtCore.Qt.AlignCenter)
        empty_page_layout.addStretch(1)
        self.viewer_host_layout.addWidget(self.workspace_empty_page, 1)
        self._refresh_recent_tiff_panel()

        self.voxel_display_toggle_button = QtWidgets.QToolButton(self.viewer_host)
        self.voxel_display_toggle_button.setObjectName("VoxelDisplayToggleButton")
        self.voxel_display_toggle_button.setFixedSize(30, 30)
        self.voxel_display_toggle_button.setCheckable(True)
        voxel_panel_open = str(
            self.settings.value("initializer/voxel_display_panel_open", "true")
        ).lower() not in {"0", "false", "no"}
        self.voxel_display_toggle_button.setChecked(voxel_panel_open)
        self.voxel_display_toggle_button.clicked.connect(self.toggle_voxel_display_panel)
        self.dimension_mode_button = DimensionModeToolButton(self.viewer_host)
        self.dimension_mode_button.setObjectName("DimensionModeButton")
        self.dimension_mode_button.setFixedSize(30, 30)
        self.dimension_mode_button.setCheckable(True)
        self.dimension_mode_button.setChecked(False)
        self.dimension_mode_button.setToolTip("Switch to 2D slice view")
        self.dimension_mode_button.setAccessibleName("Switch between 2D and 3D view")
        self.dimension_mode_button.clicked.connect(self.toggle_dimension_mode)

        self.voxel_display_panel = QtWidgets.QFrame(self.viewer_host)
        self.voxel_display_panel.setObjectName("VoxelDisplayPanel")
        self.voxel_display_panel.setProperty("userResizablePanel", True)
        self.voxel_display_panel.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.voxel_display_panel.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        self.voxel_display_panel.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.voxel_display_panel.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        self.voxel_display_panel.setAutoFillBackground(False)
        self._voxel_native_glass_result = 0
        self._voxel_native_glass_attempts = 0
        self._dataset_display_native_glass_result = 0
        self._dataset_display_native_glass_attempts = 0
        self._sequence_native_glass_result = 0
        self._sequence_native_glass_attempts = 0
        self.voxel_display_panel.setFixedWidth(500)
        saved_voxel_panel_height = str(
            self.settings.value("initializer/voxel_display_panel_height", "") or ""
        ).strip()
        try:
            self._voxel_panel_user_height: int | None = (
                max(1, int(saved_voxel_panel_height))
                if saved_voxel_panel_height
                else None
            )
        except (TypeError, ValueError):
            self._voxel_panel_user_height = None
        self.voxel_display_panel.setStyleSheet("")
        if sys.platform != "darwin":
            voxel_panel_shadow = QtWidgets.QGraphicsDropShadowEffect(
                self.voxel_display_panel
            )
            voxel_panel_shadow.setBlurRadius(24.0)
            voxel_panel_shadow.setOffset(0.0, 5.0)
            voxel_panel_shadow.setColor(QtGui.QColor(0, 0, 0, 145))
            self.voxel_display_panel.setGraphicsEffect(voxel_panel_shadow)
        voxel_panel_layout = QtWidgets.QVBoxLayout(self.voxel_display_panel)
        # No title row. The four labelled rows say what the panel is already,
        # and the heading was only pushing the controls down the panel.
        voxel_panel_layout.setContentsMargins(12, 8, 12, 11)
        voxel_panel_layout.setSpacing(5)

        self.voxel_display_scroll = QtWidgets.QScrollArea(self.voxel_display_panel)
        self.voxel_display_scroll.setObjectName("VoxelDisplayScroll")
        self.voxel_display_scroll.setWidgetResizable(True)
        self.voxel_display_scroll.setFocusPolicy(QtCore.Qt.NoFocus)
        self.voxel_display_scroll.viewport().setAttribute(QtCore.Qt.WA_StyledBackground, False)
        self.voxel_display_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.voxel_display_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.voxel_display_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.voxel_display_scroll.setMinimumHeight(80)
        self.voxel_display_scroll.setStyleSheet(
            "QScrollArea#VoxelDisplayScroll { background: transparent; border: none; } "
            "QScrollArea#VoxelDisplayScroll QWidget#qt_scrollarea_viewport { background: transparent; }"
        )
        self.voxel_display_scroll_contents = QtWidgets.QWidget()
        self.voxel_display_scroll_contents.setObjectName("VoxelDisplayScrollContents")
        self.voxel_display_scroll_contents.setAttribute(QtCore.Qt.WA_StyledBackground, False)
        voxel_scroll_layout = QtWidgets.QVBoxLayout(self.voxel_display_scroll_contents)
        voxel_scroll_layout.setContentsMargins(0, 0, 4, 0)
        voxel_scroll_layout.setSpacing(5)
        voxel_scroll_layout.setSizeConstraint(QtWidgets.QLayout.SetMinAndMaxSize)
        self.voxel_display_overlay_body.setParent(self.voxel_display_scroll_contents)
        self.voxel_display_overlay_body.show()
        # Advanced is intentionally outside the common display form. It is a
        # low-frequency metadata/calibration area and belongs at panel bottom.
        voxel_form.removeWidget(self.voxel_advanced_section)
        self.voxel_advanced_section.setParent(self.voxel_display_scroll_contents)
        _collapse_hidden_form_rows(voxel_form)
        voxel_scroll_layout.addWidget(self.voxel_display_overlay_body)
        self.auto_detection_overlay_section = CollapsibleSection(
            "Auto detection",
            self.voxel_display_scroll_contents,
        )
        self.auto_detection_overlay_section.setObjectName("OverlayAutoDetectionSection")
        overlay_auto_layout = QtWidgets.QVBoxLayout(
            self.auto_detection_overlay_section.body
        )
        overlay_auto_layout.setContentsMargins(8, 6, 8, 8)
        overlay_auto_layout.setSpacing(6)
        self.overlay_auto_config_path = QtWidgets.QLineEdit()
        self.overlay_auto_config_path.setReadOnly(True)
        self.overlay_auto_config_path.setMinimumWidth(0)
        self.overlay_auto_config_path.setToolTip(self.auto_config_path.toolTip())
        overlay_config_row = QtWidgets.QHBoxLayout()
        overlay_config_row.setContentsMargins(0, 0, 0, 0)
        overlay_config_row.setSpacing(6)
        overlay_choose_config = QtWidgets.QPushButton("Choose config")
        overlay_choose_config.clicked.connect(self.choose_auto_config)
        overlay_config_row.addWidget(self.overlay_auto_config_path, 1)
        overlay_config_row.addWidget(overlay_choose_config)
        self.overlay_auto_config_status = QtWidgets.QLabel()
        self.overlay_auto_config_status.setObjectName("MutedLabel")
        self.overlay_auto_config_status.setWordWrap(True)
        self.overlay_annotation_match_checkbox = QtWidgets.QCheckBox(
            self.annotation_match_checkbox.text()
        )
        self.overlay_annotation_match_checkbox.setToolTip(
            self.annotation_match_checkbox.toolTip()
        )
        self.overlay_annotation_match_checkbox.toggled.connect(
            self._on_overlay_annotation_match_toggled
        )
        overlay_annotation_row = QtWidgets.QHBoxLayout()
        overlay_annotation_row.setContentsMargins(0, 0, 0, 0)
        overlay_annotation_row.setSpacing(6)
        self.overlay_annotation_source_path = QtWidgets.QLineEdit()
        self.overlay_annotation_source_path.setReadOnly(True)
        self.overlay_annotation_source_path.setPlaceholderText("No GT selected")
        overlay_choose_annotations = QtWidgets.QPushButton("Choose annotations")
        overlay_choose_annotations.clicked.connect(self.choose_annotation_source)
        self.overlay_gt_visibility_button = QtWidgets.QPushButton("Show GT")
        self.overlay_gt_visibility_button.setMinimumWidth(74)
        self.overlay_gt_visibility_button.clicked.connect(self.close_annotation_source)
        overlay_annotation_row.addWidget(self.overlay_annotation_source_path, 1)
        overlay_annotation_row.addWidget(overlay_choose_annotations)
        overlay_annotation_row.addWidget(self.overlay_gt_visibility_button)
        self.overlay_annotation_status = QtWidgets.QLabel()
        self.overlay_annotation_status.setObjectName("MutedLabel")
        self.overlay_annotation_status.setWordWrap(True)
        overlay_action_row = QtWidgets.QHBoxLayout()
        overlay_action_row.setContentsMargins(0, 0, 0, 0)
        overlay_action_row.setSpacing(6)
        self.overlay_auto_detect_button = QtWidgets.QPushButton()
        self.overlay_auto_detect_button.setObjectName("AutoDetectButton")
        self.overlay_auto_detect_button.clicked.connect(self.run_auto_detect_cells)
        self.overlay_auto_config_menu_button = QtWidgets.QToolButton()
        self.overlay_auto_config_menu_button.setText("▼")
        self.overlay_auto_config_menu_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.overlay_auto_config_menu_button.setFixedWidth(32)
        self.overlay_clean_auto_button = QtWidgets.QPushButton("Clean Auto Detect")
        self.overlay_clean_auto_button.setObjectName("CleanAutoButton")
        self.overlay_clean_auto_button.clicked.connect(self.clean_auto_detected_cells)
        overlay_action_row.addWidget(self.overlay_auto_detect_button, 1)
        overlay_action_row.addWidget(self.overlay_auto_config_menu_button)
        overlay_action_row.addWidget(self.overlay_clean_auto_button)
        overlay_auto_layout.addLayout(overlay_config_row)
        overlay_auto_layout.addWidget(self.overlay_auto_config_status)
        overlay_auto_layout.addWidget(self.overlay_annotation_match_checkbox)
        overlay_auto_layout.addLayout(overlay_annotation_row)
        overlay_auto_layout.addWidget(self.overlay_annotation_status)
        overlay_auto_layout.addLayout(overlay_action_row)
        self.auto_detection_overlay_section.expandedChanged.connect(
            self._schedule_voxel_panel_resize
        )
        voxel_scroll_layout.addWidget(self.auto_detection_overlay_section)
        voxel_scroll_layout.addWidget(self.voxel_advanced_section)
        voxel_scroll_layout.addStretch(1)
        self.voxel_display_scroll.setWidget(self.voxel_display_scroll_contents)
        voxel_panel_layout.addWidget(self.voxel_display_scroll, 1)
        self.voxel_display_resize_handle = PanelHeightResizeHandle(
            self.voxel_display_panel,
            self.voxel_display_panel,
        )
        self.voxel_display_resize_handle.heightRequested.connect(
            self._resize_voxel_panel_from_handle
        )
        self.voxel_display_resize_handle.resizeFinished.connect(
            self._finish_voxel_panel_resize
        )
        voxel_panel_layout.addWidget(self.voxel_display_resize_handle)
        voxel_form.setContentsMargins(0, 2, 0, 0)
        voxel_form.setVerticalSpacing(6)
        voxel_form.setHorizontalSpacing(8)
        self.voxel_advanced_section.header.layout().setContentsMargins(10, 4, 5, 4)
        self.voxel_advanced_section.title_label.setStyleSheet(
            "font-family: '.AppleSystemUIFont'; font-weight: 500;"
        )
        self.voxel_advanced_section.expandedChanged.connect(
            self._schedule_voxel_panel_resize
        )
        # Apply the system font to text widgets without repolishing the
        # Cocoa-backed panel host through an inherited stylesheet rule.
        text_widgets = self.voxel_display_panel.findChildren(QtWidgets.QLabel)
        text_widgets += self.voxel_display_panel.findChildren(QtWidgets.QCheckBox)
        for text_widget in text_widgets:
            clean_font = QtGui.QFont(text_widget.font())
            clean_font.setFamily(".AppleSystemUIFont")
            clean_font.setWeight(QtGui.QFont.Normal)
            text_widget.setFont(clean_font)
        button_widgets = self.voxel_display_panel.findChildren(QtWidgets.QPushButton)
        button_widgets += self.voxel_display_panel.findChildren(QtWidgets.QToolButton)
        for button in button_widgets:
            clean_font = QtGui.QFont(button.font())
            clean_font.setFamily(".AppleSystemUIFont")
            button.setFont(clean_font)
        for compact_button in (
            self.ellipsoid_visibility_button,
            self.center_visibility_button,
            self.fine_shape_visibility_button,
            self.segmentation_visibility_button,
        ):
            compact_button.setFixedSize(78, 32)
            compact_button.setSizePolicy(
                QtWidgets.QSizePolicy.Fixed,
                QtWidgets.QSizePolicy.Fixed,
            )
        self._sync_compact_display_toggle(
            self.ellipsoid_visibility_button,
            True,
            "shell display",
        )
        self._sync_compact_display_toggle(
            self.center_visibility_button,
            True,
            "center display",
        )
        self._sync_compact_display_toggle(
            self.fine_shape_visibility_button,
            False,
            "FineShape display",
        )
        self._sync_compact_display_toggle(
            self.segmentation_visibility_button,
            False,
            "segmentation display",
        )
        self._refresh_segmentation_gt_color_button()
        self._refresh_center_point_color_button()
        self.voxel_display_panel.setVisible(voxel_panel_open)
        self._sync_auto_detection_overlay()
        self.viewer_host.resized.connect(self._schedule_voxel_panel_resize)
        QtCore.QTimer.singleShot(0, self._resize_voxel_display_panel)

        self.workspace_camera_button = CameraViewToolButton(self.viewer_host)
        self.workspace_camera_button.setObjectName("WorkspaceCameraButton")
        self.workspace_camera_button.setFixedSize(30, 30)
        self.workspace_camera_button.setCheckable(True)
        self.workspace_camera_button.setChecked(False)
        self.workspace_camera_button.setToolTip("Force 3D rotate mode")
        self.workspace_camera_button.setAccessibleName("Force 3D rotate mode")
        self.workspace_camera_button.clicked.connect(self.activate_camera_rotation_mode)
        self.workspace_overlay_button = OverlayVisibilityButton(self.viewer_host)
        self.workspace_overlay_button.setObjectName("WorkspaceOverlayButton")
        self.workspace_overlay_button.setFixedSize(30, 30)
        self.workspace_overlay_button.setCheckable(True)
        self.workspace_overlay_button.setToolTip("Switch observation mode")
        self.workspace_overlay_button.setAccessibleName("Switch cell observation mode")
        self.workspace_overlay_button.clicked.connect(self.toggle_overlay_comparison)
        self.diagnostic_mode_button = DiagnosticModeToolButton(self.viewer_host)
        self.diagnostic_mode_button.setObjectName("WorkspaceDiagnosticButton")
        self.diagnostic_mode_button.setFixedSize(30, 30)
        self.diagnostic_mode_button.setCheckable(True)
        self.diagnostic_mode_button.setChecked(False)
        self.diagnostic_mode_button.setToolTip(
            "Diagnostic mode. Shift click cells, right click to label what you see."
        )
        self.diagnostic_mode_button.setAccessibleName("Diagnostic mode")
        self.diagnostic_mode_button.clicked.connect(self.set_diagnostic_mode)
        self.workspace_napari_tools_button = NapariToolsButton(self.viewer_host)
        self.workspace_napari_tools_button.setObjectName("WorkspaceNapariToolsButton")
        self.workspace_napari_tools_button.setFixedSize(30, 30)
        self.workspace_napari_tools_button.setCheckable(True)
        self.workspace_napari_tools_button.setChecked(False)
        self.workspace_napari_tools_button.setToolTip("Show napari tools")
        self.workspace_napari_tools_button.setAccessibleName("Show napari tools")
        self.workspace_napari_tools_button.clicked.connect(self.toggle_napari_native_tools)
        self.workspace_fullscreen_button = FullscreenToolButton(self.viewer_host)
        self.workspace_fullscreen_button.setObjectName("WorkspaceFullscreenButton")
        self.workspace_fullscreen_button.setFixedSize(30, 30)
        self.workspace_fullscreen_button.setToolTip("Full screen")
        self.workspace_fullscreen_button.setAccessibleName("Full screen 3D view")
        self.workspace_fullscreen_button.clicked.connect(self.toggle_workspace_fullscreen)
        self.workspace_new_viewer_button = NewViewerToolButton(self.viewer_host)
        self.workspace_new_viewer_button.setObjectName("WorkspaceNewViewerButton")
        self.workspace_new_viewer_button.setFixedSize(30, 30)
        view_menu = QtWidgets.QMenu(self.workspace_new_viewer_button)
        view_menu.addAction("2 synchronized views", lambda: self.open_synced_review(2))
        view_menu.addAction("4 synchronized views", lambda: self.open_synced_review(4))
        self.resume_review_action = view_menu.addAction("Return to synchronized review", self.resume_synced_review)
        view_menu.aboutToShow.connect(lambda: self.resume_review_action.setEnabled(self._synced_review_window is not None))
        view_menu.addSeparator()
        view_menu.addAction("Separate independent window", self.newViewerRequested.emit)
        self.workspace_new_viewer_button.setMenu(view_menu)
        self.workspace_new_viewer_button.doubleClicked.connect(self.newViewerRequested.emit)
        self.dataset_display_toggle_button = QtWidgets.QToolButton(self.viewer_host)
        self.dataset_display_toggle_button.setObjectName("DatasetDisplayToggleButton")
        self.dataset_display_toggle_button.setFixedSize(30, 30)
        self.dataset_display_toggle_button.setCheckable(True)
        display_panel_open = str(
            self.settings.value("initializer/dataset_display_panel_open", "true")
        ).lower() not in {"0", "false", "no"}
        self.dataset_display_toggle_button.setChecked(display_panel_open)
        self.dataset_display_toggle_button.clicked.connect(self.toggle_dataset_display_panel)

        self.dataset_display_panel = QtWidgets.QFrame(self.viewer_host)
        self.dataset_display_panel.setObjectName("DatasetDisplayPanel")
        self.dataset_display_panel.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.dataset_display_panel.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        self.dataset_display_panel.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.dataset_display_panel.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        self.dataset_display_panel.setAutoFillBackground(False)
        self.dataset_display_panel.setFixedWidth(370)
        self.dataset_display_panel.setStyleSheet("")
        panel_shadow = QtWidgets.QGraphicsDropShadowEffect(self.dataset_display_panel)
        panel_shadow.setBlurRadius(22.0)
        panel_shadow.setOffset(0.0, 5.0)
        panel_shadow.setColor(QtGui.QColor(0, 0, 0, 135))
        self.dataset_display_panel.setGraphicsEffect(panel_shadow)
        display_layout = QtWidgets.QGridLayout(self.dataset_display_panel)
        display_layout.setContentsMargins(11, 8, 11, 8)
        display_layout.setHorizontalSpacing(7)
        display_layout.setVerticalSpacing(3)
        display_layout.setColumnMinimumWidth(0, 56)
        display_layout.setColumnStretch(1, 1)
        display_layout.setColumnMinimumWidth(2, 92)
        display_title = QtWidgets.QLabel("Dataset display")
        display_title.setStyleSheet("font-weight: 650;")
        self.dataset_display_name = QtWidgets.QLabel("No dataset")
        self.dataset_display_name.setObjectName("MutedLabel")
        self.dataset_display_name.setMinimumWidth(0)
        self.dataset_display_name.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored,
            QtWidgets.QSizePolicy.Preferred,
        )
        self.dataset_display_name.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        display_heading = QtWidgets.QWidget(self.dataset_display_panel)
        display_heading.setStyleSheet("background: transparent;")
        heading_layout = QtWidgets.QHBoxLayout(display_heading)
        heading_layout.setContentsMargins(0, 0, 0, 1)
        heading_layout.setSpacing(8)
        heading_layout.addWidget(display_title, 0)
        heading_layout.addWidget(self.dataset_display_name, 1)
        display_layout.addWidget(display_heading, 0, 0, 1, 3)

        self.dataset_contrast_slider = DatasetContrastRangeSlider(
            self.dataset_display_panel
        )
        self.dataset_contrast_slider.valuesChanged.connect(
            self._on_dataset_contrast_slider_changed
        )
        self.dataset_contrast_slider.interactionFinished.connect(
            self._finish_dataset_display_slider_change
        )
        contrast_label = QtWidgets.QLabel("Contrast")
        contrast_label.setFixedWidth(56)
        display_layout.addWidget(contrast_label, 1, 0)
        display_layout.addWidget(self.dataset_contrast_slider, 1, 1, 1, 2)

        self.dataset_gamma_slider = DatasetGammaSlider(self.dataset_display_panel)
        self.dataset_gamma_slider.valueChanged.connect(
            self._on_dataset_gamma_slider_changed
        )
        self.dataset_gamma_slider.interactionFinished.connect(
            self._finish_dataset_display_slider_change
        )
        self.dataset_save_display_button = QtWidgets.QPushButton("Remember")
        self.dataset_save_display_button.setFixedWidth(92)
        self.dataset_save_display_button.setFixedHeight(27)
        self.dataset_save_display_button.clicked.connect(self.remember_dataset_display)
        gamma_label = QtWidgets.QLabel("Gamma")
        gamma_label.setFixedWidth(56)
        display_layout.addWidget(gamma_label, 2, 0)
        display_layout.addWidget(self.dataset_gamma_slider, 2, 1, 1, 2)
        self.dataset_display_status = QtWidgets.QLabel("Raw TIFF range, Gamma 1.0")
        self.dataset_display_status.setObjectName("MutedLabel")
        status_font = QtGui.QFont(self.dataset_display_status.font())
        status_font.setPointSizeF(max(8.0, status_font.pointSizeF() - 1.0))
        self.dataset_display_status.setFont(status_font)
        display_layout.addWidget(self.dataset_display_status, 3, 0, 1, 2)
        display_layout.addWidget(
            self.dataset_save_display_button,
            3,
            2,
            1,
            1,
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
        )
        for glass_button in (
            self.control_panel_toggle_button,
            self.sections_toggle_button,
            self.voxel_display_toggle_button,
            self.dimension_mode_button,
            self.workspace_camera_button,
            self.workspace_overlay_button,
            self.diagnostic_mode_button,
            self.workspace_napari_tools_button,
            self.workspace_fullscreen_button,
            self.workspace_new_viewer_button,
            self.dataset_display_toggle_button,
            self.voxel_advanced_section.toggle_button,
            self.auto_detection_overlay_section.toggle_button,
            self.overlay_auto_config_menu_button,
            self.ellipsoid_shell_color_button,
            self.ellipsoid_shell_color_reset_button,
            self.segmentation_gt_color_button,
            self.segmentation_gt_color_reset_button,
            overlay_choose_config,
            overlay_choose_annotations,
            self.overlay_gt_visibility_button,
            self.dataset_save_display_button,
        ):
            self._prepare_native_glass_control(glass_button)
        self.dataset_display_panel.setVisible(display_panel_open)
        self.viewer_host.set_corner_widgets(
            self.workspace_camera_button,
            self.workspace_overlay_button,
            self.diagnostic_mode_button,
            self.workspace_napari_tools_button,
            self.workspace_fullscreen_button,
            self.workspace_new_viewer_button,
            self.dataset_display_toggle_button,
        )
        self.viewer_host.set_top_right_panel_widget(self.dataset_display_panel)
        self.viewer_host.set_top_left_widgets(
            self.voxel_display_toggle_button,
            self.voxel_display_panel,
            self.dimension_mode_button,
        )
        if voxel_panel_open:
            QtCore.QTimer.singleShot(0, self._install_voxel_display_native_glass)
        if display_panel_open:
            QtCore.QTimer.singleShot(0, self._install_dataset_display_native_glass)
        self._refresh_voxel_display_toggle()
        self._refresh_dataset_display_toggle()
        self.rotation_mode_feedback = QtWidgets.QLabel(self.viewer_host)
        self.rotation_mode_feedback.setObjectName("RotationModeFeedback")
        self.rotation_mode_feedback.setAlignment(QtCore.Qt.AlignCenter)
        self.rotation_mode_feedback.setStyleSheet(
            "QLabel { background-color: rgba(12, 16, 24, 178); color: rgba(255, 255, 255, 242); "
            "border: 1px solid rgba(255, 255, 255, 72); border-radius: 12px; "
            "padding: 7px 17px; font-weight: 600; }"
        )
        self.rotation_mode_feedback.hide()
        self.viewer_host.set_center_overlay_widget(self.rotation_mode_feedback)
        self.sequence_controls = QtWidgets.QWidget()
        self.sequence_controls.setObjectName("SequenceControls")
        self.sequence_controls.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.sequence_controls.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        self.sequence_controls.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.sequence_controls.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        self.sequence_controls.setAutoFillBackground(False)
        self.sequence_controls.setStyleSheet("")
        # Deliberately no QGraphicsDropShadowEffect here. A graphics effect
        # makes Qt render this whole subtree into a cached offscreen pixmap,
        # and Qt only re-renders the sub-rect a child reports as dirty. On
        # this widget -- which is also WA_NativeWindow so the Cocoa glass
        # sibling can attach, a combination graphics effects do not support
        # -- that cache kept the timeline's previously drawn frame bubble and
        # composited it next to the current one, leaving two frame labels on
        # the bar that no child-side update()/repaint() could clear. The
        # native glass panel already provides this bar's depth and shadow.

        sequence_layout = QtWidgets.QGridLayout(self.sequence_controls)
        sequence_layout.setContentsMargins(2, 0, 2, 0)
        sequence_layout.setHorizontalSpacing(6)
        sequence_layout.setVerticalSpacing(0)
        self.sequence_navigation = QtWidgets.QWidget(self.sequence_controls)
        self.sequence_navigation.setObjectName("SequenceNavigation")
        navigation_layout = QtWidgets.QHBoxLayout(self.sequence_navigation)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(1)
        self.sequence_previous_button = SequenceStepButton(-1, self.sequence_navigation)
        self.sequence_previous_button.setObjectName("SequencePreviousButton")
        self.sequence_previous_button.clicked.connect(self.step_sequence_backward)
        self.sequence_play_button = SequencePlayButton(self.sequence_navigation)
        self.sequence_play_button.setObjectName("SequencePlayButton")
        self.sequence_play_button.clicked.connect(self.toggle_sequence_playback)
        self.sequence_next_button = SequenceStepButton(1, self.sequence_navigation)
        self.sequence_next_button.setObjectName("SequenceNextButton")
        self.sequence_next_button.clicked.connect(self.step_sequence_forward)
        for step_button in (self.sequence_previous_button, self.sequence_next_button):
            step_button.setProperty("nativeGlassCornerRadius", 16.0)
            step_button.setProperty("nativeGlassTintAlpha", 0.13)
            step_button.setProperty("deferNativeGlassUntilVisible", True)
            self._prepare_native_glass_control(step_button)
        self.sequence_play_button.setProperty("nativeGlassCornerRadius", 27.0)
        self.sequence_play_button.setProperty("nativeGlassTintAlpha", 0.16)
        self.sequence_play_button.setProperty("deferNativeGlassUntilVisible", True)
        self._prepare_native_glass_control(self.sequence_play_button)
        navigation_layout.addWidget(self.sequence_previous_button)
        navigation_layout.addWidget(self.sequence_play_button)
        navigation_layout.addWidget(self.sequence_next_button)
        self.sequence_slider = SequenceTimelineSlider(self.sequence_controls)
        self.sequence_slider.setObjectName("SequenceSlider")
        self.sequence_slider.setRange(0, 0)
        self.sequence_slider.valueChanged.connect(self._on_sequence_slider_changed)
        self.sequence_slider.sliderReleased.connect(self._on_sequence_slider_released)
        self.sequence_slider.playPauseRequested.connect(self.sequence_play_button.click)
        self.sequence_slider.previousFrameRequested.connect(self.step_sequence_backward)
        self.sequence_slider.nextFrameRequested.connect(self.step_sequence_forward)
        self.sequence_frame_label = QtWidgets.QLabel("Frame 1 of 1")
        self.sequence_frame_label.setObjectName("SequenceFrameLabel")
        self.sequence_frame_label.hide()
        self.slice_slider = SliceTimelineSlider(self.sequence_controls)
        self.slice_slider.setObjectName("SliceSlider")
        self.slice_slider.setRange(0, 0)
        self.slice_slider.valueChanged.connect(self._on_slice_slider_changed)
        self.slice_slider.hide()
        sequence_layout.addWidget(self.sequence_navigation, 0, 0, 2, 1)
        sequence_layout.addWidget(self.slice_slider, 0, 1)
        sequence_layout.addWidget(self.sequence_slider, 1, 1)
        sequence_layout.setColumnStretch(1, 1)
        self.sequence_controls.hide()
        self.sequence_overlay_toggle = QtWidgets.QToolButton(self.viewer_host)
        self.sequence_overlay_toggle.setObjectName("SequenceOverlayToggle")
        self.sequence_overlay_toggle.setFixedSize(25, 25)
        self.sequence_overlay_toggle.setCheckable(True)
        self.sequence_overlay_toggle.setChecked(True)
        self.sequence_overlay_toggle.setArrowType(QtCore.Qt.DownArrow)
        self.sequence_overlay_toggle.setToolTip("Hide timeline controls")
        self.sequence_overlay_toggle.clicked.connect(self.toggle_sequence_overlay)
        self.sequence_overlay_toggle.hide()
        self._prepare_native_glass_control(self.sequence_overlay_toggle)
        self.viewer_host.set_bottom_overlay_widgets(
            self.sequence_controls,
            self.sequence_overlay_toggle,
        )
        self.workspace_layout.addWidget(self.viewer_host, 1)
        main.addWidget(self.workspace_panel, 1)

        self._install_shortcuts()
        self.set_interaction_mode("view")
        self.set_control_panel_visible(False)
        QtCore.QTimer.singleShot(0, self._position_control_panel_toggle)

    def _view_box(self, title: str, canvas: ProjectionCanvas) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(box)
        label = QtWidgets.QLabel(title)
        label.setObjectName("MutedLabel")
        layout.addWidget(label)
        layout.addWidget(canvas, 1)
        return box

    def _double_spin(self, low: float, high: float, value: float, step: float) -> QtWidgets.QDoubleSpinBox:
        spin = WheelSafeDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(3)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    def _sync_sections_toggle_button(self, *_args) -> None:
        any_expanded = any(section.is_expanded() for section in self.control_sections.values())
        if any_expanded:
            self.sections_toggle_button.setArrowType(QtCore.Qt.UpArrow)
            action = "Collapse all sections"
        else:
            self.sections_toggle_button.setArrowType(QtCore.Qt.DownArrow)
            action = "Expand all sections"
        self.sections_toggle_button.setToolTip(action)
        self.sections_toggle_button.setAccessibleName(action)

    def toggle_all_control_sections(self) -> None:
        expand = not any(section.is_expanded() for section in self.control_sections.values())
        for section in self.control_sections.values():
            section.set_expanded(expand)
        self._sync_sections_toggle_button()

    def _position_control_panel_toggle(self) -> None:
        if not hasattr(self, "control_panel_toggle_button"):
            return
        button = self.control_panel_toggle_button
        margin = 6
        if self._control_panel_visible:
            x = max(margin, self.control_panel.geometry().right() - button.width() - margin + 1)
            y = margin
        else:
            x = margin
            if hasattr(self, "viewer_host"):
                viewer_top = self.viewer_host.mapTo(self, QtCore.QPoint(0, 0)).y()
                y = max(margin, viewer_top + 10)
            else:
                y = margin
        button.move(x, y)
        button.raise_()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._position_control_panel_toggle()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._sync_idle_resources()
        self._refresh_recent_tiff_panel()
        self._bind_display_change_signal()
        QtCore.QTimer.singleShot(0, self._position_control_panel_toggle)
        QtCore.QTimer.singleShot(0, self._install_voxel_display_native_glass)
        QtCore.QTimer.singleShot(0, self._install_dataset_display_native_glass)
        QtCore.QTimer.singleShot(0, self._sync_recent_tiff_native_glass)
        QtCore.QTimer.singleShot(0, self._sync_sequence_native_glass)
        QtCore.QTimer.singleShot(0, self._install_native_glass_controls)
        # The Initializer is created lazily inside a stacked page. Offer the
        # recovery copy once it is actually visible rather than while hidden.
        QtCore.QTimer.singleShot(0, self._offer_initializer_recovery)

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        self._recent_tiff_availability_timer.stop()
        # QStackedWidget already hides the complete native view hierarchy.
        # Keep installed glass children alive across page navigation so the
        # next visit does not visibly rebuild every panel and button.
        super().hideEvent(event)
        self._sync_idle_resources()

    def _sync_idle_resources(self, *_args) -> None:
        active = self.isVisible() and self._ui_activity.active
        if active:
            if not self._recent_tiff_availability_timer.isActive():
                self._recent_tiff_availability_timer.start()
                self._refresh_recent_tiff_panel()
        else:
            self._recent_tiff_availability_timer.stop()
        store = self._sequence_store
        # User-requested scientific playback is work, even without input.
        # Do not interrupt it or the independent auto-detection process.
        idle = not active and not self._sequence_playback_active
        if store is not None:
            store.set_idle(idle, self.current_volume_index)
        if idle:
            # Only derived rings are discarded; editable cells remain intact.
            self._gallery_ring_cache_by_index.clear()

    def _bind_display_change_signal(self) -> None:
        top_window = self.window()
        handle = top_window.windowHandle() if top_window is not None else None
        if handle is None or handle is self._display_window_handle:
            return
        if self._display_window_handle is not None:
            try:
                self._display_window_handle.screenChanged.disconnect(
                    self._schedule_display_refresh
                )
            except (RuntimeError, TypeError):
                pass
        handle.screenChanged.connect(self._schedule_display_refresh)
        self._display_window_handle = handle

    def set_control_panel_visible(self, visible: bool) -> None:
        self._control_panel_visible = bool(visible)
        self.control_panel.setVisible(self._control_panel_visible)
        if self._control_panel_visible:
            self.control_panel_toggle_button.setArrowType(QtCore.Qt.LeftArrow)
            action = "Hide controls"
        else:
            self.control_panel_toggle_button.setArrowType(QtCore.Qt.RightArrow)
            action = "Show controls"
        self.control_panel_toggle_button.setToolTip(action)
        self.control_panel_toggle_button.setAccessibleName(action)
        if hasattr(self, "viewer_host"):
            # When the left toolbar is hidden its restore button occupies the
            # canvas corner. Keep the voxel panel button beside it, not below it.
            self.viewer_host.set_top_left_x_offset(
                36 if not self._control_panel_visible else 0
            )
        QtCore.QTimer.singleShot(0, self._position_control_panel_toggle)

    def toggle_control_panel(self) -> None:
        if self._workspace_fullscreen:
            return
        self.set_control_panel_visible(not self._control_panel_visible)

    def activate_camera_rotation_mode(self) -> None:
        self._set_cell_rotation_mode(False, show_feedback=False)
        self._camera_rotation_forced = True
        self._give_camera_mouse_control()

    def toggle_dimension_mode(self) -> None:
        if self.napari_viewer is None:
            self.dimension_mode_button.setChecked(False)
            return
        dims = getattr(self.napari_viewer, "dims", None)
        if dims is None:
            return
        dims.ndisplay = 3 if int(getattr(dims, "ndisplay", 3)) == 2 else 2

    def toggle_sequence_overlay(self) -> None:
        expanded = bool(self.sequence_overlay_toggle.isChecked())
        has_controls = self.volume is not None and (
            len(self.volume_paths) > 1
            or (
                self.napari_viewer is not None
                and int(getattr(self.napari_viewer.dims, "ndisplay", 3)) == 2
            )
        )
        self.sequence_controls.setVisible(expanded and has_controls)
        self._sync_sequence_native_glass()
        self.sequence_overlay_toggle.setArrowType(
            QtCore.Qt.DownArrow if expanded else QtCore.Qt.UpArrow
        )
        self.sequence_overlay_toggle.setToolTip(
            "Hide timeline controls" if expanded else "Show timeline controls"
        )
        self.viewer_host.position_bottom_overlay_widgets()
        self._schedule_voxel_panel_resize()

    def _show_rotation_mode_feedback(self, text: str, duration_ms: int) -> None:
        if not hasattr(self, "rotation_mode_feedback"):
            return
        self.rotation_mode_feedback.setText(text)
        self.rotation_mode_feedback.adjustSize()
        self.viewer_host.position_center_overlay_widget()
        self.rotation_mode_feedback.show()
        self.rotation_mode_feedback.raise_()
        self._rotation_feedback_timer.start(duration_ms)

    def _hide_rotation_mode_feedback(self) -> None:
        if hasattr(self, "_rotation_feedback_timer"):
            self._rotation_feedback_timer.stop()
        if hasattr(self, "rotation_mode_feedback"):
            self.rotation_mode_feedback.hide()

    def _set_cell_rotation_mode(self, enabled: bool, *, show_feedback: bool = True) -> bool:
        enabled = bool(enabled) and self.selected_cell is not None
        if enabled == self._cell_rotation_mode:
            return enabled
        self._cell_rotation_mode = enabled
        self._clear_cell_rotation_drag_state()
        self._stop_control_drag()
        self._clear_napari_point_selection_box()
        if enabled:
            cell = self.selected_cell
            assert cell is not None
            # Rotation is a rigid transform. Keep the selected center and all
            # three radii fixed until the user explicitly leaves this mode.
            self._rotation_locked_cell_state = (cell.x, cell.y, cell.z, cell.a, cell.b, cell.c)
            self._camera_rotation_forced = False
            if hasattr(self, "workspace_camera_button"):
                self.workspace_camera_button.blockSignals(True)
                self.workspace_camera_button.setChecked(False)
                self.workspace_camera_button.blockSignals(False)
            self._activate_view_layer()
            for control in (
                self.x_spin,
                self.y_spin,
                self.z_spin,
                self.a_spin,
                self.b_spin,
                self.c_spin,
            ):
                control.setEnabled(False)
            if show_feedback:
                self._show_rotation_mode_feedback("Rotation Mode", 1400)
        else:
            self._rotation_locked_cell_state = None
            for control in (
                self.x_spin,
                self.y_spin,
                self.z_spin,
                self.a_spin,
                self.b_spin,
                self.c_spin,
            ):
                control.setEnabled(self.selected_cell is not None)
            self._apply_napari_interaction_mode()
            if show_feedback:
                self._show_rotation_mode_feedback("Rotation Mode Off", 950)
        return enabled

    def _restore_rotation_locked_cell_state(self) -> None:
        if not self._cell_rotation_mode or self.selected_cell is None:
            return
        state = self._rotation_locked_cell_state
        if state is None:
            return
        cell = self.selected_cell
        cell.x, cell.y, cell.z, cell.a, cell.b, cell.c = state

    def toggle_cell_rotation_mode(self) -> bool:
        return self._set_cell_rotation_mode(not self._cell_rotation_mode)

    def toggle_workspace_fullscreen(self) -> None:
        self.set_workspace_fullscreen(not self._workspace_fullscreen)

    def set_workspace_fullscreen(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._workspace_fullscreen:
            return

        top_window = self.window()
        if enabled:
            self._control_panel_visible_before_fullscreen = self._control_panel_visible
            self._window_was_fullscreen = top_window.isFullScreen()
            self._window_was_maximized = top_window.isMaximized()
            self._toolbar_visibility_before_fullscreen = [
                (toolbar, not toolbar.isHidden())
                for toolbar in top_window.findChildren(QtWidgets.QToolBar)
                if toolbar.objectName() == "AppearanceBar" or toolbar.parentWidget() is top_window
            ]
            self._workspace_fullscreen = True
            self.set_control_panel_visible(False)
            self.control_panel_toggle_button.hide()
            for toolbar, _was_visible in self._toolbar_visibility_before_fullscreen:
                toolbar.hide()
            self.workspace_panel.setTitle("")
            self.workspace_panel.setProperty("workspaceFullscreen", True)
            self.workspace_layout.setContentsMargins(4, 4, 4, 4)
            self.workspace_fullscreen_button.set_exit_mode(True)
            self.workspace_fullscreen_button.setToolTip("Exit full screen")
            self.workspace_fullscreen_button.setAccessibleName("Exit full screen 3D view")
            self._refresh_workspace_panel_style()
            self.viewer_host.position_corner_widget()
            top_window.showFullScreen()
            return

        self._workspace_fullscreen = False
        self.set_control_panel_visible(self._control_panel_visible_before_fullscreen)
        self.control_panel_toggle_button.show()
        for toolbar, was_visible in self._toolbar_visibility_before_fullscreen:
            toolbar.setVisible(was_visible)
        self._toolbar_visibility_before_fullscreen = []
        self.workspace_panel.setTitle("")
        self.workspace_panel.setProperty("workspaceFullscreen", False)
        self.workspace_layout.setContentsMargins(2, 2, 2, 2)
        self.workspace_fullscreen_button.set_exit_mode(False)
        self.workspace_fullscreen_button.setToolTip("Full screen")
        self.workspace_fullscreen_button.setAccessibleName("Full screen 3D view")
        self._refresh_workspace_panel_style()
        self.viewer_host.position_corner_widget()
        if self._window_was_fullscreen:
            top_window.showFullScreen()
        elif self._window_was_maximized:
            top_window.showMaximized()
        else:
            top_window.showNormal()

    def _refresh_workspace_panel_style(self) -> None:
        self.workspace_panel.style().unpolish(self.workspace_panel)
        self.workspace_panel.style().polish(self.workspace_panel)
        self.workspace_panel.update()

    def _initializer_recovery_path(self) -> Path:
        """Return the small, durable recovery file used for unsaved edits."""
        configured_directory = os.environ.get("CELL_GENESIS_RECOVERY_DIR", "").strip()
        if configured_directory:
            return (
                Path(configured_directory).expanduser()
                / f"initializer_unsaved_{self._workspace_id}.json"
            )
        # A source checkout is often launched by a constrained parent process
        # that cannot create arbitrary folders directly below macOS
        # ``Application Support``. Keep source-run recovery beside the checkout;
        # the packaged launcher uses its normal user Application Support folder.
        project_root = Path(__file__).resolve().parents[2]
        if (
            os.environ.get("CELL_GENESIS_USE_TMP_NAPARI_DIRS") != "1"
            and not os.environ.get("CELL_GENESIS_APP_CONTENTS")
            and (project_root / "pyproject.toml").is_file()
        ):
            return (
                project_root
                / ".recovery"
                / f"initializer_unsaved_{self._workspace_id}.json"
            )
        app_data = QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.AppDataLocation
        )
        if app_data:
            base = Path(app_data)
        else:
            base = Path.home() / "Library" / "Application Support"
        # PyQt can return the generic Application Support directory when the
        # widget is constructed before app metadata is available. Never create
        # a bare ``Application Support/recovery`` folder.
        if base.name.casefold() in {"application support", "appdata"}:
            base = base / "Cell Genesis Studio"
        return base / "recovery" / f"initializer_unsaved_{self._workspace_id}.json"

    def _initializer_recovery_payload(self) -> dict[str, object] | None:
        """Create a compact snapshot without ever copying TIFF voxel data."""
        if not self.cells and self.volume is None:
            return None
        if self._gallery_result_source is not None:
            self._sequence_editable_cells_by_index[self.current_volume_index] = self.cells
            self._sequence_selected_cell_by_index[self.current_volume_index] = self.selected_index
        display = {
            "colormap": self.colormap_combo.currentText(),
            "shell_opacity": float(self.ellipsoid_opacity.value()),
            "shell_color": self._ellipsoid_shell_color_hex,
            "shells_visible": bool(self._ellipsoid_shells_visible()),
            "selected_shell_when_hidden": bool(
                self.selected_shell_when_hidden_button.isChecked()
            ),
            "centers_visible": bool(self._cell_centers_visible()),
            "center_size": int(self._center_point_size_value()),
        }
        return {
            "version": INITIALIZER_RECOVERY_VERSION,
            "source_path": (
                str(self.volume_source_path) if self.volume_source_path is not None else ""
            ),
            "volume_paths": [str(path) for path in self.volume_paths],
            "current_volume_index": int(self.current_volume_index),
            "frame": int(self.frame_spin.value()),
            "selected_index": int(self.selected_index),
            "voxels": [
                float(self.voxel_x.value()),
                float(self.voxel_y.value()),
                float(self.voxel_z.value()),
            ],
            "manual_voxel_axes": sorted(self._manual_voxel_axes),
            "voxel_scale_origin": str(self._voxel_scale_origin),
            "display": display,
            "last_world_click_position": (
                list(self._last_world_click_position)
                if self._last_world_click_position is not None
                else None
            ),
            "cells": [asdict(cell) for cell in self.cells],
            "gallery_result_source": (
                str(self._gallery_result_source)
                if self._gallery_result_source is not None
                else ""
            ),
            "gallery_result_sources": [str(path) for path in self._gallery_csv_sources],
            "gallery_source_fingerprints": self._gallery_source_fingerprints(),
            "sequence_cells_by_index": {
                str(index): [asdict(cell) for cell in frame_cells]
                for index, frame_cells in self._sequence_editable_cells_by_index.items()
            },
            "sequence_selected_by_index": {
                str(index): int(selected)
                for index, selected in self._sequence_selected_cell_by_index.items()
            },
            "gallery_deleted_source_rows": sorted(self._gallery_deleted_source_rows),
            "lineage_repair_messages": list(self._lineage_repair_messages),
            "manual_lineage_mode": self._manual_lineage_mode,
        }

    def _initializer_recovery_fingerprint(self) -> str:
        payload = self._initializer_recovery_payload()
        if payload is None:
            return ""
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def _has_unsaved_initializer_changes(self) -> bool:
        if not self._manual_cell_edits_pending:
            return False
        fingerprint = self._initializer_recovery_fingerprint()
        return bool(fingerprint and fingerprint != self._initializer_saved_fingerprint)

    def _mark_initializer_dirty(self, *, immediate: bool = False) -> None:
        """Record a real user cell edit without blocking the render path."""
        if self._recovery_restore_in_progress:
            return
        self._manual_cell_edits_pending = True
        self._initializer_dirty_pending = True
        if immediate:
            self._recovery_autosave_timer.stop()
            self._flush_initializer_recovery_draft(force=True)
            return
        self._recovery_autosave_timer.start(INITIALIZER_RECOVERY_DEBOUNCE_MS)

    def _mark_initializer_saved(self, *, clear_recovery_draft: bool = False) -> None:
        self._recovery_autosave_timer.stop()
        self._initializer_dirty_pending = False
        self._manual_cell_edits_pending = False
        self._initializer_saved_fingerprint = self._initializer_recovery_fingerprint()
        if clear_recovery_draft and not self._recovery_restore_in_progress:
            self._remove_initializer_recovery_draft()

    def _remove_initializer_recovery_draft(self) -> None:
        path = self._initializer_recovery_path()
        started = time.perf_counter()
        removed = path.is_file()
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            self._log_napari_error("remove_initializer_recovery_draft", exc)
            removed = False
        self._last_recovery_draft_fingerprint = ""
        print(
            f"[initializer-recovery] discard removed={int(removed)} "
            f"elapsed={time.perf_counter() - started:.4f}s",
            file=sys.stderr,
            flush=True,
        )

    def _flush_initializer_recovery_draft(self, *, force: bool = False) -> bool:
        """Atomically replace the draft only after a meaningful unsaved edit."""
        if self._recovery_restore_in_progress:
            return False
        if not force and not self._initializer_dirty_pending:
            return False
        if not self._has_unsaved_initializer_changes():
            self._initializer_dirty_pending = False
            return False
        payload = self._initializer_recovery_payload()
        if payload is None:
            return False
        fingerprint = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if not force and fingerprint == self._last_recovery_draft_fingerprint:
            return True
        payload["saved_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        path = self._initializer_recovery_path()
        save_file = QtCore.QSaveFile(str(path))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not save_file.open(QtCore.QIODevice.WriteOnly):
                raise OSError(save_file.errorString())
            if save_file.write(encoded) != len(encoded):
                raise OSError(save_file.errorString())
            if not save_file.commit():
                raise OSError(save_file.errorString())
        except (OSError, RuntimeError) as exc:
            try:
                save_file.cancelWriting()
            except (AttributeError, RuntimeError):
                pass
            if fingerprint != self._recovery_write_error_fingerprint:
                self._log_napari_error("write_initializer_recovery_draft", exc)
            self._recovery_write_error_fingerprint = fingerprint
            self._last_recovery_draft_fingerprint = fingerprint
            self._initializer_dirty_pending = False
            return False
        self._recovery_write_error_fingerprint = ""
        self._last_recovery_draft_fingerprint = fingerprint
        self._initializer_dirty_pending = False
        return True

    def _flush_initializer_recovery_when_inactive(self, state) -> None:
        inactive_states = {QtCore.Qt.ApplicationInactive}
        suspended = getattr(QtCore.Qt, "ApplicationSuspended", None)
        if suspended is not None:
            inactive_states.add(suspended)
        if state in inactive_states:
            self._flush_initializer_recovery_draft(force=True)

    @staticmethod
    def _manual_cell_from_recovery_row(row: object) -> ManualCell:
        if not isinstance(row, dict):
            raise ValueError("A saved cell record is invalid.")

        def number(key: str, default: float) -> float:
            try:
                return float(row.get(key, default))
            except (TypeError, ValueError):
                return float(default)

        def integer(key: str, default: int) -> int:
            try:
                return int(row.get(key, default))
            except (TypeError, ValueError):
                return int(default)

        category = str(row.get("category", "mature"))
        if category not in CATEGORY_LABELS:
            category = "mature"
        lineage_color_value = row.get("lineage_color_rgb")
        lineage_color: tuple[float, float, float] | None = None
        if isinstance(lineage_color_value, (list, tuple)) and len(lineage_color_value) == 3:
            try:
                candidate = tuple(float(value) for value in lineage_color_value)
                if all(math.isfinite(value) for value in candidate):
                    lineage_color = candidate
            except (TypeError, ValueError):
                lineage_color = None
        return ManualCell(
            name=str(row.get("name", "Recovered cell")),
            frame=integer("frame", 0),
            category=category,
            x=number("x", 0.0),
            y=number("y", 0.0),
            z=number("z", 0.0),
            a=max(1.0, number("a", 13.0)),
            b=max(1.0, number("b", 13.0)),
            c=max(1.0, number("c", 8.0)),
            theta_x=number("theta_x", 0.0),
            theta_y=number("theta_y", 0.0),
            theta_z=number("theta_z", 0.0),
            pair_id=str(row.get("pair_id", "")),
            pair_role=str(row.get("pair_role", "")),
            finalized=bool(row.get("finalized", False)),
            notes=str(row.get("notes", "")),
            order=integer("order", 0),
            source_csv_row=integer("source_csv_row", -1),
            source_template_csv_row=integer("source_template_csv_row", -1),
            source_node_id=str(row.get("source_node_id", "")),
            source_parent_id=str(row.get("source_parent_id", "")),
            lineage_root_id=str(row.get("lineage_root_id", "")),
            lineage_color_rgb=lineage_color,
            lineage_age=integer("lineage_age", 0),
            lineage_cell_type=str(row.get("lineage_cell_type", "")),
            manual_lineage_linked=bool(row.get("manual_lineage_linked", False)),
        )

    def _offer_initializer_recovery(self) -> None:
        if (
            self._recovery_prompt_visible
            or self._recovery_prompt_handled
            or not self.isVisible()
        ):
            return
        path = self._initializer_recovery_path()
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or int(payload.get("version", -1)) != INITIALIZER_RECOVERY_VERSION
                or not isinstance(payload.get("cells"), list)
            ):
                raise ValueError("The recovery file has no readable cell data.")
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self._log_napari_error("read_initializer_recovery_draft", exc)
            return

        self._recovery_prompt_visible = True
        self._recovery_prompt_handled = True
        try:
            saved_at = str(payload.get("saved_at", "an earlier editing session"))
            dialog = QtWidgets.QMessageBox(self)
            dialog.setIcon(QtWidgets.QMessageBox.Question)
            dialog.setWindowTitle("Recover unsaved Initializer work")
            dialog.setText("An unsaved Initializer recovery copy was found.")
            dialog.setInformativeText(
                f"Saved {saved_at}. It contains {len(payload['cells'])} editable cell(s), "
                "their 3D geometry, calibration, and TIFF location."
            )
            restore_button = dialog.addButton("Restore work", QtWidgets.QMessageBox.AcceptRole)
            discard_button = dialog.addButton("Discard recovery copy", QtWidgets.QMessageBox.DestructiveRole)
            dialog.addButton("Not now", QtWidgets.QMessageBox.RejectRole)
            dialog.exec_()
            if dialog.clickedButton() is restore_button:
                self._restore_initializer_recovery(payload)
            elif dialog.clickedButton() is discard_button:
                self._remove_initializer_recovery_draft()
        finally:
            self._recovery_prompt_visible = False

    def show_recovery_drafts(self) -> None:
        folder = self._initializer_recovery_path().parent
        files = sorted(folder.glob("initializer_unsaved_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        if not files:
            QtWidgets.QMessageBox.information(self, "Recovery drafts", "No recovery drafts are available.")
            return
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Recovery drafts")
        dialog.resize(620, 360)
        layout = QtWidgets.QVBoxLayout(dialog)
        listing = QtWidgets.QListWidget(dialog)
        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                source = Path(str(payload.get("source_path", ""))).stem or "Untitled dataset"
                frame = payload.get("frame_index", payload.get("frame", "?"))
                saved = str(payload.get("saved_at", ""))[:19].replace("T", " ")
                item = QtWidgets.QListWidgetItem(f"{source}  |  frame {frame}  |  {saved}")
                item.setData(QtCore.Qt.UserRole, str(path))
                listing.addItem(item)
            except Exception:
                continue
        layout.addWidget(listing, 1)
        buttons = QtWidgets.QDialogButtonBox()
        load = buttons.addButton("Load selected", QtWidgets.QDialogButtonBox.AcceptRole)
        discard = buttons.addButton("Discard selected", QtWidgets.QDialogButtonBox.DestructiveRole)
        buttons.addButton(QtWidgets.QDialogButtonBox.Close)
        layout.addWidget(buttons)
        def selected_path() -> Path | None:
            item = listing.currentItem()
            return Path(item.data(QtCore.Qt.UserRole)) if item is not None else None
        def load_selected() -> None:
            path = selected_path()
            if path is None:
                return
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                self._restore_initializer_recovery(payload)
                dialog.accept()
            except Exception as exc:
                QtWidgets.QMessageBox.warning(dialog, "Recovery failed", str(exc))
        def discard_selected() -> None:
            path = selected_path()
            if path is None:
                return
            path.unlink(missing_ok=True)
            listing.takeItem(listing.currentRow())
        load.clicked.connect(load_selected)
        discard.clicked.connect(discard_selected)
        buttons.rejected.connect(dialog.reject)
        dialog.exec_()

    def _restore_initializer_recovery(self, payload: dict[str, object]) -> None:
        """Restore geometry first, and reload the former TIFF sequence when available."""
        self._recovery_restore_in_progress = True
        unavailable_source = False
        try:
            rows = payload.get("cells")
            if not isinstance(rows, list):
                raise ValueError("The recovery copy does not contain cells.")
            restored_cells = [self._manual_cell_from_recovery_row(row) for row in rows]
            saved_paths = payload.get("volume_paths", [])
            paths = (
                [Path(str(value)).expanduser() for value in saved_paths]
                if isinstance(saved_paths, list)
                else []
            )
            available_paths = [path for path in paths if is_tiff_input_file(path)]
            source_text = str(payload.get("source_path", "")).strip()
            source_path = Path(source_text).expanduser() if source_text else None
            if paths and len(available_paths) == len(paths):
                self.load_tiff_paths(available_paths, source_path=source_path)
                current_index = int(payload.get("current_volume_index", 0))
                if len(available_paths) > 1:
                    self.set_sequence_index(
                        max(0, min(len(available_paths) - 1, current_index))
                    )
            else:
                unavailable_source = True

            gallery_source_text = str(payload.get("gallery_result_source", "")).strip()
            gallery_source = (
                Path(gallery_source_text).expanduser().resolve(strict=False)
                if gallery_source_text
                else None
            )
            recovered_sequence = payload.get("sequence_cells_by_index", {})
            recovered_selection = payload.get("sequence_selected_by_index", {})
            if (
                gallery_source is not None
                and gallery_source.is_file()
                and self.volume_paths
            ):
                saved_sources = payload.get("gallery_result_sources", [])
                self.load_gallery_result_cells_csv(
                    [Path(str(path)) for path in saved_sources] if saved_sources else gallery_source
                )
                saved_fingerprints = payload.get("gallery_source_fingerprints")
                self._gallery_source_restore_conflict = bool(
                    saved_fingerprints and saved_fingerprints != self._gallery_source_fingerprints()
                )
                if isinstance(recovered_sequence, dict):
                    for raw_index, frame_rows in recovered_sequence.items():
                        if not isinstance(frame_rows, list):
                            continue
                        try:
                            frame_index = int(raw_index)
                        except (TypeError, ValueError):
                            continue
                        self._sequence_editable_cells_by_index[frame_index] = [
                            self._manual_cell_from_recovery_row(row) for row in frame_rows
                        ]
                if isinstance(recovered_selection, dict):
                    self._sequence_selected_cell_by_index = {
                        int(raw_index): int(selected)
                        for raw_index, selected in recovered_selection.items()
                        if str(raw_index).lstrip("-").isdigit()
                    }
                recovered_deleted = payload.get("gallery_deleted_source_rows", [])
                if isinstance(recovered_deleted, list):
                    self._gallery_deleted_source_rows = {
                        int(value)
                        for value in recovered_deleted
                        if str(value).lstrip("-").isdigit()
                    }
                recovered_messages = payload.get("lineage_repair_messages", [])
                if isinstance(recovered_messages, list):
                    self._lineage_repair_messages = [str(value) for value in recovered_messages]
                if payload.get("manual_lineage_mode") or any(cell.manual_lineage_linked for cells in self._sequence_editable_cells_by_index.values() for cell in cells):
                    self._manual_lineage_mode = self._gallery_lineage_editable = True
                    self._lineage_columns_need_save = True
                self._recalculate_gallery_divisions()
                self._assign_gallery_lineage_ages()
                self._gallery_ring_cache_by_index.clear()
                self._load_sequence_editable_cells(self.current_volume_index)
                self._refresh_lineage_repair_ui()

            voxels = payload.get("voxels", [])
            if isinstance(voxels, list) and len(voxels) == 3:
                for spin, value in zip(
                    (self.voxel_x, self.voxel_y, self.voxel_z), voxels
                ):
                    spin.blockSignals(True)
                    try:
                        spin.setValue(float(value))
                    finally:
                        spin.blockSignals(False)
            axes = payload.get("manual_voxel_axes", [])
            self._manual_voxel_axes = {
                str(axis) for axis in axes if str(axis) in {"x", "y", "z"}
            }
            self._voxel_scale_origin = str(
                payload.get("voxel_scale_origin", "recovered")
            )

            display = payload.get("display", {})
            if isinstance(display, dict):
                colormap = str(display.get("colormap", self.colormap_combo.currentText()))
                if colormap in COLORMAP_OPTIONS:
                    self.colormap_combo.setCurrentText(colormap)
                self.ellipsoid_opacity.setValue(
                    float(display.get("shell_opacity", self.ellipsoid_opacity.value()))
                )
                recovered_shell_color = display.get("shell_color")
                if recovered_shell_color is None:
                    self._ellipsoid_shell_color_hex = None
                else:
                    recovered_color = QtGui.QColor(str(recovered_shell_color))
                    self._ellipsoid_shell_color_hex = (
                        recovered_color.name(QtGui.QColor.HexRgb).upper()
                        if recovered_color.isValid()
                        else None
                    )
                self._refresh_ellipsoid_shell_color_buttons()
                self._sync_compact_display_toggle(
                    self.ellipsoid_visibility_button,
                    bool(display.get("shells_visible", True)),
                    "shell display",
                )
                self.selected_shell_when_hidden_button.setChecked(
                    bool(display.get("selected_shell_when_hidden", True))
                )
                self._sync_compact_display_toggle(
                    self.center_visibility_button,
                    bool(display.get("centers_visible", True)),
                    "center display",
                )
                self.center_point_size.setValue(
                    int(display.get("center_size", self._center_point_size_value()))
                )

            if self._gallery_result_source is None:
                self.cells = restored_cells
            self._cell_counter = (
                len([cell for cell in self.cells if cell.category != "split"]) + 1
            )
            self._pair_counter = max(
                1,
                len([cell for cell in self.cells if cell.category == "split"]) // 2 + 1,
            )
            self.frame_spin.setValue(int(payload.get("frame", self.frame_spin.value())))
            last_click = payload.get("last_world_click_position")
            if isinstance(last_click, list) and len(last_click) == 3:
                self._last_world_click_position = tuple(float(value) for value in last_click)
            self._mark_background_rings_dirty()
            selected_index = int(payload.get("selected_index", 0))
            restore_selection = (
                max(0, min(len(self.cells) - 1, selected_index))
                if self.cells
                else -1
            )
            self._reload_list(select=restore_selection)
            self.toggle_ellipsoid_shells()
            self.toggle_cell_centers()
        finally:
            self._recovery_restore_in_progress = False

        self._mark_initializer_dirty()
        if unavailable_source:
            QtWidgets.QMessageBox.warning(
                self,
                "TIFF source unavailable",
                "The editable cells were recovered, but their former TIFF files are currently unavailable. "
                "Reconnect the data location, then open the TIFF sequence before continuing review.",
            )

    def prepare_for_application_close(self) -> bool:
        """Give normal close paths a save choice while preserving a crash draft."""
        if self._close_approved:
            return True
        self._flush_initializer_recovery_draft(force=True)
        if not self._has_unsaved_initializer_changes():
            self._close_approved = True
            return True

        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Warning)
        dialog.setWindowTitle("Unsaved Initializer edits")
        dialog.setText("This Initializer frame has unsaved 3D cell edits.")
        dialog.setInformativeText(
            "Save the complete Initial CSV before closing, or keep the automatic recovery copy for the next launch."
        )
        save_button = dialog.addButton("Save Initial CSV and Quit", QtWidgets.QMessageBox.AcceptRole)
        keep_button = dialog.addButton("Quit and Keep Recovery Copy", QtWidgets.QMessageBox.DestructiveRole)
        dialog.addButton("Keep Editing", QtWidgets.QMessageBox.RejectRole)
        dialog.exec_()
        clicked = dialog.clickedButton()
        if clicked is save_button:
            try:
                self.save_csv()
            except OSError as exc:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Initial CSV was not saved",
                    f"The application will stay open so your recovery copy remains safe.\n\n{exc}",
                )
                return False
            if self._has_unsaved_initializer_changes():
                return False
            self._close_approved = True
            return True
        if clicked is keep_button:
            self._flush_initializer_recovery_draft(force=True)
            self._close_approved = True
            return True
        return False

    def _ask_pending_auto_result_action(
        self,
        pending: PendingAutoResult,
        action: str,
    ) -> str:
        size_text = human_size(directory_size(pending.path))
        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Question)
        dialog.setWindowTitle("Keep this algorithm result?")
        dialog.setText(
            f"Frame {pending.frame} has a generated {pending.output_type.replace('_', ' ')} result."
        )
        dialog.setInformativeText(
            f"You are {action}. Save this {size_text} result to managed output, "
            "or delete its temporary files now?\n\n"
            f"Dataset: {pending.dataset}\n"
            f"YAML: {pending.config_name}"
        )
        keep_button = dialog.addButton("Keep Result", QtWidgets.QMessageBox.AcceptRole)
        delete_button = dialog.addButton(
            "Delete Temporary Files", QtWidgets.QMessageBox.DestructiveRole
        )
        cancel_button = dialog.addButton("Cancel", QtWidgets.QMessageBox.RejectRole)
        dialog.setDefaultButton(keep_button)
        dialog.exec_()
        clicked = dialog.clickedButton()
        if clicked is keep_button:
            return "keep"
        if clicked is delete_button:
            return "delete"
        return "cancel"

    def _resolve_pending_auto_result(self, action: str) -> bool:
        pending = self._pending_auto_result
        if pending is None:
            return True
        decision = self._ask_pending_auto_result_action(pending, action)
        if decision == "cancel":
            return False
        if decision == "keep":
            try:
                destination = persist_result(pending, self.settings)
            except OSError as exc:
                QtWidgets.QMessageBox.critical(
                    self,
                    "Result was not saved",
                    "The temporary result is still available. Choose another save folder "
                    f"or try again.\n\n{exc}",
                )
                return False
            self._append_auto_log(f"Saved algorithm result: {destination}")
        elif decision == "delete":
            try:
                discard_result(pending)
            except OSError as exc:
                QtWidgets.QMessageBox.critical(
                    self,
                    "Result was not deleted",
                    f"The temporary result remains available:\n{pending.path}\n\n{exc}",
                )
                return False
            self._append_auto_log(f"Deleted temporary algorithm result: {pending.path}")
        self._pending_auto_result = None
        self._auto_detect_csv = None
        self._fine_topology_output_dir = None
        self._fine_topology_mask_path = None
        return True

    def _discard_active_auto_result(self) -> None:
        pending = self._active_auto_result
        self._active_auto_result = None
        if pending is None:
            return
        try:
            discard_result(pending)
        except OSError:
            pass

    def _register_pending_auto_result(self) -> None:
        pending = self._active_auto_result
        if pending is None:
            return
        if self._fine_topology_mask_path is not None:
            pending.output_type = "fine_shape"
        else:
            pending.output_type = "cell_lumen"
        self._active_auto_result = None
        self._pending_auto_result = pending
        self._append_auto_log(
            f"Temporary result ready: {pending.display_name} ({human_size(directory_size(pending.path))})."
        )

    def _confirm_workspace_replacement(
        self, *, replacement_name: str = "Opening another TIFF"
    ) -> bool:
        """Do not silently erase editable cells when a different TIFF is opened."""
        if not self._resolve_pending_auto_result(replacement_name.lower()):
            return False
        if self._recovery_restore_in_progress or not self._has_unsaved_initializer_changes():
            return True
        self._flush_initializer_recovery_draft(force=True)
        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Warning)
        dialog.setWindowTitle("Unsaved Initializer edits")
        dialog.setText(f"{replacement_name} will replace the current editable cells.")
        dialog.setInformativeText(
            "Save the complete Initial CSV first, or keep the automatic recovery copy before opening the new data."
        )
        save_button = dialog.addButton("Save Initial CSV and Open", QtWidgets.QMessageBox.AcceptRole)
        keep_button = dialog.addButton("Open and Keep Recovery Copy", QtWidgets.QMessageBox.DestructiveRole)
        dialog.addButton("Cancel", QtWidgets.QMessageBox.RejectRole)
        dialog.exec_()
        clicked = dialog.clickedButton()
        if clicked is save_button:
            try:
                self.save_csv()
            except OSError as exc:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Initial CSV was not saved",
                    f"The current workspace remains open.\n\n{exc}",
                )
                return False
            return not self._has_unsaved_initializer_changes()
        return clicked is keep_button

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if not self._resolve_pending_auto_result("closing the workspace"):
            event.ignore()
            return
        if not self._close_approved and not self.prepare_for_application_close():
            event.ignore()
            return
        self._flush_initializer_recovery_draft(force=True)
        if self._synced_review_window is not None:
            self._synced_review_window.close()
        self._remove_initializer_overlay_glass()
        self._remove_native_glass_controls()
        self._recovery_autosave_timer.stop()
        if self._recovery_application is not None:
            try:
                self._recovery_application.aboutToQuit.disconnect(
                    self._flush_initializer_recovery_draft
                )
            except (RuntimeError, TypeError):
                pass
            state_signal = getattr(self._recovery_application, "applicationStateChanged", None)
            if state_signal is not None:
                try:
                    state_signal.disconnect(self._flush_initializer_recovery_when_inactive)
                except (RuntimeError, TypeError):
                    pass
            self._recovery_application = None
        self._auto_detect_after_sequence_restore = False
        self._sequence_load_generation += 1
        self._sequence_preview_session += 1
        self._requested_sequence_index = None
        self._pending_sequence_loads.clear()
        self._pending_sequence_preview_loads.clear()
        self._sequence_frame_request_timer.stop()
        self._sequence_thread_pool.clear()
        self._sequence_preview_thread_pool.clear()
        self._stop_sequence_playback(restore_full=False)
        self._terminate_auto_detection()
        if self._napari_rotation_canvas is not None:
            try:
                self._napari_rotation_canvas.removeEventFilter(self)
            except (RuntimeError, TypeError):
                pass
            self._napari_rotation_canvas = None
            self._napari_rotation_canvas_bound = False
        app = QtWidgets.QApplication.instance()
        if app is not None and self._drop_event_filter_installed:
            app.removeEventFilter(self)
            self._drop_event_filter_installed = False
        super().closeEvent(event)

    def _terminate_auto_detection(self) -> None:
        process = self.auto_process
        if process is None:
            self._discard_active_auto_result()
            return
        self.auto_process = None
        for signal_slot in (
            (process.readyReadStandardOutput, self._read_auto_detect_output),
            (process.finished, self._auto_process_finished),
            (process.finished, self._fine_topology_process_finished),
        ):
            try:
                signal_slot[0].disconnect(signal_slot[1])
            except (RuntimeError, TypeError):
                pass
        if process.state() != QtCore.QProcess.NotRunning:
            # Never wait on a child process from the GUI thread. A large TIFF
            # backend may take seconds to release memory after SIGTERM, and the
            # old blocking waits made Dock Quit and every window look frozen.
            process.finished.connect(
                lambda _code, _status, p=process: self._finish_cancelled_auto_process(p)
            )
            process.terminate()
            QtCore.QTimer.singleShot(
                1500,
                lambda p=process: self._kill_cancelled_auto_process(p),
            )
        else:
            process.deleteLater()
            self._discard_active_auto_result()
        self._set_auto_detect_running(False)
        self._hide_busy_dialog()

    def _kill_cancelled_auto_process(self, process: QtCore.QProcess) -> None:
        try:
            if process.state() != QtCore.QProcess.NotRunning:
                process.kill()
        except RuntimeError:
            pass

    def _finish_cancelled_auto_process(self, process: QtCore.QProcess) -> None:
        try:
            process.deleteLater()
        except RuntimeError:
            pass
        self._discard_active_auto_result()

    @QtCore.pyqtSlot()
    def _cancel_auto_detection_by_user(self) -> None:
        if self.auto_process is None:
            return
        if self._busy_cancel_button is not None:
            self._busy_cancel_button.setEnabled(False)
            self._busy_cancel_button.setText("Stopping…")
        if self._busy_status_label is not None:
            self._busy_status_label.setText(
                "Stopping auto detection and releasing temporary data…"
            )
        self._append_auto_log("Cancellation requested by user.")
        self._terminate_auto_detection()

    @property
    def selected_cell(self) -> ManualCell | None:
        if 0 <= self.selected_index < len(self.cells):
            return self.cells[self.selected_index]
        return None

    def _recent_tiff_entries(self) -> list[dict[str, object]]:
        raw = str(self.settings.value(RECENT_TIFF_SETTINGS_KEY, "") or "").strip()
        try:
            values = json.loads(raw) if raw else []
        except (TypeError, ValueError):
            values = []
        entries: list[dict[str, object]] = []
        seen: set[str] = set()
        for value in values if isinstance(values, list) else []:
            if not isinstance(value, dict):
                continue
            path_text = str(value.get("path", "")).strip()
            if not path_text:
                continue
            resolved = str(Path(path_text).expanduser().resolve(strict=False))
            if resolved in seen:
                continue
            seen.add(resolved)
            entries.append(
                {
                    "path": resolved,
                    "kind": "folder" if value.get("kind") == "folder" else "file",
                    "index": max(0, int(value.get("index", 0) or 0)),
                    "frame": int(value.get("frame", 0) or 0),
                    "count": max(1, int(value.get("count", 1) or 1)),
                }
            )
        return entries[:RECENT_TIFF_LIMIT]

    def set_recent_tiff_expanded(
        self,
        expanded: bool,
        *,
        persist: bool = True,
    ) -> None:
        """Show recent paths only when user asks for them."""

        expanded = bool(expanded)
        if hasattr(self, "recent_tiff_details"):
            self.recent_tiff_details.setVisible(expanded)
        if hasattr(self, "recent_tiff_expand_button"):
            button = self.recent_tiff_expand_button
            button.blockSignals(True)
            button.setChecked(expanded)
            button.setArrowType(
                QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow
            )
            button.setToolTip(
                "Hide recent TIFF history" if expanded else "Show recent TIFF history"
            )
            button.blockSignals(False)
        if persist:
            self.settings.setValue("initializer/recent_tiff_expanded", expanded)
            self.settings.sync()

    def _store_recent_tiff_entries(self, entries: list[dict[str, object]]) -> None:
        self.settings.setValue(
            RECENT_TIFF_SETTINGS_KEY,
            json.dumps(entries[:RECENT_TIFF_LIMIT], ensure_ascii=False),
        )
        self.settings.sync()
        self._recent_tiff_panel_signature = None

    def _remember_recent_tiff_source(self) -> None:
        if self.volume_source_path is None or not self.volume_paths:
            return
        source = self.volume_source_path.expanduser().resolve(strict=False)
        source_text = str(source)
        entry: dict[str, object] = {
            "path": source_text,
            "kind": "folder" if source.is_dir() or len(self.volume_paths) > 1 else "file",
            "index": int(self.current_volume_index),
            "frame": int(self.frame_spin.value()),
            "count": len(self.volume_paths),
        }
        entries = [
            existing
            for existing in self._recent_tiff_entries()
            if str(existing.get("path", "")) != source_text
        ]
        self._store_recent_tiff_entries([entry, *entries])

    def _save_current_recent_tiff_position(self) -> None:
        if self._opening_recent_tiff:
            return
        self._remember_recent_tiff_source()

    def _remembered_sequence_index_for_source(
        self,
        source: Path,
        count: int,
    ) -> int:
        """Return saved dataset frame, with first frame as safe new-dataset default."""

        if count <= 0:
            return 0
        source_text = str(Path(source).expanduser().resolve(strict=False))
        for entry in self._recent_tiff_entries():
            if str(entry.get("path", "")) != source_text:
                continue
            try:
                saved_index = int(entry.get("index", 0) or 0)
            except (TypeError, ValueError):
                saved_index = 0
            return min(max(0, saved_index), count - 1)
        return 0

    def _schedule_recent_tiff_position_save(self) -> None:
        if self.volume_source_path is not None and not self._opening_recent_tiff:
            self._recent_tiff_position_timer.start()

    def _refresh_recent_tiff_panel(self) -> None:
        if not hasattr(self, "recent_tiff_list_layout"):
            return
        if self.volume is not None:
            return
        entries = self._recent_tiff_entries()
        signature = tuple(
            (
                str(entry["path"]),
                Path(str(entry["path"])).exists(),
                int(entry["index"]),
            )
            for entry in entries
        )
        if signature == self._recent_tiff_panel_signature:
            return
        self._recent_tiff_panel_signature = signature
        while self.recent_tiff_list_layout.count():
            item = self.recent_tiff_list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                self._unprepare_native_glass_control(widget)
                widget.deleteLater()
        if not entries:
            empty = QtWidgets.QLabel("No recent TIFF yet")
            empty.setObjectName("RecentTiffHint")
            empty.setAlignment(QtCore.Qt.AlignCenter)
            empty.setMinimumHeight(60)
            self.recent_tiff_list_layout.addWidget(empty)
            return
        for entry in entries:
            path = Path(str(entry["path"]))
            available = path.exists()
            count = int(entry["count"])
            frame = int(entry["frame"])
            source_type = "TIFF sequence" if count > 1 or entry["kind"] == "folder" else "TIFF frame"
            state = "" if available else "  ·  Path unavailable"
            button = QtWidgets.QPushButton(
                f"{path.name or str(path)}   ·   {source_type}   ·   last frame {frame}{state}\n{path}"
            )
            button.setObjectName("RecentTiffButton")
            button.setMinimumHeight(62)
            button.setToolTip(str(path))
            button.setEnabled(available)
            button.clicked.connect(
                lambda _checked=False, saved=dict(entry): self._open_recent_tiff(saved)
            )
            self._prepare_native_glass_control(button)
            self.recent_tiff_list_layout.addWidget(button)
            QtCore.QTimer.singleShot(
                0,
                lambda target=button: self._install_native_glass_control(target),
            )

    def _open_recent_tiff(self, entry: dict[str, object]) -> None:
        path = Path(str(entry.get("path", ""))).expanduser()
        if not path.exists():
            self._recent_tiff_panel_signature = None
            self._refresh_recent_tiff_panel()
            return
        self._opening_recent_tiff = True
        try:
            loaded = (
                self.load_tiff_folder(path)
                if entry.get("kind") == "folder" or path.is_dir()
                else self.load_tif(path)
            )
            if loaded and self.volume_paths:
                target = min(
                    max(0, int(entry.get("index", 0) or 0)),
                    len(self.volume_paths) - 1,
                )
                self.set_sequence_index(target)
        except Exception as exc:
            self._show_tiff_load_error(path, exc)
            return
        finally:
            self._opening_recent_tiff = False
        if loaded:
            self._remember_recent_tiff_source()

    def choose_tif(self) -> None:
        path = choose_open_file(
            self,
            "Open frame tif",
            "initializer_tiff",
            self.volume_source_path,
            "TIFF files (*.tif *.tiff);;All files (*)",
        )
        if not path:
            return
        self._load_tiff_with_error_dialog(Path(path))

    def choose_tiff_folder(self) -> None:
        start = str(self.volume_source_path or Path.home())
        path = choose_directory(
            self,
            "Open TIFF frame folder",
            "initializer_tiff_folder",
            start,
        )
        if not path:
            return
        try:
            self.load_tiff_folder(Path(path))
        except Exception as exc:
            self._show_tiff_load_error(Path(path), exc)

    def _load_tiff_with_error_dialog(self, path: Path) -> bool:
        try:
            if path.is_dir():
                self.load_tiff_folder(path)
            else:
                self.load_tif(path)
            return True
        except Exception as exc:
            self._show_tiff_load_error(path, exc)
            return False

    def _show_tiff_load_error(self, path: Path, exc: Exception) -> None:
        self._log_napari_error("load_tiff_input", exc)
        QtWidgets.QMessageBox.critical(
            self,
            "TIFF load failed",
            f"Cannot load TIFF input:\n{path}\n\n{exc}",
        )

    def _install_drop_event_filter(self) -> None:
        if self._drop_event_filter_installed:
            return
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
            self._drop_event_filter_installed = True

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        review = getattr(self, "_synced_review_window", None)
        if review is not None and isinstance(watched, QtWidgets.QWidget) and watched.window() is review:
            # The separate review workspace owns its camera/selection keys.
            # Never edit cells or toggle the hidden editor's fullscreen state.
            return super().eventFilter(watched, event)
        screen_change_types = {
            event_type
            for event_type in (
                getattr(QtCore.QEvent, "ScreenChangeInternal", None),
                getattr(QtCore.QEvent, "DevicePixelRatioChange", None),
            )
            if event_type is not None
        }
        if event.type() in screen_change_types and self._belongs_to_initializer(watched):
            self._schedule_display_refresh()
        if self._handle_diagnostic_canvas_event(watched, event):
            return True
        if self._prepare_napari_wheel_zoom(watched, event):
            return True
        if self._handle_rotation_canvas_event(watched, event):
            return True
        if (
            event.type() == QtCore.QEvent.ShortcutOverride
            and (self._is_new_cell_shortcut(event) or (
                event.key() in (QtCore.Qt.Key_S, QtCore.Qt.Key_Z)
                and event.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
                and (event.key() == QtCore.Qt.Key_S or not isinstance(QtWidgets.QApplication.focusWidget(),
                    (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)))
            ))
            and self.isVisible()
            and self._belongs_to_initializer(watched)
            and QtWidgets.QApplication.activeModalWidget() is None
        ):
            # QAction shortcuts are resolved before KeyPress. Accept the
            # override without editing; the following KeyPress creates exactly
            # one cell, even if Napari rebuilds its clipboard menu action.
            event.accept()
            return True
        if event.type() == QtCore.QEvent.KeyPress:
            key = event.key()
            ctrl_like = event.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
            if key == QtCore.Qt.Key_Escape and self._workspace_fullscreen:
                self.set_workspace_fullscreen(False)
                return True
            if key == QtCore.Qt.Key_F11:
                self.toggle_workspace_fullscreen()
                return True
            if key == QtCore.Qt.Key_B and ctrl_like and not self._workspace_fullscreen:
                self.toggle_control_panel()
                return True
        if (
            event.type() == QtCore.QEvent.KeyPress
            and self.isVisible()
            and self._belongs_to_initializer(watched)
            and QtWidgets.QApplication.activeModalWidget() is None
            and self._handle_edit_key(event)
        ):
            event.accept()
            return True
        if event.type() in (QtCore.QEvent.DragEnter, QtCore.QEvent.DragMove, QtCore.QEvent.Drop):
            if not self._accepts_global_drop_for(watched):
                return super().eventFilter(watched, event)
        if event.type() in (QtCore.QEvent.DragEnter, QtCore.QEvent.DragMove):
            if self._tiff_inputs_from_mime(event.mimeData()):
                event.acceptProposedAction()
                return True
        if event.type() == QtCore.QEvent.Drop:
            if self._tiff_inputs_from_mime(event.mimeData()):
                event.acceptProposedAction()
                self._load_tiff_mime_with_error_dialog(event.mimeData())
                return True
        return super().eventFilter(watched, event)

    def _handle_diagnostic_canvas_event(
        self,
        watched: QtCore.QObject,
        event: QtCore.QEvent,
    ) -> bool:
        """Shift click picks cells, right click opens the label menu.

        Only while diagnostic mode is on, so ordinary viewing and editing keep
        every gesture they had. Shift is the modifier because plain drag is
        already the camera and this must not fight it.
        """

        if not self.diagnostic_mode_enabled():
            return False
        if watched is not getattr(self, "_napari_rotation_canvas", None):
            return False
        kind = event.type()
        if kind not in (
            QtCore.QEvent.MouseButtonPress,
            QtCore.QEvent.ContextMenu,
        ):
            return False
        if kind == QtCore.QEvent.ContextMenu:
            self._diagnostic_context_menu(event.globalPos())
            return True
        if event.button() == QtCore.Qt.RightButton:
            self._diagnostic_context_menu(event.globalPos())
            return True
        if event.button() != QtCore.Qt.LeftButton:
            return False
        # Qt's own modifier state, not Napari's. The live workspace drives the
        # canvas through this filter, and a Napari callback registered for the
        # headless path never ran here at all, which is why shift clicking
        # produced no selection and no log line either.
        if not (event.modifiers() & QtCore.Qt.ShiftModifier):
            return False
        # Consume only a press that actually lands on a cell. A shift drag on
        # empty space has to reach Napari, where it pans without rotating,
        # which is the only way to move around a frame while diagnosing.
        # Swallowing every shift press made panning impossible.
        return self._diagnostic_pick_at_cursor()

    def _diagnostic_pick_at_cursor(self) -> bool:
        """Toggle the cell under the pointer. False when nothing was hit."""

        index, reason = self._diagnostic_cell_under_cursor()
        # Always traced. Two earlier attempts at this feature failed silently
        # and left nothing in any log to tell a missed click from a dead path.
        print(
            f"[diagnostic-pick] index={index} reason={reason} "
            f"cells={len(self.cells)}",
            file=sys.stderr,
            flush=True,
        )
        if index is None:
            # No message here. A miss is now the start of a pan, and telling
            # the user there was no cell under the pointer every time they
            # move the view would be wrong feedback for what they just did.
            return False
        selected = self.toggle_diagnostic_cell(index)
        count = len(self.diagnostic_selection())
        self._show_rotation_mode_feedback(
            f"{'Selected' if selected else 'Removed'} {self.cells[index].name}"
            f"   ·   {count} cell{'s' if count != 1 else ''} selected",
            2200,
        )
        return True

    def _diagnostic_cell_under_cursor(self) -> tuple[int | None, str]:
        """Resolve the pointer to a cell, reporting why when it cannot.

        Returns the reason as well as the index so a miss is never silent.
        Silence is exactly what made the first two attempts at this feature
        impossible to tell apart from a hang.
        """

        viewer = self.napari_viewer
        if viewer is None:
            return None, "no viewer"
        if not self.cells:
            return None, "no cells detected yet"
        position = getattr(getattr(viewer, "cursor", None), "position", None)
        if position is None:
            return None, "napari reported no cursor position"
        try:
            world = np.asarray(position, dtype=np.float64).reshape(-1)[-3:]
        except (TypeError, ValueError):
            return None, "cursor position was unreadable"
        if world.shape != (3,) or not np.all(np.isfinite(world)):
            return None, "cursor position was not finite"

        scale = np.asarray(self._layer_scale(), dtype=np.float64)
        scale[scale == 0.0] = 1.0
        centers_zyx = np.asarray(
            [(cell.z, cell.y, cell.x) for cell in self.cells], dtype=np.float64
        )
        centers_world = centers_zyx * scale[None, :]

        direction = getattr(getattr(viewer, "camera", None), "view_direction", None)
        offsets_world = centers_world - world[None, :]
        ndisplay = int(getattr(getattr(viewer, "dims", None), "ndisplay", 3) or 3)
        if direction is not None and ndisplay == 3:
            ray = np.asarray(direction, dtype=np.float64).reshape(-1)[-3:]
            norm = float(np.linalg.norm(ray))
            if norm > 0.0 and np.all(np.isfinite(ray)):
                ray = ray / norm
                # In 3D the cursor sits somewhere along the view ray, not on
                # the cell, so compare against the ray rather than the point.
                along = offsets_world @ ray
                offsets_world = offsets_world - along[:, None] * ray[None, :]

        # Back to voxels, then scored against each cell's own semi axes so the
        # tolerance means the same thing whatever the dataset spacing is.
        offsets_voxel = offsets_world / scale[None, :]
        offsets_xyz = offsets_voxel[:, ::-1]
        radii = np.abs(
            np.asarray(
                [(cell.a, cell.b, cell.c) for cell in self.cells], dtype=np.float64
            )
        )
        radii[radii < 1e-3] = 1e-3
        normalized = np.linalg.norm(offsets_xyz / radii, axis=1)
        nearest = int(np.argmin(normalized))
        score = float(normalized[nearest])
        if score > 2.4:
            return None, f"nearest {self.cells[nearest].name} was {score:.1f} radii away"
        return nearest, f"{score:.2f} radii"

    def _belongs_to_initializer(self, watched: QtCore.QObject) -> bool:
        current: QtCore.QObject | None = watched
        while current is not None:
            if current is self:
                return True
            current = current.parent()
        return watched is self.window()

    def _trace_refresh(self, message: str) -> None:
        if self._canvas_probe_enabled() or self._canvas_diagnostics_enabled():
            print(f"[refresh-trace] {message}", file=sys.stderr, flush=True)

    def _schedule_display_refresh(self) -> None:
        """Coalesce macOS display scale changes into one canvas repair."""

        if self._display_refresh_pending:
            self._trace_refresh("schedule skipped, one is already pending")
            return
        self._trace_refresh("schedule accepted, arming 0ms and 80ms")
        self._display_refresh_pending = True
        QtCore.QTimer.singleShot(0, self._refresh_after_display_change)
        # Cocoa/Vispy can publish their final backing scale and FBO one or two
        # frames later.  These are update requests only, not layer reloads.
        QtCore.QTimer.singleShot(80, self._refresh_after_display_change)

    def _refresh_after_display_change(self) -> None:
        self._display_refresh_pending = False
        if not self.isVisible():
            self._trace_refresh("refresh aborted, builder reports itself not visible")
            return
        self._trace_refresh("refresh running")
        self.updateGeometry()
        if hasattr(self, "viewer_host"):
            layout = self.viewer_host.layout()
            if layout is not None:
                layout.invalidate()
                layout.activate()
            self.viewer_host.resizeEvent(
                QtGui.QResizeEvent(self.viewer_host.size(), self.viewer_host.size())
            )
            self.viewer_host.update()

        qt_window = self._embedded_napari_widget
        canvas = getattr(self, "_napari_rotation_canvas", None)
        if canvas is None and self.napari_viewer is not None:
            qt_viewer = getattr(getattr(self.napari_viewer, "window", None), "qt_viewer", None)
            canvas = getattr(getattr(qt_viewer, "canvas", None), "native", None)
        if not isinstance(canvas, QtWidgets.QWidget):
            self._trace_refresh(f"no canvas widget to pulse, got {type(canvas).__name__}")
        if isinstance(canvas, QtWidgets.QWidget):
            size = canvas.size()
            self._trace_refresh(
                f"pulsing canvas {size.width()}x{size.height()} "
                f"visible={canvas.isVisible()}"
            )
            # A true one-pixel pulse recreates Vispy's framebuffer.  Two
            # synchronous resizes do not produce a visible intermediate frame
            # but are more reliable than a same-size synthetic resize event.
            if size.width() > 1 and size.height() > 0:
                canvas.resize(size.width() - 1, size.height())
                canvas.resize(size)
                self._trace_refresh(f"pulse done, canvas now {canvas.width()}x{canvas.height()}")
            else:
                old_size = QtCore.QSize(max(1, size.width() - 1), size.height())
                QtWidgets.QApplication.sendEvent(
                    canvas,
                    QtGui.QResizeEvent(size, old_size),
                )
            canvas.updateGeometry()
            canvas.update()
            window_handle = canvas.windowHandle()
            if window_handle is not None:
                window_handle.requestUpdate()
        if self.napari_viewer is not None:
            qt_viewer = getattr(
                getattr(self.napari_viewer, "window", None),
                "qt_viewer",
                None,
            )
            vispy_canvas = getattr(qt_viewer, "canvas", None)
            update_canvas = getattr(vispy_canvas, "update", None)
            if callable(update_canvas):
                update_canvas()
        if qt_window is not None:
            qt_window.updateGeometry()
            qt_window.update()
        window = self.window()
        if window is not None:
            window.update()

    def _prepare_napari_wheel_zoom(
        self,
        watched: QtCore.QObject,
        event: QtCore.QEvent,
    ) -> bool:
        """Make wheel zoom camera owned and never let it edit control points."""
        if (
            watched is not getattr(self, "_napari_rotation_canvas", None)
            or event.type() != QtCore.QEvent.Wheel
            or self.napari_viewer is None
        ):
            return False
        self._stop_control_drag()
        if self._interaction_mode != "view":
            self.set_interaction_mode("view")
        else:
            self._activate_view_layer()
        return False

    def _accepts_global_drop_for(self, watched: QtCore.QObject) -> bool:
        if not self.isVisible():
            return False
        current: QtCore.QObject | None = watched
        while current is not None:
            if current is self:
                return True
            current = current.parent()
        return False

    @staticmethod
    def _is_new_cell_shortcut(event: QtGui.QKeyEvent) -> bool:
        modifiers = event.modifiers()
        return bool(
            event.key() == QtCore.Qt.Key_N
            and modifiers & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
            and not modifiers & (QtCore.Qt.AltModifier | QtCore.Qt.ShiftModifier)
        )

    def _handle_edit_key(self, event: QtGui.QKeyEvent) -> bool:
        key = event.key()
        ctrl_like = event.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
        if ctrl_like and key == QtCore.Qt.Key_S:
            if not event.isAutoRepeat():
                self.save_multi_frame_gt() if self._gallery_result_source is not None else self.save_csv()
            return True
        if ctrl_like and key == QtCore.Qt.Key_Z and not isinstance(QtWidgets.QApplication.focusWidget(), (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)):
            if not event.isAutoRepeat():
                self.undo_synced_review_link()
            return True
        if self._cell_rotation_mode:
            # Rotation Mode is a hard rigid-body lock. Consume every keyboard
            # path that could create, paste, move, resize, finish, or delete the
            # selected cell until R explicitly leaves the mode.
            if key in {
                QtCore.Qt.Key_N,
                QtCore.Qt.Key_V,
                QtCore.Qt.Key_W,
                QtCore.Qt.Key_A,
                QtCore.Qt.Key_S,
                QtCore.Qt.Key_D,
                QtCore.Qt.Key_Q,
                QtCore.Qt.Key_E,
                QtCore.Qt.Key_Plus,
                QtCore.Qt.Key_Equal,
                QtCore.Qt.Key_Minus,
                QtCore.Qt.Key_Underscore,
                QtCore.Qt.Key_Return,
                QtCore.Qt.Key_Enter,
                QtCore.Qt.Key_Delete,
                QtCore.Qt.Key_Backspace,
            }:
                self._restore_rotation_locked_cell_state()
                self._cell_to_controls()
                return True
        if self._is_new_cell_shortcut(event):
            if event.isAutoRepeat():
                return True
            self._disable_napari_clipboard_image_shortcut()
            self._remove_orphaned_clipboard_image_layers()
            image_layer_ids = self._napari_image_layer_ids()
            center = self._candidate_center(self._last_world_click_position)
            self._add_cell_or_pair_impl("mature", center=center)
            self._schedule_clipboard_image_cleanup(image_layer_ids)
            print("[initializer-shortcut] new editable cell via Ctrl/Command+N", file=sys.stderr, flush=True)
            return True

        focus = QtWidgets.QApplication.focusWidget()
        editable_types = (
            QtWidgets.QLineEdit,
            QtWidgets.QTextEdit,
            QtWidgets.QPlainTextEdit,
            QtWidgets.QSpinBox,
            QtWidgets.QDoubleSpinBox,
            QtWidgets.QComboBox,
        )
        if isinstance(focus, editable_types):
            return False
        if key == QtCore.Qt.Key_R:
            if event.isAutoRepeat() or self.selected_cell is None:
                return self.selected_cell is not None
            self.toggle_cell_rotation_mode()
            return True
        if key == QtCore.Qt.Key_C and ctrl_like:
            self.copy_selected_cell()
            return True
        if key == QtCore.Qt.Key_V and ctrl_like:
            if not event.isAutoRepeat():
                self.paste_copied_cell_at_last_click()
            return True
        if self._interaction_mode != "edit" and key not in {
            QtCore.Qt.Key_Delete,
            QtCore.Qt.Key_Backspace,
            QtCore.Qt.Key_Return,
            QtCore.Qt.Key_Enter,
        }:
            return False
        if self.selected_cell is None:
            if key in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
                return False
            if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                return False
            return False
        step = 5.0 if event.modifiers() & QtCore.Qt.ShiftModifier else 1.0
        if key in (QtCore.Qt.Key_A, QtCore.Qt.Key_Left):
            self.nudge_selected(dx=-step)
            return True
        if key in (QtCore.Qt.Key_D, QtCore.Qt.Key_Right):
            self.nudge_selected(dx=step)
            return True
        if key in (QtCore.Qt.Key_W, QtCore.Qt.Key_Up):
            self.nudge_selected(dy=-step)
            return True
        if key in (QtCore.Qt.Key_S, QtCore.Qt.Key_Down):
            self.nudge_selected(dy=step)
            return True
        if key == QtCore.Qt.Key_Q:
            self.nudge_selected(dz=-step)
            return True
        if key == QtCore.Qt.Key_E:
            self.nudge_selected(dz=step)
            return True
        if key in (QtCore.Qt.Key_Plus, QtCore.Qt.Key_Equal):
            self.scale_selected(step)
            return True
        if key in (QtCore.Qt.Key_Minus, QtCore.Qt.Key_Underscore):
            self.scale_selected(-step)
            return True
        if key in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
            self.delete_selected()
            return True
        if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.finish_selected()
            return True
        return False

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if self._tiff_inputs_from_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        if self._tiff_inputs_from_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        if self._tiff_inputs_from_mime(event.mimeData()):
            event.acceptProposedAction()
            self._load_tiff_mime_with_error_dialog(event.mimeData())
        else:
            super().dropEvent(event)

    def _tiff_inputs_from_mime(self, mime: QtCore.QMimeData) -> list[Path]:
        candidates: list[str] = []
        if mime.hasUrls():
            candidates.extend(url.toLocalFile() for url in mime.urls() if url.isLocalFile())
        if mime.hasText():
            candidates.extend(line.strip().strip("'\"") for line in mime.text().splitlines())
        inputs: list[Path] = []
        seen: set[Path] = set()
        for candidate in candidates:
            if not candidate:
                continue
            path = Path(candidate).expanduser()
            if path in seen:
                continue
            if path.is_dir():
                if discover_tiff_sequence(path):
                    inputs.append(path)
                    seen.add(path)
            elif is_tiff_input_file(path):
                inputs.append(path)
                seen.add(path)
        return inputs

    def _first_tif_from_mime(self, mime: QtCore.QMimeData) -> Path | None:
        """Compatibility helper for older callers that only need one input path."""

        inputs = self._tiff_inputs_from_mime(mime)
        return inputs[0] if inputs else None

    def _load_tiff_mime_with_error_dialog(self, mime: QtCore.QMimeData) -> bool:
        inputs = self._tiff_inputs_from_mime(mime)
        if not inputs:
            return False
        first = inputs[0]
        try:
            if first.is_dir():
                return self.load_tiff_folder(first)
            else:
                files = [path for path in inputs if path.is_file()]
                if len(files) > 1:
                    return self.load_tiff_paths(files, source_path=files[0].parent)
                else:
                    return self.load_tif(first)
        except Exception as exc:
            self._show_tiff_load_error(first, exc)
            return False

    def load_tif(self, path: Path) -> bool:
        path = Path(path).expanduser()
        if not is_tiff_input_file(path):
            raise ValueError(f"Not a readable TIFF file: {path}")
        return self.load_tiff_paths([path], source_path=path)

    def load_tiff_folder(
        self,
        path: Path,
        *,
        reset_voxel_calibration: bool = False,
    ) -> bool:
        directory = Path(path).expanduser()
        files = discover_tiff_sequence(directory)
        if not files:
            raise ValueError("The selected folder does not contain any .tif or .tiff files.")
        return self.load_tiff_paths(
            files,
            source_path=directory,
            reset_voxel_calibration=reset_voxel_calibration,
        )

    def open_gallery_dataset(
        self,
        tiff_directory: Path,
        *,
        geff_path: Path | None = None,
        ground_truth_points_tzyx: np.ndarray | None = None,
        ground_truth_node_ids: np.ndarray | None = None,
        ground_truth_source: Path | None = None,
        prepared_paths: list[Path] | None = None,
        prepared_first_volume: np.ndarray | None = None,
        autoplay: bool = False,
    ) -> bool:
        directory = Path(tiff_directory).expanduser()
        self._stop_sequence_playback(restore_full=False)
        try:
            if prepared_paths is not None:
                loaded = self.load_tiff_paths(
                    prepared_paths,
                    source_path=directory,
                    reset_voxel_calibration=True,
                    prepared_first_volume=prepared_first_volume,
                    paths_prevalidated=True,
                )
            else:
                loaded = self.load_tiff_folder(
                    directory,
                    reset_voxel_calibration=True,
                )
            if not loaded:
                return False
        except Exception as exc:
            self._show_tiff_load_error(directory, exc)
            return False

        if ground_truth_points_tzyx is not None:
            if ground_truth_node_ids is None:
                raise ValueError("Ground truth node ids are required with center points.")
            self._set_gallery_ground_truth(
                ground_truth_points_tzyx,
                ground_truth_node_ids,
                ground_truth_source or directory,
            )
        elif geff_path is not None:
            geff = Path(geff_path).expanduser()
            if not geff.is_dir():
                QtWidgets.QMessageBox.warning(
                    self,
                    "Ground truth unavailable",
                    f"The TIFF sequence opened, but its ground truth path is unavailable.\n\n{geff}",
                )
            else:
                try:
                    from .biohub_data import read_geff_points

                    ground_truth = read_geff_points(geff)
                    self._set_gallery_ground_truth(
                        ground_truth.points_tzyx,
                        ground_truth.node_ids,
                        geff,
                    )
                except Exception as exc:
                    self._log_napari_error("load_gallery_ground_truth", traceback.format_exc())
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Ground truth unavailable",
                        f"The TIFF sequence opened, but its ground truth centers could not be read.\n\n{exc}",
                    )

        if autoplay and len(self.volume_paths) > 1:
            QtCore.QTimer.singleShot(0, self._start_gallery_sequence_playback)
        else:
            self._stop_sequence_playback(restore_full=False)
        self._sync_napari_volume(force=True)
        self.sync_napari()
        self._finish_gallery_dataset_switch()
        self._schedule_display_refresh()
        QtCore.QTimer.singleShot(
            150,
            self._finish_gallery_dataset_switch,
        )
        return True

    def _finish_gallery_dataset_switch(self) -> None:
        """Refresh Vispy, then make timeline the initial keyboard control."""

        self._attach_canvas_paint_probe()
        probe = getattr(self, "_canvas_paint_probe", None)
        if probe is not None:
            probe.mark("gallery-dataset-switch")
        self._schedule_canvas_diagnostic_burst("gallery-dataset-switch")
        self._resync_native_glass_over_canvas()
        self._restore_canvas_interaction_after_dataset_switch()
        self._apply_canvas_repair_strategy()
        if len(self.volume_paths) > 1 and self.sequence_slider.isVisible():
            self.sequence_slider.setFocus(QtCore.Qt.OtherFocusReason)

    def _live_napari_canvas(self) -> QtWidgets.QWidget | None:
        """Resolve the canvas from the viewer, never from the cached handle.

        The cached ``_napari_rotation_canvas`` is only a hint. Trusting it
        blindly is how a refresh can end up pulsing a widget the viewer has
        already replaced.
        """

        if self.napari_viewer is None:
            return None
        try:
            qt_viewer = getattr(
                getattr(self.napari_viewer, "window", None), "qt_viewer", None
            )
            canvas = getattr(getattr(qt_viewer, "canvas", None), "native", None)
        except Exception:
            return None
        return canvas if isinstance(canvas, QtWidgets.QWidget) else None

    @staticmethod
    def _canvas_diagnostics_enabled() -> bool:
        return os.environ.get(
            "CELL_GENESIS_GLASS_DIAGNOSTICS", ""
        ).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _canvas_probe_enabled() -> bool:
        """Passive event counting. Safe to leave on while reproducing."""

        return os.environ.get("CELL_GENESIS_CANVAS_PROBE", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    @staticmethod
    def _canvas_repair_strategy() -> str:
        """Pick how hard to push the canvas after a dataset switch.

        Kept behind an environment variable so a candidate repair can be tried
        by relaunching rather than rebuilding, and so the shipped default does
        not change until one of them is actually shown to work.
        """

        return os.environ.get("CELL_GENESIS_CANVAS_REPAIR", "").strip().lower()

    def _attach_canvas_paint_probe(self) -> None:
        if not (self._canvas_probe_enabled() or self._canvas_diagnostics_enabled()):
            return
        canvas = self._live_napari_canvas()
        if canvas is None:
            return
        probe = getattr(self, "_canvas_paint_probe", None)
        if probe is None:
            probe = _CanvasPaintProbe(self)
            self._canvas_paint_probe = probe
        if getattr(self, "_canvas_paint_probe_target", None) is canvas:
            return
        canvas.installEventFilter(probe)
        self._canvas_paint_probe_target = canvas

    def _apply_canvas_repair_strategy(self) -> str:
        """Shake the window so a swapped scene actually reaches the screen.

        Measured on a gallery switch, with a passive probe that adds no timers
        of its own: the canvas keeps receiving paint events, over seven
        hundred of them, and the one pixel canvas pulse runs and reports
        success eighteen times, yet the screen still shows the previous
        dataset. Dragging the window edge fixes it instantly.

        So the canvas is not the stale part. It draws the whole time. What
        goes stale is the window compositing, which stops picking the canvas
        up until the native view tree is laid out again, and resizing a child
        widget is not enough to trigger that. This does at window level what
        the user was doing by hand.

        Returns the branch that ran, which the tests assert on.
        """

        strategy = self._canvas_repair_strategy()
        if strategy == "none":
            return "disabled"
        window = self.window()
        if window is None:
            return "no-window"
        size = window.size()
        if size.width() <= 1 or size.height() <= 1:
            return "too-small"
        window.resize(size.width() + 1, size.height())
        accepted = window.width() != size.width()
        window.resize(size)
        if accepted:
            outcome = "window-resize"
        else:
            # A zoomed or full screen window refuses to resize, so ask for the
            # strongest repaint Qt can order on its own instead of silently
            # doing nothing, which is what the first version of this did.
            window.setUpdatesEnabled(False)
            window.setUpdatesEnabled(True)
            handle = window.windowHandle()
            if handle is not None:
                handle.requestUpdate()
            outcome = "updates-toggle"
        if self._canvas_probe_enabled() or self._canvas_diagnostics_enabled():
            print(f"[canvas-repair] applied={outcome}", file=sys.stderr, flush=True)
        return outcome

    def _dump_canvas_state(self, tag: str, delay_ms: int) -> None:
        if not self._canvas_diagnostics_enabled():
            return
        live = self._live_napari_canvas()
        cached = getattr(self, "_napari_rotation_canvas", None)
        probe = getattr(self, "_canvas_paint_probe", None)
        parts = [f"[canvas-diagnostic] tag={tag} delay={delay_ms}ms"]
        if live is None:
            parts.append("live=(none)")
        else:
            try:
                win_id = int(live.winId())
            except RuntimeError:
                win_id = 0
            handle = live.windowHandle()
            parts.append(
                f"live=0x{win_id:x} class={type(live).__name__} "
                f"visible={live.isVisible()} hidden={live.isHidden()} "
                f"enabled={live.isEnabled()} updatesEnabled={live.updatesEnabled()} "
                f"size={live.width()}x{live.height()} dpr={live.devicePixelRatioF():.2f} "
                f"native={live.testAttribute(QtCore.Qt.WA_NativeWindow)} "
                f"handle={'yes' if handle is not None else 'no'} "
                f"cachedIsLive={cached is live}"
            )
        if self.napari_viewer is not None:
            try:
                layers = list(self.napari_viewer.layers)
                parts.append(
                    "layers="
                    + ",".join(
                        f"{layer.name}:{getattr(getattr(layer, 'data', None), 'shape', '?')}"
                        for layer in layers[:4]
                    )
                )
            except Exception:
                parts.append("layers=(unreadable)")
        if probe is not None:
            parts.append(probe.snapshot())
        print(" ".join(parts), file=sys.stderr, flush=True)

    def _schedule_canvas_diagnostic_burst(self, tag: str) -> None:
        """Sample canvas state across the window where the view goes stale."""

        if not self._canvas_diagnostics_enabled():
            return
        self._attach_canvas_paint_probe()
        for delay in (0, 200, 600, 1500, 4000):
            QtCore.QTimer.singleShot(
                delay,
                lambda source=tag, wait=delay: self._dump_canvas_state(source, wait),
            )

    def _resync_native_glass_over_canvas(self) -> None:
        """Restack the Cocoa glass siblings after Vispy rebuilds its view.

        Swapping a gallery dataset makes Vispy rebuild its native view, and
        the glass siblings keep the stacking they were given against the
        previous one. The canvas then keeps presenting its last frame while
        still accepting input, which is why the previous dataset stayed on
        screen, the page felt dead, and dragging the window edge, which makes
        Cocoa lay every native view out again, snapped it to the new dataset
        with the queued interactions replayed.

        This restack used to live only in
        ``_install_napari_rotation_canvas_filter``, which returns early when
        the canvas object has not changed. The first dataset opened correctly
        because its canvas was brand new; every later switch reused the same
        canvas, took the early return, and skipped the restack entirely.
        """

        self.refresh_native_glass_materials()

    def _restore_canvas_interaction_after_dataset_switch(self) -> None:
        """Return input and repaint ownership to Vispy after swapping layers."""

        canvas = getattr(self, "_napari_rotation_canvas", None)
        if canvas is None and self.napari_viewer is not None:
            qt_viewer = getattr(
                getattr(self.napari_viewer, "window", None),
                "qt_viewer",
                None,
            )
            canvas = getattr(getattr(qt_viewer, "canvas", None), "native", None)
        if isinstance(canvas, QtWidgets.QWidget):
            canvas.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, False)
            canvas.setEnabled(True)
            canvas.setFocus(QtCore.Qt.OtherFocusReason)
            canvas.update()
        self._give_camera_mouse_control()

    def _start_gallery_sequence_playback(self) -> None:
        if len(self.volume_paths) > 1 and not self._sequence_playback_active:
            self.toggle_sequence_playback()

    def open_synced_review(self, pane_count: int) -> None:
        if not self.volume_paths or self._sequence_store is None:
            QtWidgets.QMessageBox.information(self, "Open a TIFF sequence", "Open the dataset TIFF sequence first, then import its GT CSV files.")
            return
        from .manual_lineage import initialize_roots
        from .synced_review import SynchronizedReviewWindow

        self._stop_sequence_playback()
        self._store_sequence_editable_cells()
        if self._gallery_result_source is not None:
            self._push_lineage_repair_undo()
            try:
                result = initialize_roots(self._sequence_editable_cells_by_index)
            except ValueError as exc:
                self._lineage_repair_undo_stack.pop()
                QtWidgets.QMessageBox.warning(self, "Cannot prepare lineage", str(exc))
                return
            self._manual_lineage_mode = True
            self._gallery_lineage_editable = True
            if result.changed:
                self._lineage_columns_need_save = True
                self._mark_initializer_dirty()
            else:
                self._lineage_repair_undo_stack.pop()
            self._refresh_synced_lineage_state()
        if self._synced_review_window is not None:
            self._synced_review_window.close()
        window = SynchronizedReviewWindow(self, pane_count)
        self._synced_review_window = window
        window.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        window.destroyed.connect(lambda: setattr(self, "_synced_review_window", None) if self._synced_review_window is window else None)
        window.open_fullscreen()

    def _refresh_synced_lineage_state(self) -> None:
        self._gallery_result_cells = [(i, cell) for i, cells in self._sequence_editable_cells_by_index.items() for cell in cells]
        self._recalculate_gallery_divisions()
        self._assign_gallery_lineage_ages()
        self._gallery_ring_cache_by_index.clear()
        if self._gallery_result_source is not None:
            self._load_sequence_editable_cells(self.current_volume_index)
            self.update_napari_edit_layers()
        self._refresh_lineage_repair_ui()

    def _adjacent_review_sequence(self, mother_frame: int, child_frame: int):
        from .synced_review import canonical_review_indices

        order = canonical_review_indices(self.volume_paths)
        positions = {index: position for position, index in enumerate(order)}
        if mother_frame not in positions or positions.get(child_frame) != positions[mother_frame] + 1:
            raise ValueError("Only adjacent TIFF frames can be linked. Choose cells in the next complete TIFF frame.")
        mother_number = infer_tiff_frame_number(self.volume_paths[mother_frame])
        child_number = infer_tiff_frame_number(self.volume_paths[child_frame])
        if mother_number is not None and child_number is not None and child_number != mother_number + 1:
            raise ValueError("Only adjacent TIFF frames can be linked; missing or duplicate frame numbers cannot be skipped.")
        self._store_sequence_editable_cells()
        sequence = {positions[index]: cells for index, cells in self._sequence_editable_cells_by_index.items() if index in positions}
        return order, positions, sequence

    def synced_review_link(self, mother_frame: int, mother_index: int, child_frame: int, child_indices: list[int]):
        from .manual_lineage import link_cells
        order, positions, sequence = self._adjacent_review_sequence(mother_frame, child_frame)
        return self._apply_review_lineage_edit(lambda: link_cells(sequence, positions[mother_frame], mother_index, positions[child_frame], child_indices), order)

    def synced_review_earlier_division(self, merged_frame, merged_index, child_frame, child_indices):
        from .manual_lineage import move_division_earlier
        order, positions, sequence = self._adjacent_review_sequence(merged_frame, child_frame)
        previous = positions[merged_frame] - 1
        if previous < 0:
            raise ValueError("Load the preceding mother frame before moving this division earlier.")
        self._adjacent_review_sequence(order[previous], merged_frame)
        return self._apply_review_lineage_edit(lambda: move_division_earlier(sequence, positions[merged_frame], merged_index, positions[child_frame], child_indices), order)

    def synced_review_detach(self, frame, index):
        from .manual_lineage import detach_branch
        self._store_sequence_editable_cells()
        return self._apply_review_lineage_edit(lambda: detach_branch(self._sequence_editable_cells_by_index, frame, index))

    def _apply_review_lineage_edit(self, operation, order=None):
        self._push_lineage_repair_undo()
        try:
            result = operation()
            if order is not None:
                result = replace(result, changed_cells=tuple((order[index], cell) for index, cell in result.changed_cells))
        except Exception:
            self._lineage_repair_undo_stack.pop()
            raise
        if not result.changed:
            self._lineage_repair_undo_stack.pop()
            return result
        self._manual_lineage_mode = self._gallery_lineage_editable = True
        self._lineage_columns_need_save = True
        self._lineage_repair_messages.append(result.message)
        self._refresh_synced_lineage_state()
        self._mark_initializer_dirty()
        self._append_auto_log(result.message)
        return result

    def undo_synced_review_link(self) -> None:
        self.undo_last_lineage_repair()
        self._lineage_columns_need_save = True
        self._refresh_synced_lineage_state()

    def edit_synced_review_frame(self, frame: int, index: int = 0) -> None:
        review = self._synced_review_window
        if review is not None:
            pane = next((p for p in review.panes if p.frame_index == frame), None)
            if pane is not None and self.napari_viewer is not None:
                from .synced_review import CameraSynchronizer
                CameraSynchronizer.restore(self.napari_viewer, CameraSynchronizer.state(pane.viewer))
            review.hide()
        self.set_sequence_index(frame)
        if 0 <= index < len(self.cells):
            self._select_existing_cell(index)
        self.set_interaction_mode("edit")
        self.window().show()
        self.window().raise_()
        self.window().activateWindow()
        self._show_rotation_mode_feedback("Edit this frame; use + → Return to synchronized review when ready", 4000)

    def resume_synced_review(self) -> None:
        review = self._synced_review_window
        if review is None:
            return
        self._store_sequence_editable_cells()
        review.clear_selection()
        if self.napari_viewer is not None:
            review.camera_sync.copy_from(self.napari_viewer)
        review.open_fullscreen()

    def load_tiff_paths(
        self,
        paths: list[Path],
        *,
        source_path: Path | None = None,
        reset_voxel_calibration: bool = False,
        prepared_first_volume: np.ndarray | None = None,
        paths_prevalidated: bool = False,
    ) -> bool:
        files = sorted(
            {
                Path(path).expanduser()
                for path in paths
                if is_tiff_input_file(Path(path).expanduser())
            },
            key=natural_tiff_sort_key,
        )
        if not files:
            raise ValueError("No readable TIFF files were provided.")
        if not self._confirm_workspace_replacement():
            return False
        if self._synced_review_window is not None:
            review, self._synced_review_window = self._synced_review_window, None
            review.close()

        # Persist the old dataset before replacing its source and frame list.
        self._save_current_recent_tiff_position()

        self._clear_fine_topology_layer()
        self._fine_topology_spec = None
        self._fine_topology_output_dir = None
        self._auto_detect_input_path = None
        first_volume = (
            np.asarray(prepared_first_volume)
            if prepared_first_volume is not None
            else np.asarray(read_volume(files[0]))
        )
        if first_volume.ndim != 3:
            raise ValueError(f"A frame must load as a 3D TIFF stack, but {files[0].name} has shape {first_volume.shape}.")
        if not paths_prevalidated:
            files = _compatible_tiff_sequence_paths(
                files,
                tuple(first_volume.shape),
                first_volume.dtype,
            )
        if not files:
            raise ValueError("No compatible TIFF frames were found in this dataset.")
        resolved_source = (
            Path(source_path).expanduser()
            if source_path is not None
            else files[0]
        )
        restored_index = self._remembered_sequence_index_for_source(
            resolved_source,
            len(files),
        )
        sequence_store = TiffSequenceStore(files, first_volume)
        sequence_volume = self._build_sequence_volume(sequence_store, first_volume)

        self._stop_control_drag()
        self._stop_sequence_playback(restore_full=False)
        self._sequence_load_generation += 1
        self._sequence_preview_session += 1
        self._sequence_frame_request_timer.stop()
        self._sequence_thread_pool.clear()
        self._sequence_preview_thread_pool.clear()
        self._pending_sequence_loads.clear()
        self._pending_sequence_preview_loads.clear()
        self._requested_sequence_index = None
        self._sequence_preview_waiting_index = None
        self._sequence_preview_frame_index = None
        self._sequence_restore_request = None
        self._auto_detect_after_sequence_restore = False
        self.volume_paths = files
        self.current_volume_index = 0
        self.volume_source_path = resolved_source
        self.volume_path = files[0]
        self.volume = first_volume
        self._load_dataset_display_profile(first_volume)
        self._sequence_store = sequence_store
        self._sequence_shape = sequence_store.shape
        self._sequence_dtype = sequence_store.dtype
        self._loaded_volume_index = 0
        self._sequence_volume = sequence_volume
        self.tif_path.setText(str(self.volume_source_path))
        self._manual_ring_cell_ids.clear()
        self._background_selected_cell_id = None
        self._background_selected_cell_index = None
        self._background_ring_layer_cells.clear()
        self._background_ring_subset_indices = ()
        self._annotation_labels = np.empty((0,), dtype=np.int64)
        self._annotation_centers_zyx = np.empty((0, 3), dtype=np.float32)
        self._annotation_mask_path = None
        self._annotation_match_active = False
        self._clear_segmentation_ground_truth()
        self._clear_gallery_ground_truth()
        voxel_spins = (self.voxel_x, self.voxel_y, self.voxel_z)
        for spin in voxel_spins:
            spin.blockSignals(True)
        try:
            if reset_voxel_calibration:
                # Gallery cards represent independent datasets.  A complete
                # manual override from the previously viewed card must never
                # leak into the next card's metadata or default calibration.
                self._manual_voxel_axes.clear()
                self._voxel_scale_origin = "automatic"
            self._apply_tif_voxel_size_if_available(files[0])
        finally:
            for spin in voxel_spins:
                spin.blockSignals(False)
        self.frame_spin.setValue(_frame_number_from_path(files[0], 0))
        self._cached_base.clear()
        self.cells.clear()
        self.selected_index = -1
        self._mark_background_rings_dirty()
        self.cell_list.clear()
        self.category_combo.setCurrentIndex(0)
        z, y, x = self.volume.shape
        for spin, maximum in ((self.x_spin, x - 1), (self.y_spin, y - 1), (self.z_spin, z - 1)):
            spin.setMaximum(max(1, maximum))
        if not self.cells:
            self.x_spin.setValue(x / 2)
            self.y_spin.setValue(y / 2)
            self.z_spin.setValue(z / 2)
        self._configure_sequence_controls()
        self._remove_orphaned_clipboard_image_layers()
        self._remove_napari_preview_layer()
        self._remove_napari_volume_layer()
        self._sequence_dataset_loading = True
        try:
            self.open_napari_adjuster()
            # Napari may initialize a new time axis at its midpoint. Restore
            # our dataset-specific frame only after the viewer axis exists.
            self.set_sequence_index(restored_index)
            self._sync_napari_time_step(restored_index)
        finally:
            self._sequence_dataset_loading = False
        self._configure_annotation_source_for_dataset(
            self.volume_paths[self.current_volume_index]
        )
        self._prefetch_sequence_previews(self.current_volume_index)
        self._sync_idle_resources()
        # A recovery copy may belong to the workspace just replaced.  Never
        # delete it merely because the user opened another TIFF sequence.
        self._mark_initializer_saved(clear_recovery_draft=False)
        if not self._opening_recent_tiff:
            self._remember_recent_tiff_source()
        return True

    def _clear_gallery_ground_truth(self, *, clear_editable: bool = True) -> None:
        old_source = self._gallery_gt_source
        self._gallery_gt_points_tzyx = np.empty((0, 4), dtype=np.float32)
        self._gallery_gt_node_ids = np.empty((0,), dtype=np.uint64)
        self._gallery_gt_source = None
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is not None and GALLERY_GT_LAYER_NAME in layers:
            self._remove_napari_layer(GALLERY_GT_LAYER_NAME)
        if (
            old_source is not None
            and hasattr(self, "annotation_source_path")
            and self.annotation_source_path.text().strip()
            == str(old_source.expanduser().resolve(strict=False))
        ):
            self.annotation_source_path.clear()
            self.annotation_source_path.setToolTip("")
        self._update_annotation_source_status()
        self._refresh_gt_visibility_button()
        if clear_editable:
            self._clear_gallery_result_cells()

    def _clear_segmentation_ground_truth(self) -> None:
        old_source = self._segmentation_gt_source
        old_registered_sources = {
            path.expanduser().resolve(strict=False)
            for entries in self._segmentation_gt_by_frame.values()
            for path, _z_index in entries
        }
        if old_source is not None:
            old_registered_sources.add(old_source.expanduser().resolve(strict=False))
        self._pending_segmentation_jump = None
        self._segmentation_gt_source = None
        self._segmentation_gt_by_frame.clear()
        self._segmentation_gt_cache.clear()
        self._segmentation_gt_visible = True
        if hasattr(self, "segmentation_visibility_button"):
            self.segmentation_visibility_button.setEnabled(False)
            self._sync_compact_display_toggle(
                self.segmentation_visibility_button,
                False,
                "segmentation display",
            )
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is not None and SEGMENTATION_GT_LAYER_NAME in layers:
            self._remove_napari_layer(SEGMENTATION_GT_LAYER_NAME)
        if old_source is None:
            return

        def belongs_to_cleared_seg(value: object) -> bool:
            text = str(value or "").strip()
            if not text:
                return False
            try:
                return Path(text).expanduser().resolve(strict=False) in old_registered_sources
            except (OSError, RuntimeError, ValueError):
                return False

        if belongs_to_cleared_seg(getattr(self, "_annotation_source", None)):
            self._annotation_source = None
        if hasattr(self, "annotation_source_path") and belongs_to_cleared_seg(
            self.annotation_source_path.text()
        ):
            self.annotation_source_path.clear()
            self.annotation_source_path.setToolTip("")
        if hasattr(self, "settings") and belongs_to_cleared_seg(
            self.settings.value(DROSOPHILA_ANNOTATION_SETTINGS_KEY, "")
        ):
            self.settings.remove(DROSOPHILA_ANNOTATION_SETTINGS_KEY)
            self.settings.sync()
        self._update_annotation_source_status()
        self._refresh_gt_visibility_button()

    def _jump_to_segmentation_location(self, frame: int, z_index: int | None) -> None:
        matching_index = next(
            (
                index
                for index, path in enumerate(self.volume_paths)
                if _frame_number_from_path(path, index) == frame
            ),
            None,
        )
        if matching_index is None:
            raise ValueError(
                f"Segmentation frame {frame} is not present in the open raw TIFF sequence."
            )
        self._pending_segmentation_jump = (
            self._sequence_load_generation,
            matching_index,
            z_index,
        )
        self.set_sequence_index(matching_index)
        if self.napari_viewer is None:
            self.open_napari_adjuster()
        if self.napari_viewer is None:
            return
        self._finish_pending_segmentation_jump(
            self._sequence_load_generation,
            matching_index,
        )

    def _finish_pending_segmentation_jump(self, generation: int, index: int) -> bool:
        """Apply Z only after the requested full-resolution raw frame is loaded."""

        pending = self._pending_segmentation_jump
        if pending is None or pending[:2] != (int(generation), int(index)):
            return False
        if (
            int(index) != self.current_volume_index
            or int(index) != self._loaded_volume_index
            or self.napari_viewer is None
            or self.volume is None
        ):
            return False
        _pending_generation, _pending_index, z_index = pending
        dims = self.napari_viewer.dims
        dims.ndisplay = 2 if z_index is not None else 3
        if z_index is not None:
            z_count = int(self.volume.shape[-3])
            if not 0 <= int(z_index) < z_count:
                raise ValueError(
                    f"SEG Z slice {z_index} is outside raw frame range 0..{z_count - 1}."
                )
            current_step = tuple(getattr(dims, "current_step", ()))
            if len(current_step) >= 3:
                z_axis = len(current_step) - 3
                dims.set_current_step(
                    z_axis, self._napari_z_step_for_slice(dims, z_axis, int(z_index))
                )
        self._pending_segmentation_jump = None
        return True

    def _apply_pending_segmentation_jump_safely(
        self,
        generation: int,
        index: int,
    ) -> None:
        """Complete a queued jump without letting a UI callback raise."""

        try:
            self._finish_pending_segmentation_jump(generation, index)
        except Exception:
            self._pending_segmentation_jump = None
            self._log_napari_error(
                "finish_pending_segmentation_jump",
                traceback.format_exc(),
            )

    @staticmethod
    def _segmentation_tiff_identity(path: Path) -> tuple[int | None, int | None]:
        """Return CTC frame and Z indices without inventing missing dimensions."""

        match = re.fullmatch(
            r"man_seg_?(\d+)(?:_(\d+))?",
            path.stem,
            flags=re.IGNORECASE,
        )
        if match is None:
            return None, None
        frame = int(match.group(1))
        z_index = int(match.group(2)) if match.group(2) is not None else None
        return frame, z_index

    def _validated_segmentation_ground_truth_entries(
        self,
        source: Path,
    ) -> dict[int, tuple[tuple[Path, int | None], ...]]:
        """Validate SEG files against the complete open raw sequence without mutation."""

        source = source.expanduser().resolve(strict=False)
        if not source.is_file():
            raise FileNotFoundError(f"Segmentation TIFF not found: {source}")
        if not self.volume_paths or self._sequence_shape is None:
            raise ValueError("Open the matching raw TIFF sequence before choosing SEG annotations.")

        raw_shape = tuple(int(value) for value in self._sequence_shape)
        if len(raw_shape) != 3:
            raise ValueError(f"The open raw TIFF sequence is not ZYX data: shape={raw_shape}.")

        # CTC datasets use <dataset>/<sequence>/tNNN.tif and
        # <dataset>/<ground-truth>/SEG/man_seg_*.tif. When both sides follow
        # that convention, compare their dataset roots as well as dimensions;
        # two unrelated acquisitions can legitimately have identical shapes.
        raw_parent = self.volume_paths[0].parent
        raw_sequence_match = re.fullmatch(
            r"(\d+)(?:_res)?",
            raw_parent.name,
            flags=re.IGNORECASE,
        )
        if source.parent.name.casefold() == "seg" and raw_sequence_match is not None:
            segmentation_dataset_root = source.parent.parent.parent.resolve(strict=False)
            raw_dataset_root = raw_parent.parent.resolve(strict=False)
            if segmentation_dataset_root != raw_dataset_root:
                raise ValueError(
                    "The selected SEG folder belongs to a different CTC dataset than the "
                    "open raw TIFF sequence."
                )
            annotation_sequence_match = re.fullmatch(
                r"(\d+)_(?:gt|st)",
                source.parent.parent.name,
                flags=re.IGNORECASE,
            )
            if (
                annotation_sequence_match is not None
                and int(annotation_sequence_match.group(1))
                != int(raw_sequence_match.group(1))
            ):
                raise ValueError(
                    f"The open raw CTC sequence is {raw_parent.name}, but the selected "
                    f"SEG folder belongs to {source.parent.parent.name}. Choose its matching "
                    "sequence GT or ST folder."
                )
        raw_frame_indices: dict[int, int] = {}
        for index, raw_path in enumerate(self.volume_paths):
            frame = _frame_number_from_path(raw_path, index)
            if frame in raw_frame_indices:
                raise ValueError(
                    f"The open raw TIFF sequence contains duplicate frame number {frame}; "
                    "SEG annotations cannot be matched unambiguously."
                )
            raw_frame_indices[frame] = index

        import tifffile

        candidates = [
            path
            for path in sorted(source.parent.glob("*.tif*"))
            if not path.name.startswith("._")
        ]
        registered: dict[int, list[tuple[Path, int | None]]] = {}
        for path in candidates:
            frame, z_index = self._segmentation_tiff_identity(path)
            if frame is None:
                continue
            with tifffile.TiffFile(path) as tif:
                shape = tuple(int(value) for value in tif.series[0].shape)
                dtype = np.dtype(tif.series[0].dtype)
            if len(shape) not in (2, 3) or not np.issubdtype(dtype, np.integer):
                raise ValueError(
                    f"{path.name} must contain a 2D or 3D integer label image; "
                    f"got shape={shape}, dtype={dtype}."
                )
            if frame not in raw_frame_indices:
                raise ValueError(
                    f"SEG frame {frame} from {path.name} is not present in the open raw "
                    "TIFF sequence. Choose annotations from the same dataset."
                )
            if len(shape) == 2:
                if shape != raw_shape[-2:]:
                    raise ValueError(
                        f"SEG size {shape} does not match open raw sequence XY "
                        f"{raw_shape[-2:]}. Choose annotations from the same dataset."
                    )
                if z_index is None:
                    if raw_shape[0] == 1:
                        z_index = 0
                    else:
                        raise ValueError(
                            f"{path.name} is a single 2D label image but its Z slice is not "
                            "encoded in the filename. Expected man_seg_FRAME_Z.tif for a "
                            "multi-slice raw frame."
                        )
                if z_index is None or not 0 <= int(z_index) < raw_shape[0]:
                    raise ValueError(
                        f"SEG Z slice {z_index} from {path.name} is outside the open raw "
                        f"sequence range 0..{raw_shape[0] - 1}."
                    )
                entry = (path, int(z_index))
            else:
                if z_index is not None:
                    raise ValueError(
                        f"{path.name} is a 3D label volume but its filename also encodes "
                        "a Z slice. Use man_segFRAME.tif or man_seg_FRAME.tif without a "
                        "_Z suffix for a full 3D SEG volume."
                    )
                if shape != raw_shape:
                    raise ValueError(
                        f"3D SEG shape {shape} does not match open raw sequence ZYX "
                        f"{raw_shape}. Choose annotations from the same dataset."
                    )
                entry = (path, None)
            registered.setdefault(frame, []).append(entry)
        if not registered:
            raise ValueError(
                "No compatible segmentation TIFF was found. Expected integer labels in a "
                "2D man_seg_FRAME_Z.tif or a 3D man_seg_FRAME.tif."
            )
        if not any(path == source for entries in registered.values() for path, _z in entries):
            raise ValueError(
                f"{source.name} is not a compatible man_seg_FRAME_Z.tif or "
                "man_seg_FRAME.tif annotation."
            )
        return {
            frame: tuple(
                sorted(
                    entries,
                    key=lambda entry: (
                        -1 if entry[1] is None else int(entry[1]),
                        entry[0].name.casefold(),
                    ),
                )
            )
            for frame, entries in registered.items()
        }

    def load_segmentation_ground_truth(self, source: Path) -> int:
        """Register validated sparse 2D masks or full 3D label TIFFs."""

        source = source.expanduser().resolve(strict=False)
        registered = self._validated_segmentation_ground_truth_entries(source)

        # All validation above is deliberately read-only. Preserve the current
        # usable GT if the newly chosen folder belongs to another dataset.
        if self._gallery_result_source is not None:
            self._unload_annotation_source()
        elif len(self._gallery_gt_points_tzyx):
            self._clear_gallery_ground_truth()
        self._clear_segmentation_ground_truth()
        self._segmentation_gt_source = source
        self._segmentation_gt_by_frame = registered
        self._segmentation_gt_visible = True
        if hasattr(self, "segmentation_visibility_button"):
            self.segmentation_visibility_button.setEnabled(True)
            self._sync_compact_display_toggle(
                self.segmentation_visibility_button,
                True,
                "segmentation display",
            )
        self._gt_annotation_visible = True
        self._set_annotation_source_path(source, persist=True)
        selected_frame, _filename_z = self._segmentation_tiff_identity(source)
        if selected_frame is not None:
            selected_z = next(
                z_index
                for path, z_index in registered[selected_frame]
                if path == source
            )
            self._jump_to_segmentation_location(selected_frame, selected_z)
            self._sync_segmentation_ground_truth_layer()
        self._refresh_gt_visibility_button()
        self._update_annotation_source_status()
        return sum(len(entries) for entries in registered.values())

    def _read_segmentation_ground_truth(self, path: Path) -> np.ndarray:
        cached = self._segmentation_gt_cache.pop(path, None)
        if cached is not None:
            self._segmentation_gt_cache[path] = cached
            return cached
        import tifffile

        labels = np.asarray(tifffile.imread(path))
        if labels.ndim not in (2, 3) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"Unsupported segmentation data shape or type in {path.name}")
        maximum = int(np.max(labels)) if labels.size else 0
        labels = labels.astype(np.uint16 if maximum <= 65535 else np.uint32, copy=False)
        self._segmentation_gt_cache[path] = labels
        while len(self._segmentation_gt_cache) > 5:
            self._segmentation_gt_cache.popitem(last=False)
        return labels

    def _segmentation_outline_color(self) -> np.ndarray:
        color = QtGui.QColor(self._segmentation_gt_color_hex or "#36D7FF")
        return np.asarray(
            (color.redF(), color.greenF(), color.blueF(), 1.0),
            dtype=float,
        )

    @staticmethod
    def _segmentation_outline_paths(labels: np.ndarray, z_index: int) -> list[np.ndarray]:
        """Return ordered subpixel contours; never treat mask interiors as polygons."""

        from scipy.ndimage import binary_fill_holes
        from skimage.measure import find_contours

        paths: list[np.ndarray] = []
        for label_id in np.unique(labels):
            if int(label_id) == 0:
                continue
            # Padding closes objects that touch an image edge. Coordinates are
            # shifted back into the original raw YX system afterwards.
            binary = np.pad(binary_fill_holes(labels == label_id), 1, mode="constant")
            for contour_yx in find_contours(
                binary.astype(np.uint8),
                0.5,
                fully_connected="high",
            ):
                contour_yx = np.asarray(contour_yx, dtype=np.float32) - 1.0
                if len(contour_yx) < 3:
                    continue
                if not np.allclose(contour_yx[0], contour_yx[-1]):
                    contour_yx = np.vstack((contour_yx, contour_yx[0]))
                paths.append(
                    np.column_stack(
                        (
                            np.full(len(contour_yx), float(z_index), dtype=np.float32),
                            contour_yx,
                        )
                    )
                )
        return paths

    @staticmethod
    def _segmentation_outline_mesh(
        paths: list[np.ndarray],
        *,
        width: float = 0.70,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build an XY ribbon whose every vertex remains on the exact source Z."""

        vertices: list[np.ndarray] = []
        faces: list[np.ndarray] = []
        half_width = max(0.05, float(width) / 2.0)
        vertex_offset = 0
        for raw_path in paths:
            path = np.asarray(raw_path, dtype=np.float32)
            if path.ndim != 2 or path.shape[1] != 3 or len(path) < 3:
                continue
            if np.allclose(path[0], path[-1]):
                path = path[:-1]
            if len(path) < 3:
                continue
            keep = np.ones(len(path), dtype=bool)
            keep[1:] = np.any(np.diff(path, axis=0) != 0, axis=1)
            path = path[keep]
            if len(path) < 3:
                continue

            yx = path[:, 1:3]
            tangent = np.roll(yx, -1, axis=0) - np.roll(yx, 1, axis=0)
            tangent_norm = np.linalg.norm(tangent, axis=1)
            degenerate = tangent_norm < 1e-6
            if np.any(degenerate):
                tangent[degenerate] = (
                    np.roll(yx, -1, axis=0) - yx
                )[degenerate]
                tangent_norm = np.linalg.norm(tangent, axis=1)
            valid = tangent_norm >= 1e-6
            if not np.all(valid):
                path = path[valid]
                yx = yx[valid]
                tangent = tangent[valid]
                tangent_norm = tangent_norm[valid]
            if len(path) < 3:
                continue
            tangent /= tangent_norm[:, None]
            normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
            left_yx = yx + normals * half_width
            right_yx = yx - normals * half_width
            ribbon_vertices = np.empty((len(path) * 2, 3), dtype=np.float32)
            ribbon_vertices[0::2, 0] = path[:, 0]
            ribbon_vertices[1::2, 0] = path[:, 0]
            ribbon_vertices[0::2, 1:3] = left_yx
            ribbon_vertices[1::2, 1:3] = right_yx
            vertices.append(ribbon_vertices)

            path_faces = np.empty((len(path) * 2, 3), dtype=np.int32)
            for point_index in range(len(path)):
                next_index = (point_index + 1) % len(path)
                left = vertex_offset + point_index * 2
                right = left + 1
                next_left = vertex_offset + next_index * 2
                next_right = next_left + 1
                path_faces[point_index * 2] = (left, next_left, right)
                path_faces[point_index * 2 + 1] = (right, next_left, next_right)
            faces.append(path_faces)
            vertex_offset += len(ribbon_vertices)

        if not vertices:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.int32),
            )
        return np.concatenate(vertices, axis=0), np.concatenate(faces, axis=0)

    def _sync_segmentation_ground_truth_layer(self) -> None:
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        frame = int(self.frame_spin.value()) if hasattr(self, "frame_spin") else 0
        entries = self._segmentation_gt_by_frame.get(frame)
        raw_frame_ready = self._loaded_volume_index == self.current_volume_index
        if (
            entries is None
            or not self._gt_annotation_visible
            or not self._segmentation_gt_visible
            or not raw_frame_ready
        ):
            if SEGMENTATION_GT_LAYER_NAME in layers:
                self._set_layer_attr_if_changed(
                    layers[SEGMENTATION_GT_LAYER_NAME], "visible", False
                )
            return
        outline_paths: list[np.ndarray] = []
        for path, z_index in entries:
            labels = self._read_segmentation_ground_truth(path)
            if labels.ndim == 2:
                if z_index is None:
                    continue
                outline_paths.extend(self._segmentation_outline_paths(labels, z_index))
            else:
                for plane_index in range(labels.shape[0]):
                    if np.any(labels[plane_index]):
                        outline_paths.extend(
                            self._segmentation_outline_paths(labels[plane_index], plane_index)
                        )
        vertices, faces = self._segmentation_outline_mesh(outline_paths)
        edge_color = self._segmentation_outline_color()
        vertex_colors = np.repeat(edge_color[None, :], len(vertices), axis=0)
        if not len(vertices) or not len(faces):
            if SEGMENTATION_GT_LAYER_NAME in layers:
                self._set_layer_attr_if_changed(
                    layers[SEGMENTATION_GT_LAYER_NAME], "visible", False
                )
            return

        layer = layers[SEGMENTATION_GT_LAYER_NAME] if SEGMENTATION_GT_LAYER_NAME in layers else None
        if layer is not None and hasattr(layer, "vertex_colors"):
            try:
                layer.vertex_colors = None
                layer.data = (vertices, faces)
                layer.vertex_colors = vertex_colors
                self._set_layer_attr_if_changed(layer, "scale", self._layer_scale())
                self._set_layer_attr_if_changed(layer, "opacity", self._segmentation_gt_opacity)
                self._set_layer_attr_if_changed(layer, "visible", True)
                return
            except Exception:
                self._remove_napari_layer(SEGMENTATION_GT_LAYER_NAME)
        elif layer is not None:
            # Replace the old Shapes implementation so its 3D edge extrusion
            # cannot survive an in-process source reload.
            self._remove_napari_layer(SEGMENTATION_GT_LAYER_NAME)

        surface_kwargs = {
            "name": SEGMENTATION_GT_LAYER_NAME,
            "scale": self._layer_scale(),
            "vertex_colors": vertex_colors,
            "opacity": self._segmentation_gt_opacity,
            "shading": "none",
            "blending": "translucent",
        }
        try:
            layer = self.napari_viewer.add_surface((vertices, faces), **surface_kwargs)
        except TypeError:
            surface_kwargs.pop("shading", None)
            surface_kwargs.pop("blending", None)
            layer = self.napari_viewer.add_surface((vertices, faces), **surface_kwargs)
        self._set_layer_mode(layer, "pan_zoom")
        self._set_layer_attr_if_changed(layer, "visible", True)

    def set_segmentation_gt_opacity(self, value: int) -> None:
        self._segmentation_gt_opacity = float(value) / 100.0
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        if SEGMENTATION_GT_LAYER_NAME in layers:
            self._set_layer_attr_if_changed(
                layers[SEGMENTATION_GT_LAYER_NAME],
                "opacity",
                self._segmentation_gt_opacity,
            )
        # This row owns every outline in the scene, the annotation mesh and
        # the FineShape triangle cage alike, so the skeleton can be read on
        # its own with the faces pulled all the way down.
        if FINE_SHAPE_SURFACE_LAYER_NAME in layers:
            self._apply_fine_shape_wireframe_style(
                layers[FINE_SHAPE_SURFACE_LAYER_NAME]
            )

    def toggle_segmentation_ground_truth(self) -> None:
        """The Edges row owns every outline: GT mesh and triangle cage alike.

        This used to snap itself back off and return whenever no segmentation
        ground truth was loaded, which is why the switch looked dead after a
        detection run and yet worked once a GT was open. The triangle cage
        exists on its own, so the row answers for whatever is actually there.
        """

        checked = bool(self.segmentation_visibility_button.isChecked())
        self._segmentation_gt_visible = checked
        self._mesh_edges_visible = checked
        self._sync_compact_display_toggle(
            self.segmentation_visibility_button,
            checked,
            "mesh edge display",
        )
        if self._segmentation_gt_source is not None:
            self._sync_segmentation_ground_truth_layer()
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is not None and FINE_SHAPE_SURFACE_LAYER_NAME in layers:
            # Turning Edges on must be able to reveal the cage even when the
            # Faces row is off, which is the state that looked like a failed
            # 3D model before.
            self._set_layer_attr_if_changed(
                layers[FINE_SHAPE_SURFACE_LAYER_NAME],
                "visible",
                checked or bool(getattr(self, "_mesh_faces_visible", True)),
            )
            self._apply_fine_shape_opacity_to_layer()
        self._apply_segmentation_color_to_fine_shape_edges()

    def _refresh_edges_row_enabled(self) -> None:
        """Enable the Edges row when there is any outline for it to drive."""

        button = getattr(self, "segmentation_visibility_button", None)
        if button is None:
            return
        layers = getattr(self.napari_viewer, "layers", None)
        has_cage = layers is not None and FINE_SHAPE_SURFACE_LAYER_NAME in layers
        has_ground_truth = self._segmentation_gt_source is not None
        enabled = bool(has_cage or has_ground_truth)
        button.setEnabled(enabled)
        if enabled:
            button.setToolTip("Show the triangle cage and any segmentation outlines")
        else:
            button.setToolTip(
                "Run a detection or load segmentation ground truth to enable outlines"
            )
        slider = getattr(self, "segmentation_gt_opacity_slider", None)
        if slider is not None:
            slider.setEnabled(enabled)

    def _refresh_segmentation_gt_color_button(self) -> None:
        button = getattr(self, "segmentation_gt_color_button", None)
        if button is None:
            return
        color = QtGui.QColor(self._display_control_color("segmentation"))
        if isinstance(button, DisplayColorSwatchButton):
            button.setSwatchColor(color)
            if hasattr(self, "segmentation_gt_opacity_slider"):
                self.segmentation_gt_opacity_slider.setAccentColor(color)
            return
        button.setText(self._segmentation_gt_color_hex or "Label colors")

    def choose_segmentation_gt_color(self) -> None:
        self._choose_custom_display_color("segmentation")

    def reset_segmentation_gt_color(self) -> None:
        self._reset_display_control_color("segmentation")

    def _clear_gallery_result_cells(self) -> None:
        if hasattr(self, "_gallery_cache_warm_thread_pool"):
            self._gallery_cache_warm_thread_pool.clear()
        self._pending_sequence_preview_loads.clear()
        self._gallery_cache_warm_pending.clear()
        self._gallery_cache_warm_total = 0
        self._gallery_cache_warm_failures = 0
        if hasattr(self, "sequence_play_button") and not self._sequence_playback_active:
            self.sequence_play_button.setEnabled(len(self.volume_paths) > 1)
            self.sequence_play_button.setText("Play")
        self._gallery_result_cells = []
        self._gallery_result_source = None
        self._gallery_csv_sources = {}
        self._gallery_row_sources = {}
        self._gallery_source_restore_conflict = False
        self._gallery_result_frame_indices = ()
        self._gallery_result_csv_fieldnames = []
        self._gallery_result_csv_rows = []
        self._gallery_result_original_geometry = {}
        self._gallery_result_original_identity = {}
        self._gallery_source_row_frame_index = {}
        self._gallery_result_divisions_by_index = {}
        self._gallery_deleted_source_rows = set()
        self._lineage_repair_undo_stack = []
        self._lineage_repair_messages = []
        self._gallery_lineage_editable = False
        self._gallery_lineage_reason = "No multi frame lineage CSV loaded"
        self._manual_lineage_mode = False
        self._lineage_columns_need_save = False
        self._sequence_editable_cells_by_index = {}
        self._sequence_selected_cell_by_index = {}
        self._gallery_ring_cache_by_index = {}
        self._refresh_multi_frame_save_visibility()
        self._refresh_gt_visibility_button()
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        for layer_name in (GALLERY_CELLS_CENTER_LAYER_NAME, GALLERY_CELLS_RING_LAYER_NAME):
            if layer_name in layers:
                self._remove_napari_layer(layer_name)

    def _gallery_source_fingerprints(self) -> dict[str, str]:
        return {str(path): hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest()
                for path, snapshot in self._gallery_csv_sources.items()}

    def load_gallery_result_cells_csv(
        self, source: Path | str | list[Path], *, append: bool = False, allow_empty: bool = False
    ) -> int:
        sources = source if isinstance(source, list) else [source]
        paths = list(dict.fromkeys(Path(item).expanduser().resolve(strict=False) for item in sources))
        # Validate the entire selection before touching any already loaded GT.
        # Re-selecting a source is a no-op, preserving its unsaved edits.
        pending = []
        for path in paths:
            if append and path in self._gallery_csv_sources:
                continue
            parsed = result_cells_from_csv_for_sequence(path, self.volume_paths, self.z_display_scale(), allow_empty=allow_empty)
            with path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                fields = list(reader.fieldnames or ())
                rows = [dict(row) for row in reader]
            pending.append((path, parsed, fields, rows))
        if not pending:
            return 0
        retaining = append and self._gallery_result_source is not None
        was_dirty = retaining and self._manual_cell_edits_pending
        if retaining:
            self._store_sequence_editable_cells()
        else:
            self._clear_gallery_result_cells()
        grouped = self._sequence_editable_cells_by_index
        cells = []
        for path, parsed, fields, rows in pending:
            offset = len(self._gallery_result_csv_rows)
            self._gallery_csv_sources[path] = (fields, rows)
            self._gallery_result_csv_fieldnames = list(dict.fromkeys(self._gallery_result_csv_fieldnames + fields))
            self._gallery_result_csv_rows.extend(rows)
            self._gallery_row_sources.update({offset + i: (path, i) for i in range(len(rows))})
            for index, cell in parsed:
                cell.source_csv_row += offset
                cell.source_template_csv_row = cell.source_csv_row
                cells.append((index, cell))
            if self._gallery_result_source is None:
                self._gallery_result_source = path
        added_count = len(cells)
        self._gt_annotation_visible = True
        columns = resolve_csv_columns(self._gallery_result_csv_fieldnames)
        raw_z_values = [cell.z for _index, cell in cells]
        coordinate_message = (
            f"[annotation-coordinates] sources={len(self._gallery_csv_sources)} added_cells={len(cells)} "
            f"explicit_raw_z={columns.get('z_raw', 'none')} "
            f"raw_z_range={min(raw_z_values, default=0):.6f}..{max(raw_z_values, default=0):.6f}"
        )
        if self.volume is not None:
            depth = self.volume.shape[0]
            outside = sum(z < 0 or z > depth - 1 for z in raw_z_values)
            coordinate_message += f" tiff_z=0..{depth - 1} outside_z={outside}"
        self._append_auto_log(coordinate_message)
        print(coordinate_message, flush=True)
        for time_index, cell in cells:
            frame_cells = grouped.setdefault(time_index, [])
            cell.order = len(frame_cells) + 1
            frame_cells.append(cell)
            if cell.source_csv_row >= 0:
                self._gallery_result_original_geometry[cell.source_csv_row] = (
                    cell.x,
                    cell.y,
                    cell.z,
                    cell.a,
                    cell.b,
                    cell.c,
                    cell.theta_x,
                    cell.theta_y,
                    cell.theta_z,
                )
                self._gallery_result_original_identity[cell.source_csv_row] = self._gallery_cell_identity(cell)
                self._gallery_source_row_frame_index[cell.source_csv_row] = time_index
        self._sequence_editable_cells_by_index = grouped
        cells = [(index, cell) for index, frame_cells in grouped.items() for cell in frame_cells]
        self._gallery_result_cells = cells
        self._gallery_result_frame_indices = tuple(sorted(index for index, frame_cells in grouped.items() if frame_cells))
        self._gallery_lineage_editable, self._gallery_lineage_reason = (
            self._detect_gallery_lineage_capability()
        )
        normalized_fields = {
            _normalized_csv_key(field) for field in self._gallery_result_csv_fieldnames
        }
        if "manuallineagelinked" in normalized_fields:
            self._manual_lineage_mode = self._gallery_lineage_editable = True
        self._lineage_columns_need_save = self._gallery_lineage_editable and not {
            "celltype",
            "cellage",
        }.issubset(normalized_fields)
        self._assign_gallery_lineage_ages()
        self._prepare_gallery_ring_cache()
        child_births: dict[tuple[str, str], int] = {}
        for time_index, cell in cells:
            if not cell.source_parent_id or not cell.source_node_id:
                continue
            key = (cell.source_parent_id, cell.source_node_id)
            child_births[key] = min(time_index, child_births.get(key, time_index))
        division_children: dict[tuple[int, str], set[str]] = {}
        for (parent_id, child_id), birth_index in child_births.items():
            division_children.setdefault((birth_index, parent_id), set()).add(child_id)
        divisions: dict[int, int] = {}
        for (time_index, _parent_id), child_ids in division_children.items():
            if len(child_ids) >= 2:
                divisions[time_index] = divisions.get(time_index, 0) + 1
        self._gallery_result_divisions_by_index = divisions
        self._sequence_selected_cell_by_index = {
            time_index: self._sequence_selected_cell_by_index.get(time_index, 0)
            for time_index, frame_cells in grouped.items() if frame_cells
        }
        self._load_sequence_editable_cells(self.current_volume_index)
        self._append_auto_log(
            "GT playback uses full resolution on demand with a bounded nearby-frame cache."
        )
        # Importing an unchanged source is the recovery baseline. Only a real
        # manual edit after this point should schedule a draft write.
        if not was_dirty:
            self._mark_initializer_saved(clear_recovery_draft=False)
        self.annotation_match_checkbox.blockSignals(True)
        self.annotation_match_checkbox.setChecked(False)
        self.annotation_match_checkbox.blockSignals(False)
        self._refresh_multi_frame_save_visibility()
        self._refresh_lineage_repair_ui()
        self._update_annotation_source_status()
        self._refresh_gt_visibility_button()
        self.sync_napari()
        if self._synced_review_window is not None:
            self._synced_review_window.refresh_cells()
        return added_count

    @staticmethod
    def _gallery_ring_fingerprint(cell: ManualCell) -> tuple[float, ...]:
        return (
            float(cell.x),
            float(cell.y),
            float(cell.z),
            float(cell.a),
            float(cell.b),
            float(cell.c),
            float(cell.theta_x),
            float(cell.theta_y),
            float(cell.theta_z),
        )

    def _gallery_frame_ring_paths(
        self,
        index: int,
        scale: tuple[float, float, float],
    ) -> tuple[tuple[np.ndarray, ...], ...]:
        frame_cells = self._sequence_editable_cells_by_index.get(int(index), [])
        fingerprints = tuple(self._gallery_ring_fingerprint(cell) for cell in frame_cells)
        normalized_scale = tuple(float(value) for value in scale)
        cached = self._gallery_ring_cache_by_index.get(int(index))
        if cached is not None and cached[0] == normalized_scale and cached[1] == fingerprints:
            # Plain dicts retain insertion order. Reinsert the hit so eviction
            # below behaves as a small LRU without another heavyweight cache.
            self._gallery_ring_cache_by_index.pop(int(index), None)
            self._gallery_ring_cache_by_index[int(index)] = cached
            return cached[2]
        rings_by_cell = tuple(
            tuple(
                make_cell_rings(
                    cell,
                    segments=BACKGROUND_RING_SEGMENTS,
                    rings_per_axis=BACKGROUND_RINGS_PER_AXIS,
                    radius_scale=1.0,
                    layer_scale_zyx=normalized_scale,
                )
            )
            for cell in frame_cells
        )
        self._gallery_ring_cache_by_index[int(index)] = (
            normalized_scale,
            fingerprints,
            rings_by_cell,
        )
        while len(self._gallery_ring_cache_by_index) > GALLERY_RING_CACHE_FRAMES:
            oldest_index = next(iter(self._gallery_ring_cache_by_index))
            self._gallery_ring_cache_by_index.pop(oldest_index, None)
        return rings_by_cell

    def _prepare_gallery_ring_cache(self) -> None:
        """Drop stale geometry; individual frames are built only when shown."""
        self._gallery_ring_cache_by_index.clear()

    def _warm_gallery_playback_cache(self) -> None:
        store = self._sequence_store
        if store is None or not self._gallery_result_frame_indices:
            return
        requested_indices = tuple(
            sorted({*self._gallery_result_frame_indices, int(self.current_volume_index)})
        )
        cached_count, required_bytes, safe_budget = store.prepare_gallery_playback_cache(
            requested_indices
        )
        if cached_count <= 0:
            self._append_auto_log(
                "GT playback keeps a moving raw frame cache because the full sequence needs "
                f"{required_bytes / (1024 ** 2):.0f} MB and safe RAM budget is "
                f"{safe_budget / (1024 ** 2):.0f} MB."
            )
            return
        generation = self._sequence_load_generation
        session = self._sequence_preview_session
        missing_indices = [index for index in requested_indices if store.peek(index) is None]
        self._gallery_cache_warm_pending = set(missing_indices)
        self._gallery_cache_warm_total = len(requested_indices)
        self._gallery_cache_warm_failures = 0
        if missing_indices:
            self.sequence_play_timer.stop()
            self.sequence_play_button.setText("Preparing...")
            self.sequence_play_button.setEnabled(False)
            self._update_sequence_frame_label()
        else:
            self._append_auto_log("Full resolution GT playback cache is already ready.")
            return
        for index in missing_indices:
            key = (generation, session, int(index))
            if key in self._pending_sequence_preview_loads:
                continue
            self._pending_sequence_preview_loads.add(key)
            self._gallery_cache_warm_thread_pool.start(
                _SequencePreviewLoadTask(
                    store,
                    generation,
                    session,
                    int(index),
                    self._sequence_preview_load_signals,
                )
            )
        self._append_auto_log(
            f"Preparing {cached_count} full resolution GT frames in RAM, "
            f"about {required_bytes / (1024 ** 2):.0f} MB without downsampling."
        )

    def _store_sequence_editable_cells(self) -> None:
        if self._gallery_result_source is None:
            return
        self._sequence_editable_cells_by_index[self.current_volume_index] = self.cells
        self._sequence_selected_cell_by_index[self.current_volume_index] = self.selected_index

    def _load_sequence_editable_cells(self, index: int) -> None:
        if self._gallery_result_source is None:
            return
        self._stop_control_drag()
        self._set_cell_rotation_mode(False, show_feedback=False)
        self.cells = self._sequence_editable_cells_by_index.setdefault(int(index), [])
        selected = self._sequence_selected_cell_by_index.get(int(index), 0 if self.cells else -1)
        # Keep the same Napari Shapes layer alive while playing. Replacing its
        # small data array is much cheaper than deleting and recreating a GPU
        # backed layer for every frame.
        self._mark_background_rings_dirty()
        self._reload_list(select=selected, refresh=False)

    def _set_gallery_ground_truth(
        self,
        points_tzyx: np.ndarray,
        node_ids: np.ndarray,
        source: Path,
    ) -> None:
        points = np.asarray(points_tzyx, dtype=np.float32)
        ids = np.asarray(node_ids, dtype=np.uint64)
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(f"Ground truth centers must have TZYX coordinates, found {points.shape}.")
        if len(points) != len(ids):
            raise ValueError("Ground truth centers and node ids have different lengths.")
        self._gallery_gt_points_tzyx = points
        self._gallery_gt_node_ids = ids
        self._gallery_gt_source = Path(source).expanduser().resolve(strict=False)
        self._gt_annotation_visible = True
        if hasattr(self, "annotation_source_path"):
            self.annotation_source_path.setText(str(self._gallery_gt_source))
            self.annotation_source_path.setToolTip(str(self._gallery_gt_source))
        self._update_annotation_source_status()
        self._refresh_gt_visibility_button()
        self._sync_gallery_ground_truth_layer()

    def _sync_gallery_ground_truth_layer(self) -> None:
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        if not len(self._gallery_gt_points_tzyx):
            if GALLERY_GT_LAYER_NAME in layers:
                self._remove_napari_layer(GALLERY_GT_LAYER_NAME)
            return
        if not self._gt_annotation_visible:
            if GALLERY_GT_LAYER_NAME in layers:
                self._set_layer_attr_if_changed(
                    layers[GALLERY_GT_LAYER_NAME],
                    "visible",
                    False,
                )
            return

        points = self._gallery_gt_points_tzyx
        node_ids = self._gallery_gt_node_ids
        if self._sequence_preview_visible and self._sequence_preview_frame_index is not None:
            frame = int(self._sequence_preview_frame_index)
            mask = np.rint(points[:, 0]).astype(np.int64) == frame
            points = points[mask].copy()
            node_ids = node_ids[mask]
            dims = getattr(self.napari_viewer, "dims", None)
            current_step = tuple(getattr(dims, "current_step", ()))
            if len(current_step) >= 4 and len(points):
                points[:, 0] = float(current_step[0])

        scale = (1.0, *self._layer_scale())
        center_opacity = float(getattr(self, "_center_point_opacity", 0.94))
        center_size = float(self._center_point_size_value())
        face_color = np.asarray((1.0, 0.05, 0.05, center_opacity), dtype=float)
        if GALLERY_GT_LAYER_NAME in layers:
            layer = layers[GALLERY_GT_LAYER_NAME]
            self._set_layer_attr_if_changed(layer, "visible", True)
            current = np.asarray(layer.data)
            if current.shape != points.shape or not np.array_equal(current, points):
                layer.data = points
                layer.features = {"node_id": node_ids}
            self._set_layer_attr_if_changed(layer, "scale", scale)
            self._set_layer_attr_if_changed(layer, "size", center_size)
            self._set_layer_attr_if_changed(layer, "face_color", face_color)
            self._raise_interaction_point_layers()
            return

        border_color = np.asarray((1.0, 1.0, 1.0, center_opacity), dtype=float)
        kwargs = {
            "name": GALLERY_GT_LAYER_NAME,
            "size": center_size,
            "face_color": face_color,
            "border_color": border_color,
            "border_width": 0.12,
            "scale": scale,
            "features": {"node_id": node_ids},
        }
        try:
            layer = self.napari_viewer.add_points(points, **kwargs)
        except TypeError:
            kwargs.pop("border_color", None)
            kwargs.pop("border_width", None)
            kwargs["edge_color"] = border_color
            kwargs["edge_width"] = 0.12
            layer = self.napari_viewer.add_points(points, **kwargs)
        layer.editable = False
        self._set_layer_mode(layer, "pan_zoom")
        self._set_layer_attr_if_changed(layer, "blending", "translucent_no_depth")
        self._raise_interaction_point_layers()

    def _build_sequence_volume(self, store: TiffSequenceStore, first_volume: np.ndarray):
        if len(store.paths) == 1:
            return first_volume
        try:
            import dask.array as da
            from dask import delayed
        except Exception as exc:
            raise RuntimeError("Loading a TIFF folder requires the dask package.") from exc

        frames = []
        for index in range(len(store.paths)):
            delayed_frame = delayed(store.load, pure=False)(index)
            frames.append(da.from_delayed(delayed_frame, shape=store.shape, dtype=store.dtype))
        return da.stack(frames, axis=0)

    def _load_sequence_frame(self, index: int) -> np.ndarray:
        if self._sequence_store is None:
            raise RuntimeError("The TIFF sequence is not initialized.")
        return self._sequence_store.load(index)

    def _configure_sequence_controls(self) -> None:
        count = len(self.volume_paths)
        self.sequence_slider.blockSignals(True)
        self.sequence_slider.setRange(0, max(0, count - 1))
        self.sequence_slider.set_frame_numbers(
            [
                _frame_number_from_path(path, index)
                for index, path in enumerate(self.volume_paths)
            ]
        )
        self.sequence_slider.setValue(min(self.current_volume_index, max(0, count - 1)))
        self.sequence_slider.blockSignals(False)
        is_2d = bool(
            self.napari_viewer is not None
            and int(getattr(self.napari_viewer.dims, "ndisplay", 3)) == 2
        )
        expanded = not hasattr(self, "sequence_overlay_toggle") or bool(
            self.sequence_overlay_toggle.isChecked()
        )
        self.sequence_controls.setVisible(expanded and (count > 1 or is_2d))
        self._sync_sequence_native_glass()
        if hasattr(self, "sequence_overlay_toggle"):
            self.sequence_overlay_toggle.setVisible(count > 1 or is_2d)
            self.viewer_host.position_bottom_overlay_widgets()
            self._schedule_voxel_panel_resize()
        self.sequence_play_button.setEnabled(count > 1)
        self.sequence_previous_button.setEnabled(count > 1)
        self.sequence_next_button.setEnabled(count > 1)
        if self._sequence_playback_active:
            self.sequence_play_button.set_playback_state("pause")
        elif self._sequence_restore_request is not None:
            self.sequence_play_button.set_playback_state("loading")
        else:
            self.sequence_play_button.set_playback_state("play")
        self._update_sequence_frame_label()

    def _update_sequence_frame_label(self) -> None:
        count = len(self.volume_paths)
        if count == 0:
            self.sequence_frame_label.setText("No TIFF frames")
            return
        index = min(max(0, self.current_volume_index), count - 1)
        status = ""
        if self._sequence_restore_request is not None:
            status = "   Loading full frame"
        elif self._gallery_cache_warm_pending:
            ready = max(0, self._gallery_cache_warm_total - len(self._gallery_cache_warm_pending))
            status = f"   Preparing GT cache {ready}/{self._gallery_cache_warm_total}"
        elif self._sequence_playback_active:
            status = "   Smooth preview"
        frame_number = _frame_number_from_path(self.volume_paths[index], index)
        label = f"Frame {frame_number}   {self.volume_paths[index].name}{status}"
        self.sequence_frame_label.setText(label)
        self.sequence_slider.setToolTip(label)
        self.sequence_slider.setAccessibleName(label)
        self.sequence_slider.update()
        self.sequence_previous_button.setEnabled(index > 0)
        self.sequence_next_button.setEnabled(index < count - 1)

    def step_sequence_backward(self) -> None:
        if self.current_volume_index <= 0:
            return
        self._on_sequence_slider_changed(self.current_volume_index - 1)

    def step_sequence_forward(self) -> None:
        if not self.volume_paths or self.current_volume_index >= len(self.volume_paths) - 1:
            return
        self._on_sequence_slider_changed(self.current_volume_index + 1)

    def _on_sequence_slider_changed(self, index: int) -> None:
        store = self._sequence_store
        if (
            self._sequence_playback_active
            and self.sequence_slider.isSliderDown()
            and store is not None
            and store.preview_enabled
        ):
            self.sequence_play_timer.stop()
            self._sequence_preview_session += 1
            self._sequence_preview_thread_pool.clear()
            self._pending_sequence_preview_loads.clear()
            self._sequence_preview_waiting_index = None
        try:
            self.set_sequence_index(index)
        except Exception as exc:
            self.sequence_slider.blockSignals(True)
            self.sequence_slider.setValue(self.current_volume_index)
            self.sequence_slider.blockSignals(False)
            path = self.volume_paths[index] if 0 <= index < len(self.volume_paths) else (self.volume_source_path or Path("."))
            self._show_tiff_load_error(path, exc)
            self._stop_sequence_playback()

    def _on_sequence_slider_released(self) -> None:
        if (
            self._sequence_playback_active
            and self._sequence_preview_waiting_index is None
            and not self.sequence_play_timer.isActive()
        ):
            self.sequence_play_timer.start()

    def set_sequence_index(self, index: int) -> None:
        if not self.volume_paths:
            return
        target = min(max(0, int(index)), len(self.volume_paths) - 1)
        if target != self.current_volume_index and not self._resolve_pending_auto_result(
            "opening another frame"
        ):
            self.sequence_slider.blockSignals(True)
            self.sequence_slider.setValue(self.current_volume_index)
            self.sequence_slider.blockSignals(False)
            self.sequence_slider._position_value_bubble()
            self._sync_napari_time_step(self.current_volume_index)
            self._stop_sequence_playback()
            return
        pending_segmentation_jump = self._pending_segmentation_jump
        if pending_segmentation_jump is not None and pending_segmentation_jump[1] != target:
            self._pending_segmentation_jump = None
        if self._sequence_preview_visible and not self._sequence_playback_active:
            self._sequence_preview_session += 1
            self._sequence_restore_request = None
            self._set_sequence_preview_visible(False)
            self.sequence_play_button.setText("Play")
        if target != self.current_volume_index:
            self._stop_control_drag()
            self._store_sequence_editable_cells()
            if self._initializer_dirty_pending:
                self._flush_initializer_recovery_draft(force=True)
            # A 3D prototype mask belongs to exactly one source TIFF. Keeping
            # it visible after a sequence step would present stale topology as
            # if it came from the new frame.
            self._clear_fine_topology_layer()
            self.current_volume_index = target
            self.volume_path = self.volume_paths[target]
            self.frame_spin.setValue(_frame_number_from_path(self.volume_path, target))
            self._cached_base.clear()
            z, y, x = self._sequence_shape or self.volume.shape
            for spin, maximum in ((self.x_spin, x - 1), (self.y_spin, y - 1), (self.z_spin, z - 1)):
                spin.setMaximum(max(1, maximum))
            self._load_sequence_editable_cells(target)
        elif (
            self._gallery_result_source is not None
            and self.cells is not self._sequence_editable_cells_by_index.get(target)
        ):
            self._load_sequence_editable_cells(target)

        self._sync_idle_resources()
        store = self._sequence_store
        if (
            self._sequence_playback_active
            and store is not None
            and store.preview_enabled
        ):
            cached_preview = self._request_sequence_preview(target)
            if cached_preview is not None:
                self._show_sequence_preview_frame(target, cached_preview)
                self._sequence_preview_waiting_index = None
            else:
                self._sequence_preview_waiting_index = target
                self.sequence_play_timer.stop()
            self._prefetch_sequence_previews(target)
        else:
            self._request_sequence_frame(target)

        self.sequence_slider.blockSignals(True)
        self.sequence_slider.setValue(target)
        self.sequence_slider.blockSignals(False)
        self.sequence_slider._position_value_bubble()
        self._update_sequence_frame_label()
        self._sync_segmentation_ground_truth_layer()
        if (
            not self._sequence_preview_visible
            and (store is None or not store.preview_enabled)
        ):
            self._sync_napari_time_step(target)
        self._schedule_recent_tiff_position_save()

    def _request_sequence_frame(self, index: int) -> None:
        if self._sequence_store is None:
            return
        cached = self._sequence_store.peek(index)
        if cached is not None:
            self._accept_loaded_sequence_frame(self._sequence_load_generation, index, cached)
            return
        self._requested_sequence_index = index
        self._sequence_frame_request_timer.start()

    def _start_requested_sequence_frame_load(self) -> None:
        index = self._requested_sequence_index
        self._requested_sequence_index = None
        if index is None or index != self.current_volume_index or self._sequence_store is None:
            return
        cached = self._sequence_store.peek(index)
        if cached is not None:
            self._accept_loaded_sequence_frame(self._sequence_load_generation, index, cached)
            return
        key = (self._sequence_load_generation, index)
        if key in self._pending_sequence_loads:
            return
        self._pending_sequence_loads.add(key)
        task = _SequenceFrameLoadTask(
            self._sequence_store,
            self._sequence_load_generation,
            index,
            self._sequence_load_signals,
        )
        self._sequence_thread_pool.start(task)

    @QtCore.pyqtSlot(int, int, object, object)
    def _on_sequence_frame_loaded(self, generation: int, index: int, volume: object, error: object) -> None:
        self._pending_sequence_loads.discard((generation, index))
        if generation != self._sequence_load_generation:
            return
        if error is not None:
            if index == self.current_volume_index:
                if self._pending_segmentation_jump is not None and (
                    self._pending_segmentation_jump[:2] == (generation, index)
                ):
                    self._pending_segmentation_jump = None
                failed_path = self.volume_paths[index]
                self._auto_detect_after_sequence_restore = False
                if hasattr(self, "auto_detect_button"):
                    self.auto_detect_button.setEnabled(True)
                self._sequence_restore_request = None
                self._stop_sequence_playback(restore_full=False)
                self._restore_loaded_sequence_index()
                self._show_tiff_load_error(failed_path, error if isinstance(error, Exception) else RuntimeError(str(error)))
            return
        if isinstance(volume, np.ndarray):
            self._accept_loaded_sequence_frame(generation, index, volume)

    def _accept_loaded_sequence_frame(self, generation: int, index: int, volume: np.ndarray) -> None:
        if generation != self._sequence_load_generation or index != self.current_volume_index:
            return
        if self._sequence_store is not None:
            self._sequence_store.remember_preview(index, volume)
        self.volume = volume
        self._loaded_volume_index = index
        self._cached_base.clear()
        self._apply_pending_segmentation_jump_safely(generation, index)
        self._sync_segmentation_ground_truth_layer()
        volume_layer = self._napari_volume_layer()
        if volume_layer is not None and not self._sequence_preview_visible:
            self._set_layer_attr_if_changed(
                volume_layer,
                "contrast_limits",
                self._volume_contrast_limits,
            )
        if hasattr(self, "xy_canvas"):
            self.xy_canvas.set_bgr(self._render_plane("xy"))
            self.xz_canvas.set_bgr(self._render_plane("xz"))
            self.yz_canvas.set_bgr(self._render_plane("yz"))

        restore_request = self._sequence_restore_request
        if (
            restore_request is not None
            and restore_request
            == (generation, self._sequence_preview_session, index)
            and not self._sequence_playback_active
        ):
            self._sequence_restore_request = None
            self._set_sequence_preview_visible(False)
            if volume_layer is not None:
                self._set_layer_attr_if_changed(
                    volume_layer,
                    "contrast_limits",
                    self._volume_contrast_limits,
                )
            self._sync_napari_time_step(index)
            self.sequence_play_button.setText("Play")
            self._update_sequence_frame_label()
            if self._auto_detect_after_sequence_restore:
                self._auto_detect_after_sequence_restore = False
                if hasattr(self, "auto_detect_button"):
                    self.auto_detect_button.setEnabled(True)
                QtCore.QTimer.singleShot(0, self.run_auto_detect_cells)
        elif not self._sequence_preview_visible:
            self._sync_napari_time_step(index)

        if (
            self._sequence_playback_active
            and not self._sequence_preview_visible
            and self._sequence_preview_waiting_index == index
        ):
            self._sequence_preview_waiting_index = None
            self.sequence_play_timer.start()

    def _restore_loaded_sequence_index(self) -> None:
        if not self.volume_paths:
            return
        index = min(max(0, self._loaded_volume_index), len(self.volume_paths) - 1)
        self.current_volume_index = index
        self.volume_path = self.volume_paths[index]
        self.frame_spin.setValue(_frame_number_from_path(self.volume_path, index))
        self.sequence_slider.blockSignals(True)
        self.sequence_slider.setValue(index)
        self.sequence_slider.blockSignals(False)
        self.sequence_slider._position_value_bubble()
        self._update_sequence_frame_label()
        self._sync_napari_time_step(index)
        self._sync_segmentation_ground_truth_layer()

    def _sync_napari_time_step(self, index: int) -> None:
        if (
            self.napari_viewer is None
            or self._syncing_sequence_step
            or self._sequence_preview_visible
            or len(self.volume_paths) <= 1
        ):
            return
        dims = getattr(self.napari_viewer, "dims", None)
        if dims is None or len(getattr(dims, "current_step", ())) < 4:
            return
        if int(round(float(dims.current_step[0]))) == int(index):
            return
        self._syncing_sequence_step = True
        try:
            volume_layer = self._napari_volume_layer()
            if volume_layer is not None:
                self._lock_napari_auto_contrast(volume_layer)
            dims.set_current_step(0, int(index))
        finally:
            self._syncing_sequence_step = False

    def _connect_napari_time_axis(self) -> None:
        if self.napari_viewer is None or self._napari_dims_event_viewer is self.napari_viewer:
            return
        self.napari_viewer.dims.events.current_step.connect(self._on_napari_current_step_changed)
        self._napari_dims_event_viewer = self.napari_viewer

    def _on_napari_current_step_changed(self, event=None) -> None:
        self._sync_slice_slider_from_napari()
        if (
            self._syncing_sequence_step
            or self._sequence_dataset_loading
            or self._sequence_preview_visible
            or self.napari_viewer is None
            or len(self.volume_paths) <= 1
        ):
            return
        current_step = tuple(getattr(self.napari_viewer.dims, "current_step", ()))
        if len(current_step) < 4:
            return
        index = min(max(0, int(round(float(current_step[0])))), len(self.volume_paths) - 1)
        if index == self.current_volume_index:
            return
        try:
            self.set_sequence_index(index)
        except Exception as exc:
            path = self.volume_paths[index]
            self._show_tiff_load_error(path, exc)
            self._sync_napari_time_step(self.current_volume_index)
            self._stop_sequence_playback()

    def toggle_sequence_playback(self) -> None:
        if len(self.volume_paths) <= 1:
            self._stop_sequence_playback()
            return
        if self._sequence_playback_active:
            self._stop_sequence_playback()
            return

        self._auto_detect_after_sequence_restore = False
        if hasattr(self, "auto_detect_button"):
            self.auto_detect_button.setEnabled(True)
        self._sequence_preview_session += 1
        self._sequence_restore_request = None
        self._sequence_preview_waiting_index = None
        self._sequence_frame_request_timer.stop()
        self._requested_sequence_index = None
        self._sequence_preview_thread_pool.clear()
        self._pending_sequence_preview_loads.clear()
        self._sequence_playback_active = True
        self._sync_idle_resources()
        self.sequence_play_button.setText("Pause")
        store = self._sequence_store
        if store is not None and store.preview_enabled:
            current_preview = self._request_sequence_preview(self.current_volume_index)
            if current_preview is None:
                self._sequence_preview_waiting_index = self.current_volume_index
            else:
                self._show_sequence_preview_frame(
                    self.current_volume_index,
                    current_preview,
                )
            self._prefetch_sequence_previews(self.current_volume_index)
            if self._sequence_preview_waiting_index is None:
                self.sequence_play_timer.start()
        else:
            self.sequence_play_timer.start()
        self._update_sequence_frame_label()

    def _advance_sequence_playback(self) -> None:
        if len(self.volume_paths) <= 1:
            self._stop_sequence_playback()
            return
        target = self._next_sequence_playback_index(self.current_volume_index)
        store = self._sequence_store
        if self._sequence_preview_visible and store is not None:
            cached_preview = store.peek_preview(target)
            if cached_preview is None:
                self.sequence_play_timer.stop()
                self._sequence_preview_waiting_index = target
                self._request_sequence_preview(target)
                return
        elif store is not None and store.peek(target) is None:
            self.sequence_play_timer.stop()
            self._sequence_preview_waiting_index = target
        self._on_sequence_slider_changed(target)

    def _next_sequence_playback_index(self, index: int) -> int:
        review_frames = self._gallery_result_frame_indices
        if review_frames:
            for candidate in review_frames:
                if candidate > int(index):
                    return candidate
            return review_frames[0]
        return (int(index) + 1) % len(self.volume_paths)

    def _stop_sequence_playback(self, *, restore_full: bool = True) -> None:
        self.sequence_play_timer.stop()
        self._sequence_playback_active = False
        self._sync_idle_resources()
        self._sequence_preview_session += 1
        self._sequence_preview_waiting_index = None
        self._sequence_preview_thread_pool.clear()
        self._pending_sequence_preview_loads.clear()

        if restore_full and self._sequence_preview_visible and self._sequence_store is not None:
            request = (
                self._sequence_load_generation,
                self._sequence_preview_session,
                self.current_volume_index,
            )
            self._sequence_restore_request = request
            self.sequence_play_button.setText("Loading...")
            self._request_sequence_frame(self.current_volume_index)
        else:
            self._sequence_restore_request = None
            self._set_sequence_preview_visible(False)
            self.sequence_play_button.setText("Play")
        self._update_sequence_frame_label()

    def _request_sequence_preview(self, index: int) -> np.ndarray | None:
        store = self._sequence_store
        if store is None or not store.preview_enabled:
            return None
        cached = store.peek_preview(index)
        if cached is not None:
            return cached
        key = (
            self._sequence_load_generation,
            self._sequence_preview_session,
            int(index),
        )
        if key not in self._pending_sequence_preview_loads:
            self._pending_sequence_preview_loads.add(key)
            task = _SequencePreviewLoadTask(
                store,
                key[0],
                key[1],
                key[2],
                self._sequence_preview_load_signals,
            )
            self._sequence_preview_thread_pool.start(task)
        return None

    def _prefetch_sequence_previews(self, index: int) -> None:
        store = self._sequence_store
        count = len(self.volume_paths)
        if (
            store is None
            or not store.preview_enabled
            or count <= 1
            or not self._sequence_playback_active
        ):
            return
        if self._gallery_result_frame_indices:
            review_frames = self._gallery_result_frame_indices
            start = self._next_sequence_playback_index(index)
            start_position = review_frames.index(start)
            candidates = [
                review_frames[(start_position + offset) % len(review_frames)]
                for offset in range(min(SEQUENCE_PREVIEW_PREFETCH_COUNT, len(review_frames)))
            ]
        else:
            limit = min(SEQUENCE_PREVIEW_PREFETCH_COUNT, count - 1)
            candidates = [
                (int(index) + offset) % count
                for offset in range(1, limit + 1)
            ]
        for candidate in candidates:
            if candidate != int(index):
                self._request_sequence_preview(candidate)

    @QtCore.pyqtSlot(int, int, int, object, object)
    def _on_sequence_preview_loaded(
        self,
        generation: int,
        session: int,
        index: int,
        volume: object,
        error: object,
    ) -> None:
        self._pending_sequence_preview_loads.discard((generation, session, index))
        if index in self._gallery_cache_warm_pending:
            if error is not None:
                self._gallery_cache_warm_failures += 1
            self._gallery_cache_warm_pending.discard(index)
            if not self._gallery_cache_warm_pending:
                self.sequence_play_button.setEnabled(len(self.volume_paths) > 1)
                if not self._sequence_playback_active:
                    self.sequence_play_button.setText("Play")
                if self._gallery_cache_warm_failures:
                    self._append_auto_log(
                        f"GT cache preparation finished with {self._gallery_cache_warm_failures} "
                        "frame read errors. Playback will retry those frames when needed."
                    )
                else:
                    self._append_auto_log("Full resolution GT playback cache is ready.")
            self._update_sequence_frame_label()
        if (
            generation != self._sequence_load_generation
            or session != self._sequence_preview_session
        ):
            return
        if error is not None:
            if self._sequence_playback_active and self._sequence_preview_waiting_index == index:
                failed_path = self.volume_paths[index]
                self._stop_sequence_playback()
                self._show_tiff_load_error(
                    failed_path,
                    error if isinstance(error, Exception) else RuntimeError(str(error)),
                )
            return
        if not isinstance(volume, np.ndarray) or not self._sequence_playback_active:
            return
        if self._sequence_preview_waiting_index == index:
            if index != self.current_volume_index:
                self.set_sequence_index(index)
            else:
                self._show_sequence_preview_frame(index, volume)
            self._sequence_preview_waiting_index = None
            self._prefetch_sequence_previews(index)
            self.sequence_play_timer.start()

    def _apply_tif_voxel_size_if_available(self, path: Path) -> None:
        spins = {"x": self.voxel_x, "y": self.voxel_y, "z": self.voxel_z}
        current_values = tuple(float(spins[axis].value()) for axis in ("x", "y", "z"))
        complete_manual_override = self._manual_voxel_axes == {"x", "y", "z"}
        manual_override = current_values if complete_manual_override else None
        selected_values, resolution_mode = resolve_tiff_voxel_size(
            path,
            manual_override=manual_override,
        )
        for axis in ("x", "y", "z"):
            value, _note = selected_values[axis]
            spins[axis].setValue(value)
        if resolution_mode == "manual":
            self._voxel_scale_origin = "manual"
        else:
            self._voxel_scale_origin = "automatic"
            self._manual_voxel_axes.clear()
        self._log_voxel_resolution(path, selected_values, resolution_mode)

        if hasattr(self, "voxel_status"):
            data_note = ""
            if self.volume is not None:
                low, high = native_contrast_limits(self.volume)
                dtype = self.volume.dtype
                bit_depth = dtype.itemsize * 8 if np.issubdtype(dtype, np.integer) else None
                dtype_text = f"{dtype} {bit_depth}-bit" if bit_depth else str(dtype)
                data_note = (
                    f"TIFF data: {dtype_text}, shape={tuple(self.volume.shape)}, "
                    f"range={low:.4g}-{high:.4g}. "
                )
            source_notes = [selected_values[axis][1] for axis in ("x", "y", "z")]
            if resolution_mode == "manual":
                prefix = "Incomplete TIFF calibration. Using the complete manual override: "
            else:
                prefix = "Auto selected complete XYZ calibration: "
            self.voxel_status.setText(data_note + prefix + ", ".join(source_notes))

    def _on_voxel_value_changed(self, axis: str, _value: float) -> None:
        self._manual_voxel_axes.add(axis)
        self._voxel_scale_origin = (
            "manual" if self._manual_voxel_axes == {"x", "y", "z"} else "partial manual"
        )
        self.refresh_views()

    def choose_output_dir(self) -> None:
        path = choose_directory(
            self,
            "Choose output folder",
            "initializer_output",
            self.output_dir.text(),
        )
        if path:
            self.output_dir.setText(path)

    def choose_initial_csv(self) -> None:
        path = choose_open_file(
            self,
            "Import Initial CSV for 3D Review",
            "initializer_csv",
            None,
            "CSV files (*.csv);;All files (*)",
        )
        if not path:
            return
        self.load_initial_csv(Path(path))

    def choose_auto_config(self) -> None:
        config_root = self._cell_lumen_config_root()
        path = choose_open_file(
            self,
            "Choose Cell Lumen config",
            "cell_lumen_config",
            config_root,
            "YAML files (*.yaml *.yml);;All files (*)",
        )
        if path:
            self._set_auto_detect_config_path(Path(path))

    def _cell_lumen_config_root(self) -> Path:
        default_path = self._cell_lumen_runtime.default_config.resolve(strict=False)
        for parent in (default_path.parent, *default_path.parents):
            if parent.name.casefold() == "config":
                return parent
        fallback = paths.cpp_root() / "config"
        return fallback if fallback.is_dir() else default_path.parent

    def _set_annotation_source_path(self, path: Path, *, persist: bool = True) -> None:
        resolved = path.expanduser().resolve(strict=False)
        remember_path_parent("reference_annotations", resolved)
        self._annotation_source = resolved
        if hasattr(self, "annotation_source_path"):
            self.annotation_source_path.setText(str(resolved))
            self.annotation_source_path.setToolTip(str(resolved))
        if persist:
            self.settings.setValue(DROSOPHILA_ANNOTATION_SETTINGS_KEY, str(resolved))
            self.settings.sync()
        self._update_annotation_source_status()

    def _unload_annotation_source(self, *, clear_saved_path: bool = True) -> None:
        """Discard the old GT only when its CSV is replaced or dataset changes."""

        self._stop_sequence_playback(restore_full=False)
        self._clear_gallery_result_cells()
        self._clear_segmentation_ground_truth()
        self.cells.clear()
        self.selected_index = -1
        self.cell_list.clear()
        self._mark_background_rings_dirty()
        self._annotation_source = None
        self.annotation_source_path.clear()
        self.annotation_source_path.setToolTip("")
        self.annotation_match_checkbox.blockSignals(True)
        self.annotation_match_checkbox.setChecked(False)
        self.annotation_match_checkbox.blockSignals(False)
        self._gt_annotation_visible = True
        if clear_saved_path:
            self.settings.remove(DROSOPHILA_ANNOTATION_SETTINGS_KEY)
            self.settings.sync()
        self._update_annotation_source_status()
        self._refresh_gt_visibility_button()
        self.sync_napari()

    def close_annotation_source(self) -> None:
        """Toggle GT drawing without unloading its CSV data or unsaved edits."""

        if (
            self._gallery_result_source is None
            and not len(self._gallery_gt_points_tzyx)
            and self._segmentation_gt_source is None
        ):
            self._refresh_gt_visibility_button()
            return
        self._gt_annotation_visible = not self._gt_annotation_visible
        self._refresh_gt_visibility_button()
        self._mark_background_rings_dirty()
        self._sync_gallery_ground_truth_layer()
        self._sync_segmentation_ground_truth_layer()
        self._sync_napari_cells()

    def _refresh_gt_visibility_button(self) -> None:
        if not hasattr(self, "close_annotation_source_button"):
            return
        has_gt = (
            self._gallery_result_source is not None
            or bool(len(self._gallery_gt_points_tzyx))
            or self._segmentation_gt_source is not None
        )
        visible = has_gt and self._gt_annotation_visible
        self.close_annotation_source_button.setEnabled(has_gt)
        self.close_annotation_source_button.setText("Close GT" if visible else "Show GT")
        action = "Hide imported GT drawing" if visible else "Show imported GT drawing"
        self.close_annotation_source_button.setToolTip(action)
        if hasattr(self, "overlay_gt_visibility_button"):
            self.overlay_gt_visibility_button.setEnabled(has_gt)
            self.overlay_gt_visibility_button.setText("Close GT" if visible else "Show GT")
            self.overlay_gt_visibility_button.setToolTip(action)
        self._sync_auto_detection_overlay()

    def _on_overlay_annotation_match_toggled(self, checked: bool) -> None:
        if not hasattr(self, "annotation_match_checkbox"):
            return
        self.annotation_match_checkbox.setChecked(bool(checked))

    def _sync_auto_detection_overlay(self) -> None:
        """Mirror Auto detection state without duplicating its data model."""

        if not hasattr(self, "overlay_auto_config_path"):
            return
        config_text = self.auto_config_path.text()
        self.overlay_auto_config_path.setText(config_text)
        self.overlay_auto_config_path.setToolTip(config_text)
        self.overlay_auto_config_status.setText(self.auto_config_status.text())
        self.overlay_auto_config_status.setToolTip(self.auto_config_status.toolTip())
        annotation_text = self.annotation_source_path.text()
        self.overlay_annotation_source_path.setText(annotation_text)
        self.overlay_annotation_source_path.setToolTip(annotation_text)
        self.overlay_annotation_status.setText(self.annotation_source_status.text())
        self.overlay_annotation_status.setToolTip(self.annotation_source_status.toolTip())
        self.overlay_annotation_match_checkbox.blockSignals(True)
        self.overlay_annotation_match_checkbox.setChecked(
            self.annotation_match_checkbox.isChecked()
        )
        self.overlay_annotation_match_checkbox.blockSignals(False)
        self.overlay_auto_detect_button.setText(self.auto_detect_button.text())
        self.overlay_auto_detect_button.setEnabled(self.auto_detect_button.isEnabled())
        self.overlay_clean_auto_button.setEnabled(self.clean_auto_button.isEnabled())
        self.overlay_auto_config_menu_button.setEnabled(
            self.auto_detect_config_button.isEnabled()
        )
        self._refresh_overlay_auto_detect_config_menu()
        self._schedule_voxel_panel_resize()

    def choose_annotation_source(self) -> None:
        current_text = self.annotation_source_path.text().strip()
        current = Path(current_text).expanduser() if current_text else None
        start_dir = (
            current
            if current is not None and current.is_dir()
            else current.parent
            if current is not None
            else DROSOPHILA_DEFAULT_ANNOTATION_SOURCE.parent
        )
        if not start_dir.is_dir():
            start_dir = DROSOPHILA_DEFAULT_ANNOTATION_SOURCE.parent
        paths = choose_open_files(
            self,
            "Choose reference annotations",
            "reference_annotations",
            start_dir,
            "Cell results or annotations (*.csv *.txt *.tif *.tiff);;All files (*)",
        )
        if paths and all(Path(path).suffix.lower() == ".csv" for path in paths):
            try:
                count = self.load_gallery_result_cells_csv([Path(path) for path in paths], append=True)
                self._clear_segmentation_ground_truth()
                if len(self._gallery_gt_points_tzyx):
                    # Clearing the old GEFF/reference overlay must not erase
                    # the editable CSV that was just successfully imported.
                    self._clear_gallery_ground_truth(clear_editable=False)
                self._set_annotation_source_path(self._gallery_result_source, persist=True)
                self._update_annotation_source_status()
                QtWidgets.QMessageBox.information(
                    self, "GT annotations loaded",
                    f"Added {count} cells. {len(self._gallery_csv_sources)} CSV files and "
                    f"{len(self._gallery_result_frame_indices)} annotated frames are loaded together.\n\n"
                    "Previous annotations and edits are kept. Move the timeline to see each frame's GT. "
                    "Selecting an already loaded CSV does not duplicate or replace it.",
                )
            except Exception as exc:
                self._log_napari_error("load_gallery_result_cells_csv", traceback.format_exc())
                QtWidgets.QMessageBox.warning(self, "Cannot load GT annotations", str(exc))
            return
        if len(paths) > 1:
            QtWidgets.QMessageBox.warning(self, "Choose annotation files", "Select multiple CSV files together, or one segmentation/reference file.")
            return
        if paths:
            chosen_path = Path(paths[0])
            segmentation_frame, _segmentation_z = self._segmentation_tiff_identity(
                chosen_path
            )
            if (
                chosen_path.suffix.lower() in TIFF_EXTENSIONS
                and (
                    segmentation_frame is not None
                    or chosen_path.parent.name.casefold() == "seg"
                )
            ):
                try:
                    count = self.load_segmentation_ground_truth(chosen_path)
                    frames = sorted(self._segmentation_gt_by_frame)
                    QtWidgets.QMessageBox.information(
                        self,
                        "Segmentation GT loaded",
                        f"Loaded {count} segmentation TIFF annotations for frames "
                        f"{', '.join(str(frame) for frame in frames)}.\n\n"
                        "Each 2D man_seg_FRAME_Z TIFF is drawn as a true zero-Z-thickness "
                        "outline on its exact raw slice. A multi-page man_seg_FRAME TIFF "
                        "is displayed as its full 3D label volume.",
                    )
                except Exception as exc:
                    self._log_napari_error("load_segmentation_ground_truth", traceback.format_exc())
                    QtWidgets.QMessageBox.warning(self, "Cannot load segmentation GT", str(exc))
                return
            self._clear_segmentation_ground_truth()
            if len(self._gallery_gt_points_tzyx):
                self._clear_gallery_ground_truth()
            if self._gallery_result_source is not None:
                self._unload_annotation_source()
            self._set_annotation_source_path(chosen_path, persist=True)
            if chosen_path.suffix.lower() == ".csv":
                try:
                    count = self.load_gallery_result_cells_csv(chosen_path)
                    frames = len(self._gallery_result_frame_indices)
                    QtWidgets.QMessageBox.information(
                        self,
                        "cells.csv loaded",
                        f"Loaded {count} cells across {frames} matched TIFF frames.\n\n"
                        "These cells now use the same editable centers, ellipsoid shells and controls "
                        "as Cell Initializer cells.",
                    )
                except Exception as exc:
                    self._log_napari_error("load_gallery_result_cells_csv", traceback.format_exc())
                    QtWidgets.QMessageBox.warning(self, "Cannot load cells.csv", str(exc))

    def _annotation_source_edited(self) -> None:
        text = self.annotation_source_path.text().strip()
        if text:
            self._set_annotation_source_path(Path(text), persist=True)
            if Path(text).suffix.lower() == ".csv" and self.volume_paths:
                try:
                    self.load_gallery_result_cells_csv(Path(text), append=True)
                    self._set_annotation_source_path(self._gallery_result_source, persist=True)
                except Exception as exc:
                    self._log_napari_error("load_gallery_result_cells_csv", traceback.format_exc())
                    QtWidgets.QMessageBox.warning(self, "Cannot load cells.csv", str(exc))
        else:
            self._unload_annotation_source()
            self._update_annotation_source_status()

    def _configure_annotation_source_for_dataset(self, path: Path) -> None:
        # Gallery cards and manually opened TIFF folders are independent datasets.
        # Never carry an editable CSV across this boundary or reload a saved path.
        if self.annotation_source_path.text().strip().lower().endswith(".csv"):
            self._unload_annotation_source()
        # Annotation matching is an optional review filter which deliberately
        # keeps only one detection per reference label.  Never enable it from a
        # dataset path: doing so hid valid Cell Lumen centers while the complete
        # FineShape label volume stayed visible, making models appear to have no
        # center.  Users may still opt in explicitly after selecting annotations.
        self.annotation_match_checkbox.blockSignals(True)
        self.annotation_match_checkbox.setChecked(False)
        self.annotation_match_checkbox.blockSignals(False)
        self._update_annotation_source_status()

    def _update_annotation_source_status(self) -> None:
        if not hasattr(self, "annotation_source_status"):
            self._sync_auto_detection_overlay()
            return
        if self._gallery_gt_source is not None and len(self._gallery_gt_points_tzyx):
            source = self._gallery_gt_source
            self.annotation_source_status.setText(
                f"Gallery GT centers · {len(self._gallery_gt_points_tzyx)} points · source: {source}"
            )
            self._sync_auto_detection_overlay()
            return
        if self._segmentation_gt_source is not None:
            frames = sorted(self._segmentation_gt_by_frame)
            self.annotation_source_status.setText(
                f"Segmentation TIFF GT · {len(frames)} annotated frames · "
                f"source: {self._segmentation_gt_source.parent}"
            )
            self._sync_auto_detection_overlay()
            return
        source_text = self.annotation_source_path.text().strip() if hasattr(self, "annotation_source_path") else ""
        if not source_text:
            self.annotation_source_status.setText("No reference annotation source selected")
            self._sync_auto_detection_overlay()
            return
        source_path = Path(source_text).expanduser()
        if source_path.suffix.lower() == ".csv":
            if self._gallery_result_source == source_path.resolve(strict=False) and self._gallery_result_cells:
                family_count = len(
                    {
                        cell.lineage_root_id
                        for _time_index, cell in self._gallery_result_cells
                        if cell.lineage_root_id
                    }
                )
                self.annotation_source_status.setText(
                    f"GT editable import · {len(self._gallery_csv_sources)} CSV files · {len(self._gallery_result_cells)} cells · "
                    f"{len(self._gallery_result_frame_indices)} TIFF frames · "
                    f"{family_count} lineage families · Cell Initializer controls"
                )
            elif not self.volume_paths:
                self.annotation_source_status.setText("cells.csv selected; open a TIFF sequence to draw it")
            elif not source_path.is_file():
                self.annotation_source_status.setText(f"cells.csv not found: {source_path}")
            else:
                self.annotation_source_status.setText("cells.csv selected; waiting to load the review layers")
            self._sync_auto_detection_overlay()
            return
        frame = self.frame_spin.value() if hasattr(self, "frame_spin") else 0
        segmentation_frame, _segmentation_z = self._segmentation_tiff_identity(source_path)
        if (
            segmentation_frame is not None
            or source_path.parent.name.casefold() == "seg"
        ):
            self.annotation_source_status.setText(
                "Segmentation TIFF sources are display GT only; TRA annotation matching "
                "is disabled for this source"
            )
            self._sync_auto_detection_overlay()
            return
        mask_path = resolve_annotation_mask_path(source_text, frame)
        if not self.annotation_match_checkbox.isChecked():
            self.annotation_source_status.setText("Annotation matching is off; all detections will remain available")
        elif mask_path.is_file():
            self.annotation_source_status.setText(
                f"Review filter enabled · frame mask {mask_path.name} · raw detector CSV stays unchanged"
            )
        else:
            self.annotation_source_status.setText(f"Frame annotation mask not found: {mask_path}")
        self._sync_auto_detection_overlay()

    def _annotation_matching_requested(self) -> bool:
        if (
            not hasattr(self, "annotation_match_checkbox")
            or not self.annotation_match_checkbox.isChecked()
            or self._segmentation_gt_source is not None
        ):
            return False
        source_text = self.annotation_source_path.text().strip()
        if not source_text:
            return False
        source_path = Path(source_text).expanduser()
        if source_path.suffix.lower() == ".csv":
            return False
        # SEG masks and TRA masks are distinct CTC annotation products. Even
        # a manually typed SEG path must never be resolved to a sibling
        # man_trackNNN.tif for nearest-detection filtering.
        segmentation_frame, _segmentation_z = InitialStateBuilder._segmentation_tiff_identity(
            source_path
        )
        return segmentation_frame is None and source_path.parent.name.casefold() != "seg"

    def _refresh_auto_detect_config_menu(self) -> None:
        candidates = self._auto_detect_config_candidates()
        menu = QtWidgets.QMenu(self.auto_detect_config_button)
        if not candidates:
            no_action = QtWidgets.QAction("No config files found", menu)
            no_action.setEnabled(False)
            menu.addAction(no_action)
        else:
            for config_path in candidates:
                action = QtWidgets.QAction(config_path.name, menu)
                action.setToolTip(str(config_path))
                action.triggered.connect(lambda checked=False, p=config_path: self._set_auto_detect_config_path(p))
                menu.addAction(action)
        menu.addSeparator()
        menu.addAction("Browse custom config...", self.choose_auto_config)
        self.auto_detect_config_button.setMenu(menu)
        self._refresh_overlay_auto_detect_config_menu()

    def _refresh_overlay_auto_detect_config_menu(self) -> None:
        if not hasattr(self, "overlay_auto_config_menu_button"):
            return
        menu = QtWidgets.QMenu(self.overlay_auto_config_menu_button)
        candidates = self._auto_detect_config_candidates()
        if not candidates:
            action = menu.addAction("No config files found")
            action.setEnabled(False)
        else:
            for config_path in candidates:
                action = menu.addAction(config_path.name)
                action.setToolTip(str(config_path))
                action.triggered.connect(
                    lambda checked=False, p=config_path: self._set_auto_detect_config_path(p)
                )
        menu.addSeparator()
        menu.addAction("Browse custom config...", self.choose_auto_config)
        self.overlay_auto_config_menu_button.setMenu(menu)

    def _auto_detect_config_candidates(self) -> list[Path]:
        seen = set[str]()
        ordered: list[Path] = []
        for config_path in (
            self._auto_detect_preset_config,
            *self._cell_lumen_runtime.preset_configs,
        ):
            resolved = config_path.expanduser().resolve()
            if resolved.exists() and str(resolved) not in seen:
                seen.add(str(resolved))
                ordered.append(resolved)
        for fallback in sorted(
            list(self._cell_lumen_runtime.default_config.parent.glob("*.yml"))
            + list(self._cell_lumen_runtime.default_config.parent.glob("*.yaml")),
            key=lambda p: p.name.lower(),
        ):
            resolved = fallback.resolve()
            if str(resolved) not in seen:
                seen.add(str(resolved))
                ordered.append(resolved)
        return ordered

    def _saved_auto_detect_config_path(self) -> Path:
        saved = str(self.settings.value(AUTO_CONFIG_SETTINGS_KEY, "")).strip()
        if saved:
            candidate = Path(saved).expanduser().resolve(strict=False)
            if candidate.is_file() and candidate.suffix.lower() in {".yaml", ".yml"}:
                return candidate
        return self._cell_lumen_runtime.default_config

    def _recent_auto_config_paths(self) -> list[Path]:
        raw = str(self.settings.value(AUTO_CONFIG_HISTORY_SETTINGS_KEY, "")).strip()
        try:
            saved = json.loads(raw) if raw else []
        except (TypeError, ValueError):
            saved = []
        paths: list[Path] = []
        for value in [str(self._auto_detect_preset_config), *saved]:
            path = Path(str(value)).expanduser().resolve(strict=False)
            if (
                path.is_file()
                and path.suffix.casefold() in {".yaml", ".yml"}
                and path not in paths
            ):
                paths.append(path)
        return paths[:8]

    def _remember_auto_config_path(self, path: Path) -> None:
        history = [path, *self._recent_auto_config_paths()]
        unique: list[Path] = []
        for candidate in history:
            if candidate not in unique:
                unique.append(candidate)
        self.settings.setValue(
            AUTO_CONFIG_HISTORY_SETTINGS_KEY,
            json.dumps([str(candidate) for candidate in unique[:8]], ensure_ascii=False),
        )

    def _set_auto_detect_config_path(self, path: Path) -> None:
        path = path.expanduser().resolve(strict=False)
        remember_path_parent("cell_lumen_config", path)
        self._auto_detect_preset_config = path
        self.auto_config_path.setText(str(path))
        self.auto_config_path.setToolTip(str(path))
        if path.is_file() and path.suffix.lower() in {".yaml", ".yml"}:
            self.settings.setValue(AUTO_CONFIG_SETTINGS_KEY, str(path))
            self._remember_auto_config_path(path)
            self.settings.sync()
            self.auto_config_path.set_paths(self._recent_auto_config_paths(), path)
        self._refresh_auto_detect_config_menu()
        if path.exists():
            self.auto_config_path.setStyleSheet("")
        else:
            self.auto_config_path.setStyleSheet("border-color: #e56b6b;")
        if hasattr(self, "auto_config_status"):
            self._update_auto_detect_config_status()
        self._sync_auto_detection_overlay()

    def _update_auto_detect_config_status(self) -> None:
        config_path = Path(self.auto_config_path.text()).expanduser()
        try:
            profile = inspect_auto_detection_config(config_path)
            fine_spec = fine_topology_prototype_spec(config_path)
        except Exception as exc:
            self.auto_config_status.setText("Invalid or unavailable YAML")
            self.auto_config_status.setToolTip(str(exc))
            self.auto_config_path.setStyleSheet("border-color: #e56b6b;")
            if self.auto_process is None or self.auto_process.state() == QtCore.QProcess.NotRunning:
                self.auto_detect_button.setText("Auto Detect(Cell Lumen)")
            self._sync_auto_detection_overlay()
            return

        self.auto_config_path.setStyleSheet("")
        if fine_spec is not None:
            self.auto_config_status.setText(
                f"Cell Lumen FineShape 3D · {fine_spec.name}"
            )
            self.auto_config_status.setToolTip(
                "Runs the unchanged Cell Lumen body detector first, then creates a separate "
                "body and protrusion mask for 3D visual review. The editable ellipsoid remains available."
            )
            idle_text = "Auto Detect FineShape 3D"
        elif profile.best_identity is not None:
            identity = profile.best_identity
            self.auto_config_status.setText(
                f"Biohub Best {identity.experiment} · sample {identity.sample} · full temporal frame"
            )
            self.auto_config_status.setToolTip(
                "Loads the matching frame from the verified frozen 0-99 Best candidate result. "
                "The multi-frame Python stages are not misreported as a single-frame C++ run."
            )
            idle_text = "Load Best Pipeline Frame"
        elif profile.has_biophysics_constraints:
            self.auto_config_status.setText(
                "HighRecall Cell Lumen + Biological and Physical Constraints"
            )
            self.auto_config_status.setToolTip(
                "Runs the C++ high recall candidate generator, then applies the "
                "rolling biological and physical constraints. Ground truth is not read."
            )
            idle_text = "Auto Detect + Biophysical Rules"
        elif profile.has_cpp_runtime:
            self.auto_config_status.setText("Cell Lumen C++ · current TIFF frame")
            self.auto_config_status.setToolTip(str(profile.path))
            idle_text = "Auto Detect(Cell Lumen)"
        else:
            self.auto_config_status.setText("Multi-frame pipeline YAML · no standalone C++ config")
            self.auto_config_status.setToolTip(
                "This YAML must be handled by its Python sequence pipeline, not --cell-lumen."
            )
            idle_text = "Run Pipeline Frame"
        if self.auto_process is None or self.auto_process.state() == QtCore.QProcess.NotRunning:
            self.auto_detect_button.setText(idle_text)
        self._sync_auto_detection_overlay()

    def run_auto_detect_cells(self) -> None:
        if self.volume is None or self.volume_path is None:
            QtWidgets.QMessageBox.warning(self, "No frame", "Open one TIFF frame before running auto detection.")
            return
        if self.auto_process is not None and self.auto_process.state() != QtCore.QProcess.NotRunning:
            QtWidgets.QMessageBox.information(self, "Auto detection running", "Cell Lumen is already running.")
            return
        if self._sequence_playback_active or self._sequence_preview_visible:
            self._stop_sequence_playback()
            if self._sequence_restore_request is not None:
                self._auto_detect_after_sequence_restore = True
                self.auto_detect_button.setEnabled(False)
                self.auto_detect_button.setText("Loading full frame...")
                return

        config_path = Path(self.auto_config_path.text()).expanduser()
        if not config_path.exists():
            QtWidgets.QMessageBox.critical(self, "Config missing", f"Cannot find the Cell Lumen config:\n{config_path}")
            return

        try:
            profile = inspect_auto_detection_config(config_path)
            fine_spec = fine_topology_prototype_spec(config_path)
        except Exception as exc:
            self._show_auto_detection_error("Invalid Cell Lumen config", str(exc))
            return
        if not self._resolve_pending_auto_result("running auto detection again"):
            return

        frame = self.frame_spin.value()
        dataset = infer_dataset_name(self.volume_source_path or self.volume_path)
        config_name = config_path.stem
        output_type = "fine_shape" if fine_spec is not None else "cell_lumen"
        try:
            self._active_auto_result = create_transient_result(
                workspace_id=self._workspace_id,
                dataset=dataset,
                frame=frame,
                output_type=output_type,
                config_name=config_name,
                source_tiff=self.volume_path,
            )
        except OSError as exc:
            self._show_auto_detection_error(
                "Cannot prepare auto detection",
                f"Cannot create temporary result workspace:\n{exc}",
            )
            return
        output_dir = self._active_auto_result.path
        stem = result_basename(dataset, frame, "cell_lumen", config_name)
        csv_output = output_dir / f"{stem}.csv"
        self._auto_detect_csv = None
        self._begin_auto_detection_log(output_dir, stem, frame)
        self._append_auto_log("Starting Cell Genesis Studio auto detection dispatch.")
        self._append_auto_log(f"Input TIFF: {self.volume_path}")
        self._append_auto_log(f"Config: {config_path}")
        self._append_auto_log(f"Temporary output: {output_dir}")
        self._append_auto_log(f"Output CSV: {csv_output}")

        # A new inference owns its topology review result. Remove only the old
        # independent FineShape layer; editable cells and legacy ellipsoids are
        # still replaced later by the existing CSV import path.
        self._clear_fine_topology_layer()
        self._fine_topology_spec = fine_spec
        self._fine_topology_output_dir = None
        self._auto_detect_input_path = self.volume_path
        self._auto_detect_config_path = config_path.resolve(strict=False)
        self._auto_process_output_text = ""

        # Biohub Best scores were produced by temporal Python stages around the
        # C++ candidate generator. Import the verified matching frame instead of
        # silently sending a pipeline-only YAML to the single-frame C++ parser.
        if profile.best_identity is not None:
            try:
                frozen_frame = locate_frozen_best_frame(config_path, self.volume_path)
            except BiohubSampleMismatchError as exc:
                self._show_auto_detection_error("Biohub sample mismatch", str(exc))
                return
            except BiohubBestError as exc:
                self._show_auto_detection_error("Biohub Best result unavailable", str(exc))
                return
            self._load_frozen_best_frame(frozen_frame, csv_output)
            return

        if profile.has_biophysics_constraints:
            self._run_biophysics_auto_detection(config_path, output_dir, csv_output)
            return

        if not profile.has_cpp_runtime:
            self._show_auto_detection_error(
                "Multi-frame pipeline config",
                "This YAML does not contain the Cell Lumen C++ runtime sections. "
                "Select the matching named Best YAML so Studio can load its verified "
                "full-pipeline frame, or select a standalone Cell Lumen YAML.",
            )
            return

        runtime = self._cell_lumen_runtime
        binary = runtime.binary
        if not binary.exists():
            self._show_auto_detection_error(
                "Cell Lumen binary missing",
                f"Cannot find the packaged Cell Lumen backend:\n{binary}\n\n"
                "Rebuild Cell Genesis Studio with the native backend included.",
            )
            return

        try:
            process_arguments = runtime.process_arguments(self.volume_path, output_dir, config_path, csv_output)
        except FileNotFoundError as exc:
            self._show_auto_detection_error("Cell Lumen resource missing", str(exc))
            return
        self._auto_detect_csv = csv_output
        self._auto_process_description = "standalone Cell Lumen C++"
        self._auto_completion_detail = (
            "The result was generated now by the standalone Cell Lumen C++ "
            "current-frame entry point."
        )

        self._show_busy_dialog(
            "Cell Lumen Detecting",
            "Auto detection is running. Keep this app active and we will show live output here.",
        )
        self._append_auto_log("Dispatch mode: standalone Cell Lumen C++ current-frame inference.")
        self._append_auto_log(f"Cell Lumen runtime: {runtime.source}")
        self._append_auto_log(f"Cell Lumen binary: {binary}")
        self._append_auto_log("TIFF preview writing is skipped for this App pass so the UI gets the CSV faster.")

        process = QtCore.QProcess(self)
        process.setProgram(str(binary))
        process.setArguments(process_arguments)
        process.setWorkingDirectory(str(output_dir))
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF", "1")
        process.setProcessEnvironment(env)
        process.readyReadStandardOutput.connect(self._read_auto_detect_output)
        process.finished.connect(self._auto_process_finished)
        self.auto_process = process
        self._set_auto_detect_running(True)
        process.start()
        if not process.waitForStarted(3000):
            self._hide_busy_dialog()
            self._set_auto_detect_running(False)
            self.auto_process = None
            self._show_auto_detection_error("Auto detection failed", "Cell Lumen process could not start.")

    def _run_biophysics_auto_detection(
        self,
        config_path: Path,
        output_dir: Path,
        csv_output: Path,
    ) -> None:
        runtime = self._cell_lumen_runtime
        runner = Path(__file__).with_name("biophysics_runner.py")
        initial_prior = runtime.initial_prior
        scripts_dir = runtime.scripts_dir
        required = (runner, runtime.binary, initial_prior, scripts_dir)
        missing = [str(path) for path in required if path is None or not Path(path).exists()]
        if missing:
            self._show_auto_detection_error(
                "Biophysical runtime missing",
                "Cannot run the complete Cell Lumen biophysical pipeline:\n"
                + "\n".join(missing),
            )
            return

        frame = self.frame_spin.value()
        self._auto_detect_csv = csv_output
        self._auto_process_description = "Cell Lumen Biological and Physical Constraints"
        if frame == 0:
            self._auto_completion_detail = (
                "Loaded the packaged four cell initialization prior for t000. "
                "Ground truth was not accessed."
            )
            busy_message = "Preparing the four cell t000 initialization baseline."
        else:
            self._auto_completion_detail = (
                "Generated now by the C++ HighRecall candidate stage followed by "
                "Biological and Physical Constraints. Ground truth was not accessed."
            )
            busy_message = (
                "Generating high recall candidates, then applying rolling biophysical constraints."
            )
        self._show_busy_dialog(
            "Cell Lumen Biological and Physical Constraints",
            busy_message,
        )
        if frame == 0:
            self._append_auto_log("Dispatch mode: packaged four cell t000 initialization baseline.")
        else:
            self._append_auto_log(
                "Dispatch mode: HighRecall Cell Lumen plus Biological and Physical Constraints."
            )
        self._append_auto_log("Ground truth access: disabled.")

        arguments = [
            str(runner),
            "--input-tiff",
            str(self.volume_path),
            "--config",
            str(config_path),
            "--output-dir",
            str(output_dir),
            "--output-csv",
            str(csv_output),
            "--binary",
            str(runtime.binary),
            "--initial-prior",
            str(initial_prior),
            "--scripts-dir",
            str(scripts_dir),
            "--frame",
            str(frame),
            "--z-scale",
            str(self.z_display_scale()),
            "--threads",
            "8",
        ]
        for sequence_path in self.volume_paths:
            arguments.extend(("--sequence-tiff", str(sequence_path)))
        process = QtCore.QProcess(self)
        process.setProgram(sys.executable)
        process.setArguments(arguments)
        process.setWorkingDirectory(str(output_dir))
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF", "1")
        env.insert("CELLUNIVERSE_THREADS", "8")
        process.setProcessEnvironment(env)
        process.readyReadStandardOutput.connect(self._read_auto_detect_output)
        process.finished.connect(self._auto_process_finished)
        self.auto_process = process
        self._set_auto_detect_running(True)
        process.start()
        if not process.waitForStarted(3000):
            self._hide_busy_dialog()
            self._set_auto_detect_running(False)
            self.auto_process = None
            self._show_auto_detection_error(
                "Auto detection failed",
                "The Biological and Physical Constraints runner could not start.",
            )

    def _begin_auto_detection_log(self, output_dir: Path, stem: str, frame: int) -> None:
        self._auto_detect_log_path = None
        self._clear_auto_log()
        log_dir = output_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self._auto_detect_log_path = (
            log_dir / f"CellLumen_{stem}_{frame:03d}_{timestamp}.log"
        )

    def _show_auto_detection_error(self, title: str, message: str) -> None:
        self._append_auto_log(f"ERROR: {message}")
        tail = "\n".join(self._auto_detect_log_lines[-12:])
        log_note = (
            f"\n\nFull log:\n{self._auto_detect_log_path}"
            if self._auto_detect_log_path is not None
            else ""
        )
        QtWidgets.QMessageBox.critical(
            self,
            title,
            f"{message}\n\nLast log lines:\n{tail}{log_note}",
        )
        self._discard_active_auto_result()

    def _load_frozen_best_frame(
        self,
        frozen_frame: FrozenBestFrame,
        csv_output: Path,
    ) -> None:
        self._auto_detect_csv = csv_output
        try:
            if frozen_frame.csv_path.resolve() != csv_output.resolve():
                shutil.copy2(frozen_frame.csv_path, csv_output)
        except OSError as exc:
            self._show_auto_detection_error(
                "Cannot stage Biohub Best frame",
                f"Could not copy {frozen_frame.csv_path} to {csv_output}: {exc}",
            )
            return

        self._append_auto_log("Dispatch mode: verified frozen Biohub full temporal pipeline frame.")
        self._append_auto_log(
            f"Best identity: {frozen_frame.identity.sample} "
            f"{frozen_frame.identity.experiment}"
        )
        self._append_auto_log(f"Best method: {frozen_frame.method}")
        self._append_auto_log(f"Frozen candidate root: {frozen_frame.candidate_root}")
        self._append_auto_log(f"Frozen source CSV: {frozen_frame.csv_path}")
        self._append_auto_log(f"Best registry: {frozen_frame.registry_path}")
        self._append_auto_log(
            "Inference was not rerun: this visual review imports the already verified "
            "0-99 multi-frame result for the matching TIFF frame."
        )
        self._complete_auto_detection_import(
            csv_output,
            completion_detail=(
                f"Loaded the verified {frozen_frame.identity.sample} "
                f"{frozen_frame.identity.experiment} full temporal-pipeline frame.\n"
                "This is a frozen-result visual review; inference was not rerun."
            ),
        )

    def _append_auto_log(self, text: str) -> None:
        cleaned = text.rstrip()
        if not cleaned:
            return
        self._update_busy_stage_from_log(cleaned)
        self._auto_detect_log_lines.append(cleaned)
        if len(self._auto_detect_log_lines) > 500:
            del self._auto_detect_log_lines[:-500]
        if hasattr(self, "auto_log"):
            self.auto_log.moveCursor(QtGui.QTextCursor.End)
            self.auto_log.insertPlainText(cleaned + "\n")
            self.auto_log.moveCursor(QtGui.QTextCursor.End)
        if self._busy_log_widget is not None:
            self._busy_log_widget.moveCursor(QtGui.QTextCursor.End)
            self._busy_log_widget.insertPlainText(cleaned + "\n")
            self._busy_log_widget.moveCursor(QtGui.QTextCursor.End)
        if self._auto_detect_log_path is not None:
            try:
                with self._auto_detect_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(cleaned + "\n")
            except OSError:
                # Logging must never discard a successfully generated candidate CSV.
                pass

    def _show_busy_dialog(self, title: str, message: str) -> None:
        self._hide_busy_dialog()
        dialog = QtWidgets.QDialog(self)
        dialog.setObjectName("AutoDetectBusyDialog")
        dialog.setWindowTitle(title)
        dialog.setMinimumWidth(700)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose, False)
        dialog.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        dialog.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        dialog.setAutoFillBackground(False)
        dialog.setWindowModality(QtCore.Qt.NonModal)
        dialog.setWindowFlags(dialog.windowFlags() | QtCore.Qt.WindowStaysOnTopHint)
        dialog.setStyleSheet(
            "QDialog#AutoDetectBusyDialog { background: transparent; }"
        )
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setContentsMargins(10, 10, 10, 10)
        glass = QtWidgets.QFrame(dialog)
        glass.setObjectName("AutoDetectGlassPanel")
        glass.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        glass.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        glass.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        glass.setAutoFillBackground(False)
        glass.setStyleSheet(
            "QFrame#AutoDetectGlassPanel { background: rgba(20, 13, 38, 34); "
            "border: 1px solid rgba(202, 151, 255, 145); border-radius: 18px; } "
            "QLabel { background: transparent; color: rgba(250, 247, 255, 242); border: 0; } "
            "QLabel#AutoDetectDialogTitle { font-size: 20px; font-weight: 700; } "
            "QLabel#AutoStageChip { background: rgba(111, 76, 150, 105); "
            "border: 1px solid rgba(224, 205, 255, 58); border-radius: 8px; "
            "padding: 5px 8px; color: rgba(235, 227, 247, 178); font-weight: 600; } "
            "QLabel#AutoStageChip[active='true'] { background: rgba(133, 58, 218, 205); "
            "border-color: rgba(235, 211, 255, 175); color: white; } "
            "QPlainTextEdit#AutoDetectBusyLog { background: rgba(8, 5, 18, 82); "
            "color: rgba(247, 244, 255, 235); border: 1px solid rgba(190, 124, 255, 120); "
            "border-radius: 11px; selection-background-color: rgba(132, 64, 210, 190); } "
            "QPushButton#CancelAutoDetection { background: rgba(122, 35, 55, 175); "
            "border: 1px solid rgba(255, 175, 192, 150); border-radius: 10px; "
            "padding: 8px 18px; color: white; font-weight: 700; } "
            "QPushButton#CancelAutoDetection:disabled { color: rgba(255,255,255,130); }"
        )
        glass_layout = QtWidgets.QVBoxLayout(glass)
        glass_layout.setContentsMargins(18, 15, 18, 17)
        glass_layout.setSpacing(9)
        self._busy_title_label = QtWidgets.QLabel("Detecting bright cell centers")
        self._busy_title_label.setObjectName("AutoDetectDialogTitle")
        self._busy_title_label.setAlignment(QtCore.Qt.AlignCenter)
        glass_layout.addWidget(self._busy_title_label)
        stage_row = QtWidgets.QHBoxLayout()
        stage_row.setSpacing(6)
        self._busy_stage_labels = []
        for stage_name in ("Centers", "PCA shape", "3D model", "Draw layers"):
            stage_label = QtWidgets.QLabel(stage_name)
            stage_label.setObjectName("AutoStageChip")
            stage_label.setAlignment(QtCore.Qt.AlignCenter)
            stage_label.setProperty("active", False)
            stage_row.addWidget(stage_label, 1)
            self._busy_stage_labels.append(stage_label)
        glass_layout.addLayout(stage_row)
        self._busy_status_label = QtWidgets.QLabel(message)
        self._busy_status_label.setWordWrap(True)
        glass_layout.addWidget(self._busy_status_label)
        self._busy_log_widget = QtWidgets.QPlainTextEdit()
        self._busy_log_widget.setObjectName("AutoDetectBusyLog")
        self._busy_log_widget.setReadOnly(True)
        self._busy_log_widget.setMinimumHeight(250)
        self._busy_log_widget.setMaximumHeight(340)
        glass_layout.addWidget(self._busy_log_widget)
        cancel_row = QtWidgets.QHBoxLayout()
        cancel_row.addStretch(1)
        self._busy_cancel_button = QtWidgets.QPushButton("Cancel Auto Detection")
        self._busy_cancel_button.setObjectName("CancelAutoDetection")
        self._busy_cancel_button.clicked.connect(self._cancel_auto_detection_by_user)
        cancel_row.addWidget(self._busy_cancel_button)
        glass_layout.addLayout(cancel_row)
        layout.addWidget(glass)
        if self._auto_detect_log_lines:
            self._busy_log_widget.setPlainText("\n".join(self._auto_detect_log_lines))
            self._busy_log_widget.moveCursor(QtGui.QTextCursor.End)
        self._busy_dialog = dialog
        self._busy_stage_index = -1
        self._set_busy_stage(0, message)
        self._append_auto_log(message)
        dialog.show()
        QtWidgets.QApplication.processEvents()
        glass_result = apply_macos_vibrancy(glass)
        if glass_result == 2:
            self._append_auto_log(
                "Native glass result=2: macOS NSGlassEffectView Liquid Glass is active."
            )
        elif glass_result == 1:
            self._append_auto_log(
                "Native glass result=1: NSVisualEffectView compatibility blur is active."
            )
        else:
            self._append_auto_log(
                "ERROR: Native glass result=0: installation failed; see the launcher log."
            )
        QtWidgets.QApplication.processEvents()

    def _set_busy_stage(self, index: int, message: str | None = None) -> None:
        if self._busy_dialog is None:
            return
        index = min(3, max(0, int(index)))
        if self._busy_stage_index >= 0:
            index = max(self._busy_stage_index, index)
        titles = (
            "Detecting bright cell centers",
            "Fitting PCA ellipsoid shape",
            "Building precise 3D cell model",
            "Drawing editable 3D cell layers",
        )
        if index != self._busy_stage_index:
            self._busy_stage_index = index
            self._busy_dialog.setWindowTitle(titles[index])
            if self._busy_title_label is not None:
                self._busy_title_label.setText(titles[index])
            for stage_index, label in enumerate(self._busy_stage_labels):
                label.setProperty("active", stage_index == index)
                label.style().unpolish(label)
                label.style().polish(label)
        if message and self._busy_status_label is not None:
            self._busy_status_label.setText(message)

    def _update_busy_stage_from_log(self, text: str) -> None:
        lowered = text.casefold()
        if any(token in lowered for token in ("finalizing editable", "opening the 3d viewer", "drawing", "napari editable")):
            self._set_busy_stage(3)
        elif any(token in lowered for token in ("fineshape", "fine topology", "3d model", "triangle surface", "instance label")):
            self._set_busy_stage(2)
        elif any(token in lowered for token in ("stableshapepca", " pca", "pca ", "ellipsoid fit", "makeellipsoid")):
            self._set_busy_stage(1)
        elif any(token in lowered for token in ("celllumen", "seededwatershed", "ccstats", "candidate", "bright", "center")):
            self._set_busy_stage(0)

    def _update_busy_dialog(self, message: str) -> None:
        self._append_auto_log(message)
        if self._busy_dialog is not None:
            if self._busy_status_label is not None:
                self._busy_status_label.setText(message)
            QtWidgets.QApplication.processEvents()

    def _hide_busy_dialog(self) -> None:
        if self._busy_dialog is not None:
            self._busy_dialog.close()
            self._busy_dialog.deleteLater()
            self._busy_dialog = None
        self._busy_log_widget = None
        self._busy_status_label = None
        self._busy_title_label = None
        self._busy_stage_labels = []
        self._busy_stage_index = -1
        self._busy_cancel_button = None
        QtWidgets.QApplication.processEvents()

    def _set_auto_detect_running(self, running: bool) -> None:
        if hasattr(self, "sequence_controls"):
            self.sequence_controls.setEnabled(not running)
        if hasattr(self, "auto_detect_button"):
            self.auto_detect_button.setEnabled(not running)
            if running:
                self.auto_detect_button.setText("Running...")
        if hasattr(self, "clean_auto_button"):
            self.clean_auto_button.setEnabled(not running)
        if hasattr(self, "auto_detect_config_button"):
            self.auto_detect_config_button.setEnabled(not running)
        if not running and hasattr(self, "auto_config_status"):
            self._update_auto_detect_config_status()
        self._sync_auto_detection_overlay()

    def _read_auto_detect_output(self) -> None:
        if self.auto_process is None:
            return
        data = bytes(self.auto_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._auto_process_output_text += data
        for line in data.splitlines():
            self._append_auto_log(line)

    def _auto_process_finished(self, exit_code: int, status: QtCore.QProcess.ExitStatus) -> None:
        process = self.auto_process
        self._read_auto_detect_output()
        self.auto_process = None
        if process is not None:
            process.deleteLater()

        csv_path = self._auto_detect_csv
        if status != QtCore.QProcess.NormalExit or exit_code != 0:
            self._set_auto_detect_running(False)
            self._hide_busy_dialog()
            self._show_auto_detection_error(
                "Auto detection failed",
                f"{self._auto_process_description} exited with code {exit_code}.",
            )
            return
        if csv_path is None or not csv_path.exists():
            self._set_auto_detect_running(False)
            self._hide_busy_dialog()
            self._show_auto_detection_error(
                "Auto detection failed",
                "Cell Lumen finished but did not create the expected CSV.",
            )
            return

        # The C++ selector is the authority for unified profile selection. It
        # uses raw pixels and an output-free pilot only. FineShape follows that
        # same result instead of recursively taking the first profile in YAML.
        selected_profile = selected_runtime_profile_from_output(
            self._auto_process_output_text
        )
        if selected_profile is not None and self._auto_detect_config_path is not None:
            try:
                selected_spec = fine_topology_prototype_spec(
                    self._auto_detect_config_path,
                    runtime_profile=selected_profile,
                )
            except Exception as exc:
                self._append_auto_log(
                    "FineShape kept safe top-level spec because selected profile "
                    f"{selected_profile!r} was invalid: {exc}"
                )
            else:
                if selected_spec is not None:
                    self._fine_topology_spec = selected_spec
                    self._append_auto_log(
                        "FineShape follows pixel-selected runtime profile: "
                        f"{selected_profile} ({selected_spec.name})."
                    )
                else:
                    self._append_auto_log(
                        "FineShape selected profile has no explicit topology; "
                        "kept safe top-level spec: "
                        f"{selected_profile}."
                    )

        # FineTopology is deliberately a second process. The validated C++
        # detector still owns the center, count, and ellipsoid CSV; this stage
        # can fail without mutating that result or any legacy YAML behavior.
        if self._fine_topology_spec is not None:
            self._start_fine_topology_process(csv_path)
            return

        self._set_auto_detect_running(False)
        self._hide_busy_dialog()
        self._complete_auto_detection_import(
            csv_path,
            completion_detail=(
                self._auto_completion_detail
                or "The result was generated now by the standalone Cell Lumen C++ current-frame entry point."
            ),
        )

    def _fine_topology_process_arguments(
        self,
        script_path: Path,
        csv_path: Path,
        output_dir: Path,
        spec: FineTopologyPrototypeSpec,
    ) -> list[str]:
        input_path = self._auto_detect_input_path
        if input_path is None:
            raise RuntimeError("The FineTopology stage has no captured input TIFF path.")
        arguments = [
            str(script_path),
            "--raw", str(input_path),
            "--cell-csv", str(csv_path),
            "--output-dir", str(output_dir),
            "--z-scale", str(spec.z_scale),
            "--signal-sigma", str(spec.signal_sigma),
            "--background-sigma", str(spec.background_sigma),
            "--high-percentile", str(spec.high_percentile),
            "--low-percentile", str(spec.low_percentile),
            "--anchor-distance", str(spec.anchor_distance),
            "--boundary-detail-distance", str(spec.boundary_detail_distance),
            "--min-high-voxels", str(spec.min_high_voxels),
            "--min-far-voxels", str(spec.min_far_voxels),
            "--min-far-linearity", str(spec.min_far_linearity),
            "--connectivity-mode", spec.connectivity_mode,
            "--axial-margin-voxels", str(spec.axial_margin_voxels),
        ]
        if not spec.v2_enabled:
            return arguments

        if spec.use_viewer_voxel_spacing:
            voxel_size_z = float(self.voxel_z.value())
            voxel_size_y = float(self.voxel_y.value())
            voxel_size_x = float(self.voxel_x.value())
        else:
            # This fallback keeps V2 runnable for synthetic tests without TIFF
            # metadata.  Dataset YAML files should normally request the live
            # viewer spacing so growth uses acquisition units.
            voxel_size_z = float(spec.z_scale)
            voxel_size_y = 1.0
            voxel_size_x = 1.0
        arguments.extend([
            "--voxel-size-z", str(voxel_size_z),
            "--voxel-size-y", str(voxel_size_y),
            "--voxel-size-x", str(voxel_size_x),
            "--local-density-radius", str(spec.local_density_radius),
            "--min-lateral-support-voxels", str(spec.min_lateral_support_voxels),
            "--strong-local-min-high-voxels", str(spec.strong_local_min_high_voxels),
            "--strong-local-min-high-fraction", str(spec.strong_local_min_high_fraction),
            "--max-weak-distance", str(spec.max_weak_distance),
            "--cross-z-radius", str(spec.cross_z_radius),
            "--cross-z-min-overlap", str(spec.cross_z_min_overlap),
            "--cross-z-min-high-voxels", str(spec.cross_z_min_high_voxels),
            "--cross-z-min-high-fraction", str(spec.cross_z_min_high_fraction),
            "--cross-z-min-correlation", str(spec.cross_z_min_correlation),
            "--cross-z-min-axial-profile-fraction",
            str(spec.cross_z_min_axial_profile_fraction),
            "--cross-z-max-centroid-shift", str(spec.cross_z_max_centroid_shift),
            "--cross-z-min-area-ratio", str(spec.cross_z_min_area_ratio),
            "--cross-z-max-area-ratio", str(spec.cross_z_max_area_ratio),
        ])
        if (
            spec.center_only_enabled
            or spec.soft_bound_v5_enabled
            or spec.multi_instance_enabled
        ):
            # V4, V5 and the generic multi-instance path share the same
            # center-led slice evidence controls. Passing the YAML values to
            # every consumer prevents the Pavac path from silently falling
            # back to the A549 helper defaults while legacy dispatch stays
            # byte-for-byte gated by its existing switches.
            arguments.extend([
                "--center-body-close-radius-pixels",
                str(spec.center_body_close_radius_pixels),
                "--center-body-min-slice-area",
                str(spec.center_body_min_slice_area),
                "--center-body-seed-tolerance-pixels",
                str(spec.center_body_seed_tolerance_pixels),
                "--center-body-propagation-dilation-pixels",
                str(spec.center_body_propagation_dilation_pixels),
                "--center-body-min-overlap",
                str(spec.center_body_min_overlap),
                "--center-body-min-area-ratio",
                str(spec.center_body_min_area_ratio),
                "--center-body-max-area-ratio",
                str(spec.center_body_max_area_ratio),
                "--center-body-min-axial-evidence-fraction",
                str(spec.center_body_min_axial_evidence_fraction),
            ])
        if spec.soft_bound_v5_enabled:
            # The executable also guards its new method. Both the YAML switch
            # and this explicit CLI flag must be present before V5 can alter
            # FineShape output, leaving every older script invocation intact.
            arguments.extend([
                "--shrinkable-ellipsoid-enabled",
                "--upper-bound-scale",
                str(spec.shrinkable_ellipsoid_upper_bound_scale),
            ])
        if spec.multi_instance_enabled:
            # The generic executable requires its own explicit CLI opt-in in
            # addition to the YAML switch. This double gate prevents merely
            # discovering a bundled script from changing any legacy dataset.
            arguments.append("--multi-instance-enabled")
            arguments.extend([
                "--upper-bound-scale",
                str(spec.shrinkable_ellipsoid_upper_bound_scale),
                "--reconciliation-min-evidence-iou",
                str(spec.reconciliation_min_evidence_iou),
                "--reconciliation-min-evidence-containment",
                str(spec.reconciliation_min_evidence_containment),
            ])
            if spec.competitive_ownership_enabled:
                arguments.append("--competitive-ownership-enabled")
            if spec.reconciliation_enabled:
                arguments.append("--reconciliation-enabled")
            if spec.reconciliation_diagnostic_only:
                arguments.append("--reconciliation-diagnostic-only")
            if spec.reconciliation_apply_enabled:
                arguments.append("--reconciliation-apply")
            if spec.irregular_support_sidecar_enabled:
                support_sidecar = (
                    csv_path.parent
                    / "fine_shape_masks"
                    / f"{input_path.stem}_irregular_support_v1.csv"
                )
                arguments.extend([
                    "--irregular-support-sidecar-enabled",
                    "--irregular-support-sidecar",
                    str(support_sidecar),
                ])
            if spec.irregular_support_halo_completion_enabled:
                arguments.append("--irregular-support-halo-completion-enabled")
            if spec.multi_instance_surface_continuous_bound_v3_enabled:
                arguments.append("--surface-continuous-bound-v3-sidecar-enabled")
            if spec.multi_instance_surface_evidence_only_enabled:
                arguments.append(
                    "--surface-continuous-bound-v3-evidence-only-enabled"
                )
            if spec.candidate_axial_seed_fallback_enabled:
                # Only the generic multi-instance executable understands this
                # retry. Legacy A549 scripts and every YAML without this switch
                # keep the original fixed axial evidence gate byte for byte.
                arguments.extend([
                    "--candidate-axial-seed-fallback-enabled",
                    "--candidate-axial-seed-fallback-fraction",
                    str(spec.candidate_axial_seed_fallback_fraction),
                ])
            if spec.candidate_local_evidence_fallback_enabled:
                # This retry remains candidate-local and forwards no dataset
                # name or GT. It only runs after the normal measured-body path
                # fails with one of its explicitly recognized empty gates.
                arguments.extend([
                    "--candidate-local-evidence-fallback-enabled",
                    "--candidate-local-evidence-roi-scale",
                    str(spec.candidate_local_evidence_roi_scale),
                    "--candidate-local-evidence-low-percentile",
                    str(spec.candidate_local_evidence_low_percentile),
                    "--candidate-local-evidence-high-percentile",
                    str(spec.candidate_local_evidence_high_percentile),
                    "--candidate-local-evidence-min-positive-voxels",
                    str(spec.candidate_local_evidence_min_positive_voxels),
                    "--candidate-local-evidence-min-slice-area-fraction",
                    str(spec.candidate_local_evidence_min_slice_area_fraction),
                ])
            if spec.candidate_adaptive_evidence_controller_enabled:
                # The standalone process receives only dimensionless evidence
                # safety bounds. Dataset names, SEG and center GT are never
                # forwarded into candidate routing.
                arguments.extend([
                    "--candidate-adaptive-evidence-controller-enabled",
                    "--candidate-adaptive-evidence-target-prior-occupancy",
                    str(spec.candidate_adaptive_evidence_target_prior_occupancy),
                    "--candidate-adaptive-evidence-min-occupancy-gain",
                    str(spec.candidate_adaptive_evidence_min_occupancy_gain),
                    "--candidate-adaptive-evidence-max-shell-leakage",
                    str(spec.candidate_adaptive_evidence_max_shell_leakage),
                    "--candidate-adaptive-evidence-min-interior-contrast-support",
                    str(
                        spec.candidate_adaptive_evidence_min_interior_contrast_support
                    ),
                    "--candidate-adaptive-evidence-max-added-neighbor-overlap",
                    str(
                        spec.candidate_adaptive_evidence_max_added_neighbor_overlap
                    ),
                ])
            if spec.candidate_safe_geometry_fallback_enabled:
                # Only an explicit dataset wrapper can authorize replacement of
                # one known failed evidence body by an audited geometric prior.
                # Existing A549 and Pavac YAML files therefore forward nothing.
                arguments.extend([
                    "--candidate-safe-geometry-fallback-enabled",
                    "--candidate-safe-geometry-fallback-scale",
                    str(spec.candidate_safe_geometry_fallback_scale),
                ])
            if spec.candidate_raw_intensity_completion_enabled:
                # The standalone process derives its threshold from raw pixel
                # histograms only. Studio forwards no SEG or center GT path.
                arguments.extend([
                    "--candidate-raw-intensity-completion-enabled",
                    "--candidate-raw-intensity-completion-prior-scale",
                    str(spec.candidate_raw_intensity_completion_prior_scale),
                    "--candidate-raw-intensity-completion-shell-scale",
                    str(spec.candidate_raw_intensity_completion_shell_scale),
                ])
            if (
                spec.candidate_raw_intensity_completion_enabled
                or spec.irregular_support_halo_completion_enabled
            ):
                # Both completion paths use the same raw acquisition blur and
                # slice closing. Forward authored values for halo-only MDA
                # wrappers too, instead of relying on script defaults that a
                # future refactor could silently change.
                arguments.extend([
                    "--candidate-raw-intensity-completion-xy-sigma",
                    str(spec.candidate_raw_intensity_completion_xy_sigma),
                    "--candidate-raw-intensity-completion-z-sigma",
                    str(spec.candidate_raw_intensity_completion_z_sigma),
                    "--candidate-raw-intensity-completion-close-radius-pixels",
                    str(
                        spec.candidate_raw_intensity_completion_close_radius_pixels
                    ),
                ])
                if spec.candidate_raw_intensity_completion_half_max_enabled:
                    arguments.extend([
                        "--candidate-raw-intensity-completion-half-max-enabled",
                        "--candidate-raw-intensity-completion-half-max-fraction",
                        str(spec.candidate_raw_intensity_completion_half_max_fraction),
                        "--candidate-raw-intensity-completion-core-percentile",
                        str(spec.candidate_raw_intensity_completion_core_percentile),
                        "--candidate-raw-intensity-completion-background-percentile",
                        str(
                            spec.candidate_raw_intensity_completion_background_percentile
                        ),
                    ])
            if spec.ownership_axial_tail_trim_enabled:
                arguments.append("--ownership-axial-tail-trim-enabled")
            if spec.ownership_axial_taper_enabled:
                arguments.append("--ownership-axial-taper-enabled")
                if spec.ownership_axial_taper_all_slices:
                    arguments.append("--ownership-axial-taper-all-slices")
            if spec.candidate_adaptive_evidence_core_quality_gate_enabled:
                arguments.append(
                    "--candidate-adaptive-evidence-core-quality-gate-enabled"
                )
            if spec.reconciliation_connected_body_enabled:
                arguments.append("--reconciliation-connected-body-enabled")
        return arguments

    def _start_fine_topology_process(self, csv_path: Path) -> None:
        spec = self._fine_topology_spec
        if spec is None:
            raise RuntimeError("FineTopology process requested without an enabled YAML specification.")
        try:
            script_path = discover_fine_topology_script(
                self._cell_lumen_runtime.scripts_dir,
                v2_enabled=spec.v2_enabled,
                center_only_enabled=spec.center_only_enabled,
                soft_bound_v5_enabled=spec.soft_bound_v5_enabled,
                multi_instance_enabled=spec.multi_instance_enabled,
            )
            # V2 reads microscope TIFF tags with Pillow so valid private tags
            # do not flood the live progress dialog with one warning per page.
            python_path = discover_fine_topology_python(
                require_pillow=spec.v2_enabled,
            )
            output_dir = csv_path.parent / "fine_shape" / f"{csv_path.stem}__fine_shape"
            output_dir.mkdir(parents=True, exist_ok=True)
            mask_path = output_dir / "union_mask.tif"
            # Remove only known FineTopology products from a previous attempt.
            # A stale instance label must never be paired with a fresh Cell
            # Lumen CSV after a failed rerun.
            for product_name in (
                "union_mask.tif",
                "instance_labels.tif",
                "body_instance_labels.tif",
                "protrusion_instance_labels.tif",
                "instance_map.csv",
                "instance_metrics.csv",
                "reconciliation_pairs.csv",
                "reconciled_cells.csv",
                "reconciliation_provenance.csv",
                "instance_surface_sources_v3.npz",
                "summary.csv",
            ):
                (output_dir / product_name).unlink(missing_ok=True)
            arguments = self._fine_topology_process_arguments(
                script_path,
                csv_path,
                output_dir,
                spec,
            )
        except Exception as exc:
            self._complete_body_after_fine_topology_failure(
                csv_path,
                f"FineShape setup failed: {exc}",
            )
            return

        self._fine_topology_output_dir = output_dir
        self._fine_topology_mask_path = None
        self._auto_process_description = "FineShape topology prototype"
        self._auto_completion_detail = (
            "Cell Lumen generated the automatic body without a manual size prior. "
            + (
                "FineShape then generated non-overlapping per-cell instance labels and "
                "independent triangle surfaces for 3D review."
                if spec.multi_instance_enabled
                else "FineShape then added an independent body and protrusion mask for 3D visual review."
            )
        )
        self._update_busy_dialog(
            "Cell Lumen body detection finished. Extending the FineShape mask through attached local contrast..."
        )
        self._append_auto_log(f"FineShape prototype: {spec.name}")
        self._append_auto_log(f"FineShape Python: {python_path}")
        self._append_auto_log(f"FineShape script: {script_path}")
        self._append_auto_log(f"FineShape output directory: {output_dir}")

        process = QtCore.QProcess(self)
        process.setProgram(str(python_path))
        process.setArguments(arguments)
        process.setWorkingDirectory(str(output_dir))
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self._read_auto_detect_output)
        process.finished.connect(self._fine_topology_process_finished)
        self.auto_process = process
        self._set_auto_detect_running(True)
        process.start()
        if not process.waitForStarted(3000):
            self.auto_process = None
            process.deleteLater()
            self._complete_body_after_fine_topology_failure(
                csv_path,
                "The FineShape topology process could not start.",
            )

    def _complete_body_after_fine_topology_failure(
        self,
        csv_path: Path,
        message: str,
    ) -> None:
        """Keep the verified Cell Lumen body available when only topology fails."""

        self._set_auto_detect_running(False)
        self._fine_topology_mask_path = None
        self._append_auto_log(f"WARNING: {message}")
        if not csv_path.is_file():
            self._hide_busy_dialog()
            self._show_auto_detection_error(
                "FineShape and body import failed",
                f"{message}\nThe validated Cell Lumen CSV is also unavailable: {csv_path}",
            )
            return
        self._complete_auto_detection_import(
            csv_path,
            completion_detail=(
                "Cell Lumen body detection succeeded and its editable ellipsoid was preserved.\n"
                f"FineShape 3D was not loaded: {message}"
            ),
        )

    def _fine_topology_process_finished(
        self,
        exit_code: int,
        status: QtCore.QProcess.ExitStatus,
    ) -> None:
        process = self.auto_process
        self._read_auto_detect_output()
        self.auto_process = None
        if process is not None:
            process.deleteLater()
        self._set_auto_detect_running(False)

        csv_path = self._auto_detect_csv
        output_dir = self._fine_topology_output_dir
        spec = self._fine_topology_spec
        expected_mask_name = (
            "instance_labels.tif"
            if spec is not None and spec.multi_instance_enabled
            else "union_mask.tif"
        )
        mask_path = output_dir / expected_mask_name if output_dir is not None else None
        if status != QtCore.QProcess.NormalExit or exit_code != 0:
            if csv_path is None:
                self._hide_busy_dialog()
                self._show_auto_detection_error(
                    "FineShape failed",
                    f"FineShape topology prototype exited with code {exit_code}, and no body CSV is available.",
                )
                return
            self._complete_body_after_fine_topology_failure(
                csv_path,
                f"FineShape topology prototype exited with code {exit_code}.",
            )
            return
        if csv_path is None or not csv_path.is_file():
            self._hide_busy_dialog()
            self._show_auto_detection_error(
                "FineShape and body import failed",
                "FineShape finished, but the validated Cell Lumen CSV is unavailable.",
            )
            return
        if mask_path is None or not mask_path.is_file():
            self._complete_body_after_fine_topology_failure(
                csv_path,
                f"FineShape finished but did not create {expected_mask_name}.",
            )
            return

        self._fine_topology_mask_path = mask_path
        self._append_auto_log(f"FineShape scientific mask: {mask_path}")
        summary_path = output_dir / "summary.csv"
        if summary_path.is_file():
            try:
                with summary_path.open("r", newline="", encoding="utf-8-sig") as handle:
                    summary = {
                        row["key"]: row["value"]
                        for row in csv.DictReader(handle)
                        if row.get("key")
                    }
                self._append_auto_log(
                    "FineShape mask voxels: "
                    f"body={summary.get('body_voxels', '?')}, "
                    f"protrusions={summary.get('protrusion_voxels', '?')}, "
                    f"union={summary.get('union_voxels', '?')}."
                )
            except Exception as exc:
                self._append_auto_log(f"FineShape summary could not be read: {exc}")
        import_csv_path = csv_path
        if spec is not None and spec.reconciliation_apply_enabled:
            reconciled_path = output_dir / "reconciled_cells.csv"
            if not reconciled_path.is_file():
                self._complete_body_after_fine_topology_failure(
                    csv_path,
                    "FineShape reconciliation apply was enabled but reconciled_cells.csv is missing.",
                )
                return
            # The original detector CSV is immutable. Only this separate,
            # explicitly enabled result may become the editable Studio import.
            import_csv_path = reconciled_path
            self._append_auto_log(f"FineShape reconciled cell CSV: {reconciled_path}")
        self._complete_auto_detection_import(
            import_csv_path,
            completion_detail=self._auto_completion_detail,
        )

    def _complete_auto_detection_import(
        self,
        csv_path: Path,
        *,
        completion_detail: str,
    ) -> None:

        try:
            import_message = "Cell Lumen finished. Drawing editable ellipsoids and centers..."
            if self._busy_dialog is None:
                self._show_busy_dialog("Drawing Editable Cells", import_message)
            else:
                self._append_auto_log(import_message)
            self._set_busy_stage(3, import_message)
            self._last_auto_import_csv_path = csv_path
            imported = self._import_auto_detect_csv(csv_path)
            self._update_busy_dialog(f"Prepared {imported} editable cells. Opening the 3D viewer...")
            if imported > 0:
                render_started = time.perf_counter()
                self.open_napari_adjuster()
                # Each of these was silent, and on a late frame with hundreds
                # of cells and tens of thousands of annotation points the last
                # thing the user saw was one Finalizing line while the app sat
                # there for many seconds. Name every step and say how big it
                # is, so the wait always has something moving behind it.
                scale = self._layer_scale()
                annotation_total = len(self._annotation_centers_zyx)
                steps = (
                    (
                        f"Drawing ellipsoid shells for {imported} cells...",
                        self._refresh_background_ring_layer,
                    ),
                    (
                        f"Placing {imported} editable cell centers...",
                        lambda: self._sync_center_point_layer(scale),
                    ),
                    (
                        f"Placing {annotation_total} reference annotation points..."
                        if annotation_total
                        else "No reference annotations to place...",
                        lambda: self._sync_annotation_center_layer(scale),
                    ),
                    (
                        "Ordering interaction layers...",
                        self._raise_interaction_point_layers,
                    ),
                    (
                        "Switching to edit mode...",
                        lambda: self.set_interaction_mode("edit"),
                    ),
                )
                for step_index, (message, action) in enumerate(steps, start=1):
                    self._update_busy_dialog(f"[{step_index}/{len(steps)}] {message}")
                    step_started = time.perf_counter()
                    action()
                    self._append_auto_log(
                        f"  {message} done in {time.perf_counter() - step_started:.2f}s"
                    )
                self._append_auto_log(
                    f"Napari editable layers finished in {time.perf_counter() - render_started:.3f}s."
                )
            if self._fine_topology_mask_path is not None:
                try:
                    self._update_busy_dialog("Loading the independent FineShape 3D topology layer...")
                    self._load_fine_topology_layer(self._fine_topology_mask_path)
                    self._append_auto_log("FineShape 3D topology layer is visible in the embedded viewer.")
                except Exception as exc:
                    self._append_auto_log(f"FineShape 3D layer could not be loaded: {exc}")
                    completion_detail += (
                        "\n\nThe mask file was generated, but its independent 3D layer could not be loaded: "
                        f"{exc}"
                    )
            self._append_auto_log(
                f"Imported {imported} editable cells from {self._last_auto_import_total_rows} raw detections."
            )
        except Exception as exc:
            self._hide_busy_dialog()
            self._append_auto_log(f"Could not import auto detection CSV: {exc}")
            QtWidgets.QMessageBox.critical(self, "Auto CSV import failed", f"Cannot import the Cell Lumen output:\n{exc}")
            self._discard_active_auto_result()
            return
        finally:
            self._hide_busy_dialog()

        if self._annotation_match_active:
            import_summary = (
                f"Raw Cell Lumen detections: {self._last_auto_import_total_rows}\n"
                f"Editable nearest matches: {imported}\n"
                f"Reference centers displayed: {len(self._annotation_centers_zyx)}\n\n"
                "The complete detector CSV was preserved unchanged."
            )
        else:
            import_summary = f"Imported {imported} Cell Lumen cells."
        self._register_pending_auto_result()
        QtWidgets.QMessageBox.information(
            self,
            "Auto detection finished",
            f"{import_summary}\n\n{completion_detail}\n\n"
            "The result is editable and temporary. When you leave this frame, "
            "Cell Genesis Studio will ask whether to keep or delete its files.",
        )

    def _import_auto_detect_csv(self, path: Path) -> int:
        frame = self.frame_spin.value()
        imported: list[ManualCell] = []
        existing_names = {cell.name for cell in self.cells if not self._is_auto_detected_cell(cell)}
        started = time.perf_counter()
        self._update_busy_dialog("Parsing the complete Cell Lumen CSV...")
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("CSV has no header row.")
            required = {"x", "y", "z"}
            if not required.issubset(set(reader.fieldnames)):
                raise ValueError("Cell Lumen CSV must contain x, y, and z columns.")
            indexed_rows = list(enumerate(reader, start=1))

        expected_file = f"t{frame:03d}.tif"
        frame_rows = [
            item
            for item in indexed_rows
            if not (item[1].get("file") or "").strip()
            or Path((item[1].get("file") or "").strip()).name == expected_file
        ]
        if frame_rows:
            indexed_rows = frame_rows
        self._last_auto_import_total_rows = len(indexed_rows)
        self._last_auto_import_matched_rows = 0
        self._annotation_labels = np.empty((0,), dtype=np.int64)
        self._annotation_centers_zyx = np.empty((0, 3), dtype=np.float32)
        self._annotation_mask_path = None
        self._annotation_match_active = False
        selected_rows: list[tuple[int, dict[str, str], int | None, float | None]] = [
            (row_index, row, None, None) for row_index, row in indexed_rows
        ]

        if self._annotation_matching_requested():
            annotation_source = Path(self.annotation_source_path.text()).expanduser()
            mask_path = resolve_annotation_mask_path(annotation_source, frame)
            if not mask_path.is_file():
                raise ValueError(
                    "Annotation matching is enabled, but the current frame mask does not exist:\n"
                    f"{mask_path}"
                )
            self._update_busy_dialog(f"Reading reference mask {mask_path.name} and measuring label centroids...")
            mask_started = time.perf_counter()
            annotation_mask = read_volume(mask_path)
            annotation_labels, annotation_centers = annotation_centroids_from_mask(annotation_mask)
            del annotation_mask
            if len(annotation_centers) == 0:
                raise ValueError(f"The annotation mask contains no nonzero labels: {mask_path}")
            detection_centers = np.asarray(
                [
                    [
                        self._float_from_row(row, ("z",), 0.0),
                        self._float_from_row(row, ("y",), 0.0),
                        self._float_from_row(row, ("x",), 0.0),
                    ]
                    for _, row in indexed_rows
                ],
                dtype=np.float32,
            )
            self._update_busy_dialog(
                f"Matching {len(annotation_centers)} annotations to {len(detection_centers)} detections one to one..."
            )
            matches = unique_nearest_detection_matches(
                annotation_centers,
                detection_centers,
                (
                    float(self.voxel_z.value()),
                    float(self.voxel_y.value()),
                    float(self.voxel_x.value()),
                ),
            )
            selected_rows = [
                (
                    indexed_rows[detection_index][0],
                    indexed_rows[detection_index][1],
                    int(annotation_labels[annotation_index]),
                    float(distance),
                )
                for annotation_index, detection_index, distance in matches
            ]
            self._annotation_labels = annotation_labels
            self._annotation_centers_zyx = annotation_centers
            self._annotation_mask_path = mask_path
            self._annotation_match_active = True
            self._last_auto_import_matched_rows = len(selected_rows)
            distances = np.asarray([item[3] for item in selected_rows], dtype=float)
            distance_summary = (
                f"median={np.median(distances):.2f}, p95={np.percentile(distances, 95):.2f}, "
                f"max={np.max(distances):.2f} physical units"
                if len(distances)
                else "no matches"
            )
            self._append_auto_log(
                f"Reference review filter: labels={len(annotation_labels)}, raw_detections={len(indexed_rows)}, "
                f"unique_matches={len(selected_rows)}, distance {distance_summary}."
            )
            self._append_auto_log(
                f"Reference mask loaded in {time.perf_counter() - mask_started:.3f}s. "
                "This filter changes only the editable display; the complete Cell Lumen CSV is unchanged."
            )

        self._update_busy_dialog(
            f"Creating {len(selected_rows)} editable ellipsoids from {len(indexed_rows)} raw detections..."
        )
        progress_interval = max(1, len(selected_rows) // 10)
        for selected_index, (row_index, row, annotation_label, annotation_distance) in enumerate(
            selected_rows,
            start=1,
        ):
            name = (row.get("name") or "").strip() or f"CL{row_index:03d}"
            if name in existing_names:
                name = f"CL{row_index:03d}"
            existing_names.add(name)
            major = self._float_from_row(row, ("majorRadius", "aRadius", "radiusA", "radius"), 13.0)
            middle = self._float_from_row(row, ("bRadius", "middleRadius", "radiusB"), major)
            minor_from_cell_lumen = row.get("minorRadius") not in (None, "") and row.get("cRadius") in (None, "")
            minor = self._float_from_row(row, ("minorRadius", "cRadius", "radiusC"), min(major, middle, 8.0))
            theta_x = self._float_from_row(row, ("theta_x", "thetaX"), 0.0)
            theta_y = self._float_from_row(row, ("theta_y", "thetaY"), 0.0)
            theta_z = self._float_from_row(row, ("theta_z", "thetaZ"), 0.0)
            if minor_from_cell_lumen:
                major, middle, minor, theta_x, theta_y, theta_z = (
                    physical_ellipsoid_to_raw_coordinates(
                        major,
                        middle,
                        minor,
                        theta_x,
                        theta_y,
                        theta_z,
                        self.z_display_scale(),
                    )
                )
            annotation_note = ""
            if annotation_label is not None:
                annotation_note = (
                    f"; nearest annotation label={annotation_label}; "
                    f"physical center distance={annotation_distance:.3f}"
                )
            cell = ManualCell(
                name=name,
                frame=frame,
                category="mature",
                x=self._float_from_row(row, ("x",), 0.0),
                y=self._float_from_row(row, ("y",), 0.0),
                z=self._float_from_row(row, ("z",), 0.0),
                a=max(1.0, major),
                b=max(1.0, middle),
                c=max(1.0, minor),
                # Older Cell Lumen CSVs have no rotation columns and retain
                # the exact zero-angle behavior. Experimental PCA ellipsoids
                # are converted from Cell Lumen's physical XYZ into raw TIFF
                # coordinates before entering the rotation-aware renderer.
                theta_x=theta_x,
                theta_y=theta_y,
                theta_z=theta_z,
                finalized=True,
                notes=(
                    f"{AUTO_DETECT_NOTE}; source={path.name}; z radius converted for napari display"
                    f"{annotation_note}"
                ),
                order=len(imported) + 1,
            )
            self._clamp_cell_to_volume(cell)
            imported.append(cell)
            if selected_index % progress_interval == 0 or selected_index == len(selected_rows):
                self._update_busy_dialog(
                    f"Created {selected_index}/{len(selected_rows)} editable ellipsoids..."
                )

        self.cells = [cell for cell in self.cells if not self._is_auto_detected_cell(cell)]
        start_index = len(self.cells)
        for offset, cell in enumerate(imported):
            cell.order = start_index + offset + 1
        self.cells.extend(imported)
        self._mark_background_rings_dirty()
        self._reload_list(select=start_index if imported else min(self.selected_index, len(self.cells) - 1), refresh=False)
        self._append_auto_log(
            f"Prepared {len(imported)} editable cells from {len(indexed_rows)} Cell Lumen rows "
            f"in {time.perf_counter() - started:.3f}s."
        )
        return len(imported)

    def _float_from_row(self, row: dict[str, str], keys: tuple[str, ...], default: float) -> float:
        for key in keys:
            value = row.get(key)
            if value is None or str(value).strip() == "":
                continue
            try:
                return float(value)
            except ValueError:
                continue
        return float(default)

    def _is_auto_detected_cell(self, cell: ManualCell) -> bool:
        return cell.notes.startswith(AUTO_DETECT_NOTE)

    def _load_fine_topology_layer(self, mask_path: Path) -> None:
        mask = np.asarray(read_volume(mask_path))
        if mask.ndim != 3:
            raise ValueError(f"FineShape mask must be a 3D stack, found shape={mask.shape}.")
        if self.volume is None or tuple(mask.shape) != tuple(self.volume.shape):
            expected = None if self.volume is None else tuple(self.volume.shape)
            raise ValueError(
                f"FineShape mask shape {tuple(mask.shape)} does not match the current TIFF {expected}."
            )
        spec = self._fine_topology_spec
        multi_instance = bool(spec is not None and spec.multi_instance_enabled)
        if multi_instance:
            if not np.issubdtype(mask.dtype, np.integer):
                if not np.all(np.isfinite(mask)) or not np.all(mask == np.round(mask)):
                    raise ValueError("FineShape instance labels must contain finite integers.")
            if np.any(mask < 0):
                raise ValueError("FineShape instance labels must be nonnegative.")
            maximum_label = int(np.max(mask)) if mask.size else 0
            if maximum_label > np.iinfo(np.uint32).max:
                raise ValueError(f"FineShape instance label {maximum_label} exceeds uint32.")
            labels = mask.astype(np.uint16 if maximum_label <= 65535 else np.uint32)
        else:
            labels = (mask > 0).astype(np.uint8)
        if not np.any(labels):
            raise ValueError("FineShape union mask contains no foreground voxels.")
        if self.napari_viewer is None:
            self.open_napari_adjuster()
        if self.napari_viewer is None:
            raise RuntimeError("Napari viewer is unavailable for the FineShape layer.")

        for layer_name in (FINE_SHAPE_LAYER_NAME, FINE_SHAPE_SURFACE_LAYER_NAME):
            if layer_name in self.napari_viewer.layers:
                self._remove_napari_layer(layer_name)
        kwargs = {
            "name": FINE_SHAPE_LAYER_NAME,
            "scale": self._layer_scale(),
            # A half transparent surface keeps the raw fluorescence visible so
            # users can compare the proposed boundary with the source volume.
            "opacity": self.fine_shape_opacity.value(),
            "rendering": "iso_categorical",
        }
        if not multi_instance:
            # Preserve the frozen single-cell green display. Multi-instance
            # labels intentionally omit a one-label color dictionary so Napari
            # assigns distinct categorical colors to every preserved integer
            # instance ID instead of rendering labels 2..N ambiguously.
            kwargs["color"] = {1: (0.15, 1.0, 0.28, 1.0)}
        try:
            layer = self.napari_viewer.add_labels(labels, **kwargs)
        except (TypeError, ValueError):
            # Older Napari versions do not expose all 3D Labels keyword
            # arguments. The data and physical scale remain identical.
            kwargs.pop("rendering", None)
            kwargs.pop("color", None)
            layer = self.napari_viewer.add_labels(labels, **kwargs)
            try:
                layer.rendering = "iso_categorical"
            except (AttributeError, TypeError, ValueError):
                pass
        layer.editable = False
        self._set_layer_mode(layer, "pan_zoom")
        self._set_layer_attr_if_changed(layer, "visible", True)
        self._sync_fine_shape_slice_style()

        surface_loaded = False
        if spec is not None and spec.surface_enabled:
            try:
                # Marching Cubes converts the reviewed occupancy mask into an
                # explicit vertices/faces surface.  Applying physical spacing
                # here means the Surface layer must not receive a second scale,
                # which would otherwise stretch Z twice.
                from skimage.measure import label as label_components

                surface_labels = labels
                removed_surface_voxels = 0
                removed_surface_components = 0
                if spec.surface_min_component_voxels > 1 and not multi_instance:
                    # This filter changes only the display mesh. The source
                    # Labels layer and saved union mask remain untouched for
                    # scientific review and possible manual correction.
                    components = label_components(surface_labels, connectivity=1)
                    counts = np.bincount(components.ravel())
                    keep_ids = np.flatnonzero(
                        counts >= spec.surface_min_component_voxels
                    )
                    keep_ids = keep_ids[keep_ids != 0]
                    surface_labels = np.isin(components, keep_ids).astype(np.uint8)
                    removed_surface_voxels = int(labels.sum() - surface_labels.sum())
                    removed_surface_components = int(
                        np.count_nonzero(counts[1:]) - len(keep_ids)
                    )
                    if not np.any(surface_labels):
                        raise ValueError(
                            "Surface component filter removed every foreground voxel."
                        )

                spacing = np.asarray(
                    [float(value) for value in self._layer_scale()],
                    dtype=np.float32,
                )
                body_surface_mask = None
                protrusion_surface_mask = None
                body_evidence_surface_mask = None
                body_upper_bound_surface_mask = None
                if spec.surface_subvoxel_enabled and not multi_instance:
                    # Older methods write body/protrusion companions. V5 also
                    # writes the two untouched operands of its body
                    # intersection. All are display inputs only; no scientific
                    # TIFF mask is rewritten or replaced by Studio.
                    for companion_name, target_name in (
                        ("body_mask.tif", "body"),
                        ("protrusion_mask.tif", "protrusion"),
                        ("body_evidence_mask.tif", "body_evidence"),
                        ("body_upper_bound_mask.tif", "body_upper_bound"),
                    ):
                        companion_path = mask_path.with_name(companion_name)
                        if not companion_path.is_file():
                            continue
                        try:
                            companion = np.asarray(read_volume(companion_path)) > 0
                            if companion.shape != surface_labels.shape:
                                raise ValueError(
                                    f"shape {companion.shape} does not match union {surface_labels.shape}"
                                )
                            if target_name == "body":
                                # Legacy body/protrusion masks describe final
                                # union membership, so the mesh-only component
                                # filter can be applied safely to those copies.
                                companion &= surface_labels.astype(bool)
                                body_surface_mask = companion
                            elif target_name == "protrusion":
                                companion &= surface_labels.astype(bool)
                                protrusion_surface_mask = companion
                            elif target_name == "body_evidence":
                                # Do not clip either V5 operand to union. The
                                # body evidence must remain positive beyond the
                                # upper bound so the continuous ellipsoid field,
                                # rather than a binary slice edge, creates the
                                # curved cap at their implicit intersection.
                                body_evidence_surface_mask = companion
                            else:
                                body_upper_bound_surface_mask = companion
                        except Exception as exc:
                            self._append_auto_log(
                                "FineShape subvoxel companion ignored: "
                                f"{companion_path.name}: {exc}"
                            )

                if multi_instance:
                    # V1 remains direct Marching Cubes by default. The separate
                    # V2 switch refines one signed-distance field per label, so
                    # no mesh face can bridge two ownership IDs. Both paths are
                    # derived displays and leave instance_labels.tif untouched.
                    if spec.multi_instance_surface_continuous_bound_v3_enabled:
                        sidecar_path = mask_path.with_name(
                            "instance_surface_sources_v3.npz"
                        )
                        if not sidecar_path.is_file():
                            raise ValueError(
                                "FineShape V3 was enabled but "
                                "instance_surface_sources_v3.npz is missing."
                            )
                        try:
                            surface_mesh = (
                                build_fine_topology_instance_continuous_bound_v3_surface_mesh(
                                    surface_labels,
                                    spacing,
                                    sidecar_path,
                                    raw_intensity=np.asarray(self.volume),
                                    step_size=spec.surface_step_size,
                                    z_upsample_factor=(
                                        spec.multi_instance_surface_z_upsample_factor
                                    ),
                                    interpolation_order=(
                                        spec.multi_instance_surface_interpolation_order
                                    ),
                                    smoothing_microns=(
                                        spec.multi_instance_surface_smoothing_microns
                                    ),
                                )
                            )
                        except ValueError as exc:
                            if "continuous ownership would exceed 768 MiB" not in str(exc):
                                raise
                            # Very deep or wide volumes can make the global V3
                            # ownership grid larger than its fixed safety limit.
                            # Keep every scientific instance and build each label
                            # in its own compact ROI instead of dropping the whole
                            # surface layer. This is a display-only lower-detail
                            # fallback; instance_labels.tif and center CSV stay
                            # untouched and low-density data still uses V3.
                            self._append_auto_log(
                                "FineShape V3 display exceeded its memory guard; "
                                "building all instance surfaces from compact label ROIs instead."
                            )
                            surface_mesh = build_fine_topology_instance_surface_mesh(
                                surface_labels,
                                spacing,
                                step_size=spec.surface_step_size,
                                subvoxel_enabled=False,
                                z_upsample_factor=1,
                                interpolation_order=1,
                                smoothing_microns=0.0,
                            )
                    else:
                        surface_mesh = build_fine_topology_instance_surface_mesh(
                            surface_labels,
                            spacing,
                            step_size=spec.surface_step_size,
                            subvoxel_enabled=(
                                spec.multi_instance_surface_subvoxel_v2_enabled
                            ),
                            z_upsample_factor=(
                                spec.multi_instance_surface_z_upsample_factor
                            ),
                            interpolation_order=(
                                spec.multi_instance_surface_interpolation_order
                            ),
                            smoothing_microns=(
                                spec.multi_instance_surface_smoothing_microns
                            ),
                        )
                else:
                    surface_mesh = build_fine_topology_surface_mesh(
                        surface_labels,
                        spacing,
                        step_size=spec.surface_step_size,
                        subvoxel_enabled=spec.surface_subvoxel_enabled,
                        z_upsample_factor=spec.surface_z_upsample_factor,
                        interpolation_order=spec.surface_subvoxel_interpolation_order,
                        body_smoothing_microns=spec.surface_body_smoothing_microns,
                        protrusion_smoothing_microns=(
                            spec.surface_protrusion_smoothing_microns
                        ),
                        automatic_body_curvature_enabled=(
                            spec.surface_automatic_body_curvature_enabled
                        ),
                        body_upper_bound_intersection_enabled=(
                            spec.surface_body_upper_bound_intersection_enabled
                        ),
                        body_mask=body_surface_mask,
                        protrusion_mask=protrusion_surface_mask,
                        body_evidence_mask=body_evidence_surface_mask,
                        body_upper_bound_mask=body_upper_bound_surface_mask,
                    )
                vertices = surface_mesh.vertices
                faces = surface_mesh.faces
                values = surface_mesh.values
                surface_kwargs = {
                    "name": FINE_SHAPE_SURFACE_LAYER_NAME,
                    "opacity": self.fine_shape_opacity.value(),
                    "colormap": self._fine_shape_surface_colormap(),
                    "shading": "smooth",
                    "blending": "translucent",
                }
                if spec.surface_wireframe_enabled:
                    # Smooth shading stays available, while thin visible edges
                    # make it clear that the scientific surface is composed of
                    # explicit triangles rather than enlarged label voxels.
                    surface_kwargs["wireframe"] = {
                        "visible": True,
                        "color": self._fine_shape_wireframe_rgba(),
                        "width": 0.6,
                    }
                surface_data = (
                    np.asarray(vertices, dtype=np.float32),
                    np.asarray(faces, dtype=np.int32),
                    np.asarray(values, dtype=np.float32),
                )
                try:
                    surface_layer = self.napari_viewer.add_surface(
                        surface_data,
                        **surface_kwargs,
                    )
                except (TypeError, ValueError):
                    # Older Napari versions expose fewer Surface keywords.  The
                    # mesh geometry and physical coordinates stay identical.
                    surface_kwargs.pop("shading", None)
                    surface_kwargs.pop("blending", None)
                    surface_kwargs.pop("wireframe", None)
                    surface_layer = self.napari_viewer.add_surface(
                        surface_data,
                        **surface_kwargs,
                    )
                self._set_layer_mode(surface_layer, "pan_zoom")
                self._set_layer_attr_if_changed(surface_layer, "visible", True)
                self.fine_shape_surface_color_button.setEnabled(True)
                self._apply_fine_shape_wireframe_style(surface_layer)
                self._sync_fine_shape_slice_style()
                self._refresh_edges_row_enabled()
                self._sync_compact_display_toggle(
                    self.segmentation_visibility_button,
                    bool(getattr(self, "_mesh_edges_visible", True)),
                    "mesh edge display",
                )
                surface_loaded = True
                self._append_auto_log(
                    "FineShape triangle surface: "
                    f"vertices={len(vertices)}, faces={len(faces)}, "
                    f"step_size={spec.surface_step_size}, "
                    f"method={surface_mesh.method}, "
                    f"z_upsample={surface_mesh.z_upsample_factor}, "
                    "automatic_body_curvature="
                    f"{surface_mesh.automatic_body_curvature_used}, "
                    "body_upper_bound_intersection="
                    f"{spec.surface_body_upper_bound_intersection_enabled}, "
                    f"wireframe={spec.surface_wireframe_enabled}, "
                    f"mesh_only_removed_components={removed_surface_components}, "
                    f"mesh_only_removed_voxels={removed_surface_voxels}."
                )
            except Exception as exc:
                # A mesh failure must never hide the validated body or the
                # original label evidence.  The user can still review the mask.
                self._append_auto_log(
                    f"FineShape triangle surface could not be created; keeping labels: {exc}"
                )

        if (
            surface_loaded
            and spec is not None
            and not spec.surface_show_labels
            and not self._slicing_in_2d()
        ):
            self._set_layer_attr_if_changed(layer, "visible", False)
        fine_shape_visible = any(
            bool(self.napari_viewer.layers[layer_name].visible)
            for layer_name in (FINE_SHAPE_LAYER_NAME, FINE_SHAPE_SURFACE_LAYER_NAME)
            if layer_name in self.napari_viewer.layers
        )
        self._fine_topology_mask_path = mask_path.resolve(strict=False)
        self.fine_shape_visibility_button.setEnabled(True)
        self._sync_compact_display_toggle(
            self.fine_shape_visibility_button,
            fine_shape_visible,
            "FineShape display",
        )
        display_kind = "triangle surface and source mask" if surface_loaded else "body and protrusion mask"
        self.fine_shape_visibility_button.setToolTip(
            f"Independent {display_kind}:\n{self._fine_topology_mask_path}"
        )
        self._raise_interaction_point_layers()

    def _clear_fine_topology_layer(self) -> None:
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is not None:
            for layer_name in (FINE_SHAPE_LAYER_NAME, FINE_SHAPE_SURFACE_LAYER_NAME):
                if layer_name in layers:
                    self._remove_napari_layer(layer_name)
        self._fine_topology_mask_path = None
        self._refresh_edges_row_enabled()
        if hasattr(self, "fine_shape_visibility_button"):
            self.fine_shape_visibility_button.setEnabled(False)
            self._sync_compact_display_toggle(
                self.fine_shape_visibility_button,
                False,
                "FineShape display",
            )
            self.fine_shape_visibility_button.setToolTip(
                "Run a YAML with fineTopologyPrototypeEnabled: true to create this independent 3D layer."
            )
        if hasattr(self, "fine_shape_surface_color_button"):
            # Color remains configurable before the next Fine Shape result is
            # generated, so it can be ready when the layer appears.
            self.fine_shape_surface_color_button.setEnabled(True)

    def toggle_fine_shape_visibility(self) -> None:
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None or not any(
            layer_name in layers
            for layer_name in (FINE_SHAPE_LAYER_NAME, FINE_SHAPE_SURFACE_LAYER_NAME)
        ):
            self._clear_fine_topology_layer()
            return
        surface_exists = FINE_SHAPE_SURFACE_LAYER_NAME in layers
        active_names = [
            layer_name
            for layer_name in (FINE_SHAPE_SURFACE_LAYER_NAME, FINE_SHAPE_LAYER_NAME)
            if layer_name in layers
        ]
        # The triangle layer can now stay visible for the Edges row, so its
        # layer flag no longer tells whether Faces is on. Track that separately
        # and still turn Faces on when something else hid every layer.
        any_layer_visible = any(bool(layers[layer_name].visible) for layer_name in active_names)
        currently_visible = (
            bool(getattr(self, "_mesh_faces_visible", True)) and any_layer_visible
        )
        visible = not currently_visible
        spec = self._fine_topology_spec
        self._mesh_faces_visible = visible
        edges_visible = bool(getattr(self, "_mesh_edges_visible", True))
        for layer_name in active_names:
            layer_visible = visible
            if (
                layer_name == FINE_SHAPE_LAYER_NAME
                and surface_exists
                and spec is not None
                and not spec.surface_show_labels
                and not self._slicing_in_2d()
            ):
                # Never apply this in 2D. The mesh cannot draw a boundary on a
                # slice, so hiding the mask there leaves nothing on screen.
                layer_visible = False
            if layer_name == FINE_SHAPE_SURFACE_LAYER_NAME and edges_visible:
                # Napari draws nothing for a hidden layer, wireframe included.
                # Keep the triangle layer on screen so the Edges row can still
                # show the cage; the face fill is removed through opacity below.
                layer_visible = True
            self._set_layer_attr_if_changed(layers[layer_name], "visible", layer_visible)
        self._apply_fine_shape_opacity_to_layer()
        self._sync_compact_display_toggle(
            self.fine_shape_visibility_button,
            visible,
            "FineShape display",
        )

    def set_fine_shape_opacity_from_slider(self, value: int) -> None:
        if hasattr(self, "fine_shape_opacity"):
            self.fine_shape_opacity.blockSignals(True)
            self.fine_shape_opacity.setValue(float(value) / 100.0)
            self.fine_shape_opacity.blockSignals(False)
        self._apply_fine_shape_opacity_to_layer()

    def set_fine_shape_opacity_from_spin(self, value: float) -> None:
        if hasattr(self, "fine_shape_opacity_slider"):
            self.fine_shape_opacity_slider.blockSignals(True)
            self.fine_shape_opacity_slider.setValue(int(round(float(value) * 100)))
            self.fine_shape_opacity_slider.blockSignals(False)
        self._apply_fine_shape_opacity_to_layer()

    def _apply_fine_shape_opacity_to_layer(self) -> None:
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        faces_visible = bool(getattr(self, "_mesh_faces_visible", True))
        for layer_name in (FINE_SHAPE_LAYER_NAME, FINE_SHAPE_SURFACE_LAYER_NAME):
            if layer_name in layers:
                # Faces off means no triangle fill, not a hidden layer. Zero
                # opacity leaves the wireframe cage as the only thing drawn.
                opacity = self.fine_shape_opacity.value()
                if layer_name == FINE_SHAPE_SURFACE_LAYER_NAME and not faces_visible:
                    opacity = 0.0
                self._set_layer_attr_if_changed(
                    layers[layer_name],
                    "opacity",
                    opacity,
                )
        if FINE_SHAPE_SURFACE_LAYER_NAME in layers:
            # Napari Surface opacity affects triangle fill but its wireframe is
            # a separate visual. Update wire alpha too, otherwise opacity zero
            # leaves an opaque triangle cage covering the fluorescence image.
            self._apply_fine_shape_wireframe_style(
                layers[FINE_SHAPE_SURFACE_LAYER_NAME]
            )

    def _refresh_fine_shape_surface_color_button(self) -> None:
        button = getattr(self, "fine_shape_surface_color_button", None)
        if button is None:
            return
        color = QtGui.QColor(self._fine_shape_surface_color_hex)
        if isinstance(button, DisplayColorSwatchButton):
            button.setSwatchColor(color)
            if hasattr(self, "fine_shape_opacity_slider"):
                self.fine_shape_opacity_slider.setAccentColor(color)
            return
        # The swatch and the hex value make the control understandable without
        # opening the dialog, including when the floating display panel is used.
        button.setText(color.name(QtGui.QColor.HexRgb).upper())
        lightness = color.lightnessF()
        text_color = "#111111" if lightness >= 0.58 else "#FFFFFF"
        button.setStyleSheet(
            "QPushButton { "
            f"background-color: {color.name()}; color: {text_color}; "
            "border: 1px solid rgba(255, 255, 255, 150); "
            "border-radius: 6px; padding: 4px 10px; font-weight: 700; } "
            "QPushButton:disabled { color: rgba(20, 20, 20, 150); }"
        )

    def _fine_shape_surface_colormap(self):
        """Create a solid Napari colormap from the user's mesh color."""

        color = QtGui.QColor(self._fine_shape_surface_color_hex)
        rgba = np.asarray(
            [color.redF(), color.greenF(), color.blueF(), 1.0],
            dtype=np.float32,
        )
        try:
            from napari.utils.colormaps import Colormap

            # Two identical endpoints keep every scalar value on the mesh at
            # exactly the chosen color. Layer opacity remains an independent
            # control, so the raw TIFF can still be inspected through it.
            return Colormap(
                colors=np.stack((rgba, rgba)),
                name="FineShape mesh color",
            )
        except (ImportError, TypeError, ValueError):
            # Unit-test and minimal developer environments may not import
            # Napari. Magenta is its closest built-in high-contrast fallback;
            # packaged Studio uses the exact QColor-backed custom colormap.
            return "magenta"

    def _fine_shape_wireframe_rgba(self) -> np.ndarray:
        """Triangle edges follow the Edges row, never the Faces row.

        Both used to read fine_shape_opacity, so pulling the face fill to
        zero also erased the wire cage and the whole model vanished. The mesh
        skeleton is its own thing to look at, so it gets its own control.
        """

        color = QtGui.QColor(self._segmentation_gt_color_hex or DEFAULT_SEGMENTATION_CONTROL_COLOR)
        alpha = (
            float(self._segmentation_gt_opacity)
            if getattr(self, "_mesh_edges_visible", True)
            else 0.0
        )
        return np.asarray(
            [color.redF(), color.greenF(), color.blueF(), alpha],
            dtype=np.float32,
        )

    def _apply_segmentation_color_to_fine_shape_edges(self) -> None:
        """Recolour the triangle cage when the Edges swatch changes."""

        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None or FINE_SHAPE_SURFACE_LAYER_NAME not in layers:
            return
        self._apply_fine_shape_wireframe_style(layers[FINE_SHAPE_SURFACE_LAYER_NAME])

    def _apply_fine_shape_wireframe_style(self, layer) -> None:
        visible = bool(getattr(self, "_mesh_edges_visible", True))
        wireframe = getattr(layer, "wireframe", None)
        if isinstance(wireframe, dict):
            updated_wireframe = dict(wireframe)
            updated_wireframe["color"] = self._fine_shape_wireframe_rgba()
            updated_wireframe["visible"] = visible
            try:
                layer.wireframe = updated_wireframe
            except (AttributeError, TypeError, ValueError):
                pass
        elif wireframe is not None:
            try:
                wireframe.color = self._fine_shape_wireframe_rgba()
                wireframe.visible = visible
            except (AttributeError, TypeError, ValueError):
                pass

    def choose_fine_shape_surface_color(self) -> None:
        self._choose_custom_display_color("fine_shape")

    def _apply_fine_shape_surface_color_to_layer(self) -> None:
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None or FINE_SHAPE_SURFACE_LAYER_NAME not in layers:
            return
        layer = layers[FINE_SHAPE_SURFACE_LAYER_NAME]
        self._set_layer_attr_if_changed(
            layer,
            "colormap",
            self._fine_shape_surface_colormap(),
        )
        self._apply_fine_shape_wireframe_style(layer)

    def clean_auto_detected_cells(self) -> None:
        if self.auto_process is not None and self.auto_process.state() != QtCore.QProcess.NotRunning:
            QtWidgets.QMessageBox.information(self, "Auto detection running", "Wait for Cell Lumen to finish before cleaning results.")
            return
        before = len(self.cells)
        self.cells = [cell for cell in self.cells if not self._is_auto_detected_cell(cell)]
        removed = before - len(self.cells)
        self._annotation_labels = np.empty((0,), dtype=np.int64)
        self._annotation_centers_zyx = np.empty((0, 3), dtype=np.float32)
        self._annotation_mask_path = None
        self._annotation_match_active = False
        self._clear_fine_topology_layer()
        self._fine_topology_spec = None
        self._fine_topology_output_dir = None
        self._auto_detect_input_path = None
        self._mark_background_rings_dirty()
        self._reload_list(select=min(self.selected_index, len(self.cells) - 1))
        self._append_auto_log(f"Cleaned {removed} auto detected cells.")

    def load_initial_csv(self, path: Path) -> None:
        loaded: list[ManualCell] = []
        frame = self.frame_spin.value()
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or ())
            fields_by_key = {
                _normalized_csv_key(field): field for field in fieldnames
            }

            def resolve_column(*aliases: str) -> str | None:
                for alias in aliases:
                    field = fields_by_key.get(_normalized_csv_key(alias))
                    if field is not None:
                        return field
                return None

            columns = {
                "name": resolve_column(
                    "name", "cellName", "cellId", "cell_id", "id",
                    "label", "trackId", "track_id", "objectId",
                ),
                "file": resolve_column("file", "filePath", "filename", "image", "frameFile"),
                "cell_type": resolve_column("cellType", "type", "cellCategory", "class"),
                "manual_category": resolve_column("manualCategory", "category"),
                "x": resolve_column(
                    "x", "centerX", "centreX", "centroidX", "positionX",
                    "posX", "xCoordinate", "coordX",
                ),
                "y": resolve_column(
                    "y", "centerY", "centreY", "centroidY", "positionY",
                    "posY", "yCoordinate", "coordY",
                ),
                "z": resolve_column(
                    "z", "centerZ", "centreZ", "centroidZ", "positionZ",
                    "posZ", "zCoordinate", "coordZ",
                ),
                "display_z": resolve_column("displayZ", "voxelZ", "rawZ"),
                "a": resolve_column(
                    "aRadius", "majorRadius", "radiusA", "axisA",
                    "semiAxisA", "majorAxis", "radiusX",
                ),
                "b": resolve_column(
                    "bRadius", "middleRadius", "radiusB", "axisB",
                    "semiAxisB", "intermediateRadius", "radiusY",
                ),
                "c": resolve_column(
                    "cRadius", "minorRadius", "radiusC", "axisC",
                    "semiAxisC", "minorAxis", "radiusZ",
                ),
                "display_c": resolve_column("displayCRadius", "displayRadiusC", "rawCRadius"),
                "theta_x": resolve_column("theta_x", "thetaX", "rotationX", "angleX"),
                "theta_y": resolve_column("theta_y", "thetaY", "rotationY", "angleY"),
                "theta_z": resolve_column("theta_z", "thetaZ", "rotationZ", "angleZ"),
                "pair_id": resolve_column("pairId", "pair_id"),
                "pair_role": resolve_column("pairRole", "pair_role"),
                "finalized": resolve_column("finalized", "isFinalized"),
                "is_trash": resolve_column("isTrash", "trash"),
                "notes": resolve_column("notes", "note", "comment"),
                "voxel_x": resolve_column("voxel_size_x", "voxelSizeX", "pixelSizeX"),
                "voxel_y": resolve_column("voxel_size_y", "voxelSizeY", "pixelSizeY"),
                "voxel_z": resolve_column("voxel_size_z", "voxelSizeZ", "pixelSizeZ"),
            }
            required_semantics = {
                "cell name or id": "name",
                "X center": "x",
                "Y center": "y",
                "Z center": "z",
                "first axis length": "a",
                "second axis length": "b",
                "third axis length": "c",
            }
            missing = [
                label for label, key in required_semantics.items() if columns[key] is None
            ]
            if missing:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid CSV",
                    "Initial CSV is missing required 3D information:\n"
                    + ", ".join(missing)
                    + "\n\nAvailable columns:\n"
                    + (", ".join(fieldnames) if fieldnames else "none"),
                )
                return
            rows = list(reader)
        if not rows:
            QtWidgets.QMessageBox.warning(self, "Empty CSV", "The selected Initial CSV has no cell rows.")
            return

        def text(row: dict[str, str], key: str) -> str:
            field = columns.get(key)
            return str(row.get(field, "") or "").strip() if field else ""

        def number(row: dict[str, str], *keys: str, default: float) -> float:
            for key in keys:
                value = text(row, key)
                if value:
                    parsed = float(value)
                    if not math.isfinite(parsed):
                        raise ValueError(f"{key} contains a non finite number")
                    return parsed
            return default

        first = rows[0]
        try:
            saved_voxels = tuple(
                number(first, f"voxel_{axis}", default=0.0)
                for axis in ("x", "y", "z")
            )
            if all(value > 0.0 for value in saved_voxels):
                for spin, value in zip((self.voxel_x, self.voxel_y, self.voxel_z), saved_voxels):
                    spin.blockSignals(True)
                    spin.setValue(value)
                    spin.blockSignals(False)
                self._manual_voxel_axes = {"x", "y", "z"}
                self._voxel_scale_origin = "imported Initial CSV"

            source_frame = text(first, "file")
            match = "".join(ch if ch.isdigit() else " " for ch in source_frame or path.stem).split()
            if match:
                frame = int(match[-1])
                self.frame_spin.setValue(frame)

            category_by_label = {value.casefold(): key for key, value in CATEGORY_LABELS.items()}
            full_review_format = columns["display_c"] is not None
            a_column_kind = _normalized_csv_key(columns["a"] or "")
            c_column_kind = _normalized_csv_key(columns["c"] or "")
            physical_ellipsoid_format = (
                a_column_kind in {"majorradius", "majoraxis"}
                and c_column_kind in {"minorradius", "minoraxis"}
                and not full_review_format
            )
            old_review_format = (
                columns["theta_x"] is not None
                and not full_review_format
                and not physical_ellipsoid_format
            )
            z_scale = self.z_display_scale()
            for row_index, row in enumerate(rows, start=1):
                cell_type = text(row, "cell_type")
                category = category_by_label.get(text(row, "manual_category").casefold(), "")
                if not category:
                    lowered = cell_type.lower()
                    category = "split" if "type 2" in lowered else "pre_split" if "type 3" in lowered else "mature"
                cell_name = text(row, "name")
                if not cell_name:
                    raise ValueError(f"row {row_index + 1} has no cell name or id")
                x = number(row, "x", default=math.nan)
                y = number(row, "y", default=math.nan)
                z = number(row, "display_z", "z", default=math.nan)
                a = number(row, "a", default=math.nan)
                b = number(row, "b", default=math.nan)
                saved_c = number(row, "c", default=math.nan)
                display_c = number(row, "display_c", default=saved_c)
                theta_x = number(row, "theta_x", default=0.0)
                theta_y = number(row, "theta_y", default=0.0)
                theta_z = number(row, "theta_z", default=0.0)
                if physical_ellipsoid_format:
                    a, b, display_c, theta_x, theta_y, theta_z = (
                        physical_ellipsoid_to_raw_coordinates(
                            a,
                            b,
                            saved_c,
                            theta_x,
                            theta_y,
                            theta_z,
                            z_scale,
                        )
                    )
                elif not full_review_format and not old_review_format:
                    display_c /= z_scale
                geometry = (x, y, z, a, b, display_c)
                if not all(math.isfinite(value) for value in geometry):
                    raise ValueError(
                        f"row {row_index + 1} has an empty or invalid XYZ or axis value"
                    )
                if min(a, b, display_c) <= 0.0:
                    raise ValueError(
                        f"row {row_index + 1} has an axis length that is not positive"
                    )
                finalized_text = text(row, "finalized")
                loaded.append(
                    ManualCell(
                        name=cell_name,
                        frame=frame,
                        category=category,
                        z=z,
                        y=y,
                        x=x,
                        a=a,
                        b=b,
                        c=display_c,
                        theta_x=theta_x,
                        theta_y=theta_y,
                        theta_z=theta_z,
                        pair_id=text(row, "pair_id"),
                        pair_role=text(row, "pair_role"),
                        order=row_index,
                        finalized=(
                            finalized_text not in {"0", "false", "False"}
                            if finalized_text
                            else (text(row, "is_trash") or "0") in {"0", "false", "False"}
                        ),
                        notes=text(row, "notes") or f"loaded from {path.name}",
                    )
                )
        except (TypeError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid CSV", f"Cannot read Initial CSV values:\n{exc}")
            return
        if not self._confirm_workspace_replacement(
            replacement_name="Importing an Initial CSV"
        ):
            return
        self.cells = loaded
        self._cell_counter = len([cell for cell in loaded if cell.category != "split"]) + 1
        self._pair_counter = max(1, len([cell for cell in loaded if cell.category == "split"]) // 2 + 1)
        self._mark_background_rings_dirty()
        self._reload_list(select=0 if self.cells else -1)
        # An imported CSV becomes the new clean editing baseline, while any
        # separately preserved crash recovery copy remains available.
        self._mark_initializer_saved(clear_recovery_draft=False)

    def add_cell_or_pair(self) -> None:
        if self.volume is None:
            QtWidgets.QMessageBox.warning(self, "No frame", "Open a frame tif first.")
            return
        if self.category_combo.currentData() == "none":
            QtWidgets.QMessageBox.information(self, "No cell kind", "Choose a cell kind before creating a 3D ellipsoid.")
            return
        if self._creating_candidate:
            return
        self._creating_candidate = True
        try:
            self._add_cell_or_pair_impl()
        finally:
            self._creating_candidate = False

    def _add_cell_or_pair_impl(self, category: str | None = None, *, center: tuple[float, float, float] | None = None) -> None:
        self._push_geometry_undo()
        if self.napari_viewer is None:
            self.open_napari_adjuster()
        category = category or self.category_combo.currentData()
        frame = self.frame_spin.value()
        x, y, z = self._candidate_center(center)
        a, b, c = self.a_spin.value(), self.b_spin.value(), self.c_spin.value()
        self._set_candidate_spin_values(x, y, z, a, b, c)
        if category == "split":
            pair_id = f"split_pair_{self._pair_counter:03d}"
            self._pair_counter += 1
            left = ManualCell(
                name=f"S{self._pair_counter - 1:03d}A",
                frame=frame,
                category=category,
                x=max(0.0, x - a * 0.75),
                y=y,
                z=z,
                a=a,
                b=b,
                c=c,
                pair_id=pair_id,
                pair_role="left",
                order=len(self.cells) + 1,
            )
            right = ManualCell(
                name=f"S{self._pair_counter - 1:03d}B",
                frame=frame,
                category=category,
                x=x + a * 0.75,
                y=y,
                z=z,
                a=a,
                b=b,
                c=c,
                pair_id=pair_id,
                pair_role="right",
                order=len(self.cells) + 2,
            )
            self._prepare_new_imported_cell(left)
            self._prepare_new_imported_cell(right)
            self.cells.extend([left, right])
            self._mark_background_rings_dirty()
            self._reload_list(select=len(self.cells) - 2)
        else:
            prefix = "M" if category == "mature" else "P"
            cell = ManualCell(
                name=f"{prefix}{self._cell_counter:03d}",
                frame=frame,
                category=category,
                x=x,
                y=y,
                z=z,
                a=a,
                b=b,
                c=c,
                order=len(self.cells) + 1,
            )
            self._cell_counter += 1
            self._prepare_new_imported_cell(cell)
            self.cells.append(cell)
            self._mark_background_rings_dirty()
            self._reload_list(select=len(self.cells) - 1)
        self.set_interaction_mode("edit")
        self._mark_initializer_dirty()

    def _prepare_new_imported_cell(self, cell: ManualCell) -> None:
        if self._gallery_result_source is None:
            return
        occupied = {str(c.source_node_id or c.name) for cells in self._sequence_editable_cells_by_index.values() for c in cells}
        occupied.update(str(c.source_node_id or c.name) for c in self.cells)
        while f"Manual_f{cell.frame}_{self._cell_counter}_1" in occupied:
            self._cell_counter += 1
        cell.name = cell.source_node_id = f"Manual_f{cell.frame}_{self._cell_counter}_1"
        self._cell_counter += 1
        cell.source_template_csv_row = next((c.source_csv_row for c in self.cells if c.source_csv_row >= 0), -1)

    def copy_selected_cell(self) -> bool:
        """Keep an editable cell template for keyboard paste without shared pair state."""
        cell = self.selected_cell
        if cell is None:
            self._show_rotation_mode_feedback("Select a cell to copy", 1100)
            return False
        self._copied_cell = ManualCell(
            name=cell.name,
            frame=cell.frame,
            category=cell.category,
            x=cell.x,
            y=cell.y,
            z=cell.z,
            a=cell.a,
            b=cell.b,
            c=cell.c,
            theta_x=cell.theta_x,
            theta_y=cell.theta_y,
            theta_z=cell.theta_z,
            notes=cell.notes,
            source_csv_row=cell.source_csv_row,
            source_template_csv_row=cell.source_template_csv_row,
            source_node_id=cell.source_node_id,
            source_parent_id=cell.source_parent_id,
            lineage_root_id=cell.lineage_root_id,
            lineage_color_rgb=cell.lineage_color_rgb,
            manual_lineage_linked=cell.manual_lineage_linked,
        )
        self._show_rotation_mode_feedback("Cell copied", 850)
        return True

    @staticmethod
    def _lineage_descendant_suffix(node_id: str, ancestor_id: str) -> str | None:
        node = str(node_id)
        ancestor = str(ancestor_id)
        if node == ancestor:
            return ""
        if node.startswith(ancestor):
            suffix = node[len(ancestor):]
            if suffix and all(value in "01" for value in suffix):
                return suffix
        return None

    def _push_lineage_repair_undo(self) -> None:
        self._store_sequence_editable_cells()
        self._lineage_repair_undo_stack.append(
            {
                "cells": copy.deepcopy(self._sequence_editable_cells_by_index),
                "selected": dict(self._sequence_selected_cell_by_index),
                "deleted": set(self._gallery_deleted_source_rows),
                "messages": list(self._lineage_repair_messages),
                "divisions": dict(self._gallery_result_divisions_by_index),
            }
        )
        if len(self._lineage_repair_undo_stack) > 12:
            del self._lineage_repair_undo_stack[0]

    def _push_geometry_undo(self) -> None:
        if self._gallery_result_source is None:
            return
        # A drag only changes one frame: do not duplicate 171 frames in RAM.
        self._lineage_repair_undo_stack.append({
            "frame_only": self.current_volume_index, "cells": copy.deepcopy(self.cells),
            "selected": self.selected_index, "deleted": set(self._gallery_deleted_source_rows),
        })
        if len(self._lineage_repair_undo_stack) > 12:
            del self._lineage_repair_undo_stack[0]

    def undo_last_lineage_repair(self) -> None:
        if not self._lineage_repair_undo_stack:
            return
        snapshot = self._lineage_repair_undo_stack.pop()
        if "frame_only" in snapshot:
            frame = snapshot["frame_only"]
            self._sequence_editable_cells_by_index[frame] = copy.deepcopy(snapshot["cells"])
            self._sequence_selected_cell_by_index[frame] = snapshot["selected"]
            self._gallery_deleted_source_rows = set(snapshot["deleted"])
            self._load_sequence_editable_cells(self.current_volume_index)
            self._mark_initializer_dirty()
            self._refresh_synced_lineage_state()
            return
        self._sequence_editable_cells_by_index = copy.deepcopy(snapshot["cells"])
        self._sequence_selected_cell_by_index = dict(snapshot["selected"])
        self._gallery_deleted_source_rows = set(snapshot["deleted"])
        self._lineage_repair_messages = list(snapshot["messages"])
        self._gallery_result_divisions_by_index = dict(snapshot["divisions"])
        self._assign_gallery_lineage_ages()
        self._gallery_ring_cache_by_index.clear()
        self._load_sequence_editable_cells(self.current_volume_index)
        self._mark_initializer_dirty()
        self._refresh_lineage_repair_ui()
        self._show_rotation_mode_feedback("Last lineage repair undone", 1200)

    def _recalculate_gallery_divisions(self) -> None:
        child_births: dict[tuple[str, str], int] = {}
        for frame_index, frame_cells in self._sequence_editable_cells_by_index.items():
            for cell in frame_cells:
                if not cell.source_parent_id or not cell.source_node_id:
                    continue
                key = (cell.source_parent_id, cell.source_node_id)
                child_births[key] = min(frame_index, child_births.get(key, frame_index))
        children_by_birth: dict[tuple[int, str], set[str]] = {}
        for (parent_id, child_id), birth_index in child_births.items():
            children_by_birth.setdefault((birth_index, parent_id), set()).add(child_id)
        divisions: dict[int, int] = {}
        for (frame_index, _parent_id), child_ids in children_by_birth.items():
            if len(child_ids) >= 2:
                divisions[frame_index] = divisions.get(frame_index, 0) + 1
        self._gallery_result_divisions_by_index = divisions

    def _assign_gallery_lineage_ages(self) -> None:
        if not self._gallery_lineage_editable:
            return
        def frame_time(index: int) -> int:
            if self._manual_lineage_mode and 0 <= index < len(self.volume_paths):
                number = infer_tiff_frame_number(self.volume_paths[index])
                if number is not None:
                    return number
            return int(index)

        birth_by_node: dict[str, int] = {}
        for frame_index, frame_cells in self._sequence_editable_cells_by_index.items():
            for cell in frame_cells:
                node_id = cell.source_node_id or cell.name
                if node_id:
                    birth_by_node[node_id] = min(
                        frame_time(frame_index),
                        birth_by_node.get(node_id, frame_time(frame_index)),
                    )
        for frame_index, frame_cells in self._sequence_editable_cells_by_index.items():
            for cell in frame_cells:
                node_id = cell.source_node_id or cell.name
                birth_index = birth_by_node.get(node_id, frame_time(frame_index))
                cell.lineage_age = max(1, frame_time(frame_index) - int(birth_index) + 1)
                daughter = cell.lineage_age == 1 and (not self._manual_lineage_mode or bool(cell.source_parent_id))
                cell.lineage_cell_type = (
                    "Daughter cell" if daughter else "Mature cell"
                )
                cell.category = "split" if daughter else "mature"

    def _repair_missing_division_from_copy(
        self,
        copied: ManualCell,
        pasted_position: tuple[float, float, float],
    ) -> bool:
        if not self._gallery_lineage_editable:
            QtWidgets.QMessageBox.warning(
                self,
                "Lineage repair unavailable",
                self._gallery_lineage_reason
                + ". This CSV can still be edited as geometry, but it has no reliable tree to propagate.",
            )
            return False
        parent = next(
            (
                cell
                for cell in self.cells
                if cell.source_csv_row == copied.source_csv_row
                and (cell.source_node_id or cell.name) == (copied.source_node_id or copied.name)
            ),
            None,
        )
        if parent is None or copied.frame != self.frame_spin.value():
            QtWidgets.QMessageBox.warning(
                self,
                "Copy current cell first",
                "For a missing division repair, copy the mother cell in this same frame before pasting.",
            )
            return False
        parent_id = parent.source_node_id or parent.name
        existing_id = f"{parent_id}0"
        new_id = f"{parent_id}1"
        existing_name = f"{parent.name}0"
        new_name = f"{parent.name}1"
        current_xyz = np.asarray([parent.x, parent.y, parent.z], dtype=float)
        pasted_xyz = np.asarray(pasted_position, dtype=float)
        last_index = max(
            len(self.volume_paths) - 1,
            max(self._sequence_editable_cells_by_index, default=self.current_volume_index),
        )
        affected_indices = list(range(self.current_volume_index, last_index + 1))
        answer = QtWidgets.QMessageBox.question(
            self,
            "Repair missing division",
            (
                f"Create two daughter tracks from frame {self.frame_spin.value()} and update "
                f"{len(affected_indices)} frame(s)?\n\n"
                "The original mother track and every recorded descendant will move under the first "
                "daughter. The pasted second daughter will continue as an editable track through all "
                "later frames, so its later divisions can be repaired without breaking existing tree.\n\n"
                "Every generated cell remains editable. The whole operation can be undone before save."
            ),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Yes,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return False
        self._push_lineage_repair_undo()
        initial_offset = pasted_xyz - current_xyz
        parent_by_node = self._gallery_parent_by_node()
        created_current: ManualCell | None = None
        previous_anchor = parent
        for frame_index in affected_indices:
            frame_cells = self._sequence_editable_cells_by_index.setdefault(frame_index, [])
            original_subtree = [
                cell
                for cell in frame_cells
                if self._gallery_node_is_descendant(
                    cell.source_node_id or cell.name,
                    parent_id,
                    parent_by_node,
                )
            ]
            exact_parent = next(
                (
                    cell
                    for cell in original_subtree
                    if (cell.source_node_id or cell.name) == parent_id
                ),
                None,
            )
            if exact_parent is not None:
                anchor = exact_parent
            elif original_subtree:
                previous_xyz = np.asarray(
                    [previous_anchor.x, previous_anchor.y, previous_anchor.z],
                    dtype=float,
                )
                anchor = min(
                    original_subtree,
                    key=lambda cell: float(
                        np.linalg.norm(
                            np.asarray([cell.x, cell.y, cell.z], dtype=float) - previous_xyz
                        )
                    ),
                )
            else:
                anchor = previous_anchor

            for existing in original_subtree:
                node_id = existing.source_node_id or existing.name
                suffix = self._lineage_descendant_suffix(node_id, parent_id)
                if suffix is not None:
                    rebased_id = existing_id + suffix
                    if existing.name == node_id:
                        existing.name = existing_name + suffix
                    elif existing.name.startswith(parent.name):
                        existing.name = existing_name + existing.name[len(parent.name):]
                    existing.source_node_id = rebased_id
                    existing.source_parent_id = (
                        parent_id if not suffix else lineage_parent(rebased_id) or existing_id
                    )
                elif node_id == parent_id:
                    existing.name = existing_name if existing.name == parent.name else existing.name
                    existing.source_node_id = existing_id
                    existing.source_parent_id = parent_id
                elif existing.source_parent_id == parent_id:
                    existing.source_parent_id = existing_id
                existing.lineage_root_id = parent.lineage_root_id
                existing.lineage_color_rgb = parent.lineage_color_rgb

            previous_anchor = anchor
            created = copy.deepcopy(anchor)
            created.name = new_name
            created.frame = _frame_number_from_path(self.volume_paths[frame_index], frame_index)
            created.x = float(anchor.x + initial_offset[0])
            created.y = float(anchor.y + initial_offset[1])
            created.z = float(anchor.z + initial_offset[2])
            created.source_template_csv_row = (
                anchor.source_csv_row
                if anchor.source_csv_row >= 0
                else anchor.source_template_csv_row
            )
            created.source_csv_row = -1
            created.source_node_id = new_id
            created.source_parent_id = parent_id
            created.lineage_root_id = parent.lineage_root_id
            created.lineage_color_rgb = parent.lineage_color_rgb
            created.order = len(frame_cells) + 1
            created.notes = (created.notes + " | lineage repair missing daughter").strip(" |")
            self._clamp_cell_to_volume(created)
            frame_cells.append(created)
            if frame_index == self.current_volume_index:
                created_current = created
        self._recalculate_gallery_divisions()
        self._assign_gallery_lineage_ages()
        self._gallery_ring_cache_by_index.clear()
        message = (
            f"Missing division repaired for {parent_id}. "
            f"Rebased existing descendants and generated second daughter across "
            f"{len(affected_indices)} frame(s)."
        )
        self._lineage_repair_messages.append(message)
        self._load_sequence_editable_cells(self.current_volume_index)
        if created_current is not None:
            try:
                created_index = self.cells.index(created_current)
            except ValueError:
                created_index = len(self.cells) - 1
            self._select_existing_cell(created_index)
        self._mark_initializer_dirty()
        self._refresh_lineage_repair_ui()
        self._show_rotation_mode_feedback("Missing daughter branch created", 1400)
        return True

    def paste_copied_cell_at_last_click(self) -> bool:
        """Paste a copied editable cell at the most recent 3D world click."""
        source = self._copied_cell
        if source is None:
            self._show_rotation_mode_feedback("Copy a cell first", 1100)
            return False
        if self.volume is None:
            self._show_rotation_mode_feedback("Open a TIFF frame first", 1100)
            return False
        if self._last_world_click_position is None:
            self._show_rotation_mode_feedback("Click a 3D position before pasting", 1300)
            return False
        x, y, z = self._candidate_center(self._last_world_click_position)
        self._push_geometry_undo()
        prefix = "M" if source.category == "mature" else "P" if source.category == "pre_split" else "C"
        pasted = ManualCell(
            name=f"{prefix}{self._cell_counter:03d}",
            frame=self.frame_spin.value(),
            category=source.category,
            x=x,
            y=y,
            z=z,
            a=source.a,
            b=source.b,
            c=source.c,
            theta_x=source.theta_x,
            theta_y=source.theta_y,
            theta_z=source.theta_z,
            notes=source.notes,
            order=len(self.cells) + 1,
        )
        if self._gallery_result_source is not None:
            # Plain paste is local geometry, not permission to invent future
            # daughter tracks. Match it explicitly in the review workspace.
            self._prepare_new_imported_cell(pasted)
        self._cell_counter += 1
        self.cells.append(pasted)
        self._mark_background_rings_dirty()
        self._reload_list(select=len(self.cells) - 1)
        self.set_interaction_mode("edit")
        self._mark_initializer_dirty()
        self._show_rotation_mode_feedback("Cell pasted", 850)
        return True

    def _set_candidate_spin_values(self, x: float, y: float, z: float, a: float, b: float, c: float) -> None:
        if self._updating_controls:
            return
        self._updating_controls = True
        try:
            self.x_spin.setValue(x)
            self.y_spin.setValue(y)
            self.z_spin.setValue(z)
            self.a_spin.setValue(a)
            self.b_spin.setValue(b)
            self.c_spin.setValue(c)
        finally:
            self._updating_controls = False

    def _clamp_world_point(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        if self.volume is None:
            return x, y, z
        z_max, y_max, x_max = self.volume.shape
        return (
            float(np.clip(x, 0.0, max(0.0, x_max - 1))),
            float(np.clip(y, 0.0, max(0.0, y_max - 1))),
            float(np.clip(z, 0.0, max(0.0, z_max - 1))),
        )

    def _world_click_to_xyz(self, world_position: object) -> tuple[float, float, float] | None:
        if world_position is None:
            return None
        try:
            values = np.asarray(world_position, dtype=float)
        except Exception:
            return None
        if values.shape[0] < 3:
            return None
        # Napari prepends non spatial axes such as time. The final three
        # coordinates are always the displayed [z, y, x] volume position.
        z_value = float(values[-3])
        y_value = float(values[-2])
        x_value = float(values[-1])
        return self._clamp_world_point(x_value, y_value, z_value)

    def _record_last_world_click(self, event) -> tuple[float, float, float] | None:
        xyz = self._world_click_ray_to_xyz(event)
        if xyz is None:
            xyz = self._world_click_to_xyz(getattr(event, "position", None))
        if xyz is not None:
            self._last_world_click_position = xyz
        return xyz

    def _world_click_ray_to_xyz(self, event) -> tuple[float, float, float] | None:
        """Resolve a 3D click onto the visible TIFF volume instead of a canvas corner."""
        if self.volume is None:
            return None
        layer = self._napari_volume_layer()
        if layer is None:
            return None
        try:
            start, end = layer.get_ray_intersections(
                position=event.position,
                view_direction=event.view_direction,
                dims_displayed=event.dims_displayed,
                world=True,
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None
        if start is None or end is None:
            return None
        start_zyx = np.asarray(start, dtype=float)[-3:]
        end_zyx = np.asarray(end, dtype=float)[-3:]
        if not (np.all(np.isfinite(start_zyx)) and np.all(np.isfinite(end_zyx))):
            return None
        distance = float(np.linalg.norm(end_zyx - start_zyx))
        sample_count = int(np.clip(math.ceil(distance * 1.25), 24, 1024))
        samples = np.linspace(start_zyx, end_zyx, sample_count)
        shape = np.asarray(self.volume.shape, dtype=int)
        indices = np.rint(samples).astype(int)
        indices = np.clip(indices, 0, shape - 1)
        try:
            values = self.volume[indices[:, 0], indices[:, 1], indices[:, 2]]
            best_zyx = samples[int(np.nanargmax(values))]
        except (IndexError, TypeError, ValueError):
            best_zyx = samples[len(samples) // 2]
        return self._clamp_world_point(
            float(best_zyx[2]),
            float(best_zyx[1]),
            float(best_zyx[0]),
        )

    def _record_selected_cell_world_click(self, cell_index: int) -> None:
        if 0 <= cell_index < len(self.cells):
            cell = self.cells[cell_index]
            self._last_world_click_position = (cell.x, cell.y, cell.z)

    def prepare_candidate_for_selected_category(self) -> None:
        if self.volume is None:
            return
        current = self.selected_cell
        category = self.category_combo.currentData()
        if category == "none":
            if current is not None and not current.finalized:
                self._remove_active_unfinalized_group()
                self._reload_list(select=-1)
            return
        if current is not None and not current.finalized and current.category == category:
            return
        if current is not None and not current.finalized:
            self._remove_active_unfinalized_group()
        self.add_cell_or_pair()

    def _remove_active_unfinalized_group(self) -> None:
        current = self.selected_cell
        if current is None or current.finalized:
            return
        removed_names: list[str] = []
        if current.pair_id:
            removed_names = [cell.name for cell in self.cells if cell.pair_id == current.pair_id]
            self.cells = [cell for cell in self.cells if cell.pair_id != current.pair_id]
        else:
            removed_names = [current.name]
            del self.cells[self.selected_index]
        self.selected_index = -1
        self._stop_control_drag()
        if self.napari_viewer is not None:
            for name in removed_names:
                self._remove_manual_ring_entry(name)
            self._remove_napari_layer("selected 3D center and XYZ handles")
            self._remove_napari_layer("selected XYZ axes")
            self._remove_napari_layer("selected ellipsoid rings")
        self._mark_background_rings_dirty()
        self._mark_initializer_dirty()

    def _candidate_center(self, fallback: tuple[float, float, float] | None = None) -> tuple[float, float, float]:
        if self.volume is None:
            return self.x_spin.value(), self.y_spin.value(), self.z_spin.value()
        if fallback is not None:
            return self._clamp_world_point(*fallback)
        if self._last_world_click_position is not None:
            return self._clamp_world_point(*self._last_world_click_position)
        z_size, y_size, x_size = self.volume.shape
        return x_size * 0.5, y_size * 0.5, z_size * 0.5

    def finish_selected(self) -> None:
        cell = self.selected_cell
        if cell is None:
            return
        self._set_cell_rotation_mode(False, show_feedback=False)
        cell.finalized = True
        self._mark_initializer_dirty()
        if cell.category == "split" and cell.pair_id:
            for index, other in enumerate(self.cells):
                if other.pair_id == cell.pair_id and other.name != cell.name and not other.finalized:
                    self._reload_list(select=index)
                    return
        self._reload_list(select=self.selected_index)

    def _gallery_parent_by_node(self) -> dict[str, str]:
        parents: dict[str, str] = {}
        for frame_cells in self._sequence_editable_cells_by_index.values():
            for cell in frame_cells:
                node_id = cell.source_node_id or cell.name
                if node_id and cell.source_parent_id and node_id != cell.source_parent_id:
                    parents.setdefault(node_id, cell.source_parent_id)
        return parents

    def _gallery_node_is_descendant(
        self,
        node_id: str,
        ancestor_id: str,
        parent_by_node: dict[str, str],
    ) -> bool:
        if self._lineage_descendant_suffix(node_id, ancestor_id) is not None:
            return True
        current = node_id
        visited: set[str] = set()
        while current in parent_by_node and current not in visited:
            visited.add(current)
            current = parent_by_node[current]
            if current == ancestor_id:
                return True
        return False

    def _merge_over_split_lineage(self, removed: ManualCell, kept: ManualCell) -> None:
        removed_id = removed.source_node_id or removed.name
        kept_id = kept.source_node_id or kept.name
        parent_id = removed.source_parent_id
        if not parent_id:
            raise ValueError("The selected cell has no parent node to merge into.")
        parent_by_node = self._gallery_parent_by_node()
        parent_parent_id = ""
        for frame_index in sorted(self._sequence_editable_cells_by_index, reverse=True):
            if frame_index >= self.current_volume_index:
                continue
            previous = next(
                (
                    cell
                    for cell in self._sequence_editable_cells_by_index[frame_index]
                    if (cell.source_node_id or cell.name) == parent_id
                ),
                None,
            )
            if previous is not None:
                parent_parent_id = previous.source_parent_id
                break
        self._push_lineage_repair_undo()
        deleted_count = 0
        renamed_count = 0
        for frame_index in sorted(self._sequence_editable_cells_by_index):
            if frame_index < self.current_volume_index:
                continue
            next_cells: list[ManualCell] = []
            for cell in self._sequence_editable_cells_by_index[frame_index]:
                node_id = cell.source_node_id or cell.name
                if self._gallery_node_is_descendant(node_id, removed_id, parent_by_node):
                    if cell.source_csv_row >= 0:
                        self._gallery_deleted_source_rows.add(cell.source_csv_row)
                    deleted_count += 1
                    continue
                if self._gallery_node_is_descendant(node_id, kept_id, parent_by_node):
                    suffix = self._lineage_descendant_suffix(node_id, kept_id)
                    if suffix is not None:
                        new_node_id = parent_id + suffix
                        if cell.name == node_id:
                            cell.name = new_node_id
                        elif cell.name.startswith(kept.name):
                            cell.name = parent_id + cell.name[len(kept.name):]
                        cell.source_node_id = new_node_id
                        cell.source_parent_id = (
                            parent_parent_id if not suffix else lineage_parent(new_node_id) or parent_id
                        )
                    elif node_id == kept_id:
                        cell.source_node_id = parent_id
                        cell.source_parent_id = parent_parent_id
                    elif cell.source_parent_id == kept_id:
                        cell.source_parent_id = parent_id
                    renamed_count += 1
                next_cells.append(cell)
            for order, cell in enumerate(next_cells, start=1):
                cell.order = order
            self._sequence_editable_cells_by_index[frame_index] = next_cells
        self._recalculate_gallery_divisions()
        self._assign_gallery_lineage_ages()
        self._gallery_ring_cache_by_index.clear()
        message = (
            f"Merged wrong split back to {parent_id}. Removed {deleted_count} branch cells and "
            f"reconnected {renamed_count} cells."
        )
        self._lineage_repair_messages.append(message)
        self._load_sequence_editable_cells(self.current_volume_index)
        self._mark_initializer_dirty()
        self._refresh_lineage_repair_ui()
        self._show_rotation_mode_feedback("Wrong split branch merged", 1400)

    def _delete_gallery_branch_from_current_frame(self, removed: ManualCell) -> None:
        removed_id = removed.source_node_id or removed.name
        parent_by_node = self._gallery_parent_by_node()
        self._push_lineage_repair_undo()
        deleted_count = 0
        for frame_index in sorted(self._sequence_editable_cells_by_index):
            if frame_index < self.current_volume_index:
                continue
            kept_cells: list[ManualCell] = []
            for cell in self._sequence_editable_cells_by_index[frame_index]:
                node_id = cell.source_node_id or cell.name
                if self._gallery_node_is_descendant(node_id, removed_id, parent_by_node):
                    if cell.source_csv_row >= 0:
                        self._gallery_deleted_source_rows.add(cell.source_csv_row)
                    deleted_count += 1
                else:
                    kept_cells.append(cell)
            for order, cell in enumerate(kept_cells, start=1):
                cell.order = order
            self._sequence_editable_cells_by_index[frame_index] = kept_cells
        self._recalculate_gallery_divisions()
        self._assign_gallery_lineage_ages()
        self._gallery_ring_cache_by_index.clear()
        self._lineage_repair_messages.append(
            f"Deleted false branch {removed_id} from this frame onward, {deleted_count} cell rows affected."
        )
        self._load_sequence_editable_cells(self.current_volume_index)
        self._mark_initializer_dirty()
        self._refresh_lineage_repair_ui()
        self._show_rotation_mode_feedback("False lineage branch deleted", 1400)

    def _offer_gallery_delete_mode(self, cell: ManualCell) -> bool | None:
        if not self._gallery_lineage_editable:
            return False
        siblings = [
            other
            for other in self.cells
            if other is not cell
            and bool(cell.source_parent_id)
            and other.source_parent_id == cell.source_parent_id
            and (other.source_node_id or other.name) != (cell.source_node_id or cell.name)
        ]
        if not siblings:
            node_id = cell.source_node_id or cell.name
            parent_by_node = self._gallery_parent_by_node()
            future_count = sum(
                1
                for frame_index, frame_cells in self._sequence_editable_cells_by_index.items()
                if frame_index >= self.current_volume_index
                for other in frame_cells
                if self._gallery_node_is_descendant(
                    other.source_node_id or other.name,
                    node_id,
                    parent_by_node,
                )
            )
            if future_count <= 1:
                return False
            dialog = QtWidgets.QMessageBox(self)
            dialog.setIcon(QtWidgets.QMessageBox.Warning)
            dialog.setWindowTitle("Delete tracked cell")
            dialog.setText(f"This cell continues into {future_count} current or future row(s).")
            dialog.setInformativeText(
                "Delete branch removes this cell and its later descendants. Delete this frame only "
                "keeps its later track unchanged."
            )
            branch_button = dialog.addButton("Delete branch", QtWidgets.QMessageBox.AcceptRole)
            frame_button = dialog.addButton("Delete this frame only", QtWidgets.QMessageBox.DestructiveRole)
            dialog.addButton(QtWidgets.QMessageBox.Cancel)
            dialog.exec_()
            clicked = dialog.clickedButton()
            if clicked is branch_button:
                self._delete_gallery_branch_from_current_frame(cell)
                return True
            if clicked is frame_button:
                return False
            return None
        sibling = min(
            siblings,
            key=lambda other: (other.x - cell.x) ** 2 + (other.y - cell.y) ** 2 + (other.z - cell.z) ** 2,
        )
        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Warning)
        dialog.setWindowTitle("Delete cell from lineage")
        dialog.setText("This cell has a sister node in the same frame.")
        dialog.setInformativeText(
            "Merge lineage removes this wrong branch from this frame onward and reconnects the "
            "remaining branch to their mother. Delete this frame only leaves later lineage unchanged."
        )
        merge_button = dialog.addButton("Merge wrong split", QtWidgets.QMessageBox.AcceptRole)
        frame_button = dialog.addButton("Delete this frame only", QtWidgets.QMessageBox.DestructiveRole)
        dialog.addButton(QtWidgets.QMessageBox.Cancel)
        dialog.exec_()
        clicked = dialog.clickedButton()
        if clicked is merge_button:
            self._merge_over_split_lineage(cell, sibling)
            return True
        if clicked is frame_button:
            return False
        return None

    def delete_selected(self) -> None:
        if self.selected_cell is None:
            return
        self._set_cell_rotation_mode(False, show_feedback=False)
        deleted_cell = self.cells[self.selected_index]
        if self._gallery_result_source is not None:
            repair_result = self._offer_gallery_delete_mode(deleted_cell)
            if repair_result is None or repair_result is True:
                return
        deleted_name = deleted_cell.name
        self._push_geometry_undo()
        if self._gallery_result_source is not None and deleted_cell.source_csv_row >= 0:
            self._gallery_deleted_source_rows.add(deleted_cell.source_csv_row)
        del self.cells[self.selected_index]
        if self._gallery_result_source is not None:
            self._store_sequence_editable_cells()
            self._recalculate_gallery_divisions()
            self._assign_gallery_lineage_ages()
        self._mark_initializer_dirty()
        self._mark_background_rings_dirty()
        self._stop_control_drag()
        if self.napari_viewer is not None:
            self._remove_napari_layer("selected 3D center and XYZ handles")
            self._remove_napari_layer("selected XYZ axes")
            self._remove_napari_layer("selected ellipsoid rings")
            self._remove_manual_ring_entry(deleted_name)
        self._reload_list(select=min(self.selected_index, len(self.cells) - 1))

    def select_relative(self, delta: int) -> None:
        if not self.cells:
            return
        self._select_existing_cell(max(0, min(len(self.cells) - 1, self.selected_index + delta)))

    def _select_existing_cell(self, index: int) -> None:
        if not (0 <= index < len(self.cells)):
            return
        self.cell_list.blockSignals(True)
        try:
            self.cell_list.setCurrentRow(index)
        finally:
            self.cell_list.blockSignals(False)
        self.select_cell(index)

    def select_cell(self, index: int) -> None:
        if index != self.selected_index:
            self._set_cell_rotation_mode(False, show_feedback=False)
        self.selected_index = index
        self._cell_to_controls()
        self.update_napari_edit_layers()

    def _reload_list(self, select: int = -1, *, refresh: bool = True) -> None:
        self.cell_list.blockSignals(True)
        self.cell_list.setUpdatesEnabled(False)
        try:
            self.cell_list.clear()
            items: list[str] = []
            for cell in self.cells:
                done = "✓" if cell.finalized else "…"
                pair = f" {cell.pair_role}" if cell.pair_role else ""
                lineage_state = (
                    f"{cell.lineage_cell_type} age={cell.lineage_age}"
                    if cell.lineage_age > 0 and cell.lineage_cell_type
                    else CATEGORY_DISPLAY[cell.category]
                )
                items.append(
                    f"{done} {cell.name}{pair}  {lineage_state}  "
                    f"x={cell.x:.1f} y={cell.y:.1f} z={cell.z:.1f}  "
                    f"a/b/c={cell.a:.1f}/{cell.b:.1f}/{cell.c:.1f}"
                )
            self.cell_list.addItems(items)
            for index, cell in enumerate(self.cells):
                self._style_cell_list_item(index, cell)
            if self.cells:
                select = max(0, min(len(self.cells) - 1, select))
                self.cell_list.setCurrentRow(select)
                self.selected_index = select
            else:
                self.selected_index = -1
        finally:
            self.cell_list.blockSignals(False)
            self.cell_list.setUpdatesEnabled(True)
        self._cell_to_controls()
        if refresh:
            self.refresh_views()
        else:
            self.update_napari_edit_layers()

    def _cell_to_controls(self) -> None:
        cell = self.selected_cell
        if cell is None:
            return
        self._updating_controls = True
        self.x_spin.setValue(cell.x)
        self.y_spin.setValue(cell.y)
        self.z_spin.setValue(cell.z)
        self.a_spin.setValue(cell.a)
        self.b_spin.setValue(cell.b)
        self.c_spin.setValue(cell.c)
        self._updating_controls = False

    def _clear_shape_controls(self) -> None:
        self._updating_controls = True
        self.x_spin.setValue(0.0)
        self.y_spin.setValue(0.0)
        self.z_spin.setValue(0.0)
        self.a_spin.setValue(1.0)
        self.b_spin.setValue(1.0)
        self.c_spin.setValue(1.0)
        self._updating_controls = False

    def _reset_workspace_after_successful_save(self) -> None:
        self._stop_sequence_playback(restore_full=False)
        self._clear_gallery_ground_truth()
        self._clear_segmentation_ground_truth()
        self._clear_fine_topology_layer()
        self.volume = None
        self.volume_path = None
        self.volume_source_path = None
        self.volume_paths.clear()
        self.current_volume_index = 0
        self._sequence_volume = None
        self._sequence_store = None
        self._sequence_shape = None
        self._sequence_dtype = None
        self._loaded_volume_index = 0
        self._sequence_load_generation += 1
        self._sequence_preview_session += 1
        self._requested_sequence_index = None
        self._pending_sequence_loads.clear()
        self._pending_sequence_preview_loads.clear()
        self._sequence_frame_request_timer.stop()
        self._sequence_thread_pool.clear()
        self._sequence_preview_thread_pool.clear()
        self._sequence_preview_waiting_index = None
        self._sequence_preview_frame_index = None
        self._sequence_restore_request = None
        self._auto_detect_after_sequence_restore = False
        self._napari_volume_path = None
        self._napari_volume_data_id = None
        self._cached_base.clear()
        self.cells.clear()
        self.selected_index = -1
        self._manual_ring_cell_ids.clear()
        self._background_selected_cell_id = None
        self._background_selected_cell_index = None
        self._background_ring_layer_cells.clear()
        self._center_layer_cell_indices.clear()
        self._last_control_data = None
        self._drag_mode = None
        self._dragging_control_point = None
        self._drag_update_enabled = False
        self._pending_drag_moved_index = None
        self._control_drag_callback_installed = False
        self._control_drag_layer = None
        self._auto_detect_csv = None
        self._auto_detect_input_path = None
        self._fine_topology_spec = None
        self._fine_topology_output_dir = None
        self._napari_volume_layer_name = None
        self._background_ring_refresh_timer.stop()
        self._drag_feedback_timer.stop()
        self._napari_sync_timer.stop()
        self._stop_sequence_playback(restore_full=False)
        self._background_rings_dirty = True
        self._auto_detect_log_path = None

        self.tif_path.clear()
        self._configure_sequence_controls()
        self.frame_spin.setValue(0)
        self.category_combo.blockSignals(True)
        self.category_combo.setCurrentIndex(0)
        self.category_combo.blockSignals(False)
        self.cell_list.blockSignals(True)
        self.cell_list.clear()
        self.cell_list.blockSignals(False)
        self._clear_shape_controls()
        self.set_interaction_mode("view")
        self._clear_auto_log()
        self._append_auto_log("Saved CSV files. Workspace was cleared for the next TIFF frame.")

        if self.napari_viewer is not None:
            self._syncing_napari = True
            try:
                for layer in list(self.napari_viewer.layers):
                    self.napari_viewer.layers.remove(layer)
                self.napari_viewer.dims.ndisplay = 3
            except Exception as exc:
                self._log_napari_error("_reset_workspace_after_successful_save", exc)
            finally:
                self._syncing_napari = False

        if self._embedded_napari_widget is not None:
            self._embedded_napari_widget.hide()
        self.workspace_empty_page.show()
        self._recent_tiff_panel_signature = None
        self._refresh_recent_tiff_panel()
        self._sync_recent_tiff_native_glass()

        self.refresh_views()

    def _clear_auto_log(self) -> None:
        self._auto_detect_log_lines.clear()
        if hasattr(self, "auto_log"):
            self.auto_log.clear()
        if self._busy_log_widget is not None:
            self._busy_log_widget.clear()

    def _controls_to_cell(self) -> None:
        if self._updating_controls:
            return
        cell = self.selected_cell
        if cell is None:
            return
        if self._cell_rotation_mode:
            self._restore_rotation_locked_cell_state()
            self._cell_to_controls()
            return
        self._push_geometry_undo()
        cell.x = self.x_spin.value()
        cell.y = self.y_spin.value()
        cell.z = self.z_spin.value()
        cell.a = self.a_spin.value()
        cell.b = self.b_spin.value()
        cell.c = self.c_spin.value()
        self._clamp_cell_to_volume(cell)
        self._update_selected_list_item()
        self.update_napari_edit_layers()
        self._mark_initializer_dirty()

    def pick_coordinate(self, plane: str, u: float, v: float, phase: str) -> None:
        cell = self.selected_cell
        if cell is None:
            return
        if self._cell_rotation_mode:
            self._restore_rotation_locked_cell_state()
            self._cell_to_controls()
            return
        z_scale = self.z_display_scale()
        if phase == "press" or self._drag_mode is None or self._drag_mode[0] != plane:
            self._push_geometry_undo()
            self._drag_mode = (plane, self._pick_drag_mode(cell, plane, u, v, z_scale))

        mode = self._drag_mode[1]
        if plane == "xy":
            if mode == "radius_a":
                cell.a = max(1.0, abs(u - cell.x))
            elif mode == "radius_b":
                cell.b = max(1.0, abs(v - cell.y))
            else:
                cell.x = u
                cell.y = v
        elif plane == "xz":
            z_value = v / z_scale
            if mode == "radius_a":
                cell.a = max(1.0, abs(u - cell.x))
            elif mode == "radius_c":
                cell.c = max(1.0, abs(z_value - cell.z))
            else:
                cell.x = u
                cell.z = z_value
        elif plane == "yz":
            z_value = v / z_scale
            if mode == "radius_b":
                cell.b = max(1.0, abs(u - cell.y))
            elif mode == "radius_c":
                cell.c = max(1.0, abs(z_value - cell.z))
            else:
                cell.y = u
                cell.z = z_value

        self._clamp_cell_to_volume(cell)
        self._cell_to_controls()
        self._update_selected_list_item()
        self.update_napari_edit_layers()
        if phase == "release":
            self._drag_mode = None
            self._mark_initializer_dirty()
        else:
            self._mark_initializer_dirty()

    def _pick_drag_mode(self, cell: ManualCell, plane: str, u: float, v: float, z_scale: float) -> str:
        threshold = 14.0

        def near(point_u: float, point_v: float) -> bool:
            return math.hypot(u - point_u, v - point_v) <= threshold

        if plane == "xy":
            if near(cell.x - cell.a, cell.y) or near(cell.x + cell.a, cell.y):
                return "radius_a"
            if near(cell.x, cell.y - cell.b) or near(cell.x, cell.y + cell.b):
                return "radius_b"
        elif plane == "xz":
            z_view = cell.z * z_scale
            if near(cell.x - cell.a, z_view) or near(cell.x + cell.a, z_view):
                return "radius_a"
            if near(cell.x, z_view - cell.c * z_scale) or near(cell.x, z_view + cell.c * z_scale):
                return "radius_c"
        elif plane == "yz":
            z_view = cell.z * z_scale
            if near(cell.y - cell.b, z_view) or near(cell.y + cell.b, z_view):
                return "radius_b"
            if near(cell.y, z_view - cell.c * z_scale) or near(cell.y, z_view + cell.c * z_scale):
                return "radius_c"
        return "center"

    def z_display_scale(self) -> float:
        xy = max(1e-6, 0.5 * (self.voxel_x.value() + self.voxel_y.value()))
        return max(0.2, min(20.0, self.voxel_z.value() / xy))

    def refresh_views(self) -> None:
        if hasattr(self, "workspace_status"):
            if self.volume is None:
                self._refresh_recent_tiff_panel()
        if not hasattr(self, "xy_canvas"):
            self.sync_napari()
            return
        if self.volume is None:
            blank = np.zeros((360, 480, 3), dtype=np.uint8)
            for canvas in (self.xy_canvas, self.xz_canvas, self.yz_canvas):
                canvas.set_bgr(blank)
            return
        self.xy_canvas.set_bgr(self._render_plane("xy"))
        self.xz_canvas.set_bgr(self._render_plane("xz"))
        self.yz_canvas.set_bgr(self._render_plane("yz"))
        self.sync_napari()

    def _base_plane(self, plane: str) -> np.ndarray:
        assert self.volume is not None
        z_scale = self.z_display_scale()
        selected_x = self.selected_cell.x if self.selected_cell is not None else -1.0
        selected_y = self.selected_cell.y if self.selected_cell is not None else -1.0
        key = f"{plane}:{z_scale:.3f}:{selected_x:.1f}:{selected_y:.1f}"
        if key in self._cached_base:
            return self._cached_base[key].copy()
        if plane == "xy":
            gray = normalize_u8(np.max(self.volume, axis=0))
        elif plane == "xz":
            center_y = self.selected_cell.y if self.selected_cell is not None else self.volume.shape[1] * 0.5
            slab = self._slab_indices(center_y, self.volume.shape[1], 4)
            gray = normalize_u8(np.max(self.volume[:, slab, :], axis=1))
            gray = resize_gray_height(gray, max(1, int(round(gray.shape[0] * z_scale))))
        else:
            center_x = self.selected_cell.x if self.selected_cell is not None else self.volume.shape[2] * 0.5
            slab = self._slab_indices(center_x, self.volume.shape[2], 4)
            gray = normalize_u8(np.max(self.volume[:, :, slab], axis=2))
            gray = resize_gray_height(gray, max(1, int(round(gray.shape[0] * z_scale))))
        bgr = gray_to_bgr(gray)
        self._cached_base[key] = bgr
        return bgr.copy()

    def _slab_indices(self, center: float, limit: int, half_width: int) -> slice:
        middle = int(round(center))
        start = max(0, middle - half_width)
        stop = min(limit, middle + half_width + 1)
        if stop <= start:
            stop = min(limit, start + 1)
        return slice(start, stop)

    def _render_plane(self, plane: str) -> np.ndarray:
        image = self._base_plane(plane)
        overlay = image.copy()
        z_scale = self.z_display_scale()
        for index, cell in enumerate(self.cells):
            color = self._bgr_for_cell(cell)
            selected = index == self.selected_index
            thickness = 2 if selected else 1
            alpha = 0.35 if selected else 0.22
            if plane == "xy":
                center = (int(round(cell.x)), int(round(cell.y)))
                axes = (max(1, int(round(cell.a))), max(1, int(round(cell.b))))
                x_axis = ((center[0] - axes[0], center[1]), (center[0] + axes[0], center[1]))
                y_axis = ((center[0], center[1] - axes[1]), (center[0], center[1] + axes[1]))
            elif plane == "xz":
                center = (int(round(cell.x)), int(round(cell.z * z_scale)))
                axes = (max(1, int(round(cell.a))), max(1, int(round(cell.c * z_scale))))
                x_axis = ((center[0] - axes[0], center[1]), (center[0] + axes[0], center[1]))
                y_axis = ((center[0], center[1] - axes[1]), (center[0], center[1] + axes[1]))
            else:
                center = (int(round(cell.y)), int(round(cell.z * z_scale)))
                axes = (max(1, int(round(cell.b))), max(1, int(round(cell.c * z_scale))))
                x_axis = ((center[0] - axes[0], center[1]), (center[0] + axes[0], center[1]))
                y_axis = ((center[0], center[1] - axes[1]), (center[0], center[1] + axes[1]))
            draw_ellipse_outline(overlay, center, axes, color, thickness)
            draw_ellipse_outline(overlay, center, (max(1, axes[0] // 2), max(1, axes[1] // 2)), color, 1)
            draw_line(overlay, x_axis[0], x_axis[1], (255, 80, 80), 1)
            draw_line(overlay, y_axis[0], y_axis[1], (80, 210, 255), 1)
            for handle in (x_axis[0], x_axis[1], y_axis[0], y_axis[1]):
                draw_circle(overlay, handle, 5 if selected else 3, (245, 245, 245), filled=False)
            dot_color = (0, 0, 255) if selected else (0, 130, 255)
            draw_circle(overlay, center, 4 if selected else 3, dot_color, filled=True)
            blend_overlay(image, overlay, alpha)
        return image

    def _install_shortcuts(self) -> None:
        # Key handling is centralized in eventFilter(). Qt shortcuts and napari
        # key bindings can both receive the same physical key press, which made a
        # single movement request run more than once and could leave the viewer
        # doing repeated layer updates. Keeping this method as a no-op preserves
        # the old call site while making keyboard edits deterministic.
        return

    def nudge_selected(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> None:
        cell = self.selected_cell
        if cell is None:
            return
        if self._cell_rotation_mode:
            self._restore_rotation_locked_cell_state()
            self._cell_to_controls()
            return
        self._push_geometry_undo()
        cell.x += dx
        cell.y += dy
        cell.z += dz
        self._clamp_cell_to_volume(cell)
        self._cell_to_controls()
        self._update_selected_list_item()
        self.update_napari_edit_layers()
        self._mark_initializer_dirty()

    def scale_selected(self, delta: float) -> None:
        cell = self.selected_cell
        if cell is None:
            return
        if self._cell_rotation_mode:
            self._restore_rotation_locked_cell_state()
            self._cell_to_controls()
            return
        self._push_geometry_undo()
        cell.a = max(1.0, cell.a + delta)
        cell.b = max(1.0, cell.b + delta)
        cell.c = max(1.0, cell.c + delta * 0.5)
        self._cell_to_controls()
        self._update_selected_list_item()
        self.update_napari_edit_layers()
        self._mark_initializer_dirty()

    def _clamp_cell_to_volume(self, cell: ManualCell) -> None:
        if self.volume is None:
            return
        z, y, x = self.volume.shape
        cell.x = float(np.clip(cell.x, 0, x - 1))
        cell.y = float(np.clip(cell.y, 0, y - 1))
        cell.z = float(np.clip(cell.z, 0, z - 1))

    # ------------------------------------------------------------------
    # Diagnostic mode: attach human eye observations to specific cells.
    #
    # The value here is precision of reference. Saying "these ones are over
    # split" is only useful to a model if the file says exactly which centers
    # were meant, in the coordinates the run used, next to the config and log
    # that produced them. Everything below exists to keep that link exact.
    # ------------------------------------------------------------------

    def diagnostic_mode_enabled(self) -> bool:
        return bool(getattr(self, "_diagnostic_mode", False))

    def set_diagnostic_mode(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == getattr(self, "_diagnostic_mode", False):
            return
        self._diagnostic_mode = enabled
        button = getattr(self, "diagnostic_mode_button", None)
        if button is not None:
            signals_were_blocked = button.blockSignals(True)
            try:
                button.setChecked(enabled)
            finally:
                button.blockSignals(signals_were_blocked)
            button.update()
        if not enabled:
            self.clear_diagnostic_selection()
        self._sync_diagnostic_selection_layer()
        self._sync_diagnostic_sphere_layer()
        self._sync_diagnostic_number_layer()
        self._sync_diagnostic_only_controls()
        self._apply_diagnostic_center_style()
        self._show_rotation_mode_feedback(
            "Diagnostic mode on. Shift click cells, then right click to label."
            if enabled
            else "Diagnostic mode off",
            2600,
        )

    def diagnostic_selection(self) -> list[int]:
        return list(getattr(self, "_diagnostic_selection", []))

    def clear_diagnostic_selection(self) -> None:
        if getattr(self, "_diagnostic_selection", None):
            self._diagnostic_selection = []
            self._sync_diagnostic_selection_layer()

    def toggle_diagnostic_cell(self, index: int) -> bool:
        """Add or drop one cell. Returns True when it ended up selected."""

        if not (0 <= int(index) < len(self.cells)):
            return False
        index = int(index)
        selection = list(getattr(self, "_diagnostic_selection", []))
        if index in selection:
            selection.remove(index)
            selected = False
        else:
            selection.append(index)
            selected = True
        self._diagnostic_selection = selection
        self._sync_diagnostic_selection_layer()
        return selected

    def _nearest_cell_index(self, xyz, *, reach: float = 1.9) -> int | None:
        """Cell nearest a picked point, or None when the click missed.

        ``xyz`` is a voxel coordinate, the same thing the existing ray picker
        returns. Distance is compared in physical units, because a voxel
        radius means very different things in Z and XY on an anisotropic
        stack, and the tolerance is the cell's own size rather than a fixed
        number so it adapts to the dataset instead of being tuned by hand.
        """

        if not self.cells or xyz is None:
            return None
        try:
            point = np.asarray(xyz, dtype=np.float64).reshape(-1)[:3]
        except (TypeError, ValueError):
            return None
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            return None
        centers = np.asarray(
            [(cell.x, cell.y, cell.z) for cell in self.cells], dtype=np.float64
        )
        # Semi axes are already in the same voxel units as the coordinates, so
        # dividing by them asks the only question that matters: is the click
        # inside this cell's own ellipsoid. Scoring by a single averaged
        # radius instead would let a stack with coarse Z spacing widen the
        # tolerance sideways too, and start grabbing neighbours in XY.
        radii = np.abs(
            np.asarray(
                [(cell.a, cell.b, cell.c) for cell in self.cells], dtype=np.float64
            )
        )
        radii[radii < 1e-3] = 1e-3
        normalized = np.linalg.norm((centers - point[None, :]) / radii, axis=1)
        nearest = int(np.argmin(normalized))
        if float(normalized[nearest]) > float(reach):
            return None
        return nearest

    def _diagnostic_mouse_pick(self, viewer, event) -> None:
        """Shift click on the canvas adds or drops one cell.

        This runs as a Napari mouse callback rather than off a raw Qt event,
        so the click is resolved by the same ray picker the rest of the editor
        already relies on. The first version mapped canvas pixels by hand
        through an API that was never verified here, and when that returned
        nothing the click was swallowed in silence, which is why selecting
        appeared to do nothing at all.
        """

        del viewer
        if not self.diagnostic_mode_enabled():
            return
        if getattr(event, "type", None) != "mouse_press":
            return
        modifiers = tuple(getattr(event, "modifiers", ()) or ())
        if not any(str(modifier).lower().endswith("shift") for modifier in modifiers):
            return
        if not self._is_left_mouse_button(getattr(event, "button", None)):
            return
        xyz = self._record_last_world_click(event)
        index = self._nearest_cell_index(xyz)
        if index is None:
            self._show_rotation_mode_feedback(
                "No cell under the pointer. Shift click closer to a center.", 1800
            )
            return
        selected = self.toggle_diagnostic_cell(index)
        count = len(self.diagnostic_selection())
        self._show_rotation_mode_feedback(
            f"{'Selected' if selected else 'Removed'} {self.cells[index].name}"
            f"   ·   {count} cell{'s' if count != 1 else ''} selected",
            2000,
        )

    def _install_diagnostic_mouse_pick(self) -> None:
        if self.napari_viewer is None or getattr(self, "_diagnostic_pick_bound", False):
            return
        try:
            callbacks = self.napari_viewer.mouse_drag_callbacks
            if self._diagnostic_mouse_pick not in callbacks:
                callbacks.insert(0, self._diagnostic_mouse_pick)
            self._diagnostic_pick_bound = True
        except Exception as exc:
            self._log_napari_error("_install_diagnostic_mouse_pick", exc)

    def _sync_diagnostic_selection_layer(self) -> None:
        """Ring the selected cells so the choice is visible before labelling."""

        # Prune before anything can bail out. A dataset switch leaves fewer
        # cells behind, and a selection still pointing past the end would blow
        # up the moment someone tried to label it.
        selection = [
            index
            for index in getattr(self, "_diagnostic_selection", [])
            if 0 <= index < len(self.cells)
        ]
        self._diagnostic_selection = selection
        if self.napari_viewer is None:
            return
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        if not selection:
            if DIAGNOSTIC_SELECTION_LAYER_NAME in layers:
                self._set_layer_attr_if_changed(
                    layers[DIAGNOSTIC_SELECTION_LAYER_NAME], "visible", False
                )
            return
        points = np.asarray(
            [
                (self.cells[index].z, self.cells[index].y, self.cells[index].x)
                for index in selection
            ],
            dtype=np.float32,
        )
        if DIAGNOSTIC_SELECTION_LAYER_NAME in layers:
            layer = layers[DIAGNOSTIC_SELECTION_LAYER_NAME]
            try:
                layer.data = points
                self._set_layer_attr_if_changed(layer, "scale", self._layer_scale())
                self._set_layer_attr_if_changed(layer, "visible", True)
                return
            except Exception:
                self._remove_napari_layer(DIAGNOSTIC_SELECTION_LAYER_NAME)
        layer = self._add_diagnostic_selection_points(points)
        if layer is not None:
            self._set_layer_mode(layer, "pan_zoom")

    def _add_diagnostic_selection_points(self, points: np.ndarray):
        """Ring the picked cells brightly enough to read against the volume.

        Napari renamed the outline keywords from edge_* to border_*, so both
        spellings are attempted, then a bare call as the last resort. A halo
        that silently fails to appear would leave the user with no way to tell
        a registered click from a missed one.
        """

        base = {
            "name": DIAGNOSTIC_SELECTION_LAYER_NAME,
            "scale": self._layer_scale(),
            # Deliberately much larger than the centre dot it surrounds, so
            # the halo reads as a selection rather than a recoloured point.
            "size": self._diagnostic_center_marker_size() * 1.5,
            "face_color": "#FF3B6B22",
            "blending": "translucent_no_depth",
            "opacity": 0.95,
        }
        attempts = (
            {**base, "border_color": "#FFE14D", "border_width": 0.34},
            {**base, "edge_color": "#FFE14D", "edge_width": 0.34},
            base,
        )
        for index, kwargs in enumerate(attempts):
            try:
                return self.napari_viewer.add_points(points, **kwargs)
            except TypeError:
                if index == len(attempts) - 1:
                    self._log_napari_error(
                        "_add_diagnostic_selection_points",
                        "no accepted Points keyword set for the selection halo",
                    )
                    return None
            except Exception as exc:
                self._log_napari_error("_add_diagnostic_selection_points", exc)
                return None
        return None

    def _sync_diagnostic_labelled_layer(self) -> None:
        """Ring every already labelled cell, in its own label's colour.

        Without this the only way to remember which cells were covered was to
        remember, so the same cell would get described twice under different
        labels. The ring stays up for the whole session and each label owns a
        colour that also names it in the manager list.
        """

        if self.napari_viewer is None:
            return
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        points: list[tuple[float, float, float]] = []
        colors: list[str] = []
        for note_index, note in enumerate(getattr(self, "_diagnostic_notes", [])):
            colour = note_color(note_index)
            for cell in note.cells:
                points.append((float(cell.z), float(cell.y), float(cell.x)))
                colors.append(colour)
        if not points:
            if DIAGNOSTIC_LABELLED_LAYER_NAME in layers:
                self._set_layer_attr_if_changed(
                    layers[DIAGNOSTIC_LABELLED_LAYER_NAME], "visible", False
                )
            return
        data = np.asarray(points, dtype=np.float32)
        if DIAGNOSTIC_LABELLED_LAYER_NAME in layers:
            layer = layers[DIAGNOSTIC_LABELLED_LAYER_NAME]
            try:
                layer.data = data
                layer.face_color = list(colors)
                self._set_layer_attr_if_changed(layer, "scale", self._layer_scale())
                self._set_layer_attr_if_changed(layer, "visible", True)
                return
            except Exception:
                self._remove_napari_layer(DIAGNOSTIC_LABELLED_LAYER_NAME)
        # Solid spheres, not rings. A hollow outline over a bright cell is
        # mostly cell, and the label colour barely registers.
        base = {
            "name": DIAGNOSTIC_LABELLED_LAYER_NAME,
            "scale": self._layer_scale(),
            "size": self._diagnostic_center_marker_size(),
            "face_color": list(colors),
            "blending": "translucent_no_depth",
            "opacity": float(self._diagnostic_center_opacity),
        }
        attempts = (
            {**base, "border_color": "#101018", "border_width": 0.08},
            {**base, "edge_color": "#101018", "edge_width": 0.08},
            base,
        )
        for index, kwargs in enumerate(attempts):
            try:
                layer = self.napari_viewer.add_points(data, **kwargs)
                self._set_layer_mode(layer, "pan_zoom")
                return
            except TypeError:
                if index == len(attempts) - 1:
                    self._log_napari_error(
                        "_sync_diagnostic_labelled_layer",
                        "no accepted Points keyword set for labelled rings",
                    )
            except Exception as exc:
                self._log_napari_error("_sync_diagnostic_labelled_layer", exc)
                return

    def manage_diagnostic_labels(self) -> None:
        """Open the panel that edits labels written earlier in this session."""

        from .diagnostic_dialog import DiagnosticLabelManager

        notes = list(getattr(self, "_diagnostic_notes", []))
        if not notes:
            QtWidgets.QMessageBox.information(
                self,
                "No labels yet",
                "Shift click some cells and add a label first.",
            )
            return
        dialog = DiagnosticLabelManager(
            notes,
            selection_summary=[
                self._diagnostic_cell_summary(index)
                for index in self.diagnostic_selection()
            ],
            parent=self,
        )
        dialog.attachRequested.connect(self._attach_selection_to_note)
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        self._diagnostic_notes = dialog.result_notes()
        self._sync_diagnostic_labelled_layer()
        self._sync_diagnostic_sphere_layer()
        self._sync_diagnostic_number_layer()
        self._show_rotation_mode_feedback(
            f"{len(self._diagnostic_notes)} label"
            f"{'s' if len(self._diagnostic_notes) != 1 else ''} on this frame",
            2200,
        )

    def _attach_selection_to_note(self, note_index: int) -> None:
        """Add the current canvas selection to a label already written."""

        notes = list(getattr(self, "_diagnostic_notes", []))
        if not 0 <= int(note_index) < len(notes):
            return
        note = notes[int(note_index)]
        known = {cell.name for cell in note.cells}
        for index in self.diagnostic_selection():
            cell = self.cells[index]
            if cell.name in known:
                continue
            note.cells.append(
                DiagnosticCell(
                    name=cell.name,
                    index=index,
                    x=float(cell.x),
                    y=float(cell.y),
                    z=float(cell.z),
                    category=str(cell.category or ""),
                )
            )
        self.clear_diagnostic_selection()
        self._sync_diagnostic_labelled_layer()

    def _raise_diagnostic_number_layer(self) -> None:
        """Keep the numbers last in the layer list, which is topmost.

        Napari draws in list order, so a number layer sitting below the mesh
        is painted over by it no matter what blending says. Being last is what
        actually makes it unoccludable.
        """

        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None or DIAGNOSTIC_NUMBER_LAYER_NAME not in layers:
            return
        try:
            layer = layers[DIAGNOSTIC_NUMBER_LAYER_NAME]
            current = list(layers).index(layer)
            last = len(layers) - 1
            if current != last:
                layers.move(current, last)
        except (AttributeError, TypeError, ValueError):
            pass

    def _diagnostic_sphere_entries(self) -> list[tuple[tuple[float, float, float], tuple]]:
        """The cells the numbers name, each with the colour its dot had."""

        entries: list[tuple[tuple[float, float, float], tuple]] = []
        seen: set[str] = set()
        for cell in self.cells:
            entries.append(
                ((float(cell.z), float(cell.y), float(cell.x)),
                 tuple(self._rgba_for_center(cell, alpha=1.0)))
            )
            seen.add(cell.name)
        for note in getattr(self, "_diagnostic_notes", []):
            for cell in note.cells:
                if cell.name in seen:
                    continue
                seen.add(cell.name)
                entries.append(
                    ((float(cell.z), float(cell.y), float(cell.x)), (1.0, 1.0, 1.0, 1.0))
                )
        return entries

    def _sync_diagnostic_sphere_layer(self) -> None:
        """Draw the center spheres as a mesh while diagnostic mode is on.

        The Points version could not do this job. Points are GL point sprites
        and the driver reports GL_ALIASED_POINT_SIZE_RANGE = (1, 64), so the
        dot stopped growing at 64 device pixels while the number, which is
        real glyph geometry with no such ceiling, kept going. Past that zoom
        the digits simply outran the sphere. Triangles have no cap, so the
        sphere holds its share of the cell at any magnification.
        """

        if self.napari_viewer is None:
            return
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        entries = self._diagnostic_sphere_entries()
        showing = (
            self.diagnostic_mode_enabled()
            and bool(entries)
            and bool(getattr(self, "_diagnostic_centers_visible", True))
        )
        if not showing:
            if DIAGNOSTIC_SPHERE_LAYER_NAME in layers:
                self._set_layer_attr_if_changed(
                    layers[DIAGNOSTIC_SPHERE_LAYER_NAME], "visible", False
                )
            return

        unit_verts, unit_faces = unit_sphere_mesh(2)
        scale = np.asarray(self._layer_scale(), dtype=np.float64)
        scale[scale == 0.0] = 1.0
        # The layer transform stretches Z, so the radius is divided by it
        # here. Without that the spheres come out as tall ellipsoids.
        radii = float(self._diagnostic_center_marker_size()) / 2.0 / scale

        vertex_blocks = []
        face_blocks = []
        color_blocks = []
        for index, (center, rgba) in enumerate(entries):
            vertex_blocks.append(np.asarray(center, dtype=np.float64) + unit_verts * radii)
            face_blocks.append(unit_faces + index * len(unit_verts))
            color_blocks.append(np.tile(np.asarray(rgba, dtype=np.float32), (len(unit_verts), 1)))
        vertices = np.concatenate(vertex_blocks).astype(np.float32)
        faces = np.concatenate(face_blocks).astype(np.uint32)
        colors = np.concatenate(color_blocks).astype(np.float32)

        opacity = float(self._diagnostic_center_opacity)
        if DIAGNOSTIC_SPHERE_LAYER_NAME in layers:
            layer = layers[DIAGNOSTIC_SPHERE_LAYER_NAME]
            try:
                layer.data = (vertices, faces)
                layer.vertex_colors = colors
                self._set_layer_attr_if_changed(layer, "scale", tuple(scale))
                self._set_layer_attr_if_changed(layer, "opacity", opacity)
                self._set_layer_attr_if_changed(layer, "visible", True)
                self._raise_diagnostic_number_layer()
                return
            except Exception:
                self._remove_napari_layer(DIAGNOSTIC_SPHERE_LAYER_NAME)
        try:
            self.napari_viewer.add_surface(
                (vertices, faces),
                name=DIAGNOSTIC_SPHERE_LAYER_NAME,
                vertex_colors=colors,
                scale=tuple(scale),
                blending="translucent_no_depth",
                opacity=opacity,
                shading="none",
            )
            self._raise_diagnostic_number_layer()
        except Exception as exc:
            # An older Napari without vertex_colors, or a stand in viewer with
            # no add_surface. The spheres are a reading aid, so losing them
            # must not take diagnostic mode down with them.
            self._log_napari_error("_sync_diagnostic_sphere_layer", exc)

    def _sync_diagnostic_number_layer(self) -> None:
        """Write each cell's number beside it while diagnostic mode is on.

        A model can only say "cell_060" and expect that to mean something if
        the number is readable in the scene. Only while the mode is on, since
        hundreds of text labels are noise the rest of the time.
        """

        if self.napari_viewer is None:
            return
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        # Live detections when there are any, plus every cell any label refers
        # to. An imported report often arrives with no detection open at all,
        # and those are precisely the cells whose numbers need reading.
        entries: list[tuple[float, float, float, str]] = []
        seen: set[str] = set()
        for cell in self.cells:
            entries.append((float(cell.z), float(cell.y), float(cell.x), cell.name))
            seen.add(cell.name)
        for note in getattr(self, "_diagnostic_notes", []):
            for cell in note.cells:
                if cell.name in seen:
                    continue
                seen.add(cell.name)
                entries.append((float(cell.z), float(cell.y), float(cell.x), cell.name))

        showing = (
            self.diagnostic_mode_enabled()
            and bool(entries)
            and bool(getattr(self, "_diagnostic_numbers_visible", True))
        )
        if not showing:
            if DIAGNOSTIC_NUMBER_LAYER_NAME in layers:
                self._set_layer_attr_if_changed(
                    layers[DIAGNOSTIC_NUMBER_LAYER_NAME], "visible", False
                )
            return
        points = np.asarray([entry[:3] for entry in entries], dtype=np.float32)
        labels = [self._short_cell_number(entry[3]) for entry in entries]
        # Anchored on the centre itself rather than offset, and drawn with no
        # depth test so the mesh cannot bury it. The offset version sat inside
        # the model and was hidden by exactly the cell it was naming.
        # Both of these live in world units, which takes two changes that
        # have to land together. This is the text half: scaling makes napari
        # divide the font by scale_factor, which _vispy/canvas.py sets to
        # 1 / camera.zoom, so the digits hold one size against the cells at
        # any magnification. The sphere half is _set_marker_scene_scaling,
        # because napari builds its markers camera independently and a lone
        # change here just makes the two drift apart in the other direction.
        #
        # blending belongs here too. VispyPointsLayer reads
        # layer.text.blending for the text node, never the layer's own
        # blending, so translucent_no_depth on the layer left the digits with
        # the default depth tested translucent and the mesh buried the middle
        # one. That is the missing digit in the middle of every number.
        text = {
            "string": "{label}",
            "size": self._diagnostic_number_text_size(),
            "color": self.diagnostic_number_color_button.swatchColor().name(),
            "anchor": "center",
            "scaling": True,
            "blending": "translucent_no_depth",
        }
        # A Napari without the scaling or blending text fields would reject
        # the dict outright and leave the frame with no numbers at all, so the
        # plain spelling stays available behind it.
        text_variants = (
            text,
            {k: v for k, v in text.items() if k not in ("scaling", "blending")},
        )
        if DIAGNOSTIC_NUMBER_LAYER_NAME in layers:
            layer = layers[DIAGNOSTIC_NUMBER_LAYER_NAME]
            try:
                layer.data = points
                layer.features = {"label": labels}
                self._first_accepted_text(layer, text_variants)
                self._set_layer_attr_if_changed(layer, "scale", self._layer_scale())
                self._set_layer_attr_if_changed(
                    layer, "opacity", float(self._diagnostic_number_opacity)
                )
                self._set_layer_attr_if_changed(layer, "visible", True)
                self._raise_diagnostic_number_layer()
                return
            except Exception:
                self._remove_napari_layer(DIAGNOSTIC_NUMBER_LAYER_NAME)
        base = {
            "name": DIAGNOSTIC_NUMBER_LAYER_NAME,
            "scale": self._layer_scale(),
            "size": 1.0,
            "face_color": "transparent",
            "border_width": 0.0,
            "border_color": "transparent",
            "features": {"label": labels},
            "blending": "translucent_no_depth",
            "opacity": float(self._diagnostic_number_opacity),
        }
        # Napari renamed border_* from edge_*, so the plain spelling has to
        # stay reachable or a rename takes the numbers out entirely.
        base_variants = (
            base,
            {k: v for k, v in base.items() if not k.startswith("border_")},
        )
        attempts = [(b, tx) for b in base_variants for tx in text_variants]
        try:
            layer = None
            for index, (base_kwargs, variant) in enumerate(attempts):
                try:
                    layer = self.napari_viewer.add_points(
                        points, **base_kwargs, text=variant
                    )
                    break
                except Exception:
                    if index == len(attempts) - 1:
                        raise
            self._set_layer_mode(layer, "pan_zoom")
            self._raise_diagnostic_number_layer()
        except Exception as exc:
            # Older Napari spells properties/text differently, and a viewer
            # can be a stand in without add_points at all. Numbers are a
            # reading aid, so losing them must never break diagnostic mode or
            # take down whatever called into it.
            self._log_napari_error("_sync_diagnostic_number_layer", exc)

    @staticmethod
    def _first_accepted_text(layer, variants):
        """Richest text spec this Napari will take."""

        for index, variant in enumerate(variants):
            try:
                layer.text = variant
                return variant
            except Exception:
                if index == len(variants) - 1:
                    raise
        return variants[-1]

    @staticmethod
    def _short_cell_number(name: str) -> str:
        """t004_cell_029 reads as 29, which is what a model refers to.

        The padding zero is dropped because it costs a glyph of width inside
        the sphere and carries nothing. Two digits are kept so the numbers
        stay a consistent width, and anything past 99 is left alone.
        """

        text = str(name)
        match = re.search(r"(\d+)\s*$", text)
        if match is None:
            return text
        digits = match.group(1)
        trimmed = digits.lstrip("0")
        if not trimmed:
            return "0"
        return trimmed.rjust(2, "0") if len(trimmed) < len(digits) else digits

    def import_generated_files(self, paths) -> bool:
        """Open one or more saved outputs and draw them together.

        A diagnostic report and the fine shape result it was written against
        are two halves of the same frame, so importing them at once is the
        normal case rather than a special one. Both kinds carry the TIFF they
        came from, which is what makes the jump automatic.
        """

        from .diagnostics import load_report

        reports: list[tuple[Path, dict]] = []
        masks: list[Path] = []
        tiff: Path | None = None
        frame_index = -1
        problems: list[str] = []

        for raw in paths:
            path = Path(raw)
            if path.is_dir():
                manifest = load_report(path / "result.json")
                if manifest is None:
                    problems.append(f"{path.name}: no readable result.json")
                    continue
                source = str(manifest.get("source_tiff", "") or "")
                if source and tiff is None:
                    tiff = Path(source)
                try:
                    frame_index = max(frame_index, int(manifest.get("frame", -1)))
                except (TypeError, ValueError):
                    pass
                found = sorted(path.rglob("instance_labels.tif"))
                if found:
                    masks.append(found[0])
                else:
                    problems.append(f"{path.name}: no instance_labels.tif inside")
                continue

            payload = load_report(path)
            if payload is None:
                problems.append(f"{path.name}: not a readable report")
                continue
            reports.append((path, payload))
            frame = payload.get("frame", {}) if isinstance(payload, dict) else {}
            if tiff is None and frame.get("path"):
                tiff = Path(str(frame["path"]))
            try:
                frame_index = max(frame_index, int(frame.get("sequence_index", -1)))
            except (TypeError, ValueError):
                pass
            mask = (payload.get("artifacts", {}) or {}).get("fine_shape_mask")
            if mask:
                masks.append(Path(str(mask)))

        if tiff is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Nothing to open",
                "None of the selected files record which TIFF they came from."
                + ("\n\n" + "\n".join(problems) if problems else ""),
            )
            return False
        if not tiff.exists():
            QtWidgets.QMessageBox.warning(
                self,
                "Source data is unavailable",
                f"The frame these files came from is not reachable.\n\n{tiff}",
            )
            return False

        loaded = self._open_imported_source(tiff, frame_index)
        if not loaded:
            return False

        for path, payload in reports:
            self._diagnostic_notes = notes_from_payload(payload)
            self._diagnostic_report_path = path
        for mask in masks:
            if not mask.exists():
                problems.append(f"{mask.name}: mask file is gone")
                continue
            try:
                self._load_fine_topology_layer(mask)
            except Exception as exc:
                problems.append(f"{mask.name}: {exc}")

        if reports:
            self.set_diagnostic_mode(True)
        self._sync_diagnostic_labelled_layer()
        self._sync_diagnostic_sphere_layer()
        self._sync_diagnostic_number_layer()

        summary = [
            f"Opened {tiff.name}",
            f"{len(reports)} diagnostic report(s), {len(masks)} 3D model(s).",
        ]
        if problems:
            summary.append("")
            summary.extend(problems)
        QtWidgets.QMessageBox.information(self, "Imported", "\n".join(summary))
        return True

    def _open_imported_source(self, tiff: Path, frame_index: int) -> bool:
        """Load the frame the imported files belong to."""

        try:
            already_open = (
                self.volume_path is not None
                and Path(self.volume_path).resolve() == tiff.resolve()
            )
        except OSError:
            already_open = False
        if not already_open:
            try:
                if not self.load_tiff_folder(tiff.parent, reset_voxel_calibration=True):
                    return False
            except Exception as exc:
                self._show_tiff_load_error(tiff, exc)
                return False
        if 0 <= frame_index < len(self.volume_paths):
            self.set_sequence_index(frame_index)
        else:
            for index, path in enumerate(self.volume_paths):
                if path.name == tiff.name:
                    self.set_sequence_index(index)
                    break
        return True

    def import_diagnostic_report(self) -> bool:
        """Reopen a saved report so its labels can be reviewed and edited."""

        from .diagnostics import diagnostics_root, load_report

        start = diagnostics_root()
        try:
            start.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        chosen = choose_open_file(
            self,
            "Open diagnostic report",
            "diagnostic_report",
            str(start),
            "Diagnostic reports (*.json);;All files (*)",
        )
        if not chosen:
            return False
        path = Path(chosen)
        payload = load_report(path)
        if payload is None:
            QtWidgets.QMessageBox.warning(
                self, "Cannot read report", f"That file is not a readable report.\n\n{path}"
            )
            return False
        notes = notes_from_payload(payload)
        self._diagnostic_notes = notes
        self._diagnostic_report_path = path
        self.clear_diagnostic_selection()

        frame = payload.get("frame", {}) if isinstance(payload, dict) else {}
        wanted_index = frame.get("sequence_index", -1)
        jumped = False
        try:
            wanted_index = int(wanted_index)
        except (TypeError, ValueError):
            wanted_index = -1
        if 0 <= wanted_index < len(self.volume_paths) and wanted_index != self.current_volume_index:
            self.set_sequence_index(wanted_index)
            jumped = True

        self.set_diagnostic_mode(True)
        self._sync_diagnostic_labelled_layer()
        self._sync_diagnostic_sphere_layer()
        self._sync_diagnostic_number_layer()
        dataset = payload.get("dataset", {}).get("name", "") if isinstance(payload, dict) else ""
        matched = sum(
            1
            for note in notes
            for cell in note.cells
            if any(existing.name == cell.name for existing in self.cells)
        )
        total = sum(len(note.cells) for note in notes)
        QtWidgets.QMessageBox.information(
            self,
            "Report imported",
            f"{len(notes)} label(s) from {dataset or path.stem}.\n"
            f"{matched} of {total} cells match the detections open right now."
            + (f"\n\nJumped to frame index {wanted_index}." if jumped else "")
            + ("\n\nSaving will overwrite this file." if notes else ""),
        )
        return True

    def _diagnostic_cell_summary(self, index: int) -> str:
        cell = self.cells[index]
        return f"{cell.name}  ·  x {cell.x:.1f}  y {cell.y:.1f}  z {cell.z:.1f}"

    def _diagnostic_context_menu(self, global_position: QtCore.QPoint) -> None:
        """Right click menu on the canvas while diagnostic mode is on."""

        selection = self.diagnostic_selection()
        notes = list(getattr(self, "_diagnostic_notes", []))
        menu = QtWidgets.QMenu(self)
        if not selection:
            # A greyed out "0 selected" tells the user nothing about why. Say
            # what to do instead, since a dead menu item reads as a bug.
            hint = menu.addAction("Shift click a cell center to select it first")
            hint.setEnabled(False)
            menu.addSeparator()
        add = menu.addAction(
            f"Add label for {len(selection)} selected cell"
            f"{'s' if len(selection) != 1 else ''}…"
        )
        add.setEnabled(bool(selection))
        add.triggered.connect(self.add_diagnostic_label)
        manage = menu.addAction(f"Manage {len(notes)} label{'s' if len(notes) != 1 else ''}…")
        manage.setEnabled(bool(notes))
        manage.triggered.connect(self.manage_diagnostic_labels)
        clear = menu.addAction("Clear selection")
        clear.setEnabled(bool(selection))
        clear.triggered.connect(self.clear_diagnostic_selection)
        menu.addSeparator()
        undo = menu.addAction(
            f"Remove last label ({notes[-1].observation.splitlines()[0][:34]}…)"
            if notes
            else "Remove last label"
        )
        undo.setEnabled(bool(notes))
        undo.triggered.connect(self.remove_last_diagnostic_label)
        save = menu.addAction(f"Save report ({len(notes)} label{'s' if len(notes) != 1 else ''})")
        save.setEnabled(bool(notes))
        save.triggered.connect(self.save_diagnostic_report)
        menu.addSeparator()
        import_action = menu.addAction("Import a saved report…")
        import_action.triggered.connect(self.import_diagnostic_report)
        reveal = menu.addAction("Reveal report folder")
        reveal.triggered.connect(self.reveal_diagnostic_reports)
        menu.exec_(global_position)

    def add_diagnostic_label(self) -> None:
        selection = self.diagnostic_selection()
        if not selection:
            return
        dialog = DiagnosticLabelDialog(
            [self._diagnostic_cell_summary(index) for index in selection],
            self,
        )
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        observation = dialog.observation_text()
        if not observation:
            return
        note = DiagnosticNote(
            observation=observation,
            cells=[
                DiagnosticCell(
                    name=self.cells[index].name,
                    index=index,
                    x=float(self.cells[index].x),
                    y=float(self.cells[index].y),
                    z=float(self.cells[index].z),
                    category=str(self.cells[index].category or ""),
                )
                for index in selection
            ],
            created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        )
        notes = list(getattr(self, "_diagnostic_notes", []))
        notes.append(note)
        self._diagnostic_notes = notes
        self._sync_diagnostic_labelled_layer()
        self._sync_diagnostic_sphere_layer()
        self._sync_diagnostic_number_layer()
        # Clearing after labelling is what makes several observations on one
        # frame quick: select, label, select the next group, label again.
        self.clear_diagnostic_selection()
        self._show_rotation_mode_feedback(
            f"Label added. {len(notes)} on this frame.", 2400
        )

    def remove_last_diagnostic_label(self) -> None:
        notes = list(getattr(self, "_diagnostic_notes", []))
        if not notes:
            return
        notes.pop()
        self._diagnostic_notes = notes
        self._sync_diagnostic_labelled_layer()
        self._show_rotation_mode_feedback(
            f"Label removed. {len(notes)} left on this frame.", 2200
        )

    def _build_diagnostic_report(self) -> DiagnosticReport:
        dataset_path = self.volume_source_path or self.volume_path
        dataset_name = dataset_path.name if dataset_path is not None else "unknown dataset"
        config_text = ""
        combo = getattr(self, "auto_config_path", None)
        if combo is not None:
            config_text = str(combo.text() or "")
        config_name = Path(config_text).name if config_text else "no config"
        frame_path = self.volume_path
        frame_number = (
            _frame_number_from_path(frame_path, self.current_volume_index)
            if frame_path is not None
            else -1
        )
        return DiagnosticReport(
            dataset_name=dataset_name,
            dataset_path=str(dataset_path) if dataset_path is not None else "",
            frame_path=str(frame_path) if frame_path is not None else "",
            frame_number=int(frame_number),
            frame_index=int(self.current_volume_index),
            config_path=config_text,
            config_name=config_name,
            voxel_size_xyz=(
                float(self.voxel_x.value()),
                float(self.voxel_y.value()),
                float(self.voxel_z.value()),
            ),
            total_detected_cells=len(self.cells),
            notes=list(getattr(self, "_diagnostic_notes", [])),
            detections=[
                {
                    "name": cell.name,
                    "index": index,
                    "x": float(cell.x),
                    "y": float(cell.y),
                    "z": float(cell.z),
                    "a": float(cell.a),
                    "b": float(cell.b),
                    "c": float(cell.c),
                    "theta_x": float(cell.theta_x),
                    "theta_y": float(cell.theta_y),
                    "theta_z": float(cell.theta_z),
                    "category": str(cell.category or ""),
                }
                for index, cell in enumerate(self.cells)
            ],
            artifacts=self._diagnostic_artifacts(),
            run_log=list(getattr(self, "_auto_detect_log_lines", [])),
        )

    def _diagnostic_artifacts(self) -> dict:
        """Point at the heavy outputs rather than inlining them.

        The instance mask alone is tens of megabytes. Referencing it keeps the
        report something a model can actually read while still saying exactly
        which 3D model the observations were made against.
        """

        artifacts: dict[str, str] = {}
        mask = getattr(self, "_fine_topology_mask_path", None)
        if mask is not None:
            artifacts["fine_shape_mask"] = str(mask)
        spec = getattr(self, "_fine_topology_spec", None)
        if spec is not None:
            artifacts["fine_shape_prototype"] = str(getattr(spec, "name", ""))
        source = getattr(self, "_last_auto_import_csv_path", None)
        if source is not None:
            artifacts["cells_csv"] = str(source)
        return artifacts

    def save_diagnostic_report(self) -> Path | None:
        notes = list(getattr(self, "_diagnostic_notes", []))
        if not notes:
            QtWidgets.QMessageBox.information(
                self,
                "Nothing to save",
                "Add at least one label before saving a diagnostic report.",
            )
            return None
        report = self._build_diagnostic_report()
        source = getattr(self, "_diagnostic_report_path", None)
        try:
            target = (
                save_report_to(report, source)
                if source is not None
                else save_report(report)
            )
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Cannot save report",
                f"The diagnostic report could not be written.\n\n{exc}",
            )
            return None
        self._append_auto_log(
            f"Diagnostic report saved with {len(notes)} label(s): {target}"
        )
        QtWidgets.QMessageBox.information(
            self,
            "Diagnostic report saved",
            f"{len(notes)} label(s) for frame {report.frame_number}.\n\n{target}",
        )
        return target

    def reveal_diagnostic_reports(self) -> None:
        from .diagnostics import diagnostics_root

        root = diagnostics_root()
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(root)))

    def _layer_scale(self) -> tuple[float, float, float]:
        return (self.voxel_z.value(), self.voxel_y.value(), self.voxel_x.value())

    def _volume_layer_data(self):
        if len(self.volume_paths) > 1 and self._sequence_volume is not None:
            return self._sequence_volume
        return self.volume

    def _volume_layer_scale(self) -> tuple[float, ...]:
        spatial_scale = self._layer_scale()
        data = self._volume_layer_data()
        if data is not None and int(getattr(data, "ndim", 0)) == 4:
            return (1.0, *spatial_scale)
        return spatial_scale

    def open_napari_adjuster(self) -> None:
        if self.volume is None:
            QtWidgets.QMessageBox.warning(self, "No frame", "Open a frame TIFF stack before opening Napari.")
            return
        try:
            import napari
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Napari unavailable", f"Cannot import napari:\n{exc}")
            return

        try:
            if self.napari_viewer is None:
                try:
                    self.napari_viewer = napari.Viewer(
                        title="CellUniverse Manual Initial 3D Adjuster",
                        ndisplay=3,
                        show=False,
                    )
                except TypeError:
                    self.napari_viewer = napari.Viewer(
                        title="CellUniverse Manual Initial 3D Adjuster",
                        ndisplay=3,
                    )
                self._install_napari_key_bindings()
                self._install_napari_auto_mouse_gate()
                self._embed_napari_window()
            # _sync_napari_volume already detects a changed path or missing
            # layer.  Forcing here used to reload and re-upload the TIFF every
            # time a cell was added or the editor was focused.
            self._sync_napari_volume(force=False)
            self.sync_napari()
            self._embed_napari_window()
            self._install_napari_rotation_canvas_filter()
            if self.napari_viewer is not None and getattr(self.napari_viewer, "dims", None) is not None:
                self.napari_viewer.dims.ndisplay = 3
            if self.napari_viewer is not None:
                self.napari_viewer.window.qt_viewer.canvas.native.setFocus()
        except Exception as exc:
            self._log_napari_error("open_napari_adjuster", exc)
            QtWidgets.QMessageBox.critical(self, "Napari launch failed", f"Cannot open the 3D adjuster:\n{exc}")

    def _embed_napari_window(self) -> None:
        if self.napari_viewer is None:
            return
        # Napari's native Ctrl/Command+N action inserts the current clipboard
        # image as a new Image layer. Studio reserves this shortcut for a new
        # mature cell, so disable only the conflicting native shortcut before
        # the embedded canvas can receive user input.
        self._disable_napari_clipboard_image_shortcut()
        self._remove_orphaned_clipboard_image_layers()
        qt_window = self._napari_qt_main_window_widget()
        if qt_window is None:
            qt_window = self._napari_qt_viewer_widget()
        if qt_window is None:
            return
        if self._embedded_napari_widget is not None and self._embedded_napari_widget is not qt_window:
            self.viewer_host_layout.removeWidget(self._embedded_napari_widget)
            self._embedded_napari_widget.setParent(None)
            self._embedded_napari_widget.deleteLater()
            self._embedded_napari_widget = None
        if self._embedded_napari_widget is not qt_window:
            self.workspace_empty_page.hide()
            self._sync_recent_tiff_native_glass()
            qt_window.setParent(self.viewer_host)
            qt_window.setWindowFlags(QtCore.Qt.Widget)
            if hasattr(qt_window, "menuBar"):
                qt_window.menuBar().hide()
            if hasattr(qt_window, "statusBar"):
                qt_window.statusBar().hide()
            self.viewer_host_layout.addWidget(qt_window, 1)
            self._embedded_napari_widget = qt_window
        else:
            self.workspace_empty_page.hide()
            self._sync_recent_tiff_native_glass()
            if hasattr(qt_window, "statusBar"):
                qt_window.statusBar().hide()
        self._set_napari_native_tools_visible(self._napari_native_tools_visible)
        self._connect_napari_dimension_display()
        self._update_napari_dimension_controls()
        qt_window.show()
        self.viewer_host.position_corner_widget()
        self.viewer_host.position_top_right_panel_widget()

    def _napari_qt_main_window_widget(self):
        if self.napari_viewer is None:
            return None
        window = getattr(self.napari_viewer, "window", None)
        return getattr(window, "_qt_window", None)

    def _napari_qt_viewer_widget(self):
        if self.napari_viewer is None:
            return None
        window = getattr(self.napari_viewer, "window", None)
        qt_viewer = getattr(window, "_qt_viewer", None)
        if qt_viewer is None:
            qt_viewer = getattr(window, "qt_viewer", None)
        if qt_viewer is not None:
            return qt_viewer
        qt_window = getattr(window, "_qt_window", None)
        return getattr(qt_window, "_qt_viewer", None)

    def _napari_native_docks(self) -> list[QtWidgets.QWidget]:
        qt_viewer = self._napari_qt_viewer_widget()
        if qt_viewer is None:
            return []
        docks: list[QtWidgets.QWidget] = []
        for name in ("dockLayerControls", "dockLayerList"):
            try:
                dock = getattr(qt_viewer, name, None)
            except Exception:
                self._log_napari_error(f"load_{name}", traceback.format_exc())
                continue
            if isinstance(dock, QtWidgets.QWidget):
                docks.append(dock)
        return docks

    def toggle_napari_native_tools(self) -> None:
        self._set_napari_native_tools_visible(not self._napari_native_tools_visible)

    def _set_napari_native_tools_visible(self, visible: bool) -> None:
        visible = bool(visible)
        docks = self._napari_native_docks()
        if visible and not docks:
            visible = False
        self._napari_native_tools_visible = visible
        for dock in docks:
            dock.setVisible(visible)
            if visible:
                dock.raise_()
        if hasattr(self, "workspace_napari_tools_button"):
            self.workspace_napari_tools_button.setChecked(visible)
            action = "Hide napari tools" if visible else "Show napari tools"
            self.workspace_napari_tools_button.setToolTip(action)
            self.workspace_napari_tools_button.setAccessibleName(action)
        if hasattr(self, "viewer_host"):
            self.viewer_host.position_corner_widget()

    def toggle_voxel_display_panel(self, visible: bool | None = None) -> None:
        if visible is None:
            visible = self.voxel_display_panel.isHidden()
        visible = bool(visible)
        if not visible and self._voxel_native_glass_result in (1, 2):
            # Remove the native sibling before hiding its Qt host.  Otherwise
            # Cocoa may keep the last glass frame visible and it can cover the
            # canvas even though Qt already considers the panel closed.
            remove_macos_vibrancy(self.voxel_display_panel)
            self._voxel_native_glass_result = 0
            self._voxel_native_glass_attempts = 0
            set_native_glass_state(self.voxel_display_panel, 0)
        self.voxel_display_panel.setVisible(visible)
        self.voxel_display_toggle_button.setChecked(visible)
        self.settings.setValue("initializer/voxel_display_panel_open", visible)
        self.settings.sync()
        self._refresh_voxel_display_toggle()
        self._schedule_voxel_panel_resize()
        if not visible:
            self.viewer_host.update()
        elif self._voxel_native_glass_result in (1, 2):
            if not synchronize_macos_vibrancy(self.voxel_display_panel):
                self._voxel_native_glass_result = 0
                self._voxel_native_glass_attempts = 0
                set_native_glass_state(self.voxel_display_panel, 0)
                if visible:
                    QtCore.QTimer.singleShot(0, self._install_voxel_display_native_glass)
        elif visible:
            QtCore.QTimer.singleShot(0, self._install_voxel_display_native_glass)

    @staticmethod
    def _uses_dark_theme() -> bool:
        app = QtWidgets.QApplication.instance()
        if app is None:
            return True
        configured = str(app.property("cellGenesisTheme") or "").lower()
        if configured in {"dark", "light"}:
            return configured == "dark"
        return app.palette().color(QtGui.QPalette.Window).lightnessF() < 0.5

    def _overlay_glass_tint(self, surface: str) -> tuple[float, float, float, float]:
        if self._uses_dark_theme():
            return {
                "voxel": (0.22, 0.10, 0.36, 0.16),
                "dataset": (0.10, 0.16, 0.25, 0.10),
                "recent": (0.22, 0.10, 0.36, 0.16),
                # The timeline and its transport keep the lightest tint in
                # the app. A heavier one turned the Cocoa lens into a flat
                # plate and hid the video running behind the bar.
                "sequence": (0.08, 0.12, 0.22, 0.03),
                "control": (0.14, 0.17, 0.23, 0.09),
            }.get(surface, (0.14, 0.17, 0.23, 0.20))
        return {
            "voxel": (0.72, 0.62, 0.94, 0.34),
            "dataset": (0.68, 0.82, 0.98, 0.32),
            "recent": (0.77, 0.68, 0.96, 0.34),
            "sequence": (0.72, 0.68, 0.94, 0.12),
            "control": (0.88, 0.92, 1.00, 0.13),
        }.get(surface, (0.88, 0.92, 1.00, 0.30))

    def _install_voxel_display_native_glass(self, allow_hidden: bool = False) -> None:
        """Attach packaged macOS glass after the native overlay has a parent view."""

        panel = getattr(self, "voxel_display_panel", None)
        if panel is None or (
            not panel.isVisible() and not (allow_hidden and not panel.isHidden())
        ):
            return
        if self._voxel_native_glass_result in (1, 2):
            return
        if self._voxel_native_glass_attempts >= 3:
            return
        self._voxel_native_glass_attempts += 1
        tint = self._overlay_glass_tint("voxel")
        self._voxel_native_glass_result = apply_macos_vibrancy(
            panel,
            corner_radius=13.0,
            tint_red=tint[0],
            tint_green=tint[1],
            tint_blue=tint[2],
            tint_alpha=tint[3],
            dark_theme=self._uses_dark_theme(),
        )
        set_native_glass_state(panel, self._voxel_native_glass_result)
        if (
            self._voxel_native_glass_result == 0
            and self._voxel_native_glass_attempts < 3
            and os.environ.get("CELL_GENESIS_APP_CONTENTS")
        ):
            QtCore.QTimer.singleShot(120, self._install_voxel_display_native_glass)

    def _prepare_native_glass_control(self, control: QtWidgets.QWidget) -> None:
        """Use native glass only for timeline transport and overlay controls.

        Native AppKit siblings do not participate in a Qt scroll area's clip
        region.  Making every Voxel button native therefore left controls on
        the canvas after the panel was shortened, and dozens of materials were
        rebuilt on every theme/page refresh.  Large panels already supply the
        actual optical material, while normal Qt controls keep the same visual
        styling without extra native windows.
        """

        native_names = {
            "SequencePreviousButton",
            "SequencePlayButton",
            "SequenceNextButton",
            "SequenceOverlayToggle",
        }
        if control.objectName() not in native_names:
            control.setAttribute(QtCore.Qt.WA_StyledBackground, True)
            control.setProperty("nativeGlassControl", False)
            control.setProperty("nativeGlassActive", False)
            control.setProperty("nativeGlassResult", 0)
            return

        control.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        control.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        control.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        control.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        control.setAutoFillBackground(False)
        control.setProperty("nativeGlassControl", True)
        self._native_glass_controls[control] = (0, 0)

    def _unprepare_native_glass_control(self, control: QtWidgets.QWidget) -> None:
        result, _attempts = self._native_glass_controls.pop(control, (0, 0))
        if result in (1, 2):
            remove_macos_vibrancy(control)
        set_native_glass_state(control, 0)

    def _install_native_glass_control(
        self,
        control: QtWidgets.QWidget,
        allow_hidden: bool = False,
    ) -> None:
        result, attempts = self._native_glass_controls.get(control, (0, 0))
        if result in (1, 2) or attempts >= 3:
            return
        if bool(control.property("deferNativeGlassUntilVisible")) and not control.isVisible():
            return
        if not control.isVisible() and not (allow_hidden and not control.isHidden()):
            return
        if not allow_hidden and not self.isVisible():
            return
        attempts += 1
        requested_radius = control.property("nativeGlassCornerRadius")
        requested_alpha = control.property("nativeGlassTintAlpha")
        corner_radius = (
            float(requested_radius)
            if requested_radius is not None
            else max(6.0, min(12.0, float(control.height()) * 0.28))
        )
        theme_tint = self._overlay_glass_tint("control")
        requested_tint_alpha = (
            float(requested_alpha) if requested_alpha is not None else theme_tint[3]
        )
        tint_alpha = (
            requested_tint_alpha
            if self._uses_dark_theme()
            else max(theme_tint[3], requested_tint_alpha)
        )
        result = apply_macos_vibrancy(
            control,
            corner_radius=corner_radius,
            tint_red=theme_tint[0],
            tint_green=theme_tint[1],
            tint_blue=theme_tint[2],
            tint_alpha=tint_alpha,
            dark_theme=self._uses_dark_theme(),
        )
        self._native_glass_controls[control] = (result, attempts)
        set_native_glass_state(control, result)
        if result == 0 and attempts < 3 and os.environ.get("CELL_GENESIS_APP_CONTENTS"):
            QtCore.QTimer.singleShot(
                120,
                lambda target=control: self._install_native_glass_control(target),
            )

    def _install_native_glass_controls(self, allow_hidden: bool = False) -> None:
        for control in tuple(self._native_glass_controls):
            self._install_native_glass_control(control, allow_hidden=allow_hidden)

    def _remove_native_glass_controls(self) -> None:
        for control, (result, _attempts) in tuple(self._native_glass_controls.items()):
            if result in (1, 2):
                remove_macos_vibrancy(control)
            self._native_glass_controls[control] = (0, 0)
            set_native_glass_state(control, 0)

    def _install_overlay_native_glass(
        self,
        panel: QtWidgets.QWidget,
        result_name: str,
        attempts_name: str,
        retry,
        *,
        corner_radius: float,
        tint: tuple[float, float, float, float],
        allow_hidden: bool = False,
    ) -> None:
        if (
            not panel.isVisible()
            and not (allow_hidden and not panel.isHidden())
        ) or int(getattr(self, result_name, 0)) in (1, 2):
            return
        attempts = int(getattr(self, attempts_name, 0))
        if attempts >= 3:
            return
        setattr(self, attempts_name, attempts + 1)
        result = apply_macos_vibrancy(
            panel,
            corner_radius=corner_radius,
            tint_red=tint[0],
            tint_green=tint[1],
            tint_blue=tint[2],
            tint_alpha=tint[3],
            dark_theme=self._uses_dark_theme(),
        )
        setattr(self, result_name, result)
        set_native_glass_state(panel, result)
        if result == 0 and attempts + 1 < 3 and os.environ.get("CELL_GENESIS_APP_CONTENTS"):
            QtCore.QTimer.singleShot(120, retry)

    def _install_dataset_display_native_glass(self, allow_hidden: bool = False) -> None:
        self._install_overlay_native_glass(
            self.dataset_display_panel,
            "_dataset_display_native_glass_result",
            "_dataset_display_native_glass_attempts",
            self._install_dataset_display_native_glass,
            corner_radius=13.0,
            tint=self._overlay_glass_tint("dataset"),
            allow_hidden=allow_hidden,
        )

    def _install_recent_tiff_native_glass(self, allow_hidden: bool = False) -> None:
        self._install_overlay_native_glass(
            self.recent_tiff_panel,
            "_recent_tiff_native_glass_result",
            "_recent_tiff_native_glass_attempts",
            self._install_recent_tiff_native_glass,
            corner_radius=18.0,
            tint=self._overlay_glass_tint("recent"),
            allow_hidden=allow_hidden,
        )

    def _sync_recent_tiff_native_glass(self) -> None:
        if self._recent_tiff_native_glass_result in (1, 2):
            if synchronize_macos_vibrancy(self.recent_tiff_panel):
                return
            self._recent_tiff_native_glass_result = 0
            self._recent_tiff_native_glass_attempts = 0
            set_native_glass_state(self.recent_tiff_panel, 0)
        if self.isVisible() and self.recent_tiff_panel.isVisible():
            QtCore.QTimer.singleShot(0, self._install_recent_tiff_native_glass)
            QtCore.QTimer.singleShot(0, self._install_native_glass_controls)

    def _install_sequence_native_glass(self, allow_hidden: bool = False) -> None:
        self._install_overlay_native_glass(
            self.sequence_controls,
            "_sequence_native_glass_result",
            "_sequence_native_glass_attempts",
            self._install_sequence_native_glass,
            corner_radius=12.0,
            tint=self._overlay_glass_tint("sequence"),
            allow_hidden=allow_hidden,
        )

    def prepare_native_glass_before_show(self) -> None:
        """Attach native hosts while this stacked page is still hidden."""

        if not os.environ.get("CELL_GENESIS_APP_CONTENTS"):
            return
        self._install_voxel_display_native_glass(allow_hidden=True)
        self._install_dataset_display_native_glass(allow_hidden=True)
        if not self.workspace_empty_page.isHidden():
            self._install_recent_tiff_native_glass(allow_hidden=True)
        if not self.sequence_controls.isHidden():
            self._install_sequence_native_glass(allow_hidden=True)
        self._install_native_glass_controls(allow_hidden=True)

    def synchronize_native_glass_after_show(self) -> None:
        """Repair cached Cocoa siblings after Qt activates this stacked page."""

        overlays = (
            (
                self.voxel_display_panel,
                "_voxel_native_glass_result",
                "_voxel_native_glass_attempts",
                self._install_voxel_display_native_glass,
            ),
            (
                self.dataset_display_panel,
                "_dataset_display_native_glass_result",
                "_dataset_display_native_glass_attempts",
                self._install_dataset_display_native_glass,
            ),
            (
                self.sequence_controls,
                "_sequence_native_glass_result",
                "_sequence_native_glass_attempts",
                self._install_sequence_native_glass,
            ),
            (
                self.recent_tiff_panel,
                "_recent_tiff_native_glass_result",
                "_recent_tiff_native_glass_attempts",
                self._install_recent_tiff_native_glass,
            ),
        )
        for panel, result_name, attempts_name, installer in overlays:
            result = int(getattr(self, result_name, 0))
            if result not in (1, 2) or synchronize_macos_vibrancy(panel):
                continue
            setattr(self, result_name, 0)
            setattr(self, attempts_name, 0)
            set_native_glass_state(panel, 0)
            if panel.isVisible():
                QtCore.QTimer.singleShot(0, installer)
        for control, (result, _attempts) in tuple(self._native_glass_controls.items()):
            if result not in (1, 2) or synchronize_macos_vibrancy(control):
                continue
            self._native_glass_controls[control] = (0, 0)
            set_native_glass_state(control, 0)
            if control.isVisible():
                QtCore.QTimer.singleShot(
                    0,
                    lambda target=control: self._install_native_glass_control(target),
                )
        self._schedule_glass_diagnostic_burst("initializer-after-show")

    def refresh_native_glass_materials(self) -> None:
        """Recreate visible glass after system appearance or canvas changes."""

        self._remove_initializer_overlay_glass()
        self._remove_native_glass_controls()

        def install_visible() -> None:
            if not self.isVisible():
                return
            if self.voxel_display_panel.isVisible():
                self._install_voxel_display_native_glass()
            if self.dataset_display_panel.isVisible():
                self._install_dataset_display_native_glass()
            if self.recent_tiff_panel.isVisible():
                self._install_recent_tiff_native_glass()
            if self.sequence_controls.isVisible():
                self._install_sequence_native_glass()
            self._install_native_glass_controls()
            self.update()

        QtCore.QTimer.singleShot(0, install_visible)

    def _schedule_glass_diagnostic_burst(self, reason: str) -> None:
        """Trace Cocoa hierarchy only during an explicitly requested debug run."""

        diagnostics_enabled = os.environ.get(
            "CELL_GENESIS_GLASS_DIAGNOSTICS", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not diagnostics_enabled or not os.environ.get("CELL_GENESIS_APP_CONTENTS"):
            return
        self._glass_diagnostic_generation += 1
        generation = self._glass_diagnostic_generation
        for delay in (0, 250, 1000, 3000, 7000):
            QtCore.QTimer.singleShot(
                delay,
                lambda expected=generation, wait=delay, source=reason: (
                    self._dump_initializer_glass_diagnostics(source, wait)
                    if expected == self._glass_diagnostic_generation
                    else None
                ),
            )

    def _dump_initializer_glass_diagnostics(self, reason: str, delay_ms: int) -> None:
        if not self.isVisible():
            print(
                f"[glass-diagnostic-python] skip reason={reason} delay={delay_ms}ms "
                "initializerVisible=false",
                file=sys.stderr,
                flush=True,
            )
            return
        canvas = getattr(self, "_napari_rotation_canvas", None)
        if isinstance(canvas, QtWidgets.QWidget):
            canvas_window = canvas.window()
            try:
                canvas_win_id = int(canvas.winId())
            except RuntimeError:
                canvas_win_id = 0
            print(
                f"[glass-diagnostic-python] reason={reason} delay={delay_ms}ms "
                f"canvas=0x{canvas_win_id:x} class={type(canvas).__name__} "
                f"visible={canvas.isVisible()} geometry={canvas.geometry().getRect()} "
                f"window={canvas_window.objectName()} dpr={canvas.devicePixelRatioF():.3f}",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[glass-diagnostic-python] reason={reason} delay={delay_ms}ms canvas=(none)",
                file=sys.stderr,
                flush=True,
            )
        hosts = (
            ("voxel", self.voxel_display_panel, self._voxel_native_glass_result),
            ("dataset", self.dataset_display_panel, self._dataset_display_native_glass_result),
            ("sequence", self.sequence_controls, self._sequence_native_glass_result),
        )
        for label, host, result in hosts:
            dump_macos_glass_diagnostics(
                host,
                f"{reason}:{delay_ms}ms:{label}:cachedResult={result}",
            )
        visible_controls = [
            control
            for control, (result, _attempts) in self._native_glass_controls.items()
            if result in (1, 2) and control.isVisible()
        ]
        for index, control in enumerate(visible_controls[:3]):
            dump_macos_glass_diagnostics(
                control,
                f"{reason}:{delay_ms}ms:control{index}",
            )

    def _remove_overlay_native_glass(self, panel, result_name: str, attempts_name: str) -> None:
        if int(getattr(self, result_name, 0)) in (1, 2):
            remove_macos_vibrancy(panel)
        setattr(self, result_name, 0)
        setattr(self, attempts_name, 0)
        set_native_glass_state(panel, 0)

    def _sync_sequence_native_glass(self) -> None:
        if self._sequence_native_glass_result in (1, 2):
            if synchronize_macos_vibrancy(self.sequence_controls):
                return
            self._sequence_native_glass_result = 0
            self._sequence_native_glass_attempts = 0
            set_native_glass_state(self.sequence_controls, 0)
        if self.isVisible() and self.sequence_controls.isVisible():
            QtCore.QTimer.singleShot(0, self._install_sequence_native_glass)
            QtCore.QTimer.singleShot(0, self._install_native_glass_controls)

    def _remove_initializer_overlay_glass(self) -> None:
        for panel, result_name, attempts_name in (
            (self.voxel_display_panel, "_voxel_native_glass_result", "_voxel_native_glass_attempts"),
            (self.dataset_display_panel, "_dataset_display_native_glass_result", "_dataset_display_native_glass_attempts"),
            (self.sequence_controls, "_sequence_native_glass_result", "_sequence_native_glass_attempts"),
            (self.recent_tiff_panel, "_recent_tiff_native_glass_result", "_recent_tiff_native_glass_attempts"),
        ):
            self._remove_overlay_native_glass(panel, result_name, attempts_name)

    @staticmethod
    def _sync_compact_display_toggle(
        button: QtWidgets.QPushButton,
        checked: bool,
        accessible_label: str,
    ) -> None:
        """Keep compact display switches readable without replacing live controls."""

        checked = bool(checked)
        signals_were_blocked = button.blockSignals(True)
        try:
            button.setChecked(checked)
            button.setText("ON" if checked else "OFF")
        finally:
            button.blockSignals(signals_were_blocked)
        state = "on" if checked else "off"
        button.setToolTip(f"Turn {accessible_label} {'off' if checked else 'on'}")
        button.setAccessibleName(f"{accessible_label} {state}")
        button.update()

    def _voxel_panel_height_bounds(self) -> tuple[int, int]:
        minimum_height = 180
        if not hasattr(self, "viewer_host"):
            return minimum_height, minimum_height
        panel_top = self.voxel_display_panel.y() if hasattr(self, "voxel_display_panel") else 50
        bottom_margin = 10
        if hasattr(self, "sequence_controls") and self.sequence_controls.isVisible():
            bottom_margin += self.sequence_controls.height() + 10
        maximum_height = max(1, self.viewer_host.height() - panel_top - bottom_margin)
        minimum_height = min(minimum_height, maximum_height)
        return minimum_height, maximum_height

    def _clamped_voxel_panel_height(self, requested_height: int) -> int:
        minimum_height, maximum_height = self._voxel_panel_height_bounds()
        return int(np.clip(int(requested_height), minimum_height, maximum_height))

    def _resize_voxel_panel_from_handle(self, requested_height: int) -> None:
        if not hasattr(self, "voxel_display_panel"):
            return
        clamped_height = self._clamped_voxel_panel_height(requested_height)
        self._voxel_panel_user_height = clamped_height
        self.voxel_display_panel.setFixedHeight(clamped_height)
        self.viewer_host.position_top_left_widgets()
        self.voxel_display_panel.update()

    def _finish_voxel_panel_resize(self, requested_height: int) -> None:
        self._resize_voxel_panel_from_handle(requested_height)
        if self._voxel_native_glass_result in (1, 2):
            synchronize_macos_vibrancy(self.voxel_display_panel)
        self.settings.setValue(
            "initializer/voxel_display_panel_height",
            int(self._voxel_panel_user_height),
        )
        self.settings.sync()

    def _schedule_voxel_panel_resize(self, *_args) -> None:
        """Wait for nested layout visibility changes before measuring the panel."""

        QtCore.QTimer.singleShot(0, self._resize_voxel_display_panel)

    def _resize_voxel_display_panel(self) -> None:
        if not hasattr(self, "voxel_display_panel"):
            return
        body_layout = self.voxel_display_overlay_body.layout()
        if body_layout is not None:
            body_layout.invalidate()
            body_layout.activate()
        scroll_contents = getattr(self, "voxel_display_scroll_contents", None)
        scroll_contents_layout = (
            scroll_contents.layout() if scroll_contents is not None else body_layout
        )
        if scroll_contents_layout is not None:
            scroll_contents_layout.invalidate()
            scroll_contents_layout.activate()
        panel_layout = self.voxel_display_panel.layout()
        if panel_layout is not None:
            panel_layout.invalidate()
            panel_layout.activate()
        self.voxel_display_overlay_body.updateGeometry()
        if scroll_contents is not None:
            scroll_contents.updateGeometry()
        self.voxel_display_panel.updateGeometry()
        content_height = (
            scroll_contents_layout.sizeHint().height()
            if scroll_contents_layout is not None
            else self.voxel_display_overlay_body.sizeHint().height()
        )
        panel_chrome_height = (
            panel_layout.contentsMargins().top()
            + panel_layout.contentsMargins().bottom()
            + self.voxel_display_resize_handle.height()
            + 28
            + panel_layout.spacing() * 2
            if panel_layout is not None
            else 58
        )
        natural_height = max(180, content_height + panel_chrome_height)
        requested_height = self._voxel_panel_user_height
        if requested_height is None:
            requested_height = min(
                natural_height,
                max(180, int(round(float(self.viewer_host.height()) * 0.72))),
            )
        target_height = self._clamped_voxel_panel_height(requested_height)
        self.voxel_display_panel.setFixedHeight(target_height)
        self.viewer_host.position_top_left_widgets()

    def _refresh_voxel_display_toggle(self) -> None:
        visible = not self.voxel_display_panel.isHidden()
        self.voxel_display_toggle_button.setArrowType(
            QtCore.Qt.DownArrow if visible else QtCore.Qt.RightArrow
        )
        action = "Hide voxel and display controls" if visible else "Show voxel and display controls"
        self.voxel_display_toggle_button.setToolTip(action)
        self.voxel_display_toggle_button.setAccessibleName(action)

    def toggle_dataset_display_panel(self, visible: bool | None = None) -> None:
        if visible is None:
            visible = self.dataset_display_panel.isHidden()
        visible = bool(visible)
        self.dataset_display_panel.setVisible(visible)
        self.dataset_display_toggle_button.setChecked(visible)
        self.settings.setValue("initializer/dataset_display_panel_open", visible)
        self.settings.sync()
        self._refresh_dataset_display_toggle()
        self.viewer_host.position_top_right_panel_widget()
        if self._dataset_display_native_glass_result in (1, 2):
            if not synchronize_macos_vibrancy(self.dataset_display_panel):
                self._dataset_display_native_glass_result = 0
                self._dataset_display_native_glass_attempts = 0
                set_native_glass_state(self.dataset_display_panel, 0)
                if visible:
                    QtCore.QTimer.singleShot(0, self._install_dataset_display_native_glass)
        elif visible:
            QtCore.QTimer.singleShot(0, self._install_dataset_display_native_glass)

    def _refresh_dataset_display_toggle(self) -> None:
        visible = not self.dataset_display_panel.isHidden()
        self.dataset_display_toggle_button.setArrowType(
            QtCore.Qt.DownArrow if visible else QtCore.Qt.LeftArrow
        )
        action = "Hide dataset display controls" if visible else "Show dataset display controls"
        self.dataset_display_toggle_button.setToolTip(action)
        self.dataset_display_toggle_button.setAccessibleName(action)

    def _dataset_display_identity(self) -> tuple[str, str]:
        source = self.volume_source_path or self.volume_path
        if source is None:
            return "", "No dataset"
        path = Path(source).expanduser().resolve(strict=False)
        if path.suffix.lower() in TIFF_EXTENSIONS:
            path = path.parent
        identity = str(path)
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
        return digest, path.name or identity

    def _dataset_display_settings_key(self) -> str:
        digest, _name = self._dataset_display_identity()
        return f"dataset_display/{digest}" if digest else ""

    def _load_dataset_display_profile(self, volume: np.ndarray) -> None:
        key = self._dataset_display_settings_key()
        native_low, native_high = native_contrast_limits(volume)
        self._dataset_display_native_range = (native_low, native_high)
        low, high = native_low, native_high
        gamma = 1.0
        colormap = "viridis"
        saved = False
        if key:
            raw = str(self.settings.value(key, "")).strip()
            if raw:
                try:
                    profile = json.loads(raw)
                    if int(profile.get("raw_display_version", 0)) != 2:
                        raise ValueError("Old automatic display profile")
                    low = float(profile["contrast_low"])
                    high = float(profile["contrast_high"])
                    gamma = float(profile.get("gamma", gamma))
                    colormap = str(profile.get("colormap", colormap))
                    saved = math.isfinite(low) and math.isfinite(high) and high > low
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    saved = False
        if not saved:
            low, high = native_low, native_high
        self._volume_contrast_limits = (low, high)
        self._volume_gamma = min(5.0, max(0.05, gamma))
        if colormap in COLORMAP_OPTIONS:
            self.colormap_combo.blockSignals(True)
            self.colormap_combo.setCurrentText(colormap)
            self.colormap_combo.blockSignals(False)
        self._update_dataset_display_controls()
        _digest, dataset_name = self._dataset_display_identity()
        self.dataset_display_name.setText(dataset_name)
        self.dataset_display_name.setToolTip(str(self.volume_source_path or self.volume_path or ""))
        self.dataset_display_status.setText(
            "Saved manual values restored for all frames"
            if saved
            else "Raw TIFF range and Gamma 1.0 for all frames"
        )

    def _update_dataset_display_controls(self) -> None:
        if (
            not hasattr(self, "dataset_contrast_slider")
            or self._volume_contrast_limits is None
        ):
            return
        self._applying_dataset_display = True
        try:
            low, high = self._volume_contrast_limits
            native_low, native_high = self._dataset_display_native_range
            slider_low = min(native_low, low)
            slider_high = max(native_high, high)
            self.dataset_contrast_slider.setRange(slider_low, slider_high)
            self.dataset_contrast_slider.setValues(low, high, emit=False)
            self.dataset_gamma_slider.setValue(self._volume_gamma, emit=False)
        finally:
            self._applying_dataset_display = False

    def _on_dataset_contrast_slider_changed(self, low: float, high: float) -> None:
        if self._applying_dataset_display:
            return
        if high <= low:
            self.dataset_display_status.setText("Contrast maximum must be larger than minimum")
            return
        self._volume_contrast_limits = (float(low), float(high))
        self._apply_dataset_display_to_layers()
        self.dataset_display_status.setText("Contrast updating for every frame")

    def _on_dataset_gamma_slider_changed(self, gamma: float) -> None:
        if self._applying_dataset_display:
            return
        self._volume_gamma = float(gamma)
        self._apply_dataset_display_to_layers()
        self.dataset_display_status.setText("Gamma updating for every frame")

    def _finish_dataset_display_slider_change(self) -> None:
        self.remember_dataset_display(quiet=True)
        self.dataset_display_status.setText("Manual values saved for this dataset")

    def remember_dataset_display(self, _checked: bool = False, *, quiet: bool = False) -> None:
        key = self._dataset_display_settings_key()
        if not key or self._volume_contrast_limits is None:
            return
        low, high = self._volume_contrast_limits
        profile = {
            "raw_display_version": 2,
            "contrast_low": float(low),
            "contrast_high": float(high),
            "gamma": float(self._volume_gamma),
            "colormap": self.colormap_combo.currentText(),
            "source": str(self.volume_source_path or self.volume_path or ""),
        }
        self.settings.setValue(key, json.dumps(profile, ensure_ascii=False))
        self.settings.sync()
        if not quiet:
            self.dataset_display_status.setText("Saved for this dataset and every frame")

    def _lock_napari_auto_contrast(self, layer) -> None:
        try:
            layer._keep_auto_contrast = False
        except Exception:
            pass

    def _apply_dataset_display_to_layers(self) -> None:
        if self._volume_contrast_limits is None:
            return
        self._applying_dataset_display = True
        try:
            for layer in (self._napari_volume_layer(), self._napari_preview_layer()):
                if layer is None:
                    continue
                self._lock_napari_auto_contrast(layer)
                self._set_layer_attr_if_changed(layer, "contrast_limits", self._volume_contrast_limits)
                self._set_layer_attr_if_changed(layer, "gamma", self._volume_gamma)
        finally:
            self._applying_dataset_display = False

    def _connect_napari_display_events(self, layer) -> None:
        layer_id = id(layer)
        if layer_id in self._napari_display_event_layer_ids:
            return
        self._napari_display_event_layer_ids.add(layer_id)
        try:
            layer.events.contrast_limits.connect(
                lambda event, watched=layer: self._capture_napari_display_values(watched)
            )
            layer.events.gamma.connect(
                lambda event, watched=layer: self._capture_napari_display_values(watched)
            )
        except Exception:
            pass

    def _capture_napari_display_values(self, layer) -> None:
        if self._applying_dataset_display:
            return
        try:
            low, high = (float(value) for value in layer.contrast_limits)
            gamma = float(layer.gamma)
        except Exception:
            return
        if not (math.isfinite(low) and math.isfinite(high) and high > low):
            return
        self._volume_contrast_limits = (low, high)
        self._volume_gamma = min(5.0, max(0.05, gamma))
        self._lock_napari_auto_contrast(layer)
        self._update_dataset_display_controls()
        self._apply_dataset_display_to_layers()
        self.remember_dataset_display(quiet=True)
        self.dataset_display_status.setText("Napari values saved for this dataset")

    def _napari_dimension_widget(self):
        qt_viewer = self._napari_qt_viewer_widget()
        return getattr(qt_viewer, "dims", None)

    def _connect_napari_dimension_display(self) -> None:
        if (
            self.napari_viewer is None
            or self._napari_ndisplay_event_viewer is self.napari_viewer
        ):
            return
        events = getattr(getattr(self.napari_viewer, "dims", None), "events", None)
        ndisplay_event = getattr(events, "ndisplay", None)
        connect = getattr(ndisplay_event, "connect", None)
        if callable(connect):
            connect(self._update_napari_dimension_controls)
            self._napari_ndisplay_event_viewer = self.napari_viewer

    def set_outline_width(self, value: int) -> None:
        """Outline thickness in pixels, 1 to 5."""

        self._fine_shape_contour_width = max(1, int(value))
        self._sync_fine_shape_slice_style()

    def set_outline_opacity(self, value: int) -> None:
        """How solid the traced outline is drawn."""

        self._fine_shape_contour_opacity = float(np.clip(float(value) / 100.0, 0.0, 1.0))
        self._sync_fine_shape_slice_style()

    def _sync_diagnostic_only_controls(self) -> None:
        """The two extra rows exist only while diagnostic mode is on."""

        on = self.diagnostic_mode_enabled()
        for widget in getattr(self, "diagnostic_only_widgets", ()):
            widget.setVisible(on)

    def set_diagnostic_center_opacity(self, value: int) -> None:
        self._diagnostic_center_opacity = float(np.clip(float(value) / 100.0, 0.0, 1.0))
        self._apply_diagnostic_center_style()

    def toggle_diagnostic_centers(self) -> None:
        self._diagnostic_centers_visible = bool(
            self.diagnostic_center_visibility_button.isChecked()
        )
        self._sync_compact_display_toggle(
            self.diagnostic_center_visibility_button,
            self._diagnostic_centers_visible,
            "center display",
        )
        self._apply_diagnostic_center_style()

    def set_diagnostic_number_opacity(self, value: int) -> None:
        self._diagnostic_number_opacity = float(
            np.clip(float(value) / 100.0, 0.0, 1.0)
        )
        self._sync_diagnostic_sphere_layer()
        self._sync_diagnostic_number_layer()

    def set_diagnostic_number_size(self, value: int) -> None:
        self._diagnostic_number_size = float(np.clip(float(value), 1.0, 24.0))
        self._sync_diagnostic_sphere_layer()
        self._sync_diagnostic_number_layer()

    def _diagnostic_number_text_size(self) -> float:
        """Number size in world units, off its own row.

        Only meaningful together with scaling=True on the text, which is what
        turns this from a screen point count into a world measurement. Nothing
        here reads Center Size any more: that row sizes the spheres and this
        one sizes the digits.
        """

        return float(np.clip(float(self._diagnostic_number_size), 1.0, 24.0))

    def toggle_diagnostic_numbers(self) -> None:
        self._diagnostic_numbers_visible = bool(
            self.diagnostic_number_visibility_button.isChecked()
        )
        self._sync_compact_display_toggle(
            self.diagnostic_number_visibility_button,
            self._diagnostic_numbers_visible,
            "cell number display",
        )
        self._sync_diagnostic_sphere_layer()
        self._sync_diagnostic_number_layer()

    def _diagnostic_center_marker_size(self) -> float:
        """Every center marker takes its size from the Center Size row.

        In diagnostic mode that row owns all of them, the labelled spheres,
        the annotation centers and the detections alike, so one slider settles
        how much of the image the markers cover.
        """

        # Measured, not derived. Rendering a 2 digit label and reading the
        # pixels back gave a text box of 4.47 by 3.02 times size x zoom, a
        # diagonal of 5.39, while a sphere of diameter D spans 2 x D x zoom.
        # So D has to clear 5.39 / 2 = 2.70 number sizes, and 3.1 is that
        # with a margin. 2.5 is the multiplier that lands the shipped
        # defaults on 3.1 without touching DEFAULT_CENTER_POINT_SIZE, which
        # the non diagnostic dots share: 5 x 2.5 = 12.5 around 4.
        return max(1.0, float(self.center_point_size.value()) * 2.5)

    def _apply_diagnostic_center_style(self) -> None:
        """Push opacity and visibility onto every center style layer."""

        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        opacity = float(self._diagnostic_center_opacity)
        visible = bool(self._diagnostic_centers_visible)
        size = self._diagnostic_center_marker_size()
        for name in (
            DIAGNOSTIC_LABELLED_LAYER_NAME,
            DIAGNOSTIC_SELECTION_LAYER_NAME,
            MANUAL_CENTER_LAYER_NAME,
            ANNOTATION_CENTER_LAYER_NAME,
            GALLERY_GT_LAYER_NAME,
            GALLERY_CELLS_CENTER_LAYER_NAME,
        ):
            if name not in layers:
                continue
            layer = layers[name]
            self._set_layer_attr_if_changed(layer, "opacity", opacity)
            if not visible:
                self._set_layer_attr_if_changed(layer, "visible", False)
            elif name in (
                DIAGNOSTIC_LABELLED_LAYER_NAME,
                DIAGNOSTIC_SELECTION_LAYER_NAME,
            ):
                self._set_layer_attr_if_changed(layer, "visible", True)
            try:
                layer.size = size
            except (AttributeError, TypeError, ValueError):
                pass
            if self._diagnostic_replaces_flat_dots(name):
                self._set_layer_attr_if_changed(layer, "visible", False)

    def _sync_slice_only_controls(self) -> None:
        """Show the outline rows only while a Z plane is on screen."""

        slicing = self._slicing_in_2d()
        for widget in getattr(self, "slice_only_widgets", ()):
            widget.setVisible(slicing)

    def _slicing_in_2d(self) -> bool:
        """True while Napari is showing a single Z plane."""

        dims = getattr(self.napari_viewer, "dims", None)
        return int(getattr(dims, "ndisplay", 3) or 3) == 2

    def _sync_fine_shape_slice_style(self) -> None:
        """Give 2D a real per slice boundary for every cell.

        The triangle surface is a hollow mesh, so slicing it leaves only the
        fragments where triangles happen to cross the plane, which is the
        scattered red debris rather than an outline. The instance mask is a
        Labels layer though, and Labels can draw a contour instead of a fill,
        which traces every cell exactly where it meets this Z plane. So 2D
        shows the traced mask and hides the mesh shards, and 3D goes back to
        the solid mask plus the mesh.
        """

        if self.napari_viewer is None:
            return
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return
        ndisplay = int(getattr(getattr(self.napari_viewer, "dims", None), "ndisplay", 3) or 3)
        slicing = ndisplay == 2

        # Faces and Edges are two independent requests for the same shape, so
        # either one keeps the outline on screen. Routing both through the
        # Faces button alone meant that turning Faces off hid the 3D triangle
        # cage on every dims event, which looked exactly like a 3D model that
        # had failed to build.
        faces_on = bool(self.fine_shape_visibility_button.isChecked())
        edges_on = bool(getattr(self, "_mesh_edges_visible", True))
        wanted = faces_on or edges_on
        if FINE_SHAPE_LAYER_NAME in layers:
            layer = layers[FINE_SHAPE_LAYER_NAME]
            try:
                layer.contour = int(self._fine_shape_contour_width) if slicing else 0
                if slicing:
                    self._set_layer_attr_if_changed(
                        layer, "opacity", float(self._fine_shape_contour_opacity)
                    )
                else:
                    self._set_layer_attr_if_changed(
                        layer, "opacity", float(self.fine_shape_opacity.value())
                    )
            except (AttributeError, TypeError, ValueError):
                # Older Napari Labels layers have no contour. The filled mask
                # still slices correctly, it just cannot be reduced to an
                # outline, so leave it as it is rather than failing the switch.
                pass
            if slicing:
                # A YAML with surface_show_labels off keeps this layer hidden
                # so the mesh is the only thing drawn. That is right in 3D and
                # wrong in 2D, where a hollow mesh cannot draw a boundary at
                # all, so hiding both left the slice completely empty. In 2D
                # the traced mask is the only thing that can show an outline.
                self._set_layer_attr_if_changed(layer, "visible", wanted)
            else:
                spec = self._fine_topology_spec
                hide_for_surface = bool(
                    FINE_SHAPE_SURFACE_LAYER_NAME in layers
                    and spec is not None
                    and not spec.surface_show_labels
                )
                self._set_layer_attr_if_changed(
                    layer, "visible", wanted and not hide_for_surface
                )

        if FINE_SHAPE_SURFACE_LAYER_NAME in layers:
            # Mesh shards are still noise while slicing, so 2D keeps hiding the
            # cage and relies on the traced mask above. In 3D the cage follows
            # Faces or Edges, and the face fill itself is removed through
            # opacity when only Edges asked for it.
            self._set_layer_attr_if_changed(
                layers[FINE_SHAPE_SURFACE_LAYER_NAME],
                "visible",
                False if slicing else wanted,
            )
            if not slicing:
                self._apply_fine_shape_opacity_to_layer()

    def _update_napari_dimension_controls(self, event=None) -> bool:
        """Use Studio's compact Z slice bar instead of duplicate native axes."""
        self._sync_fine_shape_slice_style()
        self._sync_slice_only_controls()
        # Same stale canvas as a gallery switch: dims changed, the Z slider
        # appeared, and the canvas kept presenting the previous 3D frame. The
        # window level relayout is the repair that was already proven for it.
        self._apply_canvas_repair_strategy()
        dims_widget = self._napari_dimension_widget()
        if dims_widget is None:
            return False
        ndisplay = int(getattr(getattr(self.napari_viewer, "dims", None), "ndisplay", 3))
        stop = getattr(dims_widget, "stop", None)
        if callable(stop):
            stop()
        dims_widget.hide()
        is_2d = ndisplay == 2
        if hasattr(self, "dimension_mode_button"):
            self.dimension_mode_button.blockSignals(True)
            self.dimension_mode_button.setChecked(is_2d)
            self.dimension_mode_button.blockSignals(False)
            self.dimension_mode_button.setToolTip(
                "Switch to 3D volume view" if is_2d else "Switch to 2D slice view"
            )
            self.dimension_mode_button.update()
        if hasattr(self, "slice_slider"):
            self.slice_slider.setVisible(is_2d and self.volume is not None)
        if hasattr(self, "sequence_controls"):
            expanded = not hasattr(self, "sequence_overlay_toggle") or bool(
                self.sequence_overlay_toggle.isChecked()
            )
            self.sequence_controls.setVisible(
                expanded
                and self.volume is not None
                and (is_2d or len(self.volume_paths) > 1)
            )
            self._sync_sequence_native_glass()
        if hasattr(self, "sequence_overlay_toggle"):
            self.sequence_overlay_toggle.setVisible(
                self.volume is not None and (is_2d or len(self.volume_paths) > 1)
            )
            self.viewer_host.position_bottom_overlay_widgets()
            self._schedule_voxel_panel_resize()
        self._sync_slice_slider_from_napari()
        return True

    def _sync_slice_slider_from_napari(self) -> None:
        if (
            self.napari_viewer is None
            or self.volume is None
            or not hasattr(self, "slice_slider")
        ):
            return
        dims = self.napari_viewer.dims
        current_step = tuple(getattr(dims, "current_step", ()))
        if len(current_step) < 3 or self.volume.ndim < 3:
            return
        z_axis = len(current_step) - 3
        # Napari's dimension range includes layer scale, so an anisotropic
        # Z voxel size can look like hundreds of slices. The editor must use
        # the untouched TIFF array depth instead.
        maximum = max(0, int(self.volume.shape[-3]) - 1)
        raw_slice = self._napari_slice_for_z_step(
            dims, z_axis, float(current_step[z_axis])
        )
        value = min(max(0, raw_slice), maximum)
        self.slice_slider.blockSignals(True)
        self.slice_slider.setRange(0, maximum)
        self.slice_slider.setValue(value)
        self.slice_slider.blockSignals(False)

    def _napari_z_step_for_slice(self, dims, z_axis: int, slice_index: int) -> int:
        """Convert a raw TIFF slice index into Napari's step index.

        Napari counts steps in world units, so on an anisotropic stack a raw
        slice index is not a step index. C. elegans has voxel_z 7, which made
        the 35 position slider cover world 0..34, roughly the first five raw
        slices, so the cells in the middle of the stack were unreachable and
        only the very end of the slider showed anything.
        """

        voxel_z = float(self.voxel_z.value()) or 1.0
        world = float(slice_index) * voxel_z
        try:
            start, _stop, step = tuple(dims.range[z_axis])[:3]
            step = float(step) or 1.0
            return int(round((world - float(start)) / step))
        except (AttributeError, IndexError, TypeError, ValueError):
            # Without a usable range the raw index is the best guess, which is
            # also exactly what every caller used to do unconditionally.
            return int(slice_index)

    def _napari_slice_for_z_step(self, dims, z_axis: int, step_index: int) -> int:
        """Inverse of _napari_z_step_for_slice, for reading the slider back."""

        voxel_z = float(self.voxel_z.value()) or 1.0
        try:
            start, _stop, step = tuple(dims.range[z_axis])[:3]
            world = float(start) + float(step_index) * (float(step) or 1.0)
            return int(round(world / voxel_z))
        except (AttributeError, IndexError, TypeError, ValueError):
            return int(step_index)

    def _on_slice_slider_changed(self, value: int) -> None:
        if self.napari_viewer is None:
            return
        dims = self.napari_viewer.dims
        current_step = tuple(getattr(dims, "current_step", ()))
        if len(current_step) < 3:
            return
        z_axis = len(current_step) - 3
        dims.set_current_step(
            z_axis, self._napari_z_step_for_slice(dims, z_axis, int(value))
        )

    def _hide_napari_dimension_controls(self) -> bool:
        """Compatibility helper used when the embedded viewer is in 3D."""
        dims_widget = self._napari_dimension_widget()
        if dims_widget is None:
            return False
        dims_widget.hide()
        return True

    def sync_napari(self) -> bool:
        if self.napari_viewer is None or self.volume is None:
            return False
        try:
            self._sync_napari_volume(force=False)
            self._sync_segmentation_ground_truth_layer()
            self._sync_napari_cells()
            return True
        except Exception:
            self._log_napari_error("sync_napari", traceback.format_exc())
            if hasattr(self, "workspace_status"):
                self.workspace_status.setText(
                    "Napari layer sync failed. The volume viewer is still kept alive.\n"
                    "Check /tmp/celluniverse_local_python_app.log for the full traceback."
                )
            return False

    def _sync_napari_volume(self, *, force: bool) -> None:
        if self.napari_viewer is None or self.volume is None or self.volume_path is None:
            return
        volume_data = self._volume_layer_data()
        if volume_data is None:
            return
        volume_source = self.volume_source_path or self.volume_path
        existing_layer = self._napari_volume_layer()
        if (
            not force
            and self._napari_volume_path == volume_source
            and self._napari_volume_data_id == id(volume_data)
            and existing_layer is not None
        ):
            self._apply_volume_display_settings(existing_layer)
            self._set_layer_attr_if_changed(
                existing_layer,
                "visible",
                not self._sequence_preview_visible,
            )
            preview_layer = self._napari_preview_layer()
            if preview_layer is not None:
                self._apply_preview_display_settings(preview_layer)
                self._set_layer_attr_if_changed(
                    preview_layer,
                    "visible",
                    self._sequence_preview_visible,
                )
            self._connect_napari_time_axis()
            self._sync_napari_time_step(self.current_volume_index)
            return

        self._remove_napari_volume_layer()
        volume_kwargs = {
            "name": "real frame volume",
            "scale": self._volume_layer_scale(),
            "colormap": self.colormap_combo.currentText() if hasattr(self, "colormap_combo") else "viridis",
            "contrast_limits": self._volume_contrast_limits or native_contrast_limits(self.volume),
            "gamma": self._volume_gamma,
            "rendering": "mip",
            "interpolation3d": "linear",
        }
        if len(self.volume_paths) > 1:
            # TiffSequenceStore already owns a bounded cache. Keeping napari's
            # second Dask cache would duplicate hundreds of megabytes per frame.
            volume_kwargs["cache"] = False
        try:
            # Reuse the array already loaded for editing and bounds checks.
            # viewer.open(path) loaded a second host copy of large TIFF stacks.
            volume_layer = self.napari_viewer.add_image(volume_data, **volume_kwargs)
        except TypeError:
            volume_kwargs.pop("interpolation3d", None)
            volume_layer = self.napari_viewer.add_image(volume_data, **volume_kwargs)
        self._napari_volume_layer_name = volume_layer.name
        self._napari_volume_path = volume_source
        self._napari_volume_data_id = id(volume_data)
        self._apply_volume_display_settings(volume_layer)
        self._set_layer_attr_if_changed(
            volume_layer,
            "visible",
            not self._sequence_preview_visible,
        )
        self._connect_napari_time_axis()
        self._sync_napari_time_step(self.current_volume_index)
        self._center_napari_camera_on_volume()

    def _napari_volume_layer(self):
        if self.napari_viewer is None or not self._napari_volume_layer_name:
            return None
        if self._napari_volume_layer_name not in self.napari_viewer.layers:
            return None
        return self.napari_viewer.layers[self._napari_volume_layer_name]

    def _remove_napari_volume_layer(self) -> None:
        if self.napari_viewer is None:
            return
        candidate_names = [self._napari_volume_layer_name, "real frame volume"]
        for name in candidate_names:
            if name and name in self.napari_viewer.layers:
                self._remove_napari_layer(name)
        self._napari_volume_layer_name = None
        self._napari_volume_path = None
        self._napari_volume_data_id = None

    def _napari_preview_layer(self):
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is None:
            return None
        if SEQUENCE_PREVIEW_LAYER_NAME not in layers:
            return None
        return layers[SEQUENCE_PREVIEW_LAYER_NAME]

    def _preview_layer_scale(self) -> tuple[float, float, float]:
        steps = (1, 1, 1)
        if self._sequence_store is not None:
            steps = self._sequence_store.preview_steps
        return tuple(
            float(value) * step
            for value, step in zip(self._layer_scale(), steps)
        )

    def _apply_preview_display_settings(self, layer) -> None:
        self._lock_napari_auto_contrast(layer)
        self._set_layer_attr_if_changed(layer, "scale", self._preview_layer_scale())
        if self._volume_contrast_limits is not None:
            self._set_layer_attr_if_changed(
                layer,
                "contrast_limits",
                self._volume_contrast_limits,
            )
        self._set_layer_attr_if_changed(layer, "gamma", self._volume_gamma)
        self._set_layer_attr_if_changed(
            layer,
            "colormap",
            self.colormap_combo.currentText() if hasattr(self, "colormap_combo") else "viridis",
        )
        self._set_layer_attr_if_changed(layer, "rendering", "mip")
        for attr in ("interpolation3d", "interpolation2d"):
            self._set_layer_attr_if_changed(layer, attr, "linear")
        self._connect_napari_display_events(layer)

    def _show_sequence_preview_frame(self, index: int, volume: np.ndarray) -> None:
        if self.napari_viewer is None:
            return
        preview_layer = self._napari_preview_layer()
        created = preview_layer is None
        if preview_layer is None:
            preview_kwargs = {
                "name": SEQUENCE_PREVIEW_LAYER_NAME,
                "scale": self._preview_layer_scale(),
                "colormap": self.colormap_combo.currentText(),
                "contrast_limits": self._volume_contrast_limits
                or native_contrast_limits(volume),
                "gamma": self._volume_gamma,
                "rendering": "mip",
                "interpolation3d": "linear",
            }
            try:
                preview_layer = self.napari_viewer.add_image(volume, **preview_kwargs)
            except TypeError:
                preview_kwargs.pop("interpolation3d", None)
                preview_layer = self.napari_viewer.add_image(volume, **preview_kwargs)
        else:
            self._lock_napari_auto_contrast(preview_layer)
            preview_layer.data = volume
        if (
            int(index) == self.current_volume_index
            and self._gallery_result_source is not None
            and self.cells is not self._sequence_editable_cells_by_index.get(int(index))
        ):
            self._load_sequence_editable_cells(int(index))
        self._sequence_preview_frame_index = int(index)
        self._sequence_preview_visible = True
        self._apply_preview_display_settings(preview_layer)
        self._set_layer_attr_if_changed(preview_layer, "visible", True)
        volume_layer = self._napari_volume_layer()
        if volume_layer is not None:
            self._set_layer_attr_if_changed(volume_layer, "visible", False)
        if created:
            try:
                layers = self.napari_viewer.layers
                preview_position = list(layers).index(preview_layer)
                volume_position = (
                    list(layers).index(volume_layer)
                    if volume_layer is not None
                    else 0
                )
                layers.move(preview_position, volume_position + 1)
            except Exception as exc:
                self._log_napari_error("position_sequence_preview_layer", exc)
            self._raise_interaction_point_layers()
        self._sync_gallery_ground_truth_layer()
        self._apply_napari_interaction_mode()

    def _set_sequence_preview_visible(self, visible: bool) -> None:
        self._sequence_preview_visible = bool(visible)
        preview_layer = self._napari_preview_layer()
        if preview_layer is not None:
            self._set_layer_attr_if_changed(preview_layer, "visible", bool(visible))
        volume_layer = self._napari_volume_layer()
        if volume_layer is not None:
            self._set_layer_attr_if_changed(volume_layer, "visible", not bool(visible))
        self._sync_gallery_ground_truth_layer()
        self._apply_napari_interaction_mode()

    def _remove_napari_preview_layer(self) -> None:
        layers = getattr(self.napari_viewer, "layers", None)
        if layers is not None and SEQUENCE_PREVIEW_LAYER_NAME in layers:
            self._remove_napari_layer(SEQUENCE_PREVIEW_LAYER_NAME)
        self._sequence_preview_visible = False
        self._sequence_preview_frame_index = None

    def apply_colormap_to_volume(self) -> None:
        if self.napari_viewer is None:
            return
        layer = self._napari_volume_layer()
        if layer is not None:
            self._set_layer_attr_if_changed(layer, "colormap", self.colormap_combo.currentText())
        preview_layer = self._napari_preview_layer()
        if preview_layer is not None:
            self._set_layer_attr_if_changed(
                preview_layer,
                "colormap",
                self.colormap_combo.currentText(),
            )
        self.remember_dataset_display(quiet=True)

    def _apply_volume_display_settings(self, layer) -> None:
        self._lock_napari_auto_contrast(layer)
        target_scale = self._volume_layer_scale()
        try:
            scale_changed = not np.allclose(np.asarray(layer.scale), np.asarray(target_scale))
        except Exception:
            scale_changed = True
        self._set_layer_attr_if_changed(layer, "scale", target_scale)
        if self._volume_contrast_limits is not None:
            self._set_layer_attr_if_changed(
                layer,
                "contrast_limits",
                self._volume_contrast_limits,
            )
        self._set_layer_attr_if_changed(layer, "gamma", self._volume_gamma)
        self._set_layer_attr_if_changed(
            layer,
            "colormap",
            self.colormap_combo.currentText() if hasattr(self, "colormap_combo") else "viridis",
        )
        self._set_layer_attr_if_changed(layer, "rendering", "mip")
        for attr in ("interpolation3d", "interpolation2d"):
            self._set_layer_attr_if_changed(layer, attr, "linear")
        self._connect_napari_display_events(layer)
        if scale_changed:
            self._center_napari_camera_on_volume(layer)

    def _napari_volume_world_center(self, layer=None) -> tuple[float, float, float] | None:
        """Return the current volume midpoint in Napari world coordinates."""
        volume_layer = layer if layer is not None else self._napari_volume_layer()
        if volume_layer is None:
            return None
        try:
            extent = np.asarray(volume_layer.extent.world, dtype=float)
        except Exception:
            return None
        if extent.ndim != 2 or extent.shape[0] != 2 or extent.shape[1] < 3:
            return None
        center = np.mean(extent[:, -3:], axis=0)
        if not np.all(np.isfinite(center)):
            return None
        return tuple(float(value) for value in center)

    def _center_napari_camera_on_volume(self, layer=None) -> bool:
        """Keep 3D orbiting anchored to the displayed volume, not a click depth."""
        if self.napari_viewer is None:
            return False
        center = self._napari_volume_world_center(layer)
        if center is None:
            return False
        try:
            current = np.asarray(self.napari_viewer.camera.center, dtype=float)
            if current.shape == (3,) and np.allclose(current, center):
                return True
            self.napari_viewer.camera.center = center
            return True
        except Exception:
            return False

    def set_ellipsoid_opacity_from_slider(self, value: int) -> None:
        if hasattr(self, "ellipsoid_opacity"):
            self.ellipsoid_opacity.blockSignals(True)
            self.ellipsoid_opacity.setValue(float(value) / 100.0)
            self.ellipsoid_opacity.blockSignals(False)
        self._apply_ellipsoid_opacity_to_layers()

    def set_ellipsoid_opacity_from_spin(self, value: float) -> None:
        if hasattr(self, "ellipsoid_opacity_slider"):
            self.ellipsoid_opacity_slider.blockSignals(True)
            self.ellipsoid_opacity_slider.setValue(int(round(float(value) * 100)))
            self.ellipsoid_opacity_slider.blockSignals(False)
        self._apply_ellipsoid_opacity_to_layers()

    def _apply_ellipsoid_opacity_to_layers(self) -> None:
        if self.napari_viewer is None:
            return
        opacity = self.ellipsoid_opacity.value()
        for layer_name in [*self._background_ring_layer_names(), "selected ellipsoid rings"]:
            if layer_name in self.napari_viewer.layers:
                self._set_layer_attr_if_changed(self.napari_viewer.layers[layer_name], "opacity", opacity)

    @staticmethod
    def _display_color_icon(color: str) -> QtGui.QIcon:
        """Match the swatch button, so the list reads as the same material."""

        size = 20
        layer = QtGui.QImage(size, size, QtGui.QImage.Format_ARGB32)
        layer.fill(QtCore.Qt.transparent)
        body = QtCore.QRectF(2.0, 2.0, size - 4.0, size - 4.0)
        swatch = QtGui.QColor(color)
        painter = QtGui.QPainter(layer)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        disc = QtGui.QRadialGradient(
            QtCore.QPointF(body.center().x() - 2.4, body.center().y() - 2.8),
            body.width(),
        )
        disc.setColorAt(0.0, QtGui.QColor(swatch).lighter(132))
        disc.setColorAt(0.58, swatch)
        disc.setColorAt(1.0, QtGui.QColor(swatch).darker(142))
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(disc)
        painter.drawEllipse(body)
        painter.end()

        pixmap = QtGui.QPixmap(size, size)
        pixmap.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.drawImage(0, 0, layer)
        tint = QtGui.QColor(swatch)
        tint.setAlpha(68)
        paint_liquid_glass(
            painter,
            body,
            body.height() / 2.0,
            dark=True,
            backdrop=layer,
            tint=tint,
        )
        painter.end()
        return QtGui.QIcon(pixmap)

    def _display_control_color(self, kind: str) -> str:
        if kind == "shell":
            return self._ellipsoid_shell_color_hex or DEFAULT_SHELL_CONTROL_COLOR
        if kind == "fine_shape":
            return self._fine_shape_surface_color_hex
        if kind == "segmentation":
            return self._segmentation_gt_color_hex or DEFAULT_SEGMENTATION_CONTROL_COLOR
        if kind == "center":
            return self._center_point_color_hex or DEFAULT_CENTER_CONTROL_COLOR
        return "#36A3FF"

    def _configure_display_color_menu(
        self,
        button: DisplayColorSwatchButton,
        kind: str,
    ) -> None:
        menu = QtWidgets.QMenu(button)
        presets = (
            ("Aqua", "#34D6C7"),
            ("Purple", "#D946EF"),
            ("Green", "#22C55E"),
            ("Gold", "#F5C542"),
            ("Blue", "#3B82F6"),
            ("Red", "#EF4444"),
            ("White", "#F8FAFC"),
        )
        for label, color in presets:
            action = menu.addAction(self._display_color_icon(color), label)
            action.setData(color)
            action.triggered.connect(
                lambda _checked=False, value=color, target=kind: self._set_display_control_color(
                    target,
                    value,
                )
            )
        menu.addSeparator()
        custom = menu.addAction("Custom color…")
        custom.triggered.connect(
            lambda _checked=False, target=kind: self._choose_custom_display_color(target)
        )
        reset_labels = {
            "shell": "Use cell type colors",
            "fine_shape": "Use built-in purple",
            "segmentation": "Use label colors",
            "center": "Use cell type colors",
        }
        reset = menu.addAction(reset_labels[kind])
        reset.triggered.connect(
            lambda _checked=False, target=kind: self._reset_display_control_color(target)
        )
        menu.addSeparator()
        save_default = menu.addAction("Make current color default")
        save_default.triggered.connect(
            lambda _checked=False, target=kind: self._save_display_color_default(target)
        )
        button.setMenu(menu)
        button.setToolTip(
            "Choose a display color, restore the built-in colors, or save the current color as default"
        )

    def _set_display_control_color(self, kind: str, color: str) -> None:
        selected = QtGui.QColor(color)
        if not selected.isValid():
            return
        value = selected.name(QtGui.QColor.HexRgb).upper()
        if kind == "shell":
            self._ellipsoid_shell_color_hex = value
            self._refresh_ellipsoid_shell_color_buttons()
            self._apply_ellipsoid_shell_color_to_layers()
        elif kind == "fine_shape":
            self._fine_shape_surface_color_hex = value
            self._refresh_fine_shape_surface_color_button()
            self._apply_fine_shape_surface_color_to_layer()
        elif kind == "segmentation":
            self._segmentation_gt_color_hex = value
            self._refresh_segmentation_gt_color_button()
            self._sync_segmentation_ground_truth_layer()
            self._apply_segmentation_color_to_fine_shape_edges()
        elif kind == "center":
            self._center_point_color_hex = value
            self._refresh_center_point_color_button()
            self._apply_center_point_style_to_layers()

    def _choose_custom_display_color(self, kind: str) -> None:
        titles = {
            "shell": "Choose 3D ellipsoid outline color",
            "fine_shape": "Choose Fine Shape color",
            "segmentation": "Choose segmentation color",
            "center": "Choose center point color",
        }
        selected = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(self._display_control_color(kind)),
            self,
            titles[kind],
        )
        if selected.isValid():
            self._set_display_control_color(kind, selected.name())

    def _reset_display_control_color(self, kind: str) -> None:
        if kind == "shell":
            self._ellipsoid_shell_color_hex = None
            self._refresh_ellipsoid_shell_color_buttons()
            self._apply_ellipsoid_shell_color_to_layers()
        elif kind == "fine_shape":
            self._fine_shape_surface_color_hex = DEFAULT_FINE_SHAPE_SURFACE_COLOR
            self._refresh_fine_shape_surface_color_button()
            self._apply_fine_shape_surface_color_to_layer()
        elif kind == "segmentation":
            self._segmentation_gt_color_hex = None
            self._refresh_segmentation_gt_color_button()
            self._sync_segmentation_ground_truth_layer()
            self._apply_segmentation_color_to_fine_shape_edges()
        elif kind == "center":
            self._center_point_color_hex = None
            self._refresh_center_point_color_button()
            self._apply_center_point_style_to_layers()

    def _save_display_color_default(self, kind: str) -> None:
        key = DISPLAY_COLOR_SETTING_KEYS[kind]
        values = {
            "shell": self._ellipsoid_shell_color_hex,
            "fine_shape": self._fine_shape_surface_color_hex,
            "segmentation": self._segmentation_gt_color_hex,
            "center": self._center_point_color_hex,
        }
        self.settings.setValue(key, values[kind] or "")
        self.settings.sync()

    def _refresh_ellipsoid_shell_color_buttons(self) -> None:
        button = getattr(self, "ellipsoid_shell_color_button", None)
        reset_button = getattr(self, "ellipsoid_shell_color_reset_button", None)
        if button is None:
            return
        if isinstance(button, DisplayColorSwatchButton):
            button.setSwatchColor(self._display_control_color("shell"))
            if hasattr(self, "ellipsoid_opacity_slider"):
                self.ellipsoid_opacity_slider.setAccentColor(
                    self._display_control_color("shell")
                )
            if reset_button is not None:
                reset_button.setEnabled(self._ellipsoid_shell_color_hex is not None)
            return
        if self._ellipsoid_shell_color_hex is None:
            button.setText("Cell type defaults")
            button.setStyleSheet("")
            if reset_button is not None:
                reset_button.setEnabled(False)
            return
        color = QtGui.QColor(self._ellipsoid_shell_color_hex)
        text_color = "#111111" if color.lightnessF() >= 0.58 else "#FFFFFF"
        button.setText(color.name(QtGui.QColor.HexRgb).upper())
        button.setStyleSheet(
            "QPushButton { "
            f"background-color: {color.name()}; color: {text_color}; "
            "border: 1px solid rgba(255, 255, 255, 150); "
            "border-radius: 6px; padding: 4px 10px; font-weight: 700; }"
        )
        if reset_button is not None:
            reset_button.setEnabled(True)

    def choose_ellipsoid_shell_color(self) -> None:
        self._choose_custom_display_color("shell")

    def reset_ellipsoid_shell_color(self) -> None:
        self._reset_display_control_color("shell")

    def _apply_ellipsoid_shell_color_to_layers(self) -> None:
        # Rebuild only lightweight outline paths. Detection, PCA geometry and
        # FineShape data remain untouched when a display color is changed.
        self._mark_background_rings_dirty()
        if self.napari_viewer is not None:
            self._sync_background_ring_layer(self._layer_scale(), force=True)
            self._sync_selected_ring_layer(self._layer_scale())

    def _ellipsoid_shells_visible(self) -> bool:
        if self._gallery_result_source is not None and not self._gt_annotation_visible:
            return False
        return not hasattr(self, "ellipsoid_visibility_button") or self.ellipsoid_visibility_button.isChecked()

    def _selected_shell_visible(self) -> bool:
        if self._gallery_result_source is not None and not self._gt_annotation_visible:
            return False
        if self.selected_cell is None:
            return False
        return self._ellipsoid_shells_visible() or (
            hasattr(self, "selected_shell_when_hidden_button")
            and self.selected_shell_when_hidden_button.isChecked()
        )

    def toggle_selected_shell_when_hidden(self) -> None:
        if self.napari_viewer is not None:
            self._sync_napari_cells()

    def toggle_overlay_comparison(self) -> None:
        """Cycle edit, center search, and combined cell observation modes."""
        self._observation_mode_index = (self._observation_mode_index + 1) % 3
        modes = (
            {
                "key": "edit",
                "title": "Cell edit mode",
                "detail": "Shell 0.10  ·  Center 0.50  ·  Size 2",
                "shells": True,
                "shell_opacity": 0.10,
                "centers": True,
                "center_opacity": 0.50,
                "center_size": 2,
                "selected_shell": True,
            },
            {
                "key": "centers",
                "title": "Center search mode",
                "detail": "Centers only  ·  Size 1",
                "shells": False,
                "shell_opacity": 0.10,
                "centers": True,
                "center_opacity": 1.0,
                "center_size": 1,
                "selected_shell": False,
            },
            {
                "key": "combined",
                "title": "Combined observation mode",
                "detail": "Shell 0.40  ·  Center size 4",
                "shells": True,
                "shell_opacity": 0.40,
                "centers": True,
                "center_opacity": 0.94,
                "center_size": 4,
                "selected_shell": True,
            },
        )
        mode = modes[self._observation_mode_index]
        if self._observation_mode_index == 0 and self.napari_viewer is not None:
            layers = self.napari_viewer.layers
            self._observation_saved_fine_shape_visible = bool(
                any(
                    layer_name in layers and layers[layer_name].visible
                    for layer_name in (FINE_SHAPE_LAYER_NAME, FINE_SHAPE_SURFACE_LAYER_NAME)
                )
            )

        controls = (
            self.ellipsoid_visibility_button,
            self.center_visibility_button,
            self.selected_shell_when_hidden_button,
            self.ellipsoid_opacity,
            self.ellipsoid_opacity_slider,
            self.center_point_size,
            self.center_point_size_slider,
        )
        for control in controls:
            control.blockSignals(True)
        try:
            shells_visible = bool(mode["shells"])
            centers_visible = bool(mode["centers"])
            shell_opacity = float(mode["shell_opacity"])
            center_size = int(mode["center_size"])
            self._sync_compact_display_toggle(
                self.ellipsoid_visibility_button,
                shells_visible,
                "shell display",
            )
            self._sync_compact_display_toggle(
                self.center_visibility_button,
                centers_visible,
                "center display",
            )
            self.selected_shell_when_hidden_button.setChecked(
                bool(mode["selected_shell"])
            )
            self.ellipsoid_opacity.setValue(shell_opacity)
            self.ellipsoid_opacity_slider.setValue(int(round(shell_opacity * 100.0)))
            self.center_point_size.setValue(center_size)
            self.center_point_size_slider.setValue(center_size)
            self._center_point_opacity = float(mode["center_opacity"])
        finally:
            for control in controls:
                control.blockSignals(False)

        button = self.workspace_overlay_button
        button.blockSignals(True)
        button.setChecked(True)
        button.blockSignals(False)
        button.set_observation_mode(str(mode["key"]))
        button.setToolTip(
            f"{mode['title']}. Click to switch to next observation mode."
        )
        button.setAccessibleName(str(mode["title"]))

        if self.napari_viewer is not None:
            fine_layers = [
                self.napari_viewer.layers[layer_name]
                for layer_name in (FINE_SHAPE_LAYER_NAME, FINE_SHAPE_SURFACE_LAYER_NAME)
                if layer_name in self.napari_viewer.layers
            ]
            if fine_layers:
                fine_visible = (
                    False
                    if mode["key"] == "centers"
                    else self._observation_saved_fine_shape_visible
                )
                surface_exists = FINE_SHAPE_SURFACE_LAYER_NAME in self.napari_viewer.layers
                spec = self._fine_topology_spec
                for fine_layer in fine_layers:
                    layer_visible = fine_visible
                    if (
                        fine_layer.name == FINE_SHAPE_LAYER_NAME
                        and surface_exists
                        and spec is not None
                        and not spec.surface_show_labels
                        and not self._slicing_in_2d()
                    ):
                        layer_visible = False
                    self._set_layer_attr_if_changed(fine_layer, "visible", layer_visible)
                self._sync_compact_display_toggle(
                    self.fine_shape_visibility_button,
                    fine_visible,
                    "FineShape display",
                )
            if shells_visible and self._background_ring_layers_are_missing():
                self._mark_background_rings_dirty()
            self._sync_napari_cells()
            self._apply_ellipsoid_opacity_to_layers()
            self._apply_center_point_style_to_layers()
        self._show_rotation_mode_feedback(
            f"{mode['title']}\n{mode['detail']}",
            1600,
        )

    def _cell_centers_visible(self) -> bool:
        if self._gallery_result_source is not None and not self._gt_annotation_visible:
            return False
        return not hasattr(self, "center_visibility_button") or self.center_visibility_button.isChecked()

    def _center_point_size_value(self) -> int:
        if not hasattr(self, "center_point_size"):
            return DEFAULT_CENTER_POINT_SIZE
        return int(self.center_point_size.value())

    def toggle_ellipsoid_shells(self) -> None:
        visible = self._ellipsoid_shells_visible()
        self._sync_compact_display_toggle(
            self.ellipsoid_visibility_button,
            visible,
            "shell display",
        )
        if self.napari_viewer is not None:
            if visible:
                for layer_name in [*self._background_ring_layer_names(), "selected ellipsoid rings", "selected XYZ axes"]:
                    if layer_name in self.napari_viewer.layers:
                        self._set_layer_attr_if_changed(self.napari_viewer.layers[layer_name], "visible", True)
                # A hidden scene may never have built its background Shapes
                # layers. Rebuild only in that case; retained layers need a
                # cheap visibility flip and must not rewrite geometry data.
                if self._background_ring_layers_are_missing():
                    self._mark_background_rings_dirty()
                self._sync_napari_cells()
            else:
                # Keep the selected cell's compact control layer only when the
                # selected-shell option is enabled. This makes one cell fully
                # editable without bringing back neighbouring shell clutter.
                self._stop_control_drag()
                for layer_name in [*self._background_ring_layer_names(), "selected XYZ axes"]:
                    if layer_name in self.napari_viewer.layers:
                        self._set_layer_attr_if_changed(self.napari_viewer.layers[layer_name], "visible", False)
                self._sync_napari_cells()

    def toggle_cell_centers(self) -> None:
        visible = self._cell_centers_visible()
        self._sync_compact_display_toggle(
            self.center_visibility_button,
            visible,
            "center display",
        )
        self._apply_center_point_style_to_layers()

    def _refresh_center_point_color_button(self) -> None:
        button = getattr(self, "center_point_color_button", None)
        if isinstance(button, DisplayColorSwatchButton):
            color = QtGui.QColor(self._display_control_color("center"))
            button.setSwatchColor(color)
            self.center_point_size_slider.setAccentColor(color)

    def set_center_point_size_from_slider(self, value: int) -> None:
        if hasattr(self, "center_point_size"):
            self.center_point_size.blockSignals(True)
            self.center_point_size.setValue(int(value))
            self.center_point_size.blockSignals(False)
        self._apply_center_point_style_to_layers()

    def set_center_point_size_from_spin(self, value: int) -> None:
        if hasattr(self, "center_point_size_slider"):
            self.center_point_size_slider.blockSignals(True)
            self.center_point_size_slider.setValue(int(value))
            self.center_point_size_slider.blockSignals(False)
        self._apply_center_point_style_to_layers()

    def _apply_center_point_style_to_layers(self) -> None:
        if self.napari_viewer is None:
            return
        scale = self._layer_scale()
        self._sync_center_point_layer(scale)
        self._sync_gallery_ground_truth_layer()
        # After the rebuilds, never before. A replaced layer gets a brand new
        # vispy visual back on Napari's own defaults, so scene scaling and the
        # diagnostic sizes have to be pushed onto the layer that exists now.
        self._apply_diagnostic_center_style()
        self._sync_diagnostic_sphere_layer()
        self._sync_diagnostic_number_layer()
        layer_name = "selected 3D center and XYZ handles"
        if layer_name in self.napari_viewer.layers:
            control_points, colors, sizes = self._selected_control_points()
            if not control_points:
                self._remove_napari_layer(layer_name)
                self._last_control_data = None
            else:
                layer = self.napari_viewer.layers[layer_name]
                self._set_layer_attr_if_changed(layer, "face_color", self._napari_color_argument(colors))
                self._set_layer_attr_if_changed(layer, "size", np.asarray(sizes, dtype=float))
                self._style_high_priority_point_layer(layer)

    def _sync_napari_cells(self) -> None:
        assert self.napari_viewer is not None
        self._syncing_napari = True
        scale = self._layer_scale()
        try:
            self._sync_center_point_layer(scale)
            self._sync_annotation_center_layer(scale)
            self._sync_gallery_ground_truth_layer()

            control_points, control_colors, control_sizes = self._selected_control_points()
            if control_points:
                control_layer_existed = "selected 3D center and XYZ handles" in self.napari_viewer.layers
                control_layer = self._replace_points_layer(
                    "selected 3D center and XYZ handles",
                    np.asarray(control_points, dtype=float),
                    control_colors,
                    control_sizes,
                    scale,
                )
                if control_layer is not None:
                    self._style_high_priority_point_layer(control_layer)
                    self._set_layer_mode(control_layer, "select")
                    if not control_layer_existed:
                        self._connect_napari_event(control_layer, "data", self._napari_controls_changed)
                    self._attach_control_layer_drag_callback(control_layer)
                    try:
                        self.napari_viewer.layers.selection.active = control_layer
                    except Exception:
                        pass
                    self._last_control_data = np.asarray(control_layer.data, dtype=float).copy()
            else:
                self._remove_napari_layer("selected 3D center and XYZ handles")
                self._last_control_data = None

            self._sync_background_ring_layer(scale, force=self._background_rings_dirty)
            self._sync_selected_ring_layer(scale)
            self._sync_selected_axis_layer(scale)
            self._apply_napari_interaction_mode()
            self._raise_interaction_point_layers()
        finally:
            self._syncing_napari = False
        # Same reason as in _apply_center_point_style_to_layers: this is the
        # path a detection run comes down, and it rebuilds the center layers.
        self._apply_diagnostic_center_style()

    def _sync_center_point_layer(self, scale: tuple[float, float, float]) -> None:
        if self.napari_viewer is None:
            return
        if LEGACY_FINALIZED_CENTER_LAYER_NAME in self.napari_viewer.layers:
            self._remove_napari_layer(LEGACY_FINALIZED_CENTER_LAYER_NAME)
        # The selected center is hosted by its compact control layer whenever
        # the selected shell is visible, including the focused edit mode where
        # every other shell is hidden.
        selected_center_uses_control_layer = self._selected_shell_visible()
        center_items = [
            (index, cell)
            for index, cell in enumerate(self.cells)
            if not selected_center_uses_control_layer or index != self.selected_index
        ]
        center_cells = [cell for _, cell in center_items]
        self._center_layer_cell_indices = [index for index, _ in center_items]
        centers = np.asarray([[cell.z, cell.y, cell.x] for cell in center_cells], dtype=np.float32)
        center_opacity = float(getattr(self, "_center_point_opacity", 0.94))
        colors = [self._rgba_for_center(cell, alpha=center_opacity) for cell in center_cells]
        sizes = [float(self._center_point_size_value()) for _ in center_cells]
        if not center_cells:
            self._remove_napari_layer(MANUAL_CENTER_LAYER_NAME)
            return
        if MANUAL_CENTER_LAYER_NAME in self.napari_viewer.layers:
            centers_layer = self.napari_viewer.layers[MANUAL_CENTER_LAYER_NAME]
            current_centers = np.asarray(centers_layer.data)
            if current_centers.shape != centers.shape or not np.array_equal(current_centers, centers):
                centers_layer.data = centers
            self._set_layer_attr_if_changed(centers_layer, "scale", scale)
            self._set_layer_attr_if_changed(centers_layer, "size", np.asarray(sizes, dtype=float))
            self._set_layer_attr_if_changed(
                centers_layer,
                "face_color",
                self._napari_color_argument(colors),
            )
        else:
            centers_layer = self._replace_points_layer(MANUAL_CENTER_LAYER_NAME, centers, colors, sizes, scale)
            if centers_layer is not None:
                self._connect_napari_event(centers_layer, "selected_data", self._napari_cell_selection_changed)
        if centers_layer is not None:
            self._style_high_priority_point_layer(centers_layer)
            self._set_layer_mode(centers_layer, "select")
            self._raise_interaction_point_layers()

    def _sync_annotation_center_layer(self, scale: tuple[float, float, float]) -> None:
        if self.napari_viewer is None:
            return
        if len(self._annotation_centers_zyx) == 0:
            self._remove_napari_layer(ANNOTATION_CENTER_LAYER_NAME)
            return
        points = np.asarray(self._annotation_centers_zyx, dtype=np.float32)
        center_opacity = float(getattr(self, "_center_point_opacity", 0.94))
        face_color = np.asarray((1.0, 0.0, 0.82, center_opacity), dtype=float)
        border_color = np.asarray((1.0, 1.0, 1.0, center_opacity), dtype=float)
        if ANNOTATION_CENTER_LAYER_NAME in self.napari_viewer.layers:
            layer = self.napari_viewer.layers[ANNOTATION_CENTER_LAYER_NAME]
            current = np.asarray(layer.data)
            if current.shape != points.shape or not np.array_equal(current, points):
                layer.data = points
            self._set_layer_attr_if_changed(layer, "scale", scale)
            self._set_layer_attr_if_changed(
                layer,
                "size",
                float(self._center_point_size_value()),
            )
            self._set_layer_attr_if_changed(layer, "symbol", "square")
            self._set_layer_attr_if_changed(layer, "face_color", face_color)
            self._set_layer_attr_if_changed(layer, "border_color", border_color)
        else:
            kwargs = {
                "name": ANNOTATION_CENTER_LAYER_NAME,
                "size": float(self._center_point_size_value()),
                "symbol": "square",
                "face_color": face_color,
                "border_color": border_color,
                "border_width": 0.12,
                "scale": scale,
                "out_of_slice_display": True,
            }
            try:
                layer = self.napari_viewer.add_points(points, **kwargs)
            except TypeError:
                kwargs.pop("border_color", None)
                kwargs.pop("border_width", None)
                kwargs["edge_color"] = border_color
                try:
                    layer = self.napari_viewer.add_points(points, **kwargs)
                except TypeError:
                    kwargs.pop("edge_color", None)
                    kwargs.pop("out_of_slice_display", None)
                    layer = self.napari_viewer.add_points(points, **kwargs)
        self._set_layer_mode(layer, "pan_zoom")
        self._set_layer_attr_if_changed(layer, "opacity", 1.0)
        self._set_layer_attr_if_changed(layer, "blending", "translucent_no_depth")
        self._raise_interaction_point_layers()

    def _replace_points_layer(
        self,
        name: str,
        points: np.ndarray,
        colors: list[tuple[float, float, float, float]],
        sizes: list[float],
        scale: tuple[float, float, float],
    ):
        assert self.napari_viewer is not None
        if len(points) == 0:
            if name in self.napari_viewer.layers:
                self._remove_napari_layer(name)
            return None
        if len(sizes) > 1:
            point_sizes = np.asarray(sizes, dtype=float)
        elif sizes:
            point_sizes = float(max(sizes))
        else:
            point_sizes = 8.0
        border_alpha = (
            float(getattr(self, "_center_point_opacity", 0.94))
            if name == MANUAL_CENTER_LAYER_NAME
            else 0.65
        )
        kwargs = {
            "name": name,
            "size": point_sizes,
            "face_color": self._napari_color_argument(colors),
            "border_color": np.asarray((0.0, 0.0, 0.0, border_alpha), dtype=float),
            # A ring for contrast, not a band. 0.18 of the radius ate the
            # room the number needs and read as a thick black donut.
            "border_width": 0.07,
            "scale": scale,
            "out_of_slice_display": True,
        }
        if name in self.napari_viewer.layers:
            layer = self.napari_viewer.layers[name]
            new_points = np.asarray(points, dtype=np.float32)
            current_points = np.asarray(layer.data)
            if current_points.shape != new_points.shape or not np.array_equal(current_points, new_points):
                layer.data = new_points
            self._set_layer_attr_if_changed(layer, "scale", scale)
            self._set_layer_attr_if_changed(layer, "size", point_sizes)
            self._set_layer_attr_if_changed(layer, "face_color", self._napari_color_argument(colors))
            if name == MANUAL_CENTER_LAYER_NAME:
                border_color = np.asarray((0.0, 0.0, 0.0, border_alpha), dtype=float)
                self._set_layer_attr_if_changed(layer, "border_color", border_color)
                self._set_layer_attr_if_changed(layer, "edge_color", border_color)
            return layer
        try:
            return self.napari_viewer.add_points(points, **kwargs)
        except TypeError:
            kwargs.pop("out_of_slice_display", None)
            if isinstance(point_sizes, np.ndarray):
                kwargs["size"] = float(np.max(point_sizes[1:])) if len(point_sizes) > 1 else float(point_sizes[0]) if len(point_sizes) else 8.0
            return self.napari_viewer.add_points(points, **kwargs)
        except Exception:
            if isinstance(point_sizes, np.ndarray):
                kwargs["size"] = float(np.max(point_sizes[1:])) if len(point_sizes) > 1 else float(point_sizes[0]) if len(point_sizes) else 8.0
            kwargs.pop("out_of_slice_display", None)
            try:
                return self.napari_viewer.add_points(points, **kwargs)
            except Exception:
                return None

    def _napari_color_argument(self, colors: list[tuple[float, float, float, float]]):
        if not colors:
            return np.asarray((1.0, 0.0, 0.0, 1.0), dtype=float)
        if len(colors) == 1:
            return np.asarray(colors[0], dtype=float)
        return np.asarray(colors, dtype=float)

    def _set_layer_attr_if_changed(self, layer, name: str, value: object) -> None:
        """Avoid layer events when a visual property already has the requested value."""
        try:
            current = getattr(layer, name)
            if name == "colormap" and isinstance(value, str) and getattr(current, "name", None) == value:
                return
            if isinstance(current, np.ndarray) or isinstance(value, np.ndarray):
                if np.array_equal(np.asarray(current), np.asarray(value)):
                    return
            elif current == value:
                return
            setattr(layer, name, value)
        except Exception:
            pass

    def _connect_napari_event(self, layer, event_name: str, callback) -> None:
        try:
            getattr(layer.events, event_name).connect(callback)
        except Exception:
            return

    def _set_layer_mode(self, layer, mode: str) -> None:
        self._set_layer_attr_if_changed(layer, "mode", mode)

    def _diagnostic_replaces_flat_dots(self, layer_name: str) -> bool:
        """The mesh spheres stand in for these two while the mode is on."""

        return (
            layer_name in (MANUAL_CENTER_LAYER_NAME, GALLERY_CELLS_CENTER_LAYER_NAME)
            and self.diagnostic_mode_enabled()
        )

    def _style_high_priority_point_layer(self, layer) -> None:
        layer_name = getattr(layer, "name", "")
        if self._diagnostic_replaces_flat_dots(layer_name):
            # This is the small ring that kept turning up inside the sphere.
            # Hiding the layer elsewhere was not enough: this function runs
            # from several redraw paths afterwards and set it visible again,
            # and forced opacity back to 1.0 while it was there.
            visible = False
        elif layer_name == MANUAL_CENTER_LAYER_NAME:
            visible = self._cell_centers_visible()
        elif layer_name == GALLERY_GT_LAYER_NAME:
            visible = bool(self._gt_annotation_visible)
        elif layer_name == "selected 3D center and XYZ handles":
            visible = self._selected_shell_visible()
        else:
            visible = True
        for attr, value in (
            ("visible", visible),
            ("opacity", 1.0),
            ("blending", "translucent_no_depth"),
        ):
            self._set_layer_attr_if_changed(layer, attr, value)

    def _raise_interaction_point_layers(self) -> None:
        if self.napari_viewer is None:
            return
        ordered_names = [
            layer_name
            for layer_name in (
                "selected ellipsoid rings",
                "selected XYZ axes",
                GALLERY_GT_LAYER_NAME,
                MANUAL_CENTER_LAYER_NAME,
                ANNOTATION_CENTER_LAYER_NAME,
                "selected 3D center and XYZ handles",
            )
            if layer_name in self.napari_viewer.layers
        ]
        for layer_name in (
            GALLERY_GT_LAYER_NAME,
            MANUAL_CENTER_LAYER_NAME,
            "selected 3D center and XYZ handles",
        ):
            if layer_name not in self.napari_viewer.layers:
                continue
            self._style_high_priority_point_layer(self.napari_viewer.layers[layer_name])
        layers = self.napari_viewer.layers
        if [layer.name for layer in list(layers)[-len(ordered_names) :]] == ordered_names:
            return
        for layer_name in ordered_names:
            try:
                layer = layers[layer_name]
                current_index = list(layers).index(layer)
                target_index = len(layers)
                layers.move(current_index, target_index)
            except Exception as exc:
                self._log_napari_error(f"raise_interaction_layer:{layer_name}", exc)

    def set_interaction_mode(self, mode: str) -> None:
        if self._cell_rotation_mode:
            self._set_cell_rotation_mode(False, show_feedback=False)
        self._interaction_mode = "edit" if mode == "edit" else "view"
        if self._interaction_mode == "edit":
            self._camera_rotation_forced = False
        if hasattr(self, "view_mode_button") and hasattr(self, "edit_mode_button"):
            self.view_mode_button.blockSignals(True)
            self.edit_mode_button.blockSignals(True)
            self.view_mode_button.setChecked(self._interaction_mode == "view")
            self.edit_mode_button.setChecked(self._interaction_mode == "edit")
            self.view_mode_button.blockSignals(False)
            self.edit_mode_button.blockSignals(False)
        if hasattr(self, "workspace_camera_button"):
            self.workspace_camera_button.blockSignals(True)
            self.workspace_camera_button.setChecked(self._camera_rotation_forced)
            self.workspace_camera_button.blockSignals(False)
        self._apply_napari_interaction_mode()
        self._raise_interaction_point_layers()

    def _apply_napari_interaction_mode(self) -> None:
        if getattr(self.napari_viewer, "layers", None) is None:
            return
        if self._interaction_mode == "edit":
            self._activate_control_layer()
        else:
            self._activate_view_layer()

    def _activate_control_layer(self) -> None:
        if self.napari_viewer is None:
            return
        if not self._selected_shell_visible():
            self._activate_view_layer()
            return
        layer_name = "selected 3D center and XYZ handles"
        if layer_name not in self.napari_viewer.layers:
            return
        try:
            layer = self.napari_viewer.layers[layer_name]
            self._set_layer_mode(layer, "select")
            self._attach_control_layer_drag_callback(layer)
            self.napari_viewer.layers.selection.active = layer
        except Exception:
            pass

    def _activate_view_layer(self) -> None:
        if self.napari_viewer is None:
            return
        for layer_name in (
            "selected 3D center and XYZ handles",
            MANUAL_CENTER_LAYER_NAME,
            "selected XYZ axes",
        ):
            if layer_name in self.napari_viewer.layers:
                self._set_layer_mode(self.napari_viewer.layers[layer_name], "pan_zoom")
                if layer_name == "selected 3D center and XYZ handles":
                    self._attach_control_layer_drag_callback(self.napari_viewer.layers[layer_name])
        volume_layer = (
            self._napari_preview_layer()
            if self._sequence_preview_visible
            else self._napari_volume_layer()
        )
        if volume_layer is not None:
            try:
                self.napari_viewer.layers.selection.active = volume_layer
            except Exception:
                pass
        if self._selected_shell_visible():
            self._sync_selected_ring_layer(self._layer_scale())

    def _replace_shapes_layer(
        self,
        name: str,
        paths: list[np.ndarray],
        colors: list[tuple[float, float, float, float]],
        scale: tuple[float, float, float],
        *,
        edge_width: float,
        opacity: float,
    ) -> None:
        assert self.napari_viewer is not None
        if not paths:
            if name in self.napari_viewer.layers:
                self._remove_napari_layer(name)
            return
        if name in self.napari_viewer.layers:
            layer = self.napari_viewer.layers[name]
            layer.data = paths
            self._set_layer_attr_if_changed(layer, "scale", scale)
            self._set_layer_attr_if_changed(layer, "edge_color", self._napari_color_argument(colors))
            self._set_layer_attr_if_changed(layer, "edge_width", max(edge_width, 0.1))
            self._set_layer_attr_if_changed(layer, "opacity", opacity)
            # 3D transparent paths must not write an invisible depth mask. The
            # old translucent mode erased FineShape triangles behind a shell
            # when the camera moved close to the ellipsoid outline.
            self._set_layer_attr_if_changed(layer, "blending", "translucent_no_depth")
            self._set_layer_attr_if_changed(layer, "visible", True)
            return
        try:
            layer = self.napari_viewer.add_shapes(
                paths,
                shape_type="path",
                name=name,
                edge_color=self._napari_color_argument(colors),
                edge_width=max(edge_width, 0.1),
                opacity=opacity,
                scale=scale,
            )
        except TypeError:
            layer = self.napari_viewer.add_shapes(
                paths,
                shape_type="path",
                name=name,
                edge_color=self._napari_color_argument(colors),
                edge_width=max(edge_width, 0.1),
                opacity=opacity,
            )
            try:
                layer.scale = scale
            except Exception:
                pass
        self._set_layer_attr_if_changed(layer, "blending", "translucent_no_depth")

    def _background_ring_layer_name(self, chunk_index: int) -> str:
        return "manual ellipsoid rings" if chunk_index == 0 else f"manual ellipsoid rings {chunk_index:04d}"

    def _background_ring_layer_names(self) -> list[str]:
        if self.napari_viewer is None:
            return []
        return [
            layer.name
            for layer in self.napari_viewer.layers
            if layer.name == "manual ellipsoid rings" or layer.name.startswith("manual ellipsoid rings ")
        ]

    def _background_ring_layers_are_missing(self) -> bool:
        """Return true only when visible non-selected shells lack a chunk layer."""

        if self.napari_viewer is None:
            return False
        displayed_indices = self._dense_background_ring_indices()
        selected_index = self.selected_index if self.selected_cell is not None else None
        expected_names: set[str] = set()
        for start in range(0, len(displayed_indices), BACKGROUND_CELLS_PER_LAYER):
            chunk = displayed_indices[start : start + BACKGROUND_CELLS_PER_LAYER]
            if any(cell_index != selected_index for cell_index in chunk):
                expected_names.add(
                    self._background_ring_layer_name(start // BACKGROUND_CELLS_PER_LAYER)
                )
        if not expected_names:
            return False
        return not expected_names.issubset(set(self._background_ring_layer_names()))

    def _remove_background_ring_layers(self) -> None:
        for layer_name in self._background_ring_layer_names():
            self._remove_napari_layer(layer_name)
        self._background_ring_layer_cells.clear()
        self._background_ring_subset_indices = ()

    def _dense_background_ring_indices(self) -> tuple[int, ...]:
        if len(self.cells) <= DENSE_SCENE_CELL_THRESHOLD:
            return tuple(range(len(self.cells)))
        budget = min(DENSE_SCENE_SHELL_BUDGET, len(self.cells))
        if self.selected_cell is None:
            return tuple(np.linspace(0, len(self.cells) - 1, budget, dtype=int).tolist())
        centers = np.asarray([[cell.z, cell.y, cell.x] for cell in self.cells], dtype=np.float32)
        selected = np.asarray(
            [self.selected_cell.z, self.selected_cell.y, self.selected_cell.x],
            dtype=np.float32,
        )
        scale = np.asarray(self._layer_scale(), dtype=np.float32)
        squared_distance = np.sum(((centers - selected) * scale) ** 2, axis=1)
        nearest = np.argpartition(squared_distance, budget - 1)[:budget]
        nearest = nearest[np.argsort(squared_distance[nearest], kind="stable")]
        return tuple(int(index) for index in nearest)

    def _sync_background_ring_layer(self, scale: tuple[float, float, float], *, force: bool) -> None:
        if self.napari_viewer is None:
            return
        selected_cell_id = self.selected_cell.name if self.selected_cell is not None else None
        selected_cell_index = self.selected_index if self.selected_cell is not None else None
        selection_changed = selected_cell_id != self._background_selected_cell_id
        if not self._ellipsoid_shells_visible():
            for layer_name in self._background_ring_layer_names():
                self._set_layer_attr_if_changed(self.napari_viewer.layers[layer_name], "visible", False)
            self._background_selected_cell_id = selected_cell_id
            self._background_selected_cell_index = selected_cell_index
            return

        dense_scene = len(self.cells) > DENSE_SCENE_CELL_THRESHOLD
        displayed_indices = self._dense_background_ring_indices()
        dense_subset_changed = dense_scene and displayed_indices != self._background_ring_subset_indices

        if not force and not self._background_rings_dirty and not selection_changed and not dense_subset_changed:
            for layer_name in self._background_ring_layer_names():
                layer = self.napari_viewer.layers[layer_name]
                self._set_layer_attr_if_changed(layer, "scale", scale)
                self._set_layer_attr_if_changed(layer, "opacity", self.ellipsoid_opacity.value())
                # Napari can retain an older Shapes blending mode while the
                # layer data stays cached. Reassert the no-depth overlay mode
                # on the cheap style-only path so a transparent path never
                # returns as an invisible depth occluder after UI refreshes.
                self._set_layer_attr_if_changed(layer, "blending", "translucent_no_depth")
                self._set_layer_attr_if_changed(layer, "visible", True)
            return

        cell_count_for_layers = len(displayed_indices) if dense_scene else len(self.cells)
        chunk_count = (cell_count_for_layers + BACKGROUND_CELLS_PER_LAYER - 1) // BACKGROUND_CELLS_PER_LAYER
        full_rebuild = dense_scene or self._background_rings_dirty or (force and not selection_changed)
        if full_rebuild:
            chunk_indices = set(range(chunk_count))
            next_layer_cells: dict[str, list[str]] = {}
        else:
            chunk_indices: set[int] = set()
            for cell_index in (self._background_selected_cell_index, selected_cell_index):
                if cell_index is not None and 0 <= cell_index < len(self.cells):
                    chunk_indices.add(cell_index // BACKGROUND_CELLS_PER_LAYER)
            next_layer_cells = dict(self._background_ring_layer_cells)

        expected_layer_names = {self._background_ring_layer_name(index) for index in range(chunk_count)}
        if full_rebuild:
            for layer_name in self._background_ring_layer_names():
                if layer_name not in expected_layer_names:
                    self._remove_napari_layer(layer_name)

        cached_gallery_rings = (
            self._gallery_frame_ring_paths(self.current_volume_index, scale)
            if self._gallery_result_source is not None
            else None
        )
        for chunk_index in sorted(chunk_indices):
            start = chunk_index * BACKGROUND_CELLS_PER_LAYER
            stop = min(cell_count_for_layers, start + BACKGROUND_CELLS_PER_LAYER)
            rings: list[np.ndarray] = []
            ring_colors: list[tuple[float, float, float, float]] = []
            ring_owner_ids: list[str] = []
            cell_indices = displayed_indices[start:stop] if dense_scene else range(start, stop)
            for cell_index in cell_indices:
                if cell_index == selected_cell_index:
                    continue
                cell = self.cells[cell_index]
                if cached_gallery_rings is not None and cell_index < len(cached_gallery_rings):
                    cell_rings = cached_gallery_rings[cell_index]
                else:
                    cell_rings = make_cell_rings(
                        cell,
                        segments=BACKGROUND_RING_SEGMENTS,
                        rings_per_axis=BACKGROUND_RINGS_PER_AXIS,
                        radius_scale=1.0,
                        layer_scale_zyx=scale,
                    )
                rings.extend(cell_rings)
                ring_colors.extend(
                    [self._rgba_for_ellipsoid_shell(cell, alpha=1.0)] * len(cell_rings)
                )
                ring_owner_ids.extend([cell.name] * len(cell_rings))
            layer_name = self._background_ring_layer_name(chunk_index)
            self._replace_shapes_layer(
                layer_name,
                rings,
                ring_colors,
                scale,
                edge_width=0.16,
                opacity=self.ellipsoid_opacity.value(),
            )
            if layer_name in self.napari_viewer.layers:
                self._set_layer_attr_if_changed(self.napari_viewer.layers[layer_name], "visible", True)
            next_layer_cells[layer_name] = ring_owner_ids
            if self._busy_dialog is not None:
                mode = "adaptive local LOD" if dense_scene else "full detail"
                self._update_busy_dialog(
                    f"Drawing editable shells ({mode}) {chunk_index + 1}/{max(1, chunk_count)}..."
                )

        self._background_ring_layer_cells = next_layer_cells
        self._manual_ring_cell_ids = [
            owner
            for layer_name in sorted(self._background_ring_layer_cells)
            for owner in self._background_ring_layer_cells[layer_name]
        ]
        self._background_selected_cell_id = selected_cell_id
        self._background_selected_cell_index = selected_cell_index
        self._background_ring_subset_indices = displayed_indices if dense_scene else ()
        self._background_rings_dirty = False
        if dense_scene and self._busy_dialog is not None:
            self._append_auto_log(
                f"Dense scene LOD: showing {len(displayed_indices)} nearby shells out of {len(self.cells)} cells; "
                "all centers remain visible and the selected cell keeps full detail."
            )

    def _sync_selected_ring_layer(
        self,
        scale: tuple[float, float, float],
        *,
        segments: int = SELECTED_RING_SEGMENTS,
        rings_per_axis: int = SELECTED_RINGS_PER_AXIS,
        update_style: bool = True,
    ) -> None:
        if self.napari_viewer is None:
            return
        layer_name = "selected ellipsoid rings"
        cell = self.selected_cell
        if cell is None:
            self._remove_napari_layer(layer_name)
            return
        if not self._selected_shell_visible():
            if layer_name in self.napari_viewer.layers:
                self._set_layer_attr_if_changed(self.napari_viewer.layers[layer_name], "visible", False)
            return
        paths = make_cell_rings(
            cell,
            segments=segments,
            rings_per_axis=rings_per_axis,
            radius_scale=1.0,
            layer_scale_zyx=scale,
        )
        colors = [self._rgba_for_ellipsoid_shell(cell, alpha=1.0)] * len(paths)
        if layer_name in self.napari_viewer.layers:
            layer = self.napari_viewer.layers[layer_name]
            layer.data = paths
            if update_style:
                self._set_layer_attr_if_changed(layer, "scale", scale)
                self._set_layer_attr_if_changed(layer, "opacity", self.ellipsoid_opacity.value())
                self._set_layer_attr_if_changed(layer, "edge_color", self._napari_color_argument(colors))
                self._set_layer_attr_if_changed(layer, "edge_width", 0.32)
            # Drag feedback reuses this selected Shapes layer and may skip the
            # other style writes, but it must still keep depth writes disabled.
            self._set_layer_attr_if_changed(layer, "blending", "translucent_no_depth")
            self._set_layer_attr_if_changed(layer, "visible", True)
            return
        self._replace_shapes_layer(
            layer_name,
            paths,
            colors,
            scale,
            edge_width=0.32,
            opacity=self.ellipsoid_opacity.value(),
        )

    def _sync_selected_axis_layer(self, scale: tuple[float, float, float]) -> None:
        if self.napari_viewer is None:
            return
        layer_name = "selected XYZ axes"
        if self.selected_cell is None:
            self._remove_napari_layer(layer_name)
            return
        if not self._ellipsoid_shells_visible():
            if layer_name in self.napari_viewer.layers:
                self._set_layer_attr_if_changed(self.napari_viewer.layers[layer_name], "visible", False)
            return
        axis_paths, axis_colors = self._selected_axis_paths()
        if not axis_paths:
            self._remove_napari_layer(layer_name)
            return
        if layer_name in self.napari_viewer.layers:
            layer = self.napari_viewer.layers[layer_name]
            layer.data = axis_paths
            self._set_layer_attr_if_changed(layer, "scale", scale)
            self._set_layer_attr_if_changed(layer, "opacity", 1.0)
            self._set_layer_attr_if_changed(layer, "edge_color", self._napari_color_argument(axis_colors))
            # The selected axes share the same 3D path renderer as the rings.
            # Keeping no-depth blending here prevents axis ribbons from making
            # matching holes in a nearby FineShape triangle surface.
            self._set_layer_attr_if_changed(layer, "blending", "translucent_no_depth")
            self._set_layer_attr_if_changed(layer, "visible", True)
            return
        self._replace_shapes_layer(
            layer_name,
            axis_paths,
            axis_colors,
            scale,
            edge_width=SELECTED_AXIS_WIDTH,
            opacity=1.0,
        )

    def _remove_manual_ring_entry(self, cell_name: str) -> None:
        """
        Remove the background ring paths for one deleted cell.

        This prevents a deleted cell from leaving stale ring geometry until the
        normal background synchronization cycle runs.
        """
        self._manual_ring_cell_ids = [name for name in self._manual_ring_cell_ids if name != cell_name]
        self._mark_background_rings_dirty()

    def _mark_background_rings_dirty(self, *, schedule: bool = False) -> None:
        self._background_rings_dirty = True
        if schedule and self.napari_viewer is not None:
            self._background_ring_refresh_timer.start(700)

    def _refresh_background_ring_layer(self) -> None:
        if self._syncing_napari or self.napari_viewer is None or self.volume is None:
            return
        current_selected_id = self.selected_cell.name if self.selected_cell is not None else None
        if not self._background_rings_dirty and current_selected_id == self._background_selected_cell_id:
            return
        if self._dragging_control_point is not None:
            self._background_ring_refresh_timer.start(100)
            return
        self._syncing_napari = True
        try:
            self._sync_background_ring_layer(self._layer_scale(), force=True)
            self._raise_interaction_point_layers()
        except Exception as exc:
            self._log_napari_error("_refresh_background_ring_layer", traceback.format_exc() if not isinstance(exc, str) else exc)
        finally:
            self._syncing_napari = False

    def update_napari_edit_layers(self) -> None:
        if self._syncing_napari or self.napari_viewer is None or self.volume is None:
            return
        self._syncing_napari = True
        try:
            scale = self._layer_scale()
            self._sync_center_point_layer(scale)
            self._sync_annotation_center_layer(scale)
            current_selected_id = self.selected_cell.name if self.selected_cell is not None else None
            if self._background_rings_dirty or current_selected_id != self._background_selected_cell_id:
                self._sync_background_ring_layer(scale, force=True)
            control_points, control_colors, control_sizes = self._selected_control_points()
            control_layer_name = "selected 3D center and XYZ handles"
            if control_points:
                control_layer_existed = control_layer_name in self.napari_viewer.layers
                control_layer = self._replace_points_layer(
                    control_layer_name,
                    np.asarray(control_points, dtype=np.float32),
                    control_colors,
                    control_sizes,
                    scale,
                )
                if control_layer is None:
                    raise RuntimeError("Could not create selected cell control points.")
                # Programmatic layer.data changes fire napari's layer data
                # event. _syncing_napari stays true for the whole block so the
                # data callback treats this as an internal redraw instead of
                # another user drag, which prevents recursive refresh freezes.
                new_control_data = np.asarray(control_points, dtype=np.float32)
                current_control_data = np.asarray(control_layer.data)
                if current_control_data.shape != new_control_data.shape or not np.array_equal(
                    current_control_data, new_control_data
                ):
                    control_layer.data = new_control_data
                self._set_layer_attr_if_changed(control_layer, "scale", scale)
                self._set_layer_attr_if_changed(
                    control_layer, "face_color", self._napari_color_argument(control_colors)
                )
                self._set_layer_attr_if_changed(control_layer, "size", np.asarray(control_sizes, dtype=float))
                self._style_high_priority_point_layer(control_layer)
                self._set_layer_mode(control_layer, "select")
                if not control_layer_existed:
                    self._connect_napari_event(
                        control_layer,
                        "data",
                        self._napari_controls_changed,
                    )
                self._attach_control_layer_drag_callback(control_layer)
                self._last_control_data = np.asarray(control_layer.data, dtype=float).copy()
            elif control_layer_name in self.napari_viewer.layers:
                self._remove_napari_layer(control_layer_name)
                self._last_control_data = None

            self._sync_selected_ring_layer(scale)
            for layer_name in self._background_ring_layer_names():
                ring_layer = self.napari_viewer.layers[layer_name]
                self._set_layer_attr_if_changed(ring_layer, "scale", scale)
                self._set_layer_attr_if_changed(ring_layer, "opacity", self.ellipsoid_opacity.value())
            self._sync_selected_axis_layer(scale)

            self._apply_napari_interaction_mode()
            self._raise_interaction_point_layers()
        except Exception as exc:
            self._log_napari_error("update_napari_edit_layers", traceback.format_exc() if not isinstance(exc, str) else exc)
        finally:
            self._syncing_napari = False

    def _selected_axis_paths(self) -> tuple[list[np.ndarray], list[tuple[float, float, float, float]]]:
        cell = self.selected_cell
        if cell is None:
            return [], []
        center_xyz = np.asarray([cell.x, cell.y, cell.z], dtype=float)
        local_paths = (
            np.asarray([[-cell.a, 0.0, 0.0], [cell.a, 0.0, 0.0]]),
            np.asarray([[0.0, -cell.b, 0.0], [0.0, cell.b, 0.0]]),
            np.asarray([[0.0, 0.0, -cell.c], [0.0, 0.0, cell.c]]),
        )
        paths = [
            (
                center_xyz
                + rotate_local_raw_vectors_in_physical_space(
                    cell,
                    local,
                    self._layer_scale(),
                )
            )[:, [2, 1, 0]]
            for local in local_paths
        ]
        colors = [
            (0.10, 0.55, 1.0, 1.0),
            (0.22, 1.0, 0.25, 1.0),
            (1.0, 0.45, 0.10, 1.0),
        ]
        return paths, colors

    def _selected_handle_points(self) -> tuple[list[np.ndarray], list[tuple[float, float, float, float]]]:
        cell = self.selected_cell
        if cell is None:
            return [], []
        center_xyz = np.asarray([cell.x, cell.y, cell.z], dtype=float)
        local_points = np.asarray(
            [
                [-cell.a, 0.0, 0.0], [cell.a, 0.0, 0.0],
                [0.0, -cell.b, 0.0], [0.0, cell.b, 0.0],
                [0.0, 0.0, -cell.c], [0.0, 0.0, cell.c],
            ],
            dtype=float,
        )
        world_xyz = center_xyz + rotate_local_raw_vectors_in_physical_space(
            cell,
            local_points,
            self._layer_scale(),
        )
        points = [point.copy() for point in world_xyz[:, [2, 1, 0]]]
        points = self._clamp_control_points(points)
        colors = [
            (0.10, 0.55, 1.0, 0.55),
            (0.10, 0.55, 1.0, 0.55),
            (0.22, 1.0, 0.25, 0.55),
            (0.22, 1.0, 0.25, 0.55),
            (1.0, 0.45, 0.10, 0.55),
            (1.0, 0.45, 0.10, 0.55),
        ]
        return points, colors

    def _clamp_control_points(self, points: list[np.ndarray]) -> list[np.ndarray]:
        if self.volume is None:
            return points
        z_max, y_max, x_max = self.volume.shape
        z_min = 0.0
        y_min = 0.0
        x_min = 0.0
        z_lim = max(0.0, z_max - 1)
        y_lim = max(0.0, y_max - 1)
        x_lim = max(0.0, x_max - 1)
        for point in points:
            point[0] = float(np.clip(point[0], z_min, z_lim))
            point[1] = float(np.clip(point[1], y_min, y_lim))
            point[2] = float(np.clip(point[2], x_min, x_lim))
        return points

    def _selected_control_points(
        self,
    ) -> tuple[list[np.ndarray], list[tuple[float, float, float, float]], list[float]]:
        cell = self.selected_cell
        if cell is None or not self._selected_shell_visible():
            return [], [], []
        handle_points, handle_colors = self._selected_handle_points()
        center = np.asarray([cell.z, cell.y, cell.x], dtype=float)
        center_visible = self._cell_centers_visible()
        center_size = float(self._center_point_size_value()) if center_visible else 0.01
        center_color = (
            self._rgba_for_center(
                cell,
                alpha=float(getattr(self, "_center_point_opacity", 0.94)),
            )
            if center_visible
            else self._rgba_for_center(cell, alpha=0.0)
        )
        handle_size = 4.8
        return (
            [center] + handle_points,
            [center_color] + handle_colors,
            [center_size] + [handle_size] * len(handle_points),
        )

    def _sync_selected_cell_from_control_layer(
        self,
        data: np.ndarray,
        moved_index: int | None,
    ) -> np.ndarray:
        cell = self.selected_cell
        if cell is None:
            return data
        if data.ndim != 2 or data.shape[1] != 3:
            return data
        if data.shape[0] < 1:
            return data

        if self._cell_rotation_mode:
            # A rotation drag must never be interpreted as a handle drag.
            # Restore the exact center and radii that were active on entry,
            # then return the current rotated anchor coordinates to Napari.
            self._restore_rotation_locked_cell_state()
            control_points, _colors, _sizes = self._selected_control_points()
            return np.asarray(control_points, dtype=float) if control_points else data

        clamped_data = np.asarray(data, dtype=float).copy()
        if self.volume is not None:
            z_max, y_max, x_max = self.volume.shape
            clamped_data[:, 0] = np.clip(clamped_data[:, 0], 0.0, max(0.0, z_max - 1))
            clamped_data[:, 1] = np.clip(clamped_data[:, 1], 0.0, max(0.0, y_max - 1))
            clamped_data[:, 2] = np.clip(clamped_data[:, 2], 0.0, max(0.0, x_max - 1))
        old_a, old_b, old_c = cell.a, cell.b, cell.c
        cell.z, cell.y, cell.x = float(clamped_data[0, 0]), float(clamped_data[0, 1]), float(clamped_data[0, 2])

        local_delta = None
        if moved_index is not None and 0 < moved_index < clamped_data.shape[0]:
            moved_xyz = clamped_data[moved_index, [2, 1, 0]]
            center_xyz = np.asarray([cell.x, cell.y, cell.z], dtype=float)
            local_delta = raw_world_vector_to_local_raw(
                cell,
                moved_xyz - center_xyz,
                self._layer_scale(),
            )

        if moved_index in (1, 2) and local_delta is not None:
            cell.a = max(1.0, abs(float(local_delta[0])))
            cell.b, cell.c = old_b, old_c
        elif moved_index in (3, 4) and local_delta is not None:
            cell.b = max(1.0, abs(float(local_delta[1])))
            cell.a, cell.c = old_a, old_c
        elif moved_index in (5, 6) and local_delta is not None:
            cell.c = max(1.0, abs(float(local_delta[2])))
            cell.a, cell.b = old_a, old_b
        else:
            cell.a, cell.b, cell.c = old_a, old_b, old_c

        if clamped_data.shape[0] >= 7:
            handle_points = self._selected_handle_points()[0]
            if len(handle_points) >= 6:
                clamped_data[1:7] = handle_points
        self._clamp_cell_to_volume(cell)
        return np.asarray(self._clamp_control_points([np.asarray(row) for row in clamped_data]), dtype=float)

    def _detect_moved_control_index(self, data: np.ndarray) -> int:
        if self._last_control_data is None or self._last_control_data.shape != data.shape:
            return 0
        deltas = np.linalg.norm(data - self._last_control_data, axis=1)
        if np.any(deltas > 0):
            return int(np.argmax(deltas))
        return 0

    def _refresh_selected_ellipsoid_feedback(
        self,
        *,
        fast: bool = False,
        ring_segments: int = SELECTED_RING_SEGMENTS,
        rings_per_axis: int = SELECTED_RINGS_PER_AXIS,
    ) -> None:
        if self.napari_viewer is None or self.volume is None:
            return
        cell = self.selected_cell
        if cell is None:
            return

        if fast:
            try:
                scale = self._layer_scale()
                self._sync_selected_ring_layer(
                    scale,
                    segments=ring_segments,
                    rings_per_axis=rings_per_axis,
                    update_style=False,
                )
            except Exception as exc:
                self._log_napari_error("_refresh_selected_ellipsoid_feedback", exc)
            return

        self._cell_to_controls()
        self._update_selected_list_item()
        scale = self._layer_scale()
        self._sync_selected_ring_layer(scale)
        self._sync_selected_axis_layer(scale)
        self._raise_interaction_point_layers()

    def _attach_control_layer_drag_callback(self, layer) -> None:
        try:
            # Append after Napari's native Points.select generator.  On every
            # move the native callback updates layer.data first, then this
            # callback consumes the newest coordinates without a one-frame lag.
            callbacks = layer.mouse_drag_callbacks
            for callback in list(callbacks):
                if (
                    getattr(callback, "__self__", None) is self
                    and getattr(callback, "__func__", None) is InitialStateBuilder._on_control_layer_drag
                ):
                    callbacks.remove(callback)
            callbacks.append(self._on_control_layer_drag)
            self._control_drag_layer = layer
            self._control_drag_callback_installed = True
        except Exception as exc:
            self._log_napari_error("_attach_control_layer_drag_callback", exc)

    def _start_control_drag(self, point_index: int) -> None:
        self._push_geometry_undo()
        self._dragging_control_point = point_index
        self._drag_update_enabled = True
        self._pending_drag_moved_index = None
        self._drag_feedback_timer.stop()
        # Never allow a previously scheduled bulk background refresh to land
        # in the middle of a drag.
        self._background_ring_refresh_timer.stop()
        if self.napari_viewer is not None and "selected 3D center and XYZ handles" in self.napari_viewer.layers:
            try:
                data = np.asarray(self.napari_viewer.layers["selected 3D center and XYZ handles"].data, dtype=float)
                if data.ndim == 2 and data.shape[1] == 3:
                    self._last_control_data = data.copy()
            except Exception:
                self._last_control_data = None

    def _on_control_layer_drag(self, layer, event):
        """Napari drag generator that runs after the native Points mover."""
        if (
            self.napari_viewer is None
            or self._syncing_napari
            or self._cell_rotation_mode
            or not self._selected_shell_visible()
        ):
            return
        try:
            control_layer = self.napari_viewer.layers["selected 3D center and XYZ handles"]
        except Exception:
            return
        if layer is not control_layer:
            return
        moved_index = self._control_point_hit_index(event)
        if moved_index is None:
            return
        self._start_control_drag(moved_index)
        yield
        while getattr(event, "type", None) == "mouse_move":
            self._queue_live_control_drag(moved_index)
            yield
        self._drag_feedback_timer.stop()
        self._pending_drag_moved_index = None
        if self._dragging_control_point is not None:
            self._sync_live_control_drag(moved_index, finalize=True)

    def _queue_live_control_drag(self, moved_index: int) -> None:
        if not self._drag_update_enabled or self._dragging_control_point is None:
            return
        self._pending_drag_moved_index = moved_index
        if not self._drag_feedback_timer.isActive():
            self._drag_feedback_timer.start()

    def _flush_pending_drag_feedback(self) -> None:
        moved_index = self._pending_drag_moved_index
        self._pending_drag_moved_index = None
        if moved_index is None or self._dragging_control_point is None:
            return
        self._sync_live_control_drag(moved_index)

    def _stop_control_drag(self) -> None:
        self._drag_feedback_timer.stop()
        self._pending_drag_moved_index = None
        self._drag_update_enabled = False
        self._dragging_control_point = None
        if self.napari_viewer is None:
            return
        self._raise_interaction_point_layers()

    def _remove_napari_layer(self, name: str) -> None:
        assert self.napari_viewer is not None
        try:
            layer = self.napari_viewer.layers[name]
            self.napari_viewer.layers.remove(layer)
            if name == "selected 3D center and XYZ handles":
                self._control_drag_callback_installed = False
                self._control_drag_layer = None
        except Exception:
            pass

    def _napari_image_layer_ids(self) -> set[int]:
        """Return the image layers that existed before a Studio shortcut runs."""
        if self.napari_viewer is None:
            return set()
        try:
            return {
                id(layer)
                for layer in self.napari_viewer.layers
                if getattr(layer, "_type_string", "") == "image"
            }
        except RuntimeError:
            return set()

    def _schedule_clipboard_image_cleanup(self, image_layer_ids: set[int]) -> None:
        """Remove a late clipboard image if an old Napari action still fires."""
        if self.napari_viewer is None:
            return
        for delay_ms in (0, 100):
            QtCore.QTimer.singleShot(
                delay_ms,
                lambda known_ids=set(image_layer_ids): self._remove_new_clipboard_image_layers(known_ids),
            )

    def _remove_new_clipboard_image_layers(self, image_layer_ids: set[int]) -> None:
        self._remove_orphaned_clipboard_image_layers(known_image_ids=image_layer_ids)

    def _remove_orphaned_clipboard_image_layers(
        self, *, known_image_ids: set[int] | None = None
    ) -> None:
        """Remove screenshot planes left by older Ctrl+N handling.

        Studio loads 3D TIFF volumes. An unbacked 2D Image (including an RGB
        screenshot, whose spatial ndim is two) cannot be one of those volumes.
        Preserve file/plugin-backed images and every 3D layer; never remove a
        user's source file or infer clipboard origin from a mutable layer name.
        """
        if self.napari_viewer is None:
            return
        protected_names = {
            self._napari_volume_layer_name,
            "real frame volume",
            SEQUENCE_PREVIEW_LAYER_NAME,
        }
        try:
            layers = list(self.napari_viewer.layers)
        except RuntimeError:
            return
        removed = 0
        for layer in layers:
            if known_image_ids is not None and id(layer) in known_image_ids:
                continue
            if getattr(layer, "_type_string", "") != "image":
                continue
            if getattr(layer, "name", "") in protected_names:
                continue
            if getattr(layer, "ndim", None) != 2:
                continue
            source = getattr(layer, "source", None)
            if any(
                getattr(source, field, None) is not None
                for field in ("path", "reader_plugin", "sample", "widget", "parent")
            ):
                continue
            try:
                self.napari_viewer.layers.remove(layer)
                removed += 1
            except (RuntimeError, ValueError):
                continue
        if removed:
            print(f"[initializer-shortcut] removed orphaned clipboard planes={removed}", file=sys.stderr, flush=True)

    def _log_napari_error(self, context: str, error: object) -> None:
        message = str(error)
        try:
            with Path("/tmp/celluniverse_local_python_app.log").open("a", encoding="utf-8") as handle:
                handle.write(f"\n[NAPARI ERROR] {context}\n{message}\n")
        except Exception:
            pass

    def _log_voxel_resolution(
        self,
        path: Path,
        selected_values: dict[str, tuple[float, str]],
        resolution_mode: str,
    ) -> None:
        values = ", ".join(
            f"{axis}={selected_values[axis][0]:.6g}" for axis in ("x", "y", "z")
        )
        sources = "; ".join(selected_values[axis][1] for axis in ("x", "y", "z"))
        try:
            with Path("/tmp/celluniverse_local_python_app.log").open("a", encoding="utf-8") as handle:
                handle.write(
                    "\n[VOXEL SCALE] "
                    f"generation={self._sequence_load_generation} mode={resolution_mode}\n"
                    f"path={path}\nvalues={values}\nsources={sources}\n"
                )
        except Exception:
            pass

    def _napari_controls_changed(self, event=None) -> None:
        if self._syncing_napari or self.napari_viewer is None:
            return
        layer_name = "selected 3D center and XYZ handles"
        if layer_name not in self.napari_viewer.layers:
            return
        if self._cell_rotation_mode:
            self._restore_rotation_locked_cell_state()
            control_points, _colors, _sizes = self._selected_control_points()
            if control_points:
                self._refresh_control_layer_data(np.asarray(control_points, dtype=np.float32))
            return
        if self._drag_update_enabled and self._dragging_control_point is not None:
            return
        data = np.asarray(self.napari_viewer.layers[layer_name].data, dtype=float)
        if data.ndim != 2 or data.shape[1] != 3:
            return
        # A layer data event is not proof of a user geometry edit. Napari can
        # emit it while changing camera or Points interaction state. Only the
        # explicit mouse drag generator may write center or axis lengths.
        control_points, _colors, _sizes = self._selected_control_points()
        canonical = np.asarray(control_points, dtype=np.float32)
        if canonical.shape == data.shape and not np.allclose(
            data,
            canonical,
            rtol=0.0,
            atol=1.0e-6,
        ):
            self._refresh_control_layer_data(canonical)
        self._last_control_data = canonical.astype(float, copy=True)

    def _sync_live_control_drag(self, moved_index: int | None = None, *, finalize: bool = False) -> None:
        if self._syncing_napari or self.napari_viewer is None:
            return
        layer_name = "selected 3D center and XYZ handles"
        if layer_name not in self.napari_viewer.layers:
            if finalize:
                self._stop_control_drag()
            return
        data = np.asarray(self.napari_viewer.layers[layer_name].data, dtype=float)
        if data.ndim != 2 or data.shape[1] != 3:
            return
        if moved_index is None:
            moved_index = self._detect_moved_control_index(data)
        clamped = self._sync_selected_cell_from_control_layer(data, moved_index)
        self._refresh_control_layer_data(clamped)
        data = clamped
        self._last_control_data = data.copy()
        self._refresh_selected_ellipsoid_feedback(
            fast=not finalize,
            ring_segments=DRAG_RING_SEGMENTS if not finalize else SELECTED_RING_SEGMENTS,
            rings_per_axis=DRAG_RINGS_PER_AXIS if not finalize else SELECTED_RINGS_PER_AXIS,
        )
        if finalize:
            self._mark_initializer_dirty()
            self._stop_control_drag()
        else:
            self._mark_initializer_dirty()

    def _napari_cell_selection_changed(self, event=None) -> None:
        if self._syncing_napari or self.napari_viewer is None:
            return
        layer_name = MANUAL_CENTER_LAYER_NAME
        if layer_name not in self.napari_viewer.layers:
            return
        selected_data = getattr(self.napari_viewer.layers[layer_name], "selected_data", set())
        if not selected_data:
            return
        point_index = min(selected_data)
        if point_index >= len(self._center_layer_cell_indices):
            return
        index = self._center_layer_cell_indices[point_index]
        if 0 <= index < len(self.cells) and index != self.selected_index:
            self._select_existing_cell(index)

    def _update_selected_list_item(self) -> None:
        cell = self.selected_cell
        if cell is None or not (0 <= self.selected_index < self.cell_list.count()):
            return
        done = "✓" if cell.finalized else "…"
        pair = f" {cell.pair_role}" if cell.pair_role else ""
        lineage_state = (
            f"{cell.lineage_cell_type} age={cell.lineage_age}"
            if cell.lineage_age > 0 and cell.lineage_cell_type
            else CATEGORY_DISPLAY[cell.category]
        )
        self.cell_list.item(self.selected_index).setText(
            f"{done} {cell.name}{pair}  {lineage_state}  "
            f"x={cell.x:.1f} y={cell.y:.1f} z={cell.z:.1f}  "
            f"a/b/c={cell.a:.1f}/{cell.b:.1f}/{cell.c:.1f}"
        )
        self._style_cell_list_item(self.selected_index, cell)

    def _style_cell_list_item(self, index: int, cell: ManualCell) -> None:
        if not (0 <= index < self.cell_list.count()) or cell.lineage_color_rgb is None:
            return
        red, green, blue = cell.lineage_color_rgb
        color = QtGui.QColor.fromRgbF(float(red), float(green), float(blue), 1.0)
        item = self.cell_list.item(index)
        item.setForeground(QtGui.QBrush(color))
        lineage_detail = (
            f"\nType: {cell.lineage_cell_type}\nCell age: {cell.lineage_age} frame(s)"
            if cell.lineage_age > 0 and cell.lineage_cell_type
            else ""
        )
        item.setToolTip(
            f"Lineage family: {cell.lineage_root_id or cell.name}{lineage_detail}"
        )

    def _schedule_napari_sync(self) -> None:
        if self.napari_viewer is not None:
            self._napari_sync_timer.start(220)

    def _install_napari_key_bindings(self) -> None:
        if self.napari_viewer is None or self._napari_keys_bound:
            return
        # The application-wide event filter already handles W/A/S/D, Q/E, +,
        # -, and Enter even when the embedded napari canvas has focus. Binding
        # the same keys inside napari gives two independent paths for one key
        # press, so we intentionally leave napari's own key map untouched.
        self._napari_keys_bound = True

    def _disable_napari_clipboard_image_shortcut(self) -> None:
        """Keep Ctrl/Command+N reserved for Studio's new-cell command."""
        for widget in (
            # app-model parents its shared menu actions to QApplication, not
            # the window. Searching only the embedded widget misses the real
            # QAction while mock/window-owned actions appear to work.
            QtWidgets.QApplication.instance(),
            self._napari_qt_main_window_widget(),
            self._napari_qt_viewer_widget(),
            self._embedded_napari_widget,
        ):
            if widget is None:
                continue
            try:
                actions = widget.findChildren(QtWidgets.QAction)
            except (AttributeError, RuntimeError):
                continue
            for action in actions:
                try:
                    if action.objectName() == NAPARI_CLIPBOARD_IMAGE_ACTION_ID:
                        action.setShortcuts([])
                except RuntimeError:
                    continue

    def _install_napari_rotation_canvas_filter(self) -> None:
        """Receive rotation drags from the embedded Vispy canvas itself.

        Napari viewer callbacks are useful for model tests, but a visible layer
        can own the real Qt drag before that callback gets to see it.  Rotation
        mode must always receive the user's blank-canvas drag, so the canvas is
        also registered with this widget's event filter.
        """
        if self.napari_viewer is None:
            return
        try:
            qt_viewer = getattr(self.napari_viewer.window, "qt_viewer", None)
            canvas = getattr(getattr(qt_viewer, "canvas", None), "native", None)
            if canvas is None:
                return
            if self._napari_rotation_canvas is canvas:
                return
            if self._napari_rotation_canvas is not None:
                try:
                    self._napari_rotation_canvas.removeEventFilter(self)
                except (RuntimeError, TypeError):
                    pass
            canvas.installEventFilter(self)
            self._napari_rotation_canvas = canvas
            self._napari_rotation_canvas_bound = True
            # The Vispy native view is inserted after the overlay materials.
            # Resync now so every blur sibling moves above the new canvas and
            # remains directly below its Qt text/control host.
            # A dataset switch reuses this same canvas object and takes the
            # early return above, so it cannot rely on this call. It restacks
            # through _resync_native_glass_over_canvas instead.
            self.refresh_native_glass_materials()
            self._schedule_glass_diagnostic_burst("napari-canvas-installed")
        except Exception as exc:
            self._log_napari_error("_install_napari_rotation_canvas_filter", exc)

    @staticmethod
    def _qt_mouse_event_position(event: QtCore.QEvent) -> np.ndarray | None:
        """Return a Qt mouse position in canvas pixels on Qt5 and Qt6."""
        point = None
        for attribute in ("position", "localPos", "pos"):
            value = getattr(event, attribute, None)
            if value is None:
                continue
            try:
                point = value() if callable(value) else value
            except TypeError:
                continue
            if point is not None:
                break
        if point is None:
            return None
        try:
            return np.asarray((float(point.x()), float(point.y())), dtype=float)
        except (AttributeError, TypeError, ValueError):
            return None

    def _handle_rotation_canvas_event(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Consume left drags for a selected ellipsoid while Rotation Mode is on."""
        rotation_canvas = getattr(self, "_napari_rotation_canvas", None)
        if watched is not rotation_canvas or not getattr(self, "_cell_rotation_mode", False):
            return False
        event_type = event.type()
        if event_type == QtCore.QEvent.MouseButtonPress:
            button = getattr(event, "button", lambda: None)()
            if button != QtCore.Qt.LeftButton:
                return False
            position = self._qt_mouse_event_position(event)
            if position is None or not self._begin_selected_cell_rotation_drag(position):
                return False
            event.accept()
            return True
        if event_type == QtCore.QEvent.MouseMove:
            if not self._cell_rotation_drag_active:
                return False
            position = self._qt_mouse_event_position(event)
            if position is None:
                return False
            self._update_selected_cell_rotation_drag(position)
            event.accept()
            return True
        if event_type == QtCore.QEvent.MouseButtonRelease:
            if not self._cell_rotation_drag_active:
                return False
            self._finish_selected_cell_rotation_drag()
            event.accept()
            return True
        return False

    def _install_napari_auto_mouse_gate(self) -> None:
        if self.napari_viewer is None:
            return
        self._install_napari_centered_double_click_zoom()
        if self._napari_auto_mouse_bound:
            return
        try:
            # This viewer callback is intentionally press-only. Continuous
            # drag/release handling belongs to the control Points layer's
            # generator, where it runs after Napari has moved the point.
            self.napari_viewer.mouse_drag_callbacks.insert(0, self._diagnostic_mouse_pick)
            self.napari_viewer.mouse_drag_callbacks.insert(0, self._napari_auto_mouse_gate)
            self.napari_viewer.mouse_drag_callbacks.insert(0, self._on_selected_cell_rotation_drag)
            self._napari_auto_mouse_bound = True
        except Exception as exc:
            self._log_napari_error("_install_napari_auto_mouse_gate", exc)

    def _install_napari_centered_double_click_zoom(self) -> None:
        if self.napari_viewer is None or self._napari_centered_double_click_bound:
            return
        try:
            callbacks = self.napari_viewer.mouse_double_click_callbacks
            for callback in list(callbacks):
                if (
                    getattr(callback, "__module__", "") == "napari.components._viewer_mouse_bindings"
                    and getattr(callback, "__name__", "") == "double_click_to_zoom"
                ):
                    callbacks.remove(callback)
            callbacks.insert(0, self._napari_centered_double_click_zoom)
            self._napari_centered_double_click_bound = True
        except Exception as exc:
            self._log_napari_error("_install_napari_centered_double_click_zoom", exc)

    def _napari_centered_double_click_zoom(self, viewer, event) -> None:
        """Zoom without letting Napari's 4D fallback replace the 3D orbit center."""
        active_layer = getattr(viewer.layers.selection, "active", None)
        if active_layer is not None and getattr(active_layer, "mode", None) != "pan_zoom":
            return
        modifiers = getattr(event, "modifiers", ())
        zoom_factor = 0.5 if "Alt" in modifiers else 2.0
        self._center_napari_camera_on_volume()
        viewer.camera.zoom *= zoom_factor
        self._center_napari_camera_on_volume()
        try:
            event.handled = True
        except Exception:
            pass

    def _napari_auto_mouse_gate(self, viewer, event) -> None:
        if self.napari_viewer is None:
            return
        if self._cell_rotation_mode:
            return
        event_type = getattr(event, "type", None)
        if event_type != "mouse_press":
            return
        self._record_last_world_click(event)
        if self._camera_rotation_forced:
            self._give_camera_mouse_control()
            return
        button = getattr(event, "button", None)
        if not self._is_left_mouse_button(button):
            self._give_camera_mouse_control()
            return
        hit_index = self._control_point_hit_index(event)
        if hit_index is not None:
            self.set_interaction_mode("edit")
            self._select_control_point(hit_index)
            return
        self._stop_control_drag()
        center_index = self._center_point_hit_index(event)
        if center_index is not None:
            self._select_cell_from_center_point(center_index)
            return
        # Clicking empty space returns camera ownership to the volume layer.
        self._give_camera_mouse_control()

    @staticmethod
    def _axis_angle_rotation(axis_xyz: np.ndarray, angle: float) -> np.ndarray:
        axis = np.asarray(axis_xyz, dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-10:
            return np.eye(3, dtype=float)
        x, y, z = axis / norm
        cross = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)
        return np.eye(3, dtype=float) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)

    @staticmethod
    def _rotation_matrix_to_euler(rot: np.ndarray) -> tuple[float, float, float]:
        matrix = np.asarray(rot, dtype=float)
        theta_y = math.asin(float(np.clip(-matrix[2, 0], -1.0, 1.0)))
        if abs(math.cos(theta_y)) > 1e-7:
            theta_x = math.atan2(float(matrix[2, 1]), float(matrix[2, 2]))
            theta_z = math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
        else:
            theta_x = math.atan2(float(-matrix[1, 2]), float(matrix[1, 1]))
            theta_z = 0.0
        return theta_x, theta_y, theta_z

    def _refresh_cell_rotation_drag(self, *, finalize: bool = False) -> None:
        if self.napari_viewer is None or self.volume is None:
            return
        scale = self._layer_scale()
        self._sync_selected_ring_layer(
            scale,
            segments=SELECTED_RING_SEGMENTS if finalize else DRAG_RING_SEGMENTS,
            rings_per_axis=SELECTED_RINGS_PER_AXIS if finalize else DRAG_RINGS_PER_AXIS,
            update_style=finalize,
        )
        self._sync_selected_axis_layer(scale)
        points, _colors, _sizes = self._selected_control_points()
        if points:
            self._refresh_control_layer_data(np.asarray(points, dtype=np.float32))
        if finalize:
            self._cell_to_controls()
            self._update_selected_list_item()
        self._raise_interaction_point_layers()

    def _camera_rotation_axes(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.napari_viewer is None:
            return None
        camera = getattr(self.napari_viewer, "camera", None)
        if camera is None:
            return None
        view_zyx = np.asarray(getattr(camera, "view_direction", (1.0, 0.0, 0.0)), dtype=float)
        up_zyx = np.asarray(getattr(camera, "up_direction", (0.0, -1.0, 0.0)), dtype=float)
        return self._rotation_axes_from_view(view_zyx, up_zyx)

    @staticmethod
    def _rotation_axes_from_view(
        view_zyx: np.ndarray,
        up_zyx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        # A temporal sequence can prepend its time axis to these Napari
        # vectors.  The final three values are always the displayed Z, Y, X
        # directions needed for the selected cell's local 3D rotation.
        view_values = np.asarray(view_zyx, dtype=float).reshape(-1)
        up_values = np.asarray(up_zyx, dtype=float).reshape(-1)
        if view_values.size < 3 or up_values.size < 3:
            return None
        view_xyz = view_values[-3:][::-1]
        up_xyz = up_values[-3:][::-1]
        view_norm = float(np.linalg.norm(view_xyz))
        up_norm = float(np.linalg.norm(up_xyz))
        if view_norm <= 1e-10 or up_norm <= 1e-10:
            return None
        view_xyz /= view_norm
        up_xyz /= up_norm
        right_xyz = np.cross(view_xyz, up_xyz)
        right_norm = float(np.linalg.norm(right_xyz))
        if right_norm <= 1e-10:
            return None
        right_xyz /= right_norm
        up_xyz = np.cross(right_xyz, view_xyz)
        up_norm = float(np.linalg.norm(up_xyz))
        if up_norm <= 1e-10:
            return None
        return right_xyz, up_xyz / up_norm

    def _clear_cell_rotation_drag_state(self) -> None:
        if hasattr(self, "_rotation_drag_refresh_timer"):
            self._rotation_drag_refresh_timer.stop()
        self._rotation_drag_refresh_pending = False
        self._cell_rotation_drag_active = False
        self._cell_rotation_drag_start_pos = None
        self._cell_rotation_drag_start_matrix = None
        self._cell_rotation_drag_right_xyz = None
        self._cell_rotation_drag_up_xyz = None

    def _begin_selected_cell_rotation_drag(
        self,
        start_pos: np.ndarray,
        *,
        view_zyx: np.ndarray | None = None,
        up_zyx: np.ndarray | None = None,
    ) -> bool:
        if not self._cell_rotation_mode or self.selected_cell is None:
            return False
        if view_zyx is None or up_zyx is None:
            axes = self._camera_rotation_axes()
        else:
            axes = self._rotation_axes_from_view(view_zyx, up_zyx)
        if axes is None:
            return False
        right_xyz, up_xyz = axes
        self._push_geometry_undo()
        self._cell_rotation_drag_start_pos = np.asarray(start_pos, dtype=float).reshape(-1)[:2].copy()
        self._cell_rotation_drag_start_matrix = rotation_matrix(self.selected_cell).copy()
        self._cell_rotation_drag_right_xyz = right_xyz
        self._cell_rotation_drag_up_xyz = up_xyz
        self._cell_rotation_drag_active = True
        self._rotation_drag_refresh_pending = False
        self._rotation_drag_refresh_timer.stop()
        self._hide_rotation_mode_feedback()
        return True

    def _queue_rotation_drag_refresh(self) -> None:
        self._rotation_drag_refresh_pending = True
        if not self._rotation_drag_refresh_timer.isActive():
            self._rotation_drag_refresh_timer.start()

    def _flush_rotation_drag_refresh(self) -> None:
        if not self._rotation_drag_refresh_pending or not self._cell_rotation_drag_active:
            return
        self._rotation_drag_refresh_pending = False
        self._refresh_cell_rotation_drag(finalize=False)

    def _update_selected_cell_rotation_drag(self, current_pos: np.ndarray) -> bool:
        if (
            not self._cell_rotation_mode
            or self.selected_cell is None
            or not self._cell_rotation_drag_active
            or self._cell_rotation_drag_start_pos is None
            or self._cell_rotation_drag_start_matrix is None
            or self._cell_rotation_drag_right_xyz is None
            or self._cell_rotation_drag_up_xyz is None
        ):
            return False
        delta = np.asarray(current_pos, dtype=float).reshape(-1)[:2] - self._cell_rotation_drag_start_pos
        horizontal = self._axis_angle_rotation(self._cell_rotation_drag_up_xyz, float(delta[0]) * 0.009)
        vertical = self._axis_angle_rotation(self._cell_rotation_drag_right_xyz, float(delta[1]) * 0.009)
        rotated = horizontal @ vertical @ self._cell_rotation_drag_start_matrix
        self._restore_rotation_locked_cell_state()
        cell = self.selected_cell
        cell.theta_x, cell.theta_y, cell.theta_z = self._rotation_matrix_to_euler(rotated)
        self._queue_rotation_drag_refresh()
        self._mark_initializer_dirty()
        return True

    def _finish_selected_cell_rotation_drag(self) -> None:
        if self._cell_rotation_drag_active:
            self._rotation_drag_refresh_timer.stop()
            self._rotation_drag_refresh_pending = False
            self._refresh_cell_rotation_drag(finalize=True)
            self._mark_initializer_dirty()
        self._clear_cell_rotation_drag_state()

    def _on_selected_cell_rotation_drag(self, viewer, event):
        # The live desktop workspace handles real Qt canvas drags directly.
        # Keep this callback for ViewerModel tests and headless integrations.
        if self._napari_rotation_canvas_bound:
            return
        if (
            not self._cell_rotation_mode
            or getattr(event, "type", None) != "mouse_press"
            or not self._is_left_mouse_button(getattr(event, "button", None))
        ):
            return
        start_pos = np.asarray(getattr(event, "pos", (0.0, 0.0)), dtype=float).reshape(-1)[:2]
        if not self._begin_selected_cell_rotation_drag(
            start_pos,
            view_zyx=np.asarray(getattr(event, "view_direction", (1.0, 0.0, 0.0)), dtype=float),
            up_zyx=np.asarray(getattr(event, "up_direction", (0.0, -1.0, 0.0)), dtype=float),
        ):
            return
        try:
            event.handled = True
        except Exception:
            pass
        yield

        while getattr(event, "type", None) == "mouse_move":
            current_pos = np.asarray(getattr(event, "pos", start_pos), dtype=float).reshape(-1)[:2]
            self._update_selected_cell_rotation_drag(current_pos)
            try:
                event.handled = True
            except Exception:
                pass
            yield

        self._finish_selected_cell_rotation_drag()
        try:
            event.handled = True
        except Exception:
            pass

    def _give_camera_mouse_control(self) -> None:
        """Cancel point selection visuals and make the volume own the next drag."""
        self._stop_control_drag()
        self._clear_napari_point_selection_box()
        # Keep the camera center exactly where the user left it.  In
        # particular, Shift + drag changes this center to pan the 3D view; a
        # later click must not re-anchor it to the volume midpoint.  The custom
        # double-click zoom callback handles Napari's 4D center workaround at
        # the point where that workaround is actually needed.
        # Reapply view mode even when the stored mode already says view.  A
        # layer refresh can change the active layer independently, so checking
        # only _interaction_mode can leave a Points layer active by mistake.
        self.set_interaction_mode("view")

    def _clear_napari_point_selection_box(self) -> None:
        if self.napari_viewer is None:
            return
        for layer_name in (MANUAL_CENTER_LAYER_NAME, "selected 3D center and XYZ handles"):
            if layer_name not in self.napari_viewer.layers:
                continue
            layer = self.napari_viewer.layers[layer_name]
            changed = False
            for attr, value in (
                ("_is_selecting", False),
                ("_drag_start", None),
                ("_drag_box", None),
                ("_drag_normal", None),
                ("_drag_up", None),
            ):
                if hasattr(layer, attr) and getattr(layer, attr) is not value:
                    setattr(layer, attr, value)
                    changed = True
            if changed:
                try:
                    layer._set_highlight(force=True)
                except Exception:
                    pass

    def _refresh_control_layer_data(self, points: np.ndarray) -> None:
        if self.napari_viewer is None:
            return
        layer_name = "selected 3D center and XYZ handles"
        if layer_name not in self.napari_viewer.layers:
            return
        try:
            self._syncing_napari = True
            layer = self.napari_viewer.layers[layer_name]
            current = np.asarray(layer.data)
            updated = np.asarray(points, dtype=np.float32)
            if current.shape != updated.shape or not np.array_equal(current, updated):
                layer.data = updated
            self._syncing_napari = False
        except Exception:
            self._syncing_napari = False

    def _is_left_mouse_button(self, button: object) -> bool:
        if button is None:
            return True
        if isinstance(button, int):
            return button == 1
        button_str = str(button).lower()
        if "left" in button_str:
            return True
        return False

    def _pick_layer_point_index(self, event, layer) -> int | None:
        if layer is None or len(getattr(layer, "data", [])) == 0:
            return None
        try:
            value = layer._get_value_(
                position=event.position,
                view_direction=event.view_direction,
                dims_displayed=event.dims_displayed,
                world=True,
            )
        except Exception:
            value = None
        if value is None:
            return None
        try:
            point_index = int(value)
        except (TypeError, ValueError):
            return None
        return point_index if 0 <= point_index < len(layer.data) else None

    def _center_point_hit_index(self, event) -> int | None:
        if self.napari_viewer is None:
            return None
        if not self._cell_centers_visible():
            return None
        layer_name = MANUAL_CENTER_LAYER_NAME
        if layer_name not in self.napari_viewer.layers:
            return None
        layer = self.napari_viewer.layers[layer_name]
        if len(getattr(layer, "data", [])) == 0:
            return None
        return self._pick_layer_point_index(event, layer)

    def _select_cell_from_center_point(self, point_index: int) -> None:
        if point_index >= len(self._center_layer_cell_indices):
            return
        cell_index = self._center_layer_cell_indices[point_index]
        if not (0 <= cell_index < len(self.cells)):
            return
        self._record_selected_cell_world_click(cell_index)
        self._select_existing_cell(cell_index)
        # Selecting a cell only reveals its controls. Camera ownership remains
        # unchanged so an immediate wheel gesture cannot become a Points edit.
        self.set_interaction_mode("view")

    def _control_point_hit_index(self, event) -> int | None:
        if self.napari_viewer is None or not self._selected_shell_visible():
            return None
        layer_name = "selected 3D center and XYZ handles"
        if layer_name not in self.napari_viewer.layers:
            return None
        layer = self.napari_viewer.layers[layer_name]
        if len(getattr(layer, "data", [])) == 0:
            return None
        hit_index = self._pick_layer_point_index(event, layer)
        if hit_index == 0 and not self._cell_centers_visible():
            return None
        return hit_index

    def _select_control_point(self, point_index: int) -> None:
        if self.napari_viewer is None:
            return
        layer_name = "selected 3D center and XYZ handles"
        if layer_name not in self.napari_viewer.layers:
            return
        try:
            self.napari_viewer.layers[layer_name].selected_data = {int(point_index)}
        except Exception as exc:
            self._log_napari_error("_select_control_point", exc)

    def _rgba_for_cell(self, cell: ManualCell, *, alpha: float) -> tuple[float, float, float, float]:
        if cell.lineage_color_rgb is not None:
            red, green, blue = cell.lineage_color_rgb
            return (float(red), float(green), float(blue), alpha)
        b, g, r = CATEGORY_COLORS_BGR[cell.category]
        return (r / 255.0, g / 255.0, b / 255.0, alpha)

    def _rgba_for_center(
        self,
        cell: ManualCell,
        *,
        alpha: float,
    ) -> tuple[float, float, float, float]:
        if self._center_point_color_hex is None:
            return self._rgba_for_cell(cell, alpha=alpha)
        color = QtGui.QColor(self._center_point_color_hex)
        return (color.redF(), color.greenF(), color.blueF(), alpha)

    def _rgba_for_ellipsoid_shell(
        self,
        cell: ManualCell,
        *,
        alpha: float,
    ) -> tuple[float, float, float, float]:
        if self._ellipsoid_shell_color_hex is None:
            return self._rgba_for_cell(cell, alpha=alpha)
        color = QtGui.QColor(self._ellipsoid_shell_color_hex)
        return (color.redF(), color.greenF(), color.blueF(), alpha)

    def _bgr_for_cell(self, cell: ManualCell) -> tuple[int, int, int]:
        if cell.lineage_color_rgb is not None:
            red, green, blue = cell.lineage_color_rgb
            return (
                int(round(float(blue) * 255.0)),
                int(round(float(green) * 255.0)),
                int(round(float(red) * 255.0)),
            )
        return CATEGORY_COLORS_BGR[cell.category]

    def _output_dataset_short_name(self) -> str:
        """Return the compact dataset name used in saved cell state files."""
        source = self.volume_source_path or self.volume_path
        parts = source.parts if source is not None else ()
        for part in reversed(parts):
            match = re.fullmatch(r"pos[ _-]?(\d+)", part, re.IGNORECASE)
            if match:
                return f"pos{int(match.group(1))}"
        if source is not None:
            parent = source.parent.name
            cleaned = re.sub(r"[^A-Za-z0-9]+", "_", parent).strip("_").lower()
            if cleaned:
                return cleaned[:48]
        return "dataset"

    def _refresh_multi_frame_save_visibility(self) -> None:
        if not hasattr(self, "multi_frame_save_widget"):
            return
        active = self._gallery_result_source is not None
        self.multi_frame_save_widget.setVisible(active)
        self.normal_save_button_row.setVisible(not active)
        if active:
            source = self._gallery_result_source
            assert source is not None
            sources = list(self._gallery_csv_sources) or [source]
            self.multi_frame_save_source_label.setText(f"Sources: {len(sources)} CSV files" if len(sources) > 1 else f"Source: {source.name}")
            self.multi_frame_save_source_label.setToolTip("\n".join(map(str, sources)))
        self._refresh_lineage_repair_ui()
        self._refresh_multi_frame_save_mode_ui()

    def _detect_gallery_lineage_capability(self) -> tuple[bool, str]:
        if not self._gallery_result_cells:
            return False, "No cells are available for lineage repair"
        normalized_fields = {
            _normalized_csv_key(field) for field in self._gallery_result_csv_fieldnames
        }
        explicit_parent_fields = {
            "parentid",
            "parenttrackid",
            "trackparentid",
            "motherid",
            "parentname",
            "predecessor",
            "parent",
        }
        node_frames: dict[str, set[int]] = {}
        children_by_parent: dict[str, set[str]] = {}
        parent_frames: dict[str, set[int]] = {}
        for frame_index, cell in self._gallery_result_cells:
            node_id = cell.source_node_id or cell.name
            if not node_id:
                continue
            node_frames.setdefault(node_id, set()).add(int(frame_index))
            parent_id = cell.source_parent_id
            if parent_id and parent_id != node_id:
                children_by_parent.setdefault(parent_id, set()).add(node_id)
                parent_frames.setdefault(parent_id, set()).add(int(frame_index))
        repeated_tracks = sum(1 for frames in node_frames.values() if len(frames) >= 2)
        recorded_divisions = sum(
            1 for children in children_by_parent.values() if len(children) >= 2
        )
        explicit_parent_data = bool(normalized_fields & explicit_parent_fields) and bool(
            children_by_parent
        )
        if explicit_parent_data and repeated_tracks:
            return True, "Explicit parent fields found, multi frame lineage repair enabled"
        if repeated_tracks and recorded_divisions:
            return True, "Repeated tracks and encoded division branches found"
        if not repeated_tracks:
            return False, "Every frame appears independent, no repeated cell tracks were found"
        return False, "Repeated cells exist but no parent and daughter division structure was found"

    def _refresh_lineage_repair_ui(self) -> None:
        if not hasattr(self, "lineage_repair_status"):
            return
        if self._gallery_lineage_editable:
            if self._lineage_repair_messages:
                text = self._lineage_repair_messages[-1]
            else:
                text = "Lineage ready. Edit geometry here; use synchronized review to repair and reconnect branches."
        else:
            text = f"Lineage repair disabled. {self._gallery_lineage_reason}."
        self.lineage_repair_status.setText(text)
        self.lineage_repair_status.setToolTip(self._gallery_lineage_reason)
        self.lineage_repair_undo_button.setEnabled(bool(self._lineage_repair_undo_stack))

    def _refresh_multi_frame_save_mode_ui(self, _index: int = -1) -> None:
        if not hasattr(self, "multi_frame_save_mode_combo"):
            return
        mode = "overwrite"
        descriptions = {
            "overwrite": (
                "Save all edited frames. Choose a new CSV or overwrite the imported file(s). Ctrl/Command+S also saves."
            ),
        }
        button_text = {
            "overwrite": "Save edited frames…",
        }
        self.multi_frame_save_description.setText(descriptions[mode])
        self.multi_frame_save_button.setText(button_text[mode])
        needs_output_folder = self._gallery_result_source is None
        self.output_dir.setEnabled(needs_output_folder)
        self.choose_output_button.setEnabled(needs_output_folder)

    @staticmethod
    def _gallery_cell_geometry(cell: ManualCell) -> tuple[float, ...]:
        return (
            cell.x,
            cell.y,
            cell.z,
            cell.a,
            cell.b,
            cell.c,
            cell.theta_x,
            cell.theta_y,
            cell.theta_z,
        )

    @staticmethod
    def _gallery_cell_identity(cell: ManualCell) -> tuple[object, ...]:
        return (
            cell.name,
            cell.source_node_id,
            cell.source_parent_id,
            cell.lineage_root_id,
            InitialStateBuilder._lineage_color_text(cell),
            cell.manual_lineage_linked,
        )

    @staticmethod
    def _lineage_color_text(cell: ManualCell) -> str:
        if cell.lineage_color_rgb is None:
            return ""
        return "#" + "".join(f"{max(0, min(255, round(float(v) * 255))):02x}" for v in cell.lineage_color_rgb)

    def _modified_gallery_cells(self) -> list[ManualCell]:
        return [
            cell
            for frame_cells in self._modified_gallery_cells_by_index().values()
            for cell in frame_cells
        ]

    def _modified_gallery_cells_by_index(self) -> dict[int, list[ManualCell]]:
        self._store_sequence_editable_cells()
        modified: dict[int, list[ManualCell]] = {}
        for frame_index, frame_cells in self._sequence_editable_cells_by_index.items():
            for cell in frame_cells:
                if cell.source_csv_row < 0:
                    modified.setdefault(frame_index, []).append(cell)
                    continue
                original = self._gallery_result_original_geometry.get(cell.source_csv_row)
                original_identity = self._gallery_result_original_identity.get(cell.source_csv_row)
                if (
                    original is None
                    or original_identity != self._gallery_cell_identity(cell)
                    or not np.allclose(
                    np.asarray(self._gallery_cell_geometry(cell), dtype=float),
                    np.asarray(original, dtype=float),
                    rtol=0.0,
                    atol=5.0e-7,
                    )
                ):
                    modified.setdefault(frame_index, []).append(cell)
        for source_row in self._gallery_deleted_source_rows:
            frame_index = self._gallery_source_row_frame_index.get(source_row)
            if frame_index is not None:
                modified.setdefault(frame_index, [])
        return modified

    @staticmethod
    def _multi_frame_save_timestamp() -> str:
        return datetime.now().astimezone().strftime("%m%d%Y.%H%M")

    @staticmethod
    def _format_gallery_csv_number(value: float) -> str:
        return f"{float(value):.9g}"

    @staticmethod
    def _atomic_write_csv_rows(
        path: Path,
        fieldnames: list[str],
        rows: list[dict[str, str]],
    ) -> None:
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(
            buffer,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        encoded = buffer.getvalue().encode("utf-8")
        InitialStateBuilder._atomic_write_bytes(path, encoded)

    @staticmethod
    def _atomic_write_bytes(path: Path, encoded: bytes) -> None:
        save_file = QtCore.QSaveFile(str(path))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not save_file.open(QtCore.QIODevice.WriteOnly):
                raise OSError(save_file.errorString())
            if save_file.write(encoded) != len(encoded):
                raise OSError(save_file.errorString())
            if not save_file.commit():
                raise OSError(save_file.errorString())
        except (OSError, RuntimeError):
            try:
                save_file.cancelWriting()
            except (AttributeError, RuntimeError):
                pass
            raise

    def _read_current_gallery_source(self) -> tuple[list[str], list[dict[str, str]]]:
        if len(self._gallery_csv_sources) > 1:
            fields, rows = [], []
            for path, (expected_fields, expected_rows) in self._gallery_csv_sources.items():
                with path.open(newline="", encoding="utf-8-sig") as handle:
                    reader = csv.DictReader(handle)
                    current_fields, current_rows = list(reader.fieldnames or ()), list(reader)
                if current_fields != expected_fields or current_rows != expected_rows:
                    raise ValueError(f"Source CSV changed outside Studio: {path}. Reload it before saving.")
                fields = list(dict.fromkeys(fields + current_fields))
                rows.extend(current_rows)
            return fields, rows
        source = self._gallery_result_source
        if source is None or not source.is_file():
            raise FileNotFoundError("The imported multi frame CSV is no longer available.")
        with source.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or ())
            rows = [dict(row) for row in reader]
        if not fieldnames:
            raise ValueError("The imported multi frame CSV has no header row.")
        return fieldnames, rows

    def _resolve_gallery_source_row_index(
        self,
        cell: ManualCell,
        rows: list[dict[str, str]],
    ) -> int:
        source_row = int(cell.source_csv_row)
        if not (0 <= source_row < len(self._gallery_result_csv_rows)):
            raise ValueError(f"Cell {cell.name} has no source CSV row reference.")
        original = self._gallery_result_csv_rows[source_row]

        def identity(row: dict[str, str]) -> tuple[str, str, str]:
            node_id = _csv_alias_value(
                row,
                ("node_id", "nodeId", "cell_id", "cellId", "track_id", "trackId", "id"),
            )
            return (
                str(row.get("file", "")).strip(),
                str(row.get("name", "")).strip(),
                node_id,
            )

        expected = identity(original)
        if source_row < len(rows) and identity(rows[source_row]) == expected:
            return source_row
        candidates = [index for index, row in enumerate(rows) if identity(row) == expected]
        if len(candidates) != 1:
            raise ValueError(
                f"Cannot safely find source row for {cell.name}. Source CSV order or identity changed."
            )
        return candidates[0]

    def _updated_gallery_source_row(
        self,
        cell: ManualCell,
        row: dict[str, str],
        fieldnames: list[str],
    ) -> dict[str, str]:
        updated = dict(row)
        field_by_key = {_normalized_csv_key(field): field for field in fieldnames}

        def set_value(aliases: tuple[str, ...], value: float | str) -> None:
            text = self._format_gallery_csv_number(value) if isinstance(value, (int, float)) else str(value)
            for alias in aliases:
                field = field_by_key.get(_normalized_csv_key(alias))
                if field is not None:
                    updated[field] = text

        z_scale = _csv_row_z_scale(row, self.z_display_scale())
        physical_output = _normalized_csv_key("minorRadius") in field_by_key
        review_output = "displayz" in field_by_key or "displaycradius" in field_by_key
        frame_file = next(
            (
                path.name
                for index, path in enumerate(self.volume_paths)
                if _frame_number_from_path(path, index) == int(cell.frame)
            ),
            "",
        )
        if frame_file:
            set_value(CSV_COLUMN_ALIASES["file"], frame_file)
        set_value(CSV_COLUMN_ALIASES["frame"], cell.frame)
        set_value(CSV_COLUMN_ALIASES["name"], cell.name)
        set_value(
            ("node_id", "nodeId", "cell_id", "cellId", "track_id", "trackId", "id"),
            cell.source_node_id or cell.name,
        )
        set_value(
            (
                "parent_id",
                "parentId",
                "parent_track_id",
                "parentTrackId",
                "track_parent_id",
                "trackParentId",
                "mother_id",
                "motherId",
                "parent_name",
                "parentName",
                "predecessor",
                "parent",
            ),
            cell.source_parent_id,
        )
        set_value(
            (
                "lineage_root",
                "lineageRoot",
                "lineage_id",
                "lineageId",
                "lineage",
                "root_id",
                "rootId",
                "founder_id",
                "founderId",
                "family_id",
                "familyId",
                "root_track_id", "rootTrackId", "founder", "family",
            ),
            cell.lineage_root_id,
        )
        set_value(CSV_COLUMN_ALIASES["x"], cell.x)
        set_value(CSV_COLUMN_ALIASES["y"], cell.y)
        set_value(CSV_COLUMN_ALIASES["z"], cell.z * z_scale if physical_output or review_output else cell.z)
        set_value(CSV_COLUMN_ALIASES["z_raw"], cell.z)
        set_value(CSV_COLUMN_ALIASES["z_scaled"], cell.z * z_scale)
        set_value(("majorRadius",), cell.a)
        set_value(("minorRadius",), cell.c * z_scale)
        set_value(("aRadius",), cell.a)
        set_value(("bRadius", "middleRadius"), cell.b)
        set_value(("cRadius",), cell.c * z_scale if "displaycradius" in field_by_key else cell.c)
        set_value(("displayCRadius",), cell.c)
        set_value(("theta_x", "thetaX"), cell.theta_x)
        set_value(("theta_y", "thetaY"), cell.theta_y)
        set_value(("theta_z", "thetaZ"), cell.theta_z)
        return self._updated_gallery_lineage_fields(cell, updated, fieldnames)

    def _updated_gallery_lineage_fields(
        self,
        cell: ManualCell,
        row: dict[str, str],
        fieldnames: list[str],
    ) -> dict[str, str]:
        updated = dict(row)
        field_by_key = {_normalized_csv_key(field): field for field in fieldnames}
        cell_type_field = field_by_key.get("celltype")
        cell_age_field = field_by_key.get("cellage")
        if cell_type_field is not None:
            updated[cell_type_field] = cell.lineage_cell_type
        if cell_age_field is not None:
            updated[cell_age_field] = str(max(1, int(cell.lineage_age)))
        if self._manual_lineage_mode:
            values = {
                **{alias: cell.name for alias in CSV_COLUMN_ALIASES["name"]},
                **{alias: cell.source_node_id or cell.name for alias in ("node_id", "nodeId", "cell_id", "cellId", "track_id", "trackId", "id")},
                **{alias: cell.source_parent_id for alias in ("parent_id", "parentId", "parent_track_id", "parentTrackId", "track_parent_id", "trackParentId", "mother_id", "motherId", "parent_name", "parentName", "predecessor", "parent")},
                **{alias: cell.lineage_root_id for alias in ("lineage_root", "lineageRoot", "lineage_id", "lineageId", "lineage", "root_id", "rootId", "root_track_id", "rootTrackId", "founder_id", "founderId", "founder", "family_id", "familyId", "family")},
                "manualLineageLinked": "1" if cell.manual_lineage_linked else "0",
                "lineageColor": self._lineage_color_text(cell),
            }
            normalized_values = {_normalized_csv_key(alias): value for alias, value in values.items()}
            for key in fieldnames:
                if _normalized_csv_key(key) in normalized_values:
                    updated[key] = normalized_values[_normalized_csv_key(key)]
            if "file" in fieldnames:
                index = self._gallery_source_row_frame_index.get(cell.source_csv_row)
                if index is not None and 0 <= index < len(self.volume_paths):
                    updated["file"] = self.volume_paths[index].name
        return updated

    def _manual_lineage_fieldnames(self, fieldnames: list[str]) -> list[str]:
        return list(dict.fromkeys(self._ensure_gallery_lineage_fieldnames(fieldnames) + [
            "file", "name", "nodeId", "parentId", "lineageRoot", "lineageColor", "manualLineageLinked",
        ]))

    @staticmethod
    def _ensure_gallery_lineage_fieldnames(fieldnames: list[str]) -> list[str]:
        result = list(fieldnames)
        normalized = {_normalized_csv_key(field) for field in result}
        if "celltype" not in normalized:
            result.append("cellType")
        if "cellage" not in normalized:
            result.append("cellAge")
        return result

    def _validate_gallery_lineage_before_save(self) -> None:
        if not (self._manual_lineage_mode or self._gallery_lineage_editable):
            return
        from .manual_lineage import validate_lineage
        self._store_sequence_editable_cells()
        validate_lineage(self._sequence_editable_cells_by_index)
        nodes = {c.source_node_id or c.name for cells in self._sequence_editable_cells_by_index.values() for c in cells}
        original_nodes = {identity[1] or identity[0] for identity in self._gallery_result_original_identity.values()}
        for cells in self._sequence_editable_cells_by_index.values():
            for cell in cells:
                if cell.source_parent_id in original_nodes and cell.source_parent_id not in nodes:
                    raise ValueError(f"Track {cell.name!r} still refers to removed mother {cell.source_parent_id!r}. Reconnect or detach its branch before saving. No files were written.")
        # Rows without a matching TIFF are retained on export, but cannot be
        # left with stale descendant names after a partial-sequence repair.
        unmatched = set(self._gallery_row_sources) - set(self._gallery_source_row_frame_index)
        if unmatched:
            current = {c.source_csv_row: c for cells in self._sequence_editable_cells_by_index.values() for c in cells if c.source_csv_row >= 0}
            changed_nodes = set()
            for row, identity in self._gallery_result_original_identity.items():
                cell = current.get(row)
                if cell is None or (cell.source_node_id or cell.name, cell.source_parent_id) != (identity[1] or identity[0], identity[2]):
                    changed_nodes.add(identity[1] or identity[0])
            if changed_nodes:
                metadata = lineage_metadata_for_csv_rows(self._gallery_result_csv_rows)
                parents = {node: parent for node, parent, _, _ in metadata if parent}
                for row in unmatched:
                    node = metadata[row][0]
                    seen = set()
                    while node and node not in seen:
                        if node in changed_nodes:
                            raise ValueError("This repair also affects CSV rows whose TIFF frames are not loaded. Open the full TIFF sequence before saving so every later descendant can be updated. No files were written.")
                        seen.add(node)
                        node = parents.get(node, "")

    def _overwrite_gallery_sources(self, modified: list[ManualCell]) -> tuple[int, int, int, Path | None]:
        """Route edits by source provenance, validating all files before writing.

        Global row IDs are internal only. Independent files may both have row
        zero or the same cell name; neither is permission to overwrite another
        source. Failed multi-file writes restore the exact original bytes.
        """
        if self._gallery_source_restore_conflict:
            raise ValueError("A source CSV changed since this recovery draft was created. Source overwrite is blocked to protect its rows.")
        self._validate_gallery_lineage_before_save()
        changes = {cell.source_csv_row: cell for cell in modified if cell.source_csv_row >= 0}
        deleted = set(self._gallery_deleted_source_rows)
        existing = {cell.source_csv_row: cell for cells in self._sequence_editable_cells_by_index.values()
                    for cell in cells if cell.source_csv_row >= 0}
        additions: dict[Path, list[ManualCell]] = {}
        for cell in modified:
            if cell.source_csv_row >= 0:
                continue
            reference = self._gallery_row_sources.get(cell.source_template_csv_row)
            if reference is None:
                destinations = {self._gallery_row_sources[row][0]
                    for row, index in self._gallery_source_row_frame_index.items()
                    if row in self._gallery_row_sources and _frame_number_from_path(self.volume_paths[index], index) == cell.frame}
                if not destinations and len(self._gallery_csv_sources) == 1:
                    destinations = set(self._gallery_csv_sources)
                if len(destinations) != 1:
                    raise ValueError(f"Cannot choose a source CSV for new cell {cell.name}; create it in a frame with one imported source.")
                destination = next(iter(destinations))
            else:
                destination = reference[0]
            additions.setdefault(destination, []).append(cell)
        if self._gallery_lineage_editable:
            self._assign_gallery_lineage_ages()
        plans = {}
        originals = {}
        for path, (fields, rows) in self._gallery_csv_sources.items():
            originals[path] = path.read_bytes()
            reader = csv.DictReader(io.StringIO(originals[path].decode("utf-8-sig"), newline=""))
            current_fields, current_rows = list(reader.fieldnames or ()), list(reader)
            if current_fields != fields or current_rows != rows:
                raise ValueError(f"Source CSV changed outside Studio: {path}. No files were saved.")
            output_fields = self._ensure_gallery_lineage_fieldnames(fields) if self._gallery_lineage_editable else list(fields)
            if self._manual_lineage_mode:
                output_fields = self._manual_lineage_fieldnames(output_fields)
            local_to_global = {local: global_id for global_id, (owner, local) in self._gallery_row_sources.items() if owner == path}
            records = []
            for local, row in enumerate(rows):
                global_id = local_to_global[local]
                if global_id in deleted:
                    continue
                cell = existing.get(global_id)
                updated = self._updated_gallery_source_row(changes[global_id], row, output_fields) if global_id in changes else dict(row)
                if self._gallery_lineage_editable and cell is not None:
                    updated = self._updated_gallery_lineage_fields(cell, updated, output_fields)
                records.append((updated, cell))
            for cell in additions.get(path, []):
                template = self._gallery_row_sources.get(cell.source_template_csv_row)
                base = dict(rows[template[1]]) if template and template[0] == path else {field: "" for field in output_fields}
                if "isTrash" in base:
                    base["isTrash"] = "0"
                records.append((self._updated_gallery_source_row(cell, base, output_fields), cell))
            plans[path] = (output_fields, records)
        committed = []
        try:
            for path, (fields, records) in plans.items():
                rows = [row for row, _cell in records]
                if (fields, rows) != self._gallery_csv_sources[path]:
                    self._atomic_write_csv_rows(path, fields, rows)
                    committed.append(path)
        except Exception as exc:
            rollback_errors = []
            for path in reversed(committed):
                try:
                    self._atomic_write_bytes(path, originals[path])
                except Exception as rollback_exc:
                    rollback_errors.append(f"{path}: {rollback_exc}")
            if rollback_errors:
                raise OSError("Save failed; could not restore these sources: " + "; ".join(rollback_errors)) from exc
            raise
        self._gallery_result_csv_rows = []
        self._gallery_result_csv_fieldnames = []
        self._gallery_row_sources = {}
        self._gallery_result_original_geometry = {}
        self._gallery_result_original_identity = {}
        self._gallery_source_row_frame_index = {}
        frame_by_cell = {id(cell): index for index, cells in self._sequence_editable_cells_by_index.items() for cell in cells}
        for path, (fields, records) in plans.items():
            self._gallery_csv_sources[path] = (fields, [dict(row) for row, _cell in records])
            self._gallery_result_csv_fieldnames = list(dict.fromkeys(self._gallery_result_csv_fieldnames + fields))
            for local, (row, cell) in enumerate(records):
                global_id = len(self._gallery_result_csv_rows)
                self._gallery_result_csv_rows.append(dict(row))
                self._gallery_row_sources[global_id] = (path, local)
                if cell is not None:
                    cell.source_csv_row = cell.source_template_csv_row = global_id
                    self._gallery_result_original_geometry[global_id] = self._gallery_cell_geometry(cell)
                    self._gallery_result_original_identity[global_id] = self._gallery_cell_identity(cell)
                    self._gallery_source_row_frame_index[global_id] = frame_by_cell[id(cell)]
        self._gallery_result_cells = [(index, cell) for index, cells in self._sequence_editable_cells_by_index.items() for cell in cells]
        self._gallery_deleted_source_rows.clear()
        self._lineage_repair_undo_stack.clear()
        self._lineage_columns_need_save = False
        self._refresh_lineage_repair_ui()
        return len(changes), sum(map(len, additions.values())), len(deleted), None

    def _overwrite_multi_frame_source(
        self,
        modified: list[ManualCell],
    ) -> tuple[int, int, int, Path | None]:
        source = self._gallery_result_source
        if source is None:
            raise ValueError("No multi frame CSV is loaded.")
        deleted_rows = set(self._gallery_deleted_source_rows)
        if not modified and not deleted_rows and not self._lineage_columns_need_save:
            return 0, 0, 0, None
        if self._gallery_csv_sources:
            return self._overwrite_gallery_sources(modified)
        fieldnames, rows = self._read_current_gallery_source()
        if self._gallery_lineage_editable:
            fieldnames = self._ensure_gallery_lineage_fieldnames(fieldnames)
            self._assign_gallery_lineage_ages()
        updated_indices: dict[int, ManualCell] = {}
        cells_by_source_index: dict[int, ManualCell] = {}
        new_after_template: dict[int, list[ManualCell]] = {}
        new_without_template: list[ManualCell] = []
        for frame_cells in self._sequence_editable_cells_by_index.values():
            for cell in frame_cells:
                if cell.source_csv_row >= 0:
                    cells_by_source_index[int(cell.source_csv_row)] = cell
        for cell in modified:
            if cell.source_csv_row < 0:
                template_row = int(cell.source_template_csv_row)
                if 0 <= template_row < len(rows):
                    new_after_template.setdefault(template_row, []).append(cell)
                else:
                    new_without_template.append(cell)
                continue
            row_index = self._resolve_gallery_source_row_index(cell, rows)
            if row_index in updated_indices:
                raise ValueError(f"More than one editable cell points to CSV row {row_index + 2}.")
            updated_indices[row_index] = cell
        output_rows: list[dict[str, str]] = []
        for source_index, source_row in enumerate(rows):
            if source_index not in deleted_rows:
                cell = updated_indices.get(source_index)
                output_row = (
                    self._updated_gallery_source_row(cell, source_row, fieldnames)
                    if cell is not None
                    else dict(source_row)
                )
                if self._gallery_lineage_editable:
                    lineage_cell = cell or cells_by_source_index.get(source_index)
                    if lineage_cell is not None:
                        output_row = self._updated_gallery_lineage_fields(
                            lineage_cell,
                            output_row,
                            fieldnames,
                        )
                output_rows.append(output_row)
            for new_cell in new_after_template.get(source_index, []):
                base = dict(source_row)
                if "isTrash" in base:
                    base["isTrash"] = "0"
                output_rows.append(self._updated_gallery_source_row(new_cell, base, fieldnames))
        for new_cell in new_without_template:
            base = {field: "" for field in fieldnames}
            if "isTrash" in base:
                base["isTrash"] = "0"
            output_rows.append(self._updated_gallery_source_row(new_cell, base, fieldnames))
        self._atomic_write_csv_rows(source, fieldnames, output_rows)
        self._gallery_result_csv_fieldnames = fieldnames
        self._gallery_result_csv_rows = [dict(row) for row in output_rows]

        def row_identity(row: dict[str, str]) -> tuple[str, str, str]:
            return (
                str(row.get("file", "")).strip(),
                str(row.get("name", "")).strip(),
                _csv_alias_value(
                    row,
                    ("node_id", "nodeId", "cell_id", "cellId", "track_id", "trackId", "id"),
                ),
            )

        available_rows: dict[tuple[str, str, str], list[int]] = {}
        for row_index, row in enumerate(output_rows):
            available_rows.setdefault(row_identity(row), []).append(row_index)
        self._gallery_result_original_geometry = {}
        self._gallery_result_original_identity = {}
        self._gallery_source_row_frame_index = {}
        rebuilt_flat: list[tuple[int, ManualCell]] = []
        for frame_index, frame_cells in self._sequence_editable_cells_by_index.items():
            frame_file = self.volume_paths[frame_index].name
            for cell in frame_cells:
                key = (frame_file, cell.name, cell.source_node_id if any(
                    _normalized_csv_key(field) in {
                        "nodeid", "cellid", "trackid", "id"
                    }
                    for field in fieldnames
                ) else "")
                candidates = available_rows.get(key, [])
                if not candidates:
                    raise ValueError(f"Cannot map saved CSV row back to cell {cell.name}.")
                cell.source_csv_row = candidates.pop(0)
                cell.source_template_csv_row = cell.source_csv_row
                self._gallery_result_original_geometry[cell.source_csv_row] = self._gallery_cell_geometry(cell)
                self._gallery_result_original_identity[cell.source_csv_row] = self._gallery_cell_identity(cell)
                self._gallery_source_row_frame_index[cell.source_csv_row] = frame_index
                rebuilt_flat.append((frame_index, cell))
        self._gallery_result_cells = rebuilt_flat
        self._gallery_deleted_source_rows.clear()
        self._lineage_repair_undo_stack.clear()
        self._lineage_columns_need_save = False
        self._refresh_lineage_repair_ui()
        added_count = sum(len(cells) for cells in new_after_template.values()) + len(new_without_template)
        return len(updated_indices), added_count, len(deleted_rows), None

    def _single_frame_gallery_rows(
        self,
        frame_index: int,
        frame_cells: list[ManualCell],
        fieldnames: list[str],
        source_rows: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        current_file = (
            self.volume_paths[frame_index].name
            if 0 <= frame_index < len(self.volume_paths)
            else f"t{frame_index:03d}.tif"
        )
        for cell in frame_cells:
            if cell.source_csv_row >= 0:
                row_index = self._resolve_gallery_source_row_index(cell, source_rows)
                base = source_rows[row_index]
            elif 0 <= cell.source_template_csv_row < len(source_rows):
                base = dict(source_rows[cell.source_template_csv_row])
                base["file"] = current_file
                base["name"] = cell.name
                if "isTrash" in base:
                    base["isTrash"] = "0"
            else:
                base = {field: "" for field in fieldnames}
                base["file"] = current_file
                base["name"] = cell.name
                if "isTrash" in base:
                    base["isTrash"] = "0"
            rows.append(self._updated_gallery_source_row(cell, base, fieldnames))
        return rows

    def _save_gallery_frames(
        self,
        frame_indices: list[int],
        timestamp: str,
    ) -> list[Path]:
        fieldnames, source_rows = self._read_current_gallery_source()
        if self._gallery_lineage_editable:
            fieldnames = self._ensure_gallery_lineage_fieldnames(fieldnames)
            self._assign_gallery_lineage_ages()
        output_dir = Path(self.output_dir.text()).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs: list[Path] = []
        for frame_index in sorted(set(frame_indices)):
            frame_cells = self._sequence_editable_cells_by_index.get(frame_index, [])
            rows = self._single_frame_gallery_rows(
                frame_index,
                frame_cells,
                fieldnames,
                source_rows,
            )
            frame = (
                _frame_number_from_path(self.volume_paths[frame_index], frame_index)
                if 0 <= frame_index < len(self.volume_paths)
                else frame_index
            )
            divisions = self._gallery_result_divisions_by_index.get(frame_index, 0)
            output = output_dir / (
                f"{frame}_{len(rows)}cells_{divisions}div_{timestamp}.csv"
            )
            self._atomic_write_csv_rows(output, fieldnames, rows)
            outputs.append(output)
        return outputs

    def _merged_lineage_rows(self) -> tuple[list[str], list[dict[str, str]]]:
        """Merge source-local schemas without changing any source file.

        Explicit raw geometry prevents a physical/review header from changing
        the interpretation of another source's coordinates after the union.
        Unmatched rows and unknown columns remain available in the new file.
        """
        if self._gallery_source_restore_conflict:
            raise ValueError("A source changed since recovery. Reload it before merging.")
        self._store_sequence_editable_cells()
        self._validate_gallery_lineage_before_save()
        self._assign_gallery_lineage_ages()
        fields: list[str] = []
        for source, (expected_fields, expected_rows) in self._gallery_csv_sources.items():
            with source.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                if list(reader.fieldnames or ()) != expected_fields or list(reader) != expected_rows:
                    raise ValueError(f"Source CSV changed outside Studio: {source}. No files were saved.")
            fields = list(dict.fromkeys(fields + expected_fields))
        if not fields:
            raise ValueError("Import GT CSV files first.")
        fields = self._manual_lineage_fieldnames(fields)
        fields = list(dict.fromkeys(fields + ["x", "y", "z", "aRadius", "bRadius", "cRadius", "displayZ", "displayCRadius", "theta_x", "theta_y", "theta_z", "annotationGeometrySchema"]))
        by_row = {cell.source_csv_row: (i, cell) for i, cells in self._sequence_editable_cells_by_index.items() for cell in cells if cell.source_csv_row >= 0}

        def canonical_row(index: int, cell: ManualCell, base: dict[str, str], local_fields: list[str]) -> dict[str, str]:
            # Never pass the combined geometry schema to this legacy writer.
            row = self._updated_gallery_source_row(cell, base, self._manual_lineage_fieldnames(local_fields))
            scale = _csv_row_z_scale(base, self.z_display_scale())
            values = {"x": cell.x, "y": cell.y, "z": cell.z * scale,
                      "aRadius": cell.a, "bRadius": cell.b, "cRadius": cell.c * scale,
                      "displayZ": cell.z, "displayCRadius": cell.c,
                      "theta_x": cell.theta_x, "theta_y": cell.theta_y, "theta_z": cell.theta_z}
            row.update({key: self._format_gallery_csv_number(value) for key, value in values.items()})
            row["file"] = self.volume_paths[index].name
            row["name"] = cell.name
            row["annotationGeometrySchema"] = json.dumps(fields, ensure_ascii=False)
            return self._updated_gallery_lineage_fields(cell, row, fields)

        output = []
        for global_id, (source, local) in self._gallery_row_sources.items():
            if global_id in self._gallery_deleted_source_rows:
                continue
            local_fields, source_rows = self._gallery_csv_sources[source]
            base = source_rows[local]
            match = by_row.get(global_id)
            if match is None:
                preserved = dict(base)
                if not preserved.get("annotationGeometrySchema"):
                    preserved["annotationGeometrySchema"] = json.dumps(local_fields, ensure_ascii=False)
                output.append((len(self.volume_paths), preserved))
            else:
                index, cell = match
                output.append((index, canonical_row(index, cell, base, local_fields)))
        for index, cells in self._sequence_editable_cells_by_index.items():
            for cell in cells:
                if cell.source_csv_row >= 0:
                    continue
                template = self._gallery_row_sources.get(cell.source_template_csv_row)
                if template:
                    local_fields, source_rows = self._gallery_csv_sources[template[0]]
                    base = dict(source_rows[template[1]])
                else:
                    local_fields, base = [], {}
                if "isTrash" in base:
                    base["isTrash"] = "0"
                output.append((index, canonical_row(index, cell, base, local_fields)))
        return fields, [row for _index, row in sorted(output, key=lambda item: item[0])]

    def export_merged_lineage_csv(self, target: Path, *, adopt: bool = True) -> Path:
        target = Path(target).expanduser().resolve(strict=False)
        if target in self._gallery_csv_sources:
            raise ValueError("Choose a new file for the merged CSV; original sources are preserved.")
        fields, rows = self._merged_lineage_rows()
        self._atomic_write_csv_rows(target, fields, rows)
        if adopt:
            current = self.current_volume_index
            self.load_gallery_result_cells_csv(target, allow_empty=True)
            self._set_annotation_source_path(target, persist=True)
            self.set_sequence_index(current)
            self._mark_initializer_saved(clear_recovery_draft=True)
            if self._synced_review_window is not None:
                self._synced_review_window.refresh_cells()
        return target

    def save_synced_review_csv(self) -> None:
        if not self._gallery_csv_sources:
            QtWidgets.QMessageBox.information(self, "Import GT first", "Import one or more GT CSV files before saving lineage.")
            return
        loaded_frames = [cell.frame for cells in self._sequence_editable_cells_by_index.values() for cell in cells]
        if not loaded_frames:
            # The final deletion still needs saving, even though no cells remain.
            loaded_frames = [_frame_number_from_path(self.volume_paths[index], index)
                             for index in set(self._gallery_source_row_frame_index.values())]
            if not loaded_frames:
                QtWidgets.QMessageBox.information(self, "No GT cells", "There are no GT cells to save.")
                return
        match = re.search(r"pos\d+", str(self.volume_source_path or self.volume_path or ""), re.IGNORECASE)
        dataset = match.group().lower() if match else "dataset"
        source = next(iter(self._gallery_csv_sources))
        default = source.with_name(source.stem + "_corrected.csv") if len(self._gallery_csv_sources) == 1 else source.parent / f"f{min(loaded_frames)}~{max(loaded_frames)}_{dataset}.csv"
        stem, suffix = default.stem, 2
        while default.exists():
            default = default.with_name(f"{stem}_{suffix}.csv")
            suffix += 1
        answer = QtWidgets.QMessageBox.question(
            self._synced_review_window or self, "Save multi-frame lineage",
            f"Save all frame edits and lineage to a NEW CSV?\nSuggested name: {default.name}\n\nYes: save a new file (merge multiple sources), keeping originals unchanged.\nNo: overwrite the imported file(s).\nCancel: keep editing without saving.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Yes,
        )
        if answer == QtWidgets.QMessageBox.Cancel:
            return
        if answer == QtWidgets.QMessageBox.No:
            self.save_multi_frame_gt(_confirmed=True)
            return
        location = QtWidgets.QMessageBox.question(
            self._synced_review_window or self, "New CSV location",
            f"Use the default folder and filename?\n{default}\n\nYes: use this path.\nNo: choose a folder and filename yourself.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Yes,
        )
        if location == QtWidgets.QMessageBox.Cancel:
            return
        selected = str(default) if location == QtWidgets.QMessageBox.Yes else choose_save_file(self._synced_review_window or self, "Save merged lineage CSV", "merged_lineage", default, "CSV files (*.csv)")
        if not selected:
            return
        try:
            target = Path(selected)
            if target.suffix.lower() != ".csv":
                target = target.with_suffix(".csv")
                if target.exists() and QtWidgets.QMessageBox.warning(
                    self._synced_review_window or self, "Replace existing CSV?",
                    f"The CSV filename resolves to an existing file:\n{target}\n\nReplace it?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel,
                ) != QtWidgets.QMessageBox.Yes:
                    return
            self.export_merged_lineage_csv(target)
        except (OSError, ValueError, RuntimeError) as exc:
            QtWidgets.QMessageBox.critical(self._synced_review_window or self, "Lineage save failed", str(exc))
            return
        QtWidgets.QMessageBox.information(self._synced_review_window or self, "Lineage saved", f"Saved {target}\nOriginal CSV files were not changed.")

    def save_multi_frame_gt(self, *, _confirmed: bool = False) -> None:
        if self._gallery_result_source is not None and not _confirmed:
            self.save_synced_review_csv()
            return
        if self._gallery_result_source is None:
            QtWidgets.QMessageBox.information(self, "No multi frame CSV", "Import cells.csv first.")
            return
        self._store_sequence_editable_cells()
        modified_by_index = self._modified_gallery_cells_by_index()
        modified = [cell for cells in modified_by_index.values() for cell in cells]
        deleted_count = len(self._gallery_deleted_source_rows)
        structural_count = len(modified) + deleted_count
        writes_lineage_columns = self._gallery_lineage_editable and self._lineage_columns_need_save
        if (structural_count or writes_lineage_columns) and not _confirmed:
            lineage_note = (
                "\nThe derived cellType and cellAge columns will also be written for every lineage row."
                if writes_lineage_columns
                else ""
            )
            answer = QtWidgets.QMessageBox.warning(
                self,
                "Overwrite multi frame CSV",
                (
                    f"This will write {len(modified)} changed or new cell row(s), remove "
                    f"{deleted_count} row(s), across "
                    f"{len(modified_by_index)} frame(s) inside:\n"
                    + "\n".join(map(str, self._gallery_csv_sources or [self._gallery_result_source])) + "\n\n"
                    "Each changed row is written to its own source CSV. Untouched geometry rows remain unchanged."
                    f"{lineage_note}\nContinue?"
                ),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.Cancel,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return
        try:
            overwritten, added, deleted, _full_copy = self._overwrite_multi_frame_source(
                modified
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._log_napari_error("save_multi_frame_gt", traceback.format_exc())
            QtWidgets.QMessageBox.critical(self._synced_review_window or self, "Multi frame save failed", str(exc))
            return

        self._mark_initializer_saved(clear_recovery_draft=True)
        result_lines: list[str] = []
        result_lines.append(
            f"Updated {overwritten} row(s), added {added} row(s), and removed "
            f"{deleted} row(s) in source CSV."
            if overwritten or added or deleted
            else (
                "Saved derived cellType and cellAge for the complete lineage CSV."
                if writes_lineage_columns
                else "Source CSV already matched the editable cells, no row needed updating."
            )
        )
        QtWidgets.QMessageBox.information(self._synced_review_window or self, "Multi frame GT saved", "\n\n".join(result_lines))
        self._append_auto_log("Multi frame GT save completed. " + " ".join(result_lines))

    def save_csv(self) -> None:
        if self._gallery_result_source is not None:
            self.save_multi_frame_gt()
            return
        if not self.cells:
            QtWidgets.QMessageBox.information(self, "No cells", "No manual cells to save.")
            return
        output_dir = Path(self.output_dir.text()).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        frame = self.frame_spin.value()
        z_scale = self.z_display_scale()
        division_count = len(
            {
                cell.pair_id
                for cell in self.cells
                if cell.category == "split" and cell.pair_id
            }
        )
        timestamp = self._multi_frame_save_timestamp()
        initial_output = output_dir / (
            f"{frame}_{len(self.cells)}cells_{division_count}div_{timestamp}.csv"
        )
        fieldnames = [
            "file",
            "name",
            "cellType",
            "z",
            "y",
            "x",
            "aRadius",
            "bRadius",
            "cRadius",
            "displayZ",
            "displayCRadius",
            "pairId",
            "pairRole",
            "manualCategory",
            "isTrash",
            "theta_x",
            "theta_y",
            "theta_z",
            "voxel_size_x",
            "voxel_size_y",
            "voxel_size_z",
            "finalized",
            "notes",
        ]
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader()
        for cell in self.cells:
            writer.writerow(
                {
                    "file": f"t{frame:03d}.tif",
                    "name": cell.name,
                    "cellType": cell.cell_type,
                    "z": f"{cell.z * z_scale:.6f}",
                    "y": f"{cell.y:.6f}",
                    "x": f"{cell.x:.6f}",
                    "aRadius": f"{cell.a:.6f}",
                    "bRadius": f"{cell.b:.6f}",
                    "cRadius": f"{cell.c * z_scale:.6f}",
                    "displayZ": f"{cell.z:.6f}",
                    "displayCRadius": f"{cell.c:.6f}",
                    "pairId": cell.pair_id,
                    "pairRole": cell.pair_role,
                    "manualCategory": CATEGORY_LABELS[cell.category],
                    "isTrash": "0",
                    "theta_x": f"{cell.theta_x:.6f}",
                    "theta_y": f"{cell.theta_y:.6f}",
                    "theta_z": f"{cell.theta_z:.6f}",
                    "voxel_size_x": f"{self.voxel_x.value():.6f}",
                    "voxel_size_y": f"{self.voxel_y.value():.6f}",
                    "voxel_size_z": f"{self.voxel_z.value():.6f}",
                    "finalized": "1" if cell.finalized else "0",
                    "notes": cell.notes,
                }
            )
        encoded = buffer.getvalue().encode("utf-8")
        save_file = QtCore.QSaveFile(str(initial_output))
        try:
            if not save_file.open(QtCore.QIODevice.WriteOnly):
                raise OSError(save_file.errorString())
            if save_file.write(encoded) != len(encoded):
                raise OSError(save_file.errorString())
            if not save_file.commit():
                raise OSError(save_file.errorString())
        except (OSError, RuntimeError):
            try:
                save_file.cancelWriting()
            except (AttributeError, RuntimeError):
                pass
            raise
        self._mark_initializer_saved(clear_recovery_draft=True)
        message = (
            f"Saved one complete Initial CSV:\n{initial_output}\n\n"
            "It contains C++ ready Z values and radii together with the raw 3D display values, "
            "voxel calibration, rotations, pair information, completion state, and notes.\n\n"
            "The current 3D workspace remains open so you can continue reviewing or save another frame."
        )
        QtWidgets.QMessageBox.information(self, "Saved", message)
        self._append_auto_log(f"Saved Initial CSV without clearing the current 3D workspace: {initial_output}")

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        cell = self.selected_cell
        if cell is None:
            super().keyPressEvent(event)
            return
        step = 5.0 if event.modifiers() & QtCore.Qt.ShiftModifier else 1.0
        key = event.key()
        if key == QtCore.Qt.Key_R:
            if not event.isAutoRepeat():
                self.toggle_cell_rotation_mode()
            return
        if self._cell_rotation_mode:
            self._restore_rotation_locked_cell_state()
            self._cell_to_controls()
            return
        if key == QtCore.Qt.Key_A:
            self.nudge_selected(dx=-step)
            return
        elif key == QtCore.Qt.Key_D:
            self.nudge_selected(dx=step)
            return
        elif key == QtCore.Qt.Key_W:
            self.nudge_selected(dy=-step)
            return
        elif key == QtCore.Qt.Key_S:
            self.nudge_selected(dy=step)
            return
        elif key == QtCore.Qt.Key_Q:
            self.nudge_selected(dz=-step)
            return
        elif key == QtCore.Qt.Key_E:
            self.nudge_selected(dz=step)
            return
        elif key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.finish_selected()
            return
        elif key in (QtCore.Qt.Key_Plus, QtCore.Qt.Key_Equal):
            self.scale_selected(step)
            return
        elif key in (QtCore.Qt.Key_Minus, QtCore.Qt.Key_Underscore):
            self.scale_selected(-step)
            return
        elif key in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
            self.delete_selected()
            return
        else:
            super().keyPressEvent(event)
            return
