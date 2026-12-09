"""Resolve one acquisition's physical voxel spacing for Monitor setup and launch."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from ..datasets.voxel_calibration import (calibration_source, check_measured_ratio, historical_worm_display_spacing,
                                          parse_voxel_ratio, read_tiff_voxel_size_metadata, resolve_tiff_voxel_size,
                                          spacing_agrees)
from .tiff_sequence_inputs import frame_number


def _seed_spacing(path, start_frame, image_spacing, image_source):
    spacing = source = None
    found = False
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for number, row in enumerate(csv.DictReader(stream), 2):
            if frame_number(row.get('file') or '') != start_frame:
                continue
            if str(row.get('isTrash', '')).strip().casefold() in {'true', 'yes', '1'}:
                continue
            found = True
            origin = (row.get('voxelCalibrationSource') or '').strip().casefold()
            if origin in {'estimated', 'preset'}:
                raise ValueError(f'Start CSV frame {start_frame} has {origin} voxel spacing. '
                                 'Confirm the acquisition dimensions in Cell Initializer and save the CSV again.')
            if origin and origin not in {'manual', 'metadata', 'profile', 'legacy_csv', 'relative'}:
                raise ValueError(f'Unknown Start CSV voxel calibration source in row {number}: {origin}')
            values = [(row.get('voxel_size_' + axis) or '').strip() for axis in 'xyz']
            if origin == 'relative':
                try:
                    ratio = tuple(float(v) for v in (row.get('voxelDisplayRatioXYZ') or '').split(':'))
                    if len(ratio) != 3 or any(not math.isfinite(v) or v <= 0 for v in ratio) or any(values):
                        raise ValueError
                except ValueError:
                    raise ValueError(f'Start CSV row {number} has invalid relative calibration.') from None
                if image_spacing is not None:
                    check_measured_ratio(dict(zip('xyz', image_spacing)), ratio, start_frame)
                    values, origin = image_spacing, image_source
                else:
                    values = tuple(v / ratio[0] for v in ratio)
            if not any(values) and not origin:
                continue
            try:
                current = tuple(float(value) for value in values)
                if any(not math.isfinite(v) or v <= 0 for v in current):
                    raise ValueError
            except ValueError:
                raise ValueError(f'Start CSV row {number} needs three positive, finite voxel sizes X, Y and Z.') from None
            if source and (source == 'relative') != (origin == 'relative'):
                raise ValueError(f'Start CSV frame {start_frame} mixes relative and physical calibration. '
                                 'Confirm one calibration for this frame in Cell Initializer.')
            if spacing and not all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) for a, b in zip(spacing, current)):
                raise ValueError(f'Start CSV has conflicting voxel sizes within frame {start_frame}: {spacing} and {current}.')
            spacing = current
            # Studio can preserve legacy rows alongside reviewed annotations.
            if origin == 'manual' or source in {None, 'legacy_csv'}:
                source = origin or 'legacy_csv'
    if not found:
        raise ValueError(f'Start CSV has no active cells at frame {start_frame}.')
    return spacing, source


def run_voxel_calibration(tiff_path, start_frame, csv_path=None, ratio_input=None):
    """Return XYZ micrometres plus provenance, or the explicit preset fallback."""
    values, mode = resolve_tiff_voxel_size(Path(tiff_path))
    image_source = calibration_source(values, mode)
    image_spacing = tuple(values[axis][0] for axis in 'xyz') if image_source != 'estimated' else None
    # A directory-name profile alone cannot turn a user-confirmed ratio into measured micrometres.
    measured = values if image_source == 'metadata' else read_tiff_voxel_size_metadata(Path(tiff_path))
    absolute = tuple(measured[axis][0] for axis in 'xyz') if len(measured) == 3 else None
    seed, source = _seed_spacing(csv_path, start_frame, absolute, 'metadata') if csv_path else (None, None)
    ratio = parse_voxel_ratio(ratio_input) if ratio_input else None
    if ratio:
        check_measured_ratio({axis: item[0] for axis, item in measured.items()}, ratio, start_frame)
        if seed is not None:
            try:
                check_measured_ratio(dict(zip('xyz', seed)), ratio, start_frame)
            except ValueError as exc:
                raise ValueError(f'The entered voxel ratio disagrees with the Start CSV at frame {start_frame}.') from exc
    if seed:
        if absolute is None and historical_worm_display_spacing(tiff_path, seed, source):
            raise ValueError('The Start CSV contains the historical 1:1:7 display scale without confirmed '
                             'physical dimensions. Enter the ratio or confirm the measured voxel sizes '
                             'in Cell Initializer and save the Start CSV.')
        # A manual measurement can replace a folder-name profile. Physical
        # TIFF and microscope XML measurements still need to agree with it.
        measured_axes = measured if image_source == 'estimated' or source == 'manual' else values
        if source == 'relative':
            check_measured_ratio({axis: item[0] for axis, item in measured.items()}, seed, start_frame)
            measured_axes = {}
        for axis, value in zip('xyz', seed):
            if axis not in measured_axes:
                continue
            actual, note = measured_axes[axis]
            if not spacing_agrees(value, actual, source):
                raise ValueError(f'Voxel {axis.upper()} differs at frame {start_frame}: '
                                 f'Start CSV {value:g} µm, TIFF acquisition {actual:g} µm ({note}). '
                                 'Check the acquisition and save the corrected Start CSV in Cell Initializer.')
        # Old CSVs can round compatible values (e.g. 0.1625 to 0.163).
        # Tracking uses the original measurement wherever it is available.
        spacing = seed
        if source != 'relative':
            spacing = tuple(measured.get(axis, (value,))[0] for axis, value in zip('xyz', seed))
            if absolute is not None and (source != 'manual' or spacing != seed):
                source = 'metadata'
    elif ratio and absolute is None:
        spacing, source = ratio, 'relative'
    elif image_spacing:
        spacing, source = image_spacing, image_source
    elif csv_path:
        raise ValueError('Start CSV and TIFF have no confirmed physical voxel spacing. '
                         'Enter the acquisition ratio or confirm voxel sizes in Cell Initializer and save the Start CSV.')
    elif ratio_input is not None:
        raise ValueError('TIFF voxel spacing is incomplete. Enter the acquisition ratio in Manual voxel ratio '
                         '(X:Y:Z), then click Run.')
    else:
        return dict(voxel_calibration_source='preset')
    if source == 'relative':
        return dict(voxel_ratio_xyz=list(spacing), voxel_calibration_source=source)
    return dict(voxel_spacing_xyz=list(spacing), voxel_calibration_source=source)
