"""Bind acquisition spacing to one frozen workflow and its exported annotations."""
from pathlib import Path
import math

import yaml


def csv_geometry_metric(row):
    """XYZ spacings used as a metric, either in micrometers or in relative pixel units."""
    if row.get('voxelCalibrationSource') in ('relative', 'preset'):
        metric = [float(v) for v in (row.get('voxelDisplayRatioXYZ') or '').split(':')]
    else:
        metric = [float(row['voxel_size_' + axis]) for axis in 'xyz']
    if len(metric) != 3 or not all(math.isfinite(v) and v > 0 for v in metric):
        raise ValueError('Invalid saved XYZ voxel spacing or display ratio')
    return metric


def acquisition_metric(config):
    """Return XYZ weights for the native metric, in provided absolute or relative units."""
    values = config.get('voxel_spacing_xyz')
    ratio = config.get('voxel_ratio_xyz')
    if ratio is not None:
        if values is not None or config.get('voxel_calibration_source') != 'relative':
            raise ValueError('Choose either a relative XYZ ratio or physical spacing in micrometers.')
        values = ratio
    if values is None:
        if config.get('voxel_calibration_source') == 'relative':
            raise ValueError('Relative calibration requires the XYZ ratio.')
        return None
    if (not isinstance(values, (tuple, list)) or len(values) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values)):
        raise ValueError('Voxel spacing or ratio must contain three finite positive numbers in XYZ order.')
    return tuple(float(v) for v in values)


def calibrated_prefix(fields, rows, config):
    """Bind the copied seed to the run without reinterpreting its saved ellipsoid axes."""
    spacing = acquisition_metric(config)
    axes = ['voxel_size_' + axis for axis in 'xyz']
    for row in rows:
        origin = row.get('voxelCalibrationSource') or 'legacy_csv'
        if all(row.get(key) for key in axes) or origin in ('relative', 'preset'):
            saved = csv_geometry_metric(row)
            if not row.get('annotationZScale'):
                row['annotationZScale'] = str(saved[2] / (.5 * (saved[0] + saved[1])))
        for key, expected in zip(axes, spacing):
            previous = row.get(key)
            if previous:
                tolerance = .005 if origin == 'legacy_csv' else 1e-5
                if not math.isclose(float(previous), expected, rel_tol=tolerance, abs_tol=5.1e-7):
                    raise ValueError(f"{row.get('file')}: saved {key}={previous} differs from "
                                     f"acquisition {expected}. Check the starting annotations.")
            row[key] = str(expected)
        if row.get('voxelDisplayRatioXYZ'):
            row['voxelDisplayRatioXYZ'] = ''
        row['voxelCalibrationSource'] = config['voxel_calibration_source']
    return list(dict.fromkeys([*fields, *axes, 'voxelCalibrationSource', 'annotationZScale'])), rows


def freeze_acquisition_profile(profile, native_path, frozen, spacing, sha):
    """Generate derived profiles in the snapshot, leaving both pinned originals intact."""
    generated = {}
    destination = Path(frozen) / 'config/experimental/acquisition'
    destination.mkdir(parents=True, exist_ok=False)

    def store(filename, doc, source):
        target = destination / filename
        with target.open('x') as stream:
            yaml.safe_dump(doc, stream, sort_keys=False)
        relative = target.relative_to(frozen).as_posix()
        generated[relative] = dict(sha256=sha(target), source_uri=source)
        return 'celluniverse://' + relative

    xy = .5 * (spacing[0] + spacing[1])
    relative = [value / xy for value in spacing]
    doc = yaml.safe_load(profile.read_text())
    section = doc['hayes_demo']
    section['spacing_xyz'] = relative
    binding = section['source_config']
    # Native seed distances and unfitted bodies use simulation.z_scaling.
    # Final fits can use an independent output scale. Align both so a mix of
    # successfully fitted and fallback rows has one unambiguous geometry.
    # The tracker stays on the original acquisition grid.
    pitch = min(spacing)
    native_factors = [value / pitch for value in spacing]
    native = yaml.safe_load(native_path.read_text())
    physical_keys = {'physicalZScale', 'fineTopologyZScale', 'finalImageShapeOutputVoxelZScale',
                     'finalMutualEllipsoidDuplicateOutputVoxelZScale',
                     'adaptiveAcquisitionBoundaryFinalImageShapeOutputVoxelZScale',
                     'adaptiveAcquisitionBoundaryFinalMutualDuplicateOutputVoxelZScale'}

    def apply(value):
        if isinstance(value, dict):
            simulation = value.get('simulation')
            options = value.get('cell_lumen')
            if isinstance(simulation, dict) and isinstance(options, dict):
                # Absolute crop coordinates were authored in the native
                # preset's original pixel grid. Keep the same source slices
                # and lateral ROI when changing the detector's unit.
                old_z = max(1., float(simulation.get('z_scaling', 1.)))
                z_conversion = native_factors[2] / old_z
                for axis, factor in zip(('X', 'Y', 'ZScaled'), (*native_factors[:2], z_conversion)):
                    for bound in ('minOutputCenter', 'maxOutputCenter'):
                        key = bound + axis
                        if options.get(key, -1) >= 0:
                            options[key] *= factor
                if 'zCenterOffsetScaled' in options:
                    options['zCenterOffsetScaled'] *= z_conversion
            for key, child in value.items():
                if key == 'simulation' and isinstance(child, dict):
                    child['z_scaling'] = native_factors[2]
                elif key == 'legacyDatasetPathInferenceDisabled':
                    value[key] = True
                elif key in physical_keys and isinstance(child, (float, int)) and child > 0:
                    value[key] = native_factors[2]
                else:
                    apply(child)
        elif isinstance(value, list):
            for child in value:
                apply(child)

    apply(native)
    native['acquisition_detector'] = dict(delegate=section['binary'], factors_xyz=native_factors)
    adapter = Path(frozen) / 'scripts/acquisition_native_detector.py'
    section['binary'] = dict(path='celluniverse://scripts/acquisition_native_detector.py', sha256=sha(adapter))
    native_uri = store('native.yaml', native, binding['path'])
    section['source_config'] = dict(binding, path=native_uri, sha256=sha(destination / 'native.yaml'))
    profile_uri = store('baseline.yaml', doc, 'celluniverse://' + profile.relative_to(frozen).as_posix())
    return profile_uri, generated
