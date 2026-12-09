"""Resolve microscopy acquisition spacing in micrometres, indexed by physical X/Y/Z."""
from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

DEFAULT_UNCALIBRATED_VOXEL_SIZE = (1.0, 1.0, 7.0)


def historical_worm_display_spacing(path, spacing, source):
    """Identify old sevenfold worm display values saved as physical spacing."""
    if spacing != DEFAULT_UNCALIBRATED_VOXEL_SIZE:
        return False
    if source == "profile":
        # This was the only Studio acquisition profile with these values.
        return True
    name = str(path).casefold()
    return source in {"legacy_csv", "estimated"} and ("fluo-n3dh-ce" in name or "c.elegans" in name)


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
    # Legacy worm annotations used a sevenfold Z display transform. It is
    # not a measurement of voxel dimensions and cannot supply micrometres.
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

    normalized = str(unit or "").strip().casefold().replace("μ", "µ")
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
        "cm": 10000.0,
        "inch": 25400.0,
        "m": 1_000_000.0,
        "meter": 1_000_000.0,
        "metre": 1_000_000.0,
    }
    return factors.get(normalized)


def _value_in_micrometres(value: object, unit: object | None) -> float | None:
    number = _positive_float(value)
    factor = _micrometres_per_unit(unit)
    return _positive_float(number * factor) if number is not None and factor is not None else None


def _tiff_resolution_micrometres(tif: object, imagej_unit=None) -> dict[str, tuple[float, str]]:
    """Read standard TIFF XY and verified CTC Z resolution tags."""

    try:
        page = tif.pages[0]
        tags = page.tags
        raw_unit = tags["ResolutionUnit"].value if "ResolutionUnit" in tags else None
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
            # ImageJ stores pixel width/height as their reciprocals and the
            # physical unit in its description when the TIFF unit is NONE.
            micrometres_per_resolution_unit = _micrometres_per_unit(imagej_unit)
            if micrometres_per_resolution_unit is None:
                return {}
        values: dict[str, tuple[float, str]] = {}
        for axis, tag_name in (("x", "XResolution"), ("y", "YResolution")):
            tag = tags.get(tag_name)
            pixels_per_unit = _positive_float(tag.value) if tag else None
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


def _nearby_xml_voxel_size(path: Path) -> dict[str, tuple[float, str]] | None:
    """Read nearby acquisition XML. None means competing calibrations were found."""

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
    if not calibrations:
        return {}
    if len(calibrations) > 1:
        return None
    (xy_value, z_value), sources = next(iter(calibrations.items()))
    source_name = sorted(sources)[0].name
    return {
        "x": (xy_value, f"x={xy_value:.4g} from dataset XML {source_name}"),
        "y": (xy_value, f"y={xy_value:.4g} from dataset XML {source_name}"),
        "z": (z_value, f"z={z_value:.4g} from dataset XML {source_name}"),
    }


def read_tiff_header_voxel_size(tif) -> dict[str, tuple[float, str]]:
    """Read physical axes from an open TIFF without decoding a pixel array."""
    metadata_values = {}
    imagej = tif.imagej_metadata or {}
    if imagej.get("spacing") is not None:
        value = _value_in_micrometres(imagej["spacing"], imagej.get("unit"))
        if value is not None:
            metadata_values["z"] = (value, f"z={value:.4g} from ImageJ spacing")

    ome = tif.ome_metadata
    if ome:
        # The volume reader opens the first series. A later Image
        # must never donate a missing axis or a different unit.
        pixels = ET.fromstring(ome).find("./{*}Image/{*}Pixels")
        if pixels is not None:
            for axis in ("x", "y", "z"):
                key = "PhysicalSize" + axis.upper()
                value = _value_in_micrometres(pixels.get(key), pixels.get(key + "Unit", "µm"))
                if value is not None:
                    metadata_values[axis] = (value, f"{axis}={value:.4g} from OME")

    for axis, value in _tiff_resolution_micrometres(tif, imagej.get("unit")).items():
        metadata_values.setdefault(axis, value)
    return metadata_values


def _complete_from_xml(header, sidecar):
    """Return measured axes and whether inconsistent XML must be excluded."""
    if sidecar is None or any(not spacing_agrees(header[axis][0], sidecar[axis][0], 'metadata')
                               for axis in header.keys() & sidecar.keys()):
        return header, True
    return {**sidecar, **header}, False


def _read_tiff_calibration(path: Path):
    try:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            metadata_values = read_tiff_header_voxel_size(tif)
    except Exception:
        return {}, False
    if len(metadata_values) < 3:
        return _complete_from_xml(metadata_values, _nearby_xml_voxel_size(path))
    return metadata_values, False


def read_tiff_voxel_size_metadata(path: Path) -> dict[str, tuple[float, str]]:
    """Read measured axes from compatible acquisition sources."""
    return _read_tiff_calibration(path)[0]


def spacing_agrees(actual, expected, source):
    # Historical exports sometimes represented 0.1625 um as 0.163. New Studio
    # CSV files write six decimal places; compare those at the saved precision.
    return math.isclose(actual, expected, rel_tol=0.005 if source in {'legacy_csv', 'profile'} else 1e-5,
                        abs_tol=5.1e-7)


def check_measured_ratio(measured, ratio, frame):
    """Compare available axes as a shape ratio without assigning a length unit to it."""
    if len(measured) < 2:
        return
    ref = next(iter(measured))
    for axis, value in measured.items():
        actual = value / measured[ref]
        expected = ratio['xyz'.index(axis)] / ratio['xyz'.index(ref)]
        if not math.isclose(actual, expected, rel_tol=1e-5):
            raise ValueError(f'Frame {frame} measured {axis.upper()}/{ref.upper()} ratio {actual:g} '
                             f'disagrees with the selected ratio {expected:g}. Check the TIFF and starting calibration.')


class FrameVoxelCalibration:
    """Check one fixed run spacing against measured axes during its input snapshot."""
    def __init__(self, spacing_xyz, source):
        self.spacing = tuple(spacing_xyz)
        self.source = source
        self.seen = {}
        self.xml_by_folder = {}

    def check(self, tif, path, frame):
        try:
            measured = read_tiff_header_voxel_size(tif)
        except (ValueError, ET.ParseError) as exc:
            raise ValueError(f'Invalid calibration metadata in frame {frame} ({path.name}): {exc}') from exc
        if len(measured) < 3:
            if path.parent not in self.xml_by_folder:
                self.xml_by_folder[path.parent] = _nearby_xml_voxel_size(path)
            measured, conflict = _complete_from_xml(measured, self.xml_by_folder[path.parent])
            if conflict and self.source in {'profile', 'preset'}:
                raise ValueError(f'Frame {frame} ({path.name}) has conflicting acquisition XML. '
                                 'Confirm the acquisition voxel sizes or ratio before running.')
        for axis, (actual, note) in measured.items():
            previous = self.seen.get(axis)
            if previous and not spacing_agrees(actual, previous[0], 'metadata'):
                raise ValueError(f'Frame {frame} ({path.name}) has voxel {axis.upper()} {actual:g} µm, '
                                 f'but frame {previous[1]} recorded {previous[0]:g} µm. '
                                 'Run a sequence with consistent physical sampling.')
            self.seen[axis] = previous or (actual, frame)
            if self.source in {'relative', 'preset'}:
                continue
            expected = self.spacing['xyz'.index(axis)]
            if not spacing_agrees(actual, expected, self.source):
                raise ValueError(f'Frame {frame} ({path.name}) has voxel {axis.upper()} {actual:g} µm '
                                 f'({note}). The selected {self.source} calibration uses {expected:g} µm. '
                                 'Check the TIFF sequence and starting calibration.')
        if self.source in {'relative', 'preset'}:
            check_measured_ratio({axis: item[0] for axis, item in self.seen.items()}, self.spacing, frame)


def resolve_tiff_voxel_size(
    path: Path,
    *,
    manual_override: tuple[float, float, float] | None = None,
) -> tuple[dict[str, tuple[float, str]], str]:
    """Resolve one complete XYZ voxel triplet without inheriting old auto values."""

    metadata_values, xml_conflict = _read_tiff_calibration(path)
    selected_values = dict(metadata_values)
    fallback = dataset_voxel_size_fallback(path)
    if fallback is not None and len(metadata_values) < 3 and not xml_conflict:
        fallback_values, fallback_label = fallback
        profile = dict(zip("xyz", fallback_values))
        # A resampled TIFF can still be inside the original dataset folder.
        # Use the named profile only to complete a compatible acquisition.
        if all(spacing_agrees(value, profile[axis], 'profile')
               for axis, (value, _) in metadata_values.items()):
            for axis, value in profile.items():
                selected_values.setdefault(axis, (value, f"{axis}={value:.4g} from {fallback_label}"))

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
        axis: (value, f"{axis}={value:.4g} from uncalibrated display default")
        for axis, value in zip(("x", "y", "z"), DEFAULT_UNCALIBRATED_VOXEL_SIZE)
    }, "automatic default"


def calibration_source(values: dict[str, tuple[float, str]], mode: str) -> str:
    """Stable acquisition provenance written to voxelCalibrationSource in CSV."""
    if mode == "manual":
        return "manual"
    if mode != "automatic":
        return "estimated"
    return "profile" if any("fallback" in note for _, note in values.values()) else "metadata"


def parse_voxel_ratio(text: str) -> tuple[float, float, float]:
    """A single value means Z relative to equal X and Y."""
    parts = text.strip().split(":")
    if len(parts) == 1:
        parts = ["1", "1", parts[0]]
    message = "Enter a positive Z ratio such as 4, or X:Y:Z such as 1:1:4."
    if len(parts) != 3:
        raise ValueError(message)
    try:
        x, y, z = map(float, parts)
    except ValueError:
        raise ValueError(message) from None
    if not all(math.isfinite(v) and v > 0 for v in (x, y, z)):
        raise ValueError(message)
    if max(x, y, z) / min(x, y, z) > 1e6:
        raise ValueError("The largest and smallest display axes may differ by at most 1,000,000 times.")
    return (1., y / x, z / x)
