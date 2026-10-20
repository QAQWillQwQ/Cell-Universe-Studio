"""Read Mach-O deployment targets without spawning tools or changing binaries.

A bundle's Info.plist must not promise an older macOS than its actual native
runtime requires. This checks deployment metadata, not GPU behavior, SDK feature
availability, signatures, CPU instruction extensions or clean-machine support.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import platform
import struct
from typing import BinaryIO

THIN = {b"\xce\xfa\xed\xfe": ("<", 28), b"\xfe\xed\xfa\xce": (">", 28),
        b"\xcf\xfa\xed\xfe": ("<", 32), b"\xfe\xed\xfa\xcf": (">", 32)}
FAT = {b"\xca\xfe\xba\xbe": (">", 20), b"\xbe\xba\xfe\xca": ("<", 20),
       b"\xca\xfe\xba\xbf": (">", 32), b"\xbf\xba\xfe\xca": ("<", 32)}
CPUS = {7: "i386", 12: "arm", 0x01000007: "x86_64", 0x0100000C: "arm64"}
LC_BUILD_VERSION, LC_VERSION_MIN_MACOSX = 0x32, 0x24
OTHER_MIN_PLATFORMS = {0x25, 0x2F, 0x30}


def _read(stream: BinaryIO, size: int, boundary: int) -> bytes:
    if size < 0 or stream.tell() + size > boundary:
        raise ValueError("Truncated Mach-O structure")
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated Mach-O structure")
    return data


def _version(number: int) -> tuple[int, int, int]:
    result = (number >> 16, (number >> 8) & 255, number & 255)
    if result[0] == 0:
        raise ValueError("Missing or invalid macOS deployment version")
    return result


def _format(version: tuple[int, int, int]) -> str:
    return ".".join(map(str, version if version[2] else version[:2]))


def _thin(stream: BinaryIO, offset: int, size: int, expected_cpu: int | None = None) -> dict:
    boundary = offset + size
    stream.seek(offset)
    magic = _read(stream, 4, boundary)
    if magic not in THIN:
        raise ValueError("Universal slice is not a thin Mach-O file")
    endian, header_size = THIN[magic]
    fields = struct.unpack(endian + "I" * (header_size // 4 - 1), _read(stream, header_size - 4, boundary))
    cpu, subtype, filetype, ncmds, sizeofcmds = fields[:5]
    if cpu not in CPUS:
        raise ValueError(f"Unsupported Mach-O CPU 0x{cpu:x}")
    if expected_cpu is not None and cpu != expected_cpu:
        raise ValueError("Universal architecture table disagrees with slice CPU")
    if sizeofcmds > 64 * 1024 * 1024 or ncmds > sizeofcmds // 8:
        raise ValueError("Invalid Mach-O load command count or size")
    commands_end = stream.tell() + sizeofcmds
    if commands_end > boundary:
        raise ValueError("Truncated Mach-O load commands")
    versions = []
    for _ in range(ncmds):
        position = stream.tell()
        command, command_size = struct.unpack(endian + "II", _read(stream, 8, commands_end))
        if command_size < 8 or command_size % 4 or position + command_size > commands_end:
            raise ValueError("Invalid Mach-O load command size")
        command_end = position + command_size
        if command == LC_BUILD_VERSION:
            target, minos, sdk, ntools = struct.unpack(endian + "IIII", _read(stream, 16, command_end))
            if target != 1:
                raise ValueError(f"Mach-O is not a macOS runtime (platform {target})")
            if ntools > (command_size - 24) // 8:
                raise ValueError("Truncated LC_BUILD_VERSION tool table")
            versions.append(_version(minos))
        elif command == LC_VERSION_MIN_MACOSX:
            minos, sdk = struct.unpack(endian + "II", _read(stream, 8, command_end))
            versions.append(_version(minos))
        elif command in OTHER_MIN_PLATFORMS:
            raise ValueError("Mach-O deployment command targets a non-macOS platform")
        stream.seek(command_end)
    if stream.tell() != commands_end:
        raise ValueError("Mach-O command sizes do not match sizeofcmds")
    if not versions:
        raise ValueError("Mach-O has no macOS deployment target")
    return {"architecture": CPUS[cpu], "cpu": cpu, "subtype": subtype, "filetype": filetype,
            "minimum_macos": _format(max(versions)), "deployment_commands": len(versions)}


def inspect_macho(path: Path) -> list[dict] | None:
    """Return deployment metadata per slice, or None for a non-Mach-O file.

    A recognized but malformed Mach-O raises ValueError. Reads only its headers
    and load commands, so large ML libraries are not loaded wholesale into RAM.
    """
    path = Path(path)
    with path.open("rb") as stream:
        size = path.stat().st_size
        magic = stream.read(4)
        if magic in THIN:
            return [_thin(stream, 0, size)]
        if magic not in FAT:
            return None
        endian, stride = FAT[magic]
        count = struct.unpack(endian + "I", _read(stream, 4, size))[0]
        if not 1 <= count <= 64:
            raise ValueError("Invalid universal Mach-O slice count")
        table_end = 8 + count * stride
        if table_end > size:
            raise ValueError("Truncated universal Mach-O architecture table")
        slices, identities = [], set()
        for _ in range(count):
            data = _read(stream, stride, table_end)
            if stride == 20:
                cpu, subtype, offset, length, align = struct.unpack(endian + "IIIII", data)
            else:
                cpu, subtype, offset, length, align, reserved = struct.unpack(endian + "IIQQII", data)
                if reserved:
                    raise ValueError("Invalid universal Mach-O reserved field")
            if (cpu, subtype) in identities:
                raise ValueError("Duplicate universal Mach-O architecture")
            identities.add((cpu, subtype))
            if align > 63 or offset < table_end or length < 28 or offset + length > size or offset % (1 << align):
                raise ValueError("Invalid universal Mach-O slice bounds or alignment")
            if any(offset < other_offset + other_length and other_offset < offset + length
                   for _, other_offset, other_length in slices):
                raise ValueError("Overlapping universal Mach-O slices")
            slices.append((cpu, offset, length))
        return [_thin(stream, offset, length, expected_cpu=cpu) for cpu, offset, length in slices]


def _version_key(value: str) -> tuple[int, int, int]:
    parts = tuple(map(int, value.split(".")))
    return parts + (0,) * (3 - len(parts))


def audit_bundle(bundle: Path, machine: str | None = None) -> dict:
    """Summarize all contained Mach-O files and the current target's minimum OS.

    Symlinks inside the bundle are deduplicated. External files, malformed Mach-O
    metadata and files without a target architecture slice are reported as
    errors. Callers must refuse release when errors is nonempty. This function
    never patches load commands or claims that an older OS was actually tested.
    """
    root = Path(bundle).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected an application bundle directory")
    requested = machine or platform.machine()
    architecture = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}.get(requested.lower())
    if architecture is None:
        raise ValueError(f"Unsupported target architecture: {requested}")
    seen, records, errors = set(), defaultdict(list), []
    checked = 0
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        try:
            if not path.is_file() and not path.is_symlink():
                continue
            actual = path.resolve(strict=True)
            if not actual.is_relative_to(root):
                raise ValueError("Bundled file points outside the application")
            if not actual.is_file():
                continue
            if actual in seen:
                continue
            seen.add(actual)
            slices = inspect_macho(actual)
            if slices is None:
                continue
            checked += 1
            if architecture not in {item["architecture"] for item in slices}:
                errors.append(f"{relative}: no {architecture} slice")
            for item in slices:
                records[item["architecture"]].append((relative, item["minimum_macos"]))
        except (OSError, ValueError) as exc:
            errors.append(f"{relative}: {exc}")
    architectures = {}
    for name, entries in sorted(records.items()):
        maximum = max((version for _, version in entries), key=_version_key)
        architectures[name] = {"files": len({path for path, _ in entries}), "slices": len(entries),
                               "minimum_macos": maximum,
                               "limiting_paths": sorted({path for path, version in entries if _version_key(version) == _version_key(maximum)})}
    selected = architectures.get(architecture)
    if selected is None:
        errors.append(f"No Mach-O runtime for target {architecture}")
    return {"machine": architecture, "minimum_system_version": selected["minimum_macos"] if selected else None,
            "checked_native_files": checked, "architectures": architectures,
            "limiting_paths": selected["limiting_paths"] if selected else [], "errors": errors,
            "scope": "Mach-O deployment metadata only; no older OS, GUI, GPU or Store compatibility claim"}
