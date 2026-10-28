"""Build-time checks for the self-contained loading animation (stdlib only).

Never run this full ZIP/PNG scan from frame painting or TIFF navigation. The
runtime uses the already verified archive and its small shared decoded cache.
"""
from __future__ import annotations

from .._locations import RESOURCE_ROOT

import binascii
import hashlib
import json
from pathlib import Path
import struct
import zipfile
import zlib

FILES = ("orb.html", "orb_metadata.json", "orb_frames.zip")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_png(data: bytes, width: int, height: int) -> None:
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("Loader frame is not a PNG")
    cursor, header, compressed, ended = len(PNG_SIGNATURE), False, bytearray(), False
    while cursor < len(data):
        if cursor + 12 > len(data):
            raise ValueError("Loader PNG has a truncated chunk")
        length = struct.unpack_from(">I", data, cursor)[0]
        kind = data[cursor + 4:cursor + 8]
        end = cursor + 12 + length
        if end > len(data):
            raise ValueError("Loader PNG has an invalid chunk size")
        payload = data[cursor + 8:end - 4]
        checksum = struct.unpack_from(">I", data, end - 4)[0]
        if binascii.crc32(kind + payload) & 0xffffffff != checksum:
            raise ValueError("Loader PNG chunk checksum differs")
        if not header and kind != b"IHDR":
            raise ValueError("Loader PNG is missing its header")
        if kind == b"IHDR":
            if header or length != 13:
                raise ValueError("Loader PNG header is invalid")
            values = struct.unpack(">IIBBBBB", payload)
            if values != (width, height, 8, 6, 0, 0, 0):
                raise ValueError("Loader PNG must be 400x400, 8 bit RGBA, without interlacing")
            header = True
        elif kind == b"IDAT":
            compressed.extend(payload)
        elif kind == b"IEND":
            if length or end != len(data):
                raise ValueError("Loader PNG has trailing or malformed data")
            ended = True
        elif kind[:1].isupper():
            raise ValueError("Loader PNG contains an unsupported critical chunk")
        cursor = end
    if not header or not ended or not compressed:
        raise ValueError("Loader PNG is incomplete")
    row_bytes = width * 4 + 1
    expected = row_bytes * height
    decoder = zlib.decompressobj()
    decoded = decoder.decompress(bytes(compressed), expected + 1)
    if len(decoded) != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("Loader PNG pixel payload is incomplete or oversized")
    if any(decoded[offset] > 4 for offset in range(0, expected, row_bytes)):
        raise ValueError("Loader PNG uses an invalid scanline filter")


def verify_loader_assets(root: Path | None = None) -> dict:
    """Check every frame, its declared identity and original HTML provenance."""
    root = Path(root) if root is not None else RESOURCE_ROOT / 'loader'
    for name in FILES:
        if not (root / name).is_file():
            raise ValueError(f"Missing loader asset: {name}")
    document = json.loads((root / "orb_metadata.json").read_text(encoding="utf-8"))
    if document.get("schema") != "studio_orb_loader_v1":
        raise ValueError("Unknown loader metadata format")
    if (document.get("frame_count"), document.get("fps"), document.get("duration_seconds"),
            document.get("width"), document.get("height"), document.get("transparent")) != (360, 60, 6.0, 400, 400, True):
        raise ValueError("Loader metadata must describe the complete 360 frame, 60 fps, transparent 400px loop")
    if document.get("source") != "orb.html" or document.get("archive") != "orb_frames.zip":
        raise ValueError("Unexpected loader source or archive name")
    renderer = document.get("renderer")
    if renderer == "native_css_reconstruction":
        if document.get("browser_rendered") is not False or not document.get("limitations"):
            raise ValueError("Native loader reconstruction must declare its browser fidelity limits")
    elif not isinstance(renderer, dict) or document.get("browser_rendered") is not True:
        raise ValueError("Loader renderer provenance is missing")
    source_hash, archive_hash = _sha256(root / "orb.html"), _sha256(root / "orb_frames.zip")
    if source_hash != document.get("source_sha256"):
        raise ValueError("Loader HTML source hash differs from its metadata")
    if archive_hash != document.get("archive_sha256"):
        raise ValueError("Loader archive hash differs from its metadata")
    records = document.get("frames")
    names = [f"frame_{index:03d}.png" for index in range(360)]
    if (not isinstance(records, list) or len(records) != len(names)
            or not all(isinstance(record, dict) for record in records)
            or [record.get("name") for record in records] != names):
        raise ValueError("Loader frame manifest is incomplete or unordered")
    if (root / "orb_frames.zip").stat().st_size > 128 * 1024 * 1024:
        raise ValueError("Loader archive is unexpectedly large")
    with zipfile.ZipFile(root / "orb_frames.zip") as archive:
        entries = archive.infolist()
        if len(entries) != len(names) or [entry.filename for entry in entries] != names:
            raise ValueError("Loader ZIP has missing, duplicate or unexpected frame entries")
        for entry, record in zip(entries, records):
            if entry.file_size != record.get("bytes") or not 0 < entry.file_size <= 2 * 1024 * 1024:
                raise ValueError(f"Loader frame size differs: {entry.filename}")
            data = archive.read(entry)
            if hashlib.sha256(data).hexdigest() != record.get("sha256"):
                raise ValueError(f"Loader frame hash differs: {entry.filename}")
            try:
                _verify_png(data, 400, 400)
            except (ValueError, zlib.error) as exc:
                raise ValueError(f"Invalid loader frame {entry.filename}: {exc}") from exc
    return {"passed": True, "frame_count": 360, "fps": 60, "duration_seconds": 6.0,
            "width": 400, "height": 400, "renderer": renderer,
            "source_sha256": source_hash, "archive_sha256": archive_hash,
            "archive_bytes": (root / "orb_frames.zip").stat().st_size}


def verify_loader_payload(source: Path, bundled: Path) -> dict:
    """Require byte-identical HTML, metadata and frame archive in a package."""
    source_report, bundle_report = verify_loader_assets(source), verify_loader_assets(bundled)
    if source_report != bundle_report or any(_sha256(source / name) != _sha256(bundled / name) for name in FILES):
        raise ValueError("Bundled loader assets do not match the source snapshot")
    return bundle_report
