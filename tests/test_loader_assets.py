"""Every loader frame is part of the reproducible self-contained build."""
from __future__ import annotations

import binascii
import fnmatch
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
import zipfile
import zlib

from celluniverse_napari_app.ui.loader_assets import FILES, verify_loader_assets, verify_loader_payload

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("loader_source_snapshot_test", REPO / "packaging/source_snapshot.py")
snapshot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(snapshot)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", binascii.crc32(kind + data) & 0xffffffff)


def png(width=400, height=400, color_type=6, pixel_bytes=None):
    pixels = pixel_bytes if pixel_bytes is not None else bytes((width * 4 + 1) * height)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


class LoaderAssetsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "source"
        self.root.mkdir()
        self.html = b"<!doctype html><div class='loader'>Original source</div>"
        (self.root / "orb.html").write_bytes(self.html)
        self.frame = png()
        self.names = [f"frame_{index:03d}.png" for index in range(360)]
        self.document = dict(
            schema="studio_orb_loader_v1", source="orb.html", archive="orb_frames.zip",
            frame_count=360, fps=60, duration_seconds=6.0, width=400, height=400,
            transparent=True, renderer="native_css_reconstruction", browser_rendered=False,
            limitations="Mask edge blending can differ from browser pixels.",
            source_sha256=digest(self.html), frames=[dict(name=name, bytes=len(self.frame), sha256=digest(self.frame))
                                                      for name in self.names])
        self.write_archive({name: self.frame for name in self.names})

    def write_document(self):
        (self.root / "orb_metadata.json").write_text(json.dumps(self.document), encoding="utf-8")

    def write_archive(self, frames):
        with zipfile.ZipFile(self.root / "orb_frames.zip", "w") as archive:
            for name, data in frames.items():
                archive.writestr(name, data)
        self.document["archive_sha256"] = digest((self.root / "orb_frames.zip").read_bytes())
        self.write_document()

    def test_real_shipped_assets_have_360_verified_transparent_frames(self):
        report = verify_loader_assets()
        self.assertTrue(report["passed"])
        self.assertEqual(report["renderer"], "native_css_reconstruction")
        self.assertEqual(report["frame_count"], 360)

    def test_complete_payload_is_verified_without_gui_or_browser(self):
        report = verify_loader_assets(self.root)
        self.assertEqual(report["fps"], 60)
        self.assertEqual(report["duration_seconds"], 6)
        self.assertEqual((report["width"], report["height"]), (400, 400))

    def test_missing_asset_fails_closed(self):
        (self.root / "orb_frames.zip").unlink()
        with self.assertRaisesRegex(ValueError, "Missing loader asset"):
            verify_loader_assets(self.root)

    def test_changed_html_and_archive_fail_their_recorded_identity(self):
        (self.root / "orb.html").write_bytes(self.html + b" changed")
        with self.assertRaisesRegex(ValueError, "HTML source hash"):
            verify_loader_assets(self.root)
        (self.root / "orb.html").write_bytes(self.html)
        with (self.root / "orb_frames.zip").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "archive hash"):
            verify_loader_assets(self.root)

    def test_frame_checksum_is_independent_of_complete_archive_checksum(self):
        self.document["frames"][0]["sha256"] = "0" * 64
        self.write_document()
        with self.assertRaisesRegex(ValueError, "frame hash differs"):
            verify_loader_assets(self.root)

    def test_missing_or_extra_zip_entries_are_rejected(self):
        for frames in ({name: self.frame for name in self.names[:-1]},
                       {**{name: self.frame for name in self.names}, "../outside.png": self.frame}):
            self.write_archive(frames)
            with self.assertRaisesRegex(ValueError, "ZIP has missing"):
                verify_loader_assets(self.root)

    def test_incomplete_frame_manifest_is_rejected(self):
        self.document["frames"].pop()
        self.write_document()
        with self.assertRaisesRegex(ValueError, "frame manifest"):
            verify_loader_assets(self.root)

    def test_native_reconstruction_cannot_claim_browser_pixel_fidelity(self):
        self.document["browser_rendered"] = True
        self.write_document()
        with self.assertRaisesRegex(ValueError, "fidelity limits"):
            verify_loader_assets(self.root)

    def test_changed_loop_timing_or_dimensions_are_not_accepted_as_current(self):
        for key, value in (("fps", 30), ("frame_count", 180), ("width", 200), ("transparent", False)):
            original = self.document[key]
            self.document[key] = value
            self.write_document()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "complete 360 frame"):
                verify_loader_assets(self.root)
            self.document[key] = original

    def test_png_structure_is_verified_even_with_updated_checksums(self):
        for bad in (b"not a PNG", png(200, 400), png(color_type=2), png(pixel_bytes=b"truncated scanlines")):
            frames = {name: self.frame for name in self.names}
            frames[self.names[0]] = bad
            self.document["frames"][0].update(bytes=len(bad), sha256=digest(bad))
            self.write_archive(frames)
            with self.subTest(bytes=len(bad)), self.assertRaisesRegex(ValueError, "Invalid loader frame"):
                verify_loader_assets(self.root)

    def test_bundled_assets_must_be_byte_equal_not_just_valid(self):
        bundled = self.base / "bundle"
        shutil.copytree(self.root, bundled)
        self.assertTrue(verify_loader_payload(self.root, bundled)["passed"])
        document = json.loads((bundled / "orb_metadata.json").read_text())
        document["attribution"] = "changed bundle metadata"
        (bundled / "orb_metadata.json").write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "do not match the source snapshot"):
            verify_loader_payload(self.root, bundled)

    def test_package_data_patterns_include_each_required_resource(self):
        project = (REPO / "pyproject.toml").read_text(encoding="utf-8")
        patterns = ("resources/loader/*.html", "resources/loader/*.json", "resources/loader/*.zip")
        for pattern in patterns:
            self.assertIn('"' + pattern + '"', project)
        for name in FILES:
            self.assertTrue(any(fnmatch.fnmatch("resources/loader/" + name, pattern) for pattern in patterns))
        self.assertIn('"resources/notices/*.txt"', project)

    def test_source_snapshot_includes_archive_and_html_and_detects_changes(self):
        checkout = self.base / "checkout"
        resources = checkout / "src/celluniverse_napari_app/resources/loader"
        shutil.copytree(self.root, resources)
        before = snapshot.capture(checkout)
        for name in FILES:
            self.assertIn("src/celluniverse_napari_app/resources/loader/" + name, before["files"])
        for name in ("orb_frames.zip", "orb.html"):
            path = resources / name
            original = path.read_bytes()
            path.write_bytes(original + b" changed")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "changed during build"):
                snapshot.verify_unchanged(checkout, before)
            path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
