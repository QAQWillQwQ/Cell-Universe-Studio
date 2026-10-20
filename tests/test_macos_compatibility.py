from __future__ import annotations

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("studio_macos_compatibility_test", ROOT / "packaging/macos_compatibility.py")
compatibility = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compatibility)


def packed_version(major, minor=0, patch=0):
    return (major << 16) | (minor << 8) | patch


def macho(major=12, minor=0, patch=0, *, cpu=0x0100000C, endian="<", legacy=False,
          platform=1, bits=64, extra=b"", ntools=0):
    version = packed_version(major, minor, patch)
    command = (struct.pack(endian + "IIII", 0x24, 16, version, packed_version(26)) if legacy else
               struct.pack(endian + "IIIIII", 0x32, 24, platform, version, packed_version(26), ntools))
    command += extra
    header = struct.pack(endian + "IIIIIII", 0xFEEDFACF if bits == 64 else 0xFEEDFACE,
                         cpu, 0, 2, 1 + bool(extra), len(command), 0)
    return header + (bytes(4) if bits == 64 else b"") + command


def universal(slices, *, endian=">", bits=32):
    stride = 20 if bits == 32 else 32
    cursor = 8 + len(slices) * stride
    entries, bodies = [], []
    for cpu, body in slices:
        entry = (struct.pack(endian + "IIIII", cpu, 0, cursor, len(body), 0) if bits == 32 else
                 struct.pack(endian + "IIQQII", cpu, 0, cursor, len(body), 0, 0))
        entries.append(entry)
        bodies.append(body)
        cursor += len(body)
    return struct.pack(endian + "II", 0xCAFEBABE if bits == 32 else 0xCAFEBABF, len(slices)) + b"".join(entries + bodies)


class MacOSCompatibilityTests(unittest.TestCase):
    def inspect(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "binary"
            path.write_bytes(data)
            return compatibility.inspect_macho(path)

    def test_thin_64_reads_modern_deployment_target_in_both_endians(self):
        for endian in ("<", ">"):
            with self.subTest(endian=endian):
                result = self.inspect(macho(26, 0, 1, endian=endian))[0]
                self.assertEqual(result["architecture"], "arm64")
                self.assertEqual(result["minimum_macos"], "26.0.1")

    def test_legacy_32_bit_version_command_and_cpu(self):
        for endian in ("<", ">"):
            result = self.inspect(macho(10, 13, 6, cpu=7, endian=endian, legacy=True, bits=32))[0]
            self.assertEqual(result["architecture"], "i386")
            self.assertEqual(result["minimum_macos"], "10.13.6")

    def test_universal_32_and_64_tables_in_both_endians(self):
        slices = [(0x01000007, macho(10, 15, cpu=0x01000007)), (0x0100000C, macho(14, 2))]
        for endian in ("<", ">"):
            for bits in (32, 64):
                with self.subTest(endian=endian, bits=bits):
                    result = self.inspect(universal(slices, endian=endian, bits=bits))
                    self.assertEqual([item["architecture"] for item in result], ["x86_64", "arm64"])
                    self.assertEqual([item["minimum_macos"] for item in result], ["10.15", "14.2"])

    def test_non_native_resources_are_ignored(self):
        for data in (b"", b"python source", b"MZ" + bytes(100), b"\x7fELF" + bytes(100)):
            self.assertIsNone(self.inspect(data))

    def test_truncated_thin_headers_and_commands_are_rejected(self):
        data = macho()
        for length in (4, 20, 31, 32, 40, len(data) - 1):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "Truncated"):
                self.inspect(data[:length])

    def test_invalid_command_count_size_and_padding_are_rejected(self):
        original = bytearray(macho())
        for position, value in ((16, 100), (20, 70 * 1024 * 1024), (36, 4), (36, 22)):
            data = bytearray(original)
            struct.pack_into("<I", data, position, value)
            with self.subTest(position=position, value=value), self.assertRaises(ValueError):
                self.inspect(data)
        data = bytearray(original + bytes(8))
        struct.pack_into("<I", data, 20, 32)
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.inspect(data)

    def test_no_deployment_target_is_not_assumed_to_support_old_macos(self):
        data = bytearray(macho())
        struct.pack_into("<I", data, 32, 0x1)
        with self.assertRaisesRegex(ValueError, "no macOS deployment target"):
            self.inspect(data)

    def test_non_macos_platform_and_unknown_cpu_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "not a macOS runtime"):
            self.inspect(macho(platform=2))
        with self.assertRaisesRegex(ValueError, "Unsupported Mach-O CPU"):
            self.inspect(macho(cpu=0x12345678))
        data = bytearray(macho(legacy=True))
        struct.pack_into("<I", data, 32, 0x25)
        with self.assertRaisesRegex(ValueError, "non-macOS"):
            self.inspect(data)

    def test_missing_version_and_tool_table_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid macOS deployment"):
            self.inspect(macho(0))
        with self.assertRaisesRegex(ValueError, "tool table"):
            self.inspect(macho(ntools=1))

    def test_highest_modern_and_legacy_minimum_is_conservative(self):
        extra = struct.pack("<IIII", 0x24, 16, packed_version(15, 3), packed_version(26))
        result = self.inspect(macho(12, extra=extra))[0]
        self.assertEqual(result["minimum_macos"], "15.3")
        self.assertEqual(result["deployment_commands"], 2)

    def test_invalid_universal_count_and_truncated_tables_are_rejected(self):
        for data in (b"\xca\xfe\xba\xbe", struct.pack(">II", 0xCAFEBABE, 0),
                     struct.pack(">II", 0xCAFEBABE, 65), struct.pack(">II", 0xCAFEBABF, 2)):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.inspect(data)

    def test_universal_slice_bounds_overlap_alignment_and_cpu_must_agree(self):
        original = universal([(0x01000007, macho(cpu=0x01000007)), (0x0100000C, macho())])
        for offset, value in ((16, 1), (20, 9999), (24, 64), (28, 0x01000007), (36, 48)):
            data = bytearray(original)
            struct.pack_into(">I", data, offset, value)
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                self.inspect(data)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.inspect(universal([(0x01000007, macho())]))

    def test_bundle_uses_actual_highest_target_and_lists_limiting_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "python").write_bytes(macho(12))
            (root / "native").write_bytes(macho(26))
            (root / "ledger").write_bytes(macho(26))
            (root / "other.py").write_text("# source")
            result = compatibility.audit_bundle(root, "aarch64")
            self.assertEqual(result["minimum_system_version"], "26.0")
            self.assertEqual(result["limiting_paths"], ["ledger", "native"])
            self.assertEqual(result["checked_native_files"], 3)
            self.assertEqual(result["architectures"]["arm64"]["files"], 3)
            self.assertEqual(result["errors"], [])

    def test_universal_bundle_selects_requirement_for_requested_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app").write_bytes(universal([(0x01000007, macho(13, cpu=0x01000007)), (0x0100000C, macho(15))]))
            self.assertEqual(compatibility.audit_bundle(root, "AMD64")["minimum_system_version"], "13.0")
            self.assertEqual(compatibility.audit_bundle(root, "arm64")["minimum_system_version"], "15.0")

    def test_missing_architecture_and_broken_metadata_prevent_a_clean_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "intel_only").write_bytes(macho(13, cpu=0x01000007))
            (root / "truncated").write_bytes(macho()[:10])
            result = compatibility.audit_bundle(root, "arm64")
            self.assertIsNone(result["minimum_system_version"])
            self.assertEqual(len(result["errors"]), 3)
            self.assertTrue(any("no arm64 slice" in item for item in result["errors"]))

    def test_symlinks_are_deduplicated_but_external_targets_are_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "app"
            root.mkdir()
            (root / "binary").write_bytes(macho())
            (root / "alias").symlink_to("binary")
            result = compatibility.audit_bundle(root, "arm64")
            self.assertEqual(result["checked_native_files"], 1)
            self.assertEqual(result["errors"], [])
            external = root.parent / "external"
            external.write_bytes(macho(26))
            (root / "leak").symlink_to(external)
            result = compatibility.audit_bundle(root, "arm64")
            self.assertEqual(result["checked_native_files"], 1)
            self.assertTrue(any("outside" in item for item in result["errors"]))

    def test_unknown_host_architecture_is_not_silently_guessed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Unsupported target architecture"):
                compatibility.audit_bundle(Path(directory), "riscv64")

    def test_dangling_and_external_directory_symlinks_are_not_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "app"
            root.mkdir()
            (root / "binary").write_bytes(macho())
            (root / "missing").symlink_to("nonexistent")
            external = root.parent / "libraries"
            external.mkdir()
            (root / "external_libraries").symlink_to(external, target_is_directory=True)
            result = compatibility.audit_bundle(root, "arm64")
            self.assertEqual(result["checked_native_files"], 1)
            self.assertEqual(len(result["errors"]), 2)


if __name__ == "__main__":
    unittest.main()
