from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import plistlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/install_verified_macos_app.py"
SPEC = importlib.util.spec_from_file_location("studio_installer", SCRIPT)
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)


class VerifiedAppInstallTests(unittest.TestCase):
    def test_new_product_process_names_are_protected(self):
        data = "42 /python -I /repo/Dist/Cell Universe Studio.app/Contents/Resources/local_launcher.py\n43 /repo/Dist/Cell Universe Studio.app/Contents/MacOS/Cell Universe Studio\n"
        with patch.object(installer.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=data)):
            self.assertEqual(installer.running_studio_processes(), [42, 43])

    def setUp(self):
        # Only the symlink copy case needs APFS; the external build volume is
        # exFAT and cannot represent a symlink fixture. No real app is used.
        fixture_dir = "/private/tmp" if self._testMethodName == "test_appledouble_copy_preserves_payload_and_symlinks" else None
        self.temp = tempfile.TemporaryDirectory(dir=fixture_dir)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "review/Cell Genesis Studio.app"
        self.target = self.root / "Dist/Cell Genesis Studio.app"
        self.manifest = self.root / "manifest.json"
        self.receipt = self.root / "receipt.json"
        self.backups = self.root / "backups"
        for bundle, payload in [(self.source, b"new app"), (self.target, b"old app")]:
            contents = bundle / "Contents"
            contents.mkdir(parents=True)
            (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": installer.APP_ID}))
            (contents / "payload").write_bytes(payload)
        self.signature = patch.object(installer, "verify_signature")
        self.signature.start()
        self.addCleanup(self.signature.stop)
        self.registration = patch.object(installer, "register_bundle", return_value=True)
        self.registration.start()
        self.addCleanup(self.registration.stop)
        installer.freeze(self.source, self.manifest)
        self.pin = installer.digest(self.manifest)

    def run_install(self):
        return installer.install(self.source, self.target, self.manifest, self.pin, self.backups, self.receipt)

    @staticmethod
    def exchange(left, right):
        other = left.with_name("swap-work")
        left.rename(other)
        right.rename(left)
        other.rename(right)

    def test_live_editor_refuses_without_touching_installed_app(self):
        with patch.object(installer, "running_studio_processes", return_value=[1891]):
            with self.assertRaisesRegex(RuntimeError, "Save your annotations"):
                self.run_install()
        self.assertEqual((self.target / "Contents/payload").read_bytes(), b"old app")
        self.assertFalse(self.receipt.exists())
        self.assertFalse(self.backups.exists())

    def test_process_inspection_failure_does_not_install(self):
        with patch.object(installer, "running_studio_processes", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                self.run_install()
        self.assertEqual((self.target / "Contents/payload").read_bytes(), b"old app")

    def test_editor_opening_during_copy_refuses_before_exchange(self):
        with patch.object(installer, "running_studio_processes", side_effect=[[], [42]]), patch.object(
            installer, "exchange_bundles",
        ) as exchange:
            with self.assertRaisesRegex(RuntimeError, "Studio is still running"):
                self.run_install()
        exchange.assert_not_called()
        self.assertEqual((self.target / "Contents/payload").read_bytes(), b"old app")
        self.assertEqual(list(self.target.parent.glob(".Studio-install-*.app")), [])

    def test_changed_source_and_changed_manifest_are_rejected(self):
        (self.source / "Contents/payload").write_bytes(b"different app")
        with self.assertRaisesRegex(ValueError, "source build changed"):
            self.run_install()
        self.manifest.write_text("{}")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            self.run_install()

    def test_existing_receipt_is_not_overwritten_after_installing(self):
        self.receipt.write_text("previous evidence")
        with self.assertRaisesRegex(ValueError, "receipt already exists"):
            self.run_install()
        self.assertEqual((self.target / "Contents/payload").read_bytes(), b"old app")

    @unittest.skipUnless(installer.sys.platform == "darwin", "macOS atomic rename")
    def test_real_macos_atomic_exchange_preserves_both_directories(self):
        try:
            installer.exchange_bundles(self.source, self.target)
        except OSError as exc:
            if exc.errno == 45:  # exFAT test volume lacks RENAME_SWAP; installed Dist is APFS.
                self.skipTest("Test filesystem does not support atomic exchange")
            raise
        self.assertEqual((self.source / "Contents/payload").read_bytes(), b"old app")
        self.assertEqual((self.target / "Contents/payload").read_bytes(), b"new app")

    def test_verified_exchange_keeps_previous_app_and_receipt(self):
        with patch.object(installer, "running_studio_processes", return_value=[]), patch.object(
            installer, "exchange_bundles", side_effect=self.exchange,
        ):
            result = self.run_install()
        self.assertEqual((self.target / "Contents/payload").read_bytes(), b"new app")
        self.assertEqual((Path(result["backup"]) / "Contents/payload").read_bytes(), b"old app")
        self.assertFalse(result["app_launched"])
        self.assertEqual(json.loads(self.receipt.read_text())["manifest_sha256"], self.pin)

    def test_appledouble_copy_preserves_payload_and_symlinks(self):
        for bundle in (self.source, self.target):
            (bundle / "Contents/._payload").write_bytes(b"Finder attributes")
            (bundle / "Contents/current").symlink_to("payload")
        self.manifest = self.root / "with_symlink_manifest.json"
        installer.freeze(self.source, self.manifest)
        self.pin = installer.digest(self.manifest)
        expected = installer.bundle_files(self.source)
        previous = installer.bundle_files(self.target)
        checks = []

        def signature(bundle):
            checks.append(bundle)
            if bundle != self.source:
                # Mimic strict verification on APFS: a copied metadata
                # companion must not become an unsealed bundle resource.
                self.assertEqual(list(bundle.rglob("._*")), [])

        with patch.object(installer, "running_studio_processes", return_value=[]), \
                patch.object(installer, "exchange_bundles", side_effect=self.exchange), \
                patch.object(installer, "verify_signature", side_effect=signature):
            result = self.run_install()
        backup = Path(result["backup"])
        self.assertEqual(installer.bundle_files(self.target), expected)
        self.assertEqual(installer.bundle_files(backup), previous)
        for bundle in (self.target, backup):
            self.assertEqual(list(bundle.rglob("._*")), [])
            self.assertTrue((bundle / "Contents/current").is_symlink())
            self.assertEqual((bundle / "Contents/current").readlink(), Path("payload"))
        self.assertTrue((self.source / "Contents/._payload").is_file())
        self.assertEqual(checks[0], self.source)
        self.assertEqual(checks[-1], self.target)
        self.assertEqual(len(checks), 3)  # source, staging, installed

    def test_failed_post_install_verification_restores_old_app(self):
        def signature(path):
            if path == self.target:
                raise ValueError("post install signature failure")
        with patch.object(installer, "running_studio_processes", return_value=[]), patch.object(
            installer, "exchange_bundles", side_effect=self.exchange,
        ), patch.object(installer, "verify_signature", side_effect=signature):
            with self.assertRaisesRegex(ValueError, "post install"):
                self.run_install()
        self.assertEqual((self.target / "Contents/payload").read_bytes(), b"old app")
        self.assertFalse(self.receipt.exists())

    def test_partial_temporary_backup_cleanup_keeps_verified_backup_in_receipt(self):
        def partial_cleanup(path):
            (path / "Contents/payload").unlink()
            raise PermissionError("cleanup stopped after deleting one file")
        with patch.object(installer, "running_studio_processes", return_value=[]), patch.object(
            installer, "exchange_bundles", side_effect=self.exchange,
        ), patch.object(installer.shutil, "rmtree", side_effect=partial_cleanup):
            result = self.run_install()
        self.assertEqual((Path(result["backup"]) / "Contents/payload").read_bytes(), b"old app")
        self.assertNotEqual(result["backup"], result["cleanup_residue"])
        self.assertFalse((Path(result["cleanup_residue"]) / "Contents/payload").exists())
        self.assertEqual(json.loads(self.receipt.read_text())["backup"], result["backup"])

    def test_python_workspaces_and_launchers_are_detected(self):
        data = "1891 /python -m celluniverse_napari_app.app.bootstrap\n22 /tmp/Cell Genesis Studio.app/Contents/MacOS/CellGenesisStudio\n30 unrelated\n"
        with patch.object(installer.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, data, "")):
            self.assertEqual(installer.running_studio_processes(), [1891, 22])

    def test_console_entry_points_are_detected(self):
        data = "12 /python /env/bin/cell-genesis-studio\n13 /env/bin/celluniverse-local-app --workspace 2\n14 /env/bin/not-cell-genesis-studio\n"
        with patch.object(installer.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, data, "")):
            self.assertEqual(installer.running_studio_processes(), [12, 13])

    def test_local_python_and_frozen_executable_are_both_detected(self):
        data = "42 /python -I /repo/Dist/Cell Genesis Studio.app/Contents/Resources/local_launcher.py\n43 /repo/Dist/Cell Genesis Studio.app/Contents/MacOS/Cell Genesis Studio\n44 unrelated\n"
        with patch.object(installer.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, data, "")):
            self.assertEqual(installer.running_studio_processes(), [42, 43])

    def test_mac_api_fallback_preserves_running_editor_detection(self):
        with patch.object(installer.subprocess, "run", side_effect=PermissionError("ps unavailable")), \
                patch.object(installer, "_darwin_process_commands", return_value=[
                    (42, "/python -I /repo/Cell Genesis Studio.app/Contents/Resources/local_launcher.py"),
                    (43, "/python unrelated.py")]):
            self.assertEqual(installer.running_studio_processes(), [42])

    def test_empty_process_inventory_is_not_treated_as_closed(self):
        with patch.object(installer.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
            with self.assertRaisesRegex(RuntimeError, "no data"):
                installer.running_studio_processes()

    def test_symlink_outside_bundle_is_rejected(self):
        (self.source / "escape").symlink_to(self.target)
        with self.assertRaisesRegex(ValueError, "escapes"):
            installer.bundle_files(self.source)
