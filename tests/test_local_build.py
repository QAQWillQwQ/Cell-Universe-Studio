"""Local and standalone builds must not confuse shared and bundled resources."""
import importlib.util
import errno
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


builder = module("build_mode_tests", "scripts/build_studio_macos.py")
entry = module("local_entry_tests", "packaging/local_launcher.py")


class LocalBuildTests(unittest.TestCase):
    def _staging_fixture(self, root, old_content, new_content):
        source = root / "candidate/Cell Universe Studio.app"
        previous = root / "Dist/Cell Universe Studio.app"
        staging = previous.parent / ".Studio-local-test.app"
        for folder, content in ((source, new_content), (previous, old_content)):
            (folder / "Contents").mkdir(parents=True)
            (folder / "Contents/payload").write_bytes(content)
        expected = {"Contents/payload": {"bytes": len(new_content),
                    "sha256": hashlib.sha256(new_content).hexdigest()}}
        return source, previous, staging, expected

    def test_retired_archive_preserves_full_pipeline_source_and_pinned_native(self):
        import plistlib
        import zipfile
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = root / 'old.app'
            contents = bundle / 'Contents'
            payload = contents / 'Resources/app/algorithms/FullPipeline/engine'
            (payload / 'src').mkdir(parents=True)
            (payload / 'src/CellLumen.cpp').write_bytes(b'unique prior C++ implementation')
            (payload / 'native').write_bytes(b'pinned prior native bytes')
            (contents / 'Resources/local_runtime.json').write_text('{}')
            (contents / 'Info.plist').write_bytes(plistlib.dumps({'CFBundleExecutable': 'Studio'}))
            archive = root / 'previous.zip'
            builder.preserve_old(bundle, archive)
            with zipfile.ZipFile(archive) as saved:
                prefix = 'resources/Contents/Resources/app/algorithms/FullPipeline/engine/'
                self.assertEqual(saved.read(prefix + 'src/CellLumen.cpp'), b'unique prior C++ implementation')
                self.assertEqual(saved.read(prefix + 'native'), b'pinned prior native bytes')

    def test_unchanged_bundle_file_uses_clone_and_stays_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            source, previous, staging, expected = self._staging_fixture(
                Path(temp), b"unchanged payload", b"unchanged payload")
            previous_inode = previous.stat().st_ino

            def clone(old, target):
                self.assertEqual(Path(old), previous / "Contents/payload")
                Path(target).write_bytes(Path(old).read_bytes())
                return True

            with patch.object(builder, "clone_local_file", side_effect=clone) as cloned, \
                    patch.object(builder.shutil, "copy2", wraps=builder.shutil.copy2) as copied:
                counts = builder.stage_local_bundle(source, staging, previous, expected)
            cloned.assert_called_once(); copied.assert_not_called()
            self.assertEqual(counts, dict(cloned_files=1, cloned_bytes=17,
                                          copied_files=0, copied_bytes=0))
            self.assertEqual((staging / "Contents/payload").read_bytes(), b"unchanged payload")
            (staging / "Contents/payload").write_bytes(b"edit staged copy")
            self.assertEqual((previous / "Contents/payload").read_bytes(), b"unchanged payload")
            self.assertEqual(previous.stat().st_ino, previous_inode)
            self.assertEqual((source / "Contents/payload").read_bytes(), b"unchanged payload")

    def test_changed_same_size_file_is_copied_without_changing_old_app(self):
        with tempfile.TemporaryDirectory() as temp:
            source, previous, staging, expected = self._staging_fixture(Path(temp), b"old", b"new")
            previous_inode = previous.stat().st_ino
            with patch.object(builder, "clone_local_file") as cloned, \
                    patch.object(builder.shutil, "copy2", wraps=builder.shutil.copy2) as copied:
                counts = builder.stage_local_bundle(source, staging, previous, expected)
            cloned.assert_not_called(); copied.assert_called_once()
            self.assertEqual(counts, dict(cloned_files=0, cloned_bytes=0,
                                          copied_files=1, copied_bytes=3))
            self.assertEqual((staging / "Contents/payload").read_bytes(), b"new")
            self.assertEqual((previous / "Contents/payload").read_bytes(), b"old")
            self.assertEqual(previous.stat().st_ino, previous_inode)

    def test_staging_copy_failure_removes_partial_app_and_preserves_old_app(self):
        with tempfile.TemporaryDirectory() as temp:
            source, previous, staging, expected = self._staging_fixture(Path(temp), b"old", b"new")
            previous_inode = previous.stat().st_ino

            def full_disk(_source, target):
                Path(target).write_bytes(b"partial")
                raise OSError(errno.ENOSPC, "No space left on device")

            with patch.object(builder, "TARGET", previous), \
                    patch.object(builder.shutil, "copy2", side_effect=full_disk):
                with self.assertRaisesRegex(builder.shutil.Error, "No space left on device"):
                    builder.stage_local_bundle(source, staging, previous, expected)
            self.assertFalse(staging.exists())
            self.assertEqual((previous / "Contents/payload").read_bytes(), b"old")
            self.assertEqual(previous.stat().st_ino, previous_inode)
            self.assertEqual((source / "Contents/payload").read_bytes(), b"new")

    def _install_with_fake_exchange(self, *, previous, fail_probe=False, metadata_companions=False):
        # A relative symlink fixture requires APFS; build artifacts and test
        # logs still live on the configured external build volume.
        with tempfile.TemporaryDirectory(dir="/private/tmp" if metadata_companions else None) as temp:
            root = Path(temp)
            repo = root / "renamed_checkout"
            repo.mkdir()
            target = repo / "Dist/Cell Universe Studio.app"
            output = root / "builds/candidate"
            source = output / "dist/Cell Universe Studio.app"
            (source / "Contents").mkdir(parents=True)
            (source / "Contents/payload").write_text("new")
            if metadata_companions:
                (source / "Contents/._payload").write_bytes(b"Finder attributes")
                (source / "Contents/current").symlink_to("payload")
            if previous:
                (target / "Contents").mkdir(parents=True)
                (target / "Contents/payload").write_text("old")
            old_identity = target.stat().st_ino if previous else None
            exchanges = []

            def exchange(left, right):
                self.assertEqual(left.name, "Contents")
                self.assertEqual(right, target / "Contents")
                exchanges.append((left, right))
                scratch = left.with_name("exchange_scratch")
                left.rename(scratch)
                right.rename(left)
                scratch.rename(right)

            def files(path):
                if metadata_companions:
                    return atomic.bundle_files(path)
                return {str(item.relative_to(path)): item.read_bytes()
                        for item in path.rglob("*") if item.is_file()}

            atomic = module("local_metadata_install_tests", "scripts/install_verified_macos_app.py") if metadata_companions else None
            expected = files(source)

            def signature(bundle):
                if metadata_companions:
                    self.assertEqual(list(bundle.rglob("._*")), [])

            def probe(bundle, *_args):
                self.assertEqual((bundle / "Contents/payload").read_text(), "new")
                if previous:
                    self.assertEqual(bundle.stat().st_ino, old_identity)
                if fail_probe:
                    raise RuntimeError("installed check failed")
                return {"runtime": {"status": "passed"}}

            installer = SimpleNamespace(bundle_files=files, require_closed=Mock(), exchange_bundles=exchange)
            snapshot = SimpleNamespace(verify_unchanged=Mock())
            archive = Mock()
            report = {"artifact": str(source), "source_inputs": {}, "artifact_bytes": 3}
            with patch.object(builder, "ROOT", repo), patch.object(builder, "TARGET", target), \
                 patch.object(builder, "BUILD_ROOT", root / "builds"), \
                 patch.object(builder, "load", side_effect=lambda name, path:
                     installer if name == "studio_atomic_install" else snapshot), \
                 patch.object(builder, "verify_signature", side_effect=signature) as signed, patch.object(builder, "preserve_old", archive), \
                 patch.object(builder, "probe", side_effect=probe):
                if fail_probe:
                    with self.assertRaisesRegex(RuntimeError, "installed check failed"):
                        builder.install_local(report, output)
                    self.assertEqual((target / "Contents/payload").read_text(), "old")
                    self.assertEqual(target.stat().st_ino, old_identity)
                    self.assertEqual(len(exchanges), 2)
                    self.assertTrue(source.is_dir())
                else:
                    builder.install_local(report, output)
                    self.assertEqual((target / "Contents/payload").read_text(), "new")
                    self.assertEqual(files(target), expected)
                    if metadata_companions:
                        self.assertTrue((target / "Contents/current").is_symlink())
                        self.assertEqual((target / "Contents/current").readlink(), Path("payload"))
                        self.assertEqual(list(target.rglob("._*")), [])
                        self.assertEqual(signed.call_count, 3)  # previous, staging, installed
                    self.assertFalse(source.exists())
                    self.assertEqual(list(target.parent.glob(".Studio-local-*.app")), [])
                    if previous:
                        self.assertEqual(target.stat().st_ino, old_identity)
                        self.assertEqual(len(exchanges), 1)
                    else:
                        self.assertEqual(exchanges, [])
                self.assertEqual(archive.call_count, int(previous))
                if previous:
                    self.assertEqual(archive.call_args.args[0], target)
                    self.assertEqual(archive.call_args.args[1].name, "previous_source.zip")

    def test_local_update_keeps_outer_app_identity_and_cleans_retired_contents(self):
        self._install_with_fake_exchange(previous=True)

    def test_failed_local_update_restores_contents_without_replacing_outer_app(self):
        self._install_with_fake_exchange(previous=True, fail_probe=True)

    def test_first_local_install_still_renames_the_prepared_bundle(self):
        self._install_with_fake_exchange(previous=False)

    def test_local_copy_excludes_appledouble_and_preserves_symlinks(self):
        self._install_with_fake_exchange(previous=True, metadata_companions=True)

    def test_renamed_checkout_resolves_its_algorithms_from_the_app_location(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp) / "Cell_Universe_Studio"
            resources = repo / "Dist/Cell Universe Studio.app/Contents/Resources"
            resources.mkdir(parents=True)
            algorithms = repo / "algorithms/CellLumen"
            (algorithms / "runtime").mkdir(parents=True)
            old = Path(temp) / "Cell_Genesis_Studio/algorithms/CellLumen"
            for extra in ({}, {"algorithms_relative_to_repository": "algorithms/CellLumen"}):
                with self.subTest(extra=extra):
                    self.assertEqual(entry.resolve_local_algorithms(resources,
                        {"algorithms": str(old), **extra}), algorithms)

    def test_relative_algorithm_location_cannot_escape_the_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            for relative in ("../another/algorithms", "/absolute/algorithms"):
                with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, "inside its Studio"):
                    entry.resolve_local_algorithms(Path(temp),
                        {"algorithms": "/missing", "algorithms_relative_to_repository": relative})

    def test_cleanup_rejects_installed_app_shared_environment_and_history(self):
        with patch.object(builder.shutil, "rmtree") as remove:
            for path in (builder.TARGET, builder.BUILD_ROOT,
                         builder.BUILD_ROOT / "Required_Build_Resources/temp",
                         builder.BUILD_ROOT / "Build_History/temp"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    builder.remove_generated(path)
            remove.assert_not_called()

    def test_missing_mount_never_creates_local_fallback(self):
        with patch.object(Path, "is_mount", return_value=False), patch.object(builder.time, "sleep"), \
                patch.object(Path, "mkdir") as create:
            with self.assertRaisesRegex(RuntimeError, "Connect T9"):
                builder.mounted_output(builder.BUILD_ROOT / "test")
            create.assert_not_called()

    def test_explicit_build_root_preserves_existing_candidates_and_resources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            with patch.object(builder, "BUILD_ROOT", root):
                candidate = builder.mounted_output(root / "first build")
                self.assertEqual(candidate, root / "first build")
                self.assertFalse(candidate.exists())
                candidate.mkdir()
                self.assertEqual(builder.mounted_output(candidate, existing=True), candidate)
                with self.assertRaisesRegex(ValueError, "existing output is preserved"):
                    builder.mounted_output(candidate)
                for name in ("Required_Build_Resources/python", "Build_History/receipt"):
                    with self.subTest(name=name), self.assertRaisesRegex(ValueError, "cannot overwrite"):
                        builder.mounted_output(root / name)

    def test_explicit_local_build_root_does_not_require_any_external_drive(self):
        root = Path("/chosen/StudioBuilds")
        with patch.object(builder, "BUILD_ROOT", root), patch.object(Path, "is_dir", return_value=True), \
                patch.object(Path, "is_mount") as mount:
            self.assertEqual(builder.require_build_root(), root)
            mount.assert_not_called()

    def test_build_root_rejects_source_checkout_and_missing_locations(self):
        with patch.object(builder, "BUILD_ROOT", builder.ROOT), self.assertRaisesRegex(ValueError, "dedicated build root"):
            builder.require_build_root()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "missing"
            with patch.object(builder, "BUILD_ROOT", root), patch.object(builder.time, "sleep"), \
                    self.assertRaisesRegex(RuntimeError, "does not exist"):
                builder.require_build_root()
            self.assertFalse(root.exists())

    def test_local_boot_uses_bundled_code_and_pinned_shared_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            resources = Path(temp) / "Studio.app/Contents/Resources"
            resources.mkdir(parents=True)
            algorithm = Path(temp) / "repo with spaces/algorithms/CellLumen"
            (algorithm / "runtime").mkdir(parents=True)
            (resources / "local_runtime.json").write_text(json.dumps({"algorithms": str(algorithm)}))
            with patch.dict(os.environ, {"CELL_GENESIS_FROZEN_WORKER": "1", "CELL_GENESIS_CPP_ROOT": "/wrong"}, clear=True), \
                    patch.object(sys, "path", list(sys.path)):
                result = entry.configure(resources)
                self.assertEqual(result, algorithm)
                self.assertEqual(sys.path[0], str(resources / "app/src"))
                self.assertEqual(os.environ["CELL_GENESIS_CPP_ROOT"], str(algorithm))
                self.assertEqual(os.environ["CELL_GENESIS_ML_PYTHON"], sys.executable)
                self.assertNotIn("CELL_GENESIS_FROZEN_WORKER", os.environ)
                self.assertTrue(os.environ["CELL_GENESIS_LOCAL_LAUNCHER"].endswith("MacOS/CellGenesisStudio"))

    def test_missing_algorithm_is_an_error_not_another_repo_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            resources = Path(temp)
            (resources / "local_runtime.json").write_text(json.dumps({"algorithms": str(resources / "missing")}))
            with self.assertRaisesRegex(RuntimeError, "Local algorithms"):
                entry.configure(resources)

    def test_second_workspace_reuses_local_bundle_entry(self):
        from PyQt5 import QtCore
        from celluniverse_napari_app.app import local_app
        with tempfile.TemporaryDirectory() as temp:
            settings = QtCore.QSettings(str(Path(temp) / "test.ini"), QtCore.QSettings.IniFormat)
            with patch.dict(os.environ, {"CELL_GENESIS_APP_CONTENTS": "/Local.app/Contents",
                                        "CELL_GENESIS_LOCAL_LAUNCHER": "/Local.app/Contents/MacOS/CellGenesisStudio"}), \
                    patch.object(local_app, "reserve_workspace", return_value=2), \
                    patch.object(local_app.QtCore.QProcess, "startDetached", return_value=(True, 123)) as spawn:
                self.assertTrue(local_app.launch_initializer_process(settings))
                spawn.assert_called_once_with("/Local.app/Contents/MacOS/CellGenesisStudio",
                                             ["--workspace-only", "--workspace-number", "2"])

    def test_standalone_workspace_reuses_frozen_entry_with_native_ui_enabled(self):
        from PyQt5 import QtCore
        from celluniverse_napari_app.app import local_app
        with tempfile.TemporaryDirectory() as temp:
            settings = QtCore.QSettings(str(Path(temp) / "test.ini"), QtCore.QSettings.IniFormat)
            with patch.dict(os.environ, {"CELL_GENESIS_APP_CONTENTS": "/Standalone.app/Contents"}, clear=True), \
                    patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "executable", "/Standalone.app/Contents/MacOS/Studio"), \
                    patch.object(local_app, "reserve_workspace", return_value=2), \
                    patch.object(local_app.QtCore.QProcess, "startDetached", return_value=(True, 123)) as spawn:
                self.assertTrue(local_app.launch_initializer_process(settings))
                spawn.assert_called_once_with("/Standalone.app/Contents/MacOS/Studio",
                                             ["--workspace-only", "--workspace-number", "2"])


if __name__ == "__main__":
    unittest.main()
