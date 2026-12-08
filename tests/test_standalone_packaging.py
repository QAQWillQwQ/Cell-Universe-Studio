from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
import sys
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package = load("studio_package_test", "scripts/package_studio.py")
launcher = load("studio_launcher_test", "packaging/launcher.py")
dependencies = load("studio_dependency_test", "packaging/dependencies.py")


def macho(library, body=b"code"):
    name = library.encode() + b"\0"
    dylib_size = (24 + len(name) + 7) // 8 * 8
    dylib = struct.pack("<IIIIII", 0xc, dylib_size, 24, 0, 1, 1) + name
    dylib += bytes(dylib_size - len(dylib))
    segment = struct.pack("<II16sQQQQiiII", 0x19, 152, b"__TEXT", 0x100000000, 4096, 0, 512 + len(body), 5, 5, 1, 0)
    section = struct.pack("<16s16sQQIIIIIIII", b"__text", b"__TEXT", 0x100000200, len(body), 512, 2, 0, 0, 0x80000400, 0, 0, 0)
    header = struct.pack("<IiiIIIII", 0xfeedfacf, 0x100000c, 0, 2, 2, len(segment + section + dylib), 0x200000, 0)
    content = header + segment + section + dylib
    return content + bytes(512 - len(content)) + body


class StandalonePackagingTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin", "macOS transfer archive")
    def test_transfer_zip_preserves_worker_link_and_executable(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder).resolve()
            bundle = output / "Cell Universe Studio.app"
            worker = bundle / "Contents/MacOS/CellGenesisWorker"
            worker.parent.mkdir(parents=True)
            worker.write_bytes(b"worker payload")
            worker.chmod(0o755)
            (worker.parent / "python3").symlink_to(worker.name)
            (bundle / "Contents/Info.plist").write_text("test bundle")
            report = package.archive_macos_candidate(bundle, output)
            restored = output / "Another Mac"
            subprocess.run(["/usr/bin/ditto", "-x", "-k", report["path"], str(restored)], check=True)
            copy = restored / bundle.name / worker.relative_to(bundle)
            self.assertEqual(copy.read_bytes(), worker.read_bytes())
            self.assertTrue(os.access(copy, os.X_OK))
            alias = copy.parent / "python3"
            self.assertTrue(alias.is_symlink())
            self.assertEqual(alias.resolve(), copy)

    def test_windows_requires_explicit_native_preset_selection_before_building(self):
        with patch.object(package.sys, "platform", "win32"), patch.object(package, "check_environment") as check:
            with self.assertRaisesRegex(RuntimeError, "explicit --platform-candidate"):
                package.build(Path("unused-output"))
        check.assert_not_called()

    def test_only_immediate_default_backend_dlls_are_included(self):
        for name in ("build/opencv_core.dll", "build/tiff.DLL", "build/celluniverse.exe",
                     "build/standalone_candidate_ledger_audit.exe"):
            self.assertTrue(dependencies.include_resource(Path(name)), name)
        for name in ("build/Release/opencv_core.dll", "research/build/opencv_core.dll", "build/runtime.pdb",
                     "build/opencv_core.lib", "build/CMakeCache.txt", "build/model.pt", "build/._opencv_core.dll"):
            self.assertFalse(dependencies.include_resource(Path(name)), name)

    def test_default_native_dll_is_required_and_final_bytes_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            source, bundled = Path(directory) / "source", Path(directory) / "bundle"
            (source / "build").mkdir(parents=True)
            (bundled / "build").mkdir(parents=True)
            original = b"MZ" + bytes(100) + b"exact native dependency"
            (source / "build/opencv_core.dll").write_bytes(original)
            with self.assertRaisesRegex(RuntimeError, "Missing bundled algorithm resource: build/opencv_core.dll"):
                package.prepare_artifact(source, bundled)
            (bundled / "build/opencv_core.dll").write_bytes(original)
            mapping = package.prepare_artifact(source, bundled)
            self.assertEqual(package.verify_packaged_payload(source, bundled, mapping), 1)
            self.assertEqual((source / "build/opencv_core.dll").read_bytes(), original)
            (bundled / "build/opencv_core.dll").write_bytes(original + b"changed")
            with self.assertRaisesRegex(RuntimeError, "Bundled resource changed"):
                package.verify_packaged_payload(source, bundled, mapping)

    def test_default_backends_are_required_for_target_platform_and_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "build").mkdir()
            with self.assertRaisesRegex(RuntimeError, "Missing default native backend"):
                package.validate_default_backends(root, system="Darwin", machine="arm64")
            for name in ("celluniverse", "standalone_candidate_ledger_audit"):
                (root / "build" / name).write_bytes(macho("@rpath/libfoo.dylib"))
                (root / "build" / (name + ".exe")).write_bytes(macho("@rpath/libfoo.dylib"))
            self.assertEqual(len(package.validate_default_backends(root, system="Darwin", machine="arm64")), 2)
            for system, architecture in (("Windows", "arm64"), ("Darwin", "x86_64")):
                with self.assertRaisesRegex(RuntimeError, "Incompatible default native backend"):
                    package.validate_default_backends(root, system=system, machine=architecture)

    def test_manifest_ledger_mapping_uses_controller_paths_not_only_source_sha(self):
        with tempfile.TemporaryDirectory() as directory:
            source, bundled = Path(directory) / "source", Path(directory) / "bundle"
            source.mkdir(); bundled.mkdir()
            original = macho("/old/libfoo.dylib")
            ledger_sha = package.hashlib.sha256(original).hexdigest()
            controllers = []
            for label in ("legacy", "g2/deeper"):
                folder = source / label
                folder.mkdir(parents=True)
                (folder / "ledger").write_bytes(original)
                (folder / "manifest.json").write_text(json.dumps({"schema": "cell_lumen_selection_package_v1", "components": {"ledger": ledger_sha}}))
                manifest_sha = package.sha256(folder / "manifest.json")
                controllers.append(f"  - packageManifestPath: celluniverse://{label}/manifest.json\n"
                                   f"    packageManifestSha256: {manifest_sha}\n"
                                   f"    ledgerPath: celluniverse://{label}/ledger\n"
                                   f"    ledgerSha256: {ledger_sha}\n")
            (source / "preset.yaml").write_text("controllers:\n" + "".join(controllers))
            shutil.copytree(source, bundled, dirs_exist_ok=True)
            (bundled / "legacy/ledger").write_bytes(macho("@loader_path/../libfoo.dylib"))
            (bundled / "g2/deeper/ledger").write_bytes(macho("@loader_path/../../../libfoo.dylib"))
            result = package.prepare_artifact(source, bundled)
            identities = []
            for label in ("legacy", "g2/deeper"):
                manifest = json.loads((bundled / label / "manifest.json").read_text())
                identity = package.sha256(bundled / label / "ledger")
                self.assertEqual(manifest["components"]["ledger"], identity)
                identities.append(identity)
            self.assertNotEqual(*identities)
            self.assertEqual(package.prepare_artifact(source, bundled), result)
            (source / "preset.yaml").write_text("controllers:\n" + "".join(controllers).replace(ledger_sha, "0" * 64))
            with self.assertRaisesRegex(RuntimeError, "Controller source SHA256 mismatch"):
                package.prepare_artifact(source, bundled)
            (source / "preset.yaml").unlink()
            (bundled / "preset.yaml").unlink()
            with self.assertRaisesRegex(RuntimeError, "Ambiguous relocated ledger"):
                package.prepare_artifact(source, bundled)

    def test_frozen_worker_clears_development_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "Studio.app/Contents/MacOS"
            base.mkdir(parents=True)
            frameworks = base.parent / "Frameworks"
            frameworks.mkdir()
            (frameworks / "libCellGenesisGlass.dylib").write_bytes(b"UI bridge")
            executable = base / "Studio"
            worker = base / ("CellGenesisWorker.exe" if os.name == "nt" else "CellGenesisWorker")
            worker.write_text("placeholder")
            encoder = base / "imageio_ffmpeg/binaries/ffmpeg"
            encoder.parent.mkdir(parents=True)
            encoder.write_text("placeholder")
            from types import SimpleNamespace
            with patch.object(sys, "frozen", True, create=True), patch.object(sys, "_MEIPASS", str(base), create=True), \
                 patch.object(sys, "executable", str(executable)), patch.object(sys, "argv", [str(executable), "--studio-biophysics-adapter", "--test"]), \
                 patch.dict(os.environ, {"CELL_GENESIS_CELL_LUMEN_BINARY": "/external/backend", "CELL_GENESIS_CPP_ROOT": "/external/cpp"}), \
                 patch.dict(sys.modules, {"imageio_ffmpeg": SimpleNamespace(get_ffmpeg_exe=lambda: str(encoder))}), \
                 patch.object(launcher.multiprocessing, "freeze_support"), patch.object(launcher.runpy, "run_module") as run:
                self.assertEqual(launcher.main(), 0)
                self.assertNotIn("CELL_GENESIS_CELL_LUMEN_BINARY", os.environ)
                self.assertEqual(os.environ["CELL_GENESIS_CPP_ROOT"], str(base / "algorithms/CellLumen"))
                self.assertEqual(os.environ["CELL_GENESIS_ML_PYTHON"], str(worker))
                run.assert_called_once_with("celluniverse_napari_app.algorithms.biophysics_script_adapter", run_name="__main__")

    def test_only_runtime_closure_contributes_hidden_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "runtime").mkdir()
            (root / "runtime/worker.py").write_text("import torch\nimport common\n")
            (root / "runtime/common.py").write_text("from scipy.ndimage import label\n")
            (root / "unused_training.py").write_text("import tensorflow\nimport training_only_dependency\n")
            (root / "portable_releases_manifest.json").write_text(json.dumps({"files": {"runtime/worker.py": {}}}))
            sources, imports = dependencies.runtime_imports(root)
            self.assertEqual({path.name for path in sources}, {"worker.py", "common.py"})
            self.assertEqual(imports, {"torch", "scipy.ndimage"})

    def test_relocation_records_identity_and_updates_only_copied_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            source, bundled = Path(directory) / "source", Path(directory) / "bundle"
            source.mkdir(); bundled.mkdir()
            old, relocated = macho("/opt/homebrew/lib/libfoo.dylib"), macho("@rpath/libfoo.dylib")
            (source / "ledger").write_bytes(old)
            (bundled / "ledger").write_bytes(relocated)
            original_sha = package.sha256(source / "ledger")
            manifest = json.dumps({"schema": "cell_lumen_selection_package_v1", "components": {"ledger": original_sha}})
            for folder in (source, bundled):
                (folder / "package_manifest.json").write_text(manifest)
                (folder / "preset.yaml").write_text("backend: celluniverse://ledger\n")
            result = package.prepare_artifact(source, bundled)
            self.assertFalse(result["production_eligible"])
            self.assertEqual(result["files"]["ledger"]["source_sha256"], original_sha)
            self.assertEqual(result["files"]["ledger"]["kind"], "dependency_relocation")
            self.assertEqual(result["files"]["package_manifest.json"]["kind"], "derived_manifest")
            copied = json.loads((bundled / "package_manifest.json").read_text())
            self.assertEqual(copied["components"]["ledger"], package.sha256(bundled / "ledger"))
            self.assertEqual((source / "package_manifest.json").read_text(), manifest)
            self.assertEqual((source / "preset.yaml").read_bytes(), (bundled / "preset.yaml").read_bytes())
            self.assertEqual(package.prepare_artifact(source, bundled), result)
            (bundled / "package_manifest.json").write_text('{"components": {"unexpected": true}}')
            with self.assertRaisesRegex(RuntimeError, "Unexpected mutation of package manifest"):
                package.prepare_artifact(source, bundled)

    def test_native_audit_distinguishes_install_id_from_missing_dependency(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "module.so").write_bytes(b"native")
            def run(command, **kwargs):
                if command[1] == "-D":
                    return SimpleNamespace(stdout="module.so:\n@rpath/package.module.so\n")
                return SimpleNamespace(stdout="module.so:\n\t@rpath/package.module.so (compatibility version 0)\n\t@rpath/missing.dylib (compatibility version 0)\n")
            with patch.object(package, "native_kind", return_value="macho"), patch.object(package.subprocess, "run", side_effect=run):
                result = package.audit_macos_dependencies(root)
            self.assertEqual(result["errors"], ["module.so -> absent @rpath/missing.dylib"])

    def test_finder_metadata_is_not_required_in_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            source, bundled = Path(directory) / "source", Path(directory) / "bundle"
            source.mkdir(); bundled.mkdir()
            (source / ".DS_Store").write_bytes(b"Finder metadata")
            (source / "._checkpoint.pt").write_bytes(b"AppleDouble metadata")
            package.prepare_artifact(source, bundled)
            (source / "checkpoint.pt").write_bytes(b"required model")
            with self.assertRaisesRegex(RuntimeError, "Missing bundled algorithm resource"):
                package.prepare_artifact(source, bundled)

    def test_only_explicit_candidate_is_included_and_provenance_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            source, bundled = Path(directory) / "source", Path(directory) / "bundle"
            source.mkdir(); bundled.mkdir()
            first = source / "runtime/platform_macos_first"
            second = source / "runtime/platform_macos_second"
            for candidate in (first, second):
                (candidate / "native").mkdir(parents=True)
                (candidate / "provenance.json").write_text(json.dumps({"schema": "cell_genesis_platform_candidates_v1", "production_eligible": False}))
                (candidate / "native/ledger").write_bytes(macho("/old/libfoo.dylib"))
            # No selected candidate means experiments are not required or shipped.
            self.assertIsNone(package.prepare_artifact(source, bundled)["selected_platform_candidate"])
            selected = dependencies.platform_candidate(source, first)
            self.assertTrue(dependencies.include_resource(Path("runtime/platform_macos_first/native/ledger"), selected))
            self.assertFalse(dependencies.include_resource(Path("runtime/platform_macos_second/native/ledger"), selected))
            self.assertFalse(dependencies.include_resource(Path("runtime/platform_macos_first/native/ledger")))
            with self.assertRaises(ValueError):
                dependencies.platform_candidate(source, source / "runtime")
            original_sha = package.sha256(first / "native/ledger")
            (first / "manifests").mkdir()
            manifest = {"schema": "cell_lumen_selection_package_v1", "production_eligible": False,
                        "components": {"ledger": original_sha, "checkpoint": original_sha},
                        "platform_candidate": {"source_ledger_sha256": original_sha, "source_manifest_sha256": original_sha}}
            (first / "manifests/abcd.json").write_text(json.dumps(manifest))
            destination = bundled / first.relative_to(source)
            shutil.copytree(first, destination)
            (destination / "native/ledger").write_bytes(macho("@rpath/libfoo.dylib"))
            result = package.prepare_artifact(source, bundled, platform_candidate=first)
            copied = json.loads((destination / "manifests/abcd.json").read_text())
            self.assertEqual(copied["components"]["ledger"], package.sha256(destination / "native/ledger"))
            self.assertEqual(copied["components"]["checkpoint"], original_sha)
            self.assertEqual(copied["platform_candidate"], manifest["platform_candidate"])
            self.assertEqual(result["files"]["runtime/platform_macos_first/manifests/abcd.json"]["kind"], "derived_manifest")
            with self.assertRaisesRegex(RuntimeError, "Unselected platform experiment"):
                package.prepare_artifact(source, bundled)
            self.assertEqual(package.prepare_artifact(source, bundled, platform_candidate=first), result)

    def test_missing_or_mutated_source_is_not_declared_equivalent(self):
        with tempfile.TemporaryDirectory() as directory:
            source, bundled = Path(directory) / "source", Path(directory) / "bundle"
            source.mkdir(); bundled.mkdir()
            (source / "runtime.py").write_text("original")
            with self.assertRaisesRegex(RuntimeError, "Missing bundled"):
                package.prepare_artifact(source, bundled)
            (bundled / "runtime.py").write_text("modified")
            with self.assertRaisesRegex(RuntimeError, "Unexpected mutation"):
                package.prepare_artifact(source, bundled)

    def test_outer_signing_preserves_and_rechecks_native_and_model_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            source, bundled = Path(directory) / "source", Path(directory) / "bundle"
            source.mkdir(); bundled.mkdir()
            (source / "ledger").write_bytes(macho("/old/libfoo.dylib"))
            (bundled / "ledger").write_bytes(macho("@rpath/libfoo.dylib"))
            for folder in (source, bundled):
                (folder / "checkpoint.pt").write_bytes(b"verified checkpoint")
            mapping = package.prepare_artifact(source, bundled)
            with patch.object(sys, "platform", "darwin"), patch.object(package.subprocess, "run") as run:
                self.assertEqual(package.seal_candidate(bundled, source, bundled, mapping), 2)
                commands = [call.args[0] for call in run.call_args_list]
                self.assertEqual(commands[0], ["/usr/bin/codesign", "--force", "--sign", "-", str(bundled)])
                self.assertIn("--deep", commands[1])
                for filename in ("ledger", "checkpoint.pt"):
                    target = bundled / filename
                    original = target.read_bytes()
                    target.write_bytes(original + b"modified after signing")
                    with self.assertRaisesRegex(RuntimeError, "changed after preparation or signing"):
                        package.verify_packaged_payload(source, bundled, mapping)
                    target.write_bytes(original)

    def test_native_code_changes_and_unsupported_formats_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source, bundled = Path(directory) / "source", Path(directory) / "bundle"
            source.mkdir(); bundled.mkdir()
            (source / "ledger").write_bytes(macho("/old/libfoo.dylib"))
            (bundled / "ledger").write_bytes(macho("@rpath/libfoo.dylib", b"evil"))
            with self.assertRaisesRegex(RuntimeError, "Native code or data changed"):
                package.prepare_artifact(source, bundled)
            (source / "ledger").write_bytes(b"MZoriginal")
            (bundled / "ledger").write_bytes(b"MZchanged")
            with self.assertRaisesRegex(RuntimeError, "no verified relocation rule"):
                package.prepare_artifact(source, bundled)
            (source / "ledger").write_bytes(b"\xcf\xfa\xed\xfeoriginal")
            (bundled / "ledger").write_bytes(b"\xcf\xfa\xed\xfechanged")
            with self.assertRaisesRegex(RuntimeError, "Truncated Mach-O"):
                package.prepare_artifact(source, bundled)

    def test_loader_evidence_rejects_developer_libraries_and_empty_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            log = base / "dyld.log"
            bundle = base / "Moved Studio.app"
            included = f"dyld[41]: <DEAD-BEEF> {bundle}/Contents/MacOS/CellGenesisWorker\n"
            log.write_text(included + "dyld[41]: <CAFE-FEED> /usr/lib/libSystem.B.dylib\n")
            self.assertEqual(package.check_loaded_macos_images(log, bundle), 2)
            log.write_text(included + "dyld[41]: <CAFE-FEED> /opt/homebrew/lib/external.dylib\n")
            with self.assertRaisesRegex(RuntimeError, "outside this App"):
                package.check_loaded_macos_images(log, bundle)
            log.write_text("")
            with self.assertRaisesRegex(RuntimeError, "No relocated App"):
                package.check_loaded_macos_images(log, bundle)

    def test_monitor_checkpoint_runs_only_matching_packaged_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            shipped = base / "bundle/algorithms/FullPipeline/engine/scripts"
            session = base / "session with spaces"
            saved = session / "engine/source_snapshot/C++/scripts"
            for folder in (shipped, saved):
                folder.mkdir(parents=True)
                (folder / "assisted_pipeline.py").write_text("pass")
                (folder / "helper.py").write_text("pass")
                shutil.copyfile(ROOT / "algorithms/FullPipeline/engine/scripts/assisted_run_layout.py",
                                folder / "assisted_run_layout.py")
            with patch.object(launcher, "bundle_roots", return_value=(base / "bundle",)), \
                 patch.dict(os.environ, {"CELLUNIVERSE_STUDIO_SESSION_DIR": str(session)}):
                self.assertTrue(launcher._monitor_script((saved / "assisted_pipeline.py").resolve()))
                (session / "Run setup.json").write_text("{}")
                (session / "engine").rename(session / "Algorithm snapshot")
                saved = session / "Algorithm snapshot/source_snapshot/C++/scripts"
                self.assertTrue(launcher._monitor_script((saved / "assisted_pipeline.py").resolve()))
                (saved / "helper.py").write_text("modified")
                with self.assertRaises(ValueError):
                    launcher._monitor_script((saved / "assisted_pipeline.py").resolve())
                (saved / "helper.py").write_text("pass")
                (saved / "unshipped.py").touch()
                with self.assertRaises(ValueError):
                    launcher._monitor_script((saved / "assisted_pipeline.py").resolve())

    def test_worker_preserves_script_arguments_and_legacy_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "model script.py"
            script.write_text("pass")
            with patch.object(launcher.runpy, "run_path") as run, patch.object(sys, "argv", list(sys.argv)), patch.object(sys, "path", list(sys.path)):
                launcher.run_worker(["-E", "-B", str(script), "--request", "space and 'quotes'.json"], root)
                self.assertEqual(sys.argv, [str(script.resolve()), "--request", "space and 'quotes'.json"])
                run.assert_called_once_with(str(script.resolve()), run_name="__main__")

    def test_frozen_worker_initializes_runtime_before_script_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "algorithm.py"
            script.write_text("pass")
            calls = []
            with patch.object(sys, "frozen", True, create=True), patch.object(sys, "argv", list(sys.argv)), patch.object(sys, "path", list(sys.path)), patch.object(launcher, "self_test", side_effect=lambda root: calls.append("initialize")), patch.object(launcher.runpy, "run_path", side_effect=lambda *a, **k: calls.append("algorithm")):
                launcher.run_worker([str(script)], root)
            self.assertEqual(calls, ["initialize", "algorithm"])

    def test_reference_gt_verification_is_opt_in_not_worker_warmup(self):
        import inspect
        self.assertIs(inspect.signature(launcher.self_test).parameters["include_reference_gt"].default, False)
        with patch.object(sys, "argv", ["worker", "--studio-self-test"]), \
             patch.object(launcher, "configure_frozen_environment"), \
             patch.object(launcher, "algorithm_root", return_value=Path("algorithms")), \
             patch.object(launcher, "self_test", return_value={"status": "passed"}) as probe:
            self.assertEqual(launcher.main(), 0)
        probe.assert_called_once_with(Path("algorithms"), include_reference_gt=True)

    def test_worker_rejects_external_scripts_and_inline_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "algorithms"
            root.mkdir()
            other = Path(directory) / "outside.py"
            other.write_text("pass")
            for arguments in (["-E", "-B", "-c", "print(1)"], [str(other)]):
                with self.assertRaises(ValueError):
                    launcher.run_worker(arguments, root)
            link = root / "linked.py"
            try:
                link.symlink_to(other)
            except OSError:
                return  # Windows symlinks need developer mode or privilege.
            with self.assertRaises(ValueError):
                launcher.run_worker([str(link)], root)

    def test_worker_does_not_swallow_algorithm_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "fail.py"
            script.write_text("raise SystemExit(7)")
            with patch.object(sys, "argv", list(sys.argv)), patch.object(sys, "path", list(sys.path)):
                with self.assertRaises(SystemExit) as error:
                    launcher.run_worker(["--studio-python", str(script)], Path(directory))
            self.assertEqual(error.exception.code, 7)


if __name__ == "__main__":
    unittest.main()
