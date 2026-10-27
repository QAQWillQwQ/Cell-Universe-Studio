from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("studio_windows_build", ROOT / "scripts/build_windows.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def pe(machine=0x8664):
    return b"MZ" + bytes(58) + struct.pack("<I", 64) + b"PE\0\0" + struct.pack("<H", machine)


class WindowsBuildTests(unittest.TestCase):
    def test_both_primary_presets_are_required_before_packaging(self):
        with self.assertRaisesRegex(RuntimeError, 'preset copies are missing'):
            build.require_primary_presets({'candidates': {build.PRIMARY_PRESETS[1]: 'G2 only'}})
        self.assertEqual(build.require_primary_presets({
            'candidates': dict.fromkeys(build.PRIMARY_PRESETS, 'generated Windows YAML')
        }), list(build.PRIMARY_PRESETS))

    def test_no_cross_compile_claim(self):
        if sys.platform == "win32":
            self.skipTest("Runs on the actual target")
        with self.assertRaisesRegex(RuntimeError, "native Windows"):
            build.build(None)

    def test_output_stays_out_of_source_and_dist(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory) / "repo"
            repo.mkdir()
            for output in (repo, repo.parent, repo / "Dist/work", repo / "src/build", repo / ".git/build"):
                with self.assertRaises(ValueError):
                    build.safe_output(output, repo)
            self.assertEqual(build.safe_output(repo / "output/windows", repo), (repo / "output/windows").resolve())

    def test_long_path_probe_cleans_only_its_temporary_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "keep.txt"
            existing.write_text("keep")
            build.check_long_paths(root)
            self.assertEqual(list(root.iterdir()), [existing])

    def test_environment_removes_external_python_qt_and_algorithm_choices(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = build.build_environment(Path(directory), {
                "Path": "compiler", "PYTHONHOME": "bad", "pythonpath": "bad", "QT_QPA_PLATFORM": "bad",
                "QML2_IMPORT_PATH": "bad", "CELL_GENESIS_CPP_ROOT": "external", "CONDA_PREFIX": "kept-but-not-used"})
            self.assertEqual(environment["Path"], "compiler")
            self.assertNotIn("PYTHONHOME", environment)
            self.assertNotIn("pythonpath", environment)
            self.assertNotIn("QT_QPA_PLATFORM", environment)
            self.assertNotIn("CELL_GENESIS_CPP_ROOT", environment)
            self.assertEqual(environment["PYTHONUTF8"], "1")
            self.assertTrue(Path(environment["TEMP"]).is_dir())
            self.assertNotEqual(environment["PYTHONPATH"], "bad")

    def layout(self, root):
        release, stage, crt = (root / name for name in ("Release", "stage", "CRT"))
        for folder in (release, crt):
            folder.mkdir()
        for name in build.EXES + ("opencv_core.dll",):
            (release / name).write_bytes(pe())
        (crt / "msvcp140.dll").write_bytes(pe())
        return release, stage, crt

    def test_stage_includes_crt_and_opencv_and_keeps_source_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "space and cells"
            root.mkdir()
            release, stage, crt = self.layout(root)
            report = build.stage_native(release, stage, crt)
            self.assertEqual(len(report["files"]), 4)
            self.assertEqual((stage / "msvcp140.dll").read_bytes(), (crt / "msvcp140.dll").read_bytes())
            self.assertTrue((stage / "windows_stage.json").is_file())

    def test_stage_rejects_wrong_architecture_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            release, stage, crt = self.layout(Path(directory))
            (crt / "msvcp140.dll").write_bytes(pe(0xAA64))
            with self.assertRaisesRegex(RuntimeError, "x64 PE"):
                build.stage_native(release, stage, crt)
            self.assertFalse(stage.exists())

    def test_stage_rejects_stale_dll_without_deleting(self):
        with tempfile.TemporaryDirectory() as directory:
            release, stage, crt = self.layout(Path(directory))
            stage.mkdir()
            old = stage / "stale.dll"
            old.write_bytes(b"preserve")
            with self.assertRaisesRegex(RuntimeError, "Unexpected old DLL"):
                build.stage_native(release, stage, crt)
            self.assertEqual(old.read_bytes(), b"preserve")

    def test_stage_rejects_missing_app_local_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release, stage = root / "Release", root / "stage"
            release.mkdir()
            with self.assertRaisesRegex(RuntimeError, "redistributable"):
                build.stage_native(release, stage, root / "missing")

    def test_crt_selects_highest_numeric_version_not_lexical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for version in ("14.9.1", "14.44.2", "14.40.5"):
                (root / f"VC/Redist/MSVC/{version}/x64/Microsoft.VC143.CRT").mkdir(parents=True)
            self.assertIn("14.44.2", str(build.find_crt(root)))

    def test_latest_changes_only_after_both_gates_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            repo, output = Path(directory) / "repo", Path(directory) / "attempt"
            latest = repo / "output/windows/latest.json"
            latest.parent.mkdir(parents=True)
            latest.write_text('{"previous": true}')
            package, probe = output / "package/package_report.json", output / "runtime-probe/report.json"
            package.parent.mkdir(parents=True)
            probe.parent.mkdir(parents=True)
            package.write_text('{"status":"completed"}')
            probe.write_text('{"passed":false}')
            with self.assertRaisesRegex(RuntimeError, "did not pass"):
                build.publish_latest(repo, output, {})
            self.assertEqual(json.loads(latest.read_text()), {"previous": True})
            probe.write_text('{"passed":true,"real_detection_acceptance":"pending"}')
            exe = output / "package/dist/Cell Universe Studio/Cell Universe Studio.exe"
            exe.parent.mkdir(parents=True)
            exe.write_bytes(pe())
            self.assertEqual(build.publish_latest(repo, output, {"source": {"studio": "abc"}}), exe)
            receipt = json.loads(latest.read_text())
            self.assertEqual(receipt["gui_acceptance"], "pending_user_test")
            self.assertEqual(receipt["real_detection_acceptance"], "pending")
            self.assertIs(receipt["production_eligible"], False)

    def test_failed_command_stops_and_keeps_log(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            runner = build.Runner(output, dict(os.environ))
            with self.assertRaisesRegex(RuntimeError, "failed"):
                runner.run("failing-step", [sys.executable, "-c", "print('saved reason'); raise SystemExit(7)"])
            self.assertIn("saved reason", (output / "failing-step.log").read_text())
            self.assertEqual(runner.steps[0]["exit_code"], 7)
            self.assertIs(runner.steps[0]["passed"], False)

    def test_pipeline_selects_built_candidate_and_publishes_only_after_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            repo, output, vs, vcpkg = (root / name for name in ("repo", "output", "VS", "vcpkg"))
            repo.mkdir()
            (repo / "algorithms/CellLumen").mkdir(parents=True)
            crt = vs / "VC/Redist/MSVC/14.44.2/x64/Microsoft.VC143.CRT"
            crt.mkdir(parents=True)
            (crt / "msvcp140.dll").write_bytes(pe())
            commands = []

            class FakeRunner:
                def __init__(self, attempt, environment):
                    self.output, self.steps = attempt, []

                def run(self, name, command):
                    commands.append((name, command))
                    self.steps.append({"step": name, "passed": True})
                    if name == "native-build":
                        release = self.output / "native/Release"
                        release.mkdir(parents=True)
                        for filename in build.EXES + ("opencv_core.dll",):
                            (release / filename).write_bytes(pe())
                    if name == "package":
                        package = self.output / "package"
                        exe = package / "dist/Cell Universe Studio/Cell Universe Studio.exe"
                        exe.parent.mkdir(parents=True)
                        exe.write_bytes(pe())
                        (package / "package_report.json").write_text('{"status":"completed"}')
                    if name == "runtime-check":
                        self_outer.assertFalse((repo / "output/windows/latest.json").exists())
                        probe = self.output / "runtime-probe"
                        probe.mkdir()
                        (probe / "report.json").write_text('{"passed":true,"real_detection_acceptance":"pending"}')

            self_outer = self
            selected = repo / "algorithms/CellLumen/runtime/platform_windows_x86_64_fixture"
            prepare = mock.Mock(return_value={"directory": str(selected),
                                             "candidates": dict.fromkeys(build.PRIMARY_PRESETS, 'generated Windows YAML')})
            args = SimpleNamespace(output_root=output, vcpkg_root=vcpkg, visual_studio=vs, jobs=2, acceptance_manifest=None)
            with mock.patch.object(build, "ROOT", repo), mock.patch.object(build, "Runner", FakeRunner), \
                 mock.patch.object(build.sys, "platform", "win32"), mock.patch.object(build.sys, "version_info", (3, 11)), \
                 mock.patch.object(build.platform, "machine", return_value="AMD64"), \
                 mock.patch.object(build.shutil, "disk_usage", return_value=SimpleNamespace(free=40 * 1024 ** 3)), \
                 mock.patch.object(build.subprocess, "check_output", return_value="abc123\n"), \
                 mock.patch.dict(sys.modules, {"prepare_platform_presets": SimpleNamespace(prepare=prepare)}):
                executable = build.build(args)
            self.assertTrue(executable.is_file())
            package_command = dict(commands)["package"]
            self.assertEqual(package_command[-2:], ["--platform-candidate", str(selected)])
            self.assertIn("runtime/platform_windows_x86_64_fixture", dict(commands)["runtime-check"])
            self.assertLess([name for name, _ in commands].index("native-tests"), [name for name, _ in commands].index("package"))
            self.assertIs(prepare.call_args.args[1].is_file(), True)
            receipt = json.loads((repo / "output/windows/latest.json").read_text())
            self.assertEqual(receipt["real_detection_acceptance"], "pending")

    def test_entry_points_and_bootstrap_keep_safety_contract(self):
        script = (ROOT / "scripts/build_windows.ps1").read_text()
        self.assertIn("CPU Torch, no CUDA", script)
        self.assertIn("https://github.com/microsoft/vcpkg.git", script)
        self.assertIn("Type YES to allow", script)
        self.assertIn("--includeRecommended", script)
        self.assertIn("struct.calcsize('P')", script)  # safe under PS 5.1 native quoting
        self.assertIn("[IO.FileShare]::None", script)
        self.assertIn("algorithms/** -text", (ROOT / ".gitattributes").read_text())
        self.assertNotIn("Set-ExecutionPolicy", script)
        self.assertNotIn("Remove-Item", script)
        self.assertNotIn("git pull", script)
        self.assertIn("$DatasetReadCases", script)
        self.assertIn("--dataset-cases", script)
        for name in ("Build Studio Windows.cmd", "Run Studio Windows.cmd"):
            self.assertIn("%~dp0", (ROOT / name).read_text())


if __name__ == "__main__":
    unittest.main()
