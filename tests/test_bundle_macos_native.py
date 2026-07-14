from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.bundle_macos_native import (
    BundleError,
    MachOInfo,
    NativeDependencyBundler,
    RunPath,
    build_argument_parser,
    parse_otool_dependencies,
    parse_otool_install_ids,
    parse_otool_rpaths,
    resolve_dependency_reference,
    verify_native_bundle,
)


class FakeMachOTools:
    def __init__(self, info_by_path: dict[Path, MachOInfo]) -> None:
        self.info_by_path = {
            path.resolve(): info for path, info in info_by_path.items()
        }
        self.rewrite_calls: list[dict[str, object]] = []

    def inspect(self, image_path: Path) -> MachOInfo:
        return self.info_by_path[image_path.resolve()]

    def rewrite(
        self,
        image_path: Path,
        *,
        changes,
        install_id,
        delete_rpaths,
        add_rpath,
    ) -> None:
        self.rewrite_calls.append(
            {
                "image_path": image_path,
                "changes": tuple(changes),
                "install_id": install_id,
                "delete_rpaths": tuple(delete_rpaths),
                "add_rpath": add_rpath,
            }
        )


class OtoolParsingTests(unittest.TestCase):
    def test_parses_dependencies_with_spaces_and_multiple_architectures(self) -> None:
        output = """
/tmp/Cell Lumen (architecture arm64):
    @rpath/lib Cell.dylib (compatibility version 1.0.0, current version 1.2.0)
    /usr/lib/libc++.1.dylib (compatibility version 1.0.0, current version 1700.255.0)
/tmp/Cell Lumen (architecture x86_64):
    @rpath/lib Cell.dylib (compatibility version 1.0.0, current version 1.2.0)
"""
        self.assertEqual(
            parse_otool_dependencies(output),
            ("@rpath/lib Cell.dylib", "/usr/lib/libc++.1.dylib"),
        )

    def test_parses_install_ids_and_rpaths_from_fat_binary_output(self) -> None:
        install_id_output = """
/tmp/libCell.dylib (architecture arm64):
@rpath/libCell.dylib
/tmp/libCell.dylib (architecture x86_64):
@rpath/libCell.dylib
"""
        load_commands = """
Load command 10
          cmd LC_RPATH
      cmdsize 48
         path /opt/homebrew/lib (offset 12)
Load command 11
          cmd LC_LOAD_DYLIB
Load command 12
          cmd LC_RPATH
      cmdsize 56
         path @loader_path/My Libraries (offset 12)
"""
        self.assertEqual(
            parse_otool_install_ids(install_id_output),
            ("@rpath/libCell.dylib",),
        )
        self.assertEqual(
            parse_otool_rpaths(load_commands),
            ("/opt/homebrew/lib", "@loader_path/My Libraries"),
        )


class NativeDependencyBundlerTests(unittest.TestCase):
    def test_resolves_rpath_relative_to_the_image_that_owns_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "App" / "Contents" / "MacOS" / "CellLumen"
            owner = root / "native" / "libParent.dylib"
            dependency = root / "native" / "deps" / "libChild.dylib"
            executable.parent.mkdir(parents=True)
            owner.parent.mkdir(parents=True, exist_ok=True)
            dependency.parent.mkdir()
            executable.touch()
            owner.touch()
            dependency.touch()

            resolved = resolve_dependency_reference(
                "@rpath/libChild.dylib",
                loader_path=executable,
                executable_path=executable,
                run_paths=(RunPath("@loader_path/deps", owner),),
            )

            self.assertEqual(resolved, dependency)

    def test_discovers_recursive_dependencies_and_rewrites_external_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "App.app" / "Contents" / "MacOS" / "CellLumen"
            frameworks = root / "App.app" / "Contents" / "Frameworks"
            library_a = root / "build" / "libA.dylib"
            library_b = root / "build" / "libB.dylib"
            for path in (executable, library_a, library_b):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(path.name.encode())

            tools = FakeMachOTools(
                {
                    executable: MachOInfo(
                        dependencies=(str(library_a), "/usr/lib/libc++.1.dylib"),
                        rpaths=("/opt/homebrew/lib",),
                    ),
                    library_a: MachOInfo(
                        dependencies=(str(library_a), str(library_b)),
                        rpaths=("/opt/homebrew/lib",),
                        install_ids=(str(library_a),),
                    ),
                    library_b: MachOInfo(
                        dependencies=("/usr/lib/libSystem.B.dylib",),
                        install_ids=(str(library_b),),
                    ),
                }
            )

            result = NativeDependencyBundler(
                executable,
                frameworks,
                tools=tools,
            ).bundle(verify=False)

            self.assertEqual(
                {path.name for path in result.copied_libraries},
                {"libA.dylib", "libB.dylib"},
            )
            self.assertEqual((frameworks / "libA.dylib").read_bytes(), b"libA.dylib")
            self.assertEqual((frameworks / "libB.dylib").read_bytes(), b"libB.dylib")
            root_call = next(
                call for call in tools.rewrite_calls if call["image_path"] == executable
            )
            self.assertEqual(
                root_call["changes"],
                ((str(library_a), "@rpath/libA.dylib"),),
            )
            self.assertEqual(root_call["delete_rpaths"], ("/opt/homebrew/lib",))
            self.assertEqual(
                root_call["add_rpath"], "@executable_path/../Frameworks"
            )
            library_a_call = next(
                call
                for call in tools.rewrite_calls
                if Path(call["image_path"]).name == "libA.dylib"
            )
            self.assertEqual(library_a_call["install_id"], "@rpath/libA.dylib")
            self.assertEqual(
                library_a_call["changes"],
                ((str(library_b), "@rpath/libB.dylib"),),
            )

    def test_rejects_two_different_libraries_with_the_same_basename(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "MacOS" / "CellLumen"
            first = root / "first" / "libSame.dylib"
            second = root / "second" / "libSame.dylib"
            for path in (executable, first, second):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            tools = FakeMachOTools(
                {
                    executable: MachOInfo((str(first), str(second))),
                    first: MachOInfo(()),
                    second: MachOInfo(()),
                }
            )
            bundler = NativeDependencyBundler(
                executable,
                root / "Frameworks",
                tools=tools,
            )

            with self.assertRaisesRegex(BundleError, "two different files"):
                bundler.discover()

    def test_verifier_accepts_only_system_and_frameworks_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "App.app" / "Contents" / "MacOS" / "CellLumen"
            frameworks = root / "App.app" / "Contents" / "Frameworks"
            library_a = frameworks / "libA.dylib"
            library_b = frameworks / "libB.dylib"
            for path in (executable, library_a, library_b):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            tools = FakeMachOTools(
                {
                    executable: MachOInfo(
                        ("@rpath/libA.dylib",),
                        ("@executable_path/../Frameworks",),
                    ),
                    library_a: MachOInfo(
                        ("@rpath/libB.dylib", "/usr/lib/libc++.1.dylib"),
                        ("@loader_path",),
                    ),
                    library_b: MachOInfo(("/usr/lib/libSystem.B.dylib",)),
                }
            )

            count = verify_native_bundle(executable, frameworks, tools=tools)

            self.assertEqual(count, 3)

    def test_verifier_rejects_external_non_system_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "App.app" / "Contents" / "MacOS" / "CellLumen"
            frameworks = root / "App.app" / "Contents" / "Frameworks"
            external = root / "homebrew" / "libExternal.dylib"
            for path in (executable, external):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            frameworks.mkdir(parents=True)
            tools = FakeMachOTools(
                {executable: MachOInfo((str(external),))}
            )

            with self.assertRaisesRegex(BundleError, "outside Frameworks"):
                verify_native_bundle(executable, frameworks, tools=tools)

    def test_cli_exposes_bundle_and_verify_commands(self) -> None:
        parser = build_argument_parser()
        bundle_args = parser.parse_args(
            [
                "bundle",
                "--executable",
                "/tmp/CellLumen",
                "--frameworks-dir",
                "/tmp/Frameworks",
            ]
        )
        verify_args = parser.parse_args(
            [
                "verify",
                "--executable",
                "/tmp/CellLumen",
                "--frameworks-dir",
                "/tmp/Frameworks",
            ]
        )
        self.assertEqual(bundle_args.command, "bundle")
        self.assertFalse(bundle_args.skip_verify)
        self.assertEqual(verify_args.command, "verify")


if __name__ == "__main__":
    unittest.main()
