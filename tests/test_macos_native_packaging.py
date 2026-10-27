"""Native dependencies must not be silently replaced by Python wheel libraries."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import subprocess
from unittest.mock import patch
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('studio_native_packaging_test', ROOT / 'packaging/macos_native.py')
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
try:
    import PyInstaller.depend.bindepend as dependency_scan
except ImportError:
    dependency_scan = None


@pytest.mark.parametrize("fails", [False, True])
def test_swift_scratch_uses_ascii_alias_but_writes_to_selected_volume(tmp_path, fails):
    workspace = tmp_path / "build_🦠"
    observed = []
    def compile_command(command, *, env, check):
        alias = Path(env["TMPDIR"])
        assert str(alias).isascii()
        assert alias.samefile(workspace / "temp")
        (alias / "compiler-output").write_text("temporary object")
        observed.append(alias)
        if fails:
            raise subprocess.CalledProcessError(1, command)
    with patch.object(native.subprocess, "run", side_effect=compile_command):
        if fails:
            with pytest.raises(subprocess.CalledProcessError):
                native.build_growing_glass_bridge(ROOT, workspace)
        else:
            native.build_growing_glass_bridge(ROOT, workspace)
    assert (workspace / "temp/compiler-output").read_text() == "temporary object"
    assert not observed[0].exists(), "Compiler exit must clean only the local alias"


@unittest.skipIf(dependency_scan is None, 'Packaging environment requires PyInstaller')
class NativeIsolationTests(unittest.TestCase):
    def test_native_library_is_distinct_from_equal_named_python_library(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            source = base / 'source'
            source.mkdir()
            engine = source / 'engine'
            engine.write_bytes(b'original algorithm')
            library = base / 'brew/libtiff.6.dylib'
            library.parent.mkdir(); library.write_bytes(b'native TIFF version')
            bundle = base / 'Studio.app'
            root = bundle / 'Contents/Frameworks/algorithms/CellLumen'
            root.mkdir(parents=True)
            (bundle / 'Contents/Resources').mkdir()
            wheel = bundle / 'Contents/Frameworks/cv2/libtiff.6.dylib'
            wheel.parent.mkdir(); wheel.write_bytes(b'python TIFF version')
            def imports(path):
                return {(str(library), str(library))} if Path(path) == engine else set()
            def command(argv, **kwargs):
                return SimpleNamespace(returncode=0, stdout='', stderr='')
            with patch.object(dependency_scan, 'get_imports', side_effect=imports), patch.object(native.subprocess, 'run', side_effect=command) as run:
                receipt = native.isolate_native_dependencies(bundle, source, root, [engine])
            isolated = bundle / 'Contents/Frameworks/CellLumenLibraries/libtiff.6.dylib'
            self.assertEqual(isolated.read_bytes(), library.read_bytes())
            self.assertEqual(wheel.read_bytes(), b'python TIFF version')
            self.assertEqual(len(receipt), 2)
            changes = [call.args[0] for call in run.call_args_list if call.args[0][0].endswith('install_name_tool')]
            self.assertTrue(any('@loader_path/../../CellLumenLibraries/libtiff.6.dylib' in argv for argv in changes))

    def test_conflicting_native_versions_stop_before_copying(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            source = base / 'source'; source.mkdir()
            engines = [source / name for name in ('first', 'second')]
            libraries = [base / name / 'libsame.dylib' for name in ('a', 'b')]
            for index, (engine, library) in enumerate(zip(engines, libraries)):
                engine.write_bytes(b'engine'); library.parent.mkdir(); library.write_bytes(str(index).encode())
            def imports(path):
                if Path(path) in engines:
                    library = libraries[engines.index(Path(path))]
                    return {(str(library), str(library))}
                return set()
            with patch.object(dependency_scan, 'get_imports', side_effect=imports):
                with self.assertRaisesRegex(RuntimeError, 'conflicting library names'):
                    native.isolate_native_dependencies(base / 'App', source, base / 'bundled', engines)
            self.assertFalse((base / 'bundled').exists())
