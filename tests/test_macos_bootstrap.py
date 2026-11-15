"""Fresh-machine bootstrap plans; no downloads or dependency changes in tests."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('mac_bootstrap', Path(__file__).resolve().parents[1] / 'scripts/bootstrap_studio_macos.py')
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


class MacBootstrapTests(unittest.TestCase):
    def test_both_modes_pass_explicit_environment_and_storage(self):
        for mode in ('local', 'standalone'):
            command = bootstrap.build_command(Path('/chosen/python'), Path('/external/builds'), mode)
            self.assertEqual(command[command.index('--python') + 1], '/chosen/python')
            self.assertEqual(command[command.index('--build-root') + 1], '/external/builds')
            self.assertEqual(command[command.index('--mode') + 1], mode)
            self.assertEqual('--install' in command, mode == 'local')

    def test_existing_python_is_checked_without_installing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            python = root / 'python'; python.touch()
            with patch.object(bootstrap, 'run') as run, patch.object(bootstrap, 'audit_native_libraries'):
                self.assertEqual(bootstrap.prepare(root, python), python)
            self.assertTrue(any('--check' in list(map(str, call.args[0])) for call in run.call_args_list))
            self.assertFalse(any('install' in list(map(str, call.args[0])) for call in run.call_args_list))
            self.assertFalse((root / 'Required_Build_Resources').exists())

    def test_fresh_environment_installs_dependencies_and_reuses_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            calls = []
            def run(command, **kwargs):
                command = list(map(str, command)); calls.append(command)
                if 'env' in kwargs:
                    scratch = Path(kwargs['env']['TMPDIR'])
                    self.assertTrue(scratch.is_dir())
                    self.assertTrue(scratch.is_relative_to(root))
                    self.assertEqual(kwargs['env']['HOMEBREW_TEMP'], str(scratch))
                if '--prefix' in command:
                    return SimpleNamespace(stdout='/brew/python')
                if 'venv' in command:
                    python = Path(command[-1]) / 'bin/python'
                    python.parent.mkdir(parents=True); python.touch()
                return SimpleNamespace(stdout='')
            with patch.object(bootstrap.shutil, 'which', return_value='/brew/bin/brew'), \
                    patch.object(bootstrap, 'run', side_effect=run), patch.object(bootstrap, 'audit_native_libraries'):
                python = bootstrap.prepare(root)
                self.assertTrue(str(python).startswith(str(root / 'Required_Build_Resources')))
                self.assertTrue(any(command[-1].endswith('[g2,packaging]') for command in calls))
                self.assertIn(['/brew/bin/brew', 'install', 'python@3.12', 'opencv', 'libomp', 'cmake'], calls)
                calls.clear(); bootstrap.prepare(root)
                self.assertFalse(any('pip' in command for command in calls))

    def test_missing_mount_and_source_root_rejected(self):
        with patch.object(Path, 'is_mount', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'not mounted'):
                bootstrap.validate_root(bootstrap.MAINTAINER_ROOT)
        with self.assertRaisesRegex(RuntimeError, 'outside'):
            bootstrap.validate_root(bootstrap.ROOT)

    def test_platform_requires_supported_architecture_and_sdk(self):
        with patch.object(bootstrap.platform, 'system', return_value='Darwin'), \
                patch.object(bootstrap.platform, 'machine', return_value='x86_64'):
            with self.assertRaisesRegex(RuntimeError, 'Apple Silicon'):
                bootstrap.validate_platform()
        with patch.object(bootstrap.platform, 'system', return_value='Darwin'), \
                patch.object(bootstrap.platform, 'machine', return_value='arm64'), \
                patch.object(bootstrap.platform, 'mac_ver', return_value=('26.1', (), '')), \
                patch.object(bootstrap, 'run', return_value=SimpleNamespace(stdout='15.5')):
            with self.assertRaisesRegex(RuntimeError, 'SDK'):
                bootstrap.validate_platform()

    def test_transitive_native_dependencies_resolve_rpaths_without_writing(self):
        native = bootstrap.native_dependency_module()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve(); algorithms = root / 'algorithms/CellLumen'; algorithms.mkdir(parents=True)
            (algorithms / 'portable_releases_manifest.json').write_text(json.dumps({'files': {'backend': {}}}))
            exe = algorithms / 'backend'; exe.write_bytes(b'\xcf\xfa\xed\xfemacho')
            libraries = algorithms / 'libs'; libraries.mkdir()
            first = libraries / 'first.dylib'; first.touch()
            second = libraries / 'second.dylib'
            info = {
                exe: native.MachOInfo(('@rpath/first.dylib',), ('@executable_path/libs',)),
                first: native.MachOInfo(('@loader_path/second.dylib', '/usr/lib/libSystem.B.dylib')),
                second: native.MachOInfo(('/System/Library/system.dylib',)),
            }
            fake = SimpleNamespace(inspect=lambda path: info[path])
            with patch.object(bootstrap, 'ROOT', root), patch.object(native, 'MachOTools', return_value=fake):
                with self.assertRaisesRegex(RuntimeError, 'second.dylib'):
                    bootstrap.audit_native_libraries()
                self.assertFalse((algorithms / '.preflight-not-created').exists())
                second.touch()
                self.assertEqual(bootstrap.audit_native_libraries(), 3)
                self.assertEqual(exe.read_bytes(), b'\xcf\xfa\xed\xfemacho')

    def test_shell_mount_guard_precedes_cache_and_brew(self):
        command = (bootstrap.ROOT / 'Build Studio Mac.command').read_text()
        check = command.index('$(/sbin/mount)')
        self.assertLess(check, command.index('mkdir -p'))
        self.assertLess(check, command.index('install python@3.12'))
        self.assertIn('for attempt in 1 2 3', command[:check])
