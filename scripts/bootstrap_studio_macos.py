#!/usr/bin/env python3
"""Prepare a private build environment; never pip-install into a user's Python.

The command wrapper supplies Python 3.12 through Homebrew on a fresh Mac. An
explicit --python and the maintainer's verified shared environment are checked,
not modified. A chosen build root owns all new environments and pip caches.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAINTAINER_ROOT = Path('/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld')
ENV_NAME = 'Python_3.12_Studio_And_Algorithms'


def run(command, **kwargs):
    print('+ ' + ' '.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def validate_platform():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise RuntimeError('This release requires an Apple Silicon Mac running natively (not Intel or Rosetta).')
    if int(platform.mac_ver()[0].split('.')[0]) < 26:
        raise RuntimeError('This release requires macOS 26 or newer for its native glass UI.')
    sdk = run(['/usr/bin/xcrun', '--sdk', 'macosx', '--show-sdk-version'], capture_output=True, text=True).stdout.strip()
    if int(sdk.split('.')[0]) < 26:
        raise RuntimeError('Install Xcode or Command Line Tools with the macOS 26 SDK, then rerun.')


def validate_root(path):
    path = path.expanduser().absolute()
    if path.parts[:2] == ('/', 'Volumes') and not Path(*path.parts[:3]).is_mount():
        raise RuntimeError('The selected build volume is not mounted. Reconnect it; no local disk fallback is used.')
    if not path.is_dir():
        raise RuntimeError('Choose an existing dedicated build folder outside the checkout.')
    path = path.resolve()
    if path == Path('/') or path.is_relative_to(ROOT) or ROOT.is_relative_to(path):
        raise RuntimeError('Build resources must be outside the source checkout in a dedicated folder.')
    return path



def native_dependency_module():
    # Reuse the existing read-only dyld resolver, including inherited LC_RPATH.
    name = 'studio_bootstrap_native_dependencies'
    if name not in sys.modules:
        path = Path(__file__).resolve().parent / 'bundle_macos_native.py'
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def audit_native_libraries():
    """Resolve the complete library graph; never copy, rewrite or rebind it."""
    algorithm = ROOT / 'algorithms/CellLumen'
    manifest = json.loads((algorithm / 'portable_releases_manifest.json').read_text())
    paths = [algorithm / name for name in manifest['files']]
    paths.extend(algorithm / 'build' / name for name in ('celluniverse', 'standalone_candidate_ledger_audit'))
    native = native_dependency_module()
    tools = native.MachOTools()
    missing = set()
    checked = set()
    for path in paths:
        if not path.resolve().is_relative_to(algorithm.resolve()) or not path.is_file():
            continue  # The resource check reports missing assets separately.
        with path.open('rb') as source:
            magic = source.read(4)
        if magic not in (b'\xcf\xfa\xed\xfe', b'\xce\xfa\xed\xfe', b'\xca\xfe\xba\xbe'):
            continue
        try:
            # discover() is explicitly read-only; the unused destination only
            # lets its planner detect conflicting dependency names as well.
            plans = native.NativeDependencyBundler(path, algorithm / '.preflight-not-created', tools=tools).discover()
            checked.update(str(plan.source.resolve()) for plan in plans)
        except native.BundleError as exc:
            missing.add(str(exc))
    if missing:
        raise RuntimeError('The shipped C++ backends have unresolved native libraries:\n' + '\n'.join(sorted(missing)) +
                           '\nPython opencv-python cannot replace these libraries. Install the matching native versions; '
                           'do not rename another dylib or change saved preset hashes.')
    return len(checked)


def build_command(python, root, mode, output=None):
    command = [str(python), '-B', str(ROOT / 'scripts/build_studio_macos.py'),
               '--python', str(python), '--build-root', str(root), '--mode', mode]
    if output:
        command += ['--output', str(output)]
    if mode == 'local':
        command.append('--install')
    return command


def prepare(root, supplied_python=None):
    root = validate_root(root)
    resources = root / 'Required_Build_Resources'
    shared = resources / ENV_NAME / 'bin/python'
    if supplied_python is not None or root == MAINTAINER_ROOT:
        # Never update the known working environment or any user-selected one.
        python = Path(supplied_python).expanduser().absolute() if supplied_python else shared
        if not python.is_file():
            raise RuntimeError('Selected Python is missing. Reconnect the shared environment or pass --python.')
    else:
        brew = shutil.which('brew') or ('/opt/homebrew/bin/brew' if Path('/opt/homebrew/bin/brew').is_file() else None)
        if not brew:
            raise RuntimeError('Install Homebrew from https://brew.sh once, then rerun. Studio will install Python and required packages automatically.')
        resources.mkdir(exist_ok=True)
        cache = resources / 'bootstrap_cache'
        cache.mkdir(exist_ok=True)
        scratch = cache / 'temp'
        scratch.mkdir(exist_ok=True)
        env = dict(os.environ, TMPDIR=str(scratch), HOMEBREW_TEMP=str(scratch),
                   HOMEBREW_CACHE=str(cache / 'homebrew'), PIP_CACHE_DIR=str(cache / 'pip'),
                   PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
        # Python cv2 wheels do not supply the dylibs used by the pinned C++ backends.
        run([brew, 'install', 'python@3.12', 'opencv', 'libomp', 'cmake'], env=env)
        prefix = run([brew, '--prefix', 'python@3.12'], env=env, capture_output=True, text=True).stdout.strip()
        base = Path(prefix) / 'bin/python3.12'
        if not shared.is_file():
            run([base, '-m', 'venv', resources / ENV_NAME], env=env)
        python = shared
        dependency_hash = hashlib.sha256((ROOT / 'pyproject.toml').read_bytes()).hexdigest()
        receipt = resources / 'studio_python_dependencies.json'
        try:
            previous = json.loads(receipt.read_text())
        except (OSError, ValueError):
            previous = {}
        if previous.get('pyproject_sha256') != dependency_hash:
            run([python, '-m', 'pip', 'install', '--upgrade', 'pip'], env=env)
            run([python, '-m', 'pip', 'install', str(ROOT) + '[g2,packaging]'], env=env)
            run([python, '-m', 'pip', 'check'], env=env)
            receipt.write_text(json.dumps({'pyproject_sha256': dependency_hash,
                                          'python': str(python)}, indent=2) + '\n')
    # Detect missing imports, incompatible native binaries and missing model files
    # before building a large bundle. Neither check changes any preset binding.
    run([python, '-B', ROOT / 'scripts/setup_standalone.py', '--check'])
    run([python, '-c', 'import PyInstaller, PIL; import importlib.metadata as m; m.version("pip-licenses")'])
    audit_native_libraries()
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-root', type=Path, required=True)
    parser.add_argument('--python', type=Path, help='Use a complete existing environment without changing it')
    parser.add_argument('--mode', choices=('local', 'standalone'), default='local')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    validate_platform()
    python = prepare(args.build_root, args.python)
    run(build_command(python, args.build_root, args.mode, args.output))


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))
