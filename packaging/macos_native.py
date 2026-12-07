"""Keep C++ dependency versions separate from Python wheels with equal names."""
from pathlib import Path
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile


def clear_generated_bundle_metadata(bundle: Path) -> None:
    """Clear copied Finder attributes before signing a newly generated bundle.

    On exFAT, attributes are stored in ._* companions. Enumerate first since
    removing attributes can remove those companions during traversal. Never
    apply this to source assets or an already signed installation.
    """
    entries = [bundle, *bundle.rglob("*")]
    real_entries = [str(entry) for entry in entries if not entry.name.startswith("._")]
    # Python's os xattr helpers are Linux-only in the verified macOS runtime.
    # Batch explicit entries instead of recursive xattr traversal: clearing an
    # attribute may remove a ._* companion that a recursive walk already saw.
    for offset in range(0, len(real_entries), 128):
        subprocess.run(["/usr/bin/xattr", "-c", *real_entries[offset:offset + 128]],
                       check=True, capture_output=True, text=True)
    for entry in entries:
        if entry.name.startswith("._") and entry.is_file():
            entry.unlink()


def isolate_native_dependencies(bundle, algorithm_root, bundled_root, native_sources):
    from PyInstaller.depend.bindepend import get_imports
    destination = bundle / 'Contents/Frameworks/CellLumenLibraries'
    graph, locations, hashes = {}, {}, {}

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def visit(source, target=None):
        source = source.resolve()
        if source in graph:
            return
        hashes[source] = digest(source)
        locations[source] = target or destination / source.name
        graph[source] = []
        for name, resolved in sorted(get_imports(str(source))):
            if name.startswith(('/usr/lib/', '/System/Library/')):
                continue
            if resolved is None:
                raise RuntimeError(f'Unresolved native dependency: {source} -> {name}')
            dependency = Path(resolved).resolve()
            if str(dependency).startswith(('/usr/lib/', '/System/Library/')):
                continue
            graph[source].append((name, dependency))
            visit(dependency, destination / Path(name).name)

    for source in native_sources:
        visit(source, (bundled_root / source.relative_to(algorithm_root)).resolve())
    if len(set(locations.values())) != len(locations):
        raise RuntimeError('Native dependency closure has conflicting library names')
    if destination.exists():
        shutil.rmtree(destination)
    for source, target in locations.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        # Start from the verified original, so retries do not compound edits.
        target.unlink(missing_ok=True)
        shutil.copy2(source, target)
        target.chmod(target.stat().st_mode | 0o200)
    for source, target in locations.items():
        command = ['/usr/bin/install_name_tool']
        for name, dependency in graph[source]:
            command += ['-change', name, '@loader_path/' + os.path.relpath(locations[dependency], target.parent)]
        identity = subprocess.run(['/usr/bin/otool', '-D', str(target)], capture_output=True, text=True, check=True).stdout.splitlines()[1:]
        if any(line.strip() and not line.endswith(':') for line in identity):
            command += ['-id', '@rpath/' + target.name]
        if len(command) > 1:
            result = subprocess.run([*command, str(target)], capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f'Cannot relocate {source}: {result.stderr}')
        subprocess.run(['/usr/bin/codesign', '--force', '--sign', '-', str(target)], check=True, capture_output=True)
    receipt = [{'source': str(source), 'source_sha256': hashes[source],
                'bundled_path': str(target.relative_to(bundle)), 'bundled_sha256': digest(target)}
               for source, target in locations.items()]
    (bundle / 'Contents/Resources/native_dependency_versions.json').write_text(json.dumps(receipt, indent=2))
    return receipt

def build_glass_bridge(root: Path, workspace: Path) -> Path:
    """Compile the same UI bridge for local and standalone applications."""
    workspace.mkdir(parents=True, exist_ok=True)
    temporary = workspace / "temp"
    temporary.mkdir(exist_ok=True)
    env = dict(os.environ, TMPDIR=str(temporary), CLANG_MODULE_CACHE_PATH=str(workspace / "clang_cache"))
    bridge = workspace / "libCellGenesisGlass.dylib"
    subprocess.run(["/usr/bin/clang", "-dynamiclib", "-fobjc-arc", "-mmacosx-version-min=26.0",
                    "-framework", "AppKit", "-framework", "QuartzCore", "-framework", "ImageIO", "-Wl,-install_name,@rpath/libCellGenesisGlass.dylib",
                    str(root / "native/macos_glass_bridge.m"),
                    str(root / "native/macos_fault_location.c"), "-o", str(bridge)], env=env, check=True)
    return bridge


def build_growing_glass_bridge(root: Path, workspace: Path) -> Path:
    return _build_swift_bridge(root, workspace, "CellGenesisGrowingGlass", (
        "macos_growing_glass.swift", "macos_link_guide.swift",
        "macos_floating_glass.swift", "macos_floating_metrics.swift",
        "macos_home_layout.swift", "macos_home_glass.swift",
    ))


def build_scan_glass_bridge(root: Path, workspace: Path) -> Path:
    # The archived scan renderer has the same external symbols as handwriting.
    return _build_swift_bridge(root, workspace, "CellGenesisScanGlass", ("macos_scan_glass.swift",))


def _build_swift_bridge(root: Path, workspace: Path, module: str, sources: tuple[str, ...]) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    temporary = workspace / "temp"
    temporary.mkdir(exist_ok=True)
    cache = workspace / "clang_cache"
    env = dict(os.environ, TMPDIR=str(temporary), CLANG_MODULE_CACHE_PATH=str(cache))
    bridge = workspace / f"lib{module}.dylib"
    # Swift 6.3.2's temporary directory helper traps on non-ASCII TMPDIR
    # bytes. Only the symlink lives locally; all compiler data stays in the
    # selected build workspace, including when its path contains emoji.
    with tempfile.TemporaryDirectory(prefix="cgs-swift-", dir="/private/tmp") as aliases:
        scratch_alias = Path(aliases) / "scratch"
        scratch_alias.symlink_to(temporary.resolve(), target_is_directory=True)
        env.update(TMPDIR=str(scratch_alias), TMP=str(scratch_alias), TEMP=str(scratch_alias))
        subprocess.run([
            "/usr/bin/xcrun", "swiftc", "-emit-library", "-O", "-parse-as-library",
            "-target", f"{platform.machine()}-apple-macos26.0",
            "-module-cache-path", str(cache), "-module-name", module,
            "-Xlinker", "-install_name", "-Xlinker", f"@rpath/{bridge.name}",
            *(str(root / "native" / source) for source in sources), "-o", str(bridge),
        ], env=env, check=True)
    return bridge


def build_window_dock(root: Path, workspace: Path) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    temporary = workspace / 'temp'
    temporary.mkdir(exist_ok=True)
    target = workspace / 'CellUniverseWindowDock'
    env = dict(os.environ, TMPDIR=str(temporary), CLANG_MODULE_CACHE_PATH=str(workspace / 'clang_cache'))
    subprocess.run(['/usr/bin/clang', '-fobjc-arc', '-mmacosx-version-min=26.0',
                    '-framework', 'AppKit', str(root / 'native/macos_window_dock.m'),
                    '-o', str(target)], env=env, check=True)
    return target
