"""Attest build inputs and compare trusted frozen Python with local source.

Archive inspection never executes application code. It requires PyInstaller
readers and the same Python bytecode version used for the build; unsupported
archives fail rather than being described as verified. Only co_filename is
normalized when comparing compiled code, including nested functions.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import marshal
from pathlib import Path
from types import CodeType

SCHEMA = "cell_genesis_source_snapshot_v1"


def _inputs(root: Path):
    for directory in ("src", "packaging", "resources", "native", "algorithms/FullPipeline"):
        for path in sorted((root / directory).rglob("*")):
            if (not path.is_file() or any(part in {"__pycache__", ".git", ".DS_Store"}
                                          or part.startswith("._") for part in path.parts)
                    or path.suffix in {".pyc", ".pyo"}):
                continue
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"Source input points outside checkout: {path}")
            yield path


def capture(root: Path, *, captured_before_freeze: bool = True) -> dict:
    """Read exact input hashes; call before starting the freezer.

    The timing flag records the caller's sequencing, not something that can be
    inferred afterward. Existing artifacts require a frozen bytecode audit.
    """
    root = Path(root).resolve(strict=True)
    files = {}
    for path in _inputs(root):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        files[path.relative_to(root).as_posix()] = digest.hexdigest()
    return {"schema": SCHEMA, "captured_before_freeze": captured_before_freeze,
            "files": files,
            "note": "Source input hashes. Embedded Python identity is a separate bytecode comparison."}


def verify_unchanged(root: Path, snapshot: dict) -> dict:
    if snapshot.get("schema") != SCHEMA or not isinstance(snapshot.get("files"), dict):
        raise ValueError("Unsupported source input snapshot")
    current = capture(root, captured_before_freeze=False)["files"]
    original = snapshot["files"]
    differences = sorted(name for name in original.keys() | current.keys()
                         if original.get(name) != current.get(name))
    if differences:
        raise ValueError("Source inputs changed during build: " + ", ".join(differences[:20]))
    return {"checked_files": len(current), "unchanged": True}




def pipeline_reader_sources(root: Path):
    """Source files needed when CSV validation runs in a separate Python."""
    source_root = Path(root) / 'src'
    package_root = source_root / 'celluniverse_napari_app'
    for path in sorted(package_root.rglob('*.py')):
        if (not path.is_file() or any(part == '__pycache__' or part.startswith('._')
                                    for part in path.relative_to(source_root).parts)):
            continue
        if not path.resolve().is_relative_to(source_root.resolve()):
            raise ValueError('Studio Python source points outside checkout: ' + str(path))
        yield path, Path('pipeline_studio_source') / path.relative_to(source_root).parent


def verify_resource_copy(snapshot: dict, prefix: str, destination: Path) -> dict:
    """Verify an entire algorithm payload, including its exact native bytes."""
    prefix = prefix.rstrip('/') + '/'
    expected = {name[len(prefix):]: digest for name, digest in snapshot['files'].items()
                if name.startswith(prefix)}
    if not expected:
        raise ValueError('Algorithm payload was not recorded in build inputs: ' + prefix)
    destination = Path(destination)
    actual = {}
    for path in destination.rglob('*'):
        if (not path.is_file() or any(part == '__pycache__' or part.startswith('._')
                                     for part in path.relative_to(destination).parts)
                or path.name == '.DS_Store' or path.suffix in {'.pyc', '.pyo'}):
            continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        actual[path.relative_to(destination).as_posix()] = digest.hexdigest()
    differences = sorted(name for name in expected.keys() | actual.keys()
                         if expected.get(name) != actual.get(name))
    if differences:
        raise ValueError('Packaged full pipeline differs from source: ' + ', '.join(differences[:20]))
    return {'status': 'passed', 'files': len(expected), 'byte_identical': True}


def normalize_code(code: CodeType) -> CodeType:
    if not isinstance(code, CodeType):
        raise ValueError("Expected Python code object in frozen archive")
    return code.replace(co_filename="<source>", co_consts=tuple(
        normalize_code(value) if isinstance(value, CodeType) else value
        for value in code.co_consts))


def _executables(bundle: Path) -> list[Path]:
    if bundle.is_file():
        return [bundle]  # Also permits checking the freezer's intermediate EXE.
    if bundle.suffix == ".app":
        folder, extension = bundle / "Contents/MacOS", ""
    else:
        folder, extension = bundle, ".exe"
    gui = next((folder / (name + extension) for name in ("Cell Universe Studio", "Cell Genesis Studio")
                if (folder / (name + extension)).is_file()), folder / ("Cell Universe Studio" + extension))
    paths = [gui, folder / ("CellGenesisWorker" + extension)]
    if not all(path.is_file() for path in paths):
        raise ValueError("Both frozen Studio and worker executables are required for source verification")
    return paths


def _archive_modules(executable: Path):
    try:
        from PyInstaller.archive.readers import CArchiveReader
    except ImportError as exc:
        raise RuntimeError("PyInstaller readers are required for frozen source verification") from exc
    archive = CArchiveReader(str(executable))
    names = [name for name, entry in archive.toc.items() if entry[-1] == "z"]
    if len(names) != 1:
        raise ValueError("Expected one supported embedded PYZ archive")
    # Never unmarshal code for another Python bytecode version. CArchiveReader's
    # public embedded-reader API otherwise does not request this magic check.
    header = archive.extract(names[0])[:8]
    if header != b"PYZ\0" + importlib.util.MAGIC_NUMBER:
        raise ValueError("Frozen Python bytecode version differs from verification interpreter")
    return archive, archive.open_embedded_archive(names[0])


def verify_frozen_python(bundle: Path, root: Path) -> dict:
    """Compare every app module and launcher, refusing omissions or differences.

    This proves compiled Python equality only. It does not attest other package
    resources, dependency versions, platform compatibility or scientific output.
    The archive must be a trusted local build, not an arbitrary downloaded file.
    """
    root, bundle = Path(root).resolve(strict=True), Path(bundle).resolve(strict=True)
    modules = {}
    for source in sorted((root / "src/celluniverse_napari_app").rglob("*.py")):
        if any(part == "__pycache__" or part.startswith("._") for part in source.parts):
            continue
        relative = source.relative_to(root / "src").with_suffix("")
        parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
        modules[".".join(parts)] = source
    if not modules:
        raise ValueError("Application Python sources are missing")
    launcher = root / "packaging/launcher.py"
    expected = {name: normalize_code(compile(path.read_bytes(), str(path), "exec", dont_inherit=True, optimize=0))
                for name, path in modules.items()}
    launcher_code = normalize_code(compile(launcher.read_bytes(), str(launcher), "exec", dont_inherit=True, optimize=0))
    checked = []
    for executable in _executables(bundle):
        archive, pyz = _archive_modules(executable)
        missing, mismatched = [], []
        for name, code in expected.items():
            if name not in pyz.toc:
                missing.append(name)
            elif normalize_code(pyz.extract(name)) != code:
                mismatched.append(name)
        entry = next((name for name, item in archive.toc.items()
                      if item[-1] == "s" and name == "launcher"), None)
        if entry is None:
            missing.append("launcher")
        elif normalize_code(marshal.loads(archive.extract(entry))) != launcher_code:
            mismatched.append("launcher")
        record = {"executable": str(executable), "checked_modules": len(expected),
                  "launcher_checked": entry is not None, "missing": missing, "mismatched": mismatched}
        checked.append(record)
        if missing or mismatched:
            raise ValueError("Frozen Python does not match current source: " + json.dumps(record, sort_keys=True))
    return {"schema": "cell_genesis_frozen_python_source_v1", "passed": True,
            "checked_source_modules": len(expected), "checked_python_sources": len(expected) + 1,
            "verified_executables": len(checked), "executables": checked,
            "normalization": "Only co_filename, recursively; optimize=0",
            "scope": "Compiled app Python and launcher only; no resource or runtime compatibility claim"}
