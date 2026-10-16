"""Resolve movable Cell Lumen presets against an installed algorithm tree.

The YAML contains resource identities, not the directory where the user keeps
it. Only the per-run copy contains machine paths; the chosen source stays intact.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from functools import lru_cache
from urllib.parse import urlsplit, unquote

import yaml

from . import paths

SCHEMA = "cell_lumen_portable_runtime_v1"
PREFIX = "celluniverse://"
PYTHON_URI = PREFIX + "python/ml"
RESOLVED_NAME = "resolved_cell_lumen.yaml"
ENV_ML_PYTHON = "CELL_GENESIS_ML_PYTHON"
ML_PYTHON_PROBE = """import sys
if not __debug__:
    raise RuntimeError('ML runtime requires assertions enabled')
if sys.version_info < (3, 11):
    raise RuntimeError('ML runtime requires Python 3.11 or newer')
import io
import torch, cv2, numpy as np, yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy import ndimage
from scipy.fft import dct
from scipy.optimize import linear_sum_assignment
points = np.array([[0., 0., 0.], [1., 1., 1.]], dtype=np.float32)
cKDTree(points).query(points)
Rotation.from_rotvec(np.zeros(3)).as_matrix()
ndimage.label(np.ones((2, 2, 2), dtype=np.uint8))
ndimage.map_coordinates(np.ones((2, 2, 2)), np.zeros((3, 1)))
dct(points, axis=0)
linear_sum_assignment(np.eye(2))
cv2.GaussianBlur(np.ones((3, 3), dtype=np.float32), (3, 3), 1.)
tensor = torch.from_numpy(points)
if not np.array_equal(tensor.numpy(), points):
    raise RuntimeError('Torch and NumPy do not exchange arrays correctly')
buffer = io.BytesIO()
torch.save({'probe': tensor}, buffer)
buffer.seek(0)
torch.load(buffer, map_location='cpu', weights_only=True)
"""


def read_document(config_path: Path) -> dict:
    document = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise ValueError("Cell Lumen YAML root must be a mapping")
    return document


def portable_metadata(document: dict) -> dict | None:
    metadata = document.get("studio_runtime")
    if metadata is None:
        return None
    if not isinstance(metadata, dict) or metadata.get("schema") != SCHEMA:
        raise ValueError("Unsupported portable Cell Lumen runtime schema")
    return metadata


def locate_cpp_root() -> Path:
    override = os.environ.get(paths.ENV_CPP_ROOT, "").strip()
    if override:
        root = Path(override).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"{paths.ENV_CPP_ROOT} is unavailable: {root}")
        return root
    candidates = []
    for parent in Path(__file__).resolve().parents:
        if parent.name == "Contents" and parent.parent.suffix == ".app":
            candidates.append(parent / "Resources" / "CellLumen")
    candidates.append(paths.resolve_cpp_root(paths.STUDIO_ROOT))
    # Source checkouts and installed .app bundles can both sit below the main
    # project. No username, drive name or selected YAML location is involved.
    for anchor in (Path(__file__).resolve(), Path(sys.argv[0]).resolve()):
        candidates.extend(parent / "C++" for parent in anchor.parents)
    for candidate in candidates:
        if (candidate / "config").is_dir() and (candidate / "runtime").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        "Cannot locate Cell Lumen resources. Set CELL_GENESIS_CPP_ROOT to the "
        "algorithm C++ directory. Moving the YAML does not move its model files."
    )


def resolve_resource(value: str, cpp_root: Path) -> Path:
    uri = urlsplit(value)
    if uri.scheme != "celluniverse" or uri.query or uri.fragment:
        raise ValueError(f"Invalid Cell Lumen resource URI: {value}")
    relative = Path(unquote(uri.netloc + uri.path))
    if relative.is_absolute() or any(part in (".", "..") for part in relative.parts):
        raise ValueError(f"Resource path cannot leave Cell Lumen tree: {value}")
    root = cpp_root.resolve()
    candidate = (root / relative).resolve()
    if not any(candidate.is_relative_to(allowed) for allowed in paths.algorithm_resource_roots(root)):
        raise ValueError(f"Resource path cannot leave Cell Lumen tree: {value}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Cell Lumen resource is missing: {value}\nLooked in: {candidate}")
    return candidate


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_digest(resource: Path, expected: str, cpp_root: Path) -> str:
    """Verify original bytes, or an attested relocation in a frozen bundle.

    macOS dependency relocation changes Mach-O bytes. The build records both
    hashes; this never authorizes a different model or a new platform rebuild.
    Source checkouts cannot opt into the exception with a stray mapping file.
    """
    actual = sha256(resource)
    if actual == expected:
        return actual
    root = cpp_root.resolve()
    frozen_root = Path(getattr(sys, "_MEIPASS", "/nonexistent")) / "algorithms" / "CellLumen"
    if not getattr(sys, "frozen", False) or root != frozen_root.resolve():
        raise ValueError(f"Resource checksum differs from this YAML: {resource}")
    try:
        manifest = json.loads((root / "bundle_artifacts.json").read_text(encoding="utf-8"))
        relative = next(resource.resolve().relative_to(allowed)
                        for allowed in paths.algorithm_resource_roots(root)
                        if resource.resolve().is_relative_to(allowed))
        binding = manifest["files"][relative.as_posix()]
        valid = (
            manifest["schema"] == "cell_genesis_bundle_artifacts_v1"
            and manifest["platform"] == sys.platform
            and manifest["machine"] == platform.machine()
            and binding["kind"] in {"dependency_relocation", "derived_manifest"}
            and binding["source_sha256"] == expected
            and binding["packaged_sha256"] == actual
        )
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        valid = False
    if not valid:
        raise ValueError(f"Packaged resource checksum differs from this YAML: {resource}")
    return actual


def portable_binary(document: dict, cpp_root: Path | None = None) -> Path | None:
    metadata = portable_metadata(document)
    if metadata is None:
        return None
    reference, expected = metadata.get("binaryPath"), metadata.get("binarySha256")
    if not isinstance(reference, str) or not reference.startswith(PREFIX):
        raise ValueError("Portable YAML needs a celluniverse:// backend reference")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Portable YAML needs an exact backend SHA256")
    root = cpp_root or locate_cpp_root()
    binary = resolve_resource(reference, root)
    if not os.access(binary, os.X_OK):
        raise ValueError(f"The pinned Cell Lumen backend is not executable: {binary}")
    try:
        artifact_digest(binary, expected, root)
    except ValueError:
        raise ValueError(f"The Cell Lumen backend checksum differs from this YAML: {binary}")
    with binary.open("rb") as stream:
        header = stream.read(8)
    macho = header[:4] in {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}
    if (macho and sys.platform != "darwin") or (header[:2] == b"MZ" and sys.platform != "win32"):
        raise ValueError(
            "This preset binds a backend built for a different operating system. "
            "Use a separately verified build for this platform; renaming the executable "
            "or deleting its checksum will not make it compatible. " + str(binary)
        )
    if header[:4] == b"\xcf\xfa\xed\xfe" and int.from_bytes(header[4:8], "little") == 0x0100000c and platform.machine().lower() not in {"arm64", "aarch64"}:
        raise ValueError("This preset needs an Apple Silicon backend. A verified build for this CPU is required: " + str(binary))
    return binary


def auxiliary_resource_pins(document: dict, cpp_root: Path | None = None) -> dict[str, str]:
    metadata = portable_metadata(document)
    if metadata is None:
        return {}
    references = metadata.get("resourceSha256", {})
    if not isinstance(references, dict):
        raise ValueError("Portable resourceSha256 must map resource URIs to checksums")
    pins = {}
    for reference, expected in references.items():
        if not isinstance(reference, str) or reference == PYTHON_URI:
            raise ValueError("Only file resource URIs can have resource checksums")
        root = cpp_root or locate_cpp_root()
        resource = resolve_resource(reference, root)
        try:
            if not isinstance(expected, str):
                raise ValueError("Missing digest")
            digest = artifact_digest(resource, expected, root)
        except ValueError:
            raise ValueError(f"Portable resource checksum differs from this YAML: {reference}")
        pins[str(resource)] = digest
    return pins


def _python_candidates():
    if getattr(sys, "frozen", False):
        # GUI and worker executables are siblings. Do not fall back to a user's
        # Python installation or permit an environment override in a release.
        yield Path(sys.executable).with_name("CellGenesisWorker" + (".exe" if os.name == "nt" else ""))
        return
    override = os.environ.get(ENV_ML_PYTHON, "").strip()
    if override:
        yield Path(override).expanduser()
        return  # An explicit invalid interpreter must not silently change.
    if not getattr(sys, "frozen", False):
        yield Path(sys.executable)
    for variable in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        prefix = os.environ.get(variable, "").strip()
        if prefix:
            yield Path(prefix) / ("python.exe" if os.name == "nt" else "bin/python")
    for name in ("python3", "python"):
        executable = shutil.which(name)
        if executable:
            yield Path(executable)
    # python.org installations are outside PATH in a Finder-launched app.
    if sys.platform == "darwin":
        for version in sorted(Path("/Library/Frameworks/Python.framework/Versions").glob("3.*"), reverse=True):
            yield version / "bin/python3"


@lru_cache(maxsize=16)
def _probe_python(executable: str, mtime: int, size: int) -> tuple[bool, str]:
    del mtime, size  # Keys invalidate successful probes when the binary changes.
    try:
        process = subprocess.run(
            [executable, "--studio-self-test"] if getattr(sys, "frozen", False)
            else [executable, "-E", "-B", "-c", ML_PYTHON_PROBE],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            check=False, timeout=60,
        )
        return process.returncode == 0, (process.stderr or "dependency check failed").strip()[-600:]
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def discover_ml_python() -> Path:
    optimization = os.environ.get("PYTHONOPTIMIZE", "").strip()
    if optimization and not (optimization.isdecimal() and int(optimization) == 0):
        raise ValueError("ML runtime requires assertions enabled; unset PYTHONOPTIMIZE before detection")
    attempted, seen = [], set()
    for path in _python_candidates():
        # Resolving a venv's python symlink launches its base environment and
        # loses the venv's packages. Preserve the executable spelling here.
        executable = path.expanduser().absolute()
        if executable in seen:
            continue
        seen.add(executable)
        if not executable.is_file():
            attempted.append(f"{executable}: missing")
            continue
        info = executable.stat()
        ok, detail = _probe_python(str(executable), info.st_mtime_ns, info.st_size)
        if ok:
            return executable
        attempted.append(f"{executable}: {detail}")
    raise ValueError(
        "No compatible ML Python found (torch, cv2, numpy, scipy, yaml required). "
        f"Set {ENV_ML_PYTHON} to a compatible interpreter.\n" + "\n".join(attempted)
    )


def resolve_document(document: dict, *, cpp_root: Path | None = None) -> dict:
    if portable_metadata(document) is None:
        return document
    root = cpp_root or locate_cpp_root()
    portable_binary(document, root)
    auxiliary_resource_pins(document, root)

    def resolve(value):
        if isinstance(value, dict):
            result = {key: resolve(item) for key, item in value.items()}
            for key, item in value.items():
                if isinstance(key, str) and key.endswith("Path") and isinstance(item, str) and item.startswith(PREFIX) and item != PYTHON_URI:
                    hash_key = key[:-4] + "Sha256"
                    if hash_key in value and getattr(sys, "frozen", False):
                        result[hash_key] = artifact_digest(resolve_resource(item, root), value[hash_key], root)
            return result
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, str) and value.startswith(PREFIX):
            return str(discover_ml_python() if value == PYTHON_URI else resolve_resource(value, root))
        return value

    # Metadata documents the source references, and is ignored by the native
    # parser. Preserve it so the run copy retains its backend identity.
    return {key: value if key == "studio_runtime" else resolve(value) for key, value in document.items()}


def materialize_config(config_path: Path, output_dir: Path) -> Path:
    source = Path(config_path).expanduser().resolve()
    document = read_document(source)
    if portable_metadata(document) is None:
        return source
    resolved = resolve_document(document)
    output = Path(output_dir).resolve() / RESOLVED_NAME
    if output == source:
        raise ValueError("Resolved config cannot overwrite the selected YAML")
    # Exclusive creation prevents a later dispatch from replacing a config
    # while an earlier native process is still consuming it.
    with output.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(resolved, stream, allow_unicode=True, sort_keys=False)
    return output
