"""Dispatch the separately configured sequence runner, without changing G2."""
from __future__ import annotations

from functools import lru_cache
import copy
import os
from pathlib import Path
import subprocess
import sys

import yaml

from ..runtime.portable_config import artifact_digest, discover_ml_python, locate_cpp_root, resolve_resource, sha256


@lru_cache(maxsize=32)
def _read_config(path: str, mtime_ns: int, size: int) -> dict:
    del mtime_ns, size
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def hayes_document(path: Path) -> dict:
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return _read_config(str(path), stat.st_mtime_ns, stat.st_size)


def is_hayes_config(path: Path) -> bool:
    try:
        return isinstance(hayes_document(path).get("hayes_demo"), dict)
    except (OSError, ValueError, yaml.YAMLError):
        return False


@lru_cache(maxsize=8)
def _verify_python(program: str, mtime_ns: int) -> None:
    del mtime_ns
    # Exercise the solver, not just imports: ABI failures can occur on first use.
    command = ([program, "--studio-self-test"] if getattr(sys, "frozen", False) else
        [program, "-E", "-B", "-c",
         "import numpy as np,tifffile,yaml; from scipy.optimize import milp; "
         "from scipy.spatial.transform import Rotation; "
         "r=milp(np.array([1.]),integrality=np.array([1])); "
         "assert r.success; assert Rotation.identity().as_matrix().shape==(3,3)"])
    probe = subprocess.run(
        command, capture_output=True, text=True, timeout=60,
    )
    if probe.returncode:
        raise RuntimeError("Hayes Python dependencies failed their startup check:\n" + probe.stderr[-1200:])


def build_hayes_command(request):
    from ..replay.hayes_replay import HayesCommand
    config_path = Path(request.config_path).expanduser().resolve()
    input_dir = Path(request.input_dir).expanduser().resolve()
    output_dir = Path(request.output_dir).expanduser().resolve()
    document = hayes_document(config_path)
    spec = document.get("hayes_demo")
    if not isinstance(spec, dict):
        raise ValueError("Select a CellUniverse_Purturb_ResidualCost YAML for this sequence.")
    root = locate_cpp_root()
    binding = spec.get("runtime", {})
    if not isinstance(binding, dict):
        raise ValueError("Hayes YAML needs a pinned runtime resource.")
    runtime = resolve_resource(binding.get("path", ""), root)
    expected = binding.get("sha256")
    if not isinstance(expected, str) or sha256(runtime) != expected:
        raise ValueError("The Hayes runtime does not match this YAML. Select its verified release.")
    # The saved runner verifies its own native dependency hashes as well. Only
    # the run copy can use attested Mach-O dependency relocation hashes.
    if getattr(sys, "frozen", False):
        resolved = copy.deepcopy(document)
        for key in ("runtime", "binary", "source_config"):
            binding = resolved["hayes_demo"][key]
            resource = resolve_resource(binding["path"], root)
            binding["sha256"] = artifact_digest(resource, binding["sha256"], root)
        if resolved != document:
            output_dir.mkdir(parents=True, exist_ok=True)
            run_config = output_dir / "resolved_hayes.yaml"
            resolved["studio_source"] = {"path": str(config_path), "sha256": sha256(config_path)}
            with run_config.open("x", encoding="utf-8") as stream:
                yaml.safe_dump(resolved, stream, allow_unicode=True, sort_keys=False)
            config_path = run_config
        program = discover_ml_python()
    else:
        program = Path(os.environ.get("CELL_GENESIS_HAYES_PYTHON", sys.executable)).expanduser().absolute()
    _verify_python(str(program), program.stat().st_mtime_ns)
    return HayesCommand(
        program=str(program),
        args=["-E", "-B", str(runtime), "--config", str(config_path),
              "--input-dir", str(input_dir), "--start", str(request.start_frame),
              "--end", str(request.end_frame), "--output", str(output_dir)],
        cwd=str(root), environment={"CELLUNIVERSE_CPP_ROOT": str(root)},
    )
