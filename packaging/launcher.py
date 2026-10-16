"""Frozen entry point; algorithm workers reuse the bundled Python runtime."""
from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import runpy
import sys


def algorithm_root() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base / "algorithms" / "CellLumen"


def run_worker(arguments: list[str], root: Path) -> int:
    args = list(arguments)
    if args and args[0] == "--studio-python":
        args.pop(0)
    # Frozen historical backends call pythonPath -E -B script.py. Accept these
    # interpreter flags, but never expose arbitrary -c or -m code execution.
    while args and args[0] in {"-E", "-B", "-u", "-s"}:
        args.pop(0)
    if not args or args[0].startswith("-"):
        raise ValueError("A bundled algorithm script is required")
    script = Path(args.pop(0)).resolve(strict=True)
    from celluniverse_napari_app.paths import algorithm_resource_roots
    if not any(script.is_relative_to(allowed) for allowed in algorithm_resource_roots(root)) or script.suffix != ".py":
        raise ValueError("Algorithm workers can only run bundled Python scripts")
    if getattr(sys, "frozen", False):
        # Pinned ML runtimes install a strict data-read guard. Complete lazy
        # scientific imports and checkpoint loader initialization first, while
        # the frozen loader may still read its own executable archive.
        self_test(root)
    sys.dont_write_bytecode = True
    # -u is useful for the JSON protocol even when the original command omitted it.
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True, write_through=True)
    sys.argv = [str(script), *args]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")
    return 0


def self_test(root: Path) -> dict:
    import io
    import cv2
    import numpy as np
    import torch
    import tifffile
    import yaml
    from scipy import ndimage
    from scipy.fft import dct
    from scipy.optimize import linear_sum_assignment, milp
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    if not __debug__:
        raise RuntimeError("ML requires Python assertions enabled")
    if not (root / "config").is_dir() or not (root / "runtime").is_dir():
        raise RuntimeError(f"Bundled algorithms are missing: {root}")
    points = np.array([[0., 0., 0.], [1., 1., 1.]], dtype=np.float32)
    cKDTree(points).query(points)
    Rotation.from_rotvec(np.zeros(3)).as_matrix()
    ndimage.label(np.ones((2, 2, 2), dtype=np.uint8))
    ndimage.map_coordinates(np.ones((2, 2, 2)), np.zeros((3, 1)))
    dct(points, axis=0)
    linear_sum_assignment(np.eye(2))
    result = milp(np.array([1.]), integrality=np.array([1]))
    if not result.success:
        raise RuntimeError("SciPy integer optimizer is unavailable")
    cv2.GaussianBlur(np.ones((3, 3), dtype=np.float32), (3, 3), 1.)
    tensor = torch.from_numpy(points)
    if not np.array_equal(tensor.numpy(), points):
        raise RuntimeError("Torch and NumPy cannot exchange arrays")
    buffer = io.BytesIO()
    torch.save({"probe": tensor}, buffer)
    buffer.seek(0)
    torch.load(buffer, map_location="cpu", weights_only=True)
    return {"status": "passed", "frozen": bool(getattr(sys, "frozen", False)),
            "executable": sys.executable, "algorithms": str(root),
            "torch": torch.__version__, "numpy": np.__version__,
            "opencv": cv2.__version__, "yaml": yaml.__version__, "tifffile": tifffile.__version__}


def main() -> int:
    multiprocessing.freeze_support()
    root = algorithm_root()
    if getattr(sys, "frozen", False):
        # A packaged app always uses its own payload, never a development checkout.
        for variable in ("CELL_GENESIS_APP_CONTENTS", "CELL_GENESIS_CELL_LUMEN_BINARY",
                         "CELL_GENESIS_CELL_LUMEN_DEFAULT_CONFIG", "CELL_GENESIS_CELL_LUMEN_FALLBACK_CONFIG",
                         "CELL_GENESIS_CELL_LUMEN_INITIAL_PRIOR", "CELLUNIVERSE_CPP_ROOT"):
            os.environ.pop(variable, None)
        os.environ["CELL_GENESIS_CPP_ROOT"] = str(root)
        worker = Path(sys.executable).with_name("CellGenesisWorker" + (".exe" if os.name == "nt" else ""))
        if not worker.is_file():
            raise RuntimeError("Bundled algorithm worker is missing")
        os.environ["CELL_GENESIS_ML_PYTHON"] = str(worker)
        os.environ["CELL_GENESIS_FINE_TOPOLOGY_PYTHON"] = str(worker)
        os.environ["CELL_GENESIS_FROZEN_WORKER"] = "1"
        os.environ["PYTHONNOUSERSITE"] = "1"
    args = sys.argv[1:]
    modules = {"--studio-biophysics": "celluniverse_napari_app.biophysics_runner",
               "--studio-biophysics-adapter": "celluniverse_napari_app.biophysics_script_adapter"}
    if args and args[0] in modules:
        module = modules[args[0]]
        sys.argv = [module, *args[1:]]
        runpy.run_module(module, run_name="__main__")
        return 0
    if args and args[0] == "--studio-self-test":
        report = self_test(root)
        text = json.dumps(report, indent=2)
        if len(args) == 3 and args[1] == "--report":
            Path(args[2]).write_text(text + "\n", encoding="utf-8")
        elif len(args) != 1:
            raise ValueError("Expected --studio-self-test [--report PATH]")
        if sys.stdout is not None:
            print(text, flush=True)
        return 0
    if args and (args[0] == "--studio-python" or args[0] in {"-E", "-B", "-u", "-s"} or args[0].endswith(".py")):
        return run_worker(args, root)
    from celluniverse_napari_app.bootstrap import main as launch_gui
    return int(launch_gui())


if __name__ == "__main__":
    raise SystemExit(main())
