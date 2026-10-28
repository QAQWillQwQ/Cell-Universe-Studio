#!/usr/bin/env python3
"""Run audited Cell Lumen helper scripts without developer machine paths."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_script(path: Path) -> ModuleType:
    scripts_dir = str(path.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load biophysics helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def _replace_workspace(module: ModuleType, workspace: Path) -> None:
    if hasattr(module, "ROOT"):
        module.ROOT = workspace
    rolling = sys.modules.get("run_cell_lumen_true_rolling_audit")
    if rolling is not None and hasattr(rolling, "ROOT"):
        rolling.ROOT = workspace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--script", type=Path, required=True)
    args, forwarded = parser.parse_known_args()
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]

    workspace = args.workspace_root.expanduser().resolve()
    script = args.script.expanduser().resolve()
    if getattr(sys, "frozen", False):
        root = (Path(sys._MEIPASS) / "algorithms" / "CellLumen").resolve()
        if not script.is_relative_to(root):
            raise ValueError("Packaged biophysics can only run bundled helper scripts")
    if not workspace.is_dir():
        raise FileNotFoundError(workspace)
    if not script.is_file():
        raise FileNotFoundError(script)

    module = _load_script(script)
    _replace_workspace(module, workspace)
    entry_point = getattr(module, "main", None)
    if not callable(entry_point):
        raise AttributeError(f"Biophysics helper has no main function: {script}")

    os.chdir(workspace)
    sys.argv = [str(script), *forwarded]
    result = entry_point()
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
