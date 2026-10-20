"""Keep large build products and caches on the chosen output volume."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

GIB = 1024 ** 3


def workspace_plan(output: Path, *, prepare_only: bool = False) -> dict:
    output = output.expanduser().resolve()
    ancestor = output
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise RuntimeError(f"Build output parent is not a directory: {ancestor}")
    usage = shutil.disk_usage(ancestor)
    # This is a planning allowance, not a promise about every dependency set.
    # The current GUI + CPU ML payload is about 2 GiB. Work and native caches
    # can need several more GiB while both copies exist.
    required = (2 if prepare_only else 8) * GIB
    return {
        "output": str(output), "volume_probe": str(ancestor),
        "free_bytes": usage.free, "required_free_bytes": required,
        "estimated_artifact_bytes": [2 * GIB, 3 * GIB],
        "space_ok": usage.free >= required,
        "note": "Estimate includes build workspace and safety margin; no dataset images are bundled.",
        "paths": {name: str(output / relative) for name, relative in {
            "dist": "dist", "work": "work", "temp": "temp",
            "pyinstaller_cache": "cache/pyinstaller", "xdg_cache": "cache/xdg",
            "numba_cache": "cache/numba", "matplotlib": "cache/matplotlib",
        }.items()},
    }


def build_environment(plan: dict, inherited: dict | None = None) -> dict:
    if not plan["space_ok"]:
        raise RuntimeError(
            f"Not enough space on build volume: {plan['free_bytes'] / GIB:.1f} GiB free, "
            f"at least {plan['required_free_bytes'] / GIB:.1f} GiB required. "
            "Choose another --output volume; installed app was not changed."
        )
    environment = dict(os.environ if inherited is None else inherited)
    paths = plan["paths"]
    output = Path(plan["output"]).resolve()
    for value in paths.values():
        path = Path(value)
        if not path.resolve().is_relative_to(output):
            raise RuntimeError(f"Managed build path points outside output: {path}")
        if path.exists() and not path.is_dir():
            raise RuntimeError(f"Managed build path is not a directory: {path}")
    for name in ("temp", "pyinstaller_cache", "xdg_cache", "numba_cache", "matplotlib"):
        Path(paths[name]).mkdir(parents=True, exist_ok=True)
    environment.update({
        "TMPDIR": paths["temp"], "TMP": paths["temp"], "TEMP": paths["temp"],
        "PYINSTALLER_CONFIG_DIR": paths["pyinstaller_cache"],
        "XDG_CACHE_HOME": paths["xdg_cache"], "NUMBA_CACHE_DIR": paths["numba_cache"],
        "MPLCONFIGDIR": paths["matplotlib"], "PYTHONDONTWRITEBYTECODE": "1",
    })
    return environment
