"""Local App entry: bundled Studio code, explicitly shared Python and algorithms."""
from pathlib import Path
import importlib.util
import json
import os
import sys


def resolve_local_algorithms(resources, config):
    """Keep a local App usable when its containing Studio checkout is renamed."""
    configured = Path(config["algorithms"]).expanduser()
    relative = config.get("algorithms_relative_to_repository")
    if relative is None and configured.parts[-2:] == ("algorithms", "CellLumen"):
        # Older local Apps stored only an absolute path to this same folder.
        relative = "algorithms/CellLumen"
    if relative is not None:
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Local algorithm path must stay inside its Studio checkout.")
        # <checkout>/Dist/<App>.app/Contents/Resources. Build candidates outside
        # the checkout continue to use their explicitly configured algorithm root.
        if len(resources.parents) >= 4:
            adjacent = resources.parents[3] / relative
            if (adjacent / "runtime").is_dir():
                return adjacent
    if (configured / "runtime").is_dir():
        return configured
    raise RuntimeError("Local algorithms are unavailable. Restore the Studio checkout: " + str(configured))


def configure(resources):
    config = json.loads((resources / "local_runtime.json").read_text())
    algorithms = resolve_local_algorithms(resources, config)
    for name in ("CELL_GENESIS_FROZEN_WORKER", "CELL_GENESIS_CELL_LUMEN_BINARY",
                 "CELL_GENESIS_AUTO_CONFIG", "CELLUNIVERSE_CPP_ROOT"):
        os.environ.pop(name, None)
    source = resources / "app/src"
    sys.path.insert(0, str(source))
    # Child Python processes need the same bundled package; the main process
    # starts with -I and inserts this trusted path explicitly above.
    os.environ.update(PYTHONPATH=str(source), QT_API="pyqt5",
        CELL_GENESIS_CPP_ROOT=str(algorithms),
        CELL_GENESIS_ML_PYTHON=sys.executable,
        CELL_GENESIS_FINE_TOPOLOGY_PYTHON=sys.executable,
        CELL_GENESIS_APP_CONTENTS=str(resources.parent),
        CELL_GENESIS_LOCAL_LAUNCHER=str(resources.parent / "MacOS/CellGenesisStudio"))
    return algorithms


def main():
    resources = Path(__file__).resolve().parent
    if sys.argv[1:2] == ["--studio-startup-screen"]:
        # Share the same packaged renderer, without algorithm path checks or
        # scientific imports in the independent animation process.
        sys.path.insert(0, str(resources / "app/src"))
        os.environ["QT_API"] = "pyqt5"
        os.environ["CELL_GENESIS_APP_CONTENTS"] = str(resources.parent)
        from celluniverse_napari_app.startup.startup_entry import run_splash_process
        return int(run_splash_process(sys.argv[2:]))
    root = configure(resources)
    spec = importlib.util.spec_from_file_location("studio_local_commands", resources / "standalone_entry.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.algorithm_root = lambda: root
    # The same GUI, codec diagnostics, workers and command dispatcher as the
    # standalone build, with sys.frozen deliberately remaining false.
    return entry.main()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print("Studio local launch failed:", error, file=sys.stderr, flush=True)
        raise
