"""Local App entry: bundled Studio code, explicitly shared Python and algorithms."""
from pathlib import Path
import importlib.util
import json
import os
import sys


def configure(resources):
    config = json.loads((resources / "local_runtime.json").read_text())
    algorithms = Path(config["algorithms"])
    if not (algorithms / "runtime").is_dir():
        raise RuntimeError("Local algorithms are unavailable. Restore the Studio checkout: " + str(algorithms))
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
        from celluniverse_napari_app.startup_entry import run_splash_process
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
