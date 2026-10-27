"""Select a startup design identically in source, local and standalone builds."""
import argparse
import os


def run_splash_process(arguments=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--design", choices=("growing", "liquid"))
    design, remaining = parser.parse_known_args(arguments)
    selected = design.design or os.environ.get("CELL_GENESIS_STARTUP_DESIGN", "growing")
    if selected == "liquid":
        from .startup_clear_glass import run_splash_process as run
    else:
        from .startup_growing_glass import run_splash_process as run
    return run(remaining)


if __name__ == "__main__":
    raise SystemExit(run_splash_process())
