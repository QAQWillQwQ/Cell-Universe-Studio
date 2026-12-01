"""Select a startup design identically in source, local and standalone builds."""
import argparse
import os


DESIGN_SETTING = "appearance/startupAnimation"
DEFAULT_DESIGN = "floating"
DESIGNS = {
    "floating": "Floating glass letters",
    "growing": "Glass handwriting",
    "scan": "Glass scan",
    "liquid": "Clear liquid fill",
    "classic": "Classic liquid fill",
    "minimal": "Minimal progress",
}


def selected_design(preference=None):
    if preference in DESIGNS:
        return preference
    override = os.environ.get("CELL_GENESIS_STARTUP_DESIGN")
    return override if override in DESIGNS else DEFAULT_DESIGN


def run_splash_process(arguments=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--design", choices=DESIGNS)
    design, remaining = parser.parse_known_args(arguments)
    selected = selected_design(design.design)
    if selected == "minimal":
        # The original compact presentation is the clear renderer's minimal mode.
        from .startup_clear_glass import run_splash_process as run
        return run([*remaining, "--style", "minimal"])
    if selected == "classic":
        from .startup_splash import run_splash_process as run
    elif selected == "liquid":
        from .startup_clear_glass import run_splash_process as run
    elif selected == "scan":
        from .startup_scan_glass import run_splash_process as run
    elif selected == "growing":
        from .startup_growing_glass import run_splash_process as run
    else:
        from .startup_floating_glass import run_splash_process as run
    return run(remaining)


if __name__ == "__main__":
    raise SystemExit(run_splash_process())
