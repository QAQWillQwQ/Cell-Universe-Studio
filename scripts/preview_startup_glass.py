"""User-run visual acceptance of a built startup helper, without opening edits.

First compare custom glyphs with a standard native capsule over straight lines.
Then view the same glyphs against the real desktop. No screen is captured.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contents = args.bundle / "Contents"
    output = args.output.resolve()
    experiment_root = Path("/Volumes/T9/🦠Cell Universe/🟣Output/1️⃣🧪Experiment🔬")
    if not Path("/Volumes/T9").is_mount() or not output.is_relative_to(experiment_root):
        raise SystemExit("Reconnect T9. Preview evidence must stay in the experiment folder.")
    # Keep each observation; another run must not erase prior visual evidence.
    output = output / datetime.now().strftime("preview_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    runtime = json.loads((contents / "Resources/local_runtime.json").read_text())
    command = [runtime["python"], "-I", "-B", str(contents / "Resources/local_launcher.py"),
               "--studio-startup-screen", "--design", "growing", "--style", "fancy"]
    environment = dict(os.environ, QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM="1",
                       CELL_GENESIS_APP_CONTENTS=str(contents.resolve()))
    for name in ("QT_QPA_PLATFORM", "PYTHONPATH", "PYTHONHOME"):
        environment.pop(name, None)
    print("Animation preview only. No datasets, recovery drafts or editor windows are opened.", flush=True)
    results = []
    for mode in ("grid", "desktop"):
        print("\n" + ("GRID: compare straight lines through the top capsule and through the letters."
                           if mode == "grid" else "DESKTOP: check the letters against your normal background."), flush=True)
        log = output / f"{mode}.log"
        started = time.monotonic()
        with log.open("w") as stream:
            process = subprocess.Popen(command + (["--calibration-grid"] if mode == "grid" else []),
                                       stdin=subprocess.PIPE, stdout=stream, stderr=stream,
                                       text=True, env=environment)
            try:
                # Wait for the actual surface; don't spend the animation while
                # Python and SwiftUI are still loading.
                while time.monotonic() - started < 30:
                    if process.poll() is not None:
                        raise RuntimeError(f"Preview exited before showing. See {log}")
                    status = log.read_text(errors="replace")
                    if '"event": "growing_fallback"' in status:
                        raise RuntimeError(f"Native glass was unavailable; this is not a refraction preview. See {log}")
                    if ('"event": "show_requested"' in status
                            and '"event": "growing_material_ready"' in status
                            and (mode != "grid" or '"calibration": true' in status)):
                        break
                    time.sleep(.1)
                else:
                    raise RuntimeError(f"Native glass was not confirmed. See {log}")
                for progress in (5, 20, 40, 60, 70, 85, 99):
                    process.stdin.write(json.dumps({"progress": progress}) + "\n")
                    process.stdin.flush()
                    time.sleep(.65)
                time.sleep(8)
                process.stdin.write('{"complete": true}\n')
                process.stdin.close()
                code = process.wait(timeout=10)
                results.append({"mode": mode, "exitcode": code,
                                "seconds": time.monotonic() - started})
            finally:
                if process.poll() is None:
                    process.terminate()  # Only this script's own presentation child.
                    process.wait(timeout=5)
        if code:
            raise RuntimeError(f"Preview failed; read {log}")
    (output / "preview_result.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\nPreview finished. Tell Codex whether grid lines bent at the glass edges, and how desktop glass looked.", flush=True)


if __name__ == "__main__":
    main()
