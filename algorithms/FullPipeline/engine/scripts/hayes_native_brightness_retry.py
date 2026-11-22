#!/usr/bin/env python3
"""Run the pinned Cell Lumen detector. Retry an empty automatic route with its own default."""
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import yaml

NATIVE = Path(__file__).resolve().parents[1] / "runtime/cell_lumen_g2_expanded108_s300r300/native/celluniverse"
PIN = "82d8c28684b0331fdfc4e12bb092e4b92d957348b1093f3cc23341b7b27f241c"
EMPTY = "CellLumen found no valid connected components after preprocessing."


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_attempt(folder, raw, config):
    folder.mkdir()
    log = folder / "native.log"
    output = folder / "cells.csv"
    with log.open("w") as stream:
        process = subprocess.Popen([str(NATIVE), "--cell-lumen", str(raw), str(folder),
                                    str(config), str(output)], stdout=stream, stderr=subprocess.STDOUT)
        def stop(signum, _frame):
            process.send_signal(signum)
        prior = signal.signal(signal.SIGTERM, stop)
        try:
            code = process.wait()
        finally:
            signal.signal(signal.SIGTERM, prior)
    return code, output, log


def dispatch(raw, folder, config, target):
    if sha(NATIVE) != PIN:
        raise ValueError("Pinned native Cell Lumen executable changed")
    doc = yaml.safe_load(config.read_text())
    metadata = doc.get("unified_density_profile_yaml", {})
    code, source, log = run_attempt(folder / "primary_attempt", raw, config)
    attempts = [dict(config_sha256=sha(config), returncode=code, log_sha256=sha(log))]
    reason = ""
    text = log.read_text(errors="replace")
    if (code and EMPTY in text and "Runtime Profile Apply" in text
            and metadata.get("standalone_runtime_profile_selection_enabled") is True):
        reason = "Selected profile discarded all components. Retry with the declared default."
        metadata["standalone_runtime_profile_selection_enabled"] = False
        fallback = folder / "default_brightness.yaml"
        with fallback.open("x") as stream:
            yaml.safe_dump(doc, stream, allow_unicode=True, sort_keys=False)
        code, source, log = run_attempt(folder / "default_attempt", raw, fallback)
        attempts.append(dict(config_sha256=sha(fallback), returncode=code, log_sha256=sha(log)))
    receipt = dict(raw_sha256=sha(raw), native_sha256=PIN, attempts=attempts, reason=reason)
    if code == 0 and source.is_file():
        temporary = target.with_suffix(".partial")
        shutil.copyfile(source, temporary)
        temporary.replace(target)
        receipt["csv_sha256"] = sha(target)
    elif code == 0:
        code = 1
    (folder / "native_route_receipt.json").write_text(json.dumps(receipt, indent=2))
    # The hierarchy reader must see the calibration from the successful attempt only.
    print(log.read_text(errors="replace"), end="")
    return code if code >= 0 else 128-code


if __name__ == "__main__":
    if len(sys.argv) != 6 or sys.argv[1] != "--cell-lumen":
        raise SystemExit("Expected --cell-lumen TIFF output_dir config output_csv")
    raise SystemExit(dispatch(*(Path(arg).resolve() for arg in sys.argv[2:])))
