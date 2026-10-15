#!/usr/bin/env python3
"""Exercise native I/O and process loading. This is not a GT accuracy test."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import tifffile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ("binary", "ledger", "config"):
        path = getattr(args, name).resolve(strict=True)
        setattr(args, name, path)
    output = args.output.resolve() / "native I O 测试"
    output.mkdir(parents=True, exist_ok=True)
    z, y, x = np.mgrid[:32, :128, :128]
    rng = np.random.default_rng(42)
    image = np.maximum(0, rng.normal(100, 5, z.shape))
    for cz, cy, cx in ((10, 35, 38), (18, 90, 84), (12, 80, 35)):
        image += 3000 * np.exp(-0.5 * (
            ((z - cz) / 2.5) ** 2 + ((y - cy) / 7) ** 2 + ((x - cx) / 7) ** 2))
    raw = output / "synthetic 细胞.tif"
    tifffile.imwrite(raw, image.astype("uint16"), photometric="minisblack")
    result = output / "result.csv"
    # A fresh run directory is important for optional ML sidecar checks.
    import tempfile
    run = Path(tempfile.mkdtemp(prefix="run_", dir=output))
    env = dict(os.environ, CELLUNIVERSE_THREADS="1", CELLUNIVERSE_SEED="42")
    commands = (
        [str(args.binary), "--cell-lumen", str(raw), str(run), str(args.config), str(result)],
        [str(args.ledger), str(raw), str(result), "4", str(run / "ledger.csv"), "smoke"],
    )
    for number, command in enumerate(commands):
        with (run / f"command_{number}.log").open("wb") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env=env, timeout=120)
    with result.open(encoding="utf-8-sig", newline="") as handle:
        cells = list(csv.DictReader(handle))
    if not cells:
        raise RuntimeError("Native smoke produced no detections")
    for cell in cells:
        for key in ("x", "y", "z", "majorRadius", "bRadius", "minorRadius"):
            if not math.isfinite(float(cell[key])):
                raise RuntimeError(f"Invalid geometry in column {key}")
    with (run / "ledger.csv").open(encoding="utf-8-sig", newline="") as handle:
        ledger = list(csv.DictReader(handle))
    if len(ledger) != 1 or int(ledger[0]["existing"]) != len(cells):
        raise RuntimeError("Candidate ledger did not consume detection output")
    receipt = {"status": "passed", "platform": platform.platform(),
               "python": sys.version, "binary": str(args.binary),
               "config": str(args.config), "detections": len(cells),
               "ledger_entries": int(ledger[0]["ledger_entries"]),
               "run_directory": str(run), "scope": "synthetic I/O only; no GT, ML or model equivalence claim"}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
