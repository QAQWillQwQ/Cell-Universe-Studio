"""End to end guard for the FineShape writer path.

Every other FineShape test calls helper functions directly, so a NameError in
main's summary writer stayed invisible until Studio reported exit code 1 and
fell back to drawing only the Cell Lumen shell. This test runs the real script
as a subprocess on a tiny synthetic volume with the optional switches on, which
is the only way to cover argument parsing, ownership and the CSV/TIFF writers
together.
"""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROTOTYPE = (
    Path(__file__).resolve().parents[3]
    / "C++/config/A549 lung cancer/cell_illuminate_Tuning/tools"
    / "prototype_cell_lumen_fine_shape_multi_instance_v1.py"
)


def write_volume(path: Path) -> tuple[int, int, int]:
    z_count, rows, cols = 9, 48, 48
    volume = np.random.default_rng(0).integers(8, 24, (z_count, rows, cols)).astype(np.uint16)
    zz, yy, xx = np.indices((z_count, rows, cols))
    for center_y, center_x in ((16, 16), (16, 34)):
        radius = ((zz - 4.0) * 2.0) ** 2 + (yy - center_y) ** 2 + (xx - center_x) ** 2
        volume = np.maximum(volume, (900.0 * np.exp(-radius / 70.0)).astype(np.uint16))
    Image.fromarray(volume[0]).save(
        path,
        save_all=True,
        append_images=[Image.fromarray(plane) for plane in volume[1:]],
    )
    return z_count, rows, cols


def write_cells(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "name", "x", "y", "z", "majorRadius", "bRadius", "minorRadius"])
        for index, (x, y) in enumerate(((16, 16), (34, 16)), start=1):
            writer.writerow(["synthetic.tif", f"cell_{index:03d}", x, y, 4.0, 9.0, 9.0, 9.0])


class FineShapeMainWriterEndToEndTest(unittest.TestCase):
    def run_prototype(self, extra: list[str]) -> Path:
        workspace = Path(tempfile.mkdtemp(prefix="fineshape_e2e_"))
        raw = workspace / "synthetic.tif"
        cells = workspace / "cells.csv"
        output = workspace / "out"
        write_volume(raw)
        write_cells(cells)
        completed = subprocess.run(
            [
                sys.executable,
                str(PROTOTYPE),
                "--raw", str(raw),
                "--cell-csv", str(cells),
                "--output-dir", str(output),
                "--z-scale", "2.0",
                "--multi-instance-enabled",
                "--competitive-ownership-enabled",
                *extra,
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"FineShape exited {completed.returncode}\n{completed.stdout}\n{completed.stderr}",
        )
        return output

    def test_default_switches_write_every_output(self) -> None:
        output = self.run_prototype([])
        self.assertTrue((output / "instance_labels.tif").is_file())
        self.assertTrue((output / "summary.csv").is_file())

    def test_axial_taper_and_half_max_write_every_output(self) -> None:
        output = self.run_prototype([
            "--surface-continuous-bound-v3-sidecar-enabled",
            "--candidate-raw-intensity-completion-enabled",
            "--candidate-raw-intensity-completion-half-max-enabled",
            "--candidate-raw-intensity-completion-half-max-fraction", "0.45",
            "--ownership-axial-tail-trim-enabled",
            "--ownership-axial-taper-enabled",
        ])
        self.assertTrue((output / "instance_labels.tif").is_file())
        self.assertTrue((output / "instance_surface_sources_v3.npz").is_file())
        summary = (output / "summary.csv").read_text(encoding="utf-8")
        self.assertIn("ownership_axial_taper_removed_voxels", summary)


if __name__ == "__main__":
    unittest.main()
