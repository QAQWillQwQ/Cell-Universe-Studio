from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from celluniverse_napari_app.algorithms.biophysics_runner import (
    convert_initial_prior,
    convert_summary,
    infer_frame_number,
    stage_normalized_sequence,
)


class BiophysicsRunnerTests(unittest.TestCase):
    def test_recognizes_common_prefixed_frame_names(self) -> None:
        expected = {
            "t001.tif": 1,
            "embryo_ZYX_lossless_t012.tif": 12,
            "sample_frame_17_channel2.tiff": 17,
            "sample_timepoint-018.tif": 18,
            "image0019.tif": 19,
        }
        self.assertEqual(
            {name: infer_frame_number(Path(name)) for name in expected},
            expected,
        )

    def test_stages_prefixed_sequence_with_standard_frame_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            staged = root / "staged"
            inputs.mkdir()
            paths = []
            for frame in range(3):
                suffix = ".tif" if frame == 2 else ".tiff"
                path = inputs / f"embryo_ZYX_lossless_t{frame:03d}{suffix}"
                path.write_bytes(f"frame {frame}".encode())
                paths.append(path)

            result = stage_normalized_sequence(
                input_tiff=paths[1],
                supplied_paths=paths,
                selected_frame=1,
                required_frames=range(1, 3),
                destination=staged,
            )

            self.assertEqual(result, staged)
            self.assertEqual((staged / "t001.tif").read_bytes(), b"frame 1")
            self.assertEqual((staged / "t002.tif").read_bytes(), b"frame 2")

    def test_adapter_replaces_developer_workspace_before_helper_main(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "portable workspace"
            workspace.mkdir()
            helper = root / "helper.py"
            output = root / "adapter_result.txt"
            helper.write_text(
                "import argparse\n"
                "import os\n"
                "from pathlib import Path\n"
                "ROOT = Path('/Users/developer/private/source')\n"
                "def main():\n"
                "    parser = argparse.ArgumentParser()\n"
                "    parser.add_argument('--output', type=Path, required=True)\n"
                "    args = parser.parse_args()\n"
                "    args.output.write_text(f'{ROOT}\\n{Path(os.getcwd())}\\n')\n"
                "    return 0\n",
                encoding="utf-8",
            )
            adapter = (
                Path(__file__).parents[1]
                / "src"
                / "celluniverse_napari_app"
                / "algorithms"
                / "biophysics_script_adapter.py"
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(adapter),
                    "--workspace-root",
                    str(workspace),
                    "--script",
                    str(helper),
                    "--",
                    "--output",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertEqual(
                output.read_text().splitlines(),
                [str(workspace.resolve()), str(workspace.resolve())],
            )

    def test_converts_scaled_summary_to_cell_lumen_import_coordinates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "summary.csv"
            output = root / "output.csv"
            summary.write_text(
                "cell_name,center_x,center_y,center_z_scaled,radius_x,radius_y,radius_z_scaled\n"
                "cell_a,10,20,70,8,7,14\n",
                encoding="utf-8",
            )

            count = convert_summary(summary, output, frame=18, z_scale=7.0)
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(count, 1)
            self.assertEqual(rows[0]["file"], "t018.tif")
            self.assertEqual(float(rows[0]["z"]), 10.0)
            self.assertEqual(float(rows[0]["minorRadius"]), 14.0)

    def test_converts_t000_initial_prior_to_four_studio_cells(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "initial_embryo_0.csv"
            output = root / "output.csv"
            initial.write_text(
                "cellType,z,y,x\n"
                "Cell type 1,16,250,188\n"
                "Cell type 1,16,155,387\n"
                "Cell type 1,16,268,562\n"
                "Cell type 1,16,369,381\n",
                encoding="utf-8",
            )

            count = convert_initial_prior(initial, output, frame=0, z_scale=7.0)
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(count, 4)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["file"], "t000.tif")
            self.assertEqual(float(rows[0]["z"]), 16.0)
            self.assertEqual(float(rows[0]["minorRadius"]), 56.0)


if __name__ == "__main__":
    unittest.main()
