"""Exercise actual count retention through the compiled audit CLI.

Usage: python3 test_standalone_candidate_ledger_audit.py /path/to/ledger_audit
No microscopy data, GT, NumPy, or TIFF Python package is required.
"""

import argparse
from array import array
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def write_grid_tiff(path):
    """2401 isolated, equal peaks avoid a brightness-rank selection oracle."""
    size, depth = 401, 7
    ifd_size = 2 + 12 * 10 + 4
    pixels_offset = 8 + depth * ifd_size
    slice_bytes = size * size * 2
    with path.open("wb") as out:
        out.write(struct.pack("<2sHI", b"II", 42, 8))
        for z in range(depth):
            tags = [(256, 4, size), (257, 4, size), (258, 3, 16),
                    (259, 3, 1), (262, 3, 1),
                    (273, 4, pixels_offset + z * slice_bytes),
                    (277, 3, 1), (278, 4, size), (279, 4, slice_bytes),
                    (339, 3, 1)]
            out.write(struct.pack("<H", len(tags)))
            for tag, kind, value in tags:
                out.write(struct.pack("<HHII", tag, kind, 1, value))
            out.write(struct.pack("<I", 8 + (z + 1) * ifd_size
                                  if z + 1 < depth else 0))
        for z in range(depth):
            pixels = array("H", [100]) * (size * size)
            if z == depth // 2:
                for y in range(8, 400, 8):
                    for x in range(8, 400, 8):
                        pixels[y * size + x] = 1100
            if sys.byteorder != "little":
                pixels.byteswap()
            out.write(pixels.tobytes())


def run(binary, directory, name, limits, expected_code=0):
    summary = directory / (name + ".csv")
    summary.unlink(missing_ok=True)
    summary.with_suffix(".entries.csv").unlink(missing_ok=True)
    argv = [str(binary), str(directory / "grid.tif"),
            str(directory / "existing.csv"), "4", str(summary), name, *limits]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert result.returncode == expected_code, (argv, result.stdout, result.stderr)
    if expected_code:
        assert "invalid candidate limit" in result.stderr
        assert not summary.exists()
        return {"returncode": result.returncode}
    with summary.open() as stream:
        row = next(csv.DictReader(stream))
    content = summary.with_suffix(".entries.csv").read_bytes()
    return {"entries": int(row["ledger_entries"]),
            "raw_maxima": int(row["raw_local_maxima"]),
            "entries_sha256": hashlib.sha256(content).hexdigest()}


def controls(binary, directory):
    directory.mkdir(parents=True, exist_ok=True)
    write_grid_tiff(directory / "grid.tif")
    (directory / "existing.csv").write_text("x,y,z\n")
    results = {name: run(binary, directory, name, limits) for name, limits in [
        ("default", []), ("single_2048", ["2048"]),
        ("pair_2048", ["2048", "2048"]),
        ("all", ["all"]), ("all_all", ["all", "all"]),
        ("per_scale_only", ["all", "2048"]),
        ("final_only", ["2048", "all"]),
        ("one_per_scale", ["1", "all"]),
        ("one_final", ["all", "1"]),
    ]}
    assert results["default"] == results["single_2048"] == results["pair_2048"]
    assert results["all"] == results["all_all"]
    assert results["all_all"]["entries"] > 2048, results
    with (directory / "all_all.entries.csv").open() as stream:
        seeds = {(float(row["seed_x"]), float(row["seed_y"]),
                  float(row["seed_z_raw"])) for row in csv.DictReader(stream)}
    expected_seeds = {(x, y, 3) for y in range(8, 400, 8)
                      for x in range(8, 400, 8)}
    assert seeds == expected_seeds, "Every isolated grid peak must survive"
    assert results["per_scale_only"]["entries"] == 2048, results
    assert results["final_only"]["entries"] < results["all_all"]["entries"], results
    assert 0 < results["one_per_scale"]["entries"] <= 5, results
    assert results["one_final"]["entries"] == 1, results
    # These dense pools use the same image pass. With only one peak allowed
    # per scale, the existing sparse fallback deliberately widens its gates.
    assert len({row["raw_maxima"] for name, row in results.items()
                if name != "one_per_scale"}) == 1, results
    for index, limits in enumerate([["zero"], ["0"], ["-1"], ["1junk"],
                                    ["all", "0"], ["2", "bad"]]):
        run(binary, directory, "invalid_" + str(index), limits, expected_code=2)
    (directory / "receipt.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir:
        controls(args.binary.resolve(), args.output_dir)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            controls(args.binary.resolve(), Path(temporary))
