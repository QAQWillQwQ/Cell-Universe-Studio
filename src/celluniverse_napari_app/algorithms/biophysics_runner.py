#!/usr/bin/env python3
"""Run C. elegans Cell Lumen with biological and physical constraints.

This is a production inference entry point. It never reads ground truth. The
high recall C++ candidate generator is followed by the rolling BioFuse trunk and
the non-propagating pending repair selector.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


TIFF_EXTENSIONS = {".tif", ".tiff"}
FRAME_PATTERNS = (
    re.compile(
        r"(?:^|[^a-z0-9])(?:frame|timepoint|time|tp)[\s_.-]*(?P<frame>\d+)(?=$|[^0-9])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[^a-z0-9])t[\s_.-]*(?P<frame>\d+)(?=$|[^0-9])",
        re.IGNORECASE,
    ),
)

_ACTIVE_PROCESS: subprocess.Popen[str] | None = None


def _frame_match(path: Path) -> re.Match[str] | None:
    stem = Path(path).stem
    for pattern in FRAME_PATTERNS:
        match = pattern.search(stem)
        if match is not None:
            return match
    return re.search(r"(?P<frame>\d+)$", stem)


def infer_frame_number(path: Path) -> int | None:
    """Read a time index without assuming that the file is named only tNNN."""

    match = _frame_match(path)
    if match is not None:
        return int(match.group("frame"))
    numbers = re.findall(r"\d+", Path(path).stem)
    return int(numbers[-1]) if numbers else None


def _sequence_template(path: Path) -> str | None:
    match = _frame_match(path)
    if match is None:
        return None
    start, end = match.span("frame")
    stem = Path(path).stem.casefold()
    return f"{stem[:start]}{{frame}}{stem[end:]}"


def _natural_sort_key(path: Path) -> tuple[object, ...]:
    parts = re.split(r"(\d+)", Path(path).name.casefold())
    tokens = tuple((1, int(part)) if part.isdigit() else (0, part) for part in parts if part)
    frame = infer_frame_number(path)
    return (0, frame, tokens, path.name.casefold()) if frame is not None else (
        1,
        0,
        tokens,
        path.name.casefold(),
    )


def discover_sequence(input_tiff: Path, supplied_paths: list[Path]) -> list[Path]:
    """Return real TIFF files for the selected sequence in stable frame order."""

    candidates = supplied_paths or list(input_tiff.parent.iterdir())
    unique: dict[Path, Path] = {}
    for candidate in (*candidates, input_tiff):
        path = Path(candidate).expanduser().resolve(strict=False)
        if (
            path.is_file()
            and path.suffix.casefold() in TIFF_EXTENSIONS
            and not path.name.startswith(".")
        ):
            unique[path] = path
    return sorted(unique.values(), key=_natural_sort_key)


def stage_normalized_sequence(
    *,
    input_tiff: Path,
    supplied_paths: list[Path],
    selected_frame: int,
    required_frames: range,
    destination: Path,
) -> Path:
    """Expose any supported TIFF naming style as the tNNN names used by Cell Lumen."""

    paths = discover_sequence(input_tiff, supplied_paths)
    if not paths:
        raise FileNotFoundError(f"No readable TIFF files were found beside {input_tiff}")

    current = input_tiff.expanduser().resolve(strict=False)
    current_template = _sequence_template(current)
    matching_template = [
        path
        for path in paths
        if current_template is not None and _sequence_template(path) == current_template
    ]
    if matching_template:
        paths = matching_template

    grouped: dict[int, list[Path]] = {}
    for path in paths:
        inferred = infer_frame_number(path)
        if inferred is not None:
            grouped.setdefault(inferred, []).append(path)

    mapped: dict[int, Path] = {selected_frame: current}
    for frame, candidates in grouped.items():
        if frame == selected_frame:
            continue
        if len(candidates) == 1:
            mapped[frame] = candidates[0]

    try:
        current_index = paths.index(current)
    except ValueError:
        current_index = -1
    if current_index >= 0:
        offset = selected_frame - current_index
        for index, path in enumerate(paths):
            mapped.setdefault(offset + index, path)

    missing = [
        frame
        for frame in required_frames
        if frame not in mapped or not mapped[frame].is_file()
    ]
    if missing:
        visible = ", ".join(path.name for path in paths[:8])
        raise FileNotFoundError(
            "The TIFF sequence is missing frames required by the biological and physical rules: "
            f"{missing}. Detected files include: {visible}"
        )

    destination.mkdir(parents=True, exist_ok=True)
    for frame in required_frames:
        source = mapped[frame]
        target = destination / f"t{frame:03d}.tif"
        if target.exists() or target.is_symlink():
            target.unlink()
        try:
            target.symlink_to(source)
        except OSError:
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
    return destination


def _stop_active_process() -> None:
    global _ACTIVE_PROCESS
    process = _ACTIVE_PROCESS
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
        process.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except OSError:
            pass


def _handle_termination(signum: int, _frame: object) -> None:
    _stop_active_process()
    raise SystemExit(128 + signum)


def run_streamed(command: list[str], label: str, cwd: Path) -> None:
    global _ACTIVE_PROCESS
    print(f"[{label}] command={' '.join(command)}", flush=True)
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=(os.name == "posix"),
    )
    _ACTIVE_PROCESS = process
    assert process.stdout is not None
    try:
        for line in process.stdout:
            print(f"[{label}] {line.rstrip()}", flush=True)
        return_code = process.wait()
    finally:
        _ACTIVE_PROCESS = None
    if return_code != 0:
        raise RuntimeError(f"{label} exited with code {return_code}")


def dataset_columns(input_tiff: Path | None) -> dict[str, str]:
    if input_tiff is None:
        return {}
    folder = input_tiff.resolve().parent
    name = folder.parent.name if folder.name.isdecimal() else folder.name
    return {"datasetName": name, "datasetTiffFolder": str(folder)}


def convert_summary(summary: Path, output_csv: Path, frame: int, z_scale: float,
                    *, input_tiff: Path | None = None) -> int:
    if z_scale <= 0:
        raise ValueError("Z scale must be greater than zero.")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    metadata = dataset_columns(input_tiff)
    with summary.open(newline="", encoding="utf-8-sig") as source, output_csv.open(
        "w", newline="", encoding="utf-8"
    ) as target:
        reader = csv.DictReader(source)
        required = {
            "cell_name",
            "center_x",
            "center_y",
            "center_z_scaled",
            "radius_x",
            "radius_y",
            "radius_z_scaled",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Biophysical summary has an unexpected schema: {summary}")
        writer = csv.DictWriter(
            target,
            fieldnames=(
                "file",
                "name",
                "x",
                "y",
                "z",
                "majorRadius",
                "bRadius",
                "minorRadius",
                *metadata,
            ),
        )
        writer.writeheader()
        for row in reader:
            writer.writerow(
                {
                    **metadata,
                    "file": input_tiff.name if input_tiff is not None else f"t{frame:03d}.tif",
                    "name": row["cell_name"],
                    "x": row["center_x"],
                    "y": row["center_y"],
                    "z": f"{float(row['center_z_scaled']) / z_scale:.9g}",
                    "majorRadius": row["radius_x"],
                    "bRadius": row["radius_y"],
                    # Studio's Cell Lumen CSV importer converts minorRadius
                    # from scaled Z units into voxel units exactly once.
                    "minorRadius": row["radius_z_scaled"],
                }
            )
            count += 1
    return count


def convert_initial_prior(
    initial_prior: Path,
    output_csv: Path,
    frame: int,
    z_scale: float,
    *, input_tiff: Path | None = None,
) -> int:
    """Convert the four cell t000 initialization prior into Studio CSV form."""

    if z_scale <= 0:
        raise ValueError("Z scale must be greater than zero.")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    metadata = dataset_columns(input_tiff)
    with initial_prior.open(newline="", encoding="utf-8-sig") as source, output_csv.open(
        "w", newline="", encoding="utf-8"
    ) as target:
        reader = csv.DictReader(source)
        required = {"cellType", "z", "y", "x"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Initial prior has an unexpected schema: {initial_prior}")
        writer = csv.DictWriter(
            target,
            fieldnames=(
                "file",
                "name",
                "x",
                "y",
                "z",
                "majorRadius",
                "bRadius",
                "minorRadius",
                *metadata,
            ),
        )
        writer.writeheader()
        for row_index, row in enumerate(reader, start=1):
            writer.writerow(
                {
                    **metadata,
                    "file": input_tiff.name if input_tiff is not None else f"t{frame:03d}.tif",
                    "name": (row.get("name") or row.get("cellName") or f"initial_{row_index:03d}").strip(),
                    "x": row["x"],
                    "y": row["y"],
                    "z": row["z"],
                    "majorRadius": row.get("aRadius") or row.get("majorRadius") or "13",
                    "bRadius": row.get("bRadius") or row.get("radiusB") or "13",
                    # The importer expects Cell Lumen minorRadius in scaled Z units.
                    "minorRadius": str(
                        float(row.get("cRadius") or row.get("radiusC") or "8") * z_scale
                    ),
                }
            )
            count += 1
    if count == 0:
        raise ValueError(f"Initial prior contains no cells: {initial_prior}")
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tiff", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--initial-prior", type=Path, required=True)
    parser.add_argument("--scripts-dir", type=Path, required=True)
    parser.add_argument("--sequence-tiff", type=Path, action="append", default=[])
    parser.add_argument("--frame", type=int)
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    inferred_frame = infer_frame_number(args.input_tiff)
    frame = args.frame if args.frame is not None else (inferred_frame if inferred_frame is not None else -1)
    if not 0 <= frame <= 20:
        raise ValueError(
            "C.elegans BioPhysicsRule is currently supported for t000 through t020; "
            f"cannot run frame {frame}."
        )

    if not args.initial_prior.is_file():
        raise FileNotFoundError(args.initial_prior)
    if frame == 0:
        print(
            "[HighRecall Candidate Generation] frame 0 uses the packaged four cell initialization prior.",
            flush=True,
        )
        print(
            "[Biological and Physical Constraints] frame 0 is the initialization baseline; "
            "ground_truth_accessed=0",
            flush=True,
        )
        count = convert_initial_prior(
            args.initial_prior,
            args.output_csv,
            frame,
            args.z_scale,
            input_tiff=args.input_tiff,
        )
        print(
            f"[FINAL] frame=0 final_centers={count} ground_truth_accessed=0 "
            f"source=initial_prior output={args.output_csv}",
            flush=True,
        )
        return 0

    signal.signal(signal.SIGTERM, _handle_termination)
    signal.signal(signal.SIGINT, _handle_termination)

    scripts = args.scripts_dir
    rolling_script = scripts / "run_cell_lumen_true_rolling_audit.py"
    pending_script = scripts / "run_cell_lumen_pending_repair_audit.py"
    exporter = scripts / "export_fine_shape_masks_from_cells.py"
    script_adapter = Path(__file__).with_name("biophysics_script_adapter.py")
    frozen = bool(getattr(sys, "frozen", False))
    required_files = (rolling_script, pending_script, exporter, args.binary)
    if not frozen:
        required_files += (script_adapter,)
    for required in required_files:
        if not required.exists():
            raise FileNotFoundError(required)

    work_root = args.output_dir / f"biophysics_runtime_f{frame:03d}_{time.strftime('%Y%m%d_%H%M%S')}"
    work_root.mkdir(parents=True, exist_ok=True)
    evidence_end = min(20, frame + 1)
    normalized_input = stage_normalized_sequence(
        input_tiff=args.input_tiff,
        supplied_paths=args.sequence_tiff,
        selected_frame=frame,
        required_frames=range(1, evidence_end + 1),
        destination=work_root / "normalized_input",
    )
    rolling_name = "rolling_trunk"
    pending_name = "biological_physical_constraints"

    print("[Biological and Physical Constraints] ground_truth_accessed=0", flush=True)
    print(
        f"[Biological and Physical Constraints] target_frame={frame} "
        f"rolling_frames=1-{evidence_end}",
        flush=True,
    )
    rolling_command = [
        sys.executable,
        "--studio-biophysics-adapter" if frozen else str(script_adapter),
        "--workspace-root",
        str(work_root),
        "--script",
        str(rolling_script),
        "--",
        "--config",
        str(args.config),
        "--frames",
        f"1-{evidence_end}",
        "--input-dir",
        str(normalized_input),
        "--initial",
        str(args.initial_prior),
        "--output-root",
        str(work_root),
        "--executable",
        str(args.binary),
        "--export-script",
        str(exporter),
        "--python",
        sys.executable,
        "--threads",
        str(args.threads),
        "--skip-fine-shape-runs-csv",
        "--no-ground-truth",
        "--run-name",
        rolling_name,
    ]
    run_streamed(rolling_command, "HighRecall and rolling constraints", scripts.parent)

    baseline_dir = work_root / rolling_name
    pending_command = [
        sys.executable,
        "--studio-biophysics-adapter" if frozen else str(script_adapter),
        "--workspace-root",
        str(work_root),
        "--script",
        str(pending_script),
        "--",
        "--config",
        str(args.config),
        "--frames",
        f"1-{evidence_end}",
        "--baseline-run-dir",
        str(baseline_dir),
        "--input-dir",
        str(normalized_input),
        "--initial",
        str(args.initial_prior),
        "--output-root",
        str(work_root),
        "--export-script",
        str(exporter),
        "--python",
        sys.executable,
        "--threads",
        str(args.threads),
        "--no-ground-truth",
        "--run-name",
        pending_name,
    ]
    run_streamed(pending_command, "Biological and Physical Constraints", scripts.parent)

    selected_summary = (
        work_root
        / pending_name
        / f"f{frame:03d}"
        / "selected"
        / f"t{frame:03d}_fine_shape_summary.csv"
    )
    if not selected_summary.is_file():
        raise FileNotFoundError(f"Final biophysical output is missing: {selected_summary}")
    count = convert_summary(selected_summary, args.output_csv, frame, args.z_scale, input_tiff=args.input_tiff)
    shutil.copy2(selected_summary, args.output_dir / f"t{frame:03d}_biophysical_summary.csv")
    print(
        f"[FINAL] frame={frame} final_centers={count} ground_truth_accessed=0 "
        f"output={args.output_csv}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
