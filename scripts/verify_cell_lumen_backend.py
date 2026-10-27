#!/usr/bin/env python3
"""Check that a packaged Cell Lumen backend matches the reference backend.

Both executables receive the same TIFF, YAML configuration, optional initial
prior, random seed, and thread count. Each run writes into its own temporary
directory. The generated CSV files are then compared without sorting so that
column order and row order are part of the check.

Example:
    python scripts/verify_cell_lumen_backend.py \
        --reference ../C++/build/celluniverse \
        --packaged "/Applications/Cell Universe Studio.app/Contents/Helpers/celluniverse" \
        --tiff /path/to/frame.tif \
        --config /path/to/config.yaml \
        --initial-prior /path/to/initial.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Sequence


DEFAULT_SEED = 12345
DEFAULT_THREADS = 1
DEFAULT_ABSOLUTE_TOLERANCE = 1e-9
DEFAULT_RELATIVE_TOLERANCE = 0.0
DEFAULT_TIMEOUT_SECONDS = 1800.0
MAX_REPORTED_DIFFERENCES = 20


@dataclass(frozen=True)
class CsvComparison:
    matches: bool
    differences: tuple[str, ...]
    difference_count: int
    data_rows_compared: int
    columns_compared: int


@dataclass(frozen=True)
class BackendRun:
    name: str
    command: tuple[str, ...]
    csv_path: Path
    returncode: int | None
    stdout: str
    stderr: str
    error: str | None = None


class _DifferenceCollector:
    def __init__(self, maximum: int) -> None:
        self.maximum = maximum
        self.count = 0
        self.messages: list[str] = []

    def add(self, message: str) -> None:
        self.count += 1
        if len(self.messages) < self.maximum:
            self.messages.append(message)

    def finish(self) -> tuple[str, ...]:
        if self.count > len(self.messages):
            hidden = self.count - len(self.messages)
            return (*self.messages, f"... {hidden} more difference(s) were not printed.")
        return tuple(self.messages)


def _decimal_tolerance(value: float | Decimal, name: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a finite nonnegative number") from exc
    if not result.is_finite() or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return result


def _numeric_value(text: str) -> Decimal | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return Decimal(stripped)
    except InvalidOperation:
        return None


def _read_csv(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def compare_csv_files(
    reference_csv: Path,
    packaged_csv: Path,
    *,
    absolute_tolerance: float | Decimal = DEFAULT_ABSOLUTE_TOLERANCE,
    relative_tolerance: float | Decimal = DEFAULT_RELATIVE_TOLERANCE,
    max_reported_differences: int = MAX_REPORTED_DIFFERENCES,
) -> CsvComparison:
    """Compare CSV structure, order, text, and numeric values.

    Header names and their order must match exactly. Data rows are compared in
    their original order. Non-numeric values must be identical, while numeric
    values use the supplied absolute and relative tolerances.
    """

    if max_reported_differences < 1:
        raise ValueError("max_reported_differences must be at least 1")
    absolute = _decimal_tolerance(absolute_tolerance, "absolute_tolerance")
    relative = _decimal_tolerance(relative_tolerance, "relative_tolerance")
    reference_rows = _read_csv(Path(reference_csv))
    packaged_rows = _read_csv(Path(packaged_csv))
    differences = _DifferenceCollector(max_reported_differences)

    if not reference_rows:
        differences.add("Reference CSV is empty and has no header.")
    if not packaged_rows:
        differences.add("Packaged CSV is empty and has no header.")
    if not reference_rows or not packaged_rows:
        return CsvComparison(
            matches=False,
            differences=differences.finish(),
            difference_count=differences.count,
            data_rows_compared=0,
            columns_compared=0,
        )

    reference_header = reference_rows[0]
    packaged_header = packaged_rows[0]
    if reference_header != packaged_header:
        differences.add(
            "Header or column order differs: "
            f"reference={reference_header!r}, packaged={packaged_header!r}."
        )

    reference_data = reference_rows[1:]
    packaged_data = packaged_rows[1:]
    if len(reference_data) != len(packaged_data):
        differences.add(
            "Data row count differs: "
            f"reference={len(reference_data)}, packaged={len(packaged_data)}."
        )

    common_rows = min(len(reference_data), len(packaged_data))
    common_columns = min(len(reference_header), len(packaged_header))
    for data_index in range(common_rows):
        csv_row_number = data_index + 2
        reference_row = reference_data[data_index]
        packaged_row = packaged_data[data_index]
        if len(reference_row) != len(reference_header):
            differences.add(
                f"Reference CSV row {csv_row_number} has {len(reference_row)} values; "
                f"its header has {len(reference_header)} columns."
            )
        if len(packaged_row) != len(packaged_header):
            differences.add(
                f"Packaged CSV row {csv_row_number} has {len(packaged_row)} values; "
                f"its header has {len(packaged_header)} columns."
            )

        row_columns = min(len(reference_row), len(packaged_row), common_columns)
        for column_index in range(row_columns):
            reference_text = reference_row[column_index]
            packaged_text = packaged_row[column_index]
            if reference_text == packaged_text:
                continue

            column_name = reference_header[column_index]
            reference_number = _numeric_value(reference_text)
            packaged_number = _numeric_value(packaged_text)
            location = f"CSV row {csv_row_number}, column {column_index + 1} ({column_name!r})"
            if reference_number is None or packaged_number is None:
                differences.add(
                    f"{location} differs: reference={reference_text!r}, "
                    f"packaged={packaged_text!r}."
                )
                continue
            if not reference_number.is_finite() or not packaged_number.is_finite():
                differences.add(
                    f"{location} contains different or non-finite numeric text: "
                    f"reference={reference_text!r}, packaged={packaged_text!r}."
                )
                continue

            absolute_difference = abs(reference_number - packaged_number)
            allowed_difference = max(
                absolute,
                relative * max(abs(reference_number), abs(packaged_number)),
            )
            if absolute_difference > allowed_difference:
                differences.add(
                    f"{location} numeric value differs: reference={reference_text!r}, "
                    f"packaged={packaged_text!r}, difference={absolute_difference}, "
                    f"allowed={allowed_difference}."
                )

    return CsvComparison(
        matches=differences.count == 0,
        differences=differences.finish(),
        difference_count=differences.count,
        data_rows_compared=common_rows,
        columns_compared=common_columns,
    )


def _default_working_directory(executable: Path) -> Path:
    executable = executable.resolve()
    if executable.parent.name == "MacOS" and executable.parent.parent.name == "Contents":
        resources = executable.parent.parent / "Resources" / "CellLumen"
        if resources.is_dir():
            return resources
    if executable.parent.name == "build" and (executable.parent.parent / "config").is_dir():
        return executable.parent.parent
    return executable.parent


def run_backend(
    name: str,
    executable: Path,
    input_tiff: Path,
    config: Path,
    initial_prior: Path | None,
    output_directory: Path,
    working_directory: Path,
    *,
    seed: int,
    threads: int,
    timeout_seconds: float,
) -> BackendRun:
    csv_path = output_directory / "cell_lumen.csv"
    command = [
        str(executable),
        "--cell-lumen",
        str(input_tiff),
        str(output_directory),
        str(config),
        str(csv_path),
    ]
    if initial_prior is not None:
        command.append(str(initial_prior))

    environment = os.environ.copy()
    environment.update(
        {
            "CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF": "1",
            "CELLUNIVERSE_SEED": str(seed),
            "CELLUNIVERSE_THREADS": str(threads),
            "OMP_NUM_THREADS": str(threads),
        }
    )
    try:
        completed = subprocess.run(
            command,
            cwd=working_directory,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return BackendRun(
            name=name,
            command=tuple(command),
            csv_path=csv_path,
            returncode=None,
            stdout=_decode_timeout_output(exc.stdout),
            stderr=_decode_timeout_output(exc.stderr),
            error=f"timed out after {timeout_seconds:g} seconds",
        )
    except OSError as exc:
        return BackendRun(
            name=name,
            command=tuple(command),
            csv_path=csv_path,
            returncode=None,
            stdout="",
            stderr="",
            error=str(exc),
        )
    return BackendRun(
        name=name,
        command=tuple(command),
        csv_path=csv_path,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _decode_timeout_output(output: str | bytes | None) -> str:
    if output is None:
        return ""
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return output


def _existing_file(text: str) -> Path:
    path = Path(text).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file does not exist: {path}")
    return path


def _existing_directory(text: str) -> Path:
    path = Path(text).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"directory does not exist: {path}")
    return path


def _uint32(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seed must be an integer") from exc
    if value < 0 or value > 0xFFFFFFFF:
        raise argparse.ArgumentTypeError("seed must be between 0 and 4294967295")
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be an integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return value


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a number") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("value must be a finite number greater than 0")
    return value


def _nonnegative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a number") from exc
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("value must be a finite nonnegative number")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the reference and packaged Cell Lumen executables with the same "
            "inputs, then strictly compare their output CSV files."
        )
    )
    parser.add_argument(
        "--reference",
        "--reference-executable",
        dest="reference",
        type=_existing_file,
        required=True,
        help="Reference CellUniverse executable.",
    )
    parser.add_argument(
        "--packaged",
        "--packaged-executable",
        dest="packaged",
        type=_existing_file,
        required=True,
        help="CellLumenBackend executable copied into the app bundle.",
    )
    parser.add_argument("--tiff", type=_existing_file, required=True, help="Input TIFF frame or stack.")
    parser.add_argument("--config", type=_existing_file, required=True, help="Cell Lumen YAML configuration.")
    parser.add_argument(
        "--initial-prior",
        type=_existing_file,
        help="Optional initial CSV passed as the final Cell Lumen argument.",
    )
    parser.add_argument("--seed", type=_uint32, default=DEFAULT_SEED, help=f"Fixed random seed (default: {DEFAULT_SEED}).")
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=DEFAULT_THREADS,
        help=f"Fixed backend thread count (default: {DEFAULT_THREADS}).",
    )
    parser.add_argument(
        "--absolute-tolerance",
        type=_nonnegative_float,
        default=DEFAULT_ABSOLUTE_TOLERANCE,
        help=f"Maximum absolute numeric difference (default: {DEFAULT_ABSOLUTE_TOLERANCE:g}).",
    )
    parser.add_argument(
        "--relative-tolerance",
        type=_nonnegative_float,
        default=DEFAULT_RELATIVE_TOLERANCE,
        help=f"Maximum relative numeric difference (default: {DEFAULT_RELATIVE_TOLERANCE:g}).",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Timeout for each backend in seconds (default: {DEFAULT_TIMEOUT_SECONDS:g}).",
    )
    parser.add_argument(
        "--reference-working-directory",
        type=_existing_directory,
        help="Override the reference backend working directory.",
    )
    parser.add_argument(
        "--packaged-working-directory",
        type=_existing_directory,
        help="Override the packaged backend working directory.",
    )
    return parser


def _tail(text: str, line_count: int = 40) -> str:
    lines = text.rstrip().splitlines()
    return "\n".join(lines[-line_count:])


def _print_failed_run(run: BackendRun) -> None:
    print(f"\n{run.name} command: {shlex.join(run.command)}", file=sys.stderr)
    if run.error:
        print(f"{run.name} error: {run.error}", file=sys.stderr)
    if run.stdout.strip():
        print(f"{run.name} stdout (last 40 lines):\n{_tail(run.stdout)}", file=sys.stderr)
    if run.stderr.strip():
        print(f"{run.name} stderr (last 40 lines):\n{_tail(run.stderr)}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    reference_cwd = args.reference_working_directory or _default_working_directory(args.reference)
    packaged_cwd = args.packaged_working_directory or _default_working_directory(args.packaged)

    print("Cell Lumen backend equivalence check")
    print(f"Reference executable: {args.reference}")
    print(f"Packaged executable:  {args.packaged}")
    print(f"Input TIFF:           {args.tiff}")
    print(f"YAML config:          {args.config}")
    print(f"Initial prior:        {args.initial_prior or '<none>'}")
    print(f"Fixed seed:           {args.seed}")
    print(f"Fixed threads:        {args.threads}")
    print("Preview TIFF writing: skipped")

    with tempfile.TemporaryDirectory(prefix="cell_lumen_backend_verify_") as temporary:
        root = Path(temporary)
        reference_output = root / "reference"
        packaged_output = root / "packaged"
        reference_output.mkdir()
        packaged_output.mkdir()

        print("\nRunning reference backend...")
        reference_run = run_backend(
            "Reference",
            args.reference,
            args.tiff,
            args.config,
            args.initial_prior,
            reference_output,
            reference_cwd,
            seed=args.seed,
            threads=args.threads,
            timeout_seconds=args.timeout,
        )
        print("Running packaged backend...")
        packaged_run = run_backend(
            "Packaged",
            args.packaged,
            args.tiff,
            args.config,
            args.initial_prior,
            packaged_output,
            packaged_cwd,
            seed=args.seed,
            threads=args.threads,
            timeout_seconds=args.timeout,
        )

        reference_status = reference_run.returncode if reference_run.returncode is not None else "not available"
        packaged_status = packaged_run.returncode if packaged_run.returncode is not None else "not available"
        print(f"Reference exit status: {reference_status}")
        print(f"Packaged exit status:  {packaged_status}")

        failures: list[str] = []
        if reference_run.returncode != packaged_run.returncode:
            failures.append(
                "Exit statuses differ: "
                f"reference={reference_status}, packaged={packaged_status}."
            )
        if reference_run.returncode != 0:
            failures.append(f"Reference backend did not finish successfully (status {reference_status}).")
        if packaged_run.returncode != 0:
            failures.append(f"Packaged backend did not finish successfully (status {packaged_status}).")

        comparison: CsvComparison | None = None
        if not failures:
            if not reference_run.csv_path.is_file():
                failures.append("Reference backend did not create the requested CSV file.")
            if not packaged_run.csv_path.is_file():
                failures.append("Packaged backend did not create the requested CSV file.")
        if not failures:
            comparison = compare_csv_files(
                reference_run.csv_path,
                packaged_run.csv_path,
                absolute_tolerance=args.absolute_tolerance,
                relative_tolerance=args.relative_tolerance,
            )
            if not comparison.matches:
                failures.extend(comparison.differences)

        if failures:
            print("\nFAIL: packaged Cell Lumen backend does not match the reference.", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            if reference_run.returncode != 0 or reference_run.error:
                _print_failed_run(reference_run)
            if packaged_run.returncode != 0 or packaged_run.error:
                _print_failed_run(packaged_run)
            return 1

        assert comparison is not None
        print(
            f"CSV comparison: {comparison.data_rows_compared} data row(s), "
            f"{comparison.columns_compared} column(s), original order preserved."
        )
        print(
            "PASS: packaged Cell Lumen backend matches the reference "
            f"(absolute tolerance {args.absolute_tolerance:g}, "
            f"relative tolerance {args.relative_tolerance:g})."
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
