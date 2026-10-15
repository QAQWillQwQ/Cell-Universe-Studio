#!/usr/bin/env python3
"""Run a frozen CellLumen Drosophila sequence without reading ground truth.

The runtime manifest deliberately contains only raw ``<sequence>/tNNN.tif``
inputs.  TRA is evaluated by a separate post-freeze program.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


DEFAULT_DATASET = Path(
    "/Volumes/T9/🦠Cell Universe/💿Data/"
    "Developing Drosophila Melanogaster embryo 7.08G"
)
DEFAULT_RUN_ROOT = Path(
    "/Volumes/T9/🦠Cell Universe/🟣Output/"
    "Drosophila_ZeroMissFirst_20260821/full100_v017_binary_d26273dd_20260821"
)
BASE_CONFIG_RE = re.compile(r"^\s*base_config\s*:\s*(.+?)\s*(?:#.*)?$")
GROUND_TRUTH_PART_RE = re.compile(r"(?:^|_)GT(?:$|_)", re.IGNORECASE)
CELLUNIVERSE_ENV_PREFIX = "CELLUNIVERSE_"
CONTROLLED_CELLUNIVERSE_ENV = {
    "CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF": "1",
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata(path: Path, *, include_hash: bool = True) -> dict:
    stat = path.stat()
    result = {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "mtime_utc": dt.datetime.fromtimestamp(
            stat.st_mtime, tz=dt.timezone.utc
        ).isoformat(),
    }
    if include_hash:
        result["sha256"] = sha256(path)
    return result


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def runtime_input_identity(manifest: dict) -> dict:
    """Fields that must remain byte-identical across a resumed run."""
    return {
        key: value
        for key, value in manifest.items()
        if key not in {"prepared_at_utc", "workers"}
    }


def identity_sha256(manifest: dict) -> str:
    serialized = json.dumps(
        runtime_input_identity(manifest),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def path_mentions_ground_truth(path: Path) -> bool:
    for part in path.parts:
        normalized = part.casefold().replace(" ", "").replace("-", "_")
        if (
            normalized == "tra"
            or "groundtruth" in normalized.replace("_", "")
            or GROUND_TRUTH_PART_RE.search(part)
        ):
            return True
    return False


def controlled_environment(source: dict[str, str]) -> dict[str, str]:
    environment = {
        key: value
        for key, value in source.items()
        if not key.startswith(CELLUNIVERSE_ENV_PREFIX)
    }
    environment.update(CONTROLLED_CELLUNIVERSE_ENV)
    return environment


def parse_csv_ints(text: str) -> list[int]:
    values: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, stop = map(int, part.split("-", 1))
            values.extend(range(start, stop + 1))
        else:
            values.append(int(part))
    return sorted(set(values))


def parse_sequences(text: str) -> list[str]:
    sequences = [part.strip() for part in text.split(",") if part.strip()]
    if not sequences or any(not re.fullmatch(r"\d{2}", seq) for seq in sequences):
        raise ValueError("sequences must be two-digit raw sequence names")
    return sorted(set(sequences))


def config_closure(config: Path) -> list[Path]:
    """Return the base-config closure without interpreting tuning values."""
    ordered: list[Path] = []
    seen: set[Path] = set()

    def visit(path: Path) -> None:
        path = path.resolve()
        if path in seen:
            return
        seen.add(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        base: Path | None = None
        with path.open(errors="strict") as handle:
            for line in handle:
                match = BASE_CONFIG_RE.match(line)
                if match:
                    raw = match.group(1).strip().strip("'\"")
                    base = (path.parent / raw).resolve()
                    break
        if base is not None:
            visit(base)
        ordered.append(path)

    visit(config)
    return ordered


def raw_jobs(dataset_root: Path, sequences: list[str], frames: list[int]) -> list[dict]:
    """Enumerate only raw sequence paths; never scan the dataset directory."""
    root = dataset_root.resolve()
    if path_mentions_ground_truth(root):
        raise RuntimeError(f"ground-truth dataset root rejected at runtime: {root}")
    jobs = []
    for sequence in sequences:
        for frame in frames:
            raw = (root / sequence / f"t{frame:03d}.tif").resolve()
            if raw.parent != root / sequence:
                raise RuntimeError(f"raw input escaped sequence directory: {raw}")
            if path_mentions_ground_truth(raw):
                raise RuntimeError(f"ground-truth path rejected at runtime: {raw}")
            if not raw.is_file():
                raise FileNotFoundError(raw)
            jobs.append({"sequence": sequence, "frame": frame, "raw": raw})
    return jobs


def csv_row_count(path: Path) -> int:
    with path.open(newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def reusable_result(
    previous: dict,
    *,
    job: dict,
    csv_path: Path,
    log_path: Path,
    input_identity_sha256: str,
) -> bool:
    required = {
        "prediction_csv_sha256",
        "run_log_sha256",
        "input_identity_sha256",
        "detected_count",
        "protocol_violations",
    }
    if not required.issubset(previous):
        return False
    if previous.get("exit_code") != 0 or previous.get("complete") is not True:
        return False
    if previous["protocol_violations"]:
        return False
    expected_paths = {
        "raw_path": str(job["raw"]),
        "csv_path": str(csv_path),
        "log_path": str(log_path),
    }
    if any(previous.get(key) != value for key, value in expected_paths.items()):
        return False
    if previous["input_identity_sha256"] != input_identity_sha256:
        return False
    if not csv_path.is_file() or not log_path.is_file():
        return False
    if csv_row_count(csv_path) != previous["detected_count"]:
        return False
    if sha256(csv_path) != previous["prediction_csv_sha256"]:
        return False
    if sha256(log_path) != previous["run_log_sha256"]:
        return False
    return True


def runtime_log_protocol_violations(
    log_path: Path, *, frame_stem: str, detected_count: int
) -> list[str]:
    text = log_path.read_text(errors="replace")
    violations = []
    if "initialPriorClusterCollapseEnabled: 0" not in text:
        violations.append("external_initial_prior_not_proven_disabled")
    prior_match = re.search(
        r"^initialPriorCsvPath:[ \t]*(.*?)[ \t]*$", text, re.MULTILINE
    )
    if prior_match is None or prior_match.group(1):
        violations.append("external_initial_prior_path_not_empty")
    if not re.search(
        rf"^\[CellLumen Output\] skip_tiff=1 frame={re.escape(frame_stem)}\.tif\b",
        text,
        re.MULTILINE,
    ):
        violations.append("skip_tiff_not_confirmed")
    timing = re.search(
        rf"^\[CellLumen Timing Summary\] frame={re.escape(frame_stem)}\.tif "
        r"detected_cells=(\d+)\b",
        text,
        re.MULTILINE,
    )
    if timing is None or int(timing.group(1)) != detected_count:
        violations.append("timing_summary_count_mismatch")
    return violations


def run_one(job: dict, args: argparse.Namespace) -> dict:
    sequence = job["sequence"]
    frame = job["frame"]
    raw: Path = job["raw"]
    seq_dir = args.run_root / f"seq{sequence}"
    frame_dir = seq_dir / f"frame{frame:03d}"
    csv_path = seq_dir / f"frame{frame:03d}.csv"
    log_path = frame_dir / "run.log"
    result_path = frame_dir / "runtime_result.json"
    frame_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and result_path.is_file() and csv_path.is_file():
        with result_path.open() as handle:
            previous = json.load(handle)
        if reusable_result(
            previous,
            job=job,
            csv_path=csv_path,
            log_path=log_path,
            input_identity_sha256=args.input_identity_sha256,
        ):
            previous["resumed"] = True
            return previous

    command = [
        str(args.binary),
        "--cell-lumen",
        str(raw),
        str(frame_dir),
        str(args.config),
        str(csv_path),
    ]
    env = controlled_environment(os.environ)
    started = utc_now()
    begin = time.monotonic()
    with log_path.open("w") as log:
        log.write("[No-GT protocol] runtime inputs are raw TIFF + frozen config only\n")
        log.write(f"[No-GT protocol] started_utc={started}\n")
        log.write(f"[No-GT protocol] command={json.dumps(command)}\n")
        log.flush()
        completed = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    elapsed = time.monotonic() - begin
    row_count = csv_row_count(csv_path) if completed.returncode == 0 and csv_path.is_file() else None
    protocol_violations = (
        runtime_log_protocol_violations(
            log_path, frame_stem=f"t{frame:03d}", detected_count=row_count
        )
        if completed.returncode == 0 and row_count is not None
        else ["process_or_csv_incomplete"]
    )
    is_complete = (
        completed.returncode == 0
        and row_count is not None
        and not protocol_violations
    )
    result = {
        "sequence": sequence,
        "frame": frame,
        "raw_path": str(raw),
        "csv_path": str(csv_path),
        "log_path": str(log_path),
        "started_utc": started,
        "finished_utc": utc_now(),
        "elapsed_seconds": elapsed,
        "exit_code": completed.returncode,
        "detected_count": row_count,
        "skip_tiff": True,
        "complete": is_complete,
        "input_identity_sha256": args.input_identity_sha256,
        "prediction_csv_sha256": sha256(csv_path) if is_complete else None,
        "run_log_sha256": sha256(log_path),
        "protocol_violations": protocol_violations,
        "resumed": False,
    }
    atomic_json(result_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run frozen Drosophila raw sequences without GT/TRA access."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sequences", default="01,02")
    parser.add_argument("--frames", default="0-49")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.run_root = args.run_root.resolve()
    args.binary = args.binary.resolve()
    args.config = args.config.resolve()

    if args.workers < 1 or args.workers > 4:
        raise ValueError("workers must be in 1..4")
    sequences = parse_sequences(args.sequences)
    frames = parse_csv_ints(args.frames)
    jobs = raw_jobs(args.dataset_root, sequences, frames)
    configs = config_closure(args.config)
    args.run_root.mkdir(parents=True, exist_ok=True)

    # Freeze the complete raw input identity before any detector process starts.
    manifest = {
        "schema_version": 2,
        "protocol": "raw-only CellLumen; no GT/TRA read before output freeze",
        "prepared_at_utc": utc_now(),
        "dataset_root": str(args.dataset_root),
        "sequences": sequences,
        "frames": frames,
        "job_count": len(jobs),
        "workers": args.workers,
        "skip_tiff": True,
        "environment_policy": {
            "cleared_prefix": CELLUNIVERSE_ENV_PREFIX,
            "set": CONTROLLED_CELLUNIVERSE_ENV,
            "note": (
                "All inherited CELLUNIVERSE_* variables are removed before each "
                "child process, then only the listed values are set."
            ),
        },
        "binary": metadata(args.binary),
        "config_entry": str(args.config),
        "config_closure": [metadata(path) for path in configs],
        "raw_inputs": [
            {
                "sequence": job["sequence"],
                "frame": job["frame"],
                **metadata(job["raw"]),
            }
            for job in jobs
        ],
    }
    manifest_path = args.run_root / "runtime_input_manifest.json"
    if args.resume and manifest_path.is_file():
        with manifest_path.open() as handle:
            frozen_manifest = json.load(handle)
        if runtime_input_identity(frozen_manifest) != runtime_input_identity(manifest):
            raise RuntimeError(
                "resume rejected because binary, config closure, raw manifest, "
                "or requested frame set changed"
            )
        manifest = frozen_manifest
    elif manifest_path.exists():
        raise FileExistsError(
            f"run root already has a frozen manifest; use --resume or a new directory: {manifest_path}"
        )
    else:
        atomic_json(manifest_path, manifest)
    args.input_identity_sha256 = identity_sha256(manifest)
    event_path = args.run_root / "runtime_attempts.json"
    if event_path.is_file():
        with event_path.open() as handle:
            attempts = json.load(handle)
    else:
        attempts = []
    attempts.append(
        {
            "started_at_utc": utc_now(),
            "workers": args.workers,
            "resume": args.resume,
            "prepare_only": args.prepare_only,
            "input_identity_sha256": args.input_identity_sha256,
        }
    )
    atomic_json(event_path, attempts)
    print(f"prepared {len(jobs)} raw-only jobs: {manifest_path}", flush=True)
    if args.prepare_only:
        return

    results: list[dict] = []
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures = {pool.submit(run_one, job, args): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"seq{result['sequence']} f{result['frame']:03d} "
                f"exit={result['exit_code']} cells={result['detected_count']} "
                f"sec={result['elapsed_seconds']:.2f}",
                flush=True,
            )
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    results.sort(key=lambda row: (row["sequence"], row["frame"]))
    atomic_json(args.run_root / "runtime_results.json", results)
    summary_path = args.run_root / "runtime_frame_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    failures = [row for row in results if not row["complete"]]
    prediction_hashes = {}
    for row in results:
        if not row["complete"]:
            continue
        csv_path = Path(row["csv_path"])
        actual_hash = sha256(csv_path)
        if actual_hash != row["prediction_csv_sha256"]:
            raise RuntimeError(f"prediction changed before freeze: {csv_path}")
        prediction_hashes[f"seq{row['sequence']}_frame{row['frame']:03d}"] = actual_hash
    atomic_json(
        args.run_root / "runtime_freeze.json",
        {
            "schema_version": 2,
            "frozen_at_utc": utc_now(),
            "input_identity_sha256": args.input_identity_sha256,
            "runtime_input_manifest_sha256": sha256(manifest_path),
            "job_count": len(results),
            "complete_count": len(results) - len(failures),
            "failure_count": len(failures),
            "prediction_csv_sha256": prediction_hashes,
        },
    )
    if failures:
        raise SystemExit(f"{len(failures)} frame(s) failed; see runtime_results.json")
    print(f"all {len(results)} raw outputs frozen", flush=True)


if __name__ == "__main__":
    main()
