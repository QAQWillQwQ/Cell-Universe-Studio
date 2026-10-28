from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path


WORKSPACE_NUMBERS = tuple(range(2, 10))
RESERVATION_TIMEOUT_SECONDS = 30.0
_PID_DIRECTORY = Path(tempfile.gettempdir()) / "cell_genesis_studio_workspaces"


def _state_path(workspace_number: int) -> Path:
    return _PID_DIRECTORY / f"workspace_{int(workspace_number)}.pid"


def _read_state(path: Path) -> tuple[int, float] | None:
    try:
        parts = path.read_text(encoding="utf-8").strip().split()
        return int(parts[0]), float(parts[1])
    except (IndexError, OSError, TypeError, ValueError):
        return None


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_stale_state(path: Path) -> bool:
    state = _read_state(path)
    if state is None:
        path.unlink(missing_ok=True)
        return True
    pid, timestamp = state
    if pid > 0 and _pid_is_alive(pid):
        return False
    if pid == 0 and (time.time() - timestamp) < RESERVATION_TIMEOUT_SECONDS:
        return False
    path.unlink(missing_ok=True)
    return True


def reserve_workspace(preferred_number: int = 2) -> int | None:
    """Atomically reserve one helper app number for a new workspace."""
    _PID_DIRECTORY.mkdir(parents=True, exist_ok=True)
    try:
        start = WORKSPACE_NUMBERS.index(int(preferred_number))
    except ValueError:
        start = 0
    ordered = WORKSPACE_NUMBERS[start:] + WORKSPACE_NUMBERS[:start]
    for number in ordered:
        path = _state_path(number)
        if path.exists() and not _remove_stale_state(path):
            continue
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(f"0 {time.time():.6f}\n")
        return number
    return None


def cancel_workspace_reservation(workspace_number: int) -> None:
    path = _state_path(workspace_number)
    state = _read_state(path)
    if state is not None and state[0] == 0:
        path.unlink(missing_ok=True)


def register_workspace_process(workspace_number: int) -> None:
    """Replace the short launch reservation with the real child process id."""
    _PID_DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = _state_path(workspace_number)
    temporary = path.with_suffix(f".pid.{os.getpid()}.tmp")
    temporary.write_text(f"{os.getpid()} {time.time():.6f}\n", encoding="utf-8")
    os.replace(temporary, path)


def release_workspace_process(workspace_number: int) -> None:
    path = _state_path(workspace_number)
    state = _read_state(path)
    if state is not None and state[0] == os.getpid():
        path.unlink(missing_ok=True)


def following_workspace_number(workspace_number: int) -> int:
    try:
        index = WORKSPACE_NUMBERS.index(int(workspace_number))
    except ValueError:
        return WORKSPACE_NUMBERS[0]
    return WORKSPACE_NUMBERS[(index + 1) % len(WORKSPACE_NUMBERS)]
