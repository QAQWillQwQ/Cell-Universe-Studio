"""Visible identity of the UI and backend selected for the next detection."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..algorithms.native_runtime import CellLumenRuntime, runtime_for_config


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def detection_runtime_identity(
    runtime: CellLumenRuntime, config: Path, ui_source: Path,
) -> tuple[str, str]:
    """Report file identity, without claiming the model has run."""
    try:
        ui_hash = file_digest(ui_source)
    except OSError:
        ui_hash = "unavailable"
    prefix = f"Studio ML receipts v1 · UI {ui_hash[:10]}"
    try:
        selected = runtime_for_config(runtime, config)
        backend_hash = file_digest(selected.binary)
    except (OSError, ValueError) as exc:
        return f"{prefix} · backend unavailable", f"UI: {ui_source}\nBackend check: {exc}"
    return (
        f"{prefix} · backend {backend_hash[:10]}",
        f"UI: {ui_source}\nUI SHA256: {ui_hash}\n"
        f"Backend: {selected.binary}\nBackend SHA256: {backend_hash}\n"
        f"Backend source: {selected.source}\nSelected YAML: {config}\n"
        "This identifies the next run. The completion receipt confirms whether ML actually ran.",
    )
