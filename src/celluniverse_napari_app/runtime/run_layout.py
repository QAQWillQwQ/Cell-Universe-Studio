"""Public file and folder names for a supervised Studio run.

The launch manifest selects the layout for the entire lifetime of a run.
Older runs keep their original paths, including the paths in frozen receipts.
"""
from pathlib import Path
import re

LEGACY_SETUP = "studio_session_input.json"
SETUP_NAME = "Run setup.json"
RUN_NAMES = {
    LEGACY_SETUP: SETUP_NAME,
    "accepted": "Accepted cell CSVs",
    "editor_drafts": "Manual edit drafts",
    "transitions": "Frame calculations",
    "reviews": "Cell review records",
    "interrupted": "Interrupted frame calculations",
    "engine": "Algorithm snapshot",
    "timing": "Stage timings",
    "history_sources": "Preserved starting CSVs",
    "view_settings": "Viewer settings",
    "engine_unused_delivery": "Internal algorithm exports",
    "status.json": "Run status.json",
    "session.json": "Prepared run.json",
    "ledger.json": "Accepted frame history.json",
    "request.json": "Review request.json",
    "session.lock": "Worker.lock",
    "pause_requested.json": "Pause request.json",
    "engine_dispatch.yaml": "Algorithm settings.yaml",
    "studio_engine_binding.json": "Runtime location.json",
    "studio_worker.log": "Algorithm run.log",
    "result.csv": "Final cell annotations.csv",
}


def readable_layout(root):
    root = Path(root)
    return (root / SETUP_NAME).is_file() or (root / RUN_NAMES["session.json"]).is_file()


def run_path(root, key):
    """Resolve a top-level protocol name inside this specific run."""
    root = Path(root)
    return root / (RUN_NAMES[key] if readable_layout(root) else key)

def dataset_file_tag(name):
    """Keep readable Unicode names within one portable filename component."""
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return clean.encode("utf-8")[:120].decode("utf-8", errors="ignore") or "Dataset"
