"""Discover dataset-specific review references; never used by inference."""
import csv
import re
from pathlib import Path

# Explicit reference requested by the user, not inferred from prediction outputs.
REQUESTED_REFERENCE = "🎞️f1~41⚠️Pos1_Lineage_NeedsReview_20261025.180744.csv"


def dataset_position(trace):
    positions = set()
    for row in trace.frames.values():
        # Use recorded acquisition paths, not a replay folder's arbitrary name.
        positions.update(int(n) for n in re.findall(r"(?i)(?:^|[/\\_ -])pos[ _-]?(\d+)(?=[/\\_ .-]|$)", str(row.get("image_path", ""))))
    return next(iter(positions)) if len(positions) == 1 else None


def reference_frames(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"file", "nodeId"}.issubset(reader.fieldnames or []):
            return set()
        return {int(m.group(1)) for row in reader
                if (m := re.search(r"(?:^|[_-])t(\d+)", row.get("file", ""), re.I))}


def discover_reference(trace, cpp_root=None):
    """Only choose a full-coverage lineage reference from this acquisition's GT folder.

    The user's requested NeedsReview reference is preferred, visibly provisional.
    Predicted outputs are never promoted to reference data by filename recency.
    """
    position = dataset_position(trace)
    if position is None:
        return None
    roots = []
    if cpp_root is None:
        from ..runtime.portable_config import locate_cpp_root
        try:
            roots.append(locate_cpp_root())
        except (OSError, ValueError, RuntimeError):
            pass
        # Packaged algorithm resources intentionally omit personal annotations.
        # Search sibling project GT as well, without scanning drives or datasets.
        roots.extend(parent / "C++" for parent in Path(__file__).resolve().parents)
    else:
        roots.append(Path(cpp_root))
    relative = Path("config") / "Cell_Datasets_Ground_Truth" / "Dr.Pavac's Datasets" / f"Pos{position}" / "Human_Annotation"
    folders = {root / relative for root in roots if (root / relative).is_dir()}
    required = set(trace.frames)
    candidates = []
    for path in (path for folder in folders for path in folder.glob("*.csv")):
        name = path.name.lower()
        requested = path.name == REQUESTED_REFERENCE
        if "lineage" not in name or "predict" in name or ("needsreview" in name and not requested):
            continue
        try:
            frames = reference_frames(path)
            if not required.issubset(frames):
                continue
            candidates.append(((requested, "✅" in name, len(frames), path.stat().st_mtime), path))
        except (OSError, ValueError, csv.Error):
            continue
    if not candidates:
        return None
    path = max(candidates, key=lambda item: item[0])[1]
    provisional = "needsreview" in path.name.lower()
    note = ("Provisional reference (NeedsReview): discrepancies require manual confirmation."
            if provisional else "Automatic reference: complete frame coverage; center and explicit lineage checks only.")
    return path, note
