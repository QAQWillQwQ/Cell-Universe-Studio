"""Portable reference GT identities, separate from private TIFF locations.

No TIFF data, algorithm controller or personal absolute path is inferred here.
A position number alone never identifies its provider. Unknown/renamed datasets
can be associated explicitly with a reference in the Initializer dropdown.
"""
from __future__ import annotations

from .._locations import RESOURCE_ROOT

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from .annotation_paths import dataset_directory, position
from .annotation_status import annotation_status

_REFERENCE_ROOT = RESOURCE_ROOT / 'ground_truth'


@dataclass(frozen=True)
class ReferenceDataset:
    key: str
    title: str
    relative: str
    sequence: str = ""


REFERENCE_DATASETS = tuple(
    ReferenceDataset(f"pavac_pos{i}", f"Pavac - Pos{i}", f"Dr.Pavac's Datasets/Pos{i}") for i in range(9)
) + (
    ReferenceDataset("pavac_original", "Pavac - original low quality dataset", "Dr.Pavac's Datasets/Original_LowQuiality_Dataset"),
    ReferenceDataset("c_elegans_embryo", "C. elegans developing embryo - sequence 01", "C.elegan_Developing_Embryo", "01"),
    ReferenceDataset("drosophila_embryo", "Drosophila embryo - sequence 02", "Drosophila embryo", "02"),
    ReferenceDataset("a549", "A549 lung cancer - sequence 01", "A549 lung cancer", "01"),
    ReferenceDataset("hl60", "HL60 - sequence unconfirmed (manual association)", "HL60"),
)


def reference_root() -> Path:
    return _REFERENCE_ROOT


def is_reference_path(path: Path) -> bool:
    return Path(path).expanduser().resolve().is_relative_to(reference_root().resolve())


@lru_cache(maxsize=1)
def manifest() -> dict:
    try:
        data = json.loads((reference_root() / "manifest.json").read_text(encoding="utf-8"))
        if data.get("schema") != "studio_reference_gt_v1":
            return {}
        return data
    except (OSError, ValueError):
        return {}


def verify_library(root: Path | None = None) -> dict:
    """Build/test gate, never called by frame navigation or rendering."""
    root = (reference_root() if root is None else root).resolve(strict=True)
    document = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if document.get("schema") != "studio_reference_gt_v1" or not document.get("files"):
        raise ValueError("Missing reference GT manifest")
    checked, total_bytes, unfinished_count, candidate_count = set(), 0, 0, 0
    for record in document["files"]:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in record["path"] or ":" in record["path"]:
            raise ValueError("Unsafe reference GT manifest path")
        path = root / relative
        if not path.resolve().is_relative_to(root) or relative.suffix.casefold() != ".csv":
            raise ValueError("Reference GT path escapes the library or is not CSV")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError(f"Reference GT file changed or is incomplete: {relative}")
        status = annotation_status(relative)
        if record.get("status") != status:
            raise ValueError(f"Reference GT status differs from its review markers: {relative}")
        total_bytes += path.stat().st_size
        unfinished_count += status == "unfinished"
        candidate_count += status == "candidate"
        if relative.as_posix().casefold() in checked:
            raise ValueError("Duplicate reference GT path")
        checked.add(relative.as_posix().casefold())
    actual = {p.relative_to(root).as_posix().casefold() for p in root.rglob("*")
              if p.is_file() and p.suffix.casefold() == ".csv" and not p.name.startswith(".")}
    if actual != checked or len(checked) != document.get("csv_files"):
        raise ValueError("Reference GT file list differs from its manifest")
    if (total_bytes != document.get("csv_bytes") or unfinished_count != document.get("unfinished_csv_files")
            or candidate_count != document.get("candidate_csv_files", 0)):
        raise ValueError("Reference GT manifest totals do not match its files")
    if any(p.suffix.casefold() in {".yaml", ".yml", ".py"} for p in root.rglob("*") if p.is_file()):
        raise ValueError("Reference GT library must not contain tuning YAML or code")
    return {"passed": True, "csv_files": len(checked), "unfinished_csv_files": document["unfinished_csv_files"],
            "candidate_csv_files": candidate_count, "csv_bytes": document["csv_bytes"]}


def choices() -> tuple[ReferenceDataset, ...]:
    # One metadata read per process, not filesystem traversal on each frame.
    names = tuple(record.get("path", "") for record in manifest().get("files", ()))
    return tuple(item for item in REFERENCE_DATASETS if any(name.startswith(item.relative + "/") for name in names))


def infer_reference(source: Path, hint: str = "") -> ReferenceDataset | None:
    dataset = dataset_directory(source)
    text = (str(source) + " " + hint).casefold().replace("pavak", "pavac")
    compact = re.sub(r"[^a-z0-9]", "", text)
    key = ""
    if "pavac" in text:
        if "originallow" in compact:
            key = "pavac_original"
        else:
            pos = position(dataset.name)
            if pos is not None:
                key = f"pavac_pos{pos}"
    elif "elegan" in compact or "fluon3dhce" in compact:
        key = "c_elegans_embryo"
    elif "drosophila" in compact or "melanogaster" in compact:
        key = "drosophila_embryo"
    elif "a549" in compact:
        # The original A549 audit explicitly identifies the supplied manual
        # center CSV as sequence 01, not the sequence 02 evaluation input.
        key = "a549"
    # The source CSVs do not identify HL60's image sequence. The owner has
    # explicitly left that identity unconfirmed, so only a manual association
    # may enable these references; a matching frame number is insufficient.
    item = next((item for item in choices() if item.key == key), None)
    if item and item.sequence:
        # Sequence 02 must not inherit sequence 01's GT on matching frame IDs.
        numeric = next((p.name for p in (dataset, *list(dataset.parents)[:2]) if re.fullmatch(r"0[12]", p.name)), None)
        if numeric is not None and numeric != item.sequence:
            return None
    return item


def reference_for(source: Path, selected: str = "", hint: str = "") -> ReferenceDataset | None:
    if selected == "none":
        return None
    if selected:
        return next((item for item in choices() if item.key == selected), None)
    return infer_reference(source, hint)


def search_directories(reference: ReferenceDataset | None) -> tuple[Path, ...]:
    if reference is None:
        return ()
    # Manifest lists each CSV; use exact leaf directories, not a recursive scan
    # of all providers. Historical analysis/support CSVs remain in the snapshot
    # but cannot become misleading "GT exists" notices.
    excluded = {"other", "diagnostics", "tuning", "reports", "backup", "history", "recovery"}
    parents = set()
    for record in manifest().get("files", ()):
        relative = Path(record.get("path", ""))
        if relative.is_absolute() or ".." in relative.parts or not relative.as_posix().startswith(reference.relative + "/"):
            continue
        if any(any(word in part.casefold() for word in excluded) for part in relative.parts[:-1]):
            continue
        parents.add(reference_root() / relative.parent)
    return tuple(sorted(parents))


def writable_dataset_directory(base: Path, source: Path, reference: ReferenceDataset | None) -> Path:
    if reference is not None:
        return Path(base) / "Ground Truth" / reference.relative / "Human_Annotation"
    dataset = dataset_directory(source)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", dataset.name).strip(". ") or "Dataset"
    # Do not reuse a save folder for unrelated generic sequence names.
    import hashlib
    identity = hashlib.sha256(str(dataset).encode("utf-8")).hexdigest()[:8]
    return Path(base) / "Ground Truth" / f"{name}_{identity}"
