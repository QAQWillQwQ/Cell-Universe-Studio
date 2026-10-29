"""Filename and folder review status shared by library writers and the UI.

This only recognizes explicit review markers. An unmarked file is a reference
snapshot, not a scientific claim that every annotation has been verified.
Callers pass a path relative to the annotation library when one is known.
"""
from pathlib import Path
import re

_UNFINISHED = re.compile(r"(?:^|[^a-z])(?:unfinished|incomplete|drafts?)(?:$|[^a-z])", re.I)
_CANDIDATE = re.compile(
    r"(?:^|[^a-z])(?:needs[ _.-]*review|unreviewed|predicted(?:[ _.-]*lineage)?|candidates?)(?:$|[^a-z])",
    re.I,
)


def annotation_status(relative: Path) -> str:
    """Keep unfinished work separate; never count predictions as finished GT."""
    path = Path(relative)
    if any(_UNFINISHED.search(part) for part in path.parts[:-1]):
        return "unfinished"
    if any(_CANDIDATE.search(part) for part in (*path.parts[:-1], path.stem)):
        return "candidate"
    return "reference"
