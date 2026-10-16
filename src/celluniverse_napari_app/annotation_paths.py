"""Bounded, read-only discovery of a dataset's human CSV directory."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path


def words(value):
    # The data provider is spelled PAVAK on disk and Pavac in config.
    value = str(value).casefold().replace("pavak", "pavac")
    return set(re.findall(r"[a-z]+|\d+", value))


def position(value):
    match = re.fullmatch(r"pos[ _-]*0*(\d+)", str(value), re.IGNORECASE)
    return int(match[1]) if match else None


def dataset_directory(source):
    source = Path(source).expanduser().resolve(strict=False)
    folder = source.parent if source.suffix.casefold() in {".tif", ".tiff"} else source
    return next((p for p in (folder, *folder.parents) if position(p.name) is not None), folder)


def dataset_output_key(source):
    return "initializer/dataset_output/" + hashlib.sha256(str(dataset_directory(source)).encode()).hexdigest()


def directories(folder):
    try:
        return sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return []


def human_score(folder):
    tokens = words(folder.name)
    compact = "".join(sorted(tokens))
    if tokens & {"auto", "algorithm", "prediction", "predictions", "output", "outputs", "backup", "history"}:
        return 0
    score = 100 if tokens & {"human", "manual", "curated"} else 0
    if "annotation" in compact or "anotation" in compact or "groundtruth" in compact or "gt" in tokens:
        score += 60
    return score


def human_directory(dataset):
    children = directories(dataset)
    candidates = [(human_score(p), p) for p in children]
    candidates += [(human_score(p), p) for parent in children if human_score(parent)
                   for p in directories(parent)]
    candidates = [(score, p) for score, p in candidates if score > 0]
    if not candidates:
        return None
    best = max(score for score, _ in candidates)
    matches = [p for score, p in candidates if score == best]
    # Never silently pick an unrelated directory when the names are ambiguous.
    return matches[0] if len(matches) == 1 else None


def discover_annotation_directory(source, config_root):
    dataset = dataset_directory(source)
    local = human_directory(dataset)
    if local is not None:
        return local
    context = set().union(*(words(p.name) for p in (dataset, *list(dataset.parents)[:3])))
    context -= {"users", "volumes", "data", "datasets", "dataset", "config", "clean", "spima", "pos", "dr", "s"}
    pos = position(dataset.name)
    roots = (directories(Path(config_root)) if config_root is not None else [])
    candidates = roots + [p for root in roots for p in directories(root)]
    ranked = []
    for candidate in candidates:
        if pos is not None:
            if position(candidate.name) != pos:
                continue
            overlap = {token for token in context & words(candidate.parent.name)
                       if len(token) >= 3 and not token.isdigit()}
            if not overlap:
                continue  # Position alone does not identify the dataset provider.
            score = len(overlap)
        else:
            if words(candidate.name) != words(dataset.name):
                continue
            score = 1
        target = human_directory(candidate)
        if target is not None:
            ranked.append((score, target))
    if not ranked:
        return None
    best = max(score for score, _ in ranked)
    matches = set(p for score, p in ranked if score == best)
    return next(iter(matches)) if len(matches) == 1 else None
