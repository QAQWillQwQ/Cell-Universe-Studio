"""Select numbered TIFF observations, keeping sibling crops out of a sequence."""
from pathlib import Path
import re


def frame_number(path):
    """Match a TIFF time index before channel or Z, or use its trailing number."""
    path = Path(path)
    if path.name.startswith('.') or path.suffix.lower() not in ('.tif', '.tiff'):
        return None
    stem = path.stem
    marker = re.search(r'(?:^|[^a-z0-9])(?:timepoint|frame|time|tp|t)[ _.]*(-?\d+)', stem, re.I)
    if marker:
        suffix = stem[marker.end():]
        if suffix and suffix[0].isalnum():
            # Microscopes can append channel and depth without separators, e.g. t003c1z02.
            if not re.fullmatch(r'(?:(?:channel|ch|c|z)\d+)+(?:[^a-z0-9].*)?', suffix, re.I):
                return None
        frame = int(marker.group(1))
        return frame if frame >= 0 else None
    if re.fullmatch(r'-\d+', stem):
        return None
    trailing = re.search(r'(\d+)$', stem)
    return int(trailing.group(1)) if trailing else None


def derived_from(candidate, original):
    if not candidate.stem.casefold().startswith(original.stem.casefold()):
        return False
    return re.fullmatch(
        r'[_ -]+(?:(?:left|right|top|bottom)[_ -]+half|crop(?:ped)?(?:[_ -].*)?|preview|thumbnail)',
        candidate.stem[len(original.stem):], re.I) is not None


def select_frames(directory):
    groups = {}
    for path in sorted(Path(directory).iterdir()):
        if not path.is_file() or path.name.startswith('.') or path.suffix.lower() not in ('.tif', '.tiff'):
            continue
        frame = frame_number(path)
        if frame is None:
            raise ValueError('Unrecognized TIFF frame: ' + str(path))
        groups.setdefault(frame, []).append(path.resolve())
    selected, excluded = {}, []
    for frame, candidates in sorted(groups.items()):
        originals = [p for p in candidates if all(p == q or derived_from(q, p) for q in candidates)]
        if len(originals) != 1:
            raise ValueError(f'Multiple TIFF files represent frame {frame}: '
                             + ', '.join(p.name for p in candidates)
                             + '. Choose one acquisition or channel; these are not identifiable sibling crops.')
        original = originals[0]
        selected[frame] = original
        if len(candidates) > 1:
            excluded.append(dict(frame=frame, selected=str(original),
                                 excluded=[str(p) for p in candidates if p != original],
                                 reason='Sibling crop or preview; complete original is present'))
    return selected, excluded


def discover_frames(directory, start, end):
    selected, _ = select_frames(directory)
    missing = sorted(set(range(start, end + 1)) - selected.keys())
    if missing:
        raise ValueError(f'Consecutive TIFF frames missing: {missing}')
    return {f: p for f, p in selected.items() if start <= f <= end}
