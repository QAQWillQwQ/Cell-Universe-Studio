"""Small replay index: pointers only; original algorithm evidence stays in place."""
import json
import os
import sys
from pathlib import Path

SCHEMA = 'celluniverse_replay_catalog_v1'
DEFAULT_CATALOG = Path('/Volumes/T9/🦠Cell Universe/🟣Output/1️⃣🧪Experiment🔬/Algorithm_Replays/catalog.json')
RECENT_KEY = 'diagnostics/recent_replays_v1'


def catalog_location(settings=None):
    configured = os.environ.get('CELL_UNIVERSE_REPLAY_CATALOG', '').strip()
    if configured:
        return Path(configured).expanduser(), False
    if getattr(sys, 'frozen', False):
        from ..runtime.output_storage import output_root
        # A new installation has no recorded runs or user-maintained index yet.
        return output_root(settings) / 'Algorithm_Replays' / 'catalog.json', True
    return DEFAULT_CATALOG, False


def entry_label(entry):
    scope = entry.get('replay_scope', '')
    kind = 'Final decisions only' if scope == 'recorded_final_decisions_only' else (
        'Recorded trials' if scope in ('actual_trials', 'recorded_trials') else 'Recorded run')
    frame_range = f"f{entry.get('frame_start', '?')}–{entry.get('frame_end', '?')}"
    parts = [str(entry.get('dataset') or 'Dataset unknown'), frame_range, kind, str(entry.get('status') or 'unknown status')]
    if entry.get('label'):
        parts.append(str(entry['label']))
    return ' | '.join(parts)


def read_catalog(path, recents=(), *, missing_ok=False):
    """Bounded file read, no directory walk and no event or TIFF reads."""
    path = Path(path)
    note, entries = '', []
    try:
        with path.open('rb') as stream:
            raw = stream.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError('Replay catalog exceeds 2 MB')
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get('schema') != SCHEMA:
            raise ValueError('Unsupported replay catalog format')
        rows = payload.get('entries', [])
        if not isinstance(rows, list):
            raise ValueError('Replay entries must be a list')
        entries = rows[:200]
    except (OSError, ValueError, TypeError) as error:
        if not (missing_ok and isinstance(error, FileNotFoundError)):
            note = f'Catalog unavailable; showing recent replays. {error}'
    found = {}
    for row in [*entries, *list(recents)[:20]]:
        if not isinstance(row, dict) or not isinstance(row.get('manifest_path'), str):
            continue
        target = Path(row['manifest_path']).expanduser()
        if not target.is_absolute():
            target = path.parent / target
        key = str(target)
        found.setdefault(key, dict(row, manifest_path=key))
    return list(found.values()), note


def trace_entry(trace):
    from .replay_reference import dataset_position
    position = dataset_position(trace)
    frames = sorted(trace.frames)
    return dict(manifest_path=str(trace.path), dataset=f'Pos{position}' if position is not None else trace.manifest.get('dataset', trace.path.parent.name),
                frame_start=frames[0], frame_end=frames[-1],
                replay_scope=trace.manifest.get('replay_scope', 'recorded_trials'),
                status=trace.manifest.get('status', 'unknown'))
