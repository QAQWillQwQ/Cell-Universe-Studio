"""Read compact engine telemetry; never scan TIFFs or perturbation logs."""
from .run_layout import run_path
from copy import deepcopy
import json
from pathlib import Path
import time


class AssistedTimingReader:
    def __init__(self):
        self._root = None
        self._cache = {}

    def _read(self, path):
        path = Path(path)
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        signature = stat.st_mtime_ns, stat.st_size
        cached = self._cache.get(path)
        if cached and cached[0] == signature:
            return cached[1]
        if stat.st_size > (16_000_000 if path.name=='index.json' else 2_000_000):
            raise ValueError('Timing index exceeds the compact read limit')
        value = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value, dict):
            raise ValueError('Timing record is not an object')
        self._cache[path] = signature, value
        return value

    def collect(self, root, status, *, now=None):
        now = time.time() if now is None else now
        root = Path(root)
        if root != self._root:
            self._root, self._cache = root, {}
        index = self._read(run_path(root, 'timing') / 'index.json')
        current = self._read(run_path(root, 'timing') / 'current.json')
        warning = self._read(run_path(root, 'timing') / 'warning.json')
        session = self._read(run_path(root, 'session.json')) or {}
        config = session.get('config', {})
        zero = bool(config.get('initial_accepted_csv')) and config.get('start') == config.get('end')
        available = index is not None or current is not None or zero
        state = status.get('state', status.get('status'))
        # Only compact index/current files change during work. Completed frame
        # entries stay cached; no per-frame directory stat or JSONL tail scan.
        frames = {row['frame']: row for row in (index or {}).get('frames', [])}
        current = deepcopy(current) if current else None
        stale = False
        if current:
            if (state == 'running' and current.get('status') == 'running'
                    and current.get('frame') == status.get('frame')):
                stale = now - float(status.get('updated_unix', now)) > 6.
                delta = 0. if stale else max(0., now-float(current.get('observed_unix', now)))
                for key in ('compute_seconds', 'current_stage_seconds'):
                    if current.get(key) is not None:
                        current[key] += delta
            if state == 'failed' and not current.get('completed') and current.get('frame') == status.get('frame'):
                current['status'] = 'failed'
                for row in current.get('components', []):
                    if row.get('status') == 'running':row['status'] = 'failed'
            frames[current['frame']] = current
        ordered = []
        for key in sorted(frames):
            frame = frames[key]
            # Older engines label a component "failed" when any nested solver
            # call raises. Its caller can reject that proposal and continue.
            if frame.get('status') not in {'failed', 'error'}:
                components = [
                    dict(row, status='completed' if frame.get('completed') else 'measured')
                    if row.get('status') == 'failed' and row.get('failures') else row
                    for row in frame.get('components', [])
                ]
                frame = dict(frame, components=components)
            ordered.append(frame)
        known = [row['compute_seconds'] for row in ordered if row.get('compute_seconds') is not None]
        compute = sum(known) if available and len(known) == len(ordered) else None
        groups = {}
        for frame in ordered:
            for row in frame.get('components', []):
                key = row['key']
                group = groups.setdefault(key, dict(row, exclusive_seconds=None, inclusive_seconds=None, calls=0, failures=0))
                for field in ('exclusive_seconds', 'inclusive_seconds'):
                    if row.get(field) is not None:
                        group[field] = (group[field] or 0.) + float(row[field])
                group['calls'] += int(row.get('calls') or 0)
                group['failures'] += int(row.get('failures') or 0)
                if row.get('status') == 'failed':
                    group['status'] = 'failed'
                elif row.get('status') == 'running' and group.get('status') != 'failed':
                    group['status'] = 'running'
                elif group.get('status') not in {'running','failed'} and row.get('exclusive_seconds') is not None:
                    group['status'] = 'completed'
        request = status.get('request') or {}
        review = (index or {}).get('review_wait_seconds', 0.) if available else None
        if (state == 'needs_review' and request.get('created_unix') is not None
                and request.get('request_id') not in (index or {}).get('review_request_ids',[])):
            pending = max(0., now-float(request['created_unix']))
            review = (review or 0.) + pending
        stop = float(status.get('updated_unix', now)) if state in {'completed', 'failed', 'paused'} else now
        elapsed = max(0., stop-float(session['created_unix'])) if session.get('created_unix') is not None else None
        return dict(available=available, warning=(warning or {}).get('message'), total_compute_seconds=compute, total_elapsed_seconds=elapsed,
                    total_review_wait_seconds=review,
                    current_frame_seconds=current.get('compute_seconds') if current else None,
                    current_stage_seconds=current.get('current_stage_seconds') if current else None,
                    active_component=current.get('active_component') if current and state=='running' else None,
                    current_frame=current.get('frame') if current else status.get('frame'),
                    components=list(groups.values()), frames=ordered, heartbeat_stale=stale,
                    flow_groups=(index or current or {}).get('flow_groups', []),
                    timing_complete=bool(available and all(row.get('timing_complete') for row in ordered)),
                    accounting='Exclusive component seconds can be added. Inclusive seconds include nested work and must not be added.',
                    compute_scope='Algorithm worker wall time; includes IO and validation, excludes human review and between-run pauses. Session elapsed includes waiting.',
                    six_model_note='Constant, affine or quadratic background with mask or smooth body templates. Supported early rejection can stop before all six; calls are not a completion percentage.')
