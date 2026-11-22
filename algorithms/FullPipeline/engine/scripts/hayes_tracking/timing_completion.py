"""Audit handled infeasible alternatives without rewriting historical timing.

A proved infeasible conditional assignment is a completed rejection, not an
interrupted solver. Only sealed, individually matched receipts justify this
classification. It says nothing about the accuracy of the selected geometry.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


_INFEASIBLE = re.compile(
    r'^RuntimeError: Spatial assignment failed after \d+ iterations: '
    r'The problem is infeasible\. \(HiGHS Status 8: model_status is Infeasible; '
    r'primal_status is [^\r\n)]+\)$')
_FULL_EVENTS = {'component_assignment', 'scene_review', 'tracking_frame',
                'frame_total', 'baseline_total'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _count(value):
    return type(value) is int and value >= 0


def audit_timing_completion(base):
    """Return fail-closed execution failures, handled rejections and bindings.

    High frequency successful spans can suppress events. Their summary counts
    must still add up, and every failure must have an event. The five structural
    stages listed above always emit events and require exact call counts.
    """
    base = Path(base)
    bindings = {}
    snapshots = {}

    def bind(path, expected=None):
        path = Path(path)
        _require(path.is_file() and not path.is_symlink(), 'Missing regular evidence file: ' + str(path))
        digest = _sha(path)
        _require(expected is None or digest == expected, 'Sealed evidence hash mismatch: ' + str(path))
        s = path.stat()
        snapshots[path] = (s.st_size, s.st_mtime_ns, s.st_ino)
        bindings[str(path)] = dict(path=str(path), sha256=digest, size_bytes=s.st_size)
        return path

    def read(path, expected=None):
        return json.loads(bind(path, expected).read_text(encoding='utf-8'))

    try:
        seal = read(base / 'prediction_seal.json')
        _require(seal.get('status') == 'complete', 'Baseline seal is not complete')
        for name in ('manifest', 'lineage', 'events'):
            suffix = '.jsonl' if name == 'events' else '.json'
            expected = seal.get(name + '_sha256')
            _require(isinstance(expected, str), 'Missing baseline seal binding: ' + name)
            bind(base / (name + suffix), expected)
        manifest = json.loads((base / 'manifest.json').read_text())
        _require(manifest.get('status') == 'complete', 'Baseline manifest is not complete')
        scene_hashes = seal.get('scene_review_hashes')
        _require(isinstance(scene_hashes, dict), 'Missing sealed scene review bindings')
        actual_reviews = {p.name for p in (base / 'scene_reviews').glob('*.json')
                          if not p.name.startswith('._')}
        _require(actual_reviews == set(scene_hashes), 'Scene review files differ from sealed bindings')
        if seal.get('scene_review_inputs_sha256'):
            bind(base / 'scene_review_inputs.json', seal['scene_review_inputs_sha256'])
        for name, digest in scene_hashes.items():
            _require(Path(name).name == name and name.endswith('.json'), 'Unsafe scene review binding')
            bind(base / 'scene_reviews' / name, digest)

        summary = read(base / 'timing/timing_summary.json')
        session = summary.get('session_id')
        _require(isinstance(session, str) and re.fullmatch(r'[a-zA-Z0-9_-]+', session), 'Invalid timing session')
        _require(summary.get('schema') == 'hayes_wall_timing_summary_v1', 'Unknown timing summary schema')
        _require(summary.get('status') == 'complete' and summary.get('active_spans') == [], 'Timing is not complete or has active spans')
        saved = read(base / 'timing' / ('timing_summary_' + session + '.json'))
        _require(saved == summary, 'Session summary differs from current summary')
        rows = {}
        totals = defaultdict(lambda: [0, 0])
        for row in summary['frame_stages']:
            key = (row['stage'], row.get('frame'))
            _require(key not in rows and isinstance(key[0], str), 'Duplicate or invalid frame stage')
            _require(_count(row['calls']) and _count(row['failures']) and row['failures'] <= row['calls'], 'Invalid frame stage counts')
            rows[key] = row
            totals[key[0]][0] += row['calls']
            totals[key[0]][1] += row['failures']
        stage_rows = {}
        for row in summary['stages']:
            _require(row['stage'] not in stage_rows, 'Duplicate stage summary')
            _require(_count(row['calls']) and _count(row['failures']), 'Invalid stage counts')
            stage_rows[row['stage']] = [row['calls'], row['failures']]
        _require(dict(totals) == stage_rows, 'Frame and stage summary counts differ')

        events_path = bind(base / 'timing/timing_events.jsonl')
        starts, ends, run_starts, run_ends = {}, {}, [], []
        session_closed = False
        with events_path.open(encoding='utf-8') as stream:
            for line_number, line in enumerate(stream, 1):
                event = json.loads(line)
                _require(event.get('schema') == 'hayes_wall_timing_v1', 'Unknown timing event schema')
                if event.get('session_id') != session:
                    continue
                _require(not session_closed, 'Events occur after timing session ended')
                kind = event.get('event')
                if kind == 'run_start':
                    _require(not run_starts and not starts and not ends, 'Duplicate or late session start')
                    run_starts.append(event)
                elif kind == 'run_end':
                    run_ends.append(event)
                    session_closed = True
                else:
                    _require(run_starts and kind in ('stage_start', 'stage_end'), 'Stage outside known timing session')
                    sid = event['span_id']
                    _require(_count(sid), 'Invalid span ID')
                    target = starts if kind == 'stage_start' else ends
                    _require(sid not in target, 'Duplicate timing span event')
                    target[sid] = dict(event, evidence_line=line_number)
                    if kind == 'stage_end':
                        _require(sid in starts, 'Timing end lacks an earlier start event')
                        for field in ('stage', 'frame', 'parent_span_id'):
                            _require(event.get(field) == starts[sid].get(field), 'Span start and end disagree')
        _require(len(run_starts) == len(run_ends) == 1 and run_ends[0].get('status') == 'complete', 'Timing session did not finish completely')
        _require(run_ends[0].get('elapsed_seconds') == summary.get('elapsed_seconds'), 'Timing elapsed summary mismatch')
        _require(set(starts) <= set(ends), 'Unfinished logged timing spans')
        logged_calls, logged_failures = Counter(), Counter()
        failed = []
        for sid, event in ends.items():
            key = (event['stage'], event.get('frame'))
            _require(key in rows, 'Timing event absent from summary')
            _require(event.get('status') in ('complete', 'failed'), 'Unknown timing end status')
            logged_calls[key] += 1
            if event['status'] == 'failed':
                logged_failures[key] += 1
                failed.append(event)
            else:
                _require(event.get('error') is None, 'Complete span contains an error')
            if sid in starts:
                _require(event['monotonic'] >= starts[sid]['monotonic'], 'Negative span duration')
        for key, row in rows.items():
            _require(logged_failures[key] == row['failures'], 'Failure event and summary counts differ')
            _require(logged_calls[key] <= row['calls'], 'Logged call count exceeds summary')
            if key[0] in _FULL_EVENTS:
                _require(logged_calls[key] == row['calls'], 'Structural stage call count mismatch')
        handled = []
        expected = Counter()
        for event in failed:
            _require(event['stage'] == 'component_assignment' and _INFEASIBLE.fullmatch(event.get('error', '')), 'Unclassified execution failure: ' + str(event.get('error')))
            frame = event.get('frame')
            _require(type(frame) is int, 'Conditional rejection lacks a frame')
            sid = event['span_id']
            _require(sid in starts, 'Conditional rejection lacks a start event')
            ancestor = starts[sid].get('parent_span_id')
            chain, seen = [], {sid}
            child = starts[sid]
            while ancestor is not None:
                _require(ancestor not in seen and ancestor in starts and ancestor in ends, 'Broken rejection parent span chain')
                seen.add(ancestor)
                a, z = starts[ancestor], ends[ancestor]
                _require(z['status'] == 'complete' and z.get('error') is None, 'Rejection parent did not complete')
                _require(a['monotonic'] <= child['monotonic'] and z['monotonic'] >= ends[sid]['monotonic'], 'Rejection falls outside parent span')
                _require(a.get('frame') in (None, frame), 'Rejection parent frame differs')
                chain.append(a['stage']); child = a; ancestor = a.get('parent_span_id')
            _require(chain == ['scene_review', 'tracking_frame', 'frame_total', 'baseline_total'], 'Unknown rejection context')
            reason = event['error'].removeprefix('RuntimeError: ')
            expected[(frame, reason)] += 1
            handled.append(dict(frame=frame, span_id=sid, timing_event_line=event['evidence_line'],
                reason=reason, classification='completed_infeasible_alternative',
                scope='Conditional alternative was proved infeasible; selected geometry accuracy is not established.'))

        receipts = defaultdict(list)
        for name in sorted(scene_hashes):
            match = re.fullmatch(r'f(\d+)\.json', name)
            _require(match is not None, 'Unknown scene review filename')
            frame = int(match.group(1))
            review = json.loads((base / 'scene_reviews' / name).read_text())
            _require(review.get('frame') == frame, 'Scene review frame differs')
            proposals = review.get('component_review', {}).get('proposals', [])
            for index, proposal in enumerate(proposals):
                if proposal.get('status') == 'infeasible':
                    receipts[(frame, proposal.get('reason'))].append(dict(
                        path=str(base / 'scene_reviews' / name),
                        field=f'component_review/proposals/{index}'))
        _require(Counter({key: len(value) for key, value in receipts.items()}) == expected,
                 'Infeasible proposal receipts do not match failed spans one for one')
        for rejection in handled:
            rejection['receipt'] = receipts[(rejection['frame'], rejection['reason'])].pop(0)
        for path, snapshot in snapshots.items():
            s = path.stat()
            _require((s.st_size, s.st_mtime_ns, s.st_ino) == snapshot, 'Evidence changed during timing audit')
        return dict(execution_failures=[], handled_rejections=handled,
                    evidence_bindings=list(bindings.values()), session_id=session,
                    status='complete_with_handled_rejections' if handled else 'complete',
                    original_timing_failures=sum(row['failures'] for row in summary['stages']))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return dict(execution_failures=[dict(file=str(base / 'timing/timing_summary.json'),
                    status='timing_completion_audit_failed', reason=type(exc).__name__ + ': ' + str(exc))],
                    handled_rejections=[], evidence_bindings=list(bindings.values()), status='blocked')
