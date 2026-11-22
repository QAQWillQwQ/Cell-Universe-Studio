"""Wall timing for the development pipeline, independent of scientific scores.

Exclusive stage seconds can be added. Inclusive seconds contain child spans and
must not be summed. High frequency spans may suppress individual events while
remaining in the frame and run summaries. Times include instrumentation cost.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import time
import uuid

_ACTIVE = ContextVar('hayes_run_timing', default=None)

# Publish only broad work boundaries. Per-candidate perturbation and residual
# spans remain in the timing ledger, never thousands of GUI status writes.
LIVE_STAGES = frozenset({'input_provenance', 'source_snapshot', 'frame_total',
    'native_detection_process', 'image_read', 'tracking_frame',
    'initial_assignment', 'scene_review', 'effect_summary',
    'checkpoint_write', 'final_events_assembly', 'baseline_process',
    'temporal', 'joint', 'texture', 'family', 'transient', 'supported',
    'ownership', 'evidence', 'final_volume_review', 'csv_export_validation',
    'final_validation', 'preflight', 'baseline_validation'})


def current():
    return _ACTIVE.get()


@contextmanager
def activate(recorder):
    token = _ACTIVE.set(recorder)
    try:
        yield recorder
    finally:
        _ACTIVE.reset(token)


@contextmanager
def span(name, *, events=True, **metadata):
    recorder = current()
    if recorder is None:
        yield
    else:
        with recorder.span(name, events=events, **metadata):
            yield


class Recorder:
    def __init__(self, output, *, clock=time.perf_counter, console=True):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.clock, self.console = clock, console
        self.session_id = uuid.uuid4().hex
        self.path = self.output/'timing_events.jsonl'
        # Every invocation has its own session ID. Append preserves earlier
        # attempts instead of silently replacing timing after a resume.
        self.stream = self.path.open('a', encoding='utf-8')
        self.started = self.clock()
        self.started_unix = time.time()
        self._last_live = float('-inf')
        self.stack, self.rows = [], {}
        self.root_seconds = 0.
        self.next_span = 0
        self.closed = False
        self._emit(dict(event='run_start', monotonic=self.started))
        self._activity()

    def _live_snapshot(self, *, force=False, status='running'):
        now = self.clock()
        if not force and now - self._last_live < 1.0:
            return
        self._last_live = now
        value = self.summary(status, ended=now)
        rows = {(r['stage'], r['frame']): dict(r) for r in value['frame_stages']}
        active = []
        for index, item in enumerate(self.stack):
            elapsed = max(0., now-item['start'])
            child_live = max(0., now-self.stack[index+1]['start']) if index+1 < len(self.stack) else 0.
            exclusive = max(0., elapsed-item['children']-child_live)
            key = item['name'], item['metadata'].get('frame')
            row = rows.setdefault(key, dict(stage=key[0], frame=key[1], calls=0, failures=0,
                                            inclusive_seconds=0., exclusive_seconds=0.))
            row['inclusive_seconds'] += elapsed; row['exclusive_seconds'] += exclusive
            active.append(dict(stage=key[0], frame=key[1], elapsed_seconds=elapsed))
        stages = {}
        for row in rows.values():
            group = stages.setdefault(row['stage'], dict(stage=row['stage'], calls=0, failures=0,
                              inclusive_seconds=0., exclusive_seconds=0.))
            for key in ('calls', 'failures', 'inclusive_seconds', 'exclusive_seconds'):
                group[key] += row[key]
        value.update(schema='hayes_live_timing_v1', generated_unix=time.time(),
                     started_unix=self.started_unix, active_details=active,
                     stages=list(stages.values()), frame_stages=list(rows.values()))
        value['accounted_exclusive_seconds'] = sum(row['exclusive_seconds'] for row in rows.values())
        path = self.output/'timing_live.json'; temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(value, allow_nan=False), encoding='utf-8'); temporary.replace(path)

    def _activity(self, status='running'):
        """One atomic, bounded current activity record, separate from scores."""
        active = next((item for item in reversed(self.stack) if item['name'] in LIVE_STAGES), None)
        value = dict(schema='hayes_live_activity_v1', session_id=self.session_id,
                     status=status, updated_unix=time.time(),
                     stage=active['name'] if active else None,
                     frame=active['metadata'].get('frame') if active else None,
                     fraction=None)
        path = self.output / 'live_activity.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
        temporary.replace(path)

    def _emit(self, value):
        self.stream.write(json.dumps(dict(schema='hayes_wall_timing_v1',
            session_id=self.session_id, wall_unix=time.time(), **value),
            ensure_ascii=False, allow_nan=False)+'\n')
        self.stream.flush()

    @contextmanager
    def span(self, name, *, events=True, **metadata):
        if self.closed:
            raise RuntimeError('Cannot time work after recorder closes')
        if not name:
            raise ValueError('Timing span needs a name')
        inherited = dict(self.stack[-1]['metadata']) if self.stack else {}
        inherited.update(metadata)
        item = dict(id=self.next_span, name=name, metadata=inherited,
                    start=self.clock(), children=0.)
        self.next_span += 1
        parent = self.stack[-1]['id'] if self.stack else None
        self.stack.append(item)
        self._live_snapshot(force=name in LIVE_STAGES)
        if name in LIVE_STAGES:
            self._activity()
        if events:
            self._emit(dict(event='stage_start', span_id=item['id'], parent_span_id=parent,
                            stage=name, monotonic=item['start'], **inherited))
        status, error = 'complete', None
        try:
            yield
        except BaseException as exc:
            status, error = 'failed', type(exc).__name__+': '+str(exc)
            raise
        finally:
            end = self.clock()
            elapsed = max(0., end-item['start'])
            exclusive = max(0., elapsed-item['children'])
            if self.stack.pop() is not item:
                raise RuntimeError('Timing spans exited out of order')
            if name in LIVE_STAGES:
                self._activity(status if status == 'failed' else 'running')
            if self.stack:
                self.stack[-1]['children'] += elapsed
            else:
                self.root_seconds += elapsed
            key = (name, inherited.get('frame'))
            row = self.rows.setdefault(key, dict(stage=name, frame=key[1], calls=0,
                failures=0, inclusive_seconds=0., exclusive_seconds=0.))
            row['calls'] += 1; row['failures'] += status != 'complete'
            row['inclusive_seconds'] += elapsed; row['exclusive_seconds'] += exclusive
            self._live_snapshot(force=name in LIVE_STAGES, status='running')
            if events or status != 'complete':
                self._emit(dict(event='stage_end', span_id=item['id'], parent_span_id=parent,
                    stage=name, monotonic=end, inclusive_seconds=elapsed,
                    exclusive_seconds=exclusive, status=status, error=error, **inherited))
            # Frame spans are parent spans, so this is useful live output and
            # not an extra duration to add to their nested stages.
            if name == 'frame_total':
                self.snapshot('running')
                if self.console:
                    print(json.dumps(dict(stage='frame_timing', frame=inherited.get('frame'),
                        seconds=elapsed, status=status, timing_file=str(self.path))), flush=True)

    def summary(self, status='running', *, ended=None):
        end = self.clock() if ended is None else ended
        elapsed = max(0., end-self.started)
        rows = [dict(v) for _,v in sorted(self.rows.items(), key=lambda kv:(str(kv[0][1]),kv[0][0]))]
        by_stage = {}
        for row in rows:
            out = by_stage.setdefault(row['stage'], dict(stage=row['stage'], calls=0,
                failures=0, inclusive_seconds=0., exclusive_seconds=0.))
            for key in ('calls','failures','inclusive_seconds','exclusive_seconds'):
                out[key] += row[key]
        completed_exclusive = sum(r['exclusive_seconds'] for r in rows)
        return dict(schema='hayes_wall_timing_summary_v1', session_id=self.session_id,
            status=status, elapsed_seconds=elapsed, active_spans=[x['name'] for x in self.stack],
            stages=list(by_stage.values()), frame_stages=rows,
            completed_exclusive_seconds=completed_exclusive,
            outside_completed_spans_seconds=max(0.,elapsed-self.root_seconds),
            accounting='Sum exclusive stage seconds plus outside_completed_spans_seconds only when no active spans remain. Inclusive stage seconds overlap and must not be added.',
            limitations=['Wall time includes instrumentation cost; this is not CPU time.',
                         'Resumed invocations use separate session IDs; cached work is not assigned its earlier computation time.'])

    def snapshot(self, status='running', *, ended=None):
        value = self.summary(status, ended=ended)
        path = self.output/'timing_summary.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
        (self.output/f'timing_summary_{self.session_id}.json').write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        return value

    def close(self, status='complete'):
        if self.closed:
            return
        if self.stack:
            raise RuntimeError('Close timing recorder only after its spans exit')
        ended = self.clock()
        result = self.snapshot(status, ended=ended)
        self._emit(dict(event='run_end', status=status, monotonic=ended,
                        elapsed_seconds=result['elapsed_seconds']))
        self.stream.close(); self.closed = True
        self._activity(status)
        self._live_snapshot(force=True, status=status)
        if self.console:
            print(json.dumps(dict(stage='timing_complete', status=status,
                seconds=result['elapsed_seconds'], summary=str(self.output/'timing_summary.json'))), flush=True)
        return result

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close('complete' if exc_type is None else 'failed')

@contextmanager
def observe_runtime_io(runtime):
    """Observe the pinned automatic driver without changing its source or scores.

    Scope this around ``runtime.run(args)`` only, never the already instrumented
    seeded driver. Module proxies avoid modifying shared subprocess/tifffile
    module objects. Native process elapsed includes launch, polling and retries;
    it is not a C++ kernel CPU measurement. Uninstrumented setup remains visible
    in its enclosing stage's exclusive time.
    """
    from functools import wraps
    import re
    import sys

    originals = {}
    raw_frames = {}
    pending_processes = []

    def replace(name, value):
        originals[name] = getattr(runtime, name)
        setattr(runtime, name, value)

    def frame_for(path):
        try:
            p = Path(path)
            known = raw_frames.get(str(p.resolve()))
            if known is not None:
                return known
            for part in p.parents:
                if re.fullmatch(r'f\d{4,}', part.name):
                    return int(part.name[1:])
        except (TypeError, ValueError, OSError):
            pass
        return None

    def meta_for(path):
        frame = frame_for(path)
        return {} if frame is None else dict(frame=frame)

    def timed_function(name, stage, metadata=None, events=False):
        original = getattr(runtime, name)
        @wraps(original)
        def wrapped(*args, **kwargs):
            meta = metadata(args, kwargs) if metadata else {}
            with span(stage, events=events, **meta):
                return original(*args, **kwargs)
        replace(name, wrapped)

    class Proxy:
        def __init__(self, original):
            self.original = original
        def __getattr__(self, name):
            return getattr(self.original, name)

    class ObservedProcess(Proxy):
        def __init__(self, command, *args, **kwargs):
            meta = meta_for(command[2]) if len(command) > 2 and command[1] == '--cell-lumen' else {}
            self.scope = span('native_detection_process', **meta)
            self.scope.__enter__()
            self.finished = False
            try:
                super().__init__(originals['subprocess'].Popen(command, *args, **kwargs))
            except BaseException:
                self.finished = True
                self.scope.__exit__(*sys.exc_info())
                raise
            pending_processes.append(self)
        def finish(self, exc_info=(None, None, None)):
            if not self.finished:
                self.finished = True
                self.scope.__exit__(*exc_info)
        def poll(self):
            result = self.original.poll()
            if result is not None:
                if result:
                    error = RuntimeError(f'Native detector exited with status {result}')
                    self.finish((type(error), error, None))
                else:
                    self.finish()
            return result

    class SubprocessProxy(Proxy):
        def Popen(self, *args, **kwargs):
            return ObservedProcess(*args, **kwargs)

    class TiffProxy(Proxy):
        def imread(self, path, *args, **kwargs):
            with span('image_read', **meta_for(path)):
                return self.original.imread(path, *args, **kwargs)
        @contextmanager
        def TiffFile(self, path, *args, **kwargs):
            with span('image_metadata_read', **meta_for(path)):
                with self.original.TiffFile(path, *args, **kwargs) as value:
                    yield value

    original_discover = runtime.discover_frames
    @wraps(original_discover)
    def discover(*args, **kwargs):
        with span('input_discovery'):
            result = original_discover(*args, **kwargs)
            raw_frames.update((str(Path(path).resolve()), frame) for frame, path in result.items())
            return result

    replace('discover_frames', discover)
    timed_function('load_config', 'configuration', events=True)
    timed_function('sha', 'hashing', lambda a, k: meta_for(a[0]))
    timed_function('write_json', 'json_write', lambda a, k: dict(frame=a[1]['frame'])
                   if len(a)>1 and isinstance(a[1], dict) and 'frame' in a[1] else meta_for(a[0]))
    timed_function('read_native_csv', 'detection_parse', lambda a, k: dict(frame=a[2])
                   if len(a)>2 else dict(frame=k['frame']) if 'frame' in k else {}, events=True)
    replace('tifffile', TiffProxy(runtime.tifffile))
    replace('subprocess', SubprocessProxy(runtime.subprocess))
    try:
        yield
    finally:
        info = sys.exc_info()
        try:
            for process in reversed(pending_processes):
                if not process.finished:
                    if info[0] is None:
                        error = RuntimeError('Timing scope ended before native process completion was observed')
                        process.finish((type(error), error, None))
                    else:
                        process.finish(info)
        finally:
            for name, original in originals.items():
                setattr(runtime, name, original)
