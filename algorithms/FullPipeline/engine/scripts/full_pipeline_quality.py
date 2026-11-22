"""Verify sealed downstream evidence without loading whole stage logs in RAM."""
from pathlib import Path
import gzip
import hashlib
import json
import re

FATAL = {'resource_limit', 'fit_failed', 'invalid_input', 'failed', 'cancelled', 'incomplete'}
WARNING = {'flat_image', 'insufficient_blocks', 'outside_image'}
_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_NUMBER = re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')


class _Tokens:
    def __init__(self, stream, chunk_size):
        self.stream, self.chunk_size = stream, chunk_size
        self.buffer, self.position, self.ended = '', 0, False

    def more(self):
        self.buffer = self.buffer[self.position:]
        self.position = 0
        block = self.stream.read(self.chunk_size)
        self.buffer += block
        self.ended = not block

    def next(self):
        while True:
            while self.position < len(self.buffer) and self.buffer[self.position].isspace():
                self.position += 1
            if self.position == len(self.buffer):
                if self.ended:return None, None
                self.more();continue
            first = self.buffer[self.position]
            if first in '{}[],:':
                self.position += 1
                return first, first
            if first == '"':
                found = _STRING.match(self.buffer, self.position)
                if found:
                    self.position = found.end()
                    return 'string', json.loads(found.group())
            elif first in '-0123456789':
                found = _NUMBER.match(self.buffer, self.position)
                if found and ((found.end() < len(self.buffer) and self.buffer[found.end()] in ' \t\r\n,]}')
                        or (found.end() == len(self.buffer) and self.ended)):
                    self.position = found.end()
                    return 'number', found.group()
            else:
                for word in ('true', 'false', 'null'):
                    if self.buffer.startswith(word, self.position):
                        self.position += len(word)
                        return 'literal', word
            if self.ended:raise ValueError('Malformed or truncated JSON evidence')
            self.more()


def json_events(stream, *, chunk_size=65536):
    """Yield structural events with bounded buffers, including escaped keys."""
    tokens = _Tokens(stream, chunk_size)

    def value(path, token):
        kind, item = token
        if kind == '{':
            yield path, 'start_map', None
            kind, item = tokens.next()
            if kind == '}':
                yield path, 'end_map', None
                return
            while True:
                if kind != 'string':raise ValueError('Invalid JSON object key')
                key = item
                if tokens.next()[0] != ':':raise ValueError('Missing JSON colon')
                yield from value(path + (key,), tokens.next())
                kind, item = tokens.next()
                if kind == '}':break
                if kind != ',':raise ValueError('Invalid JSON object separator')
                kind, item = tokens.next()
            yield path, 'end_map', None
        elif kind == '[':
            yield path, 'start_array', None
            token = tokens.next()
            if token[0] == ']':
                yield path, 'end_array', None
                return
            index = 0
            while True:
                yield from value(path + (index,), token)
                kind, item = tokens.next()
                if kind == ']':break
                if kind != ',':raise ValueError('Invalid JSON array separator')
                index += 1;token = tokens.next()
            yield path, 'end_array', None
        elif kind in ('string', 'number', 'literal'):
            yield path, kind, item
        else:raise ValueError('Invalid JSON value')

    yield from value((), tokens.next())
    if tokens.next()[0] is not None:raise ValueError('Trailing JSON evidence content')


def scan_statuses(path):
    failures, warnings, models = [], [], {}
    reused, rejected, unneeded = set(), [], []
    model_fields, statuses, model_groups = {}, {}, {}
    opened = gzip.open if path.suffix == '.gz' else open
    with opened(path, 'rt', encoding='utf-8') as stream:
        for location, event, value in json_events(stream):
            if location and location[-1] == 'evidence_reused' and event == 'literal' and value == 'true':
                reused.add(location[:-1])
            if event == 'start_map' and len(location) >= 2 and location[-2] == 'omitted_models':
                unneeded.append(location)
            if event == 'start_map' and len(location) >= 2 and location[-2] == 'model_reports':
                models[location] = None
                model_fields[location] = {}
                model_groups.setdefault(location[:-1], []).append(location)
            if location and location[:-1] in model_fields and location[-1] in ('background', 'template'):
                model_fields[location[:-1]][location[-1]] = value
            if location and location[-1] == 'status' and event in ('string', 'number', 'literal'):
                statuses[location[:-1]] = value
                if value == 'ruled_out':rejected.append(location[:-1])
                record = dict(file=str(path), field='/'.join(map(str, location)), status=value)
                if value in FATAL:failures.append(record)
                if value in WARNING:warnings.append(record)
                if location[:-1] in models:models[location[:-1]] = value
    # Resolve reuse only after scanning: JSON key order must not affect counts.
    def cached(location):
        return any(location[:length] in reused for length in range(len(location) + 1))
    for location, status in models.items():
        if status not in FATAL | WARNING | {'scored'}:
            failures.append(dict(file=str(path), field='/'.join(map(str, location)), status='unknown_model_status', recorded_status=status))
    declared = {(b, t) for b in ('constant', 'affine', 'quadratic') for t in ('mask', 'smooth')}
    for prefix in reused:
        evidence_path = prefix + ('image_evidence',)
        status = statuses.get(evidence_path)
        if status not in FATAL | WARNING | {'selected', 'needs_review', 'ruled_out'}:
            failures.append(dict(file=str(path), field='/'.join(map(str, evidence_path)), status='missing_or_unknown_cached_evidence'))
        if status in ('selected', 'needs_review'):
            rows = model_groups.get(evidence_path + ('model_reports',), [])
            signatures = {(model_fields[p].get('background'), model_fields[p].get('template')) for p in rows}
            if len(rows) != 6 or signatures != declared or any(models[p] != 'scored' for p in rows):
                failures.append(dict(file=str(path), field='/'.join(map(str, evidence_path)), status='incomplete_cached_six_model_evidence'))
    actual = {p: status for p, status in models.items() if not cached(p)}
    return dict(execution_failures=failures, evidence_warnings=warnings,
        attempted_model_results=len(actual), completed_model_results=sum(s == 'scored' for s in actual.values()),
        cached_model_results=len(models)-len(actual),
        logically_rejected_comparisons=sum(not cached(p) for p in rejected),
        logically_unneeded_model_results=sum(not cached(p) for p in unneeded),
        cached_logically_rejected_comparisons=sum(cached(p) for p in rejected),
        cached_logically_unneeded_model_results=sum(cached(p) for p in unneeded))


def stage_quality_gate(folder, sha, write):
    """Check actual StageStore or compressed ownership schemas, then statuses."""
    folder = Path(folder);seal_path = folder/'prediction_seal.json'
    sealed = json.loads(seal_path.read_text());files = {'lineage.json': sealed['lineage_sha256']}
    if sealed.get('status') != 'complete':raise ValueError('Incomplete downstream seal: ' + str(folder))
    if 'stage_hashes' in sealed:
        if not isinstance(sealed['stage_hashes'], dict):raise ValueError('Invalid stage hash ledger')
        store_root = folder if sealed.get('stamp', {}).get('schema') == 'hayes_temporal_runtime_v1' else folder/'stages'
        recorded = set()
        for name, digest in sealed['stage_hashes'].items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe stage ledger path')
            relative = str((store_root/relative).relative_to(folder))
            files[relative] = digest;recorded.add(relative)
        actual = {str(p.relative_to(folder)) for p in store_root.rglob('*.json') if not any(part.startswith('._') for part in p.relative_to(store_root).parts)}
        if store_root == folder:actual -= {'lineage.json', 'prediction_seal.json', 'quality_gate.json'}
        if actual != recorded:
            raise ValueError('Downstream stage ledger does not cover its complete record set')
    elif 'evidence_sha256' in sealed and 'evidence_decompressed_sha256' in sealed:
        files['ownership_evidence.json.gz'] = sealed['evidence_sha256']
        digest = hashlib.sha256()
        with gzip.open(folder/'ownership_evidence.json.gz', 'rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):digest.update(block)
        if digest.hexdigest() != sealed['evidence_decompressed_sha256']:
            raise ValueError('Decompressed downstream evidence changed')
    else:raise ValueError('Downstream seal lacks a supported complete evidence ledger')
    report = dict(stage=folder.name, seal_sha256=sha(seal_path), files=files,
        execution_failures=[], evidence_warnings=[], attempted_model_results=0, completed_model_results=0,
        logically_rejected_comparisons=0, logically_unneeded_model_results=0, cached_model_results=0,
        cached_logically_rejected_comparisons=0, cached_logically_unneeded_model_results=0,
        status_scan='Streaming JSON tokens; trace JSONL and perturbation payloads are not scanned')
    for name, expected in files.items():
        path = folder/name
        if sha(path) != expected:raise ValueError('Sealed downstream evidence changed: ' + str(path))
        result = scan_statuses(path)
        for field in ('execution_failures', 'evidence_warnings'):report[field].extend(result[field])
        for field in ('attempted_model_results', 'completed_model_results', 'logically_rejected_comparisons', 'logically_unneeded_model_results', 'cached_model_results', 'cached_logically_rejected_comparisons', 'cached_logically_unneeded_model_results'):report[field] += result[field]
        if sha(path) != expected:raise ValueError('Downstream evidence changed during validation')
    report.update(algorithm_execution_complete=not report['execution_failures'],
        all_requested_comparisons_scored=not report['execution_failures'] and not report['evidence_warnings'], accuracy_verified=False)
    write(folder/'quality_gate.json', report)
    if report['execution_failures']:raise RuntimeError('Incomplete downstream computation; final export blocked: ' + folder.name)
    return report


def pipeline_quality_report(location, baseline, stages, sha, write):
    """Recheck all previously scanned evidence hashes immediately before export."""
    location = Path(location);reports = {'baseline': baseline}
    for name in stages:
        folder = location/name;report = json.loads((folder/'quality_gate.json').read_text())
        if not report['algorithm_execution_complete'] or sha(folder/'prediction_seal.json') != report['seal_sha256']:
            raise ValueError('Downstream quality receipt no longer matches completed stage')
        for relative, expected in report['files'].items():
            if sha(folder/relative) != expected:raise ValueError('Downstream evidence changed before export')
        reports[name] = report
    result = dict(stages=reports, algorithm_execution_complete=all(r['algorithm_execution_complete'] for r in reports.values()),
        all_requested_comparisons_scored=all(r['all_requested_comparisons_scored'] for r in reports.values()),
        attempted_model_results=sum(r.get('attempted_model_results', 0) for r in reports.values()),
        completed_model_results=sum(r.get('completed_model_results', 0) for r in reports.values()),
        logically_rejected_comparisons=sum(r.get('logically_rejected_comparisons', 0) for r in reports.values()),
        logically_unneeded_model_results=sum(r.get('logically_unneeded_model_results', 0) for r in reports.values()),
        cached_model_results=sum(r.get('cached_model_results', 0) for r in reports.values()),
        cached_logically_rejected_comparisons=sum(r.get('cached_logically_rejected_comparisons', 0) for r in reports.values()),
        cached_logically_unneeded_model_results=sum(r.get('cached_logically_unneeded_model_results', 0) for r in reports.values()),
        comparison_count_scope='Attempted and completed count newly computed model reports; reused complete evidence and models omitted after a proven necessary-condition failure are separate and never counted as new scored work.',
        evidence_warnings=[dict(stage=name, **warning) for name, report in reports.items() for warning in report['evidence_warnings']],
        accuracy_verified=False)
    write(location/'pipeline_quality_gate.json', result)
    if not result['algorithm_execution_complete']:raise RuntimeError('Full pipeline quality gate failed')
    return result
