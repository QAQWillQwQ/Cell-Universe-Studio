"""Posthoc GT review and event navigation, isolated from the optimizer."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from . import replay_gt_metrics as metrics

COLORS = {"wrong": "#ff5263", "lineage": "#f472d0", "review": "#ffaf38", "correct": "#59dc91",
          "division": "#ffee45", "unverified": "#b79bff", "trial": "#42c9ea"}


@dataclass
class Finding:
    frame: int
    cell: str
    title: str
    gt_cell: str = ""
    event_index: int | None = None
    trial_index: int | None = None
    hypothesis: str = ""
    explanation: str = ""


class GTReview:
    def __init__(self, trace, gt_path):
        lineage = trace.resolve(trace.manifest["lineage_file"])
        before = metrics.sha256(lineage)
        expected = trace.manifest.get("lineage_sha256")
        if not expected or before != expected:
            raise ValueError("GT review needs the manifest's verified lineage hash")
        gt_path = Path(gt_path)
        gt_hash = metrics.sha256(gt_path)
        payload, frames, predictions, edges = metrics.read_predictions(lineage)
        gt, excluded = metrics.read_gt(gt_path, frames)
        gt_edges, issues = metrics.gt_graph(gt)
        self.gt_edges = gt_edges
        self.results = metrics.evaluate(predictions, gt, frames, edges, gt_edges)
        if before != metrics.sha256(lineage) or gt_hash != metrics.sha256(gt_path):
            raise ValueError("Prediction or GT changed during comparison")
        self.gt_path, self.gt_hash = str(gt_path), gt_hash
        self.predictions, self.gt, self.edges = predictions, gt, edges
        self.decisions, self.trials = {}, {}
        # Use the event reader's mutation checks before and after the sequential pass.
        trace.event(0)
        with trace.events_path.open('rb') as stream:
            for index, record in enumerate(trace.events):
                stream.seek(record.offset)
                event = json.loads(stream.readline())
                frame, cell = event['frame'], event.get('cell_id', '')
                hypothesis = event.get('hypothesis_id', '')
                if event.get('kind') in ('hypothesis', 'perturb'):
                    self.trials.setdefault((frame, hypothesis), index)
                if event.get('kind') in ('initialization', 'decision', 'birth') and event.get('decision') == 'accepted':
                    self.decisions[(frame, cell)] = (index, hypothesis)
                    for geometry in event.get('accepted', []):
                        self.decisions[(frame, str(geometry['cell_id']))] = (index, hypothesis)
        trace.event(len(trace.events) - 1)
        self.baseline = {}
        for frame in frames:
            record = trace.frames[frame]
            if not record.get('detections_path') or not record.get('detection_sha256'):
                continue
            path = trace.resolve(record['detections_path'])
            if not path.is_file() or metrics.sha256(path) != record['detection_sha256']:
                continue
            cells = json.loads(path.read_text()).get('cells', [])
            native = {(frame, c['cell_id']): dict(center=np.asarray(c['center_xyz']), tensor=np.asarray(c['shape_matrix'])) for c in cells}
            self.baseline[frame] = {mode: metrics.match_frame(native, {k:v for k,v in gt.items() if k[0] == frame}, mode)[0] for mode in metrics.MODES}
        self.set_mode('gt_ellipsoid')

    def set_mode(self, mode):
        self.mode = mode
        result = self.results[mode]
        self.states, self.matched, self.findings = {}, {}, []
        reverse = {}
        for frame in result['frames']:
            number = frame['frame']
            for pair in frame['pairs']:
                key = (number, pair['prediction']['cell_id'])
                gkey = (number, pair['gt']['cell_id'])
                self.states[key] = 'correct'
                self.matched[key] = pair
                reverse[gkey] = key
            for row in frame['ignored_predictions']:
                self.states[(number, row['cell_id'])] = 'unverified'
            for row in frame['extra_predictions']:
                key = (number, row['cell_id'])
                self.states[key] = 'wrong'
                self.findings.append(Finding(*key, 'Extra prediction', explanation='No one-to-one known GT center match under this criterion. This alone does not prove background or oversplitting.'))
            for row in frame['missing_gt']:
                self.findings.append(Finding(number, '', 'Missing GT cell', row['cell_id'], explanation='No prediction matched this GT cell. The orange GT outline shows where output is missing.'))
        graph = result['lineage']
        for edge in graph['false_edges']:
            key = (edge['to']['frame'], edge['to']['cell_id'])
            self.states[key] = 'lineage' if key in self.matched else 'wrong'
            self.findings.append(Finding(*key, 'Wrong ' + edge['kind'] + ' link', explanation=f"From f{edge['from']['frame']} {edge['from']['cell_id']}. {edge['reason'].replace('_', ' ')}."))
        for edge in graph['unscorable_edges'] + graph['ignored_edges']:
            key = (edge['to']['frame'], edge['to']['cell_id'])
            if self.states.get(key) not in ('wrong', 'lineage'):
                self.states[key] = 'unverified'
        for edge in graph['missing_edges']:
            source = reverse.get((edge['from']['frame'], edge['from']['cell_id']))
            self.findings.append(Finding(edge['to']['frame'], source[1] if source else '',
                'Missing ' + edge['kind'] + ' link', edge['to']['cell_id'],
                explanation='The annotated link is absent. Review this parent\'s decision; a center match alone does not verify lineage.'))
        for finding in self.findings:
            decision = self.decisions.get((finding.frame, finding.cell))
            if decision:
                finding.event_index, finding.hypothesis = decision
                finding.trial_index = self.trials.get((finding.frame, finding.hypothesis))
        # Missing GT has no prediction ID. Link to its annotated parent's trial when possible.
        for finding in self.findings:
            if finding.cell or not finding.gt_cell:
                continue
            parent = self.gt.get((finding.frame, finding.gt_cell), {}).get('parent_id')
            previous_gt = (finding.frame - 1, parent or finding.gt_cell)
            previous = reverse.get(previous_gt)
            if previous:
                finding.cell = previous[1]
                decision = self.decisions.get((finding.frame, finding.cell))
                if decision:
                    finding.event_index, finding.hypothesis = decision
                    finding.trial_index = self.trials.get((finding.frame, finding.hypothesis))
        self.findings.sort(key=lambda f:(f.frame, f.event_index if f.event_index is not None else 10**12, f.cell, f.title))

    def descendants(self, finding):
        reached = {(finding.frame, finding.cell)}
        for source, target, kind in sorted(self.edges):
            if source in reached:
                reached.add(target)
        return [f for f in self.findings if f.frame > finding.frame and (f.frame, f.cell) in reached]

    def event_color(self, event, role):
        if role == 'previous':
            return '#94a3b8'
        if role == 'proposed':
            if len(event.get('proposed', [])) == 2:
                return COLORS['division']
            if any(f.frame == event['frame'] and f.hypothesis == event.get('hypothesis_id') for f in self.findings if f.hypothesis):
                return COLORS['review']
            return COLORS['trial']
        if event.get('kind') not in ('decision', 'birth', 'initialization'):
            return COLORS['unverified']
        states = [self.states.get((event['frame'], str(g['cell_id'])), 'unverified') for g in event.get('accepted', [])]
        if 'wrong' in states:
            return COLORS['wrong']
        if 'lineage' in states:
            return COLORS['lineage']
        return COLORS['correct'] if states and all(s == 'correct' for s in states) else COLORS['unverified']
