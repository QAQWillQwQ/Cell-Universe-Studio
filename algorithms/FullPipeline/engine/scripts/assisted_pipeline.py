#!/usr/bin/env python3
"""Durable frame barriers around the complete mixed Cell Universe pipeline.

Studio bundles this worker and its scientific resources. Each transition runs
eight postprocessing stages, then commits its CSV or requests review. Only an
accepted frame can initialize the next transition.
"""
from __future__ import annotations

from assisted_run_layout import dataset_file_tag, readable_layout, run_path
import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

import yaml

SCHEMA = 'cell_universe_assisted_v1'
PROTOCOL = 'cell_universe_assisted_session_v1'
EXPERIMENTS = Path('/Volumes/T9/🦠Cell Universe/🟣Output/1️⃣🧪Experiment🔬')
STAGES = ('temporal', 'joint', 'texture', 'family', 'transient', 'supported', 'ownership', 'evidence')
DEFAULT_ENGINE = 'celluniverse://config/experimental/Cell_illuminate_TemporalOwnershipReview_20261207.1939.yaml'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    if path.is_relative_to('/Volumes'):
        from run_cell_universe_pipeline import mounted
        mounted(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        with tmp.open('x') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def check_storage(path):
    from run_cell_universe_pipeline import mounted
    mounted()
    path = Path(path).resolve()
    selected = os.environ.get('CELLUNIVERSE_STUDIO_SESSION_DIR')
    if selected:
        if path != Path(selected).resolve():
            raise ValueError('Session output differs from the selected run folder')
        storage = path if path.exists() else path.parent
    else:
        if EXPERIMENTS.resolve() not in path.parents:
            raise ValueError('Session output must be under external experiment storage')
        storage = EXPERIMENTS
    if shutil.disk_usage(storage).free < 512 * 1024 * 1024:
        raise OSError('Run storage has less than 512 MiB free; no new frame started')


@contextmanager
def session_lock(root):
    # The OS releases flock after a crash; a leftover filename is not a lock.
    with run_path(root, 'session.lock').open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This session already has an active worker or approval') from None
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def status(root, state, **values):
    prior = read(run_path(root, 'status.json')) if run_path(root, 'status.json').exists() else {}
    prior.update(schema=PROTOCOL, session_dir=str(root), state=state, updated_unix=time.time(), **values)
    write(run_path(root, 'status.json'), prior)
    print(json.dumps(prior, ensure_ascii=False), flush=True)
    return prior


class FramePaused(Exception):
    """The user cancelled work that has not reached the acceptance ledger."""


def studio_exited():
    # getppid tracks the kernel's actual parent relationship. A busy UI keeps
    # ownership; after exit, an unrelated process reusing its PID cannot.
    owner = os.environ.get('CELLUNIVERSE_STUDIO_OWNER_PID')
    return bool(owner and str(os.getppid()) != owner)


@contextmanager
def watch_studio_command():
    # Preparation may spend minutes hashing TIFFs before a session exists.
    # These short-lived CLI commands have no descendants or frame supervisor.
    if not os.environ.get('CELLUNIVERSE_STUDIO_OWNER_PID'):
        yield
        return

    def check_owner(*_):
        if studio_exited():
            signal.setitimer(signal.ITIMER_REAL, 0)
            raise InterruptedError('Studio closed before the session command completed')

    previous = signal.signal(signal.SIGALRM, check_owner)
    try:
        check_owner()
        signal.setitimer(signal.ITIMER_REAL, 0.25, 0.25)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def check_pause(root):
    if studio_exited():
        raise FramePaused('studio_exited')
    if run_path(root, 'pause_requested.json').exists():
        raise FramePaused()


def publish_pause(root, reason):
    ledger = read(run_path(root, 'ledger.json'))
    marker_path = run_path(root, 'pause_requested.json')
    marker = read(marker_path) if marker_path.exists() else {}
    if reason == 'studio_exited':
        marker.update(requested_unix=time.time(), reason=reason)
        write(marker_path, marker)
    frame = ledger['accepted_frame']
    next_dir = run_path(root, 'transitions') / f'f{frame + 1:04d}'
    if next_dir.exists():
        # Never reuse incomplete files on Continue. Keep the interrupted log
        # and its diagnostics away from all active transition and CSV readers.
        discarded = run_path(root, 'interrupted')
        discarded.mkdir(exist_ok=True)
        next_dir.rename(discarded / (next_dir.name + '_' + uuid.uuid4().hex[:12]))
    request_path = run_path(root, 'request.json')
    if request_path.exists() and read(request_path)['frame'] > frame:
        request_path.unlink()
    timing = run_path(root, 'timing') / 'current.json'
    if timing.exists() and read(timing)['frame'] > frame:
        timing.unlink()
    index_path = run_path(root, 'timing') / 'index.json'
    if index_path.exists():
        index = read(index_path)
        index['frames'] = [row for row in index.get('frames', []) if row['frame'] <= frame]
        write(index_path, index)
    stage = 'studio_exited_at_checkpoint' if marker.get('reason') == 'studio_exited' else 'paused_at_checkpoint'
    status(root, 'paused', stage=stage, frame=frame, accepted_frame=frame,
           accepted_csv=ledger['accepted_csv'], preview_csv=ledger['accepted_csv'], request=None,
           pause_request=marker, worker_pid=None, worker_log=None, transition_dir=None,
           activity={}, latest_event=None)


def serial_worker(function):
    """One heavy engine across all Studio windows; waiting never skips work."""
    def invoke(root):
        root = Path(root).resolve()
        check_storage(root)
        # Own the session before publishing any waiting status. A second
        # window must not overwrite the first worker's live review request.
        with session_lock(root) as session_guard:
            marker = run_path(root, 'pause_requested.json')
            if marker.exists():
                previous = read(run_path(root, 'status.json'))
                request = read(marker)
                if previous.get('state') == 'paused' and (
                        request == previous.get('pause_request') or
                        ('pause_request' not in previous and
                         request.get('requested_unix', 0) <= previous.get('updated_unix', 0))):
                    marker.unlink()
            try:
                return invoke_owned(root,session_guard.fileno())
            except FramePaused as exc:
                publish_pause(root, str(exc))
                return 0
    def invoke_owned(root,session_fd):
        lock_dir = EXPERIMENTS
        if os.environ.get('CELLUNIVERSE_STUDIO_SESSION_DIR') and (getattr(sys, 'frozen', False) or not EXPERIMENTS.is_dir()):
            lock_dir = Path.home() / 'Library/Application Support/Cell Universe Studio'
            lock_dir.mkdir(parents=True, exist_ok=True)
        with (lock_dir / '.studio_assisted_engine.lock').open('a+') as guard:
            while True:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    status(root, 'waiting', stage='another_session_is_running')
                    for _ in range(20):
                        check_pause(root)
                        time.sleep(0.1)
            try:
                return function(root,_locked=True,_guard_fds=(session_fd,guard.fileno()))
            finally:
                fcntl.flock(guard, fcntl.LOCK_UN)
    return invoke


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or not rows:
        raise ValueError('CSV has no cell records')
    return fields, rows


def frame_of(row):
    from full_pipeline_review import annotation_frame
    return annotation_frame(row['file'])


def identity(row):
    return (row.get('nodeId') or row.get('name') or '').strip()


def abnormal(row):
    try:
        labels = json.loads(row.get('cellLabels') or '[]')
    except (ValueError, TypeError):
        raise ValueError('Invalid cellLabels JSON') from None
    if not isinstance(labels, list):
        raise ValueError('cellLabels must be an array')
    return ('abnormal spheroid' in {str(x).casefold() for x in labels}
            or 'abnormal' in str(row.get('objectCategory', '')).casefold())


def active(row):
    return str(row.get('isTrash', '0')).casefold() not in ('1', 'true', 'yes')


def save_csv(path, fields, rows, *, dataset=None, input_dir=None):
    if dataset and input_dir:
        fields = list(dict.fromkeys([*fields, 'datasetName', 'datasetTiffFolder']))
        folder = str(Path(input_dir).resolve())
        rows = (dict(row, datasetName=dataset, datasetTiffFolder=folder) for row in rows)
    path = Path(path)
    if path.is_relative_to('/Volumes'):
        from run_cell_universe_pipeline import mounted
        mounted(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def geometry_rows(path):
    from evaluate_hayes_demo import read_gt
    _, rows = csv_rows(path)
    frames = sorted({frame_of(r) for r in rows})
    geometry, _ = read_gt(Path(path), frames)
    return geometry


def validate_edit(original, edited, frame, prefix=None, confirmed_categories=None):
    """Validate semantics, not Studio's cosmetic serialization of old rows."""
    import numpy as np
    fields, rows = csv_rows(edited)
    _, old = csv_rows(original)
    if max(map(frame_of, rows)) != frame or any(frame_of(r) > frame for r in rows):
        raise ValueError('Correction must end at the requested frame, without future rows')
    keys = [(frame_of(r), identity(r)) for r in rows if active(r)]
    if any(not k[1] for k in keys) or len(keys) != len(set(keys)):
        raise ValueError('Empty or repeated cell identity within a frame')
    geom = geometry_rows(edited)
    if set(geom) != set(keys):
        raise ValueError('Some active CSV cells have invalid geometry or duplicate names')
    for g in geom.values():
        if (not np.isfinite(g['center']).all() or not np.isfinite(g['tensor']).all()
                or np.linalg.eigvalsh(g['tensor']).min() <= 0):
            raise ValueError('Cell geometry must be finite with positive ellipsoid axes')
    original_prefix = prefix or original
    _, saved = csv_rows(original_prefix)
    before = {(frame_of(r), identity(r)): r for r in saved if active(r) and frame_of(r) < frame}
    after = {(frame_of(r), identity(r)): r for r in rows if active(r) and frame_of(r) < frame}
    if set(before) != set(after):
        raise ValueError('Correction changed identities or removed an accepted earlier frame')
    old_geom = geometry_rows(original_prefix)
    for key, row in before.items():
        if (not np.allclose(old_geom[key]['center'], geom[key]['center'], atol=1e-7, rtol=1e-9)
                or not np.allclose(old_geom[key]['tensor'], geom[key]['tensor'], atol=1e-7, rtol=1e-8)):
            raise ValueError('Correction changed accepted earlier geometry: ' + str(key))
        if (row.get('parentId', '') != after[key].get('parentId', '')
                or abnormal(row) != abnormal(after[key])):
            raise ValueError('Correction changed accepted earlier lineage or category: ' + str(key))
    current = {identity(r): r for r in rows if active(r) and frame_of(r) == frame}
    if not current:
        raise ValueError('An empty reviewed frame cannot initialize the next transition')
    prev = {k[1]: r for k, r in before.items() if k[0] == frame - 1}
    outgoing = defaultdict(list)
    for cid, row in current.items():
        if cid in prev and row.get('parentId','') != prev[cid].get('parentId',''):
            raise ValueError('A continuing identity cannot change its birth parent: ' + cid)
        parent = cid if cid in prev else row.get('parentId', '')
        if parent:
            if parent not in prev:
                raise ValueError('Incoming parent is absent from the previous frame: ' + parent)
            previous_category = (abnormal(prev[parent]) if confirmed_categories is None
                                 else confirmed_categories.get(parent))
            if previous_category is not None and previous_category != abnormal(row):
                raise ValueError('Normal cells and human confirmed abnormal bodies cannot be linked: ' + parent + ' -> ' + cid)
            outgoing[parent].append(cid)
    for parent, children in outgoing.items():
        if len(children) > 2 or (parent in children and len(children) != 1):
            raise ValueError('A cell cannot continue and divide simultaneously: ' + parent)
        if len(children) == 1 and children[0] != parent:
            raise ValueError('One daughter alone is an incomplete division; use continuation or both daughters')
    return fields, rows


def stitch(prefix, edited, target, frame, *, dataset=None, input_dir=None):
    fields, rows = csv_rows(edited)
    if prefix:
        oldfields, prior = csv_rows(prefix)
        fields = oldfields + [f for f in fields if f not in oldfields]
        rows = [r for r in prior if frame_of(r) < frame] + [r for r in rows if frame_of(r) == frame]
    save_csv(target, fields, rows, dataset=dataset, input_dir=input_dir)


def load_engine_profile(value,cpp):
    """Accept either a full engine YAML or a Studio assisted preset wrapping it."""
    import run_cell_universe_pipeline as full
    cpp=Path(cpp).resolve();seen=set();defaults={}
    while True:
        if not isinstance(value,str) or not value:
            raise ValueError('Assisted preset must bind an engine_yaml')
        external = False
        if Path(value).is_absolute():
            path=Path(value).resolve()
            external = not path.is_relative_to(cpp)
            selected_yaml = not seen and path.suffix.lower() in {'.yaml', '.yml', '.json'}
            if not path.is_file() or (external and not selected_yaml):
                raise ValueError('Referenced engine YAML must belong to the selected algorithm installation')
        else:
            path=full.resolve(value,cpp).resolve()
        if path in seen:
            raise ValueError('Cyclic assisted engine_yaml preset reference')
        seen.add(path)
        text=path.read_text()
        data=json.loads(text) if text.lstrip().startswith('{') else yaml.safe_load(text)
        if not isinstance(data,dict):
            raise ValueError('Engine YAML must contain a configuration mapping')
        schema=data.get('schema')
        if external and not getattr(sys, 'frozen', False):
            # A copied parameter file binds only installed scientific resources.
            # A configured batch or historical wrapper can contain executable paths.
            if schema != full.SCHEMA or data.get('session_inputs_required') is not True:
                raise ValueError('Choose a portable full workflow preset or a YAML in the selected algorithm installation')
            for key in ('runner', 'baseline_runner', 'baseline_profile', 'final_profile'):
                if not full.resolve(data.get(key), cpp).resolve().is_relative_to(cpp):
                    raise ValueError('Copied workflow resource is outside the algorithm installation: ' + key)
            data.pop('python', None)
        if schema==full.SCHEMA:
            return data,defaults
        if schema!=SCHEMA:
            raise ValueError('Choose a complete mixed pipeline or assisted preset YAML; unsupported schema: '+str(schema))
        for key in ('ambiguity','review_every_frame'):
            if key in data:
                defaults.setdefault(key,deepcopy(data[key]))
        value=data.get('engine_yaml')


def job_key(dataset):
    # The frozen engine requires an ASCII job directory. The display name
    # and the dataset identity in every exported annotation remain verbatim.
    if re.fullmatch(r'[A-Za-z0-9_]+', dataset):
        return dataset
    return re.sub(r'[^A-Za-z0-9_]+', '_', dataset).strip('_')[:80] or 'Dataset'


def prepare(config_path, cpp):
    import run_cell_universe_pipeline as full
    config_path, cpp = Path(config_path), Path(cpp).resolve()
    text = config_path.read_text()
    # JSON's surrogate-pair escapes are valid JSON; PyYAML does not combine them.
    cfg = json.loads(text) if text.lstrip().startswith('{') else yaml.safe_load(text)
    if cfg.get('schema') != SCHEMA:
        raise ValueError('Unsupported assisted pipeline YAML')
    cfg.setdefault('delivery_csv', str(run_path(Path(cfg['output_root']), 'result.csv')))
    for key in ('input_dir', 'output_root', 'delivery_csv'):
        if not Path(cfg[key]).is_absolute():
            raise ValueError(key + ' must be an absolute path')
    if cfg.setdefault('mode', 'automatic') not in ('assisted', 'automatic'):
        raise ValueError('Mode must be assisted or automatic')
    if type(cfg['start']) is not int or type(cfg['end']) is not int or not 0 <= cfg['start'] <= cfg['end']:
        raise ValueError('Invalid frame range')
    dataset = cfg.get('dataset')
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError('Dataset name is required. Drop a continuation CSV into Sync View for automatic setup, or enter a name such as Pos0 in the Dataset field.')
    cfg['dataset'] = dataset.strip()
    root = Path(cfg['output_root']).resolve()
    check_storage(root)
    if root.exists() and any(p.resolve() != config_path.resolve()
                             and not p.name.startswith('._') and p.name != '.DS_Store'
                             for p in root.iterdir()):
        raise FileExistsError('Choose an empty session output directory')
    if Path(cfg['delivery_csv']).exists():
        raise FileExistsError('Delivery CSV already exists; original results are preserved')
    root.mkdir(parents=True, exist_ok=True)
    engine,defaults=load_engine_profile(cfg.get('engine_yaml', DEFAULT_ENGINE),cpp)
    for key,value in defaults.items():
        cfg.setdefault(key,value)
    engine.update(output_root=str(run_path(root, 'engine')), python=sys.executable, run_tag='assisted_' + uuid.uuid4().hex[:12])
    engine['baseline_runner'] = 'celluniverse://scripts/assisted_pipeline_scene.py'
    engine['export']['schema_csv'] = str(cpp / 'config/native_pipeline/StudioSchema.csv')
    for key in ('voxel_spacing_xyz', 'voxel_ratio_xyz', 'voxel_calibration_source'):
        if key in cfg:
            engine[key] = cfg[key]
    if cfg.get('studio_source'):
        engine['export']['studio_source'] = cfg['studio_source']
    engine['jobs'] = [dict(name=job_key(cfg['dataset']), dataset=cfg['dataset'], input_dir=cfg['input_dir'],
                           start=cfg['start'], end=cfg['end'], delivery_dir=str(run_path(root, 'engine_unused_delivery')))]
    engine['execution'].update(max_parallel=1, trace_level='decisions')
    engine['temporal_reference_policy'] = 'incremental'
    checkpoint = None
    if cfg.get('resume_from_session'):
        checkpoint = read(run_path(Path(cfg['resume_from_session']), 'ledger.json'))
        if (checkpoint['accepted_csv'] != cfg.get('reviewed_csv') or
                checkpoint['accepted_sha256'] != cfg.get('reviewed_csv_sha256') or
                (checkpoint['accepted_csv'] and checkpoint['accepted_frame'] != cfg['start'])):
            raise ValueError('The previous run checkpoint changed. Reopen it before continuing.')
    if cfg.get('reviewed_csv'):
        expected = cfg.get('reviewed_csv_sha256')
        if expected and sha(cfg['reviewed_csv']) != expected:
            raise ValueError('Start CSV changed after selection. Drop or select it again.')
        fields, rows = csv_rows(cfg['reviewed_csv'])
        if expected and sha(cfg['reviewed_csv']) != expected:
            raise ValueError('Start CSV changed while reading. Drop or select it again.')
        declared = {r['datasetName'] for r in rows if r.get('datasetName')}
        folders = {Path(r['datasetTiffFolder']).resolve() for r in rows if r.get('datasetTiffFolder')}
        if declared and declared != {cfg['dataset']}:
            raise ValueError('The starting CSV declares a different dataset. Drop it again.')
        if len(folders) > 1 or any(f.is_dir() and f != Path(cfg['input_dir']).resolve() for f in folders):
            raise ValueError('The starting CSV belongs to a different TIFF acquisition.')
        rows = [r for r in rows if frame_of(r) <= cfg['start']]
        if engine.get('voxel_spacing_xyz') is not None:
            from pipeline_voxel_calibration import calibrated_prefix
            fields, rows = calibrated_prefix(fields, rows, cfg)
        if not any(frame_of(r) == cfg['start'] and active(r) for r in rows):
            raise ValueError('Reviewed CSV has no cells at start frame')
        prefix_name = (f'{dataset_file_tag(dataset)} starting cells through frame {cfg["start"]:04d}.csv' if readable_layout(root)
                       else f'f{cfg["start"]:04d}_initial.csv')
        prefix = run_path(root, 'accepted') / prefix_name
        save_csv(prefix, fields, rows, dataset=cfg["dataset"], input_dir=cfg["input_dir"])
        # Parsing geometry validates the exact initialization without opening future annotations again.
        geometry_rows(prefix)
        cfg['initial_accepted_csv'] = str(prefix)
        cfg['initial_accepted_sha256'] = sha(prefix)
        # Bind historical images as well as future ones. They are only read by
        # the persistence callback, never substituted for future predictions.
        engine['jobs'][0]['start'] = min(frame_of(r) for r in rows)
    engine_cfg = run_path(root, 'engine_dispatch.yaml')
    engine_cfg.write_text(yaml.safe_dump(engine, sort_keys=False))
    full.prepare(engine_cfg, cpp)
    session = dict(schema=PROTOCOL, studio_supervised_frames=True, run_id=uuid.uuid4().hex, config=cfg,
                   source_cpp=str(cpp), engine_root=str(run_path(root, 'engine')), created_unix=time.time(),
                   engine_source_sha256=sha(run_path(root, 'engine') / 'source_receipt.json'),
                   algorithm_variant='incremental_full_mixed', legacy_batch_equivalent=False,
                   stage_policy='Every transition completes all eight existing downstream stages. Accepted history is available to scene persistence; offline refinements operate on the transition only.',
                   future_gt_reads=0)
    write(run_path(root, 'session.json'), session)
    accepted = cfg.get('initial_accepted_csv')
    categories = ({identity(r): abnormal(r) for r in csv_rows(accepted)[1] if frame_of(r)==cfg['start'] and active(r)}
                  if accepted else {})
    initial_source = 'human' if accepted else 'automatic'
    if checkpoint is not None:
        # Carry human category provenance across a supervisor upgrade. Machine
        # predictions do not gain human approval by becoming the new seed.
        categories = checkpoint.get('confirmed_categories', {})
        initial_source = (checkpoint['revisions'][-1]['method'] if checkpoint['revisions']
                          else checkpoint['initial_source'])
    write(run_path(root, 'ledger.json'), dict(accepted_csv=accepted, accepted_sha256=sha(accepted) if accepted else None,
                                    accepted_frame=cfg['start'] if accepted else cfg['start'] - 1,
                                    revisions=[], confirmed_categories=categories, initial_source=initial_source))
    return status(root, 'ready', stage='prepared', frame=cfg['start'], end=cfg['end'], run_id=session['run_id'],
                  mode=cfg.get('mode', 'assisted'), accepted_csv=accepted, accepted_frame=cfg['start'] if accepted else cfg['start']-1,
                  dataset=cfg['dataset'],input_dir=cfg['input_dir'],start=cfg['start'],
                  first_prediction_frame=cfg['start'] + bool(accepted),algorithm_variant=session['algorithm_variant'])


def bind_history(prefix, boundary_dir, raw_images, method):
    """Map the accepted prefix to the local seed IDs, including extinct ancestors."""
    from hayes_hierarchy_runtime import geometry
    mapping = read(boundary_dir / 'export_identity_mapping.json')
    names = {v['identity']: key for key, v in mapping.items()}
    _, rows = csv_rows(prefix)
    by_key = {(frame_of(r), identity(r)): r for r in rows if active(r)}
    gt = geometry_rows(prefix)
    for _, cid in sorted(gt):
        if cid not in names:
            names[cid] = 'accepted_history_' + hashlib.sha256(cid.encode()).hexdigest()[:20]
    frames, edges = defaultdict(list), []
    for (f, cid), g in sorted(gt.items()):
        row = by_key[f, cid]
        parent = row.get('parentId', '')
        frames[f].append(geometry(names[cid], g['center'], g['tensor'], parent_id=names.get(parent),
                                  cellLabels=json.loads(row.get('cellLabels') or '[]')))
        if (f - 1, cid) in gt:
            edges.append(dict(from_frame=f - 1, to_frame=f, from_cell_id=names[cid], to_cell_id=names[cid], kind='continuation'))
        elif parent and (f - 1, parent) in gt:
            edges.append(dict(from_frame=f - 1, to_frame=f, from_cell_id=names[parent], to_cell_id=names[cid], kind='division'))
    history = dict(frames=[dict(frame=f, cells=v) for f, v in sorted(frames.items())], edges=edges,
                   raw_images=[r for r in raw_images if r['frame'] in frames], source_csv_sha256=sha(prefix))
    history_path = boundary_dir / 'accepted_history.json'
    write(history_path, history)
    seed = read(boundary_dir / 'seed.json')
    seed['accepted_history'] = dict(path=str(history_path), sha256=sha(history_path), source=method)
    write(boundary_dir / 'seed.json', seed)


def prepare_transition(root, session, ledger, frame):
    """One immutable source snapshot is shared; never copy the engine per frame."""
    import run_cell_universe_pipeline as full
    from full_pipeline_review import prepare_job_inputs
    engine_root = Path(session['engine_root'])
    plan = read(engine_root / 'plan.json')
    receipt = read(engine_root / 'source_receipt.json')
    if sha(engine_root / 'source_receipt.json') != session['engine_source_sha256']:
        raise ValueError('Engine source receipt changed')
    full.verify_snapshot(engine_root)
    loc = run_path(root, 'transitions') / f'f{frame:04d}'
    if (loc / 'source_receipt.json').exists() and (loc / 'transition_binding.json').exists():
        bound = read(loc / 'transition_binding.json')
        if bound != dict(accepted_sha256=ledger['accepted_sha256'], frame=frame):
            raise ValueError('Transition belongs to a different accepted history')
        return loc
    if loc.exists():
        # A preparation interrupted before its receipt is not a reusable
        # transition. Retain the partial evidence and create a fresh attempt.
        loc.rename(loc.with_name(loc.name+'.partial_'+uuid.uuid4().hex[:12]))
    loc.mkdir(parents=True, exist_ok=True)
    (loc / 'source_snapshot').symlink_to(engine_root / 'source_snapshot', target_is_directory=True)
    (loc / 'inputs').mkdir()
    shutil.copyfile(engine_root / 'inputs/export_calibration.csv', loc / 'inputs/export_calibration.csv')
    if (engine_root / 'inputs/volume_review_calibration.json').exists():
        shutil.copyfile(engine_root / 'inputs/volume_review_calibration.json', loc / 'inputs/volume_review_calibration.json')
    write(loc / 'evaluation_plan.json', {})
    cfg = session['config']; name = job_key(cfg['dataset'])
    job = dict(name=name, dataset=cfg['dataset'], input_dir=cfg['input_dir'], end=frame,
               start=frame - 1 if ledger['accepted_csv'] else frame,
               delivery_dir=str(loc / 'delivered'), initialization='automatic')
    auxiliary = {'evaluation_plan.json': sha(loc / 'evaluation_plan.json')}
    if ledger['accepted_csv']:
        if sha(ledger['accepted_csv']) != ledger['accepted_sha256']:
            raise ValueError('Accepted CSV changed outside the review protocol')
        job.update(initialization='reviewed_boundary', reviewed_boundary=dict(frame=frame - 1,
                   csv=ledger['accepted_csv'], csv_sha256=ledger['accepted_sha256']))
        job, _, files = prepare_job_inputs(job, loc, full.sha, full.write)
        auxiliary.update(files)
        method = ledger['revisions'][-1]['method'] if ledger['revisions'] else ledger['initial_source']
        bind_history(ledger['accepted_csv'], loc / name / 'boundary', plan['jobs'][0]['raw_images'], method)
        for p in (loc / name / 'boundary').glob('*.json'):
            if p.name.startswith('._'):
                continue
            auxiliary[str(p.relative_to(loc))] = sha(p)
    raw = [r for r in plan['jobs'][0]['raw_images'] if job['start'] <= r['frame'] <= frame]
    if [r['frame'] for r in raw] != list(range(job['start'], frame + 1)):
        raise ValueError('Missing transition input TIFF')
    job['raw_images'] = raw
    plan.update(output_root=str(loc), jobs=[job], run_tag='assisted_' + session['run_id'][:10] + f'_{frame:04d}')
    plan['export']['schema_csv'] = str(loc / 'inputs/export_calibration.csv')
    if plan.get('volume_review_calibration'):
        plan['volume_review_calibration']['path'] = str(loc / 'inputs/volume_review_calibration.json')
        auxiliary['inputs/volume_review_calibration.json'] = sha(loc / 'inputs/volume_review_calibration.json')
    write(loc / 'plan.json', plan)
    (loc / 'dispatch.yaml').write_text(yaml.safe_dump(plan, sort_keys=False))
    receipt.update(auxiliary_files=auxiliary, plan_sha256=sha(loc / 'plan.json'),
                   config_sha256=sha(loc / 'dispatch.yaml'), export_calibration_sha256=sha(loc / 'inputs/export_calibration.csv'))
    write(loc / 'source_receipt.json', receipt)
    write(loc / 'transition_binding.json', dict(accepted_sha256=ledger['accepted_sha256'], frame=frame))
    return loc


def walk(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def collect_issues(csv_path, frame, prefix=None, evidence_paths=(), thresholds=None, confirmed_categories=None, log_identity_map=None, *, review_uncertainty=True):
    """Conservative, explicit alarms. Suspected does not mean confirmed wrong."""
    if not review_uncertainty and not (confirmed_categories and prefix):
        return []
    _, rows = csv_rows(csv_path)
    current = {identity(r): r for r in rows if frame_of(r) == frame and active(r)}
    confirmed = confirmed_categories or {}
    issues = []
    def add(reason, message, ids, **detail):
        ids=sorted(set(ids))
        issues.append(dict(reason=reason, message=message, cell_ids=ids,
                           scope='objects' if ids else 'frame', **detail))
    prev = {}
    if prefix:
        _, prior_rows = csv_rows(prefix)
        prev = {identity(r): r for r in prior_rows if frame_of(r) == frame - 1 and active(r)}
    if confirmed and prefix:
        for cid, row in current.items():
            parent = cid if cid in prev else row.get('parentId')
            if parent in confirmed and cid in confirmed and confirmed[parent] != confirmed[cid]:
                add('confirmed_category_conflict', 'This link joins two human confirmed objects of incompatible classes.',
                    [cid], previous_cell_ids=[parent], blocking=True)
            elif review_uncertainty and parent in confirmed and abnormal(row) != confirmed[parent]:
                add('classification_conflict', 'An algorithm label disagrees with the human confirmed class of the incoming identity.',
                    [cid], previous_cell_ids=[parent])
    if not review_uncertainty:
        return issues

    import numpy as np
    policy = dict(peer_large=3.5, peer_small=0.1, growth_large=2.5, growth_small=0.25,
                  topology_cost_gap=0.03)
    policy.update(thresholds or {})
    if any(not math.isfinite(float(v)) or float(v) < 0 for v in policy.values()):
        raise ValueError('Invalid ambiguity thresholds')
    geometry = geometry_rows(csv_path)
    bodies = {cid: geometry[frame, cid] for cid in current}
    volume = {cid: float(np.sqrt(np.linalg.det(g['tensor']))) for cid, g in bodies.items()}
    peers=[v for cid,v in volume.items() if confirmed.get(cid) is not True]
    median = float(np.median(peers)) if peers else 0
    if median:
        for cid, v in volume.items():
            if confirmed.get(cid) is True:
                continue
            ratio = v / median
            if ratio > policy['peer_large'] or ratio < policy['peer_small']:
                add('peer_volume', f'Volume is {ratio:.3g} times the same-frame median.', [cid], ratio=ratio)
    if prefix:
        prev_geom = geometry_rows(prefix)
        for cid, row in prev.items():
            if confirmed.get(cid) is True:
                continue
            children = [k for k, r in current.items() if r.get('parentId') == cid and k not in prev]
            if cid not in current and not children:
                add('identity_disappeared', 'An existing normal identity has no continuation or daughters. Inspect its last recorded position.', [],
                    previous_cell_ids=[cid], previous_center_xyz=prev_geom[frame-1, cid]['center'].tolist())
            if len(children) == 1:
                add('incomplete_division', 'Only one daughter is linked to an ended identity.', children, previous_cell_ids=[cid])
            if cid in bodies:
                ratio = volume[cid] / float(np.sqrt(np.linalg.det(prev_geom[frame-1, cid]['tensor'])))
                if ratio > policy['growth_large'] or ratio < policy['growth_small']:
                    add('volume_change', f'Volume changed by a factor of {ratio:.3g} in one frame.', [cid], ratio=ratio)
    # Actual review logs, including six-model disagreement and unresolved volume checks.
    seen = set()
    track_map={}
    for cid,row in current.items():
        try:
            evidence=json.loads(row.get('autoLineageEvidence') or '{}')
        except ValueError:
            evidence={}
        if evidence.get('track_id'):
            track_map[evidence['track_id']]=cid
    def associated_ids(item):
        found=set()
        for key in ('cell_id','cell_ids','parent_id','parent_ids'):
            values=item.get(key,[])
            if isinstance(values,str):values=[values]
            if not isinstance(values,list):continue
            for raw in values:
                cid=(log_identity_map or {}).get(raw,track_map.get(raw,raw))
                if cid in current:found.add(cid)
                found.update(k for k,r in current.items() if r.get('parentId')==cid)
        center=item.get('body_center')
        if isinstance(center,list) and len(center)==3:
            for cid,body in bodies.items():
                delta=np.asarray(center,float)-body['center']
                if float(delta @ np.linalg.solve(body['tensor'],delta))<=1.:
                    found.add(cid)
        return found
    def scoped_walk(value,inherited=()):
        if isinstance(value,dict):
            ids=associated_ids(value) or set(inherited)
            yield value,ids
            for child in value.values():yield from scoped_walk(child,ids)
        elif isinstance(value,list):
            for child in value:yield from scoped_walk(child,inherited)
    for path in evidence_paths:
        path = Path(path)
        # Finder stores binary AppleDouble metadata next to real JSON on external disks.
        if path.name.startswith('._') or not path.is_file():
            continue
        try:
            data = read(path)
        except ValueError as exc:
            raise ValueError(f'Cannot read review evidence {path}: {exc}') from exc
        for item,affected in scoped_walk(data):
            state = item.get('status')
            if item.get('close_legacy_costs') is True or (
                    isinstance(item.get('legacy_cost_gap'), (float, int))
                    and abs(item['legacy_cost_gap']) <= policy['topology_cost_gap']):
                key = (str(path), 'near_tied_topology', item.get('legacy_cost_gap'))
                if key not in seen:
                    seen.add(key)
                    add('near_tied_topology', 'One-body and separate-body interpretations have closely competing costs.',
                        affected, evidence_path=str(path), cost_gap=item.get('legacy_cost_gap'))
            if state not in ('needs_review', 'completed_unresolved', 'requires_review'):
                continue
            alternatives=item.get('alternatives')
            if (isinstance(alternatives,list) and alternatives and
                    all(a.get('image_evidence',{}).get('status')=='ruled_out' for a in alternatives)):
                continue
            # A solved parent container can retain failed alternatives; only unresolved records alarm.
            if item.get('changed') is True or item.get('signal_supported') is True:
                continue
            key = (str(path), item.get('reason', ''), state,tuple(sorted(affected)),item.get('parent_id'),item.get('hypothesis_id'))
            if key in seen:
                continue
            seen.add(key)
            message=item.get('reason') or 'The image review did not resolve competing interpretations.'
            if not affected:message+=' This record has no reliable final object association; inspect the frame.'
            add('model_uncertainty', message, affected, evidence_path=str(path), evidence_status=state)
    return issues


def accept(root, session, ledger, request, csv_path, method):
    frame = request['frame']
    if ledger['accepted_csv'] and sha(ledger['accepted_csv'])!=ledger['accepted_sha256']:
        raise ValueError('Accepted prefix was modified outside the review protocol')
    edit_digest=sha(csv_path)
    attempt=uuid.uuid4().hex[:12]
    revision_number = len(ledger["revisions"]) + 1
    if readable_layout(root):
        target_name = f'{dataset_file_tag(session["config"]["dataset"])} cells through frame {frame:04d} - revision {revision_number:04d} - {attempt}.csv'
    else:
        target_name = f'f{frame:04d}_{revision_number:04d}_{attempt}.csv'
    target = run_path(root, 'accepted') / target_name
    stitch(ledger['accepted_csv'], csv_path, target, frame, dataset=session['config'].get('dataset'),
           input_dir=session['config'].get('input_dir'))
    if sha(csv_path)!=edit_digest or (ledger['accepted_csv'] and sha(ledger['accepted_csv'])!=ledger['accepted_sha256']):
        raise ValueError('Correction or accepted prefix changed during acceptance')
    intent=run_path(root, 'reviews')/(request['request_id']+'.'+attempt+'.intent.json')
    revision = dict(frame=frame, method=method, request_id=request['request_id'],
                    source_sha256=request['source_sha256'], csv=str(target), csv_sha256=sha(target),
                    edited_csv_sha256=edit_digest,accepted_unix=time.time(),intent_path=str(intent),
                    full_algorithm_stages_completed=request.get('full_algorithm_stages_completed',False))
    if method == 'human':
        revision['edited_csv'] = str(Path(csv_path).resolve())
    write(intent,dict(request=request,acceptance=revision,previous_accepted_sha256=ledger['accepted_sha256']))
    ledger['revisions'].append(revision)
    _, accepted_rows = csv_rows(target)
    current_rows = {identity(r):r for r in accepted_rows if frame_of(r)==frame and active(r)}
    known = ledger.get('confirmed_categories', {})
    # Machine labels never become human facts. Manual category follows the
    # same identity; approved new identities acquire explicit human provenance.
    ledger['confirmed_categories'] = dict(known)
    if method=='human':
        ledger['confirmed_categories'].update({cid:abnormal(r) for cid,r in current_rows.items()})
    ledger.update(accepted_csv=str(target), accepted_sha256=sha(target), accepted_frame=frame)
    if method == 'automatic':
        try:
            check_pause(root)
        except FramePaused:
            # Only this uncommitted attempt owns these two UUID-named files.
            target.unlink()
            intent.unlink()
            raise
    write(run_path(root, 'ledger.json'), ledger)
    write(run_path(root, 'reviews') / (request['request_id'] + '.json'), dict(request=request, acceptance=revision))
    from assisted_pipeline_timing import record_review
    record_review(root, request, revision)
    # Automatic acceptance is still inside a live worker. Publishing "ready"
    # here would briefly unlock an attached Studio while the next frame starts.
    status(root, 'running' if method == 'automatic' else 'ready', stage='accepted',
           frame=frame, accepted_frame=frame, accepted_csv=str(target), request=None)


def recover_acceptance(root,ledger):
    """Atomic ledger replacement is the commit point; finish receipts after a crash."""
    if not ledger['revisions'] or not run_path(root, 'request.json').exists():
        return False
    request=read(run_path(root, 'request.json'));revision=ledger['revisions'][-1]
    if revision['request_id']!=request['request_id']:
        return False
    if sha(request['draft_csv'])!=request['source_sha256']:
        raise ValueError('Original review draft changed')
    if sha(ledger['accepted_csv'])!=ledger['accepted_sha256'] or revision['csv_sha256']!=ledger['accepted_sha256']:
        raise ValueError('Committed accepted CSV changed')
    if revision.get('intent_path'):
        intent=read(revision['intent_path'])
        if intent['request']!=request or intent['acceptance']!=revision:
            raise ValueError('Acceptance recovery intent changed')
    write(run_path(root, 'reviews')/(request['request_id']+'.json'),dict(request=request,acceptance=revision))
    from assisted_pipeline_timing import record_review
    record_review(root,request,revision)
    if read(run_path(root, 'status.json')).get('state')!='completed':
        status(root,'ready',stage='accepted',frame=revision['frame'],accepted_frame=revision['frame'],
               accepted_csv=ledger['accepted_csv'],request=None)
    return True


def initialize(root):
    from hayes_tracking.run_timing import Recorder, activate, span
    plan=read(Path(root)/'plan.json')
    with Recorder(Path(root)/plan['jobs'][0]['name']/'timing') as recorder, activate(recorder):
        with span('whole_pipeline'):
            return _initialize(root)


def _initialize(root):
    """The first observation has no transition to refine or infer ancestry from."""
    import run_cell_universe_pipeline as full
    signal.signal(signal.SIGTERM,full.cancel)
    signal.signal(signal.SIGINT,full.cancel)
    root=Path(root);plan=read(root/'plan.json');job=plan['jobs'][0]
    if job['start']!=job['end'] or job.get('initialization')!='automatic':
        raise ValueError('Initialization worker accepts exactly one automatic first frame')
    cpp=Path(plan['cpp_root']);loc=root/job['name'];loc.mkdir(exist_ok=True)
    started=time.time()
    def state(**values):
        write(loc/'run_state.json',dict(status='running',started_unix=started,**values))
    try:
        from hayes_tracking.run_timing import span
        with span('preflight'):full.verify_snapshot(root,job)
        state(stage='initial_segmentation')
        base=loc/'baseline'
        command=[sys.executable,'-B','-u',str(full.resolve(plan['baseline_runner'],cpp)),
                 '--config',str(full.resolve(plan['baseline_profile'],cpp)),
                 '--input-dir',job['input_dir'],'--start',str(job['start']),'--end',str(job['end']),
                 '--output',str(base),'--cpp-root',str(cpp),'--trace-level','decisions',
                 '--solver-seconds',str(plan['execution'].get('solver_seconds',120))]
        write(loc/'command.json',command)
        with span('baseline_process'):full.run_baseline_process(command,state)
        with span('baseline_validation'):full.seal(base)
        state(stage='initial_volume_review')
        from final_volume_review import run_final_volume_review
        settings=read(base/'manifest.json')['settings']
        binding=run_final_volume_review(base/'lineage.json',base/'manifest.json',settings,loc/'final_volume_review')
        state(stage='initial_csv_export')
        from export_hayes_studio_review import export
        target=loc/'initial.csv'
        with span('csv_export_validation'):
            export(base/'lineage.json',base/'manifest.json',Path(plan['export']['schema_csv']),target,
                   dataset=job['dataset'],studio_source=Path(plan['export']['studio_source']),volume_audit=binding)
        with span('final_validation'):full.verify_snapshot(root,job)
        write(loc/'run_state.json',dict(status='complete',stage='initialization_delivered',
              delivered_csv=str(target),csv_sha256=sha(target),started_unix=started,completed_unix=time.time(),
              all_applicable_stages_completed=True,full_algorithm_stages_completed=False,
              initialization_only=True,not_applicable_stages=list(STAGES),
              reason='First observation has no preceding frame; temporal transition refinements begin at the next frame.',
              accuracy_verified=False))
    except BaseException as exc:
        full.stop_child()
        write(loc/'run_state.json',dict(status='failed',error=str(exc),stage='initialization_failed'))
        raise


def compute_frame(root, frame):
    """Prepare and execute one frame inside its supervisor-owned process group."""
    session, ledger = read(run_path(root, 'session.json')), read(run_path(root, 'ledger.json'))
    if frame != ledger['accepted_frame'] + 1 or frame > session['config']['end']:
        raise ValueError('Frame does not follow the accepted checkpoint')
    loc = prepare_transition(root, session, ledger, frame)
    name = job_key(session['config']['dataset'])
    job_state = loc / name / 'run_state.json'
    if job_state.exists():
        state = read(job_state).get('status')
        if state == 'complete':
            return
        if state == 'failed':
            raise RuntimeError('Previous transition failed; retained diagnostics need explicit recovery: ' + str(job_state))
    scripts = Path(read(loc / 'plan.json')['cpp_root']) / 'scripts'
    if ledger['accepted_csv']:
        arguments = [str(scripts / 'run_cell_universe_pipeline.py'), '--worker', name, '--root', str(loc)]
    else:
        arguments = [str(scripts / 'assisted_pipeline.py'), 'initialize', '--root', str(loc)]
    os.environ['CELLUNIVERSE_ASSISTED_FRAME_GROUP'] = str(os.getpid())
    with (loc / 'worker.log').open('ab') as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.execv(sys.executable, [sys.executable, '-B', '-u', *arguments])


def finish_frame_group(process):
    """Reap the owned frame and verify its private process group is empty."""
    # Never signal a PID read from a saved session. run_frame launched this
    # process as a session leader, so even a surviving native grandchild is
    # addressed by the original group ID after its immediate parent exits.
    if process.returncode is not None:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return  # Normal exit with no remaining group members.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)
    # wait() confirms only the leader. The OS may still be removing other
    # members. Do not publish a paused checkpoint until the group is gone.
    deadline = time.monotonic() + 5
    while True:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Cannot verify that frame process group {process.pid} stopped. '
                               'Do not restart until its workers have exited.')
        time.sleep(.01)


def run_frame(root, session, frame, guard_fds):
    from assisted_pipeline_timing import safe_update
    name = job_key(session['config']['dataset'])
    loc = run_path(root, 'transitions') / f'f{frame:04d}'
    job_state = loc / name / 'run_state.json'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', QT_QPA_PLATFORM='offscreen')
    env.pop('CELLUNIVERSE_STUDIO_OWNER_PID', None)
    # The frame process keeps both locks even if its supervisor crashes.
    process = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                                'compute-frame', '--session', str(root), '--frame', str(frame)],
                               start_new_session=True, pass_fds=guard_fds, env=env)
    next_update = 0.
    try:
        while process.poll() is None:
            check_pause(root)
            if time.monotonic() >= next_update:
                state = read(job_state) if job_state.exists() else {}
                activity_path = loc / name / 'baseline/timing/live_activity.json'
                activity = read(activity_path) if activity_path.exists() else {}
                if state:
                    safe_update(root, loc, name, frame, live=True)
                status(root, 'running', stage=state.get('stage', 'preparing_transition'), frame=frame,
                       worker_pid=process.pid, worker_log=str(loc / 'worker.log'), transition_dir=str(loc),
                       activity=activity if state.get('stage') in {'baseline','initial_segmentation'} else {},
                       latest_event=state.get('latest_event'))
                next_update = time.monotonic() + 2
            time.sleep(0.05)
    finally:
        # Also cover a pause racing with a normally exiting leader.
        finish_frame_group(process)
    check_pause(root)
    if process.returncode:
        raise RuntimeError('Complete algorithm failed; no next frame started. See session log and ' + str(loc / 'worker.log'))
    return loc


def approve(root, request_id, source_sha256, csv_path):
    root = Path(root).resolve()
    check_storage(root)
    with session_lock(root):
        session, ledger = read(run_path(root, 'session.json')), read(run_path(root, 'ledger.json'))
        current = read(run_path(root, 'status.json'))
        request = read(run_path(root, 'request.json'))
        if ledger['accepted_csv'] and sha(ledger['accepted_csv'])!=ledger['accepted_sha256']:
            raise ValueError('Accepted prefix was modified outside the review protocol')
        if (request['request_id']==request_id and request['source_sha256']==source_sha256
                and recover_acceptance(root,ledger)):
            return read(run_path(root, 'status.json'))
        if (current['state'] != 'needs_review' or request['request_id'] != request_id
                or request['source_sha256'] != source_sha256 or request['run_id'] != session['run_id']
                or sha(request['draft_csv']) != source_sha256
                or request['accepted_sha256'] != ledger['accepted_sha256']):
            raise ValueError('Stale review: this request or its source has changed')
        edited_hash = sha(csv_path)
        validate_edit(request['draft_csv'], csv_path, request['frame'], ledger['accepted_csv'],ledger.get('confirmed_categories',{}))
        if (sha(csv_path) != edited_hash or sha(request['draft_csv'])!=source_sha256 or
                (ledger['accepted_csv'] and sha(ledger['accepted_csv'])!=ledger['accepted_sha256'])):
            raise ValueError('Correction changed during validation')
        accept(root, session, ledger, request, csv_path, 'human')
        return read(run_path(root, 'status.json'))


@serial_worker
def run(root,_locked=False,_guard_fds=()):
    root = Path(root).resolve()
    check_storage(root)
    with (nullcontext() if _locked else session_lock(root)):
        session, ledger = read(run_path(root, 'session.json')), read(run_path(root, 'ledger.json'))
        cfg = session['config']
        name = job_key(cfg['dataset'])
        if ledger['accepted_csv'] and sha(ledger['accepted_csv'])!=ledger['accepted_sha256']:
            raise ValueError('Accepted prefix was modified outside the review protocol')
        recovered=recover_acceptance(root,ledger)
        if read(run_path(root, 'status.json'))['state'] == 'needs_review' and not recovered:
            return 42
        try:
            check_pause(root)
            for frame in range(ledger['accepted_frame'] + 1, cfg['end'] + 1):
                check_storage(root)
                check_pause(root)
                status(root, 'running', stage='preparing_transition', frame=frame, request=None)
                loc = run_frame(root, session, frame, _guard_fds)
                check_pause(root)
                job_state = loc / name / 'run_state.json'
                result = read(job_state)
                from assisted_pipeline_timing import safe_update as update_timing
                update_timing(root,loc,name,frame)
                initialization_complete = (not ledger['accepted_csv'] and result.get('initialization_only') is True
                         and result.get('all_applicable_stages_completed') is True
                         and result.get('not_applicable_stages')==list(STAGES))
                if result.get('status') != 'complete' or not (result.get('full_algorithm_stages_completed') is True or initialization_complete):
                    raise RuntimeError('Incomplete transition cannot be reviewed or propagated')
                draft = Path(result['delivered_csv'])
                if sha(draft) != result['csv_sha256']:
                    raise ValueError('Transition CSV differs from delivery receipt')
                review_uncertainty = cfg.get('mode', 'assisted') == 'assisted'
                evidence = []
                log_mapping = {}
                if review_uncertainty:
                    evidence = list((loc / name / 'baseline/scene_reviews').glob('*.json'))
                    evidence += list((loc / name / 'final_volume_review').glob('**/f*.json'))
                    evidence += [loc / name / 'pipeline_quality_gate.json']
                    identity_path=loc/name/'boundary/export_identity_mapping.json'
                    log_mapping={cid:v['identity'] for cid,v in read(identity_path).items()} if identity_path.exists() else {}
                issues = collect_issues(draft, frame, ledger['accepted_csv'], evidence, cfg.get('ambiguity'),
                                        ledger.get('confirmed_categories', {}), log_mapping,
                                        review_uncertainty=review_uncertainty)
                request = dict(schema=PROTOCOL, run_id=session['run_id'], session_dir=str(root), request_id=uuid.uuid4().hex,
                               frame=frame, dataset=cfg['dataset'], input_dir=cfg['input_dir'], draft_csv=str(draft),
                               preview_csv=str(draft), source_sha256=sha(draft), accepted_csv=ledger['accepted_csv'],
                               accepted_sha256=ledger['accepted_sha256'], issues=issues,
                               all_applicable_stages_completed=True, full_algorithm_stages_completed=not initialization_complete,
                               not_applicable_stages=list(STAGES) if initialization_complete else [],algorithm_variant=session['algorithm_variant'],
                               created_unix=time.time())
                check_pause(root)
                write(run_path(root, 'request.json'), request)
                if (any(i.get('blocking') for i in issues) or
                        (review_uncertainty and (issues or cfg.get('review_every_frame', False)))):
                    status(root, 'needs_review', stage='awaiting_human', frame=frame, request=request,
                           preview_csv=str(draft), accepted_csv=ledger['accepted_csv'], worker_pid=None)
                    return 42
                accept(root, session, ledger, request, draft, 'automatic')
                check_pause(root)
            target = Path(cfg['delivery_csv'])
            if not ledger['accepted_csv']:
                raise ValueError('No accepted result')
            if target.exists():
                if sha(target) != ledger['accepted_sha256']:
                    raise FileExistsError('Delivery target changed; it will not be overwritten')
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as dest, Path(ledger['accepted_csv']).open('rb') as src:
                    shutil.copyfileobj(src, dest)
                if sha(target) != ledger['accepted_sha256']:
                    raise OSError('Delivery readback failed')
            transition_count=sum(1 for revision in ledger['revisions'] if revision['frame']>cfg['start']
                                 and revision.get('full_algorithm_stages_completed') is True)
            write(target.with_suffix('.assisted.json'), dict(session_dir=str(root), csv_sha256=sha(target),
                   algorithm_variant=session['algorithm_variant'], full_algorithm_stages_completed=transition_count>0,
                   all_applicable_stages_completed=True,completed_transitions=transition_count,
                   accuracy_verified=False, revisions=ledger['revisions'], future_gt_reads=0))
            status(root, 'completed', stage='delivered', frame=cfg['end'], delivered_csv=str(target),
                   accepted_csv=ledger['accepted_csv'], csv_sha256=sha(target), worker_pid=None, request=None,
                   all_applicable_stages_completed=True,full_algorithm_stages_completed=transition_count>0,
                   completed_transitions=transition_count)
            return 0
        except FramePaused:
            raise
        except BaseException as exc:
            status(root, 'failed', stage='stopped_without_propagation', error=str(exc), worker_pid=None)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--config', required=True, type=Path); p.add_argument('--cpp-root', required=True, type=Path)
    for name in ('run', 'pause', 'status'):
        p = sub.add_parser(name); p.add_argument('--session', required=True, type=Path)
    p = sub.add_parser('approve'); p.add_argument('--session', required=True, type=Path)
    p.add_argument('--request-id', required=True); p.add_argument('--source-sha256', required=True); p.add_argument('--csv', required=True, type=Path)
    p = sub.add_parser('compute-frame'); p.add_argument('--session', required=True, type=Path); p.add_argument('--frame', required=True, type=int)
    p = sub.add_parser('initialize');p.add_argument('--root',required=True,type=Path)
    args = parser.parse_args()
    if args.command in ('run','approve'):
        session=read(run_path(args.session, 'session.json'))
        engine=Path(session['engine_root'])
        receipt=read(engine/'source_receipt.json')
        if sha(engine/'source_receipt.json')!=session['engine_source_sha256']:
            raise ValueError('Frozen session source receipt changed')
        frozen=engine/'source_snapshot/C++/scripts/assisted_pipeline.py'
        if sha(frozen)!=receipt['files']['scripts/assisted_pipeline.py']['sha256']:
            raise ValueError('Frozen assisted session runner changed')
        if frozen.resolve()!=Path(__file__).resolve():
            # Both inference and acceptance semantics remain bound to the
            # session's version even when the developer checkout is updated.
            os.execv(sys.executable,[sys.executable,'-B',str(frozen),*sys.argv[1:]])
    if args.command == 'prepare':
        with watch_studio_command(), args.config.open('rb') as manifest:
            if os.environ.get('CELLUNIVERSE_STUDIO_SESSION_DIR'):
                # History takes the exclusive side before deleting a run.
                fcntl.flock(manifest, fcntl.LOCK_SH | fcntl.LOCK_NB)
                if not os.path.samestat(os.fstat(manifest.fileno()), args.config.stat()):
                    raise RuntimeError('The run folder changed before preparation started')
            prepare(args.config, args.cpp_root)
    elif args.command == 'run':
        def interrupted(signum, frame):
            raise InterruptedError('Assisted supervisor stopped; unfinished frame not accepted')
        signal.signal(signal.SIGTERM,interrupted)
        signal.signal(signal.SIGINT,interrupted)
        return run(args.session)
    elif args.command == 'approve':
        with watch_studio_command():
            approve(args.session, args.request_id, args.source_sha256, args.csv)
    elif args.command == 'compute-frame':
        compute_frame(args.session, args.frame)
    elif args.command == 'initialize':
        initialize(args.root)
    elif args.command == 'pause':
        write(run_path(args.session, 'pause_requested.json'), dict(requested_unix=time.time()))
    else:
        print(json.dumps(read(run_path(args.session, 'status.json')), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print(json.dumps(dict(state='failed', error=str(error)), ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
