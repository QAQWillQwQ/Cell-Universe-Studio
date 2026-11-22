"""Audit final sealed geometry using the same inference volume review policy.

The source prediction remains unchanged. Only flagged frames load raw TIFFs.
Calibration values are supplied as settings; this module has no GT input.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

from hayes_tracking.run_timing import span
from hayes_tracking.scene_completion import require_completed_scene_evidence
from hayes_tracking.scene_evidence import geometry_key

WORK_FIELDS = ('attempted_model_results', 'completed_model_results', 'cached_model_results',
               'logically_rejected_comparisons', 'logically_unneeded_model_results',
               'cached_logically_rejected_comparisons', 'cached_logically_unneeded_model_results')


def freeze_calibration(config, cpp, output_root, settings, resolve):
    """Bind the small calibration record without following any recorded GT path."""
    policy = settings.get('volume_sanity_review')
    binding = config.get('volume_review_calibration')
    if policy is None:
        if binding is not None:
            raise ValueError('Calibration record supplied without a volume review policy')
        return None, {}
    if not isinstance(binding, dict) or set(binding) != {'path', 'sha256'}:
        raise ValueError('Enabled volume review needs an explicit calibration record binding')
    source = resolve(binding['path'], cpp)
    expected = binding['sha256']
    if sha(source) != expected or expected != policy['calibration_sha256']:
        raise ValueError('Volume calibration hash differs from runtime settings')
    record = json.loads(source.read_text())
    thresholds = record['thresholds']
    if (record.get('schema') != 'volume_review_policy_calibration_v1'
            or policy['same_frame_volume_ratio'] != [thresholds['peer_small'], thresholds['peer_large']]
            or policy['continuation_volume_ratio'] != [thresholds['growth_small'], thresholds['growth_large']]):
        raise ValueError('Runtime volume limits differ from their calibration record')
    target = Path(output_root)/'inputs/volume_review_calibration.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    shutil.copyfile(source, target)
    if sha(source) != expected or sha(target) != expected:
        raise ValueError('Volume calibration changed during snapshot')
    return dict(path=str(target), sha256=expected, source_uri=binding['path'],
                inference_uses='Only the numeric settings; recorded GT paths are not opened'), {
                    str(target.relative_to(output_root)): expected}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    path = Path(path)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def new_attempt(root):
    """Keep partial and failed work; this audit never silently adopts old fits."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        path = root/f'attempt_{index:04d}'
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


def frame_context(data, index):
    """Adapt real final edges to measurement groups, never birth parent metadata."""
    frame = data['frames'][index]
    cells = frame['cells']
    by_id = {cell['cell_id']: (i, cell) for i, cell in enumerate(cells)}
    if len(by_id) != len(cells):
        raise ValueError('Duplicate final observation identity')
    previous = [] if index == 0 else data['frames'][index - 1]['cells']
    parent_index = {cell['cell_id']: i for i, cell in enumerate(previous)}
    if len(parent_index) != len(previous):
        raise ValueError('Duplicate previous observation identity')
    if index and data['frames'][index - 1]['frame'] != frame['frame'] - 1:
        raise ValueError('Final volume review needs consecutive recorded frames')
    incoming, grouped = {}, {}
    for edge in data['edges']:
        if edge['to_frame'] != frame['frame']:
            continue
        if (index == 0 or edge['from_frame'] != frame['frame'] - 1
                or edge['from_cell_id'] not in parent_index
                or edge['to_cell_id'] not in by_id
                or edge['to_cell_id'] in incoming):
            raise ValueError('Final edge has no unique immediately preceding observation')
        if edge['kind'] not in ('continuation', 'division'):
            raise ValueError('Unsupported final edge kind for volume review')
        if edge['kind'] == 'continuation' and edge['from_cell_id'] != edge['to_cell_id']:
            raise ValueError('Continuation changed identity')
        incoming[edge['to_cell_id']] = edge
        grouped.setdefault(edge['from_cell_id'], []).append(edge)
    chosen, records = [], {}
    for cid, pi in parent_index.items():
        edges = sorted(grouped.get(cid, []), key=lambda edge: by_id[edge['to_cell_id']][0])
        if not edges:
            continue
        kinds = {edge['kind'] for edge in edges}
        if len(kinds) != 1 or (kinds == {'continuation'} and len(edges) != 1):
            raise ValueError('Final parent has incompatible outgoing edge kinds')
        if kinds == {'division'} and len(edges) != 2:
            raise ValueError('Final division lacks exactly two children')
        indices = [by_id[edge['to_cell_id']][0] for edge in edges]
        bodies = [cells[i] for i in indices]
        kind = next(iter(kinds))
        if kind == 'continuation' and bodies[0].get('event') == 'unobserved_continuation':
            kind = 'unobserved_continuation'
        option = dict(hypothesis_id=f"final_f{frame['frame']}_parent_{pi}", parent_index=pi,
                      kind=kind, cells=bodies,
                      source_indices=[] if kind == 'unobserved_continuation' else indices)
        chosen.append(option)
    for i, cell in enumerate(cells):
        if cell['cell_id'] not in incoming:
            chosen.append(dict(hypothesis_id=f"final_f{frame['frame']}_birth_{i}",
                parent_index=None, kind='birth', cells=[cell], source_indices=[i]))
    for option in chosen:
        for i, cell in enumerate(option['cells']):
            records[option['hypothesis_id'], i] = cell
    if len(records) != len(cells):
        raise ValueError('Final body coverage changed during audit adaptation')
    return previous, chosen, records


def run_final_volume_review(source, manifest_path, settings, output, *,
                            collect=None, review=None, compare=None, image_reader=None):
    """Produce a separately sealed audit; execution failure blocks the caller."""
    source, manifest_path, output = map(Path, (source, manifest_path, output))
    if settings.get('volume_sanity_review') is None:
        raise ValueError('Final volume audit requires the shared baseline policy')
    if collect is None or review is None:
        from hayes_tracking.volume_sanity_review import collect_volume_triggers, review_volume_sanity
        collect = collect or collect_volume_triggers
        review = review or review_volume_sanity
    if compare is None:
        from hayes_tracking.scene_evidence import compare_scenes
        compare = compare_scenes
    if image_reader is None:
        import tifffile
        image_reader = tifffile.imread
    output = new_attempt(output)
    started = time.monotonic()
    source_sha, manifest_sha = sha(source), sha(manifest_path)
    seal_path = source.parent/'prediction_seal.json'
    seal_sha = sha(seal_path)
    sealed = json.loads(seal_path.read_text())
    if sealed.get('status') != 'complete' or sealed.get('lineage_sha256') != source_sha:
        raise ValueError('Final volume audit requires a complete exact prediction seal')
    data = json.loads(source.read_text())
    manifest = json.loads(manifest_path.read_text())
    settings = deepcopy(settings)
    settings_sha = digest(settings)
    if digest(manifest['settings']) != settings_sha:
        raise ValueError('Final audit settings differ from baseline inference settings')
    frame_numbers = [frame['frame'] for frame in data['frames']]
    images = {record['frame']: record for record in manifest['frames']}
    if len(images) != len(manifest['frames']) or frame_numbers != sorted(images):
        raise ValueError('Final prediction and raw image manifest scopes differ')
    spacing = manifest['coordinate_system']['spacing_xyz']
    receipt = dict(schema='final_volume_review_v1', status='running', source=str(source),
        source_sha256=source_sha, seal_sha256=seal_sha, manifest=str(manifest_path),
        manifest_sha256=manifest_sha, settings_sha256=settings_sha,
        policy=deepcopy(settings['volume_sanity_review']), gt_access=False,
        attempt=str(output), resume_policy='Every invocation uses a new attempt and recomputes the audit. Prior failed or completed evidence is retained unchanged; no prior fit is adopted.',
        changes_geometry=False, changes_identity=False, changes_category=False,
        frame_numbers=frame_numbers, frames=[], observations=[], images_read=0,
        adapter_scope='source_indices here are final observation indices used only as an observed flag; they are not native source ownership. Parent association comes exclusively from final adjacent-frame edges.',
        scope='Completed signal support audit; neither segmentation boundaries nor biological correctness are certified.')
    receipt.update({field: 0 for field in WORK_FIELDS})
    receipt['evidence_warnings'] = []
    active_audit, active_frame = None, None
    try:
        with span('final_volume_review'):
            for index, frame in enumerate(data['frames']):
                active_audit, active_frame = None, frame['frame']
                with span('final_volume_measurement', frame=frame['frame']):
                    parents, chosen, body_records = frame_context(data, index)
                    before = digest([parents, chosen])
                    flags = collect(parents, chosen, settings, spacing)
                entry = dict(frame=frame['frame'], flagged_bodies=len(flags), image_read=False)
                receipt['frames'].append(entry)
                if not flags:
                    continue
                image_record = images[frame['frame']]
                image_path = Path(image_record['image_path'])
                if image_path.suffix.lower() not in ('.tif', '.tiff'):
                    raise ValueError('Volume review image source must be TIFF')
                if sha(image_path) != image_record['image_sha256']:
                    raise ValueError('Raw TIFF changed before final volume review')
                with span('final_volume_image_read', frame=frame['frame']):
                    image = image_reader(image_path)
                receipt['images_read'] += 1
                entry['image_read'] = True
                try:
                    if list(image.shape) != image_record['shape_zyx']:
                        raise ValueError('Final review image shape differs from manifest')
                    audit = review(image, parents, chosen, settings, spacing, compare,
                                   phase='final_pipeline', cache={})
                    active_audit = audit
                finally:
                    del image
                require_completed_scene_evidence(audit, 'final_volume_review')
                if audit.get('status') != 'complete':
                    raise RuntimeError('Final volume review did not complete')
                expected = {(f['hypothesis_id'], f['body_index']) for f in flags}
                actual = [(r['hypothesis_id'], r['body_index']) for r in audit['reviews']]
                if len(actual) != len(set(actual)) or set(actual) != expected:
                    raise RuntimeError('Final volume review did not cover every flagged body exactly once')
                if digest([parents, chosen]) != before or digest(settings) != settings_sha:
                    raise RuntimeError('Volume audit modified inference geometry or settings')
                if sha(image_path) != image_record['image_sha256']:
                    raise ValueError('Raw TIFF changed during final volume review')
                audit.update(frame=frame['frame'], source_sha256=source_sha,
                             settings_sha256=settings_sha, raw_tiff=str(image_path),
                             raw_tiff_sha256=image_record['image_sha256'])
                audit_path = output/f"f{frame['frame']:04d}.json"
                write_new(audit_path, audit)
                entry.update(audit_path=str(audit_path), audit_sha256=sha(audit_path))
                from full_pipeline_quality import scan_statuses
                work = scan_statuses(audit_path)
                if work['execution_failures']:
                    raise RuntimeError('Final volume audit contains incomplete model records')
                for field in WORK_FIELDS:
                    entry[field] = work.get(field, 0)
                    receipt[field] += work.get(field, 0)
                receipt['evidence_warnings'].extend(work['evidence_warnings'])
                for review_index, row in enumerate(audit['reviews']):
                    key = row['hypothesis_id'], row['body_index']
                    cell = body_records[key]
                    if row.get('status') != 'completed_unresolved' or row.get('boundary_correctness_verified') is not False:
                        raise RuntimeError('Signal evidence was mislabeled as verified segmentation')
                    receipt['observations'].append(dict(frame=frame['frame'], cell_id=cell['cell_id'],
                        body_geometry_sha256=digest(geometry_key([cell])),
                        audit_path=str(audit_path), audit_sha256=entry['audit_sha256'],
                        review_index=review_index, status='completed_unresolved',
                        triggers=row['triggers'], ratio_to_frame_median=row['ratio_to_frame_median'],
                        ratio_to_previous=row['ratio_to_previous'],
                        bounds=deepcopy(settings['volume_sanity_review']),
                        boundary_correctness_verified=False))
            if sha(source) != source_sha or sha(manifest_path) != manifest_sha or sha(seal_path) != seal_sha:
                raise ValueError('Final prediction or manifest changed during volume review')
        receipt.update(status='complete', algorithm_execution_complete=True,
            flagged_bodies=len(receipt['observations']), unresolved_bodies=len(receipt['observations']),
            all_requested_comparisons_scored=not receipt['evidence_warnings'],
            accuracy_verified=False, seconds=time.monotonic()-started)
        path = output/'receipt.json'
        write_new(path, receipt)
        return dict(path=str(path), sha256=sha(path))
    except BaseException as exc:
        failure_evidence = getattr(exc, 'audit', None)
        if failure_evidence is None:
            failure_evidence = active_audit
        if failure_evidence is not None:
            failure_path = output/'failed_model_evidence.json'
            write_new(failure_path, dict(frame=active_frame, source_sha256=source_sha,
                settings_sha256=settings_sha, audit=failure_evidence))
            receipt['failed_model_evidence'] = dict(frame=active_frame, path=str(failure_path),
                                                   sha256=sha(failure_path))
        receipt.update(status='failed', algorithm_execution_complete=False,
            error=str(exc), traceback=traceback.format_exc(), seconds=time.monotonic()-started)
        write_new(output/'failed_receipt.json', receipt)
        raise


def load_volume_review_links(binding, source, manifest_path):
    """Resolve compact CSV links only from a complete hash-bound exact audit."""
    if binding is None:
        return {}, None
    path = Path(binding['path'])
    if sha(path) != binding['sha256']:
        raise ValueError('Final volume receipt hash changed')
    receipt = json.loads(path.read_text())
    if (receipt.get('schema') != 'final_volume_review_v1' or receipt.get('status') != 'complete'
            or not receipt.get('algorithm_execution_complete') or receipt.get('gt_access') is not False
            or receipt['source_sha256'] != sha(source) or receipt['manifest_sha256'] != sha(manifest_path)):
        raise ValueError('Final volume audit is incomplete or bound to other predictions')
    nodes = {(frame['frame'], cell['cell_id']): cell
             for frame in json.loads(Path(source).read_text())['frames'] for cell in frame['cells']}
    linked, verified = {}, {}
    for row in receipt['observations']:
        key = row['frame'], row['cell_id']
        if key in linked or key not in nodes or digest(geometry_key([nodes[key]])) != row['body_geometry_sha256']:
            raise ValueError('Final volume audit body binding changed')
        audit_path = Path(row['audit_path'])
        if audit_path.parent.resolve() != path.parent.resolve():
            raise ValueError('Final volume evidence lies outside its audit directory')
        if audit_path not in verified:
            if sha(audit_path) != row['audit_sha256']:
                raise ValueError('Final volume image evidence hash changed')
            verified[audit_path] = json.loads(audit_path.read_text())
            require_completed_scene_evidence(verified[audit_path])
        evidence = verified[audit_path]['reviews'][row['review_index']]
        if row['status'] != 'completed_unresolved' or evidence.get('status') != row['status']:
            raise ValueError('Final volume review status changed')
        linked[key] = deepcopy(row)
    if len(linked) != receipt['flagged_bodies'] or len(linked) != receipt['unresolved_bodies']:
        raise ValueError('Final volume observation count changed')
    return linked, dict(binding, flagged_bodies=len(linked), unresolved_bodies=len(linked),
        algorithm_execution_complete=True, all_requested_comparisons_scored=receipt['all_requested_comparisons_scored'],
        evidence_warnings=receipt['evidence_warnings'],
        **{field: receipt[field] for field in WORK_FIELDS}, accuracy_verified=False, gt_access=False)
