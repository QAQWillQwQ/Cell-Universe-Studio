#!/usr/bin/env python3
"""Measure fluorescence consistency on explicit GT lineage, not physical mass.

Read-only study. No inference, model tuning, automatic lineage repair, or GT edits.
The daughters' union is measured once, avoiding double counting overlap.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVIDENCE = ROOT / 'C++/tmp/hayes3d_20261005/lineage'
DEFAULT_OUT = ROOT / 'C++/tmp/recall_20261007/fluorescence'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def mask(xyz, cell, factor=1.):
    d = xyz - np.asarray(cell['raw_xyz'])
    return np.einsum('ni,ij,nj->n', d, np.linalg.inv(cell['raw_shape_tensor']), d) <= factor * factor


def measure(volume, group, neighbors):
    lo = np.floor(np.min([np.array(c['raw_xyz']) - 1.65 * np.sqrt(np.diag(c['raw_shape_tensor'])) for c in group], axis=0)) - 1
    hi = np.ceil(np.max([np.array(c['raw_xyz']) + 1.65 * np.sqrt(np.diag(c['raw_shape_tensor'])) for c in group], axis=0)) + 2
    clipped = bool(np.any(lo < 0) or np.any(hi > volume.shape[::-1]))
    lo = np.maximum(lo, 0).astype(int)
    hi = np.minimum(hi, volume.shape[::-1]).astype(int)
    zz, yy, xx = np.mgrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    xyz = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(float)
    values = volume[zz, yy, xx].ravel().astype(float)
    union = lambda factor: np.logical_or.reduce([mask(xyz, c, factor) for c in group])
    ring = union(1.65) & ~union(1.25)
    for c in neighbors:
        ext = np.sqrt(np.diag(c['raw_shape_tensor']))
        center = np.asarray(c['raw_xyz'])
        if np.any(center + ext < lo) or np.any(center - ext > hi):
            continue
        ring &= ~mask(xyz, c)
    bg = float(np.median(values[ring])) if ring.any() else None
    result = {'background': bg, 'ring_voxels': int(ring.sum()), 'roi_clipped': clipped, 'scales': {}}
    for factor in [.8, 1., 1.2]:
        inside = union(factor)
        v = values[inside]
        result['scales'][str(factor)] = {
            'voxels': int(inside.sum()), 'raw_sum': float(v.sum()),
            'background_corrected_sum': float((v-bg).sum()) if bg is not None else None,
            'positive_excess_sum': float(np.maximum(v-bg, 0).sum()) if bg is not None else None,
            'mean_intensity': float(v.mean()) if len(v) else None,
        }
    return result


def distribution(values):
    values = np.array([x for x in values if x is not None and np.isfinite(x)])
    return {'n': len(values), 'quantiles': dict(zip(['min','p10','p25','median','p75','p90','max'], np.quantile(values,[0,.1,.25,.5,.75,.9,1]).tolist()))} if len(values) else {'n': 0}


def verify_measurement_controls():
    """Known fluorescence and label ambiguity controls, independent of real GT."""
    z, y, x = np.indices((41, 41, 41))
    body = ((x-20)/6)**2 + ((y-20)/4)**2 + ((z-20)/3)**2 <= 1
    volume = np.where(body, 19., 7.)
    cell = {'raw_xyz': [20., 20., 20.], 'raw_shape_tensor': np.diag([36., 16., 9.]).tolist()}
    measured = measure(volume, [cell], [])
    duplicated = measure(volume, [cell, cell], [])
    expected = float(12*body.sum())
    assert measured['background'] == 7.
    assert measured['scales']['1.0']['background_corrected_sum'] == expected
    assert duplicated == measured, 'overlapping daughter union double counted signal'
    translated = dict(cell, raw_xyz=[23., 20., 20.])
    shifted = measure(np.roll(volume, 3, axis=2), [translated], [])
    assert shifted['scales'] == measured['scales']
    # One fluorescent body and two labels partitioning it have identical images.
    left, right = body & (x < 20), body & (x >= 20)
    rendered_one = 7. + 12.*body
    rendered_two = 7. + 12.*left + 12.*right
    assert np.array_equal(rendered_one, rendered_two)
    return {'known_background_and_signal': True, 'overlap_counted_once': True,
            'integer_translation_invariant': True, 'label_partition_residual_difference': 0.,
            'label_partition_total_signal_difference': 0.,
            'interpretation': 'A pixel residual or total fluorescence alone cannot distinguish labelings with the same rendered signal.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence', type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(verify_measurement_controls(), indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.evidence/'gt_manifest.json').read_text())
    events = json.loads((args.evidence/'events.json').read_text())
    assert sha(manifest['source_csv']) == manifest['source_sha256'], 'GT changed; rebuild manifest first'
    rows = {(r['frame'], r['node_id']): r for r in manifest['rows']}
    ever_unknown = {r['node_id'] for r in manifest['rows'] if r['explicit_unknown']}
    comparisons = []
    for (frame, name), row in rows.items():
        if (frame+1, name) in rows and name not in ever_unknown and not row['is_trash']:
            comparisons.append({'kind': 'continuation', 'from_frame': frame, 'to_frame': frame+1, 'before_ids': [name], 'after_ids': [name]})
    for e in events['division_events']:
        if e['status'] == 'complete_manually_encoded_binary_division':
            comparisons.append({'kind': 'division', 'from_frame': e['from_frame'], 'to_frame': e['to_frame'], 'before_ids': [e['parent_id']], 'after_ids': e['daughter_ids']})
    requests = set()
    for c in comparisons:
        requests.add((c['from_frame'], tuple(sorted(c['before_ids']))))
        requests.add((c['to_frame'], tuple(sorted(c['after_ids']))))
    measurements = {}
    metadata = []
    started = time.time()
    for frame_info in manifest['raw_frames']:
        frame = frame_info['frame']
        assert sha(frame_info['path']) == frame_info['sha256'], frame_info['path']
        volume = tifffile.imread(frame_info['path'])
        maximum = np.iinfo(volume.dtype).max if np.issubdtype(volume.dtype, np.integer) else None
        with tifffile.TiffFile(frame_info['path']) as tif:
            description = tif.pages[0].description
            tags = {k: str(tif.pages[0].tags[k].value) for k in ['XResolution','YResolution','ResolutionUnit'] if k in tif.pages[0].tags}
        metadata.append({'frame': frame, 'dtype': str(volume.dtype), 'shape': list(volume.shape), 'observed_min': float(volume.min()), 'observed_max': float(volume.max()), 'dtype_saturation_voxels': int(np.count_nonzero(volume == maximum)) if maximum else None, 'description': description, 'resolution_tags': tags})
        for f, ids in sorted(requests):
            if f != frame:
                continue
            group = [rows[f, name] for name in ids]
            others = [r for (ff, name), r in rows.items() if ff == f and name not in ids]
            measurements[f, ids] = measure(volume, group, others)
        print('frame', frame, 'elapsed', round(time.time()-started, 1), flush=True)
    for c in comparisons:
        before = measurements[c['from_frame'], tuple(sorted(c['before_ids']))]
        after = measurements[c['to_frame'], tuple(sorted(c['after_ids']))]
        c.update(before=before, after=after, ratios={})
        for scale in before['scales']:
            c['ratios'][scale] = {}
            for field in ['raw_sum', 'background_corrected_sum', 'positive_excess_sum', 'voxels']:
                a, b = before['scales'][scale][field], after['scales'][scale][field]
                c['ratios'][scale][field] = b/a if a is not None and b is not None and a > 0 else None
    summary = {}
    for kind in ['continuation', 'division']:
        subset = [c for c in comparisons if c['kind'] == kind]
        summary[kind] = {s: {field: distribution([c['ratios'][s][field] for c in subset]) for field in subset[0]['ratios'][s]} for s in ['0.8','1.0','1.2']}
    output = {'protocol': 'GT localized fluorescence consistency; not physical cell mass or autonomous tracking accuracy', 'production_changed': False, 'input_gt_sha256': manifest['source_sha256'], 'script_sha256': sha(__file__), 'raw_sources': manifest['raw_frames'], 'metadata': metadata, 'scope': {'continuation': 'consecutive exact same manually encoded node ID, tracks ever Unknown excluded', 'division': 'explicit parent and two daughters; daughter union avoids duplicate overlap', 'units': 'raw recorded intensity units summed over raw voxels; no photon or mass calibration', 'background': 'local 1.25 to1.65 ellipsoid shell, excluding other GT ellipsoids; fixed across body scale sensitivity', 'scales': '0.8,1.0,1.2 linear radius factors are sensitivity checks, not optimized thresholds'}, 'summary': summary, 'comparisons': comparisons, 'elapsed_seconds': time.time()-started, 'python': sys.version}
    output['measurement_controls'] = verify_measurement_controls()
    (args.output/'results.json').write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
