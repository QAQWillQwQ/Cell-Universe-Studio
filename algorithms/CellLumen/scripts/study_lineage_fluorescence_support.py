#!/usr/bin/env python3
"""Check fluorescence changes with exactly the same spatial support in both frames."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import tifffile
from study_lineage_fluorescence import ROOT, DEFAULT_EVIDENCE, DEFAULT_OUT, mask, sha, distribution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence', type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    manifest = json.loads((args.evidence/'gt_manifest.json').read_text())
    original = json.loads((args.output/'results.json').read_text())
    assert sha(manifest['source_csv']) == manifest['source_sha256']
    assert original['input_gt_sha256'] == manifest['source_sha256']
    rows = {(r['frame'],r['node_id']):r for r in manifest['rows']}
    frames = {r['frame']:r for r in manifest['raw_frames']}
    comparisons = sorted(original['comparisons'], key=lambda c:c['from_frame'])
    cache = {}
    records = []
    start = time.time()
    for c in comparisons:
        fs = [c['from_frame'],c['to_frame']]
        for f in fs:
            if f not in cache:
                assert sha(frames[f]['path']) == frames[f]['sha256']
                cache[f] = tifffile.imread(frames[f]['path'])
        cache = {f:v for f,v in cache.items() if f in fs}
        assert cache[fs[0]].shape == cache[fs[1]].shape
        ids = [c['before_ids'],c['after_ids']]
        group = [rows[f,name] for f,names in zip(fs,ids) for name in names]
        lo = np.floor(np.min([np.asarray(r['raw_xyz'])-1.65*np.sqrt(np.diag(r['raw_shape_tensor'])) for r in group],axis=0))-1
        hi = np.ceil(np.max([np.asarray(r['raw_xyz'])+1.65*np.sqrt(np.diag(r['raw_shape_tensor'])) for r in group],axis=0))+2
        lo = np.maximum(lo,0).astype(int);hi = np.minimum(hi,cache[fs[0]].shape[::-1]).astype(int)
        zz,yy,xx = np.mgrid[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]]
        xyz = np.column_stack([xx.ravel(),yy.ravel(),zz.ravel()]).astype(float)
        union = lambda factor: np.logical_or.reduce([mask(xyz,r,factor) for r in group])
        body = union(1.2)
        ring = union(1.65) & ~union(1.25)
        valid = np.ones(len(xyz),bool)
        for f,names in zip(fs,ids):
            for (ff,name),r in rows.items():
                if ff != f or name in names:continue
                ext=np.sqrt(np.diag(r['raw_shape_tensor']));center=np.asarray(r['raw_xyz'])
                if np.any(center+ext<lo) or np.any(center-ext>hi):continue
                valid &= ~mask(xyz,r)
        ring &= valid
        support = body & valid
        assert ring.any() and support.any(), 'Empty measurement support or background ring'
        vals = [cache[f][zz,yy,xx].ravel().astype(float) for f in fs]
        backgrounds = [float(np.median(v[ring])) for v in vals]
        raw = [float(v[support].sum()) for v in vals]
        signals = [float((v[support]-b).sum()) for v,b in zip(vals,backgrounds)]
        # Match radius factor, ROI, background samples, and neighbor exclusions.
        # Only change each frame's body support to the union across both frames.
        moving_supports = [np.logical_or.reduce([mask(xyz, rows[f, name], 1.2)
                           for name in names]) & valid for f, names in zip(fs, ids)]
        moving_signals = [float((v[s]-b).sum()) for v, s, b in zip(vals, moving_supports, backgrounds)]
        records.append({'kind':c['kind'],'from_frame':fs[0],'to_frame':fs[1],'before_ids':ids[0],'after_ids':ids[1],
                        'support_voxels':int(support.sum()),'ring_voxels':int(ring.sum()),'neighbor_removed_voxels':int((body&~valid).sum()),
                        'backgrounds':backgrounds,'raw_sums':raw,'corrected_sums':signals,
                        'moving_common_background_sums':moving_signals,
                        'moving_common_background_ratio':moving_signals[1]/moving_signals[0] if moving_signals[0]>0 else None,
                        'raw_ratio':raw[1]/raw[0] if raw[0]>0 else None,
                        'corrected_ratio':signals[1]/signals[0] if signals[0]>0 else None})
    summary={kind:{metric:distribution([r[metric] for r in records if r['kind']==kind]) for metric in ['raw_ratio','corrected_ratio','moving_common_background_ratio']} for kind in ['continuation','division']}
    result={'protocol':'GT localized fixed support fluorescence diagnostic, not calibrated mass; same union of before/after 1.2x shapes and same neighbor exclusions used in both raw frames',
            'limitations':['Union and neighbor positions are oracle GT for measuring this hypothesis, not inference input.',
                           'Raw sum can appear conserved simply due to background; report corrected sum.',
                           'No validated exposure, photon, fluorophore concentration or cell mass calibration.',
                           'Fixed support sensitivity does not identify whether remaining changes are biology, optics, noise or incomplete support.'],
            'paired_support_control':'moving_common_background uses the same 1.2 radius factor, fixed ring, backgrounds and neighbor exclusions; only body support varies by frame',
            'source_gt_sha256':manifest['source_sha256'],'script_sha256':sha(__file__),
            'helper_sha256':sha(Path(__file__).with_name('study_lineage_fluorescence.py')),
            'summary':summary,'records':records,'elapsed_seconds':time.time()-start}
    (args.output/'fixed_support.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
