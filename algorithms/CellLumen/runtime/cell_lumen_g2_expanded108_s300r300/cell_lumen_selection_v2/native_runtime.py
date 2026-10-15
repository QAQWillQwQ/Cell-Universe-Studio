"""Explicit v2 bridge: fresh image features, learned groups, brightness shapes."""
import os
import sys
sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError('Runtime requires assertions enabled')
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
    os.environ[key] = '1'
from pathlib import Path
import argparse
import json
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cell_lumen_neural_stage.audit import sha, dump, rows, guard


def execute(request, out):
    out = Path(out).resolve()
    assert request['schema'] == 'cell_lumen_native_request_v1'
    assert request['enabled'] in (True, 'true', '1') and int(request['response_schema']) == 2
    assert float(request['internal_z_scale']) == 7. and float(request['physical_z_scale']) == 4.
    assert sha(__file__) == request['runtime_sha256']
    manifest = Path(request['package_manifest_path'])
    assert sha(manifest) == request['package_manifest_sha256']
    package = json.loads(manifest.read_text())
    assert package['schema'] == 'cell_lumen_selection_package_v1' and package['production_eligible'] is False
    from cell_lumen_selection_v2.route import validate_route
    route = validate_route(request, package.get('allow_ambiguous_domain_probe', False),
                           package.get('domain_probe_policy', 'eligible_soft_winner_v1'))
    pinned_sources = []
    for name, digest in package['files'].items():
        source = (HERE.parent / name).resolve()
        assert source.is_relative_to(HERE.parent) and sha(source) == digest
        pinned_sources.append(source)
    components = {}
    for key in ('checkpoint', 'normalizer', 'endpoint_marker', 'ledger', 'shape_settings', 'training_domain'):
        path = Path(request[key + '_path']).resolve()
        digest = request[key + '_sha256']
        assert sha(path) == digest and package['components'][key] == digest
        components[key] = path
    bindings = package['domain_bindings']
    assert bindings['checkpoint_sha256'] == request['checkpoint_sha256']
    assert bindings['normalizer_sha256'] == request['normalizer_sha256']
    assert bindings['model_sha256'] == sha(HERE / 'model.py')
    marker = json.loads(components['endpoint_marker'].read_text())
    from cell_lumen_selection_v2.checkpoint_contract import validate_marker, validate_checkpoint
    validate_marker(marker, package, request['checkpoint_sha256'])
    raw = Path(request['raw']).resolve()
    baseline = Path(request['baseline']).resolve()
    assert baseline == out / 'baseline.csv'
    base = rows(baseline)
    assert len(base) == int(request['baseline_count']) and len(base) >= 2
    raw_hash, baseline_hash = sha(raw), sha(baseline)
    # Load numerical libraries before installing the per-run data read allowlist.
    import cv2
    import numpy as np
    import torch
    from cell_lumen_selection_v2.fresh_features import extract
    from cell_lumen_selection_v2.model import SelectionModel
    from cell_lumen_selection_v2.inference import infer_groups
    from cell_lumen_selection_v2.ellipsoids import fit_selected
    from cell_lumen_selection_v2.domain import check_frame
    from cell_lumen_selection_v2.publish import publish
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    opened, denied, probes = guard([raw, manifest, *pinned_sources, *components.values()], out)
    inputs, timing = extract(raw, baseline, components['ledger'], out, raw_hash, baseline_hash)
    entry = inputs['frames'][0]
    assert timing['raw_shape'] == [int(request[k]) for k in ('depth', 'height', 'width')]
    normalizer = json.loads(components['normalizer'].read_text())
    domain = json.loads(components['training_domain'].read_text())
    decision = check_frame(entry['frame_features'], inputs['feature_names']['frame'], domain, bindings, normalizer)
    dump(out / 'domain_decision.json', decision)
    if not decision['controller_allowed']:
        response = dict(schema=2, status='abstained', reason=decision['reason'], model_forward_calls=0)
        dump(out / 'response.json', response)
        return response
    saved = torch.load(components['checkpoint'], map_location='cpu', weights_only=True)
    validate_checkpoint(saved, package)
    model = SelectionModel(27, 19, 156)
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    selected, rejected, stats, scores = infer_groups(model, entry, normalizer, base)
    ok, slices = cv2.imreadmulti(str(raw), flags=cv2.IMREAD_UNCHANGED)
    assert ok
    settings = json.loads(components['shape_settings'].read_text())['settings']
    assert settings['z_scale'] == float(request['physical_z_scale'])
    fitted, audit = fit_selected(np.stack(slices), base, selected, settings)
    assert not denied and sha(raw) == raw_hash and sha(baseline) == baseline_hash
    for key, path in components.items():
        assert sha(path) == request[key + '_sha256']
    dump(out / 'shape_audit.json', audit)
    dump(out / 'worker_report.json', dict(status='completed', model_forward_calls=1,
         fresh_features=True, gt_reads=0, python_read_paths=sorted(set(opened)),
         unexpected_read_denials=denied, guard_test_denials=probes, timing=timing,
         groups=stats, checkpoint_sha256=request['checkpoint_sha256'],
         checkpoint_contract=package.get('checkpoint_contract', 'legacy_epoch_v1'),
         training_schedule=package.get('training_schedule')))
    return publish(out, selected, rejected, fitted, audit, len(base),
                   request['checkpoint_sha256'], 7., 4.)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    args = parser.parse_args()
    path = Path(args.request).resolve()
    execute(json.loads(path.read_text()), path.parent)


if __name__ == '__main__':
    main()
