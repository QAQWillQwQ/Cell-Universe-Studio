"""Build an experimental package from explicitly pinned, GT-free input metadata.

No training, image reads or model forward. The normalizer remains byte-identical.
The output must be new. Runtime source defaults to the checked-in stage runtime.
"""
import os
import sys
sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError('Assertions are required')
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import numpy as np

RUNTIME = Path(__file__).resolve().parents[1] / 'runtime/cell_lumen_neural_stage'
sys.path.insert(0, str(RUNTIME))
from view_binding import validate_training_inputs, validate_normalizer, valid_sha
from training_domain import SCHEMA, normalize_frame, validate_domain, check_frame


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def validate_request(request):
    assert request['schema'] == 'experimental_actual_views_package_request_v1'
    assert request['deployment_use'] == 'experimental_stage', 'stage_use_required'
    assert request['production_eligible'] is False, 'production_acceptance_not_established'
    authorization = request['authorization']
    assert authorization['kind'] == 'user_requested_stage_visualization', 'stage_authorization_required'
    assert isinstance(authorization['reference'], str) and authorization['reference'].strip()
    required = {'checkpoint', 'normalizer', 'original_inputs', 'augmented_inputs',
                'checkpoint_protocol', 'endpoint_marker', 'training_source_freeze'}
    assert set(request['artifacts']) == required, 'request_artifact_set_mismatch'
    for name, pin in request['artifacts'].items():
        assert valid_sha(pin['sha256']), 'unresolved_artifact_sha:' + name
        assert Path(pin['path']).is_absolute(), 'absolute_artifact_path_required:' + name
    assert request['expected_counts'] == {'logical_frames': 71, 'actual_views': 75,
                                          'normalizer_fit_frames': 71, 'frame_features': 19}
    assert Path(request['output_directory']).is_absolute()


def construct_domain(original, augmented, design, protocol, norm, binding):
    raw = validate_training_inputs(original, augmented, design, protocol, norm, binding)
    mean, scale = validate_normalizer(norm, binding)
    observed = normalize_frame(raw, mean, scale)
    assert observed.shape == (75, 19) and np.isfinite(observed).all()
    # Loss weights balance gradients. They never scale the observed feature vectors.
    domain = dict(schema=SCHEMA, bindings=binding, feature_names=augmented['feature_names']['frame'],
        dimensions=19, representation='normalized_float32_model_input',
        training_frames=71, training_views=75, normalizer_fit_frames=71,
        minimum=observed.min(axis=0).tolist(), maximum=observed.max(axis=0).tolist(),
        raw_float32_minimum=raw.min(axis=0).tolist(), raw_float32_maximum=raw.max(axis=0).tolist(),
        mean_float32=mean.tolist(), scale_float32=scale.tolist(),
        semantics='All actual observed views; no loss weighting, averaging, clipping, tolerance or test-only inputs.',
        limitation='An axis-aligned training support box is not an accuracy or recall guarantee.')
    validate_domain(domain, binding)
    assert all(check_frame(row, domain['feature_names'], domain, binding)['controller_allowed'] for row in raw)
    return domain


def assemble(request):
    validate_request(request)
    out = Path(request['output_directory']).resolve()
    assert not out.exists(), 'output_exists_refusing_overwrite'
    artifacts = request['artifacts']
    import torch
    from torch.utils.serialization import config as serialization_config  # preload before read guard
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sources = sorted(p for p in RUNTIME.iterdir() if not p.name.startswith('._') and
                     (p.suffix == '.py' or p.name == 'shape_settings.json'))
    allowed = {Path(pin['path']).resolve() for pin in artifacts.values()}
    allowed.update(p.resolve() for p in sources)
    reads, denied = [], []

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1]
        writing = isinstance(mode, str) and any(c in mode for c in 'wax+')
        if writing:
            if not path.is_relative_to(out):
                denied.append(str(path))
                raise PermissionError('package_write_outside_output:' + str(path))
            return
        if path not in allowed and not path.is_relative_to(out):
            denied.append(str(path))
            raise PermissionError('package_read_not_allowlisted:' + str(path))
        reads.append(str(path))

    sys.addaudithook(audit)
    for name, pin in artifacts.items():
        assert sha(pin['path']) == pin['sha256'], 'artifact_hash_mismatch:' + name
    data = lambda name: json.loads(Path(artifacts[name]['path']).read_text())
    original, augmented, norm, protocol, marker = [data(key) for key in
        ('original_inputs', 'augmented_inputs', 'normalizer', 'checkpoint_protocol', 'endpoint_marker')]
    saved = torch.load(artifacts['checkpoint']['path'], map_location='cpu', weights_only=True)
    assert saved['epoch'] == marker['epoch'] == protocol['epochs'], 'endpoint_epoch_mismatch'
    assert marker['checkpoint_sha256'] == artifacts['checkpoint']['sha256'], 'endpoint_checkpoint_mismatch'
    binding = dict(checkpoint_sha256=artifacts['checkpoint']['sha256'],
        normalizer_sha256=artifacts['normalizer']['sha256'],
        training_input_manifest_sha256=artifacts['augmented_inputs']['sha256'],
        normalizer_input_manifest_sha256=artifacts['original_inputs']['sha256'],
        model_source_sha256=sha(RUNTIME/'model.py'),
        checkpoint_protocol_sha256=artifacts['checkpoint_protocol']['sha256'],
        endpoint_marker_sha256=artifacts['endpoint_marker']['sha256'],
        training_source_freeze_sha256=artifacts['training_source_freeze']['sha256'],
        train_keys=protocol['training_keys'], training_view_keys=protocol['training_view_keys'],
        normalizer_training_keys=norm['training_keys'])
    domain = construct_domain(original, augmented, saved['design'], protocol, norm, binding)
    out.mkdir(parents=True)
    for source in sources:
        shutil.copyfile(source, out/source.name)
    for name, destination in [('checkpoint', 'epoch_060.pt'), ('normalizer', 'normalizer.json'),
        ('checkpoint_protocol', 'checkpoint_protocol.json'), ('endpoint_marker', 'endpoint_060.json'),
        ('training_source_freeze', 'training_source_freeze.json')]:
        shutil.copyfile(artifacts[name]['path'], out/destination)
    dump(out/'training_domain.json', domain)
    dump(out/'training_domain_bindings.json', binding)
    files = {p.name: sha(p) for p in sorted(out.iterdir()) if not p.name.startswith('._')}
    dump(out/'package_manifest.json', dict(schema='native_neural_package_actual_views_v3', files=files,
        deployment_use='experimental_stage', production_eligible=False,
        model_binding='Fixed negative-group residual head epoch60 after base300; unchanged original71 normalizer; actual75 feature support.',
        training_support='All19 normalized float32 inclusive bounds; no independent generalization claim.',
        authorization=request['authorization']))
    for name, pin in artifacts.items():
        assert sha(pin['path']) == pin['sha256'], 'artifact_changed_during_build:' + name
    assert not denied
    dump(out/'assembly_report.json', dict(status='experimental_stage_assembled', epoch=saved['epoch'],
        bindings=binding, normalizer_byte_identical=sha(out/'normalizer.json')==artifacts['normalizer']['sha256'],
        domain_sha256=sha(out/'training_domain.json'), package_sha256=sha(out/'package_manifest.json'),
        logical_frames=71, training_views=75, normalizer_fit_frames=71, feature_count=19,
        training_vectors_inside_bounds=75, model_forward_calls=0, GT_reads=0, target_manifest_reads=0,
        native_OS_reads_instrumented=False, python_read_paths=sorted(set(reads)), unexpected_denials=denied,
        raw_regression_required=True, production_eligible=False))
    print(str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    args = parser.parse_args()
    assemble(json.loads(Path(args.request).read_text()))
