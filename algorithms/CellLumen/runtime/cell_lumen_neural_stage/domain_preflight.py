"""All75 actual-view range, with unchanged original71 normalization provenance."""
from pathlib import Path
import json
import numpy as np
from training_domain import load_and_check, sha, _decision
from view_binding import validate_binding, validate_normalizer


def preflight(pins, raw_features, feature_names, model_source):
    """Runtime never opens training manifests/GT; only frozen metadata and pins."""
    try:
        binding_file = pins['domain_bindings']
        assert sha(binding_file['path']) == binding_file['sha256'], 'domain_binding_file_hash_mismatch'
        binding = json.loads(Path(binding_file['path']).read_text())
        validate_binding(binding)
        for key in ('checkpoint', 'normalizer', 'checkpoint_protocol', 'endpoint_marker', 'training_source_freeze'):
            assert pins[key]['sha256'] == binding[key + '_sha256'], 'configured_binding_mismatch:' + key
            assert sha(pins[key]['path']) == pins[key]['sha256'], 'component_hash_mismatch:' + key
        assert sha(model_source) == binding['model_source_sha256'], 'runtime_model_source_binding_mismatch'
        norm = json.loads(Path(pins['normalizer']['path']).read_text())
        mean, scale = validate_normalizer(norm, binding)
        protocol = json.loads(Path(pins['checkpoint_protocol']['path']).read_text())
        marker = json.loads(Path(pins['endpoint_marker']['path']).read_text())
        assert marker['checkpoint_sha256'] == binding['checkpoint_sha256'], 'endpoint_checkpoint_mismatch'
        assert marker['epoch'] == protocol['epochs'], 'endpoint_protocol_epoch_mismatch'
        assert protocol['source_freeze_sha256'] == binding['training_source_freeze_sha256'], 'protocol_source_freeze_mismatch'
        assert protocol['input_manifest_sha256'] == binding['training_input_manifest_sha256'], 'protocol_training_manifest_mismatch'
        assert protocol['normalizer_sha256'] == binding['normalizer_sha256'], 'protocol_normalizer_mismatch'
        assert protocol['training_keys'] == binding['train_keys'], 'protocol_logical_keys_mismatch'
        assert protocol['training_view_keys'] == binding['training_view_keys'], 'protocol_actual_views_mismatch'
        assert protocol['source_hashes']['model.py'] == binding['model_source_sha256'], 'protocol_model_source_mismatch'
        decision = load_and_check(pins['training_domain']['path'], pins['training_domain']['sha256'],
            raw_features, feature_names, binding,
            checkpoint_path=pins['checkpoint']['path'], normalizer_path=pins['normalizer']['path'])
        if decision['controller_allowed']:
            domain = json.loads(Path(pins['training_domain']['path']).read_text())
            assert np.array_equal(mean, np.asarray(domain['mean_float32'], dtype=np.float32)), 'actual_frame_mean_mismatch'
            assert np.array_equal(scale, np.asarray(domain['scale_float32'], dtype=np.float32)), 'actual_frame_scale_mismatch'
        return decision
    except Exception as exc:
        return _decision('abstain_validation_error', str(exc), error_type=type(exc).__name__)
