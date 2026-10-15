"""A GT-free training-range preflight. It never runs or edits a segmentation."""
from pathlib import Path
import hashlib
import json
import numpy as np

from view_binding import validate_binding

SCHEMA = 'all_frame_features_float32_actual_views_range_v2'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _decision(status, reason, **details):
    allowed = status == 'inside_training_bounds'
    return dict(status=status, reason=reason, controller_allowed=allowed,
        controller_executed=False,
        required_action='continue_existing_dispatch_and_controller_checks' if allowed else 'preserve_complete_baseline',
        controller_disposition='not_run_by_this_preflight' if allowed else 'must_not_run',
        failure_semantics='fail_closed_for_controller; baseline path remains available',
        guarantee='Range inclusion is not evidence of reliable segmentation.', **details)


def normalize_frame(raw, mean, scale):
    """Exactly the existing common.normalize frame_features float32 arithmetic."""
    return ((np.asarray(raw, dtype=np.float32) - np.asarray(mean, dtype=np.float32)) /
            np.asarray(scale, dtype=np.float32)).astype(np.float32)


def validate_domain(domain, expected_bindings):
    assert domain['schema'] == SCHEMA, 'domain_schema_mismatch'
    assert domain['bindings'] == expected_bindings, 'domain_bindings_mismatch'
    names = domain['feature_names']; dim = len(names)
    assert dim == domain['dimensions'] == 19, 'frame_dimension_mismatch'
    assert len(set(names)) == dim and all(isinstance(x, str) and x.startswith('f_') for x in names), 'invalid_feature_names'
    assert domain['representation'] == 'normalized_float32_model_input', 'representation_mismatch'
    arrays = {}
    for key in ('minimum', 'maximum', 'raw_float32_minimum', 'raw_float32_maximum', 'mean_float32', 'scale_float32'):
        original = np.asarray(domain[key], dtype=np.float64)
        assert original.shape == (dim,) and np.isfinite(original).all(), 'invalid_domain_' + key
        value = original.astype(np.float32)
        assert np.isfinite(value).all() and np.array_equal(original, value.astype(np.float64)), 'domain_not_exact_float32_' + key
        arrays[key] = value
    assert np.all(arrays['scale_float32'] > 0), 'normalizer_scale_not_positive'
    assert np.all(arrays['minimum'] <= arrays['maximum']), 'inverted_bounds'
    assert np.all(arrays['raw_float32_minimum'] <= arrays['raw_float32_maximum']), 'inverted_raw_bounds'
    assert np.array_equal(normalize_frame(arrays['raw_float32_minimum'], arrays['mean_float32'], arrays['scale_float32']), arrays['minimum']), 'min_normalization_mismatch'
    assert np.array_equal(normalize_frame(arrays['raw_float32_maximum'], arrays['mean_float32'], arrays['scale_float32']), arrays['maximum']), 'max_normalization_mismatch'
    validate_binding(domain['bindings'])
    assert domain['training_frames'] == len(expected_bindings['train_keys']) == 71, 'logical_frames_mismatch'
    assert domain['training_views'] == len(expected_bindings['training_view_keys']) == 75, 'actual_views_mismatch'
    assert domain['normalizer_fit_frames'] == len(expected_bindings['normalizer_training_keys']) == 71, 'normalizer_frames_mismatch'
    return arrays


def compare_model_vector(values, feature_names, domain, expected_bindings):
    """Internal post-normalization contract, also exposes exact float32 boundary tests."""
    try:
        arrays = validate_domain(domain, expected_bindings)
        assert list(feature_names) == domain['feature_names'], 'feature_column_order_mismatch'
        vector = np.asarray(values)
        assert vector.dtype == np.float32 and vector.shape == (domain['dimensions'],), 'model_input_must_be_one_float32_vector'
        assert np.isfinite(vector).all(), 'nonfinite_model_input'
        low = vector < arrays['minimum']; high = vector > arrays['maximum']
        violations = [dict(index=int(i), feature=domain['feature_names'][i],
            value=float(vector[i]), minimum=float(arrays['minimum'][i]), maximum=float(arrays['maximum'][i]),
            direction='below_minimum' if low[i] else 'above_maximum') for i in np.flatnonzero(low | high)]
        if violations:
            return _decision('abstain_outside_training_bounds', 'one_or_more_of_all19_features_outside_inclusive_float32_bounds', violations=violations)
        return _decision('inside_training_bounds', 'all19_features_within_inclusive_float32_bounds', violations=[])
    except Exception as exc:
        return _decision('abstain_validation_error', str(exc), error_type=type(exc).__name__)


def check_frame(raw_features, feature_names, domain, expected_bindings):
    """Public pure function; callers must bind domain bytes via load_and_check."""
    try:
        arrays = validate_domain(domain, expected_bindings)
        assert list(feature_names) == domain['feature_names'], 'feature_column_order_mismatch'
        raw = np.asarray(raw_features, dtype=np.float64)
        assert raw.shape == (domain['dimensions'],) and np.isfinite(raw).all(), 'nonfinite_or_wrong_shape_raw_features'
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            vector = normalize_frame(raw, arrays['mean_float32'], arrays['scale_float32'])
        return compare_model_vector(vector, feature_names, domain, expected_bindings)
    except Exception as exc:
        return _decision('abstain_validation_error', str(exc), error_type=type(exc).__name__)


def load_and_check(domain_path, expected_domain_sha256, raw_features, feature_names, expected_bindings,
                   *, checkpoint_path, normalizer_path):
    """Hash-bound runtime entry. Invalid/missing artifacts never enable controller.

    The caller owns the complete baseline and must leave every row/sidecar unchanged
    whenever controller_allowed is false. This module has no baseline write API.
    """
    try:
        assert sha(domain_path) == expected_domain_sha256, 'domain_file_hash_mismatch'
        assert sha(checkpoint_path) == expected_bindings['checkpoint_sha256'], 'checkpoint_hash_mismatch'
        assert sha(normalizer_path) == expected_bindings['normalizer_sha256'], 'normalizer_hash_mismatch'
        domain = json.loads(Path(domain_path).read_text())
        return check_frame(raw_features, feature_names, domain, expected_bindings)
    except Exception as exc:
        return _decision('abstain_validation_error', str(exc), error_type=type(exc).__name__)
