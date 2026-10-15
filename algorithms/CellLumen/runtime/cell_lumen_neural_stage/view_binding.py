"""Explicit logical-frame, actual-view and normalizer-fit provenance.

Metadata only. No GT, path-following, model execution, or feature weighting.
Counts 71/75/19 describe this prepared training package, not biology.
"""
import numpy as np

HASH_FIELDS = ('checkpoint_sha256', 'normalizer_sha256',
    'training_input_manifest_sha256', 'normalizer_input_manifest_sha256',
    'model_source_sha256', 'checkpoint_protocol_sha256',
    'endpoint_marker_sha256', 'training_source_freeze_sha256')
KEY_FIELDS = ('train_keys', 'training_view_keys', 'normalizer_training_keys')
DIMENSIONS = {'node': 27, 'edge': 156, 'frame': 19}


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(x in '0123456789abcdef' for x in value)


def validate_binding(binding):
    assert set(binding) == set(HASH_FIELDS + KEY_FIELDS), 'unexpected_binding_fields'
    for key in HASH_FIELDS:
        assert valid_sha(binding[key]), 'unresolved_or_invalid_' + key
    for key, count in zip(KEY_FIELDS, (71, 75, 71)):
        values = binding[key]
        assert isinstance(values, list) and len(values) == count, 'key_count_' + key
        assert all(isinstance(v, str) and v for v in values) and len(set(values)) == count, 'duplicate_or_invalid_' + key
    assert binding['train_keys'] == binding['normalizer_training_keys'], 'logical_normalizer_keys_mismatch'
    assert set(binding['train_keys']).issubset(binding['training_view_keys']), 'logical_keys_absent_from_views'
    assert binding['normalizer_input_manifest_sha256'] != binding['training_input_manifest_sha256'], 'distinct_manifest_provenance_required'


def validate_normalizer(norm, binding):
    validate_binding(binding)
    assert norm['input_manifest_sha256'] == binding['normalizer_input_manifest_sha256'], 'normalizer_original_manifest_mismatch'
    assert norm['training_keys'] == binding['normalizer_training_keys'], 'normalizer_keys_mismatch'
    stats = norm['statistics']['frame_features']
    assert stats['observations'] == len(binding['normalizer_training_keys']), 'normalizer_fit_observations_mismatch'
    mean = np.asarray(stats['mean'], dtype=np.float32)
    scale = np.asarray(stats['scale'], dtype=np.float32)
    assert mean.shape == scale.shape == (19,), 'normalizer_frame_dimension_mismatch'
    assert np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all(), 'invalid_normalizer_moments'
    return mean, scale


def validate_checkpoint_design(design, protocol, norm, binding, feature_names):
    """Protocol bytes are separately hash pinned; embedded object must match."""
    validate_normalizer(norm, binding)
    assert design['checkpoint_protocol'] == protocol, 'embedded_protocol_mismatch'
    assert design['input_manifest_sha256'] == protocol['input_manifest_sha256'] == binding['training_input_manifest_sha256'], 'training_manifest_chain_mismatch'
    assert design['normalizer_sha256'] == protocol['normalizer_sha256'] == binding['normalizer_sha256'], 'normalizer_hash_chain_mismatch'
    assert design['model_sha256'] == protocol['source_hashes']['model.py'] == binding['model_source_sha256'], 'model_source_chain_mismatch'
    assert protocol['source_freeze_sha256'] == binding['training_source_freeze_sha256'], 'training_source_freeze_chain_mismatch'
    assert design['train_keys'] == protocol['training_keys'] == binding['train_keys'], 'logical_training_keys_mismatch'
    assert protocol['training_view_keys'] == binding['training_view_keys'], 'actual_view_keys_mismatch'
    assert design['dimensions'] == protocol['dimensions'] == DIMENSIONS, 'model_dimensions_mismatch'
    assert design['feature_names'] == feature_names, 'feature_names_mismatch'
    assert set(feature_names) == set(DIMENSIONS), 'feature_groups_mismatch'
    for key, count in DIMENSIONS.items():
        names = feature_names[key]
        assert len(names) == count and len(set(names)) == count, 'feature_dimension_' + key
    assert design['training_views'] == 75 and design['independent_frames'] == 71, 'design_counts_mismatch'


def validate_training_inputs(original, augmented, design, protocol, norm, binding):
    """All original rows unchanged; all ordered actual views participate once."""
    validate_checkpoint_design(design, protocol, norm, binding, augmented['feature_names'])
    assert augmented['source_input_manifest_sha256'] == binding['normalizer_input_manifest_sha256'], 'augmentation_source_chain_mismatch'
    assert original['feature_names'] == augmented['feature_names'], 'original_augmented_feature_order_mismatch'
    for manifest in (original, augmented):
        assert {key: manifest[key + '_dim'] for key in DIMENSIONS} == DIMENSIONS, 'manifest_dimensions_mismatch'
    original_keys = [row['key'] for row in original['frames']]
    view_keys = [row['key'] for row in augmented['frames']]
    assert original_keys == binding['train_keys'], 'original_manifest_logical_order_mismatch'
    assert view_keys == binding['training_view_keys'], 'augmented_manifest_view_order_mismatch'
    augmented_by_key = {row['key']: row for row in augmented['frames']}
    assert all(row == augmented_by_key[row['key']] for row in original['frames']), 'original_entry_changed_in_augmentation'
    raw = np.asarray([augmented_by_key[key]['frame_features'] for key in binding['training_view_keys']], dtype=np.float32)
    assert raw.shape == (75, 19) and np.isfinite(raw).all(), 'invalid_actual_view_feature_matrix'
    return raw
