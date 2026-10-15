"""Versioned checkpoint metadata validation; leaves learned weights unchanged."""
import hashlib
import json

def canonical_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()

def validate_marker(marker, package, checkpoint_sha256):
    assert marker['checkpoint_sha256'] == checkpoint_sha256
    if package.get('checkpoint_contract', 'legacy_epoch_v1') == 'legacy_epoch_v1':
        assert marker['epoch'] == package['epoch']
        return
    assert package['checkpoint_contract'] == 'selection_then_relation_additional_v1'
    assert marker['checkpoint_contract'] == package['checkpoint_contract']
    assert type(marker['epoch']) is int and marker['epoch'] == 300
    assert marker['epoch_meaning'] == package['epoch_meaning'] == 'last_relation_stage_additional_epochs'
    assert marker['training_schedule'] == package['training_schedule']
    assert marker['protocol_sha256'] == package['checkpoint_protocol_sha256']
    assert marker['parent_checkpoint_sha256'] == package['parent_checkpoint_sha256']

def validate_checkpoint(saved, package):
    if package.get('checkpoint_contract', 'legacy_epoch_v1') == 'legacy_epoch_v1':
        assert saved['epoch'] == package['epoch']
        return
    assert package['checkpoint_contract'] == 'selection_then_relation_additional_v1'
    assert type(package['epoch']) is int and package['epoch'] == 300
    assert package['epoch_meaning'] == 'last_relation_stage_additional_epochs'
    protocol = saved['experiment_protocol']
    parent = saved['parent_experiment_protocol']
    schedule = package['training_schedule']
    assert 'epoch' not in saved
    assert type(saved['additional_relation_epochs']) is int and saved['additional_relation_epochs'] == 300
    assert type(protocol['additional_relation_epochs']) is int and protocol['additional_relation_epochs'] == 300
    assert protocol['experiment'] == 'expanded_relation_head_finetune'
    assert protocol['scope'] == 'all108_in_sample'
    assert protocol['parent_checkpoint_sha256'] == package['parent_checkpoint_sha256']
    assert canonical_digest(protocol) == package['checkpoint_protocol_sha256']
    assert canonical_digest(parent) == package['parent_protocol_sha256']
    assert canonical_digest(saved['parent_design']) == package['parent_design_sha256']
    assert type(parent['additional_selection_epochs']) is int and parent['additional_selection_epochs'] == 300
    assert parent['scope'] == 'all108'
    assert parent['experiment'] == 'expanded_selection_head_finetune'
    assert schedule == [
        {'stage': 'selection_head', 'additional_epochs': 300},
        {'stage': 'relation_heads', 'additional_epochs': 300}]
    assert protocol['normalizer_sha256'] == package['components']['normalizer']
