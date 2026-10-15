"""Validate dispatch evidence before feature extraction; never authorize a model."""
import json
import math

LEGACY_POLICY = 'eligible_soft_winner_v1'
DEFAULT_RANGE_POLICY = 'ambiguous_default_range_v1'
POLICIES = (LEGACY_POLICY, DEFAULT_RANGE_POLICY)

def enabled(value):
    return value is True or isinstance(value, str) and value in ('true', '1')


def _strict_bool(value, field):
    if value is True or value == 'true':
        return True
    if value is False or value == 'false':
        return False
    raise ValueError('Invalid boolean evidence: ' + field)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON object key: ' + key)
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError('Nonfinite JSON number: ' + value)


def _evidence_json(request, field):
    value = request.get(field)
    if not isinstance(value, str):
        raise ValueError('Evidence must be serialized JSON: ' + field)
    return json.loads(value, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def _validate_default_range_probe(request, profile, package_allows_probe):
    if package_allows_probe is not True:
        raise ValueError('Package must explicitly allow the default range probe')
    for field, expected in (
        ('enabled', True), ('selection_fresh', True), ('domain_probe', True),
        ('selection_ambiguous', True), ('selector_enabled', True),
        ('selector_requires_pilot', False), ('selector_soft_fallback_enabled', True),
    ):
        if _strict_bool(request.get(field), field) is not expected:
            raise ValueError('Default range probe evidence mismatch: ' + field)
    schema = request.get('response_schema')
    if not ((type(schema) is int and schema == 2) or schema == '2'):
        raise ValueError('Default range probe requires schema 2')
    if request.get('default_profile') != profile:
        raise ValueError('Probe must use the configured default model profile')
    if _evidence_json(request, 'matching_profiles_json') != []:
        raise ValueError('Probe cannot override exact profile matches')
    configured = _evidence_json(request, 'configured_profile_names_json')
    if not isinstance(configured, list) or len(configured) < 2 or any(
        not isinstance(name, str) or not name for name in configured
    ) or len(set(configured)) != len(configured):
        raise ValueError('Configured profile evidence is not a unique name list')
    if profile not in configured:
        raise ValueError('Default model profile is absent from selector configuration')
    scores = _evidence_json(request, 'soft_profile_scores_json')
    if not isinstance(scores, dict) or set(scores) != set(configured):
        raise ValueError('Soft scores must cover the complete configured profile set')
    if any(type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value)
           for value in scores.values()):
        raise ValueError('Soft scores must be finite numbers between zero and one')
    maximum = max(scores.values())
    winners = [name for name, value in scores.items() if value == maximum]
    if len(winners) != 1 or request.get('soft_winning_profile') != winners[0]:
        raise ValueError('Soft winner must match the unique actual score maximum')


def validate_route(request, package_allows_probe=False, package_probe_policy=LEGACY_POLICY):
    policy = request.get('domain_probe_policy', LEGACY_POLICY)
    if policy not in POLICIES or package_probe_policy not in POLICIES:
        raise ValueError('Unknown domain probe policy')
    if request.get('schema') != 'cell_lumen_native_request_v1' or not enabled(request.get('enabled')):
        raise ValueError('Invalid or disabled native request')
    if int(request.get('response_schema', 0)) != 2 or not enabled(request.get('selection_fresh')):
        raise ValueError('Selection v2 requires fresh evidence')
    profile = request.get('eligible_profile')
    if profile != 'PAVAC_V3_DEFAULT' or request.get('active_profile') != profile:
        raise ValueError('Model profile mismatch')
    reason = request.get('selection_reason')
    ambiguous = enabled(request.get('selection_ambiguous'))
    probe = enabled(request.get('domain_probe'))
    if probe:
        if policy != package_probe_policy:
            raise ValueError('Request and package domain probe policies differ')
        if not package_allows_probe or not ambiguous or request.get('selected_profile') != '':
            raise ValueError('Domain probe was not explicitly authorized')
        if reason != 'soft_evidence_margin_ambiguous':
            raise ValueError('Probe requires soft-only ambiguous evidence')
        if policy == DEFAULT_RANGE_POLICY:
            _validate_default_range_probe(request, profile, package_allows_probe)
        elif request.get('soft_winning_profile') != profile:
            raise ValueError('Probe requires a unique eligible soft winner')
        return 'domain_probe'
    if ambiguous or request.get('selected_profile') != profile or reason not in ('unique_exact_evidence_match', 'unique_soft_evidence_match'):
        raise ValueError('Selected profile evidence mismatch')
    return 'selected_profile'
