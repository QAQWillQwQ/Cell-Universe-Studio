"""Validate dispatch evidence before feature extraction; never authorize a model."""

def enabled(value):
    return value is True or isinstance(value, str) and value in ('true', '1')


def validate_route(request, package_allows_probe=False):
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
        if not package_allows_probe or not ambiguous or request.get('selected_profile') != '':
            raise ValueError('Domain probe was not explicitly authorized')
        if reason != 'soft_evidence_margin_ambiguous' or request.get('soft_winning_profile') != profile:
            raise ValueError('Probe requires a unique eligible soft winner')
        return 'domain_probe'
    if ambiguous or request.get('selected_profile') != profile or reason not in ('unique_exact_evidence_match', 'unique_soft_evidence_match'):
        raise ValueError('Selected profile evidence mismatch')
    return 'selected_profile'
