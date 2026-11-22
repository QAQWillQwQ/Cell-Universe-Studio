"""Keep failed computations distinct from completed, inconclusive image tests."""

FATAL_STATUSES = frozenset(('resource_limit', 'fit_failed', 'invalid_input'))


def require_completed_scene_evidence(value, path='scene_review'):
    """Reject execution failures even when nested inside an unchanged decision.

    A completed comparison may remain ambiguous, flat or lack enough spatial
    blocks. Those are observed evidence limitations, not memory or fit failures.
    This function never converts either case into evidence for the retained body.
    """
    if isinstance(value, dict):
        if value.get('status') in FATAL_STATUSES:
            raise RuntimeError('Incomplete scene computation at ' + path + ': '
                               + value['status'] + '; ' + str(value.get('reason', '')))
        if value.get('status') == 'ruled_out':
            from hayes_tracking.scene_evidence import validate_dominance_rejection
            try:
                validate_dominance_rejection(value)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
                raise RuntimeError('Unverified dominance rejection at ' + path + ': ' + str(exc)) from exc
        if 'model_reports' in value and value.get('status') in ('selected', 'needs_review'):
            from hayes_tracking.scene_evidence import MODELS
            models = value['model_reports']
            if (not isinstance(models, list) or len(models) != len(MODELS)
                    or {(m.get('background'), m.get('template')) for m in models} != set(MODELS)
                    or any(m.get('status') != 'scored' for m in models)):
                raise RuntimeError('Incomplete six model comparison at ' + path)
        for key, item in value.items():
            require_completed_scene_evidence(item, path + '/' + str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            require_completed_scene_evidence(item, path + '/' + str(index))


def compact_scene_review(value):
    """Keep a small decision record; detailed fits remain in the hashed sidecar."""
    from copy import deepcopy
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == 'image_evidence':
                continue
            if key == 'positive_support' and isinstance(item, dict):
                result[key] = {'supported': item.get('supported')}
            else:
                result[key] = compact_scene_review(item)
        return result
    if isinstance(value, list):
        return [compact_scene_review(item) for item in value]
    return deepcopy(value)
