"""Inclusive training feature ranges; inclusion is not an accuracy guarantee."""
import numpy as np


def check_frame(raw_features, names, domain, bindings, normalizer):
    try:
        if domain['schema'] != 'selection_training_range_v1' or domain['bindings'] != bindings:
            raise ValueError('Domain binding mismatch')
        if list(names) != domain['feature_names'] or len(set(names)) != len(names):
            raise ValueError('Feature order mismatch')
        views = domain['training_view_keys']
        frames = domain['training_frame_keys']
        if not views or not frames or len(set(views)) != len(views) or len(set(frames)) != len(frames):
            raise ValueError('Invalid training coverage metadata')
        if set(domain['view_frame_keys']) != set(frames) or len(domain['view_frame_keys']) != len(views):
            raise ValueError('View/frame coverage mismatch')
        stats = normalizer['statistics']['frame_features']
        mean = np.asarray(stats['mean'], np.float32)
        scale = np.asarray(stats['scale'], np.float32)
        arrays = [np.asarray(domain[k], np.float32) for k in ('minimum', 'maximum')]
        raw = np.asarray(raw_features, np.float32)
        if any(a.shape != (len(names),) or not np.isfinite(a).all() for a in [mean, scale, raw, *arrays]):
            raise ValueError('Invalid feature dimensions or values')
        if np.any(scale <= 0) or np.any(arrays[0] > arrays[1]):
            raise ValueError('Invalid normalization or bounds')
        if not np.array_equal(mean, np.asarray(domain['mean'], np.float32)) or not np.array_equal(scale, np.asarray(domain['scale'], np.float32)):
            raise ValueError('Normalizer differs from domain')
        value = ((raw - mean) / scale).astype(np.float32)
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite normalized features')
        outside = np.flatnonzero((value < arrays[0]) | (value > arrays[1]))
        return dict(controller_allowed=len(outside) == 0,
                    reason='inside_training_bounds' if not len(outside) else 'outside_training_bounds',
                    outside_features=[names[i] for i in outside],
                    guarantee='Range inclusion is not evidence of reliable segmentation.')
    except (KeyError, TypeError, ValueError) as exc:
        return dict(controller_allowed=False, reason='domain_validation_error', error=str(exc))
