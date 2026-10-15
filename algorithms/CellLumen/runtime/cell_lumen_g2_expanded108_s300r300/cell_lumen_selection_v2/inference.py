"""Selection model inference and deterministic grouping on image features."""
import numpy as np
import torch
from cell_lumen_neural_stage.common import load_inputs, normalize, read_csv
from .decode import decode


def infer_groups(model, entry, normalizer, baseline):
    data = normalize(load_inputs(entry), normalizer)
    with torch.no_grad():
        prediction = model(*(torch.from_numpy(data[k]) for k in
                             ('node_features', 'frame_features', 'edge_features', 'edge_endpoints')))
    scores = {key: value.detach().cpu().numpy() for key, value in prediction.items()}
    if not all(np.isfinite(value).all() for value in scores.values()):
        raise ValueError('Nonfinite network prediction')
    nodes = read_csv(entry['node_csv'])
    selected, rejected, stats = decode(nodes, scores['selection'], scores['affinity'],
                                       scores['ownership'], data['edge_endpoints'], baseline)
    return selected, rejected, stats, scores
