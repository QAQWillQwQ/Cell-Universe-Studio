"""Research ablation of proposal-pool context, never a stable G2 replacement.

Import only after the desired frozen runtime is on sys.path. The superclass
initializes every module in its original order, so the parameter keys and seeded
initial values match SelectionModel. A checkpoint must bind this forward variant
and its metadata: state_dict alone cannot distinguish the two computations.

Shared scores are independent of added proposals only when their input feature
rows and baseline-derived frame context stay fixed. Rebuilding image graphs can
change descriptors, normalization, edge membership and the decoded grouping.
"""
from copy import deepcopy

import torch

from cell_lumen_selection_v2.model import SelectionModel


VARIANT = "proposal_context_ablation_v1"
FEATURE_MASK_INDICES = {
    "node_features": (10, 20, 21, 22, 23),
    "frame_features": (1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18),
    "edge_features": (10, 11),
}
FEATURE_MASK_NAMES = {
    "node_features": (
        "f_log_noise_over_frame_noise",
        "f_log1p_nearest_candidate_distance_over_radius",
        "f_log1p_neighbor_median_distance_over_radius",
        "f_neighbor_distance_cv",
        "f_original_fraction_in_neighbors",
    ),
    "frame_features": (
        "f_log1p_candidate_count",
        "f_log_noise_q25_over_median",
        "f_log_noise_q75_over_median",
        "f_core_snr_q25_asinh",
        "f_core_snr_median_asinh",
        "f_core_snr_q75_asinh",
        "f_core_snr_q90_asinh",
        "f_log_sigma_q25_over_frame_radius",
        "f_log_sigma_median_over_frame_radius",
        "f_log_sigma_q75_over_frame_radius",
        "f_log1p_mean_persistent_scales",
        "f_mean_support_boundary",
    ),
    "edge_features": ("f_mutual_candidate_neighbor", "f_distance_over_local_spacing"),
}
VARIANT_METADATA = {
    "variant": VARIANT,
    "schema": "g2_model_variant_v1",
    "feature_dimensions": {"node_features": 27, "frame_features": 19, "edge_features": 156},
    "mask_indices": {key: list(value) for key, value in FEATURE_MASK_INDICES.items()},
    "mask_names": {key: list(value) for key, value in FEATURE_MASK_NAMES.items()},
    "mask_stage": "after checkpoint-bound normalization",
    "masked_value": 0.0,
    "message_updates": "skipped; original modules retained",
    "global_node_pooling": "mean and maximum replaced by zero vectors",
    "frame_context": "original detector fields 0 and 2 through 7 retained",
    "initialization": "unchanged superclass initialization and parameter keys",
    "invariance_scope": "shared immutable normalized feature rows and baseline frame context",
    "rebuilt_graph_invariance": False,
    "stable_deployment": False,
}
UNUSED_PARAMETER_PREFIXES = (
    "messages.", "updates.", "foreground.", "residual.", "quality.",
)


def variant_metadata():
    """Return an independent, JSON-safe checkpoint binding."""
    return deepcopy(VARIANT_METADATA)


def validate_variant_metadata(value):
    """Reject checkpoints whose masks or forward interpretation differ."""
    if value != VARIANT_METADATA:
        raise ValueError("Proposal context ablation metadata mismatch")


def freeze_unused_parameters(model):
    """Freeze unused research-training modules; do not unfreeze other parameters."""
    names = []
    for name, parameter in model.named_parameters():
        if name.startswith(UNUSED_PARAMETER_PREFIXES):
            parameter.requires_grad_(False)
            names.append(name)
    return names


def _masked(values, name):
    result = values.clone()
    result[..., FEATURE_MASK_INDICES[name]] = 0.0
    return result


class ProposalContextAblation(SelectionModel):
    """Independent node and pair scores using the original module layout."""

    def __init__(self, node_dim, frame_dim, edge_dim, width=32, rounds=2):
        if (node_dim, frame_dim, edge_dim) != (27, 19, 156):
            raise ValueError("Proposal context ablation requires G2 feature dimensions 27, 19, 156")
        super().__init__(node_dim, frame_dim, edge_dim, width=width, rounds=rounds)

    def forward(self, x, context, edge_x, edges):
        if x.ndim != 2 or x.shape[1] != 27 or context.shape != (19,):
            raise ValueError("Invalid normalized node or frame feature shape")
        if edge_x.ndim != 2 or edge_x.shape[1] != 156 or edges.shape != (len(edge_x), 2):
            raise ValueError("Invalid normalized edge features or endpoints")
        x = _masked(x, "node_features")
        context = _masked(context, "frame_features")
        edge_x = _masked(edge_x, "edge_features")
        z = self.node(x)
        e = self.edge(edge_x)
        a, b = edges[:, 0], edges[:, 1]
        # No message passing or statistics over the computational proposal pool.
        c = self.context(torch.cat([z.new_zeros(2 * self.width), context]))
        nodes = torch.cat([z, c.expand(len(z), -1), x], 1)
        pairs = torch.cat([(z[a] + z[b]) / 2, torch.abs(z[a] - z[b]),
                           e, c.expand(len(e), -1)], 1)
        return {
            "foreground": self.foreground(nodes).flatten(),
            "residual": self.residual(nodes).flatten(),
            "quality": self.quality(nodes).flatten(),
            "affinity": self.affinity(pairs).flatten(),
            "ownership": self.ownership(pairs).flatten(),
            "selection": self.selection(nodes).flatten(),
        }
