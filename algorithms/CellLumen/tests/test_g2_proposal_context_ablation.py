"""Verify immutable-feature score invariance, not rebuilt-graph accuracy."""
import ast
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime/cell_lumen_g2_expanded108_s300r300"
sys.path.insert(0, str(RUNTIME))
sys.path.insert(0, str(ROOT / "scripts"))
from cell_lumen_selection_v2.model import SelectionModel
import g2_proposal_context_ablation as ablation

NODE_HEADS = ("foreground", "residual", "quality", "selection")
PAIR_HEADS = ("affinity", "ownership")
ARCH = dict(node_dim=27, frame_dim=19, edge_dim=156, width=8, rounds=2)


def literal(path, name):
    for statement in ast.parse(path.read_text()).body:
        if isinstance(statement, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in statement.targets):
            return ast.literal_eval(statement.value)
    raise AssertionError("Missing feature schema " + name)


def chunks(model, data, node_size, edge_size):
    """Recompute independent endpoints per edge batch; retain no global embedding."""
    x, context, edge_x, edges = data
    scores = {key: [] for key in NODE_HEADS + PAIR_HEADS}
    for start in range(0, len(x), node_size):
        result = model(x[start:start + node_size], context, edge_x[:0], edges[:0])
        for key in NODE_HEADS:
            scores[key].append(result[key])
    for start in range(0, len(edges), edge_size):
        subedges = edges[start:start + edge_size]
        unique, inverse = torch.unique(subedges.flatten(), sorted=True, return_inverse=True)
        result = model(x[unique], context, edge_x[start:start + edge_size], inverse.reshape(-1, 2))
        for key in PAIR_HEADS:
            scores[key].append(result[key])
    return {key: torch.cat(parts) for key, parts in scores.items()}


class ProposalContextTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.model = ablation.ProposalContextAblation(**ARCH).double()
        generator = torch.Generator().manual_seed(931)
        self.data = (
            torch.randn(13, 27, dtype=torch.float64, generator=generator),
            torch.randn(19, dtype=torch.float64, generator=generator),
            torch.randn(19, 156, dtype=torch.float64, generator=generator),
            torch.tensor([[0, 1], [0, 2], [1, 2], [2, 3], [3, 4], [4, 5],
                          [5, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11],
                          [11, 12], [0, 12], [0, 6], [3, 9], [5, 10], [2, 8], [4, 11]]),
        )

    def assertScores(self, expected, actual, atol=1e-12):
        self.assertEqual(set(expected), set(actual))
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-11, atol=atol, msg=key)

    def appended(self, connected=False):
        x, context, edge_x, edges = self.data
        generator = torch.Generator().manual_seed(194)
        extra_edges = torch.tensor([[13, 14], [14, 15], [15, 16], [16, 17]])
        if connected:
            extra_edges = torch.tensor([[0, 13], [2, 14], [6, 15], [12, 17]])
        return (torch.cat([x, 15 * torch.randn(5, 27, dtype=x.dtype, generator=generator)]),
                context.clone(),
                torch.cat([edge_x, torch.randn(4, 156, dtype=x.dtype, generator=generator)]),
                torch.cat([edges, extra_edges]))

    def shared(self, scores):
        return {key: value[:13 if key in NODE_HEADS else 19] for key, value in scores.items()}

    def test_initialization_and_parameter_keys_match_frozen_model(self):
        torch.manual_seed(18)
        original = SelectionModel(**ARCH)
        original_rng = torch.get_rng_state()
        torch.manual_seed(18)
        modified = ablation.ProposalContextAblation(**ARCH)
        self.assertTrue(torch.equal(original_rng, torch.get_rng_state()))
        self.assertEqual(list(original.state_dict()), list(modified.state_dict()))
        for name, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, modified.state_dict()[name]), name)

    def test_mask_names_match_frozen_feature_schema(self):
        path = RUNTIME / "cell_lumen_neural_stage"
        names = {
            "node_features": literal(path / "candidate_features.py", "FEATURES") +
                             literal(path / "build_inputs.py", "EXTRA_NODE_NAMES"),
            "frame_features": literal(path / "candidate_features.py", "FRAME_FEATURES"),
            "edge_features": literal(path / "build_inputs.py", "EDGE_NAMES"),
        }
        for key, indices in ablation.FEATURE_MASK_INDICES.items():
            self.assertEqual(tuple(names[key][i] for i in indices), ablation.FEATURE_MASK_NAMES[key])

    def test_appended_unrelated_and_connected_nodes_do_not_change_shared_scores(self):
        expected = self.model(*self.data)
        for connected in (False, True):
            self.assertScores(expected, self.shared(self.model(*self.appended(connected))))

    def test_standard_gnn_is_sensitive_to_unrelated_nodes_positive_control(self):
        baseline = SelectionModel(**ARCH).double()
        baseline.load_state_dict(self.model.state_dict(), strict=True)
        old = baseline(*self.data)
        new = self.shared(baseline(*self.appended()))
        self.assertGreater(float((old["selection"] - new["selection"]).detach().abs().max()), 1e-5)

    def test_masked_features_cannot_change_scores_or_receive_input_gradients(self):
        expected = self.model(*self.data)
        changed = [x.clone() for x in self.data]
        for index, name in enumerate(("node_features", "frame_features", "edge_features")):
            changed[index][..., ablation.FEATURE_MASK_INDICES[name]] += 10000
        self.assertScores(expected, self.model(*changed))
        differentiable = [x.clone().requires_grad_(True) for x in self.data[:3]]
        scores = self.model(*differentiable, self.data[3])
        sum(value.square().sum() for value in scores.values()).backward()
        for values, name in zip(differentiable, ("node_features", "frame_features", "edge_features")):
            self.assertTrue(torch.equal(values.grad[..., ablation.FEATURE_MASK_INDICES[name]],
                                        torch.zeros_like(values.grad[..., ablation.FEATURE_MASK_INDICES[name]])))
            self.assertGreater(float(values.grad.abs().max()), 0)

    def test_node_edge_permutation_and_endpoint_swap_preserve_scores(self):
        x, context, edge_x, edges = self.data
        permutation = torch.tensor([10, 2, 0, 12, 6, 4, 3, 8, 1, 11, 9, 7, 5])
        inverse = torch.argsort(permutation)
        ep = torch.arange(len(edges) - 1, -1, -1)
        expected = self.model(*self.data)
        result = self.model(x[permutation], context, edge_x[ep], inverse[edges[ep]].flip(1))
        restored = {key: value[inverse if key in NODE_HEADS else torch.argsort(ep)]
                    for key, value in result.items()}
        self.assertScores(expected, restored)

    def test_chunked_scores_and_gradients_match_full_forward(self):
        ablation.freeze_unused_parameters(self.model)
        full = self.model(*self.data)
        loss = sum(full[key].square().mean() for key in ("selection",) + PAIR_HEADS)
        loss.backward()
        reference = {name: None if p.grad is None else p.grad.clone()
                     for name, p in self.model.named_parameters()}
        for sizes in ((1, 1), (4, 7), (99, 99)):
            model = deepcopy(self.model)
            model.zero_grad(set_to_none=True)
            result = chunks(model, self.data, *sizes)
            self.assertScores(full, result)
            sum(result[key].square().mean() for key in ("selection",) + PAIR_HEADS).backward()
            for name, parameter in model.named_parameters():
                if reference[name] is None:
                    self.assertIsNone(parameter.grad, name)
                else:
                    torch.testing.assert_close(parameter.grad, reference[name], rtol=1e-10, atol=1e-12, msg=name)

    def test_shared_loss_gradients_do_not_depend_on_appended_nodes(self):
        reference = None
        for data in (self.data, self.appended(connected=True)):
            self.model.zero_grad(set_to_none=True)
            values = [t.clone().requires_grad_(True) for t in data[:3]]
            shared = self.shared(self.model(*values, data[3]))
            sum(shared[key].square().mean() for key in ("selection",) + PAIR_HEADS).backward()
            parameter_grads = {name: None if p.grad is None else p.grad.clone()
                               for name, p in self.model.named_parameters()}
            input_grads = [values[0].grad[:13].clone(), values[1].grad.clone(), values[2].grad[:19].clone()]
            if reference is None:
                reference = parameter_grads, input_grads
            else:
                for name, gradient in parameter_grads.items():
                    if reference[0][name] is None:
                        self.assertIsNone(gradient, name)
                    else:
                        torch.testing.assert_close(gradient, reference[0][name], rtol=1e-10, atol=1e-12, msg=name)
                for actual, expected in zip(input_grads, reference[1]):
                    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
                self.assertEqual(int(torch.count_nonzero(values[0].grad[13:])), 0)
                self.assertEqual(int(torch.count_nonzero(values[2].grad[19:])), 0)

    def test_immediate_chunk_backward_matches_one_full_frame_gradient(self):
        ablation.freeze_unused_parameters(self.model)
        scores = self.model(*self.data)
        sum(scores[key].square().mean() for key in ("selection",) + PAIR_HEADS).backward()
        expected = {name: None if p.grad is None else p.grad.clone()
                    for name, p in self.model.named_parameters()}
        model = deepcopy(self.model)
        model.zero_grad(set_to_none=True)
        x, context, edge_x, edges = self.data
        for start in range(0, len(x), 3):
            result = model(x[start:start + 3], context, edge_x[:0], edges[:0])
            (result["selection"].square().sum() / len(x)).backward()
        for start in range(0, len(edges), 4):
            unique, inverse = torch.unique(edges[start:start + 4].flatten(), sorted=True, return_inverse=True)
            result = model(x[unique], context, edge_x[start:start + 4], inverse.reshape(-1, 2))
            (sum(result[key].square().sum() for key in PAIR_HEADS) / len(edges)).backward()
        for name, parameter in model.named_parameters():
            if expected[name] is None:
                self.assertIsNone(parameter.grad, name)
            else:
                torch.testing.assert_close(parameter.grad, expected[name], rtol=1e-10, atol=1e-12, msg=name)

    def test_float32_chunk_and_append_scores(self):
        model = self.model.float()
        data = tuple(t.float() if t.is_floating_point() else t for t in self.data)
        appended = tuple(t.float() if t.is_floating_point() else t for t in self.appended())
        expected = model(*data)
        for result in (chunks(model, data, 3, 4), self.shared(model(*appended))):
            for key in expected:
                torch.testing.assert_close(result[key], expected[key], rtol=1e-5, atol=1e-6, msg=key)

    def test_checkpoint_reload_and_metadata_rejection(self):
        expected = self.model(*self.data)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(dict(state_dict=self.model.state_dict(), variant=ablation.variant_metadata()), path)
            checkpoint = torch.load(path, weights_only=True)
        ablation.validate_variant_metadata(checkpoint["variant"])
        restored = ablation.ProposalContextAblation(**ARCH).double()
        restored.load_state_dict(checkpoint["state_dict"], strict=True)
        self.assertScores(expected, restored(*self.data))
        checkpoint["variant"]["mask_indices"]["node_features"].pop()
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            ablation.validate_variant_metadata(checkpoint["variant"])
        ablation.validate_variant_metadata(ablation.variant_metadata())

    def test_unused_parameters_frozen_and_no_persistent_buffers(self):
        frozen = ablation.freeze_unused_parameters(self.model)
        self.assertTrue(frozen)
        for name, parameter in self.model.named_parameters():
            self.assertEqual(parameter.requires_grad, not name.startswith(ablation.UNUSED_PARAMETER_PREFIXES), name)
        self.assertFalse(list(self.model.named_buffers()))
        with self.assertRaisesRegex(ValueError, "feature dimensions"):
            ablation.ProposalContextAblation(26, 19, 156)


if __name__ == "__main__":
    unittest.main()
