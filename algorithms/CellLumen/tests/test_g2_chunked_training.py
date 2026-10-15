"""Compare streamed full-frame BCE and AdamW with the existing objective."""
from copy import deepcopy
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime/cell_lumen_g2_expanded108_s300r300"))
sys.path.insert(0, str(ROOT / "scripts"))
from cell_lumen_selection_v2.model import SelectionModel
from g2_proposal_context_ablation import ProposalContextAblation, freeze_unused_parameters
from g2_chunked_training import chunked_bce_backward
from train_g2_recall_model import objective

ARCH = dict(node_dim=27, frame_dim=19, edge_dim=156, width=8, rounds=2)


def fixture(dtype=torch.float64, owners=None, empty_edges=False, one_head=False):
    generator = torch.Generator().manual_seed(8623)
    owner = torch.tensor(owners if owners is not None else [1, 1, 1, 1, 2, 2, 3, 0, 0, 0, -1, -1, 6])
    endpoints = torch.tensor(list(itertools.combinations(range(len(owner)), 2)), dtype=torch.long).reshape(-1, 2)
    if empty_edges:
        endpoints = endpoints[:0]
    nodes = torch.randn(len(owner), 27, generator=generator, dtype=dtype)
    frame = torch.randn(19, generator=generator, dtype=dtype)
    features = torch.randn(len(endpoints), 156, generator=generator, dtype=dtype)
    labels = torch.full((len(endpoints), 2), -1, dtype=torch.long)
    weights = torch.zeros((len(endpoints), 2), dtype=torch.float32)
    a, b = owner[endpoints[:, 0]], owner[endpoints[:, 1]]
    known = (a > 0) & (b > 0)
    labels[known] = (a[known] == b[known]).to(torch.long)[:, None]
    if one_head:
        labels[:, 1] = -1
    for column in range(2):
        classes = []
        for label in (0, 1):
            pairs = {}
            for i in torch.where(labels[:, column] == label)[0].tolist():
                pair = tuple(sorted((int(a[i]), int(b[i]))))
                pairs.setdefault(pair, []).append(i)
            classes.append(list(pairs.values()))
        present = sum(bool(groups) for groups in classes)
        for groups in classes:
            for indices in groups:
                weights[indices, column] = 1. / (present * len(groups) * len(indices))
    # Includes empty bags, as real supervision does for GT without candidates.
    bags = [torch.where(owner == identity)[0] for identity in range(1, max(1, int(owner.max())) + 2)]
    target = dict(bags=bags, background=torch.where(owner == 0)[0], owner=owner.numpy(),
                  relation_labels=labels, relation_weights=[weights[:, i] for i in range(2)])
    return nodes, frame, features, endpoints, owner, labels, weights, target


def stream(features, endpoints, size, visits=None, numpy=False):
    for start in range(0, len(endpoints), size):
        stop = min(len(endpoints), start + size)
        if visits is not None:
            visits.extend(range(start, stop))
        ep, ef = endpoints[start:stop], features[start:stop]
        if numpy:
            ep, ef = ep.numpy(), ef.numpy()
            ep.flags.writeable = False
            ef.flags.writeable = False
        yield start, ep, ef


class ChunkedTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def model(self, dtype):
        torch.manual_seed(931)
        result = ProposalContextAblation(**ARCH).to(dtype)
        freeze_unused_parameters(result)
        return result

    def compare(self, data, node_size=3, edge_size=7, source_size=19, numpy=False):
        nodes, frame, features, endpoints, owner, labels, weights, target = data
        monolithic = self.model(nodes.dtype)
        chunked = deepcopy(monolithic)
        full_optimizer = torch.optim.AdamW([p for p in monolithic.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
        chunk_optimizer = torch.optim.AdamW([p for p in chunked.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
        scores = monolithic(nodes, frame, features, endpoints)
        loss, parts = objective(scores, target, coverage_weight=0)
        loss.backward()
        initial = {name: p.detach().clone() for name, p in chunked.named_parameters()}
        calls = []
        handle = chunked.register_forward_pre_hook(lambda m, inputs: calls.append((len(inputs[0]), len(inputs[2]))))
        visits = []
        actual = chunked_bce_backward(chunked, nodes, frame,
                                     stream(features, endpoints, source_size, visits, numpy),
                                     owner.numpy().reshape(-1, 1), labels.numpy(), weights.numpy(),
                                     node_chunk_rows=node_size, edge_chunk_rows=edge_size,
                                     collect_scores=True)
        handle.remove()
        tolerance = 1e-11 if nodes.dtype == torch.float64 else 2e-6
        self.assertAlmostEqual(actual["total"], float(loss.detach()), delta=tolerance)
        for name in ("selection", "relation"):
            self.assertAlmostEqual(actual[name], parts[name], delta=tolerance)
        self.assertEqual(visits, list(range(len(endpoints))))
        self.assertEqual(actual["visited_candidates"], len(nodes))
        self.assertEqual(actual["visited_edges"], len(endpoints))
        self.assertLessEqual(actual["max_node_chunk"], node_size)
        self.assertLessEqual(actual["max_edge_chunk"], edge_size)
        self.assertLessEqual(actual["max_endpoint_nodes"], 2 * edge_size)
        self.assertTrue(all((n <= node_size if not e else n <= 2 * e and e <= edge_size) for n, e in calls))
        for name in ("selection", "affinity", "ownership"):
            torch.testing.assert_close(actual["scores"][name], scores[name].detach(), rtol=1e-5 if nodes.dtype == torch.float32 else 1e-10, atol=tolerance)
        for (name, left), (other_name, right) in zip(monolithic.named_parameters(), chunked.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertTrue(torch.equal(initial[name], right), "Helper stepped parameter " + name)
            if left.grad is None:
                self.assertIsNone(right.grad, name)
            else:
                torch.testing.assert_close(right.grad, left.grad, rtol=3e-5 if nodes.dtype == torch.float32 else 1e-10, atol=tolerance, msg=name)
        full_optimizer.step()
        chunk_optimizer.step()
        for (name, left), (_, right) in zip(monolithic.named_parameters(), chunked.named_parameters()):
            torch.testing.assert_close(right, left, rtol=1e-5 if nodes.dtype == torch.float32 else 1e-9, atol=tolerance, msg=name)
            state, expected = chunk_optimizer.state.get(right, {}), full_optimizer.state.get(left, {})
            self.assertEqual(set(state), set(expected), name)
            for key in state:
                torch.testing.assert_close(state[key], expected[key], rtol=5e-5 if nodes.dtype == torch.float32 else 1e-9, atol=tolerance, msg=name + ":" + key)
        return actual

    def test_unequal_gt_bags_unknown_and_both_relation_classes(self):
        data = fixture()
        for sizes in ((1, 1, 11), (3, 7, 19), (100, 100, 100)):
            with self.subTest(sizes=sizes):
                result = self.compare(data, *sizes)
                self.assertEqual(result["covered_instances"], 4)
                self.assertEqual(result["background_candidates"], 3)
                self.assertEqual(result["ignored_candidates"], 2)

    def test_float32_gradient_and_one_adamw_step(self):
        self.compare(fixture(torch.float32), 4, 9, 23)

    def test_readonly_numpy_feature_chunks(self):
        self.compare(fixture(), numpy=True)

    def test_empty_edges_and_no_relation_parameter_gradients(self):
        result = self.compare(fixture(empty_edges=True))
        self.assertEqual(result["relation"], 0)
        self.assertEqual(result["present_relation_heads"], 0)

    def test_only_one_supervised_relation_head(self):
        result = self.compare(fixture(one_head=True))
        self.assertEqual(result["present_relation_heads"], 1)

    def test_missing_node_classes_and_relation_classes(self):
        for owners in ([1, 1, 1, 1], [1, 2, 3, 4], [0, 0, 0, -1], [-1, -1, -1]):
            with self.subTest(owners=owners):
                self.compare(fixture(owners=owners))

    def test_existing_gradients_accumulate_and_scores_can_be_omitted(self):
        nodes, frame, features, endpoints, owner, labels, weights, target = fixture()
        model = self.model(nodes.dtype)
        reference = deepcopy(model)
        for item in (model, reference):
            for parameter in item.parameters():
                if parameter.requires_grad:
                    parameter.grad = torch.full_like(parameter, .031)
        objective(reference(nodes, frame, features, endpoints), target, 0)[0].backward()
        result = chunked_bce_backward(model, nodes, frame, stream(features, endpoints, 13),
                                      owner, labels, weights, 3, 5)
        self.assertIsNone(result["scores"])
        for (name, actual), (_, expected) in zip(model.named_parameters(), reference.named_parameters()):
            if expected.grad is None:
                self.assertIsNone(actual.grad)
            else:
                torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-10, atol=1e-12, msg=name)

    def call_bad(self, edge_iter=None, **overrides):
        nodes, frame, features, endpoints, owner, labels, weights, _ = fixture()
        args = dict(model=self.model(nodes.dtype), nodes=nodes, frame=frame,
                    edge_iter=stream(features, endpoints, 19) if edge_iter is None else edge_iter,
                    owner=owner, relation_labels=labels, relation_weights=weights,
                    node_chunk_rows=3, edge_chunk_rows=7)
        args.update(overrides)
        return chunked_bce_backward(**args)

    def test_rejects_original_gnn_and_invalid_counts(self):
        with self.assertRaisesRegex(TypeError, "original GNN"):
            self.call_bad(model=SelectionModel(**ARCH).double())
        for name in ("node_chunk_rows", "edge_chunk_rows"):
            for value in (0, -1, 1.5, True):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                    self.call_bad(**{name: value})

    def test_rejects_dropped_reordered_duplicate_and_extra_edges(self):
        nodes, frame, features, endpoints, owner, labels, weights, _ = fixture()
        bad_iterators = [[], [(1, endpoints, features)],
                         [(0, endpoints[:10], features[:10]), (0, endpoints[10:], features[10:])],
                         [(0, endpoints[:-1], features[:-1])],
                         [(0, torch.cat([endpoints, endpoints[:1]]), torch.cat([features, features[:1]]))]]
        for i, items in enumerate(bad_iterators):
            with self.subTest(case=i), self.assertRaises(ValueError):
                self.call_bad(edge_iter=iter(items))

    def test_rejects_invalid_supervision_and_features(self):
        nodes, frame, features, endpoints, owner, labels, weights, _ = fixture()
        bad_weights = weights.clone()
        bad_weights[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.call_bad(relation_weights=bad_weights)
        bad_labels = labels.clone()
        bad_labels[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "Ignored relations"):
            self.call_bad(relation_labels=bad_labels)
        bad_labels = labels.clone()
        bad_labels[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "GT ownership"):
            self.call_bad(relation_labels=bad_labels)
        bad_features = features.clone()
        bad_features[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite normalized edge"):
            self.call_bad(edge_iter=stream(bad_features, endpoints, 19))
        bad_endpoints = endpoints.clone()
        bad_endpoints[0, 0] = len(nodes)
        with self.assertRaisesRegex(ValueError, "invalid node"):
            self.call_bad(edge_iter=stream(features, bad_endpoints, 19))
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            self.call_bad(owner=owner.double())

    def test_nonfinite_accumulated_gradient_fails_before_caller_step(self):
        model = self.model(torch.float64)
        parameter = next(p for p in model.parameters() if p.requires_grad)
        parameter.grad = torch.full_like(parameter, float("nan"))
        before = parameter.detach().clone()
        with self.assertRaisesRegex(ValueError, "Nonfinite accumulated frame gradient"):
            self.call_bad(model=model)
        self.assertTrue(torch.equal(parameter, before))


if __name__ == "__main__":
    unittest.main()
