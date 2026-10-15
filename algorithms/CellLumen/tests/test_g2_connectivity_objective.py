"""Experimental connectivity replay, strongest witness, and gradient tests."""
from collections import deque
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from g2_connectivity_objective import (build_connectivity_plan,
                                     connectivity_negative_loss,
                                     replay_signed_union)

# The exact runtime used by predict_g2_uncapped_model.py, without importing a
# training or prediction entry point and its unrelated process-global settings.
SPEC = importlib.util.spec_from_file_location(
    "connectivity_test_frozen_decode",
    ROOT / "runtime/cell_lumen_g2_expanded108_s300r300/cell_lumen_selection_v2/decode.py")
FROZEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FROZEN)


def tensors(selection, affinity, ownership=None, *, dtype=torch.float64):
    return tuple(torch.tensor(value, dtype=dtype, requires_grad=True) for value in
                 (selection, affinity, affinity if ownership is None else ownership))


def brute_forest_witnesses(replay, endpoints, owner):
    """Small test oracle: enumerate actual forest paths, never for training."""
    rank = {edge: index for index, edge in enumerate(replay.accepted_edges)}
    adjacency = {node: [] for group in replay.groups for node in group}
    for edge in replay.accepted_edges:
        left, right = map(int, endpoints[edge])
        adjacency[left].append((right, edge))
        adjacency[right].append((left, edge))
    witnesses, counts = {}, {}
    for group in replay.groups:
        for offset, start in enumerate(group):
            if owner[start] <= 0:
                continue
            parents = {start: (None, None)}
            queue = deque([start])
            while queue:
                node = queue.popleft()
                for neighbor, edge in adjacency[node]:
                    if neighbor not in parents:
                        parents[neighbor] = (node, edge)
                        queue.append(neighbor)
            for end in group[offset + 1:]:
                if owner[end] <= 0 or owner[start] == owner[end]:
                    continue
                node, path = end, []
                while node != start:
                    node, edge = parents[node]
                    path.append(edge)
                # Descending accepted order: final edge on a path is its
                # minimum, with the specified deterministic tie choice.
                bottleneck = max(path, key=rank.__getitem__)
                pair = tuple(sorted((int(owner[start]), int(owner[end]))))
                counts[pair] = counts.get(pair, 0) + 1
                if pair not in witnesses or rank[bottleneck] < rank[witnesses[pair]]:
                    witnesses[pair] = bottleneck
    return witnesses, counts


class ConnectivityObjectiveTests(unittest.TestCase):
    def test_exact_random_decoder_parity_and_brute_path_oracle(self):
        rng = np.random.default_rng(621)
        for case in range(120):
            n = int(rng.integers(1, 22))
            endpoints = rng.integers(0, n, size=(int(rng.integers(0, 100)), 2), dtype=np.int64)
            selected = rng.choice([-1., 0., .2, 1., 4.], size=n)
            # Ties, zero barriers, repeated and reversed edges, self edges.
            values = [-2., 0., .25, 1., 2., 4., 8.]
            affinity = rng.choice(values, size=len(endpoints))
            ownership = rng.choice(values, size=len(endpoints))
            owner = rng.choice([-1, 0, 1, 3, 8, 100], size=n)
            before = [value.copy() for value in (selected, affinity, ownership, endpoints, owner)]
            expected_groups, expected_stats = FROZEN.full_fg_groups(
                selected, np.minimum(affinity, ownership), endpoints)
            plan = build_connectivity_plan(selected, affinity, ownership, endpoints, owner)
            with self.subTest(case=case):
                self.assertEqual([list(group) for group in plan.replay.groups], expected_groups)
                self.assertEqual(plan.replay.stats, expected_stats)
                self.assertEqual(len(plan.replay.accepted_edges),
                                 int((selected > 0).sum()) - len(expected_groups))
                witness, counts = brute_forest_witnesses(plan.replay, endpoints, owner)
                self.assertEqual(plan.pairs, tuple(sorted(witness)))
                self.assertEqual(plan.pair_edge_indices, tuple((witness[pair],) for pair in plan.pairs))
                self.assertEqual(plan.pair_path_counts, tuple(counts[pair] for pair in plan.pairs))
                self.assertAlmostEqual(float(plan.edge_weights.sum()), 1. if plan.pairs else 0.)
                for value, original in zip((selected, affinity, ownership, endpoints, owner), before):
                    np.testing.assert_array_equal(value, original)

    def test_signed_barrier_skips_positive_path_already_separated(self):
        selection, affinity, ownership = tensors([1., 1., 1.], [5., 4., 0.])
        endpoints = np.array([[0, 1], [1, 2], [0, 2]], np.int64)
        loss, plan = connectivity_negative_loss(selection, affinity, ownership, endpoints,
                                                [1, -1, 2], return_plan=True)
        self.assertEqual(plan.replay.groups, ((0, 1), (2,)))
        self.assertEqual(plan.replay.stats["vetoed_unions"], 1)
        self.assertEqual(plan.pairs, ())
        self.assertEqual(float(loss.detach()), 0.)
        loss.backward()
        for tensor in (selection, affinity, ownership):
            torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))

    def test_ignored_bridge_has_nonzero_gradient_without_node_relabelling(self):
        owner = np.array([6, -1, 9], np.int64)
        original = owner.copy()
        selection, affinity, ownership = tensors([2., 1., 3.], [20., 18.], [19., 17.03])
        loss, plan = connectivity_negative_loss(selection, affinity, ownership,
            [[0, 1], [1, 2]], owner, return_plan=True)
        self.assertEqual(plan.pairs, ((6, 9),))
        self.assertEqual(plan.pair_edge_indices, ((1,),))
        torch.testing.assert_close(loss, F.softplus(ownership[1]))
        loss.backward()
        self.assertGreater(float(ownership.grad[1]), .99)
        torch.testing.assert_close(affinity.grad, torch.zeros_like(affinity))
        torch.testing.assert_close(selection.grad, torch.zeros_like(selection))
        self.assertEqual(float(ownership.grad[0]), 0.)
        np.testing.assert_array_equal(owner, original)

    def test_multiple_routes_use_only_actual_forest_and_recompute(self):
        endpoints = [[0, 1], [1, 3], [0, 2], [2, 3]]
        owner = [1, -1, -1, 2]
        selection, affinity, ownership = tensors([1.] * 4, [5., 4., 3., 2.], [6., 5., 4., 3.])
        loss, plan = connectivity_negative_loss(selection, affinity, ownership,
                                                endpoints, owner, return_plan=True)
        self.assertEqual(plan.replay.accepted_edges, (0, 1, 2))
        self.assertEqual(plan.pair_edge_indices, ((1,),))
        loss.backward()
        self.assertGreater(float(affinity.grad[1]), 0.)
        self.assertEqual(float(affinity.grad[3]), 0.)  # cycle edge is not a witness
        _, changed_affinity, changed_ownership = tensors([1.] * 4, [5., 1.5, 3., 2.], [6., 5., 4., 3.])
        _, changed = connectivity_negative_loss(selection, changed_affinity, changed_ownership,
                                                endpoints, owner, return_plan=True)
        self.assertEqual(changed.replay.accepted_edges, (0, 2, 3))
        self.assertEqual(changed.pair_edge_indices, ((3,),))

    def test_equal_identity_weights_independent_of_candidate_multiplicity(self):
        def fixture(first, second):
            n = first + second
            endpoints = ([[0, i] for i in range(1, first)] +
                         [[first, i] for i in range(first + 1, n)] +
                         [[0, first], [n, n + 1]])
            relation = [10.] * (len(endpoints) - 2) + [4., 1.]
            owner = [1] * first + [2] * second + [3, 4]
            s, a, o = tensors([1.] * (n + 2), relation, [value + 1 for value in relation])
            return connectivity_negative_loss(s, a, o, endpoints, owner, return_plan=True)
        small_loss, small = fixture(2, 3)
        dense_loss, dense = fixture(40, 70)
        self.assertEqual(small.pairs, ((1, 2), (3, 4)))
        self.assertEqual(small.pair_path_counts, (6, 1))
        self.assertEqual(dense.pair_path_counts, (2800, 1))
        np.testing.assert_array_equal(small.edge_weights, [.5, .5])
        np.testing.assert_array_equal(dense.edge_weights, [.5, .5])
        torch.testing.assert_close(small_loss, dense_loss)
        torch.testing.assert_close(small_loss, F.softplus(torch.tensor([4., 1.], dtype=torch.float64)).mean())

    def test_strongest_witness_per_pair_across_groups_not_edge_or_population_mean(self):
        selection, affinity, ownership = tensors([1.] * 6, [4., 2., 1.])
        loss, plan = connectivity_negative_loss(selection, affinity, ownership,
            [[0, 1], [2, 3], [4, 5]], [1, 2, 1, 2, 1, 2], return_plan=True)
        self.assertEqual(plan.pairs, ((1, 2),))
        self.assertEqual(plan.pair_path_counts, (3,))
        self.assertEqual(plan.pair_edge_indices, ((0,),))
        torch.testing.assert_close(loss, F.softplus(affinity[0]))
        loss.backward()
        self.assertEqual(float(affinity.grad[1:].sum()), 0.)

    def test_shared_bottleneck_consolidates_equal_pair_weights(self):
        selection, affinity, ownership = tensors([1.] * 3, [5., 2.], [6., 3.])
        loss, plan = connectivity_negative_loss(selection, affinity, ownership,
            [[0, 1], [1, 2]], [1, 2, 3], return_plan=True)
        self.assertEqual(plan.pairs, ((1, 2), (1, 3), (2, 3)))
        self.assertEqual(plan.pair_edge_indices, ((0,), (1,), (1,)))
        np.testing.assert_allclose(plan.edge_weights, [1 / 3, 2 / 3])
        torch.testing.assert_close(loss, (F.softplus(affinity[0]) + 2 * F.softplus(affinity[1])) / 3)

    def test_same_owner_background_unknown_and_unselected_do_not_supply_terminals(self):
        cases = [([1., 1.], [1, 1]), ([1., 1.], [0, 0]), ([1., 1.], [-1, -1]),
                 ([1., 1.], [1, 0]), ([1., 1.], [1, -1]), ([1., 0.], [1, 2]),
                 ([0., -1.], [1, 2])]
        for selected, owner in cases:
            with self.subTest(selected=selected, owner=owner):
                selection, affinity, ownership = tensors(selected, [3.])
                loss, plan = connectivity_negative_loss(selection, affinity, ownership,
                                                        [[0, 1]], owner, return_plan=True)
                self.assertEqual(plan.pairs, ())
                self.assertEqual(float(loss.detach()), 0.)
                self.assertTrue(loss.requires_grad)
                loss.backward()
                for tensor in (selection, affinity, ownership):
                    torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))

    def test_background_or_unknown_can_only_be_intermediates(self):
        for ignored_owner in (-1, 0):
            with self.subTest(ignored_owner=ignored_owner):
                s, a, o = tensors([1.] * 4, [4., 3., 2.])
                loss, plan = connectivity_negative_loss(s, a, o,
                    [[0, 1], [1, 2], [2, 3]], [1, ignored_owner, ignored_owner, 2], return_plan=True)
                self.assertEqual(plan.pairs, ((1, 2),))
                self.assertEqual(plan.pair_path_counts, (1,))
                self.assertEqual(plan.pair_edge_indices, ((2,),))
                loss.backward()
                self.assertGreater(float(a.grad[2]), 0.)

    def test_gt_cannot_change_decoder_partition_or_accepted_union_order(self):
        selected = np.array([1., 2., 3., -1.])
        affinity = np.array([3., 2., -1., 10.])
        ownership = np.array([4., 3., 1., 9.])
        endpoints = np.array([[0, 1], [1, 2], [0, 2], [2, 3]])
        expected = replay_signed_union(selected, affinity, ownership, endpoints)
        for owner in ([1, -1, 2, 3], [-1] * 4, [0] * 4, [7] * 4):
            plan = build_connectivity_plan(selected, affinity, ownership, endpoints, owner)
            self.assertEqual(plan.replay, expected)

    def test_tied_scores_follow_stable_order_and_split_head_gradients(self):
        selection, affinity, ownership = tensors([1.] * 3, [2., 2.])
        loss, plan = connectivity_negative_loss(selection, affinity, ownership,
            [[0, 1], [1, 2]], [1, -1, 2], return_plan=True)
        self.assertEqual(plan.replay.accepted_edges, (0, 1))
        self.assertEqual(plan.pair_edge_indices, ((1,),))
        loss.backward()
        expected = torch.sigmoid(affinity.detach()[1]) / 2
        torch.testing.assert_close(affinity.grad[1], expected)
        torch.testing.assert_close(ownership.grad[1], expected)
        # Equal-strength identity witnesses in separate components pick the
        # first accepted union, not all tied bottlenecks or their mean.
        plan = build_connectivity_plan(np.ones(4), np.full(2, 2.), np.full(2, 2.),
                                       [[0, 1], [2, 3]], [1, 2, 1, 2])
        self.assertEqual(plan.pair_edge_indices, ((0,),))

    def test_empty_graph_and_no_edges_have_differentiable_zero(self):
        for count in (0, 3):
            s, a, o = tensors([1.] * count, [])
            loss, plan = connectivity_negative_loss(s, a, o, [], [1] * count, return_plan=True)
            self.assertEqual(plan.replay.groups, tuple((i,) for i in range(count)))
            self.assertEqual(float(loss.detach()), 0.)
            loss.backward()
            for tensor in (s, a, o):
                torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))

    def test_finite_large_logits_and_half_precision_loss(self):
        for dtype, value in ((torch.float16, 60000.), (torch.bfloat16, 1e30),
                             (torch.float32, 1e30), (torch.float64, 1e200)):
            with self.subTest(dtype=dtype):
                s, a, o = tensors([value] * 3, [value] * 2, dtype=dtype)
                loss = connectivity_negative_loss(s, a, o, [[0, 1], [1, 2]], [1, 2, 3])
                self.assertTrue(bool(torch.isfinite(loss)))
                self.assertEqual(loss.dtype, torch.float64 if dtype == torch.float64 else torch.float32)
                loss.backward()
                for tensor in (s, a, o):
                    self.assertTrue(bool(torch.isfinite(tensor.grad).all()))

    def test_local_gradient_agrees_with_finite_difference(self):
        selection, affinity, ownership = tensors([1.] * 3, [7., 3.], [8., 4.])
        function = lambda a, o: connectivity_negative_loss(selection, a, o,
                                                           [[0, 1], [1, 2]], [1, -1, 2])
        self.assertTrue(torch.autograd.gradcheck(function, (affinity, ownership)))

    def test_validation_rejects_ambiguous_shapes_labels_and_nonfinite_scores(self):
        defaults = dict(selection=np.ones(2), affinity=np.ones(1), ownership=np.ones(1),
                        endpoints=np.array([[0, 1]]), owner=np.array([1, 2]))
        invalid = [("selection", [[1., 1.]]), ("affinity", [np.nan]),
                   ("ownership", [np.inf]), ("affinity", [1., 2.]),
                   ("endpoints", [[0., 1.]]), ("endpoints", [[0, 2]]),
                   ("endpoints", [[0, -1]]), ("endpoints", [0, 1]),
                   ("owner", [1., 2.]), ("owner", [True, False]),
                   ("owner", [1, -2]), ("owner", [1]),
                   ("owner", np.array([1, 2**63], dtype=np.uint64))]
        for key, value in invalid:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                build_connectivity_plan(**dict(defaults, **{key: value}))
        s, a, o = tensors([1., 1.], [2.])
        with self.assertRaises(ValueError):
            connectivity_negative_loss(s, a, o.float(), [[0, 1]], [1, 2])
        with self.assertRaises(ValueError):
            connectivity_negative_loss(s, [2.], o, [[0, 1]], [1, 2])


if __name__ == "__main__":
    unittest.main()
