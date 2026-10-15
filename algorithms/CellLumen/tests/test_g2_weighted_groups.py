"""Independent correctness checks for the research GAEC grouping comparator."""
import importlib.util
import itertools
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


probe = module('weighted_probe', ROOT / 'scripts/probe_g2_weighted_groups.py')
frozen = module('frozen_decode', ROOT / 'runtime/cell_lumen_g2_expanded108_s300r300/cell_lumen_selection_v2/decode.py')


def canonical_ids(groups, ids):
    return sorted(tuple(sorted(int(ids[i]) for i in group)) for group in groups)


def slow_reference(selection, weights, edges, ids):
    """Recompute every cross-cluster edge sum from original rows each step."""
    groups = [[int(i)] for i in np.flatnonzero(selection > 0)]
    while True:
        choices = []
        for i, left in enumerate(groups):
            for j in range(i + 1, len(groups)):
                right = groups[j]
                terms = [float(w) for (a, b), w in zip(edges, weights)
                         if (a in left and b in right) or (b in left and a in right)]
                gain = math.fsum(terms)
                if gain > 0:
                    tie = sorted((min(int(ids[k]) for k in left), min(int(ids[k]) for k in right)))
                    choices.append((-gain, *tie, i, j))
        if not choices:
            return groups
        *_, left, right = min(choices)
        groups[left] += groups.pop(right)


class WeightedGroupingTests(unittest.TestCase):
    def decode(self, weights, edges=((0, 1), (0, 2), (1, 2)), selection=(1, 1, 1), ids=(10, 20, 30)):
        return probe.gaec_groups(np.asarray(selection), np.asarray(weights), np.asarray(weights),
                                 np.asarray(edges, dtype=np.int64).reshape(-1, 2), np.asarray(ids))

    def test_weak_negative_does_not_veto_strong_joint_evidence(self):
        groups, stats = self.decode([4., 4., -1.])
        self.assertEqual(groups, [[0, 1, 2]])
        self.assertEqual(stats['weighted_objective'], 7.)
        old, _ = frozen.full_fg_groups(np.ones(3), np.array([4., 4., -1.]), np.array([[0, 1], [0, 2], [1, 2]]))
        self.assertEqual(len(old), 2)

    def test_strong_negative_keeps_groups_apart(self):
        groups, stats = self.decode([4., 4., -10.])
        self.assertEqual(groups, [[0, 1], [2]])
        self.assertEqual(stats['weighted_objective'], 4.)
        self.assertEqual(stats['maximum_remaining_cross_group_weight'], -6.)

    def test_positive_and_disconnected_edges(self):
        groups, stats = self.decode([3., 2., 1.])
        self.assertEqual(groups, [[0, 1, 2]])
        self.assertEqual(stats['weighted_objective'], 6.)
        groups, _ = self.decode([3.], [(0, 1)], selection=[1, 1, 1, -1], ids=[10, 20, 30, 40])
        self.assertEqual(groups, [[0, 1], [2]])

    def test_zero_unobserved_and_inactive_are_not_positive_evidence(self):
        groups, stats = self.decode([0., 100., 100.], selection=[1, 1, 0])
        self.assertEqual(groups, [[0], [1]])
        self.assertEqual(stats['weighted_objective'], 0.)
        groups, _ = self.decode([], [], selection=[-1, 0, -2])
        self.assertEqual(groups, [])

    def test_combined_score_is_minimum(self):
        groups, stats = probe.gaec_groups(np.ones(3), [4, 4, 4], [4, 4, -10], np.array([[0, 1], [0, 2], [1, 2]]), np.array([10, 20, 30]))
        self.assertEqual(groups, [[0, 1], [2]])
        self.assertEqual(stats['weighted_objective'], 4.)

    def test_slow_recomputation_and_permutations(self):
        rng = np.random.default_rng(37)
        for _ in range(80):
            count = 7
            ids = rng.permutation(np.arange(count)) * 10 + 5
            selection = rng.integers(-1, 2, count)
            edges = np.array(list(itertools.combinations(range(count), 2)), dtype=np.int64)
            mask = rng.random(len(edges)) < .6
            edges = edges[mask]
            weights = rng.integers(-8, 9, len(edges)).astype(float)
            groups, stats = probe.gaec_groups(selection, weights, weights, edges, ids)
            slow = slow_reference(selection, weights, edges, ids)
            self.assertEqual(canonical_ids(groups, ids), canonical_ids(slow, ids))
            self.assertEqual(sorted(i for group in groups for i in group), np.flatnonzero(selection > 0).tolist())
            node_order, edge_order = rng.permutation(count), rng.permutation(len(edges))
            inverse = np.argsort(node_order)
            permuted_edges = inverse[edges[edge_order]][:, ::-1]
            permuted, other = probe.gaec_groups(selection[node_order], weights[edge_order], weights[edge_order], permuted_edges, ids[node_order])
            self.assertEqual(canonical_ids(groups, ids), canonical_ids(permuted, ids[node_order]))
            self.assertEqual(stats['weighted_objective'], other['weighted_objective'])

    def test_duplicate_edges_are_additive_observations(self):
        groups, stats = self.decode([4., -2., 3.], [(0, 1), (1, 0), (1, 2)])
        self.assertEqual(groups, [[0, 1, 2]])
        self.assertEqual(stats['weighted_objective'], 5.)

    def test_invalid_input_and_partition_fail_closed(self):
        for weights, edges in [([float('nan')], [(0, 1)]), ([1], [(0, 3)]), ([1], [(1, 1)])]:
            with self.assertRaises(ValueError):
                self.decode(weights, edges)
        for groups in [[[0], [0, 1, 2]], [[0, 1]], [[0, 1, 2], []]]:
            with self.assertRaises(ValueError):
                probe.partition_objective(groups, np.ones(1), np.array([[0, 1]]), np.ones(3, dtype=bool))

    def test_centers_representatives_and_bindings_match_frozen(self):
        nodes = [dict(candidate_id=i, x=x, y=0, z=0, is_original=int(i == 0), original_row_1based=1 if i == 0 else -1)
                 for i, x in enumerate([1., 4., 8., 10.])]
        baseline = [dict(x=1., y=0., z=0.)]
        selection, weights, edges = np.array([1., 3., 2., -1.]), np.array([2., 2., 1.]), np.array([[0, 1], [0, 2], [1, 2]])
        groups, _ = probe.gaec_groups(selection, weights, weights, edges, np.arange(4))
        output, rejected = probe.render_groups(nodes, baseline, selection, groups)
        expected, expected_rejected, _ = frozen.decode(nodes, selection, weights, weights, edges, baseline)
        self.assertEqual(output, expected)
        self.assertEqual(rejected, expected_rejected)
        baseline[0]['x'] = 2.
        with self.assertRaises(ValueError):
            probe.render_groups(nodes, baseline, selection, groups)

    def test_undeclared_annotation_read_is_blocked(self):
        with tempfile.TemporaryDirectory() as temporary:
            annotation = Path(temporary) / 'annotation.csv'
            annotation.write_text('not inference input\n')
            with probe.data_read_guard([]) as (reads, denied):
                with self.assertRaises(RuntimeError):
                    annotation.read_text()
            self.assertFalse(reads)
            self.assertEqual(denied, [str(annotation.resolve())])
            self.assertEqual(annotation.read_text(), 'not inference input\n')


if __name__ == '__main__':
    unittest.main()
