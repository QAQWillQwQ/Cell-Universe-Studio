"""Relation control preserves affinity and never treats background as a cell."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from g2_joinability_targets import build_joinability_targets
from prepare_g2_recall_supervision import relation_labels


class JoinabilityTargetsTests(unittest.TestCase):
    def test_affinity_exact_legacy_training_parity(self):
        rng = np.random.default_rng(492)
        for n in (0, 1, 7, 39):
            for _ in range(8):
                owner = rng.choice([-1, 0, 1, 2, 7, 103], n).astype(np.int32)
                edges = np.asarray(list(itertools.combinations(range(n), 2)), np.int64).reshape(-1, 2)
                labels, weights = build_joinability_targets(owner, edges, complete_gt=True)
                legacy_labels, legacy_weights = relation_labels(owner, edges)
                present = sum(bool((legacy_labels == value).any()) for value in (0, 1))
                if present:
                    legacy_weights /= present
                np.testing.assert_array_equal(labels[:, 0], legacy_labels)
                np.testing.assert_array_equal(weights[:, 0], legacy_weights)
                known = (owner[edges[:, 0]] > 0) & (owner[edges[:, 1]] > 0)
                np.testing.assert_array_equal(labels[known, 1], legacy_labels[known])

    def test_background_is_negative_not_a_common_identity(self):
        owner = np.array([1, 1, 2, 0, 0, 0, -1])
        edges = np.array([[0, 1], [0, 2], [0, 3], [3, 4], [4, 5], [3, 6], [0, 6], [6, 6]])
        labels, weights = build_joinability_targets(owner, edges, complete_gt=True)
        np.testing.assert_array_equal(labels, [[1, 1], [0, 0], [-1, 0], [-1, 0],
                                                [-1, 0], [-1, -1], [-1, -1], [-1, -1]])
        # Three negative buckets: (1,2), (0,1), (0,0). Last has two edges.
        np.testing.assert_array_equal(weights[:, 1], np.array([.5, 1/6, 1/6, 1/12, 1/12, 0, 0, 0], np.float32))
        np.testing.assert_array_equal(weights[5:], 0)
        self.assertFalse((labels[3:5] == 1).any())

    def test_incomplete_gt_never_creates_background_negatives(self):
        owner = np.array([1, 1, 2, 0, 0, -1])
        edges = np.array(list(itertools.combinations(range(6), 2)))
        labels, weights = build_joinability_targets(owner, edges, complete_gt=False)
        np.testing.assert_array_equal(labels[:, 0], labels[:, 1])
        np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
        touches_unconfirmed = (owner[edges[:, 0]] <= 0) | (owner[edges[:, 1]] <= 0)
        self.assertTrue((labels[touches_unconfirmed] == -1).all())
        self.assertTrue((weights[touches_unconfirmed] == 0).all())

    def test_empty_and_no_known_gt_cases(self):
        for owner, edges, complete, expected in (
            ([], [], True, []),
            ([1], [], True, []),
            ([0, 0, 0], [[0, 1], [1, 2]], True, [[-1, 0], [-1, 0]]),
            ([0, 0], [[0, 1]], False, [[-1, -1]]),
            ([-1, -1], [[0, 1]], True, [[-1, -1]]),
            ([0, -1], [[0, 1]], True, [[-1, -1]]),
        ):
            with self.subTest(owner=owner, complete=complete):
                labels, weights = build_joinability_targets(owner, edges, complete_gt=complete)
                np.testing.assert_array_equal(labels, np.asarray(expected, np.int8).reshape(-1, 2))
                self.assertEqual(weights.shape, labels.shape)
                for head in range(2):
                    self.assertAlmostEqual(float(weights[:, head].sum()), float((labels[:, head] >= 0).any()))

    def test_order_orientation_and_inputs_preserved(self):
        owner = np.array([7, 7, 103, 0, 0, -1], np.int32)
        edges = np.array([[0, 1], [1, 2], [0, 3], [3, 4], [2, 5], [0, 3]])
        saved_owner, saved_edges = owner.copy(), edges.copy()
        labels, weights = build_joinability_targets(owner, edges, complete_gt=True)
        order = np.array([5, 3, 0, 4, 1, 2])
        permuted_labels, permuted_weights = build_joinability_targets(owner, edges[order, ::-1], complete_gt=True)
        np.testing.assert_array_equal(permuted_labels, labels[order])
        np.testing.assert_array_equal(permuted_weights, weights[order])
        np.testing.assert_array_equal(owner, saved_owner)
        np.testing.assert_array_equal(edges, saved_edges)

    def test_global_weights_are_chunk_invariant_without_rebuilding(self):
        owner = np.array([1, 1, 1, 2, 2, 5, 0, 0, 0, -1])
        edges = np.array(list(itertools.combinations(range(len(owner)), 2)))
        labels, weights = build_joinability_targets(owner, edges, complete_gt=True)
        logits = np.random.default_rng(781).normal(size=labels.shape)
        terms = np.logaddexp(0, logits * (1 - 2 * np.maximum(labels, 0))) * weights
        reference = terms.sum(axis=0)
        for size in (1, 7, len(edges)):
            actual = np.zeros(2)
            for start in range(0, len(edges), size):
                stop = start + size
                actual += terms[start:stop].sum(axis=0)
            np.testing.assert_allclose(actual, reference, atol=1e-14, rtol=1e-14)
        # Demonstrate why independently rebuilding weights per chunk is invalid.
        partial_labels, partial_weights = build_joinability_targets(owner, edges[:7], complete_gt=True)
        np.testing.assert_array_equal(partial_labels, labels[:7])
        self.assertFalse(np.array_equal(partial_weights, weights[:7]))

    def test_input_validation_and_required_completeness_flag(self):
        with self.assertRaises(TypeError):
            build_joinability_targets([1], [])
        for owner, edges, complete in (
            ([1.], [], True), ([True], [], True), ([-2], [], True),
            ([[1]], [], True), ([1], [[0., 0.]], True), ([1], [[True, False]], True),
            ([1], [0, 0], True), ([1], [[0, 1]], True), ([1], [[-1, 0]], True),
            ([1], [], 1), ([1], [], "true"), ([1], [], None),
            (np.array([2**63], np.uint64), [], True),
        ):
            with self.subTest(owner=owner, edges=edges, complete=complete), self.assertRaises(ValueError):
                build_joinability_targets(owner, edges, complete_gt=complete)


if __name__ == "__main__":
    unittest.main()
