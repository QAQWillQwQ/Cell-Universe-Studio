"""Scientific acceptance checks for posthoc Hayes replay metrics."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_hayes_demo.py"
SPEC = importlib.util.spec_from_file_location("hayes_evaluation", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(x, unknown=False, parent=None):
    return dict(center=np.array([x, 0., 0.]), tensor=np.eye(3) * 4,
                unknown=unknown, parent_id=parent, row_1based=2)


class EvaluationTests(unittest.TestCase):
    def test_maximum_cardinality_beats_nearest_first(self):
        # p1 is close to both GTs but p2 can only match g1. Nearest-first loses g2.
        p = {(1, "p1"): row(1), (1, "p2"): row(-17)}
        g = {(1, "g1"): row(0), (1, "g2"): row(18)}
        value, mapping, _ = MODULE.match_frame(p, g, "fixed18")
        self.assertEqual(value["matched"], 2)
        self.assertEqual(mapping[(1, "p1")], (1, "g2"))

    def test_empty_predictions_do_not_erase_gt_denominator(self):
        r, mapping, ignored = MODULE.match_frame({}, {(1, "a"): row(0)}, "neighbor")
        self.assertEqual((r["matched"], r["missing"], r["extra"]), (0, 1, 0))
        self.assertEqual(mapping, {})
        self.assertEqual(ignored, set())

    def test_complete_binary_event_and_persistent_parent(self):
        g = {(1, "m"): row(0), (2, "a"): row(-3, parent="m"), (2, "b"): row(3, parent="m"),
             (3, "a"): row(-4, parent="m"), (3, "b"): row(4, parent="m")}
        edges, _ = MODULE.gt_graph(g)
        self.assertEqual(CounterKinds(edges), {"division": 2, "continuation": 2})
        result = MODULE.evaluate_graph(edges, edges, g, {key: key for key in g}, set())
        self.assertEqual(result["all_edges"]["tp"], 4)
        self.assertEqual(result["divisions"]["tp"], 1)
        self.assertEqual(result["divisions"]["fn"], 0)

    def test_missing_detection_counts_missed_edges_and_division(self):
        g = {(1, "m"): row(0), (2, "a"): row(-3, parent="m"), (2, "b"): row(3, parent="m")}
        edges, _ = MODULE.gt_graph(g)
        pred_edges = {((1, "p"), (2, "q"), "division"), ((1, "p"), (2, "r"), "division")}
        mapping = {(1, "p"): (1, "m"), (2, "q"): (2, "a")}
        result = MODULE.evaluate_graph(pred_edges, edges, g, mapping, set())
        self.assertEqual((result["all_edges"]["tp"], result["all_edges"]["fp"], result["all_edges"]["fn"]), (1, 1, 1))
        self.assertEqual((result["divisions"]["tp"], result["divisions"]["fp"], result["divisions"]["fn"]), (0, 1, 1))

    def test_wrong_kind_not_credited_as_division(self):
        g = {(1, "m"): row(0), (2, "a"): row(-3, parent="m"), (2, "b"): row(3, parent="m")}
        edges, _ = MODULE.gt_graph(g)
        pe = {((1, "p"), (2, "p"), "continuation")}
        r = MODULE.evaluate_graph(pe, edges, g, {(1, "p"): (1, "m"), (2, "p"): (2, "a")}, set())
        self.assertEqual((r["all_edges"]["tp"], r["all_edges"]["fp"], r["all_edges"]["fn"]), (0, 1, 2))
        self.assertEqual(r["divisions"]["fn"], 1)

    def test_unknown_only_ignores_otherwise_unmatched_predictions(self):
        g = {(1, "known"): row(0), (1, "unknown"): row(0, unknown=True)}
        p = {(1, "p1"): row(0), (1, "p2"): row(.2), (1, "p3"): row(50)}
        r, mapping, ignored = MODULE.match_frame(p, g, "gt_ellipsoid")
        self.assertEqual((r["matched"], r["extra"], r["ignored_prediction_count"]), (1, 1, 1))
        self.assertEqual(len(mapping), 1)
        self.assertEqual(len(ignored), 1)

    def test_unlinked_gt_root_is_unscorable_not_invented(self):
        g = {(1, "a"): row(0), (2, "renamed"): row(0)}
        pe = {((1, "p"), (2, "p"), "continuation")}
        r = MODULE.evaluate_graph(pe, set(), g, {(1, "p"): (1, "a"), (2, "p"): (2, "renamed")}, set())
        self.assertEqual(len(r["unscorable_edges"]), 1)
        self.assertEqual(r["all_edges"]["tp"], 0)
        self.assertEqual(r["all_edges"]["fp"], 0)

    def test_wrong_link_into_known_successor_is_false(self):
        g = {(1, "a"): row(0), (2, "a"): row(1), (1, "b"): row(5)}
        ge, _ = MODULE.gt_graph(g)
        pe = {((1, "p"), (2, "p"), "continuation")}
        r = MODULE.evaluate_graph(pe, ge, g, {(1, "p"): (1, "b"), (2, "p"): (2, "a")}, set())
        self.assertEqual(r["all_edges"]["fp"], 1)
        self.assertEqual(r["all_edges"]["fn"], 1)

    def test_reject_missing_edge_for_stable_prediction_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "lineage.json"
            cell = dict(cell_id="a", parent_id=None, center_xyz=[0, 0, 0], shape_matrix=np.eye(3).tolist())
            p.write_text(json.dumps(dict(coordinate_system=dict(order="xyz", units="raw_voxel"), frames=[dict(frame=f, cells=[cell]) for f in [1, 2]], edges=[])))
            with self.assertRaisesRegex(ValueError, "Missing continuation"):
                MODULE.read_predictions(p)


def CounterKinds(edges):
    return dict(MODULE.Counter(edge[2] for edge in edges))


if __name__ == "__main__":
    unittest.main()
