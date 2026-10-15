#!/usr/bin/env python3
"""Synthetic in-memory tests for the offline embryo SEG evaluator."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_embryo_seg_slices import (  # noqa: E402
    SliceKey,
    aggregate_metrics,
    deterministic_instance_matching,
    evaluate_arrays,
    parse_seg_name,
    prediction_slice,
    resolve_prediction_path,
    write_csv_report,
)


class EmbryoSegSliceEvaluatorTest(unittest.TestCase):
    def test_perfect_labels_have_unit_metrics_even_when_ids_differ(self) -> None:
        gt = np.zeros((8, 9), dtype=np.uint16)
        pred = np.zeros_like(gt)
        gt[1:4, 1:4] = 3
        gt[4:7, 5:8] = 9
        pred[1:4, 1:4] = 101
        pred[4:7, 5:8] = 7

        metric = evaluate_arrays(gt, pred, min_iou=0.5)

        self.assertEqual(metric.matched_objects, 2)
        self.assertEqual(metric.object_recall, 1.0)
        self.assertEqual(metric.union_iou, 1.0)
        self.assertEqual(metric.union_dice, 1.0)
        self.assertEqual(
            [(pair.gt_label, pair.pred_label) for pair in metric.pairs],
            [(3, 101), (9, 7)],
        )

    def test_union_and_instance_metrics_expose_split_error(self) -> None:
        gt = np.zeros((6, 8), dtype=np.uint16)
        pred = np.zeros_like(gt)
        gt[1:5, 1:7] = 4
        pred[1:5, 1:4] = 10
        pred[1:5, 4:7] = 11

        metric = evaluate_arrays(gt, pred, min_iou=0.4)

        self.assertEqual(metric.union_dice, 1.0)
        self.assertEqual(metric.union_iou, 1.0)
        self.assertEqual(metric.gt_objects, 1)
        self.assertEqual(metric.pred_objects, 2)
        self.assertEqual(metric.matched_objects, 1)
        self.assertEqual(metric.object_recall, 1.0)
        self.assertAlmostEqual(metric.mean_matched_iou, 0.5)
        self.assertAlmostEqual(metric.mean_matched_dice, 2.0 / 3.0)

    def test_matching_maximizes_count_before_total_iou(self) -> None:
        # IoU graph from disjoint atomic regions:
        # g1-p1 = 5/10, g1-p2 = 5/10, g2-p1 = 4/9. Greedy g1-p1
        # loses g2, while global matching recovers both objects.
        gt = np.zeros((1, 14), dtype=np.uint16)
        pred = np.zeros_like(gt)
        gt[0, 0:10] = 1
        gt[0, 10:14] = 2
        pred[0, 0:5] = 1
        pred[0, 5:10] = 2
        pred[0, 10:14] = 1

        pairs = deterministic_instance_matching(gt, pred, min_iou=0.4)

        self.assertEqual(len(pairs), 2)
        self.assertEqual(
            {(pair.gt_label, pair.pred_label) for pair in pairs},
            {(1, 2), (2, 1)},
        )

    def test_matching_ties_are_deterministic_by_sorted_label(self) -> None:
        gt = np.zeros((2, 4), dtype=np.uint16)
        pred = np.zeros_like(gt)
        gt[:, 0:2] = 2
        gt[:, 2:4] = 8
        pred[0, :] = 20
        pred[1, :] = 40

        results = [
            deterministic_instance_matching(gt, pred, min_iou=0.25)
            for _ in range(5)
        ]

        normalized = [
            [(pair.gt_label, pair.pred_label) for pair in result]
            for result in results
        ]
        self.assertTrue(all(result == normalized[0] for result in normalized))
        self.assertEqual(normalized[0], [(2, 20), (8, 40)])

    def test_raw_z_index_selects_exact_prediction_page(self) -> None:
        volume = np.zeros((5, 3, 4), dtype=np.uint16)
        volume[3] = 17
        selected = prediction_slice(volume, 3)
        self.assertTrue(np.all(selected == 17))
        with self.assertRaises(IndexError):
            prediction_slice(volume, 5)

    def test_filename_and_prediction_template_are_deterministic(self) -> None:
        key = parse_seg_name(Path("man_seg_021_024.tif"))
        self.assertEqual((key.frame, key.z_index), (21, 24))
        self.assertEqual(
            resolve_prediction_path(
                "/saved/f{frame03}/z{z03}/instance_labels.tif", key
            ),
            Path("/saved/f021/z024/instance_labels.tif"),
        )
        with self.assertRaises(ValueError):
            parse_seg_name(Path("seg_021_024.tif"))

    def test_aggregate_is_micro_averaged_and_csv_rejects_image_suffix(self) -> None:
        first = evaluate_arrays(
            np.ones((2, 2), dtype=np.uint16),
            np.ones((2, 2), dtype=np.uint16),
            frame=1,
        )
        second_gt = np.ones((2, 4), dtype=np.uint16)
        second_pred = np.zeros_like(second_gt)
        second = evaluate_arrays(second_gt, second_pred, frame=2)
        total = aggregate_metrics([first, second])
        self.assertAlmostEqual(total["union_iou"], 4 / 12)
        self.assertAlmostEqual(total["union_dice"], 8 / 16)
        self.assertAlmostEqual(total["object_recall"], 0.5)

        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "must use a .csv suffix"):
                write_csv_report(Path(temp_dir) / "forbidden.tif", [first])


if __name__ == "__main__":
    unittest.main()
