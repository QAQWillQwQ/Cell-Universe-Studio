#!/usr/bin/env python3
"""Pure tests for the default-off GT-blind FineShape evidence controller."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np


TOOLS_DIR = (
    Path(__file__).resolve().parents[2]
    / "config/A549 lung cancer/cell_illuminate_Tuning/tools"
)
sys.path.insert(0, str(TOOLS_DIR))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as fine_shape  # noqa: E402


def candidate(index: int, x: float = 1.0) -> fine_shape.Candidate:
    return fine_shape.Candidate(
        source_index=index + 1,
        name=f"cell_{index}",
        row={"name": f"cell_{index}"},
        x=x,
        y=0.0,
        z=0.0,
        radius_a=2.0,
        radius_b=2.0,
        radius_c=2.0,
        theta_x=0.0,
        theta_y=0.0,
        theta_z=0.0,
    )


def proposal(
    item: fine_shape.Candidate,
    mask: list[bool],
    *,
    x0: int = 0,
) -> fine_shape.Proposal:
    array = np.asarray(mask, dtype=bool).reshape(1, 1, -1)
    roi = fine_shape.Roi(0, 1, 0, 1, x0, x0 + len(mask))
    return fine_shape.Proposal(
        candidate=item,
        evidence_roi=roi,
        evidence=array.copy(),
        segmentation_roi=roi,
        union=array.copy(),
        score=np.zeros(array.shape, dtype=np.float32),
        candidate_axial_seed_fallback_used=False,
        candidate_axial_seed_normal_fraction=0.3,
        candidate_axial_seed_fallback_fraction=0.2,
        candidate_axial_seed_applied_fraction=0.3,
    )


def controller_args() -> SimpleNamespace:
    return SimpleNamespace(
        low_percentile=92.0,
        high_percentile=97.0,
        z_scale=1.0,
        upper_bound_scale=1.0,
        candidate_adaptive_evidence_target_prior_occupancy=0.75,
        candidate_adaptive_evidence_min_occupancy_gain=0.03,
        candidate_adaptive_evidence_max_shell_leakage=0.95,
        candidate_adaptive_evidence_min_interior_contrast_support=0.05,
        candidate_adaptive_evidence_max_added_neighbor_overlap=0.35,
    )


class FineShapeAdaptiveEvidenceControllerTest(unittest.TestCase):
    def test_underfilled_candidate_selects_one_measured_ladder_rung(self) -> None:
        items = [candidate(0, 1.0), candidate(1, 5.0)]
        baseline = [
            proposal(items[0], [True, False, False, False], x0=0),
            proposal(items[1], [True, True, True, False], x0=4),
        ]
        trial = proposal(items[0], [True, True, True, False], x0=0)
        raw = np.ones((1, 1, 8), dtype=np.float32)
        contrast = raw.copy()

        def prior(
            _shape: tuple[int, int, int],
            item: fine_shape.Candidate,
            _z_scale: float,
            _upper_bound_scale: float,
        ) -> tuple[fine_shape.Roi, np.ndarray, np.ndarray]:
            x0 = 0 if item.source_index == 1 else 4
            roi = fine_shape.Roi(0, 1, 0, 1, x0, x0 + 4)
            return (
                roi,
                np.ones(roi.shape, dtype=bool),
                np.zeros(roi.shape, dtype=np.float32),
            )

        with (
            mock.patch.object(
                fine_shape,
                "build_candidate_proposal_with_safe_fallback",
                side_effect=baseline,
            ),
            mock.patch.object(fine_shape, "build_proposal", return_value=trial),
            mock.patch.object(
                fine_shape,
                "prepare_center_only_support",
                return_value=object(),
            ),
            mock.patch.object(
                fine_shape,
                "rotated_ellipsoid_upper_bound",
                side_effect=prior,
            ),
        ):
            actual, failures = fine_shape.build_candidate_adaptive_evidence_proposals(
                raw,
                contrast,
                contrast > 0,
                contrast > 0,
                items,
                controller_args(),
                object(),
            )

        self.assertEqual(failures, [])
        self.assertIs(actual[0], trial)
        self.assertIs(actual[1], baseline[1])
        self.assertTrue(actual[0].candidate_adaptive_evidence_used)
        self.assertEqual(actual[0].candidate_adaptive_steps_tried, 1)
        self.assertEqual(actual[0].candidate_adaptive_steps_accepted, 1)
        self.assertEqual(
            actual[0].candidate_adaptive_stop_reason,
            "target_occupancy_reached",
        )
        self.assertEqual(
            actual[1].candidate_adaptive_stop_reason,
            "baseline_sufficient",
        )

    def test_shell_leakage_stops_before_replacing_normal_candidate(self) -> None:
        item = candidate(0)
        baseline = proposal(item, [True, False, False, False])
        trial = proposal(item, [True, True, True, True])
        ratios = (
            (0.25, 1.0, 0.0),
            (0.90, 0.01, 0.99),
        )
        with (
            mock.patch.object(
                fine_shape,
                "build_candidate_proposal_with_safe_fallback",
                return_value=baseline,
            ),
            mock.patch.object(fine_shape, "build_proposal", return_value=trial),
            mock.patch.object(
                fine_shape,
                "prepare_center_only_support",
                return_value=object(),
            ),
            mock.patch.object(
                fine_shape,
                "proposal_adaptive_evidence_ratios",
                side_effect=ratios,
            ),
            mock.patch.object(
                fine_shape,
                "proposal_added_neighbor_overlap",
                return_value=0.0,
            ),
        ):
            actual, failures = fine_shape.build_candidate_adaptive_evidence_proposals(
                np.ones((1, 1, 4), dtype=np.float32),
                np.ones((1, 1, 4), dtype=np.float32),
                np.ones((1, 1, 4), dtype=bool),
                np.ones((1, 1, 4), dtype=bool),
                [item],
                controller_args(),
                object(),
            )

        self.assertEqual(failures, [])
        self.assertIs(actual[0], baseline)
        self.assertFalse(actual[0].candidate_adaptive_evidence_used)
        self.assertEqual(
            actual[0].candidate_adaptive_stop_reason,
            "shell_leakage_bound",
        )

    def test_unknown_trial_errors_keep_original_candidate_and_are_audited(self) -> None:
        item = candidate(0)
        baseline = proposal(item, [True, False, False, False])
        with (
            mock.patch.object(
                fine_shape,
                "build_candidate_proposal_with_safe_fallback",
                return_value=baseline,
            ),
            mock.patch.object(
                fine_shape,
                "build_proposal",
                side_effect=RuntimeError("unknown trial failure"),
            ),
            mock.patch.object(
                fine_shape,
                "prepare_center_only_support",
                return_value=object(),
            ),
            mock.patch.object(
                fine_shape,
                "proposal_adaptive_evidence_ratios",
                return_value=(0.25, 1.0, 0.0),
            ),
        ):
            actual, failures = fine_shape.build_candidate_adaptive_evidence_proposals(
                np.ones((1, 1, 4), dtype=np.float32),
                np.ones((1, 1, 4), dtype=np.float32),
                np.ones((1, 1, 4), dtype=bool),
                np.ones((1, 1, 4), dtype=bool),
                [item],
                controller_args(),
                object(),
            )

        self.assertEqual(failures, [])
        self.assertIs(actual[0], baseline)
        self.assertEqual(actual[0].candidate_adaptive_steps_tried, 4)
        self.assertIn("unknown trial failure", actual[0].candidate_adaptive_last_error)

    def test_unknown_normal_error_is_not_hidden_as_success(self) -> None:
        item = candidate(0)
        with mock.patch.object(
            fine_shape,
            "build_candidate_proposal_with_safe_fallback",
            side_effect=ValueError("malformed candidate"),
        ):
            actual, failures = fine_shape.build_candidate_adaptive_evidence_proposals(
                np.ones((1, 1, 4), dtype=np.float32),
                np.ones((1, 1, 4), dtype=np.float32),
                np.ones((1, 1, 4), dtype=bool),
                np.ones((1, 1, 4), dtype=bool),
                [item],
                controller_args(),
                object(),
            )

        self.assertEqual(actual, [])
        self.assertEqual(len(failures), 1)
        self.assertIn("malformed candidate", str(failures[0]["error"]))

    def test_added_neighbor_overlap_uses_other_baseline_only(self) -> None:
        item = candidate(0)
        baseline = proposal(item, [True, False, False, False])
        current = baseline
        trial = proposal(item, [True, True, True, False])
        # Voxel 1 belongs to a neighbor while voxel 2 is free: 1/2 added voxels.
        coverage = np.asarray([1, 1, 0, 0], dtype=np.uint16).reshape(1, 1, 4)
        self.assertAlmostEqual(
            fine_shape.proposal_added_neighbor_overlap(
                baseline,
                current,
                trial,
                coverage,
            ),
            0.5,
        )

    def test_post_adaptation_overlap_keeps_one_evidence_ranked_expansion(self) -> None:
        items = [candidate(0), candidate(1)]
        baselines = [
            proposal(items[0], [True, False, False, False, False]),
            proposal(items[1], [False, False, False, False, True]),
        ]
        trials = [
            proposal(items[0], [True, True, True, False, False]),
            proposal(items[1], [False, False, True, True, True]),
        ]
        args = controller_args()
        args.candidate_adaptive_evidence_target_prior_occupancy = 0.50

        def prior(*_unused: object) -> tuple[fine_shape.Roi, np.ndarray, np.ndarray]:
            roi = fine_shape.Roi(0, 1, 0, 1, 0, 5)
            return (
                roi,
                np.ones(roi.shape, dtype=bool),
                np.zeros(roi.shape, dtype=np.float32),
            )

        with (
            mock.patch.object(
                fine_shape,
                "build_candidate_proposal_with_safe_fallback",
                side_effect=baselines,
            ),
            mock.patch.object(
                fine_shape,
                "build_proposal",
                side_effect=trials,
            ),
            mock.patch.object(
                fine_shape,
                "prepare_center_only_support",
                return_value=object(),
            ),
            mock.patch.object(
                fine_shape,
                "rotated_ellipsoid_upper_bound",
                side_effect=prior,
            ),
        ):
            actual, failures = fine_shape.build_candidate_adaptive_evidence_proposals(
                np.ones((1, 1, 5), dtype=np.float32),
                np.ones((1, 1, 5), dtype=np.float32),
                np.ones((1, 1, 5), dtype=bool),
                np.ones((1, 1, 5), dtype=bool),
                items,
                args,
                object(),
            )

        self.assertEqual(failures, [])
        # Equal evidence quality falls back to stable detector source order.
        # The first trial remains; the second returns to its exact baseline so
        # the final proposal set has no simultaneous adaptive overlap.
        self.assertIs(actual[0], trials[0])
        self.assertIs(actual[1], baselines[1])
        self.assertTrue(actual[0].candidate_adaptive_evidence_used)
        self.assertAlmostEqual(
            actual[0].candidate_adaptive_post_neighbor_overlap,
            0.0,
        )
        self.assertFalse(actual[1].candidate_adaptive_evidence_used)
        self.assertEqual(
            actual[1].candidate_adaptive_stop_reason,
            "post_adaptation_overlap_rollback",
        )
        self.assertAlmostEqual(
            actual[1].candidate_adaptive_post_neighbor_overlap,
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
