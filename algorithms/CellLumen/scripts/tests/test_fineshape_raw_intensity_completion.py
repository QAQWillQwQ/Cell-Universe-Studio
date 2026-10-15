#!/usr/bin/env python3
"""Pure tests for the default-off raw-intensity FineShape completion."""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

import numpy as np


TOOLS = (
    Path(__file__).resolve().parents[2]
    / "config/A549 lung cancer/cell_illuminate_Tuning/tools"
)
sys.path.insert(0, str(TOOLS))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as fine_shape  # noqa: E402


def completion_args(enabled: bool = True) -> argparse.Namespace:
    return argparse.Namespace(
        candidate_raw_intensity_completion_enabled=enabled,
        candidate_raw_intensity_completion_xy_sigma=0.0,
        candidate_raw_intensity_completion_z_sigma=0.0,
        candidate_raw_intensity_completion_prior_scale=1.0,
        candidate_raw_intensity_completion_shell_scale=1.35,
        candidate_raw_intensity_completion_close_radius_pixels=0,
        z_scale=1.0,
    )


def candidate() -> fine_shape.Candidate:
    return fine_shape.Candidate(
        source_index=1,
        name="cell_1",
        row={"name": "cell_1"},
        x=10.0,
        y=10.0,
        z=2.0,
        radius_a=5.0,
        radius_b=5.0,
        radius_c=2.0,
        theta_x=0.0,
        theta_y=0.0,
        theta_z=0.0,
    )


def core_proposal(item: fine_shape.Candidate) -> fine_shape.Proposal:
    roi = fine_shape.Roi(2, 3, 8, 13, 8, 13)
    union = np.zeros(roi.shape, dtype=bool)
    union[0, 1:4, 1:4] = True
    score = np.ones(roi.shape, dtype=np.float32)
    score[union] = 0.2
    return fine_shape.Proposal(
        candidate=item,
        evidence_roi=roi,
        evidence=union.copy(),
        segmentation_roi=roi,
        union=union,
        score=score,
        candidate_axial_seed_fallback_used=False,
        candidate_axial_seed_normal_fraction=0.3,
        candidate_axial_seed_fallback_fraction=0.2,
        candidate_axial_seed_applied_fraction=0.3,
    )


class FineShapeRawIntensityCompletionTest(unittest.TestCase):
    def test_default_off_keeps_proposal_arrays_exact(self) -> None:
        raw = np.full((5, 21, 21), 20, dtype=np.uint8)
        proposal = core_proposal(candidate())
        original_roi = proposal.segmentation_roi
        original_union = proposal.union.copy()
        original_score = proposal.score.copy()

        fine_shape.complete_proposals_from_raw_intensity(
            raw,
            [proposal],
            completion_args(enabled=False),
        )

        self.assertEqual(proposal.segmentation_roi, original_roi)
        np.testing.assert_array_equal(proposal.union, original_union)
        np.testing.assert_array_equal(proposal.score, original_score)
        self.assertEqual(
            proposal.candidate_raw_intensity_completion_method,
            "disabled",
        )

    def test_triangle_histogram_adds_dim_rim_without_deleting_core(self) -> None:
        raw = np.full((5, 21, 21), 20, dtype=np.uint8)
        zz, yy, xx = np.indices(raw.shape)
        physical_radius = np.sqrt(
            ((xx - 10.0) / 5.0) ** 2
            + ((yy - 10.0) / 5.0) ** 2
            + ((zz - 2.0) / 2.0) ** 2
        )
        raw[physical_radius <= 1.0] = 80
        raw[physical_radius <= 0.42] = 200
        item = candidate()
        proposal = core_proposal(item)
        original_global = np.zeros(raw.shape, dtype=bool)
        original_global[proposal.segmentation_roi.slices] = proposal.union
        original_count = int(np.count_nonzero(original_global))

        fine_shape.complete_proposals_from_raw_intensity(
            raw,
            [proposal],
            completion_args(),
        )

        completed_global = np.zeros(raw.shape, dtype=bool)
        completed_global[proposal.segmentation_roi.slices] = proposal.union
        self.assertTrue(np.all(completed_global[original_global]))
        self.assertGreater(np.count_nonzero(completed_global), original_count)
        self.assertTrue(proposal.candidate_raw_intensity_completion_used)
        self.assertGreater(
            proposal.candidate_raw_intensity_completion_added_voxels,
            0,
        )
        self.assertEqual(
            proposal.candidate_raw_intensity_completion_method,
            "triangle_local_histogram",
        )
        _roi, prior, _score = fine_shape.rotated_ellipsoid_upper_bound(
            raw.shape,
            item,
            1.0,
            1.0,
        )
        prior_global = np.zeros(raw.shape, dtype=bool)
        prior_global[_roi.slices] = prior
        self.assertFalse(np.any(completed_global & ~prior_global))

    def test_validation_rejects_shell_inside_completion_prior(self) -> None:
        args = completion_args()
        args.candidate_raw_intensity_completion_shell_scale = 1.0
        with self.assertRaisesRegex(ValueError, "larger than prior scale"):
            fine_shape.validate_candidate_raw_intensity_completion(args)


if __name__ == "__main__":
    unittest.main()
