#!/usr/bin/env python3
"""Synthetic checks for candidate-local FineShape evidence thresholds."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np


TOOLS_DIR = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "A549 lung cancer"
    / "cell_illuminate_Tuning"
    / "tools"
)
sys.path.insert(0, str(TOOLS_DIR))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as fine_shape  # noqa: E402


def make_args(
    *,
    local_enabled: bool,
    safe_geometry_enabled: bool = False,
):
    argv = [
        "fine_shape",
        "--raw", "unused.tif",
        "--cell-csv", "unused.csv",
        "--output-dir", "unused-output",
        "--multi-instance-enabled",
        "--competitive-ownership-enabled",
    ]
    if local_enabled:
        argv.append("--candidate-local-evidence-fallback-enabled")
    if safe_geometry_enabled:
        argv.append("--candidate-safe-geometry-fallback-enabled")
    with mock.patch.object(sys, "argv", argv):
        args = fine_shape.parse_args()
    args.z_scale = 1.0
    args.upper_bound_scale = 1.0
    return args


def make_candidate() -> fine_shape.Candidate:
    return fine_shape.Candidate(
        source_index=1,
        name="synthetic_cell_001",
        row={"name": "synthetic_cell_001"},
        x=20.0,
        y=30.0,
        z=4.0,
        radius_a=10.0,
        radius_b=9.0,
        radius_c=4.0,
        theta_x=0.0,
        theta_y=0.0,
        theta_z=0.0,
    )


def weak_cell_with_remote_camera_edge():
    """Return one weak connected cell plus a remote percentile-dominating edge."""

    contrast = np.zeros((9, 64, 64), dtype=np.float32)
    for z_index in range(2, 7):
        cv2.circle(contrast[z_index], (20, 30), 7, 0.10, -1)
    # The strong block is deliberately outside the candidate PCA neighborhood.
    # It mimics an acquisition edge that makes frame-global thresholds useless
    # without supplying any evidence inside the weak cell.
    contrast[:, 45:63, 3:30] = 10.0
    positive = contrast[contrast > 0.0]
    low = contrast >= float(np.percentile(positive, 92.0))
    high = contrast >= float(np.percentile(positive, 97.0))
    return contrast.copy(), contrast, low, high


class CandidateLocalEvidenceFallbackTests(unittest.TestCase):
    def test_default_off_preserves_the_original_global_evidence_failure(self) -> None:
        raw, contrast, low, high = weak_cell_with_remote_camera_edge()
        with self.assertRaisesRegex(RuntimeError, "supported membrane"):
            fine_shape.build_candidate_proposal_with_safe_fallback(
                raw,
                contrast,
                low,
                high,
                make_candidate(),
                make_args(local_enabled=False),
            )

    def test_local_threshold_retry_recovers_measured_connected_body(self) -> None:
        raw, contrast, low, high = weak_cell_with_remote_camera_edge()
        proposal = fine_shape.build_candidate_proposal_with_safe_fallback(
            raw,
            contrast,
            low,
            high,
            make_candidate(),
            make_args(local_enabled=True),
        )

        center = (
            4 - proposal.segmentation_roi.z0,
            30 - proposal.segmentation_roi.y0,
            20 - proposal.segmentation_roi.x0,
        )
        self.assertTrue(proposal.candidate_local_evidence_fallback_used)
        self.assertFalse(proposal.candidate_safe_geometry_fallback_used)
        self.assertEqual(
            proposal.candidate_safe_geometry_fallback_confidence,
            "locally_measured",
        )
        self.assertTrue(proposal.union[center])
        self.assertGreater(np.count_nonzero(proposal.union), 100)
        self.assertAlmostEqual(proposal.candidate_local_evidence_low_threshold, 0.10)
        self.assertAlmostEqual(proposal.candidate_local_evidence_high_threshold, 0.10)

    def test_failed_local_measurement_can_reach_separately_enabled_geometry(self) -> None:
        args = make_args(local_enabled=True, safe_geometry_enabled=True)
        known_error = RuntimeError(fine_shape.SUPPORTED_MEMBRANE_EMPTY_ERROR)
        with (
            mock.patch.object(fine_shape, "build_proposal", side_effect=known_error),
            mock.patch.object(
                fine_shape,
                "build_candidate_local_evidence_proposal",
                side_effect=RuntimeError("local evidence stayed empty"),
            ),
        ):
            proposal = fine_shape.build_candidate_proposal_with_safe_fallback(
                np.zeros((9, 64, 64), dtype=np.float32),
                np.zeros((9, 64, 64), dtype=np.float32),
                np.zeros((9, 64, 64), dtype=bool),
                np.zeros((9, 64, 64), dtype=bool),
                make_candidate(),
                args,
            )
        self.assertTrue(proposal.candidate_safe_geometry_fallback_used)
        self.assertIn("local evidence retry", proposal.error)

    def test_local_parameters_are_validated_only_when_switch_is_enabled(self) -> None:
        disabled = make_args(local_enabled=False)
        disabled.candidate_local_evidence_roi_scale = 0.0
        fine_shape.validate_candidate_local_evidence_fallback(disabled)

        invalid_settings = (
            ("candidate_local_evidence_roi_scale", 0.99),
            ("candidate_local_evidence_low_percentile", 90.0),
            ("candidate_local_evidence_high_percentile", 101.0),
            ("candidate_local_evidence_min_positive_voxels", 0),
            ("candidate_local_evidence_min_slice_area_fraction", 0.0),
        )
        for name, value in invalid_settings:
            with self.subTest(name=name, value=value):
                enabled = make_args(local_enabled=True)
                setattr(enabled, name, value)
                with self.assertRaises(ValueError):
                    fine_shape.validate_candidate_local_evidence_fallback(enabled)


if __name__ == "__main__":
    unittest.main()
