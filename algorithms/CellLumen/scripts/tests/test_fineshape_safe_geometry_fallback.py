#!/usr/bin/env python3
"""Synthetic checks for the opt-in per-candidate FineShape fallback."""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import cv2


TOOLS_DIR = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "A549 lung cancer"
    / "cell_illuminate_Tuning"
    / "tools"
)
sys.path.insert(0, str(TOOLS_DIR))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as fine_shape  # noqa: E402


def make_candidate(
    name: str = "cell_0001",
    x: float = 8.0,
    y: float = 8.0,
    z: float = 5.0,
    theta_z: float = 0.0,
) -> fine_shape.Candidate:
    return fine_shape.Candidate(
        source_index=1,
        name=name,
        row={"name": name},
        x=x,
        y=y,
        z=z,
        radius_a=4.0,
        radius_b=1.5,
        radius_c=2.0,
        theta_x=0.0,
        theta_y=0.0,
        theta_z=theta_z,
    )


def make_args(enabled: bool = True) -> argparse.Namespace:
    return argparse.Namespace(
        candidate_safe_geometry_fallback_enabled=enabled,
        candidate_safe_geometry_fallback_scale=0.60,
        upper_bound_scale=1.0,
        z_scale=1.0,
        center_body_min_axial_evidence_fraction=0.30,
        candidate_axial_seed_fallback_fraction=0.20,
    )


class SafeGeometryFallbackTests(unittest.TestCase):
    def test_prepared_support_matches_frozen_center_only_body(self) -> None:
        shape = (7, 32, 34)
        contrast = np.zeros(shape, dtype=np.float32)
        low = np.zeros(shape, dtype=bool)
        high = np.zeros(shape, dtype=bool)
        for z_index, x_shift in ((1, -1), (2, 0), (3, 0), (4, 1), (5, 1)):
            cv2.circle(contrast[z_index], (17 + x_shift, 15), 6, 1.0, 1)
            cv2.circle(low[z_index].view(np.uint8), (17 + x_shift, 15), 6, 1, 1)
            cv2.circle(high[z_index].view(np.uint8), (17 + x_shift, 15), 6, 1, 1)
        args = make_args()
        args.center_body_close_radius_pixels = 2
        args.center_body_min_slice_area = 20
        args.center_body_seed_tolerance_pixels = 20.0
        args.center_body_propagation_dilation_pixels = 3
        args.center_body_min_overlap = 0.12
        args.center_body_min_area_ratio = 0.15
        args.center_body_max_area_ratio = 4.0
        args.min_lateral_support_voxels = 2
        args.local_density_radius = 1
        candidate = make_candidate(x=17.0, y=15.0, z=3.0)
        expected = fine_shape.center_only.center_only_body(
            contrast,
            low,
            high,
            center_x=candidate.x,
            center_y=candidate.y,
            center_z=candidate.z,
            close_radius=args.center_body_close_radius_pixels,
            min_slice_area=args.center_body_min_slice_area,
            seed_tolerance=args.center_body_seed_tolerance_pixels,
            propagation_dilation=args.center_body_propagation_dilation_pixels,
            min_overlap=args.center_body_min_overlap,
            min_area_ratio=args.center_body_min_area_ratio,
            max_area_ratio=args.center_body_max_area_ratio,
            min_axial_evidence_fraction=0.30,
            min_lateral_support_voxels=args.min_lateral_support_voxels,
            local_density_radius=args.local_density_radius,
        )
        prepared = fine_shape.prepare_center_only_support(
            contrast, low, high, args
        )
        actual = fine_shape.center_only_body_from_prepared_support(
            contrast,
            prepared,
            candidate,
            args,
            0.30,
        )
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        self.assertEqual(actual[2], expected[2])

    def test_default_off_preserves_candidate_failure(self) -> None:
        args = make_args(enabled=False)
        error = RuntimeError(fine_shape.SUPPORTED_MEMBRANE_EMPTY_ERROR)
        with mock.patch.object(fine_shape, "build_proposal", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "supported membrane"):
                fine_shape.build_candidate_proposal_with_safe_fallback(
                    np.ones((12, 20, 20), dtype=np.float32),
                    np.ones((12, 20, 20), dtype=np.float32),
                    np.ones((12, 20, 20), dtype=bool),
                    np.ones((12, 20, 20), dtype=bool),
                    make_candidate(),
                    args,
                )

    def test_known_failures_become_low_confidence_centered_proposals(self) -> None:
        errors = (
            fine_shape.SUPPORTED_MEMBRANE_EMPTY_ERROR,
            fine_shape.AXIAL_EVIDENCE_GATE_EMPTY_ERROR,
            *sorted(fine_shape.ROTATED_BOUND_EMPTY_ERRORS),
        )
        raw = np.ones((12, 20, 20), dtype=np.float32)
        candidate = make_candidate()
        for message in errors:
            with self.subTest(message=message):
                with mock.patch.object(
                    fine_shape,
                    "build_proposal",
                    side_effect=RuntimeError(message),
                ):
                    proposal = fine_shape.build_candidate_proposal_with_safe_fallback(
                        raw,
                        raw,
                        raw > 0,
                        raw > 0,
                        candidate,
                        make_args(),
                    )
                local_center = (
                    round(candidate.z) - proposal.segmentation_roi.z0,
                    round(candidate.y) - proposal.segmentation_roi.y0,
                    round(candidate.x) - proposal.segmentation_roi.x0,
                )
                self.assertTrue(proposal.union[local_center])
                self.assertEqual(proposal.score[local_center], -1.0)
                self.assertTrue(proposal.candidate_safe_geometry_fallback_used)
                self.assertEqual(
                    proposal.candidate_safe_geometry_fallback_confidence, "low"
                )
                self.assertEqual(
                    proposal.candidate_safe_geometry_fallback_reason, message
                )

    def test_unknown_failure_is_never_hidden(self) -> None:
        with mock.patch.object(
            fine_shape,
            "build_proposal",
            side_effect=RuntimeError("unexpected implementation failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "unexpected implementation"):
                raw = np.ones((12, 20, 20), dtype=np.float32)
                fine_shape.build_candidate_proposal_with_safe_fallback(
                    raw,
                    raw,
                    raw > 0,
                    raw > 0,
                    make_candidate(),
                    make_args(),
                )

    def test_fallback_respects_pca_rotation_and_tiff_clipping(self) -> None:
        unrotated = fine_shape.build_candidate_safe_geometry_fallback(
            (12, 20, 20),
            make_candidate(x=1.0, theta_z=0.0),
            fine_shape.SUPPORTED_MEMBRANE_EMPTY_ERROR,
            make_args(),
        )
        rotated = fine_shape.build_candidate_safe_geometry_fallback(
            (12, 20, 20),
            make_candidate(x=1.0, theta_z=np.pi / 2.0),
            fine_shape.SUPPORTED_MEMBRANE_EMPTY_ERROR,
            make_args(),
        )

        def lateral_spans(proposal: fine_shape.Proposal) -> tuple[int, int]:
            _z, y, x = np.nonzero(proposal.union)
            return int(np.ptp(y)), int(np.ptp(x))

        unrotated_y, unrotated_x = lateral_spans(unrotated)
        rotated_y, rotated_x = lateral_spans(rotated)
        self.assertGreater(unrotated_x, unrotated_y)
        self.assertGreater(rotated_y, rotated_x)
        self.assertEqual(unrotated.segmentation_roi.x0, 0)
        self.assertEqual(rotated.segmentation_roi.x0, 0)

    def test_ownership_keeps_overlapping_fallback_candidates_nonempty(self) -> None:
        args = make_args()
        first = fine_shape.build_candidate_safe_geometry_fallback(
            (12, 20, 20),
            make_candidate(name="cell_0001", x=8.0),
            fine_shape.SUPPORTED_MEMBRANE_EMPTY_ERROR,
            args,
        )
        second_candidate = make_candidate(name="cell_0002", x=8.25)
        second_candidate = fine_shape.Candidate(
            **{**second_candidate.__dict__, "source_index": 2}
        )
        second = fine_shape.build_candidate_safe_geometry_fallback(
            (12, 20, 20),
            second_candidate,
            fine_shape.AXIAL_EVIDENCE_GATE_EMPTY_ERROR,
            args,
        )
        labels, _body_labels, rows = fine_shape.assign_ownership(
            [first, second],
            [[0], [1]],
            False,
            (12, 20, 20),
        )
        self.assertGreater(np.count_nonzero(labels == 1), 0)
        self.assertGreater(np.count_nonzero(labels == 2), 0)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["ownership_anchor_reserved"] == 1 for row in rows))
        self.assertTrue(all(row["candidate_safe_geometry_fallback_used"] == 1 for row in rows))
        self.assertTrue(all(row["owned_voxels"] > 0 for row in rows))
        self.assertEqual(
            [int(row["owned_voxels"]) for row in rows],
            [int(np.count_nonzero(labels == label_id)) for label_id in (1, 2)],
        )

    def test_fallback_scale_validation_only_applies_when_enabled(self) -> None:
        disabled = make_args(enabled=False)
        disabled.candidate_safe_geometry_fallback_scale = 0.0
        fine_shape.validate_candidate_safe_geometry_fallback(disabled)

        enabled = make_args(enabled=True)
        enabled.candidate_safe_geometry_fallback_scale = 0.0
        with self.assertRaisesRegex(ValueError, "must be finite"):
            fine_shape.validate_candidate_safe_geometry_fallback(enabled)

    def test_audit_no_output_flag_defaults_off(self) -> None:
        # Required path values are supplied only to exercise parser defaults;
        # the no-output audit test never opens them or creates any product.
        with mock.patch.object(sys, "argv", [
                "fine_shape",
                "--raw", "unused.tif",
                "--cell-csv", "unused.csv",
                "--output-dir", "unused-output",
            ]):
            args = fine_shape.parse_args()
        self.assertFalse(args.audit_no_output)


if __name__ == "__main__":
    unittest.main()
