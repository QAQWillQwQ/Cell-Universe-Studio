#!/usr/bin/env python3
"""Focused synthetic checks for the opt-in per-candidate axial seed retry."""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


TOOLS_DIR = (
    Path(__file__).resolve().parents[1]
    / "config"
    / "A549 lung cancer"
    / "cell_illuminate_Tuning"
    / "tools"
)
sys.path.insert(0, str(TOOLS_DIR))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as multi  # noqa: E402


def candidate(
    x: float = 4.0,
    y: float = 4.0,
    z: float = 2.0,
) -> multi.Candidate:
    return multi.Candidate(
        source_index=1,
        name="synthetic_cell",
        row={},
        x=x,
        y=y,
        z=z,
        radius_a=3.0,
        radius_b=3.0,
        radius_c=2.0,
        theta_x=0.0,
        theta_y=0.0,
        theta_z=0.0,
    )


def fallback_args(*, enabled: bool, normal: float = 0.30, fallback: float = 0.20):
    return argparse.Namespace(
        candidate_axial_seed_fallback_enabled=enabled,
        candidate_axial_seed_fallback_fraction=fallback,
        center_body_min_axial_evidence_fraction=normal,
        center_body_close_radius_pixels=2,
        center_body_min_slice_area=20,
        center_body_seed_tolerance_pixels=20.0,
        center_body_propagation_dilation_pixels=3,
        center_body_min_overlap=0.12,
        center_body_min_area_ratio=0.15,
        center_body_max_area_ratio=4.0,
        min_lateral_support_voxels=2,
        local_density_radius=1,
    )


class CandidateAxialSeedFallbackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.volume = np.zeros((5, 9, 9), dtype=np.float32)
        self.mask = np.zeros_like(self.volume, dtype=bool)
        self.mask[2, 3:6, 3:6] = True

    def test_default_off_preserves_exact_empty_gate_failure(self) -> None:
        with mock.patch.object(
            multi.center_only,
            "center_only_body",
            side_effect=RuntimeError(multi.AXIAL_EVIDENCE_GATE_EMPTY_ERROR),
        ) as body:
            with self.assertRaisesRegex(RuntimeError, "axial evidence gate"):
                multi.center_only_body_with_candidate_axial_seed_fallback(
                    self.volume,
                    self.mask,
                    self.mask,
                    candidate(),
                    fallback_args(enabled=False),
                )
        self.assertEqual(body.call_count, 1)

    def test_exact_empty_gate_retries_once_with_fallback_fraction(self) -> None:
        axial = np.asarray([0.0, 0.4, 1.0, 0.4, 0.0], dtype=np.float32)
        metrics = [{"z": 2, "retained": 1}]
        with mock.patch.object(
            multi.center_only,
            "center_only_body",
            side_effect=[
                RuntimeError(multi.AXIAL_EVIDENCE_GATE_EMPTY_ERROR),
                (self.mask.copy(), axial, metrics),
            ],
        ) as body:
            result = multi.center_only_body_with_candidate_axial_seed_fallback(
                self.volume,
                self.mask,
                self.mask,
                candidate(),
                fallback_args(enabled=True),
            )

        self.assertTrue(result[3])
        self.assertEqual(result[4], 0.20)
        self.assertEqual(body.call_count, 2)
        self.assertEqual(
            body.call_args_list[0].kwargs["min_axial_evidence_fraction"],
            0.30,
        )
        self.assertEqual(
            body.call_args_list[1].kwargs["min_axial_evidence_fraction"],
            0.20,
        )

    def test_synthetic_dim_center_slice_uses_real_center_body_retry(self) -> None:
        contrast = np.zeros((5, 17, 17), dtype=np.float32)
        support = np.zeros_like(contrast, dtype=bool)
        support[1:4, 5:12, 5:12] = True
        contrast[1, 5:12, 5:12] = 1.0
        contrast[2, 5:12, 5:12] = 0.21
        contrast[3, 5:12, 5:12] = 0.25

        body, _axial, _metrics, used, applied = (
            multi.center_only_body_with_candidate_axial_seed_fallback(
                contrast,
                support,
                support,
                candidate(x=8.0, y=8.0),
                fallback_args(enabled=True),
            )
        )

        self.assertTrue(used)
        self.assertEqual(applied, 0.20)
        self.assertGreater(int(np.count_nonzero(body)), 0)
        self.assertTrue(np.any(body[2]))

    def test_other_candidate_failure_is_never_retried(self) -> None:
        with mock.patch.object(
            multi.center_only,
            "center_only_body",
            side_effect=RuntimeError("supported membrane missing"),
        ) as body:
            with self.assertRaisesRegex(RuntimeError, "supported membrane missing"):
                multi.center_only_body_with_candidate_axial_seed_fallback(
                    self.volume,
                    self.mask,
                    self.mask,
                    candidate(),
                    fallback_args(enabled=True),
                )
        self.assertEqual(body.call_count, 1)

    def test_failed_retry_still_propagates_candidate_failure(self) -> None:
        with mock.patch.object(
            multi.center_only,
            "center_only_body",
            side_effect=[
                RuntimeError(multi.AXIAL_EVIDENCE_GATE_EMPTY_ERROR),
                RuntimeError(multi.AXIAL_EVIDENCE_GATE_EMPTY_ERROR),
            ],
        ) as body:
            with self.assertRaisesRegex(RuntimeError, "axial evidence gate"):
                multi.center_only_body_with_candidate_axial_seed_fallback(
                    self.volume,
                    self.mask,
                    self.mask,
                    candidate(),
                    fallback_args(enabled=True),
                )
        self.assertEqual(body.call_count, 2)

    def test_enabled_fraction_must_be_finite_and_lower_than_normal(self) -> None:
        for invalid in (-0.01, 0.30, 0.31, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "recommended Pavac"):
                    multi.validate_candidate_axial_seed_fallback(
                        fallback_args(enabled=True, fallback=invalid)
                    )

    def test_v3_sidecar_preserves_sparse_evidence_and_reconciliation_groups(self) -> None:
        args = fallback_args(enabled=False)
        args.z_scale = 4.0
        args.upper_bound_scale = 1.0
        proposals = []
        for index, label_mask in enumerate((self.mask, np.roll(self.mask, 1, axis=2))):
            roi, evidence = multi.crop_nonzero(label_mask)
            shape = evidence.shape
            proposals.append(
                multi.Proposal(
                    candidate=candidate(x=4.0 + index),
                    evidence_roi=roi,
                    evidence=evidence,
                    segmentation_roi=roi,
                    upper_bound=np.ones(shape, dtype=bool),
                    body=evidence.copy(),
                    union=evidence.copy(),
                    score=np.zeros(shape, dtype=np.float32),
                    candidate_axial_seed_fallback_used=False,
                    candidate_axial_seed_normal_fraction=0.30,
                    candidate_axial_seed_fallback_fraction=0.20,
                    candidate_axial_seed_applied_fraction=0.30,
                )
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "surface_v3.npz"
            multi.write_continuous_bound_v3_sidecar(
                path,
                proposals,
                [[0, 1]],
                True,
                args,
            )
            with np.load(path, allow_pickle=False) as sidecar:
                self.assertEqual(int(sidecar["format_version"]), 1)
                self.assertEqual(sidecar["geometry"].shape, (2, 9))
                np.testing.assert_array_equal(sidecar["group_label_ids"], [1])
                np.testing.assert_array_equal(sidecar["group_offsets"], [0, 2])
                np.testing.assert_array_equal(
                    sidecar["group_source_positions"],
                    [0, 1],
                )
                for source, proposal in enumerate(proposals):
                    start = int(sidecar["evidence_offsets"][source])
                    stop = int(sidecar["evidence_offsets"][source + 1])
                    size = int(np.prod(sidecar["evidence_shapes"][source]))
                    decoded = np.unpackbits(
                        sidecar["evidence_packed"][start:stop],
                        bitorder="big",
                    )[:size]
                    np.testing.assert_array_equal(
                        decoded.reshape(proposal.evidence.shape).astype(bool),
                        proposal.evidence,
                    )


if __name__ == "__main__":
    unittest.main()
