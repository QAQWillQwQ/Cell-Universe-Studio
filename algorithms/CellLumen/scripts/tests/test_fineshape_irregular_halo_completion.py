#!/usr/bin/env python3
"""Synthetic checks for adaptive irregular support and axial halo completion."""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


TOOLS = (
    Path(__file__).resolve().parents[2]
    / "config/A549 lung cancer/cell_illuminate_Tuning/tools"
)
sys.path.insert(0, str(TOOLS))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as fine_shape  # noqa: E402


def args(enabled: bool) -> argparse.Namespace:
    return argparse.Namespace(
        irregular_support_halo_completion_enabled=enabled,
        candidate_raw_intensity_completion_xy_sigma=0.0,
        candidate_raw_intensity_completion_z_sigma=0.0,
        candidate_raw_intensity_completion_close_radius_pixels=0,
        z_scale=4.0,
    )


def curved_proposal() -> fine_shape.Proposal:
    item = fine_shape.Candidate(
        source_index=1,
        name="curved_cell",
        row={"name": "curved_cell"},
        x=19.0,
        y=15.0,
        z=3.0,
        radius_a=1.0,
        radius_b=1.0,
        radius_c=1.0,
        theta_x=0.0,
        theta_y=0.0,
        theta_z=0.0,
    )
    roi = fine_shape.Roi(3, 4, 10, 21, 5, 34)
    core = np.zeros(roi.shape, dtype=bool)
    points = []
    for x in range(2, 27):
        y = int(round(5.0 + 2.0 * np.sin(float(x) / 5.0)))
        points.append((y, x))
        core[0, y, x] = True
    core[0] = cv2.dilate(core[0].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    score = np.full(roi.shape, np.inf, dtype=np.float32)
    score[core] = -2.0
    return fine_shape.Proposal(
        candidate=item,
        evidence_roi=roi,
        evidence=core.copy(),
        segmentation_roi=roi,
        union=core,
        score=score,
        candidate_axial_seed_fallback_used=False,
        candidate_axial_seed_normal_fraction=0.3,
        candidate_axial_seed_fallback_fraction=0.2,
        candidate_axial_seed_applied_fraction=0.3,
        irregular_support_sidecar_used=True,
        irregular_support_merged_label=9,
    )


def curved_raw(proposal: fine_shape.Proposal) -> np.ndarray:
    raw = np.full((7, 31, 41), 20, dtype=np.uint16)
    core_global = np.zeros(raw.shape, dtype=bool)
    core_global[proposal.segmentation_roi.slices] = proposal.union
    for z in (2, 3, 4):
        source = core_global[3].astype(np.uint8)
        halo = cv2.dilate(source, np.ones((5, 5), np.uint8)).astype(bool)
        raw[z, halo] = 65 if z != 3 else 90
    raw[core_global] = 210
    # A disconnected bright acquisition speck must never join the cell.
    raw[1, 2:4, 37:39] = 240
    return raw


class FineShapeIrregularHaloCompletionTests(unittest.TestCase):
    def test_default_off_keeps_support_exact(self) -> None:
        proposal = curved_proposal()
        raw = curved_raw(proposal)
        original_roi = proposal.segmentation_roi
        original = proposal.union.copy()
        fine_shape.complete_irregular_support_halos_from_raw_intensity(
            raw, [proposal], args(False)
        )
        self.assertEqual(proposal.segmentation_roi, original_roi)
        np.testing.assert_array_equal(proposal.union, original)
        self.assertEqual(proposal.irregular_support_halo_completion_method, "disabled")

    def test_curved_halo_and_supported_z_layers_grow_without_ellipsoid_gate(self) -> None:
        proposal = curved_proposal()
        raw = curved_raw(proposal)
        original_voxels = int(np.count_nonzero(proposal.union))
        fine_shape.complete_irregular_support_halos_from_raw_intensity(
            raw, [proposal], args(True)
        )
        self.assertTrue(proposal.irregular_support_halo_completion_used)
        self.assertGreater(np.count_nonzero(proposal.union), original_voxels)
        self.assertEqual(proposal.irregular_support_halo_completion_original_z_slices, 1)
        self.assertEqual(proposal.irregular_support_halo_completion_final_z_slices, 3)
        self.assertLessEqual(proposal.evidence_roi.z0, proposal.segmentation_roi.z0)
        self.assertGreaterEqual(proposal.evidence_roi.z1, proposal.segmentation_roi.z1)
        self.assertLessEqual(proposal.evidence_roi.y0, proposal.segmentation_roi.y0)
        self.assertGreaterEqual(proposal.evidence_roi.y1, proposal.segmentation_roi.y1)
        self.assertLessEqual(proposal.evidence_roi.x0, proposal.segmentation_roi.x0)
        self.assertGreaterEqual(proposal.evidence_roi.x1, proposal.segmentation_roi.x1)
        self.assertEqual(proposal.evidence.shape, proposal.evidence_roi.shape)
        # The display operand deliberately retains a local negative/background
        # shell around the compact scientific body. This lets Studio place a
        # raw-intensity zero crossing away from an artificial ROI face.
        self.assertGreater(proposal.evidence.size, proposal.union.size)
        self.assertFalse(np.all(proposal.evidence))
        # The curved support extends much farther than the radius-one PCA prior.
        global_mask = np.zeros(raw.shape, dtype=bool)
        global_mask[proposal.segmentation_roi.slices] = proposal.union
        self.assertTrue(global_mask[3, 15, 31])
        self.assertFalse(global_mask[1, 2, 37])

    def test_background_gap_stops_connected_growth(self) -> None:
        proposal = curved_proposal()
        raw = curved_raw(proposal)
        raw[3, 15, 38:40] = 180
        fine_shape.complete_irregular_support_halos_from_raw_intensity(
            raw, [proposal], args(True)
        )
        global_mask = np.zeros(raw.shape, dtype=bool)
        global_mask[proposal.segmentation_roi.slices] = proposal.union
        self.assertFalse(np.any(global_mask[3, 15, 38:40]))


if __name__ == "__main__":
    unittest.main()
