#!/usr/bin/env python3
"""Pure-memory tests for CE FineShape/SEG ordering and YAML translation."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_embryo_seg_in_memory import (  # noqa: E402
    SliceKey,
    evaluate_key_in_memory,
    fine_shape,
    make_fine_shape_args,
    predict_labels_in_memory,
    render_frame_path,
)


class EmbryoSegInMemoryTest(unittest.TestCase):
    def test_prediction_finishes_before_first_gt_read(self) -> None:
        events: list[str] = []

        def predictor(
            _raw_path: Path,
            _cell_csv: Path,
            _config_path: Path,
        ) -> tuple[np.ndarray, list[dict[str, object]]]:
            events.append("prediction-complete")
            labels = np.zeros((3, 5, 6), dtype=np.uint16)
            labels[1, 1:4, 2:5] = 7
            return labels, [{"owned_voxels": 9}]

        def gt_reader(_path: Path) -> np.ndarray:
            events.append("gt-read")
            gt = np.zeros((5, 6), dtype=np.uint16)
            gt[1:4, 2:5] = 99
            return gt

        key = SliceKey(21, 1, Path("man_seg_021_001.tif"))
        metric, _rows = evaluate_key_in_memory(
            key,
            Path("raw.tif"),
            Path("cells.csv"),
            Path("config.yaml"),
            0.5,
            predictor=predictor,
            gt_reader=gt_reader,
        )

        self.assertEqual(events, ["prediction-complete", "gt-read"])
        self.assertEqual(metric.union_dice, 1.0)
        self.assertEqual(metric.object_recall, 1.0)

    def test_current_wrapper_keeps_local_retry_off_and_safe_retry_on(self) -> None:
        config_text = """
fine_topology:
  fineTopologyMultiInstanceEnabled: true
  fineTopologyCompetitiveOwnershipEnabled: true
  fineTopologyCandidateAxialSeedFallbackEnabled: true
  fineTopologyCandidateAxialSeedFallbackFraction: 0.2
  fineTopologyCandidateSafeGeometryFallbackEnabled: true
  fineTopologyCandidateSafeGeometryFallbackScale: 0.6
  fineTopologyZScale: 4.0
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.yaml"
            config_path.write_text(config_text, encoding="utf-8")
            args = make_fine_shape_args(
                Path("raw.tif"),
                Path("cells.csv"),
                config_path,
            )

        self.assertTrue(args.multi_instance_enabled)
        self.assertTrue(args.competitive_ownership_enabled)
        self.assertTrue(args.candidate_axial_seed_fallback_enabled)
        self.assertTrue(args.candidate_safe_geometry_fallback_enabled)
        self.assertFalse(args.candidate_local_evidence_fallback_enabled)
        self.assertEqual(args.z_scale, 4.0)

    def test_boolean_yaml_does_not_accept_string_truthiness(self) -> None:
        config_text = """
fine_topology:
  fineTopologyMultiInstanceEnabled: "true"
  fineTopologyCompetitiveOwnershipEnabled: true
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.yaml"
            config_path.write_text(config_text, encoding="utf-8")
            with self.assertRaisesRegex(TypeError, "must be true or false"):
                make_fine_shape_args(
                    Path("raw.tif"),
                    Path("cells.csv"),
                    config_path,
                )

    def test_relative_base_chain_merges_pavac_and_ce_container_names(self) -> None:
        base_text = """
cell_lumen:
  fineTopologyMultiInstanceEnabled: true
  fineTopologyCompetitiveOwnershipEnabled: true
  fineTopologyCandidateSafeGeometryFallbackEnabled: true
  fineTopologyZScale: 4.0
"""
        child_text = """
base_config: base.yaml
fine_topology:
  fineTopologyCandidateAdaptiveEvidenceControllerEnabled: true
  fineTopologyCandidateAdaptiveEvidenceTargetPriorOccupancy: 0.7
  fineTopologyCandidateRawIntensityCompletionEnabled: true
  fineTopologyCandidateRawIntensityCompletionXYSigma: 1.2
  fineTopologyCandidateRawIntensityCompletionZSigma: 0.6
  fineTopologyCandidateRawIntensityCompletionPriorScale: 1.0
  fineTopologyCandidateRawIntensityCompletionShellScale: 1.35
  fineTopologyCandidateRawIntensityCompletionCloseRadiusPixels: 1
  fineTopologyOwnershipAxialTailTrimEnabled: true
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            base_path = Path(temp_dir) / "base.yaml"
            child_path = Path(temp_dir) / "child.yaml"
            base_path.write_text(base_text, encoding="utf-8")
            child_path.write_text(child_text, encoding="utf-8")
            args = make_fine_shape_args(
                Path("raw.tif"),
                Path("cells.csv"),
                child_path,
            )

        self.assertTrue(args.multi_instance_enabled)
        self.assertTrue(args.competitive_ownership_enabled)
        self.assertTrue(args.candidate_safe_geometry_fallback_enabled)
        self.assertTrue(args.candidate_adaptive_evidence_controller_enabled)
        self.assertTrue(args.candidate_raw_intensity_completion_enabled)
        self.assertEqual(
            args.candidate_adaptive_evidence_target_prior_occupancy,
            0.7,
        )
        self.assertEqual(
            args.candidate_raw_intensity_completion_shell_scale,
            1.35,
        )
        self.assertTrue(args.ownership_axial_tail_trim_enabled)
        self.assertEqual(args.z_scale, 4.0)

    def test_prediction_path_never_calls_an_image_or_npz_writer(self) -> None:
        config_text = """
fine_topology:
  fineTopologyMultiInstanceEnabled: true
  fineTopologyCompetitiveOwnershipEnabled: true
"""
        raw = np.ones((2, 3, 4), dtype=np.float32)
        labels = np.ones(raw.shape, dtype=np.uint16)
        instance_rows = [{"owned_voxels": int(labels.size)}]
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.yaml"
            config_path.write_text(config_text, encoding="utf-8")
            with (
                mock.patch.object(fine_shape.core, "read_tiff", return_value=raw),
                mock.patch.object(
                    fine_shape.core,
                    "local_contrast",
                    return_value=raw,
                ),
                mock.patch.object(
                    fine_shape,
                    "read_candidates",
                    return_value=(["name"], [object()]),
                ),
                mock.patch.object(
                    fine_shape,
                    "prepare_center_only_support",
                    return_value=object(),
                ),
                mock.patch.object(
                    fine_shape,
                    "build_candidate_proposal_with_safe_fallback",
                    return_value=object(),
                ),
                mock.patch.object(
                    fine_shape,
                    "reconciliation_groups",
                    return_value=([[0]], []),
                ),
                mock.patch.object(
                    fine_shape,
                    "assign_ownership",
                    return_value=(labels, labels, instance_rows),
                ),
                mock.patch.object(
                    fine_shape.core,
                    "write_tiff",
                    side_effect=AssertionError("TIFF writer must stay unreachable"),
                ) as tiff_writer,
                mock.patch.object(
                    fine_shape.np,
                    "savez_compressed",
                    side_effect=AssertionError("NPZ writer must stay unreachable"),
                ) as npz_writer,
            ):
                actual, rows = predict_labels_in_memory(
                    Path("raw.tif"),
                    Path("cells.csv"),
                    config_path,
                )

        np.testing.assert_array_equal(actual, labels)
        self.assertEqual(rows, instance_rows)
        tiff_writer.assert_not_called()
        npz_writer.assert_not_called()

    def test_path_template_expands_zero_padded_frame(self) -> None:
        self.assertEqual(
            render_frame_path("/audit/f{frame03}/t{frame}.tif", 7),
            Path("/audit/f007/t7.tif"),
        )


if __name__ == "__main__":
    unittest.main()
