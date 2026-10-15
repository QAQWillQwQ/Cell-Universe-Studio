from __future__ import annotations

import inspect
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prototype_ce_shared_marker_watershed_v1 as shared  # noqa: E402


def candidate(index: int, name: str, x: float, y: float = 20.0) -> shared.Candidate:
    return shared.Candidate(
        source_index=index,
        name=name,
        x=x,
        y=y,
        z=2.0,
        radius_a=8.0,
        radius_b=8.0,
        radius_c=8.0,
    )


class SharedMarkerGroupingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shape = (5, 40, 72)
        self.settings = replace(
            shared.SharedMarkerSettings(),
            z_scale=2.0,
            marker_group_distance_radius_ratio=1.5,
            marker_group_line_low_ratio=0.05,
            marker_group_line_median_ratio=0.25,
            marker_group_min_proposal_containment=0.05,
        )

    def evidence_for(
        self,
        candidates: tuple[shared.Candidate, ...],
        foreground: np.ndarray,
        basin_labels: np.ndarray,
    ) -> tuple[shared.CandidateEvidence, ...]:
        result = []
        for item in candidates:
            roi, bound = shared.ellipsoid_bound(
                self.shape, item, self.settings.z_scale,
                self.settings.marker_proposal_scale,
            )
            point = (int(round(item.z)), int(round(item.y)), int(round(item.x)))
            result.append(shared.CandidateEvidence(
                candidate=item,
                roi=roi,
                bound=bound,
                foreground=foreground[roi.slices] & bound,
                basin_id=int(basin_labels[point]),
            ))
        return tuple(result)

    def test_duplicate_markers_merge_but_separate_basin_does_not(self) -> None:
        raw = np.zeros(self.shape, dtype=np.float32)
        foreground = np.zeros(self.shape, dtype=bool)
        basin_labels = np.zeros(self.shape, dtype=np.int32)
        raw[:, 12:29, 10:31] = 0.8
        foreground[:, 12:29, 10:31] = True
        basin_labels[:, 12:29, 10:31] = 1
        raw[:, 12:29, 35:56] = 0.8
        foreground[:, 12:29, 35:56] = True
        basin_labels[:, 12:29, 35:56] = 2
        candidates = (
            candidate(1, "left_a", 18.0),
            candidate(2, "left_b", 23.0),
            candidate(3, "right", 40.0),
        )
        evidence = self.evidence_for(candidates, foreground, basin_labels)

        groups, pair_rows, mapping = shared.build_marker_groups(
            raw, evidence, self.settings
        )

        self.assertEqual(mapping[0], mapping[1])
        self.assertNotEqual(mapping[1], mapping[2])
        self.assertEqual(sorted(index for group in groups for index in group.candidate_indices), [0, 1, 2])
        self.assertTrue(any(row.accepted for row in pair_rows))

    def test_dark_line_valley_rejects_close_markers(self) -> None:
        raw = np.full(self.shape, 0.8, dtype=np.float32)
        foreground = np.ones(self.shape, dtype=bool)
        basin_labels = np.ones(self.shape, dtype=np.int32)
        raw[:, :, 23:27] = 0.0
        candidates = (
            candidate(1, "left", 20.0),
            candidate(2, "right", 29.0),
        )
        evidence = self.evidence_for(candidates, foreground, basin_labels)

        groups, pair_rows, mapping = shared.build_marker_groups(
            raw, evidence, self.settings
        )

        self.assertNotEqual(mapping[0], mapping[1])
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(pair_rows), 1)
        self.assertFalse(pair_rows[0].accepted)
        self.assertEqual(pair_rows[0].reason, "deep_line_valley")

    def test_runtime_predictor_has_no_gt_or_output_argument(self) -> None:
        parameters = inspect.signature(shared.segment_arrays).parameters
        self.assertNotIn("gt", parameters)
        self.assertNotIn("ground_truth", parameters)
        self.assertNotIn("output", parameters)
        self.assertFalse(hasattr(shared, "write_tiff"))

    def test_default_mode_keeps_grouping_diagnostic_only(self) -> None:
        candidates = (
            candidate(1, "a", 18.0),
            candidate(2, "b", 22.0),
        )
        diagnostic = (
            shared.MarkerGroup(1, (0, 1), ("a", "b"), (0,)),
        )
        applied = shared._applied_groups(candidates, diagnostic, False)
        self.assertEqual(len(applied), 2)
        self.assertEqual(
            sorted(index for group in applied for index in group.candidate_indices),
            [0, 1],
        )


class SharedMarkerSmallVolumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Base Anaconda currently contains binary-incompatible SciPy wheels
        # that print a long loader warning before raising.  The reviewed
        # prototype runs in Studio's Napari environment, so avoid importing
        # those known-broken wheels during the dependency-free test pass.
        cls.dependencies_available = "envs/napari" in sys.executable

    def test_every_candidate_has_provenance_marker_and_owned_label(self) -> None:
        if not self.dependencies_available:
            self.skipTest("compatible scipy and scikit-image are unavailable")
        zz, yy, xx = np.indices((5, 48, 64), dtype=np.float32)
        raw = np.full((5, 48, 64), 10.0, dtype=np.float32)
        raw += 180.0 * np.exp(-(
            ((zz - 2.0) / 1.5) ** 2
            + ((yy - 24.0) / 8.0) ** 2
            + ((xx - 22.0) / 9.0) ** 2
        ))
        raw += 180.0 * np.exp(-(
            ((zz - 2.0) / 1.5) ** 2
            + ((yy - 24.0) / 8.0) ** 2
            + ((xx - 47.0) / 8.0) ** 2
        ))
        candidates = (
            candidate(1, "a", 20.0, 24.0),
            candidate(2, "b", 24.0, 24.0),
            candidate(3, "c", 47.0, 24.0),
        )
        settings = replace(
            shared.SharedMarkerSettings(),
            z_scale=2.0,
            foreground_bound_scale=1.5,
            marker_proposal_scale=1.25,
            foreground_close_xy=1,
            max_foreground_voxels=raw.size,
        )

        result = shared.segment_arrays(raw, candidates, settings)

        self.assertEqual(len(result.candidates), 3)
        self.assertEqual(len(result.applied_groups), 3)
        self.assertEqual(len(result.marker_voxels_zyx), 3)
        self.assertEqual(len(result.candidate_to_applied_label), 3)
        self.assertTrue(all(value > 0 for value in result.candidate_to_applied_label))
        self.assertTrue(all(value > 0 for value in result.owned_voxels_by_label))


if __name__ == "__main__":
    unittest.main()
