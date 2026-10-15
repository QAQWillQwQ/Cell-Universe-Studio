#!/usr/bin/env python3
"""Synthetic checks for the default-off irregular support sidecar path."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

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


FIELDS = (
    "schema_version", "frame", "z_slices", "rows", "cols", "cell_name",
    "merged_label", "support_voxels", "run_count", "z", "y", "x0", "x1",
)


def candidate(name: str, source_index: int, x: float, y: float) -> fine_shape.Candidate:
    return fine_shape.Candidate(
        source_index=source_index,
        name=name,
        row={"name": name},
        x=x,
        y=y,
        z=1.0,
        radius_a=1.0,
        radius_b=1.0,
        radius_c=1.0,
        theta_x=0.0,
        theta_y=0.0,
        theta_z=0.0,
    )


class IrregularSupportSidecarTests(unittest.TestCase):
    def write_rows(self, rows: list[dict[str, object]]) -> Path:
        temporary = tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w", newline="", encoding="utf-8"
        )
        with temporary:
            writer = csv.DictWriter(temporary, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        return Path(temporary.name)

    @staticmethod
    def row(
        name: str,
        merged_label: int,
        support_voxels: int,
        run_count: int,
        z: int,
        y: int,
        x0: int,
        x1: int,
    ) -> dict[str, object]:
        return {
            "schema_version": fine_shape.IRREGULAR_SUPPORT_SCHEMA,
            "frame": "t000",
            "z_slices": 3,
            "rows": 8,
            "cols": 12,
            "cell_name": name,
            "merged_label": merged_label,
            "support_voxels": support_voxels,
            "run_count": run_count,
            "z": z,
            "y": y,
            "x0": x0,
            "x1": x1,
        }

    def test_curved_support_bypasses_small_ellipsoid_bound(self) -> None:
        rows = [
            self.row("cell_a", 7, 10, 3, 1, 2, 1, 4),
            self.row("cell_a", 7, 10, 3, 1, 3, 4, 7),
            self.row("cell_a", 7, 10, 3, 1, 4, 7, 8),
        ]
        entries = fine_shape.load_irregular_support_sidecar(
            self.write_rows(rows), (3, 8, 12), "t000", {"cell_a"}
        )
        proposal = fine_shape.build_irregular_support_proposal(
            candidate("cell_a", 1, 1.0, 2.0), entries["cell_a"], 1.0
        )
        self.assertTrue(proposal.irregular_support_sidecar_used)
        self.assertEqual(int(np.count_nonzero(proposal.union)), 10)
        # The far end is seven pixels from a radius-one center, proving the
        # sidecar did not silently intersect the body with a PCA ellipsoid.
        self.assertTrue(proposal.union[0, 2, 7])

    def test_bad_bounds_fail_the_complete_sidecar(self) -> None:
        rows = [self.row("cell_a", 7, 3, 1, 1, 2, 10, 12)]
        with self.assertRaisesRegex(ValueError, "outside volume"):
            fine_shape.load_irregular_support_sidecar(
                self.write_rows(rows), (3, 8, 12), "t000", {"cell_a"}
            )

    def test_competitive_ownership_keeps_instances_nonoverlapping(self) -> None:
        rows = [
            self.row("cell_a", 7, 6, 1, 1, 3, 1, 6),
            self.row("cell_b", 8, 6, 1, 1, 3, 5, 10),
        ]
        entries = fine_shape.load_irregular_support_sidecar(
            self.write_rows(rows), (3, 8, 12), "t000", {"cell_a", "cell_b"}
        )
        proposals = [
            fine_shape.build_irregular_support_proposal(
                candidate("cell_a", 1, 2.0, 3.0), entries["cell_a"], 1.0
            ),
            fine_shape.build_irregular_support_proposal(
                candidate("cell_b", 2, 9.0, 3.0), entries["cell_b"], 1.0
            ),
        ]
        labels, _body, metrics = fine_shape.assign_ownership(
            proposals, [[0], [1]], False, (3, 8, 12)
        )
        self.assertEqual(set(np.unique(labels)), {0, 1, 2})
        self.assertTrue(all(int(row["owned_voxels"]) > 0 for row in metrics))
        # Two six-voxel supports overlap on two pixels, but scientific output
        # owns each spatial voxel exactly once.
        self.assertEqual(int(np.count_nonzero(labels)), 10)


if __name__ == "__main__":
    unittest.main()
