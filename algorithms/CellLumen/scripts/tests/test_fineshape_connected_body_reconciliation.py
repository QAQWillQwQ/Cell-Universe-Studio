"""One connected bright body must produce one instance.

A seeded watershed can cut an irregular cell into several centers. The existing
reconciler only merged them back when the group looked like a straight elongated
chain, which is why branched and round over splits survived. Grouping by the
connected foreground body asks nothing about shape.
"""

from __future__ import annotations

import argparse
import sys
import types
import unittest
from pathlib import Path

import numpy as np

TOOLS = (
    Path(__file__).resolve().parents[3]
    / "C++/config/A549 lung cancer/cell_illuminate_Tuning/tools"
)
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import prototype_cell_lumen_fine_shape_multi_instance_v1 as fine_shape  # noqa: E402


def proposal(name: str, roi: fine_shape.Roi, body: np.ndarray):
    candidate = types.SimpleNamespace(name=name)
    # evidence_pair_metrics reads the pre bound evidence, which for this scene
    # is the same array as the accepted body.
    return types.SimpleNamespace(
        candidate=candidate,
        segmentation_roi=roi,
        union=body,
        evidence_roi=roi,
        evidence=body,
    )


class ConnectedBodyReconciliationTest(unittest.TestCase):
    def scene(self):
        shape = (3, 12, 30)
        # Two blobs joined by a thin bridge, plus one clearly separate blob.
        left = np.zeros((3, 6, 10), dtype=bool)
        left[1, 1:5, 1:9] = True
        right = np.zeros((3, 6, 10), dtype=bool)
        right[1, 1:5, 0:8] = True
        far = np.zeros((3, 6, 6), dtype=bool)
        far[1, 1:5, 1:5] = True
        return shape, [
            proposal("a", fine_shape.Roi(0, 3, 2, 8, 0, 10), left),
            proposal("b", fine_shape.Roi(0, 3, 2, 8, 8, 18), right),
            proposal("c", fine_shape.Roi(0, 3, 2, 8, 24, 30), far),
        ]

    def test_touching_bodies_share_one_component(self) -> None:
        shape, proposals = self.scene()
        components = fine_shape.connected_body_component_of_each(proposals, shape)
        self.assertEqual(components[0], components[1])
        self.assertNotEqual(components[0], components[2])

    def test_switch_off_keeps_one_group_per_candidate(self) -> None:
        shape, proposals = self.scene()
        args = argparse.Namespace(
            reconciliation_enabled=False,
            reconciliation_apply=False,
            reconciliation_min_evidence_iou=0.95,
            reconciliation_min_evidence_containment=0.98,
            reconciliation_connected_body_enabled=False,
        )
        groups, _rows = fine_shape.reconciliation_groups(proposals, args, shape)
        self.assertEqual(sorted(len(g) for g in groups), [1, 1, 1])

    def test_switch_on_merges_only_the_touching_pair(self) -> None:
        shape, proposals = self.scene()
        args = argparse.Namespace(
            reconciliation_enabled=False,
            reconciliation_apply=True,
            reconciliation_min_evidence_iou=0.95,
            reconciliation_min_evidence_containment=0.98,
            reconciliation_connected_body_enabled=True,
        )
        groups, _rows = fine_shape.reconciliation_groups(proposals, args, shape)
        self.assertEqual(sorted(len(g) for g in groups), [1, 2])


if __name__ == "__main__":
    unittest.main()
