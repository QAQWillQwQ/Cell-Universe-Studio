"""One degenerate instance must not remove every other body from the frame.

A crowded late frame can leave a single instance whose continuous field is
entirely non-positive. The builder used to raise for that instance, which
returned zero triangles for the whole frame and made the viewer fall back to
drawing only Cell Lumen shells.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from celluniverse_napari_app.editor.initial_state_tool import (
    build_fine_topology_instance_continuous_bound_v3_surface_mesh,
)


def write_sidecar(path: Path, shape: tuple[int, int, int], evidences: list[np.ndarray]) -> None:
    packed = [np.packbits(e.astype(np.uint8).reshape(-1), bitorder="big") for e in evidences]
    offsets = np.zeros(len(packed) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([p.size for p in packed], dtype=np.int64)
    np.savez_compressed(
        path,
        format_version=np.asarray(1, dtype=np.int32),
        rois=np.asarray([[0, shape[0], 0, shape[1], 0, shape[2]]] * len(evidences), dtype=np.int32),
        evidence_shapes=np.asarray([e.shape for e in evidences], dtype=np.int32),
        evidence_offsets=offsets,
        evidence_packed=np.concatenate(packed).astype(np.uint8),
        geometry=np.asarray(
            [[8.0, 8.0, 3.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0],
             [22.0, 8.0, 3.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0]],
            dtype=np.float64,
        ),
        group_label_ids=np.arange(1, len(evidences) + 1, dtype=np.int32),
        group_offsets=np.arange(len(evidences) + 1, dtype=np.int64),
        group_source_positions=np.arange(len(evidences), dtype=np.int32),
        z_scale=np.asarray(2.0, dtype=np.float64),
        upper_bound_scale=np.asarray(1.0, dtype=np.float64),
    )


class DegenerateInstanceTest(unittest.TestCase):
    def build(self) -> tuple[np.ndarray, Path]:
        shape = (7, 16, 32)
        labels = np.zeros(shape, dtype=np.int32)
        labels[2:5, 5:11, 5:11] = 1
        # The second instance owns voxels but its evidence is empty, so its
        # continuous field can never become positive.
        labels[3, 7:9, 21:23] = 2
        healthy = np.zeros(shape, dtype=bool)
        healthy[2:5, 5:11, 5:11] = True
        degenerate = np.zeros(shape, dtype=bool)
        workspace = Path(tempfile.mkdtemp(prefix="v3_degenerate_"))
        sidecar = workspace / "sources.npz"
        write_sidecar(sidecar, shape, [healthy, degenerate])
        return labels, sidecar

    def test_healthy_instance_still_renders(self) -> None:
        labels, sidecar = self.build()
        mesh = build_fine_topology_instance_continuous_bound_v3_surface_mesh(
            labels, (1.0, 0.5, 0.5), sidecar, z_upsample_factor=2
        )
        faces = np.asarray(mesh.faces)
        values = np.asarray(mesh.values)
        self.assertGreater(faces.shape[0], 0)
        self.assertIn(1.0, set(values.tolist()))
        self.assertNotIn(2.0, set(values.tolist()))

    def test_every_instance_degenerate_is_still_an_error(self) -> None:
        shape = (7, 16, 32)
        labels = np.zeros(shape, dtype=np.int32)
        labels[3, 7:9, 5:7] = 1
        labels[3, 7:9, 21:23] = 2
        empty = np.zeros(shape, dtype=bool)
        workspace = Path(tempfile.mkdtemp(prefix="v3_all_degenerate_"))
        sidecar = workspace / "sources.npz"
        write_sidecar(sidecar, shape, [empty, empty])
        with self.assertRaises(ValueError):
            build_fine_topology_instance_continuous_bound_v3_surface_mesh(
                labels, (1.0, 0.5, 0.5), sidecar, z_upsample_factor=2
            )


if __name__ == "__main__":
    unittest.main()
