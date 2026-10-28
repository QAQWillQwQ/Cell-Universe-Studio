from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np

from celluniverse_napari_app.editor.initial_state_tool import (
    FineTopologySurfaceMesh,
    build_fine_topology_instance_surface_mesh,
)


def _flat_cap_vertex_fraction(mesh: FineTopologySurfaceMesh, label_id: int) -> float:
    """Measure how much of one surface lies on either extreme Z plane."""

    vertices = mesh.vertices[mesh.values == float(label_id)]
    z_coordinates = vertices[:, 0]
    bottom_fraction = float(
        np.mean(np.isclose(z_coordinates, z_coordinates.min(), atol=1.0e-5))
    )
    top_fraction = float(
        np.mean(np.isclose(z_coordinates, z_coordinates.max(), atol=1.0e-5))
    )
    return max(bottom_fraction, top_fraction)


def _horizontal_face_fraction(mesh: FineTopologySurfaceMesh, label_id: int) -> float:
    """Return the fraction of one instance's triangles parallel to XY."""

    face_labels = mesh.values[mesh.faces]
    selected_faces = mesh.faces[np.all(face_labels == float(label_id), axis=1)]
    triangles = mesh.vertices[selected_faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=1)
    axial_fraction = np.abs(normals[:, 0]) / np.maximum(lengths, 1.0e-12)
    return float(np.mean(axial_fraction > 0.999))


class MultiInstanceSubvoxelSurfaceTests(unittest.TestCase):
    @staticmethod
    def _touching_flat_capped_labels() -> np.ndarray:
        """Build two anisotropic cells sharing an ownership boundary."""

        labels = np.zeros((11, 32, 48), dtype=np.uint16)
        z_index, y_index, x_index = np.indices(labels.shape)
        left = (
            (z_index >= 3)
            & (z_index <= 7)
            & (
                np.square((y_index - 16.0) / 10.0)
                + np.square((x_index - 15.0) / 8.0)
                <= 1.0
            )
        )
        right = (
            (z_index >= 3)
            & (z_index <= 7)
            & (
                np.square((y_index - 16.0) / 10.0)
                + np.square((x_index - 30.0) / 8.0)
                <= 1.0
            )
        )
        labels[left] = 2
        # Stable overwrite creates a direct 2/9 voxel boundary in the small
        # overlap region, matching competitive ownership without fusing IDs.
        labels[right] = 9
        return labels

    def test_opt_in_v2_refines_caps_without_mutating_or_fusing_labels(self) -> None:
        labels = self._touching_flat_capped_labels()
        original = labels.copy()
        spacing = (0.65, 0.1625, 0.1625)

        direct = build_fine_topology_instance_surface_mesh(labels, spacing)
        refined = build_fine_topology_instance_surface_mesh(
            labels,
            spacing,
            subvoxel_enabled=True,
            z_upsample_factor=4,
            interpolation_order=1,
            smoothing_microns=0.08,
        )

        np.testing.assert_array_equal(labels, original)
        self.assertEqual(direct.method, "per_instance_direct_binary_marching_cubes")
        self.assertEqual(
            refined.method,
            "per_instance_subvoxel_signed_distance_marching_cubes",
        )
        self.assertEqual(refined.z_upsample_factor, 4)
        self.assertEqual(set(np.unique(refined.values)), {2.0, 9.0})

        # Every triangle must reference vertices from exactly one preserved
        # instance. This catches a future optimization that accidentally meshes
        # the binary union and erases the touching ownership interface.
        refined_face_labels = refined.values[refined.faces]
        self.assertTrue(
            np.all(refined_face_labels == refined_face_labels[:, :1])
        )
        self.assertEqual(set(np.unique(refined_face_labels[:, 0])), {2.0, 9.0})

        for label_id in (2, 9):
            self.assertLess(
                _flat_cap_vertex_fraction(refined, label_id),
                _flat_cap_vertex_fraction(direct, label_id) * 0.25,
            )
            self.assertLess(
                _horizontal_face_fraction(refined, label_id),
                _horizontal_face_fraction(direct, label_id) * 0.25,
            )
            direct_z_levels = np.unique(
                np.round(direct.vertices[direct.values == label_id, 0], decimals=5)
            )
            refined_z_levels = np.unique(
                np.round(refined.vertices[refined.values == label_id, 0], decimals=5)
            )
            self.assertGreater(len(refined_z_levels), len(direct_z_levels) * 4)

    def test_opt_in_v2_is_deterministic(self) -> None:
        labels = self._touching_flat_capped_labels()
        arguments = {
            "subvoxel_enabled": True,
            "z_upsample_factor": 4,
            "interpolation_order": 1,
            "smoothing_microns": 0.08,
        }

        first = build_fine_topology_instance_surface_mesh(
            labels,
            (0.65, 0.1625, 0.1625),
            **arguments,
        )
        second = build_fine_topology_instance_surface_mesh(
            labels,
            (0.65, 0.1625, 0.1625),
            **arguments,
        )

        self.assertEqual(first.method, second.method)
        self.assertEqual(first.z_upsample_factor, second.z_upsample_factor)
        np.testing.assert_array_equal(first.vertices, second.vertices)
        np.testing.assert_array_equal(first.faces, second.faces)
        np.testing.assert_array_equal(first.values, second.values)


if __name__ == "__main__":
    unittest.main()
