from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import (
    InitialStateBuilder,
    _fine_topology_gaussian_blur_xy_without_cv2,
    build_fine_topology_instance_continuous_bound_v3_surface_mesh,
    build_fine_topology_instance_surface_mesh,
    fine_topology_prototype_spec,
    load_fine_topology_continuous_bound_v3_sidecar,
)


def _write_sidecar(
    path: Path,
    evidences: list[np.ndarray],
    rois: np.ndarray,
    geometry: np.ndarray,
    group_label_ids: np.ndarray,
    group_offsets: np.ndarray,
    group_source_positions: np.ndarray,
    **overrides,
) -> None:
    packed_parts = [
        np.packbits(mask.astype(np.uint8).ravel(), bitorder="big")
        for mask in evidences
    ]
    offsets = np.concatenate(
        ([0], np.cumsum([part.size for part in packed_parts], dtype=np.int64))
    )
    payload = {
        "format_version": np.asarray(1, dtype=np.int64),
        "rois": np.asarray(rois, dtype=np.int64),
        "evidence_shapes": np.asarray([mask.shape for mask in evidences], dtype=np.int64),
        "evidence_offsets": offsets,
        "evidence_packed": np.concatenate(packed_parts).astype(np.uint8),
        "geometry": np.asarray(geometry, dtype=np.float64),
        "group_label_ids": np.asarray(group_label_ids, dtype=np.int64),
        "group_offsets": np.asarray(group_offsets, dtype=np.int64),
        "group_source_positions": np.asarray(group_source_positions, dtype=np.int64),
        "z_scale": np.asarray(4.0, dtype=np.float64),
        "upper_bound_scale": np.asarray(1.0, dtype=np.float64),
    }
    payload.update(overrides)
    if int(np.asarray(payload["format_version"])) == 2:
        source_count = len(evidences)
        payload.setdefault(
            "evidence_only_flags", np.zeros(source_count, dtype=np.uint8)
        )
        payload.setdefault(
            "raw_intensity_flags", np.zeros(source_count, dtype=np.uint8)
        )
        payload.setdefault(
            "raw_thresholds", np.full(source_count, np.nan, dtype=np.float64)
        )
        payload.setdefault(
            "raw_backgrounds", np.full(source_count, np.nan, dtype=np.float64)
        )
        payload.setdefault("raw_xy_sigma", np.asarray(0.0, dtype=np.float64))
        payload.setdefault("raw_z_sigma", np.asarray(0.0, dtype=np.float64))
    np.savez_compressed(path, **payload)


def _flat_cap_fraction(vertices: np.ndarray) -> float:
    z = vertices[:, 0]
    return max(
        float(np.mean(np.isclose(z, z.min(), atol=1.0e-5))),
        float(np.mean(np.isclose(z, z.max(), atol=1.0e-5))),
    )


class MultiInstanceContinuousBoundSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_cv2_free_xy_blur_matches_opencv_float_auto_kernel(self) -> None:
        volume = np.zeros((1, 31, 31), dtype=np.float32)
        volume[0, 15, 15] = 1.0

        blurred = _fine_topology_gaussian_blur_xy_without_cv2(volume, 1.2)

        offsets = np.arange(-5, 6, dtype=np.float64)
        kernel = np.exp(-0.5 * np.square(offsets / 1.2))
        kernel /= np.sum(kernel)
        expected = np.zeros_like(volume)
        expected[0, 10:21, 10:21] = np.outer(kernel, kernel).astype(np.float32)
        np.testing.assert_allclose(blurred, expected, rtol=2.0e-7, atol=1.0e-9)
        self.assertAlmostEqual(float(blurred.sum()), 1.0, places=6)

    @staticmethod
    def _two_source_case() -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
        labels = np.zeros((12, 30, 44), dtype=np.uint16)
        labels[3:9, 7:23, 4:23] = 2
        labels[3:9, 7:23, 21:40] = 9

        # Pre-bound evidence is deliberately tall and irregular in XY. The
        # scientific labels above mimic the hard Z clipping that created caps.
        evidence_left = np.ones((10, 16, 19), dtype=bool)
        evidence_right = np.ones((10, 16, 19), dtype=bool)
        evidence_left[:, :2, :3] = False
        evidence_right[:, -3:, -2:] = False
        rois = np.asarray(
            [[1, 11, 7, 23, 4, 23], [1, 11, 7, 23, 21, 40]],
            dtype=np.int64,
        )
        geometry = np.asarray(
            [
                [14.0, 15.0, 6.0, 10.5, 9.0, 13.0, 0.0, 0.0, 0.0],
                [30.0, 15.0, 6.0, 10.5, 9.0, 13.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        return labels, [evidence_left, evidence_right], rois, geometry

    def test_v3_curves_caps_keeps_ids_and_never_builds_cross_label_faces(self) -> None:
        labels, evidences, rois, geometry = self._two_source_case()
        original = labels.copy()
        sidecar = self.directory / "instance_surface_sources_v3.npz"
        _write_sidecar(
            sidecar,
            evidences,
            rois,
            geometry,
            group_label_ids=np.asarray([2, 9]),
            group_offsets=np.asarray([0, 1, 2]),
            group_source_positions=np.asarray([0, 1]),
        )

        direct = build_fine_topology_instance_surface_mesh(
            labels, (0.65, 0.1625, 0.1625)
        )
        v3 = build_fine_topology_instance_continuous_bound_v3_surface_mesh(
            labels,
            (0.65, 0.1625, 0.1625),
            sidecar,
            z_upsample_factor=4,
            interpolation_order=1,
            smoothing_microns=0.08,
        )

        np.testing.assert_array_equal(labels, original)
        self.assertEqual(v3.method, "per_instance_continuous_evidence_pca_bound_v3")
        self.assertEqual(set(np.unique(v3.values)), {2.0, 9.0})
        face_ids = v3.values[v3.faces]
        self.assertTrue(np.all(face_ids == face_ids[:, :1]))
        for label_id in (2, 9):
            direct_vertices = direct.vertices[direct.values == label_id]
            v3_vertices = v3.vertices[v3.values == label_id]
            self.assertLess(
                _flat_cap_fraction(v3_vertices),
                _flat_cap_fraction(direct_vertices) * 0.25,
            )

        # Both analytic fields overlap near x=22. Competition chooses one final
        # ID deterministically, so no triangle interiors may occupy each other.
        label_two_x = v3.vertices[v3.values == 2.0, 2]
        label_nine_x = v3.vertices[v3.values == 9.0, 2]
        self.assertLessEqual(float(label_two_x.max()), float(label_nine_x.max()))

    def test_reconciled_group_uses_all_sources_but_one_final_label(self) -> None:
        labels = np.zeros((12, 26, 38), dtype=np.uint16)
        labels[3:9, 6:20, 5:33] = 7
        evidences = [np.ones((10, 14, 16), dtype=bool) for _ in range(2)]
        rois = np.asarray([[1, 11, 6, 20, 5, 21], [1, 11, 6, 20, 17, 33]])
        geometry = np.asarray(
            [
                [13.0, 13.0, 6.0, 9.0, 8.0, 12.0, 0.0, 0.0, 0.0],
                [25.0, 13.0, 6.0, 9.0, 8.0, 12.0, 0.0, 0.0, 0.0],
            ]
        )
        sidecar = self.directory / "reconciled.npz"
        _write_sidecar(
            sidecar,
            evidences,
            rois,
            geometry,
            group_label_ids=np.asarray([7]),
            group_offsets=np.asarray([0, 2]),
            group_source_positions=np.asarray([0, 1]),
        )
        mesh = build_fine_topology_instance_continuous_bound_v3_surface_mesh(
            labels, (0.65, 0.1625, 0.1625), sidecar
        )
        self.assertEqual(set(np.unique(mesh.values)), {7.0})
        self.assertLess(mesh.vertices[:, 2].min(), 13.0 * 0.1625)
        self.assertGreater(mesh.vertices[:, 2].max(), 25.0 * 0.1625)

    def test_version_two_evidence_only_source_bypasses_pca_shape_gate(self) -> None:
        labels = np.zeros((7, 18, 36), dtype=np.uint16)
        labels[2:5, 7:11, 3:32] = 4
        evidence = np.zeros((5, 8, 32), dtype=bool)
        evidence[1:4, 2:6, 1:30] = True
        roi = np.asarray([[1, 6, 5, 13, 2, 34]])
        # Deliberately tiny PCA radii would clip the long body back to a tile
        # in version one. Version two keeps PCA only as an ownership score.
        geometry = np.asarray(
            [[18.0, 9.0, 3.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0]]
        )
        sidecar = self.directory / "evidence_only_v2.npz"
        _write_sidecar(
            sidecar,
            [evidence],
            roi,
            geometry,
            group_label_ids=np.asarray([4]),
            group_offsets=np.asarray([0, 1]),
            group_source_positions=np.asarray([0]),
            format_version=np.asarray(2, dtype=np.int64),
            evidence_only_flags=np.asarray([1], dtype=np.uint8),
        )
        loaded = load_fine_topology_continuous_bound_v3_sidecar(
            sidecar, labels.shape, (4,)
        )
        self.assertEqual(loaded.format_version, 2)
        np.testing.assert_array_equal(loaded.evidence_only_flags, [True])
        mesh = build_fine_topology_instance_continuous_bound_v3_surface_mesh(
            labels,
            (0.65, 0.1625, 0.1625),
            sidecar,
            z_upsample_factor=8,
            interpolation_order=3,
            smoothing_microns=0.25,
        )
        self.assertEqual(mesh.method, "per_instance_continuous_adaptive_evidence_v4")
        self.assertLess(float(mesh.vertices[:, 2].min()), 5.0 * 0.1625)
        self.assertGreater(float(mesh.vertices[:, 2].max()), 30.0 * 0.1625)

    def test_version_two_raw_intensity_moves_surface_between_sparse_z_slices(self) -> None:
        labels = np.zeros((7, 20, 34), dtype=np.uint16)
        labels[2:5, 6:14, 4:30] = 6
        evidence = np.zeros_like(labels, dtype=bool)
        evidence[2:5, 6:14, 4:30] = True
        roi = np.asarray([[0, 7, 0, 20, 0, 34]])
        geometry = np.asarray(
            [[17.0, 10.0, 3.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0]]
        )
        sidecar = self.directory / "raw_intensity_v2.npz"
        _write_sidecar(
            sidecar,
            [evidence],
            roi,
            geometry,
            group_label_ids=np.asarray([6]),
            group_offsets=np.asarray([0, 1]),
            group_source_positions=np.asarray([0]),
            format_version=np.asarray(2, dtype=np.int64),
            evidence_only_flags=np.asarray([1], dtype=np.uint8),
            raw_intensity_flags=np.asarray([1], dtype=np.uint8),
            raw_thresholds=np.asarray([50.0], dtype=np.float64),
            raw_backgrounds=np.asarray([0.0], dtype=np.float64),
        )

        def raw_with_profile(profile: tuple[float, ...]) -> np.ndarray:
            raw = np.zeros(labels.shape, dtype=np.float32)
            for z, value in enumerate(profile):
                raw[z, 6:14, 4:30] = value
            return raw

        spacing = (0.65, 0.1625, 0.1625)
        early_crossing = build_fine_topology_instance_continuous_bound_v3_surface_mesh(
            labels,
            spacing,
            sidecar,
            raw_intensity=raw_with_profile((0, 40, 80, 100, 80, 40, 0)),
            z_upsample_factor=8,
            interpolation_order=1,
            smoothing_microns=0.0,
        )
        midpoint_crossing = build_fine_topology_instance_continuous_bound_v3_surface_mesh(
            labels,
            spacing,
            sidecar,
            raw_intensity=raw_with_profile((0, 49, 51, 100, 51, 49, 0)),
            z_upsample_factor=8,
            interpolation_order=1,
            smoothing_microns=0.0,
        )
        self.assertEqual(
            early_crossing.method, "per_instance_continuous_raw_intensity_v4"
        )
        self.assertGreater(
            float(midpoint_crossing.vertices[:, 0].min()),
            float(early_crossing.vertices[:, 0].min()) + 0.05 * spacing[0],
        )
        self.assertLess(
            float(midpoint_crossing.vertices[:, 0].max()),
            float(early_crossing.vertices[:, 0].max()) - 0.05 * spacing[0],
        )

    def test_raw_intensity_surface_keeps_weak_center_and_drops_floating_island(self) -> None:
        labels = np.zeros((7, 22, 38), dtype=np.uint16)
        labels[3, 10, 10] = 3
        evidence = np.zeros_like(labels, dtype=bool)
        evidence[3, 9:12, 9:12] = True
        evidence[3, 17:19, 32:34] = True
        raw = np.full(labels.shape, 49.0, dtype=np.float32)
        raw[evidence] = 51.0
        sidecar = self.directory / "weak_raw_center_v2.npz"
        _write_sidecar(
            sidecar,
            [evidence],
            np.asarray([[0, 7, 0, 22, 0, 38]]),
            np.asarray([[10.0, 10.0, 3.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]]),
            group_label_ids=np.asarray([3]),
            group_offsets=np.asarray([0, 1]),
            group_source_positions=np.asarray([0]),
            format_version=np.asarray(2, dtype=np.int64),
            evidence_only_flags=np.asarray([1], dtype=np.uint8),
            raw_intensity_flags=np.asarray([1], dtype=np.uint8),
            raw_thresholds=np.asarray([50.0], dtype=np.float64),
            raw_backgrounds=np.asarray([49.0], dtype=np.float64),
        )
        mesh = build_fine_topology_instance_continuous_bound_v3_surface_mesh(
            labels,
            (0.65, 0.1625, 0.1625),
            sidecar,
            raw_intensity=raw,
            z_upsample_factor=8,
            interpolation_order=3,
            smoothing_microns=0.35,
        )
        self.assertEqual(set(np.unique(mesh.values)), {3.0})
        self.assertLess(float(mesh.vertices[:, 2].max()), 20.0 * 0.1625)

    def test_asymmetric_competitors_share_one_interface_without_crossing(self) -> None:
        labels, evidences, rois, geometry = self._two_source_case()
        # Give the right source a much steeper and smaller PCA field. The
        # ownership boundary must still be represented by one common midpoint,
        # rather than two independently shifted zero crossings.
        geometry[1, 3:6] = (6.0, 5.5, 8.0)
        sidecar = self.directory / "asymmetric.npz"
        _write_sidecar(
            sidecar,
            evidences,
            rois,
            geometry,
            group_label_ids=np.asarray([2, 9]),
            group_offsets=np.asarray([0, 1, 2]),
            group_source_positions=np.asarray([0, 1]),
        )
        mesh = build_fine_topology_instance_continuous_bound_v3_surface_mesh(
            labels,
            (0.65, 0.1625, 0.1625),
            sidecar,
            z_upsample_factor=4,
            smoothing_microns=0.08,
        )
        left_x = mesh.vertices[mesh.values == 2.0, 2]
        right_x = mesh.vertices[mesh.values == 9.0, 2]
        self.assertLessEqual(float(left_x.max()), float(right_x.min()) + 1.0e-5)

    def test_sidecar_rejects_bad_padding_and_incomplete_label_coverage(self) -> None:
        labels, evidences, rois, geometry = self._two_source_case()
        sidecar = self.directory / "bad.npz"
        _write_sidecar(
            sidecar,
            evidences,
            rois,
            geometry,
            group_label_ids=np.asarray([2]),
            group_offsets=np.asarray([0, 2]),
            group_source_positions=np.asarray([0, 1]),
        )
        with self.assertRaisesRegex(ValueError, "cover scientific label IDs"):
            load_fine_topology_continuous_bound_v3_sidecar(
                sidecar, labels.shape, (2, 9)
            )

        bad_offsets = np.asarray([0, 1, 2], dtype=np.int64)
        _write_sidecar(
            sidecar,
            evidences,
            rois,
            geometry,
            group_label_ids=np.asarray([2, 9]),
            group_offsets=np.asarray([0, 1, 2]),
            group_source_positions=np.asarray([0, 1]),
            evidence_offsets=bad_offsets,
        )
        with self.assertRaisesRegex(ValueError, "do not cover evidence_packed"):
            load_fine_topology_continuous_bound_v3_sidecar(
                sidecar, labels.shape, (2, 9)
            )

    def test_v3_yaml_gate_is_default_off_and_requires_v2(self) -> None:
        base = self.directory / "base.yaml"
        base.write_text(
            "cell_lumen:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologySurfaceEnabled: true\n",
            encoding="utf-8",
        )
        self.assertFalse(
            fine_topology_prototype_spec(base).multi_instance_surface_continuous_bound_v3_enabled
        )

        invalid = self.directory / "invalid.yaml"
        invalid.write_text(
            base.read_text(encoding="utf-8")
            + "  fineTopologyMultiInstanceSurfaceContinuousBoundV3Enabled: true\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "requires.*SubvoxelV2Enabled"):
            fine_topology_prototype_spec(invalid)

    def test_v3_gate_forwards_sidecar_flag_and_cleanup_name(self) -> None:
        config = self.directory / "v3.yaml"
        config.write_text(
            "cell_lumen:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologyCompetitiveOwnershipEnabled: true\n"
            "  fineTopologySurfaceEnabled: true\n"
            "  fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled: true\n"
            "  fineTopologyMultiInstanceSurfaceContinuousBoundV3Enabled: true\n",
            encoding="utf-8",
        )
        spec = fine_topology_prototype_spec(config)
        self.assertTrue(spec.multi_instance_surface_continuous_bound_v3_enabled)

        settings = QtCore.QSettings(
            str(self.directory / "settings.ini"), QtCore.QSettings.IniFormat
        )
        editor = InitialStateBuilder(settings=settings)
        try:
            raw = self.directory / "raw.tif"
            cells = self.directory / "cells.csv"
            editor._auto_detect_input_path = raw
            arguments = editor._fine_topology_process_arguments(
                self.directory / "prototype.py",
                cells,
                self.directory / "output",
                spec,
            )
        finally:
            editor.close()
        self.assertEqual(arguments.count("--surface-continuous-bound-v3-sidecar-enabled"), 1)

        source = Path(__file__).parents[1] / "src/celluniverse_napari_app/editor/initial_state_tool.py"
        self.assertIn(
            '"instance_surface_sources_v3.npz"', source.read_text(encoding="utf-8")
        )


if __name__ == "__main__":
    unittest.main()
