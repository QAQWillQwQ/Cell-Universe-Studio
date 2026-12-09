from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from scipy.spatial.transform import Rotation

from celluniverse_napari_app.core.geometry import recalibrate_raw_ellipsoid, rotation_matrix_to_euler
from celluniverse_napari_app.algorithms.output_calibration import record_reconciled_calibration
from celluniverse_napari_app.editor.initial_state_tool import (
    InitialStateBuilder,
    _csv_row_z_scale,
    fine_topology_prototype_spec,
    result_cells_from_csv_for_sequence,
)


def raw_tensor(axes, angles, scale):
    """Independent SciPy rotation convention, in raw TIFF coordinates."""
    basis = Rotation.from_euler("xyz", angles).as_matrix()
    transform = np.diag([1.0, 1.0, 1.0 / scale]) @ basis
    physical_axes = np.asarray(axes) * [1.0, 1.0, scale]
    return transform @ np.diag(physical_axes ** 2) @ transform.T


class EllipsoidCalibrationTests(unittest.TestCase):
    def test_nearly_vertical_ellipsoid_preserves_orientation(self):
        for direction in (-1., 1.):
            for distance in (0., 1e-12, 5e-8, 2e-7):
                with self.subTest(direction=direction, distance=distance):
                    pitch = direction * (np.pi / 2 - distance)
                    expected = Rotation.from_euler("xyz", [.37, pitch, .81]).as_matrix()
                    recovered = Rotation.from_euler("xyz", rotation_matrix_to_euler(expected)).as_matrix()
                    np.testing.assert_allclose(recovered, expected, rtol=0., atol=2e-14)

    def test_rotated_shape_preserved_between_display_scales(self):
        axes, angles = (12.0, 8.0, 2.5), (0.6, -0.8, 1.1)
        expected = raw_tensor(axes, angles, 7.0)
        for target in (1.0, 3.987730061349694, 4.0, 7.0):
            with self.subTest(target=target):
                converted = recalibrate_raw_ellipsoid(*axes, *angles, 7.0, target)
                np.testing.assert_allclose(raw_tensor(converted[:3], converted[3:], target), expected, atol=1e-11)

    def test_already_equivalent_geometry_keeps_original_fields(self):
        unrotated = (12.0, 8.0, 2.5, 0.0, 0.0, 0.0)
        self.assertEqual(recalibrate_raw_ellipsoid(*unrotated, 7.0, 4.0), unrotated)
        rotated = (12.0, 8.0, 2.5, 0.6, -0.8, 1.1)
        self.assertEqual(recalibrate_raw_ellipsoid(*rotated, 7.0, 7.0), rotated)

    def test_invalid_geometry_is_rejected(self):
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                recalibrate_raw_ellipsoid(12, 8, 2, 0, 0, 0, bad, 4)

    def test_missing_calibration_uses_consistent_review_evidence(self):
        row = dict(z="120.000000", displayZ="30.000000", cRadius="18.000000", displayCRadius="4.500000")
        self.assertEqual(_csv_row_z_scale(row, 7, (4, 7)), 4)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            _csv_row_z_scale(dict(row, cRadius="31.500000"), 7, (4, 7))
        # A raw-z CSV lacking the explicit review radius pair is not evidence.
        self.assertEqual(_csv_row_z_scale(dict(z="120", displayZ="30"), 7), 7)

    def test_mixed_saved_calibrations_survive_import_and_save(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mixed.csv"
            rows = []
            expected = []
            for i, scale in enumerate((7.0, 4.0)):
                rows.append(dict(file="t001.tif", name=f"cell{i}", x="12", y="15", z=str(10 * scale),
                                 aRadius="12", bRadius="8", cRadius=str(2.5 * scale), displayZ="10", displayCRadius="2.5",
                                 theta_x="0.6", theta_y="-0.8", theta_z="1.1",
                                 voxel_size_x="1", voxel_size_y="1", voxel_size_z=str(scale)))
                expected.append(raw_tensor((12, 8, 2.5), (.6, -.8, 1.1), scale))
            def write(values):
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(values)
            write(rows)
            volumes = [Path("SPIMA_t001.tif")]
            cells = [cell for _, cell in result_cells_from_csv_for_sequence(path, volumes, 4)]
            editor = SimpleNamespace(z_display_scale=lambda: 4, volume_paths=volumes,
                                     _format_gallery_csv_number=InitialStateBuilder._format_gallery_csv_number,
                                     _updated_gallery_lineage_fields=lambda cell, row, fields: row)
            saved = []
            for cell, row, tensor in zip(cells, rows, expected):
                self.assertEqual((cell.x, cell.y, cell.z), (12, 15, 10))
                np.testing.assert_allclose(raw_tensor((cell.a, cell.b, cell.c),
                    (cell.theta_x, cell.theta_y, cell.theta_z), 4), tensor, atol=1e-10)
                saved.append(InitialStateBuilder._updated_gallery_source_row(editor, cell, row, list(row)))
            write(saved)
            restored = [cell for _, cell in result_cells_from_csv_for_sequence(path, volumes, 7)]
            for cell, tensor in zip(restored, expected):
                np.testing.assert_allclose(raw_tensor((cell.a, cell.b, cell.c),
                    (cell.theta_x, cell.theta_y, cell.theta_z), 7), tensor, rtol=2e-6, atol=2e-5)


class NativeOutputCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.csv = self.root / "cells.csv"
        self.csv.write_text("name,x,y,z\ncell,1,2,3\n")

    def parse(self, receipt=None, output=""):
        editor = SimpleNamespace(_auto_ml_receipt=receipt, _auto_detect_csv=self.csv,
                                 _auto_process_output_text=output)
        return InitialStateBuilder._native_output_z_scale(editor, self.csv)

    def receipt(self):
        request = dict(raw=str(self.root / "raw.tif"), checkpoint_sha256="model", physical_z_scale=4)
        (self.root / "native_request.json").write_text(json.dumps(request))
        return dict(status="applied", evidence_valid=True, output_csv=str(self.csv),
                    output_csv_sha256=hashlib.sha256(self.csv.read_bytes()).hexdigest(),
                    raw=request["raw"], checkpoint_sha256="model", evidence_dir=str(self.root))

    def test_applied_ml_uses_verified_execution_scale(self):
        receipt = self.receipt()
        self.assertEqual(self.parse(receipt), 4)
        self.csv.write_text("altered output")
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            self.parse(receipt)

    def test_failed_ml_uses_final_baseline_scale(self):
        receipt = self.receipt()
        output = (f"CSV output: {self.csv}\nfinalImageShapeRefineEnabled: 0\n"
                  "[CellLumen Dataset] effective_z_scaling=7\n")
        for status in ("failure", "domainabstained", "disabled", "bypassed"):
            with self.subTest(status=status):
                self.assertEqual(self.parse(dict(receipt, status=status), output), 7)

    def test_last_actual_shape_stage_wins(self):
        output = (f"CSV output: {self.csv}\nfinalImageShapeRefineEnabled: 1\n"
                  "[CellLumen Dataset] effective_z_scaling=7\n"
                  "[CellLumen FinalImageShapeRefine] output_z_scale=7\n"
                  "[CellLumen Dataset] effective_z_scaling=5\n"
                  "[CellLumen FinalImageShapeRefine] output_z_scale=4\n")
        self.assertEqual(self.parse(output=output), 4)

    def test_missing_or_wrong_run_evidence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no verified output calibration"):
            self.parse()
        output = (f"CSV output: {self.root / 'another.csv'}\nfinalImageShapeRefineEnabled: 0\n"
                  "[CellLumen Dataset] effective_z_scaling=7\n")
        with self.assertRaisesRegex(ValueError, "no verified output calibration"):
            self.parse(output=output)

    def test_reconciled_csv_inherits_verified_source_calibration(self):
        topology = self.root / "fine_shape"
        topology.mkdir()
        reconciled = topology / "reconciled_cells.csv"
        reconciled.write_bytes(self.csv.read_bytes())
        raw = self.root / "raw.tif"
        raw.write_bytes(b"original TIFF content")
        (topology / "summary.csv").write_text(f"key,value\nsource,{raw}\nmodel_z_scale,7\n")
        record_reconciled_calibration(self.csv, reconciled, 7, raw)
        output = (f"CSV output: {self.csv}\nfinalImageShapeRefineEnabled: 0\n"
                  "[CellLumen Dataset] effective_z_scaling=7\n")
        editor = SimpleNamespace(_auto_ml_receipt=None, _auto_detect_csv=self.csv,
                                 _auto_process_output_text=output, _auto_detect_input_path=raw,
                                 _fine_topology_output_dir=topology)
        self.assertEqual(InitialStateBuilder._native_output_z_scale(editor, reconciled), 7)
        self.csv.write_text("name,x,y,z\ncell,1,2,4\n")
        with self.assertRaises(ValueError):
            InitialStateBuilder._native_output_z_scale(editor, reconciled)

    def test_disabled_ml_still_checks_native_csv_hash(self):
        receipt = dict(self.receipt(), status="disabled")
        output = (f"CSV output: {self.csv}\nfinalImageShapeRefineEnabled: 0\n"
                  "[CellLumen Dataset] effective_z_scaling=7\n")
        self.csv.write_text("altered output")
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            self.parse(receipt, output)

    def test_topology_dispatch_uses_native_units_and_separate_acquisition_spacing(self):
        config = self.root / "topology.yaml"
        config.write_text("cell_lumen:\n  fineTopologyPrototypeEnabled: true\n"
                          "  fineTopologyV2Enabled: true\n  fineTopologyZScale: 4\n"
                          "  fineTopologyUseViewerVoxelSpacing: true\n")
        spec = fine_topology_prototype_spec(config)
        self.assertIsNotNone(spec)
        output = (f"CSV output: {self.csv}\nfinalImageShapeRefineEnabled: 0\n"
                  "[CellLumen Dataset] effective_z_scaling=7\n")
        editor = SimpleNamespace(
            _fine_topology_spec=spec, _auto_detect_csv=self.csv, _auto_ml_receipt=None,
            _auto_process_output_text=output, _auto_detect_input_path=self.root / "raw.tif",
            _cell_lumen_runtime=SimpleNamespace(scripts_dir=self.root),
            voxel_z=SimpleNamespace(value=lambda: 3.98),
            voxel_y=SimpleNamespace(value=lambda: 1.0), voxel_x=SimpleNamespace(value=lambda: 1.0),
            _append_auto_log=Mock(), _update_busy_dialog=Mock(), _set_auto_detect_running=Mock(),
            _read_auto_detect_output=Mock(), _fine_topology_process_finished=Mock(),
            _complete_body_after_fine_topology_failure=Mock(),
        )
        editor._native_output_z_scale = lambda path: InitialStateBuilder._native_output_z_scale(editor, path)
        editor._fine_topology_process_arguments = lambda *args: InitialStateBuilder._fine_topology_process_arguments(editor, *args)
        module = "celluniverse_napari_app.editor.initial_state_tool."
        with patch(module + "discover_fine_topology_script", return_value=self.root / "fine.py"), \
             patch(module + "discover_fine_topology_python", return_value=Path("/python")), \
             patch(module + "QtCore.QProcess") as factory:
            InitialStateBuilder._start_fine_topology_process(editor, self.csv)
        editor._complete_body_after_fine_topology_failure.assert_not_called()
        arguments = factory.return_value.setArguments.call_args.args[0]
        self.assertEqual(float(arguments[arguments.index("--z-scale") + 1]), 7)
        self.assertEqual(float(arguments[arguments.index("--voxel-size-z") + 1]), 3.98)
        self.assertEqual(editor._fine_topology_spec.z_scale, 7)
        self.assertEqual(spec.z_scale, 4)


if __name__ == "__main__":
    unittest.main()
