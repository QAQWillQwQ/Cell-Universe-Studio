from __future__ import annotations

import os
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtGui, QtWidgets
import numpy as np
import tifffile

from celluniverse_napari_app.algorithms.biohub_best_runtime import load_merged_yaml

from celluniverse_napari_app.editor.initial_state_tool import (
    ANNOTATION_CENTER_LAYER_NAME,
    CameraViewToolButton,
    CollapsibleSection,
    DEFAULT_FINE_SHAPE_SURFACE_COLOR,
    DisplayColorSwatchButton,
    FINE_SHAPE_LAYER_NAME,
    FINE_SHAPE_SURFACE_LAYER_NAME,
    FullscreenToolButton,
    GALLERY_GT_LAYER_NAME,
    GuardedHorizontalRow,
    InitialStateBuilder,
    LiquidDisplayToggle,
    ManualCell,
    MeasuredIntegerSlider,
    NapariToolsButton,
    ViewerHostFrame,
    WheelSafeDoubleSpinBox,
    WheelSafeSpinBox,
    annotation_centroids_from_mask,
    build_fine_topology_instance_surface_mesh,
    build_fine_topology_surface_mesh,
    discover_fine_topology_script,
    discover_fine_topology_python,
    fine_topology_prototype_spec,
    ellipsoid_only_output_requested,
    selected_runtime_profile_from_output,
    resolve_annotation_mask_path,
    result_cells_from_csv_for_sequence,
    unique_nearest_detection_matches,
)
from celluniverse_napari_app.core.geometry import (
    physical_ellipsoid_to_raw_coordinates,
    rotation_matrix,
    rotation_matrix_from_euler,
)
from celluniverse_napari_app.runtime.output_storage import PendingAutoResult, RESULTS_FOLDER_NAME


def wheel_event(delta: int = 120) -> QtGui.QWheelEvent:
    return QtGui.QWheelEvent(
        QtCore.QPointF(10, 10),
        QtCore.QPointF(10, 10),
        QtCore.QPoint(),
        QtCore.QPoint(0, delta),
        QtCore.Qt.NoButton,
        QtCore.Qt.NoModifier,
        QtCore.Qt.ScrollUpdate,
        False,
    )


class InitializerLayoutControlTests(unittest.TestCase):
    EXPECTED_SECTION_KEYS = (
        "frame_input",
        "auto_detection",
        "manual_cell",
        "selected_ellipsoid",
        "cell_list",
        "save",
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.settings_dir = tempfile.TemporaryDirectory()
        self.settings = QtCore.QSettings(
            str(Path(self.settings_dir.name) / "settings.ini"),
            QtCore.QSettings.IniFormat,
        )
        self.editor = InitialStateBuilder(settings=self.settings)

    def tearDown(self) -> None:
        if self.editor._workspace_fullscreen:
            self.editor.set_workspace_fullscreen(False)
        self.editor._close_approved = True
        self.editor.close()
        self.settings_dir.cleanup()

    def test_runtime_profile_parser_accepts_only_unique_pixel_selection(self) -> None:
        valid = (
            "noise before selector\n"
            "[CellLumen Standalone Runtime Profile Selector] enabled=1 "
            "selected=CE_LATE ambiguous=0 reason=unique_exact_evidence_match "
            "exact_matches=1 foreground_voxel_fraction=0.21\n"
        )
        self.assertEqual(selected_runtime_profile_from_output(valid), "CE_LATE")
        soft_valid = (
            "[CellLumen Standalone Runtime Profile Selector] enabled=1 "
            "selected=MDA_V3 ambiguous=0 reason=unique_soft_evidence_match "
            "exact_matches=0 soft_winning_score=0.91 soft_winning_margin=0.14\n"
        )
        self.assertEqual(selected_runtime_profile_from_output(soft_valid), "MDA_V3")
        self.assertIsNone(
            selected_runtime_profile_from_output(
                "[CellLumen Standalone Runtime Profile Selector] enabled=1 "
                "selected=none ambiguous=1 reason=no_exact_evidence_match exact_matches=0\n"
            )
        )
        self.assertIsNone(
            selected_runtime_profile_from_output(
                "[CellLumen Standalone Runtime Profile Selector] enabled=1 "
                "selected=CE_LATE ambiguous=1 reason=multiple_exact_evidence_matches "
                "exact_matches=2\n"
            )
        )

    def test_fine_topology_reads_exact_pixel_selected_profile(self) -> None:
        config = Path(self.settings_dir.name) / "unified.yaml"
        config.write_text(
            "fine_topology:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyPrototypeName: safe_generic\n"
            "profiles:\n"
            "  PAVAC:\n"
            "    expanded_config:\n"
            "      cell_lumen:\n"
            "        fineTopologyPrototypeEnabled: true\n"
            "        fineTopologyPrototypeName: pavac_shape\n"
            "        fineTopologyV2Enabled: true\n"
            "        fineTopologyMultiInstanceEnabled: true\n"
            "  A549:\n"
            "    expanded_config:\n"
            "      cell_lumen:\n"
            "        fineTopologyPrototypeEnabled: true\n"
            "        fineTopologyPrototypeName: a549_shape\n"
            "        fineTopologyV2Enabled: true\n"
            "        fineTopologyShrinkableEllipsoidEnabled: true\n",
            encoding="utf-8",
        )

        self.assertEqual(fine_topology_prototype_spec(config).name, "safe_generic")
        self.assertEqual(
            fine_topology_prototype_spec(config, runtime_profile="PAVAC").name,
            "pavac_shape",
        )
        self.assertEqual(
            fine_topology_prototype_spec(config, runtime_profile="A549").name,
            "a549_shape",
        )
        self.assertIsNone(
            fine_topology_prototype_spec(config, runtime_profile="MISSING")
        )

    def test_ellipsoid_output_skips_surface_only_for_selected_profile(self) -> None:
        config = Path(self.settings_dir.name) / "ellipsoid.yaml"
        config.write_text(
            "cell_lumen:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyPrototypeName: generic_surface\n"
            "profiles:\n"
            "  PAVAC:\n"
            "    expanded_config:\n"
            "      cellLumen:\n"
            "        output: {ellipsoidOnly: true}\n"
            "      cell_lumen:\n"
            "        fineTopologyPrototypeEnabled: true\n"
            "  OTHER:\n"
            "    expanded_config:\n"
            "      cell_lumen:\n"
            "        fineTopologyPrototypeEnabled: true\n"
            "        fineTopologyPrototypeName: other_surface\n",
            encoding="utf-8",
        )
        self.assertFalse(ellipsoid_only_output_requested(config))
        self.assertTrue(ellipsoid_only_output_requested(config, "PAVAC"))
        self.assertIsNone(fine_topology_prototype_spec(config, "PAVAC"))
        self.assertEqual(fine_topology_prototype_spec(config, "OTHER").name, "other_surface")

        csv_path = Path(self.settings_dir.name) / "predicted.csv"
        csv_path.write_text("name,x,y,z\ncell,1,2,3\n", encoding="utf-8")
        self.editor._auto_detect_csv = csv_path
        self.editor._auto_detect_config_path = config
        self.editor._fine_topology_spec = fine_topology_prototype_spec(config)
        self.editor._auto_process_output_text = (
            "[CellLumen Standalone Runtime Profile Selector] selected=PAVAC "
            "ambiguous=0 reason=unique_exact_evidence_match\n"
        )
        with patch.object(self.editor, "_read_auto_detect_output"), \
                patch.object(self.editor, "_set_auto_detect_running"), \
                patch.object(self.editor, "_start_fine_topology_process") as surface, \
                patch.object(self.editor, "_complete_auto_detection_import") as complete:
            self.editor._auto_process_finished(0, QtCore.QProcess.NormalExit)
        surface.assert_not_called()
        self.assertIsNone(self.editor._fine_topology_spec)
        self.assertEqual(complete.call_args.args[0], csv_path)

    def test_last_auto_config_is_restored_and_uses_the_config_dialog_history(self) -> None:
        config_dir = Path(self.settings_dir.name) / "configs"
        config_dir.mkdir()
        config_path = config_dir / "custom.yaml"
        config_path.write_text("threshold: 1\n", encoding="utf-8")

        self.editor._set_auto_detect_config_path(config_path)
        with patch(
            "celluniverse_napari_app.editor.initial_state_tool.choose_open_file",
            return_value="",
        ) as dialog:
            self.editor.choose_auto_config()
        self.assertEqual(dialog.call_args.args[2], "cell_lumen_config")

        restored = InitialStateBuilder(settings=self.settings)
        try:
            self.assertEqual(Path(restored.auto_config_path.text()), config_path.resolve())
        finally:
            restored._close_approved = True
            restored.close()

    def test_display_change_does_not_resize_canvas_or_reload_data(self) -> None:
        class ResizeRecorder(QtWidgets.QWidget):
            def __init__(self) -> None:
                super().__init__()
                self.resize_calls: list[tuple] = []

            def resize(self, *args) -> None:
                self.resize_calls.append(args)
                super().resize(*args)

        canvas = ResizeRecorder()
        canvas.resize(640, 480)
        canvas.setParent(self.editor.viewer_host)
        canvas.resize_calls.clear()
        self.editor._napari_rotation_canvas = canvas
        self.editor._embedded_napari_widget = QtWidgets.QWidget(self.editor.viewer_host)
        self.editor._display_refresh_pending = True

        with patch.object(self.editor, "isVisible", return_value=True):
            self.editor._refresh_after_display_change()

        self.assertFalse(self.editor._display_refresh_pending)
        self.assertEqual(canvas.resize_calls, [])
        self.assertEqual(canvas.size(), QtCore.QSize(640, 480))

    def test_display_resume_refreshes_current_image_without_reloading_geometry(self):
        from unittest.mock import Mock
        image = Mock(visible=True)
        preview = Mock(visible=False)
        old_viewer, old_volume = self.editor.napari_viewer, self.editor.volume
        try:
            self.editor.napari_viewer = Mock()
            self.editor.volume = np.zeros((2, 3, 4))
            with patch.object(self.editor, "isVisible", return_value=True), \
                 patch.object(self.editor, "_sync_napari_time_step") as sync, \
                 patch.object(self.editor, "_napari_volume_layer", return_value=image), \
                 patch.object(self.editor, "_napari_preview_layer", return_value=preview), \
                 patch.object(self.editor, "refresh_views") as geometry:
                self.editor._refresh_after_display_change()
                sync.assert_called_once_with(self.editor.current_volume_index)
                image.refresh.assert_called_once_with()
                preview.refresh.assert_not_called()
                geometry.assert_not_called()
        finally:
            self.editor.napari_viewer, self.editor.volume = old_viewer, old_volume

    def test_display_resume_uses_live_napari_scene_not_cached_canvas(self) -> None:
        from unittest.mock import Mock

        stale = QtWidgets.QWidget(self.editor.viewer_host)
        live = QtWidgets.QWidget(self.editor.viewer_host)
        scene_update = Mock()
        scene = SimpleNamespace(native=live, update=scene_update)
        wrapper = SimpleNamespace(native=live, _scene_canvas=scene)
        viewer = SimpleNamespace(window=SimpleNamespace(qt_viewer=SimpleNamespace(canvas=wrapper)))
        self.editor._napari_rotation_canvas = stale
        with patch.object(self.editor, "napari_viewer", viewer), \
                patch.object(self.editor, "isVisible", return_value=True), \
                patch.object(self.editor, "_queue_render_diagnostics") as diagnostics, \
                patch.object(stale, "update") as stale_update:
            self.editor._refresh_after_display_change()
            scene_update.assert_called_once_with()
            stale_update.assert_not_called()
            diagnostics.assert_called_once_with("canvas-exposed")
            self.editor._canvas_refresh_closed = True
            self.editor._refresh_after_display_change()
            scene_update.assert_called_once_with()

    def test_automatic_cells_and_display_changes_do_not_count_as_manual_edits(self) -> None:
        self.editor.volume = np.zeros((4, 8, 8), dtype=np.uint16)
        self.editor.cells = [
            ManualCell(
                name="auto cell",
                frame=0,
                category="mature",
                x=3.0,
                y=4.0,
                z=2.0,
                a=2.0,
                b=2.0,
                c=1.0,
                notes="auto detected by Cell Lumen and PCA",
            )
        ]
        self.editor._mark_initializer_saved(clear_recovery_draft=False)

        self.editor.cells[0].a = 3.0
        self.editor.voxel_x.setValue(self.editor.voxel_x.value() + 0.25)

        self.assertFalse(self.editor._manual_cell_edits_pending)
        self.assertFalse(self.editor._has_unsaved_initializer_changes())
        with patch.object(
            self.editor,
            "_resolve_pending_auto_result",
            return_value=True,
        ), patch.object(QtWidgets.QMessageBox, "exec_") as warning:
            self.assertTrue(self.editor._confirm_workspace_replacement())
        warning.assert_not_called()

    def test_real_cell_edit_sets_sticky_replacement_warning_state(self) -> None:
        self.editor.volume = np.zeros((4, 8, 8), dtype=np.uint16)
        self.editor.cells = [
            ManualCell(
                name="editable cell",
                frame=0,
                category="mature",
                x=3.0,
                y=4.0,
                z=2.0,
                a=2.0,
                b=2.0,
                c=1.0,
            )
        ]
        self.editor._mark_initializer_saved(clear_recovery_draft=False)

        self.editor.cells[0].x = 5.0
        self.editor._mark_initializer_dirty()

        self.assertTrue(self.editor._manual_cell_edits_pending)
        self.assertTrue(self.editor._has_unsaved_initializer_changes())
        self.editor._mark_initializer_saved(clear_recovery_draft=False)
        self.assertFalse(self.editor._has_unsaved_initializer_changes())

    def test_recovery_path_never_targets_bare_application_support(self) -> None:
        with patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": ""}, clear=False):
            path = self.editor._initializer_recovery_path()

        self.assertEqual(path.name, "initializer_unsaved_main.json")
        self.assertEqual(path.parent.name, "recovery")
        self.assertNotEqual(path.parent.parent.name.casefold(), "application support")

    def test_auto_detection_progress_stays_nonmodal_and_has_cancel(self) -> None:
        with patch(
            "celluniverse_napari_app.editor.initial_state_tool.apply_macos_vibrancy",
            return_value=0,
        ):
            self.editor._show_busy_dialog("Cell Lumen Detecting", "Working…")

        dialog = self.editor._busy_dialog
        self.assertIsNotNone(dialog)
        self.assertEqual(dialog.windowModality(), QtCore.Qt.NonModal)
        cancel = dialog.findChild(QtWidgets.QPushButton, "CancelAutoDetection")
        self.assertIsNotNone(cancel)
        self.assertEqual(cancel.text(), "Cancel Auto Detection")

    def test_voxel_panel_toggle_removes_hidden_native_sibling(self) -> None:
        self.editor._voxel_native_glass_result = 2
        with patch(
            "celluniverse_napari_app.editor.initial_state_tool.remove_macos_vibrancy"
        ) as remove, patch(
            "celluniverse_napari_app.editor.initial_state_tool.synchronize_macos_vibrancy"
        ), patch.object(QtCore.QTimer, "singleShot") as single_shot:
            self.editor.toggle_voxel_display_panel(False)
            self.editor.toggle_voxel_display_panel(True)

        remove.assert_called_once_with(self.editor.voxel_display_panel)
        self.assertEqual(self.editor._voxel_native_glass_result, 0)
        single_shot.assert_called()

    def test_auto_detect_identity_is_persistent_and_mirrored_in_overlay(self) -> None:
        with patch("celluniverse_napari_app.editor.initial_state_tool.detection_runtime_identity", return_value=(
            "Studio ML receipts v1 · UI abc123 · backend def456", "Backend source: verified YAML release backend",
        )):
            self.editor._update_auto_detect_config_status()
        self.assertIn("UI abc123", self.editor.auto_runtime_status.text())
        self.assertEqual(self.editor.auto_runtime_status.text(), self.editor.overlay_auto_runtime_status.text())
        self.assertIn("verified YAML", self.editor.overlay_auto_runtime_status.toolTip())

    def test_ml_progress_does_not_claim_execution_from_brightness_logs(self) -> None:
        self.editor._auto_ml_start = dict(
            ml_requested=True, summary="ML requested; execution pending",
            details="Checkpoint: epoch_300.pt\nThe model has not run yet.",
        )
        with patch("celluniverse_napari_app.editor.initial_state_tool.apply_macos_vibrancy", return_value=0):
            self.editor._show_busy_dialog("Cell Lumen Detecting", "Working")
        dialog = self.editor._busy_dialog
        self.assertIn("pending", dialog.findChild(QtWidgets.QLabel, "AutoDetectMLSummary").text())
        details = dialog.findChild(QtWidgets.QPlainTextEdit, "AutoDetectMLDetails")
        self.assertTrue(details.isReadOnly())
        self.assertIn("epoch_300.pt", details.toPlainText())
        self.editor._append_auto_log("PCA ellipsoids completed")
        self.assertEqual(self.editor._busy_stage_index, 0)
        self.editor._append_auto_log("[CellLumen Neural] applied=1")
        self.assertEqual(self.editor._busy_stage_index, 2)
        self.editor._hide_busy_dialog()

    def test_auto_finish_verifies_native_csv_before_optional_shape_process(self) -> None:
        csv_path = Path(self.settings_dir.name) / "native.csv"
        csv_path.write_text("x,y,z\n1,2,3\n")
        start = dict(ml_requested=True)
        self.editor._auto_ml_start = start
        self.editor._auto_detect_csv = csv_path
        self.editor._fine_topology_spec = object()
        receipt = dict(status="applied", summary="ML applied", details="Merged 2 original objects")
        events = []
        def finish(*args):
            self.assertEqual(args[0], start)
            self.assertEqual(args[1], csv_path)
            events.append("verify")
            return receipt
        with patch("celluniverse_napari_app.editor.initial_state_tool.finish_auto_detection_receipt", side_effect=finish), patch.object(
            self.editor, "_start_fine_topology_process", side_effect=lambda _: events.append("shape")
        ):
            self.editor._auto_process_finished(0, QtCore.QProcess.NormalExit)
        self.assertEqual(events, ["verify", "shape"])
        self.assertIs(self.editor._auto_ml_receipt, receipt)
        self.assertIn("ML applied", self.editor._auto_completion_detail)

    def test_failed_auto_detection_keeps_receipt_and_log_without_importing(self) -> None:
        output = Path(self.settings_dir.name) / "failed_run"
        output.mkdir()
        receipt_path = output / "auto_detection_receipt.json"
        receipt_path.write_text('{"status":"failure"}')
        self.editor._active_auto_result = PendingAutoResult(
            path=output, dataset="Pos6", frame=59, output_type="cell_lumen",
            config_name="stage", source_tiff="/data/t059.tif", created_at="2026-10-01T12:00:00+00:00",
        )
        self.editor._begin_auto_detection_log(output, "test", 59)
        with patch.object(QtWidgets.QMessageBox, "critical") as error:
            self.editor._show_auto_detection_error("Auto detection failed", "Model worker failed")
        self.assertIsNone(self.editor._active_auto_result)
        self.assertIsNone(self.editor._pending_auto_result)
        self.assertEqual(receipt_path.read_text(), '{"status":"failure"}')
        self.assertTrue(self.editor._auto_detect_log_path.is_file())
        self.assertIn(str(self.editor._auto_detect_log_path), error.call_args[0][2])

    def test_voxel_panel_reinstalls_when_cached_native_host_is_stale(self) -> None:
        self.editor._voxel_native_glass_result = 2
        self.editor._voxel_native_glass_attempts = 3

        with patch(
            "celluniverse_napari_app.editor.initial_state_tool.synchronize_macos_vibrancy",
            return_value=False,
        ), patch.object(QtCore.QTimer, "singleShot") as single_shot:
            self.editor.toggle_voxel_display_panel(True)

        self.assertEqual(self.editor._voxel_native_glass_result, 0)
        self.assertEqual(self.editor._voxel_native_glass_attempts, 0)
        single_shot.assert_called()

    def test_canvas_install_resyncs_native_glass_z_order(self) -> None:
        canvas = QtWidgets.QWidget(self.editor.viewer_host)
        self.editor.napari_viewer = SimpleNamespace(
            window=SimpleNamespace(
                qt_viewer=SimpleNamespace(
                    canvas=SimpleNamespace(native=canvas),
                )
            )
        )

        with patch.object(
            self.editor,
            "refresh_native_glass_materials",
        ) as refresh, patch.object(
            self.editor,
            "_schedule_glass_diagnostic_burst",
        ), patch(
            "celluniverse_napari_app.ui.camera_gesture.install_camera_gesture_guard",
        ) as install_guard:
            self.editor._install_napari_rotation_canvas_filter()

        install_guard.assert_called_once_with(self.editor.napari_viewer.window.qt_viewer.canvas)
        refresh.assert_called_once_with()
        self.assertIs(self.editor._napari_rotation_canvas, canvas)

    def test_sequence_navigation_buttons_use_native_regions(self) -> None:
        controls = self.editor._native_glass_controls
        for button in (self.editor.sequence_previous_button, self.editor.sequence_play_button,
                       self.editor.sequence_next_button):
            self.assertNotIn(button, controls)
            self.assertEqual(button._material.role, "sequence_button")
            self.assertIsNone(button.property("nativeGlassCornerRadius"))
            self.assertFalse(button.testAttribute(QtCore.Qt.WA_NativeWindow))
            self.assertLessEqual(button.height(), 38)

    def test_recent_tiff_history_is_collapsed_by_default(self) -> None:
        self.assertTrue(self.editor.recent_tiff_details.isHidden())
        self.assertFalse(self.editor.recent_tiff_expand_button.isChecked())
        self.assertEqual(
            self.editor.recent_tiff_expand_button.arrowType(),
            QtCore.Qt.RightArrow,
        )

        self.editor.set_recent_tiff_expanded(True)

        self.assertFalse(self.editor.recent_tiff_details.isHidden())
        self.assertTrue(self.editor.recent_tiff_expand_button.isChecked())
        self.assertEqual(
            self.editor.recent_tiff_expand_button.arrowType(),
            QtCore.Qt.DownArrow,
        )

    def test_initializer_glass_tints_follow_resolved_app_theme(self) -> None:
        self.app.setProperty("cellGenesisTheme", "light")
        self.assertEqual(
            self.editor._overlay_glass_tint("voxel"),
            (0.72, 0.62, 0.94, 0.34),
        )
        self.app.setProperty("cellGenesisTheme", "dark")
        self.assertEqual(
            self.editor._overlay_glass_tint("voxel"),
            (0.22, 0.10, 0.36, 0.16),
        )

    def test_hidden_sequence_material_is_not_installed_during_startup(self) -> None:
        button = self.editor.sequence_play_button
        self.assertFalse(button.isVisible())

        with patch(
            "celluniverse_napari_app.ui.native_glass._load_bridge"
        ) as load_bridge:
            button._material.update(button.rect(), symbol="play.fill")

        load_bridge.assert_not_called()
        self.assertFalse(button._material.active)
        self.assertEqual(button._material._handle, 0)

    def test_glass_diagnostic_burst_is_off_in_normal_app_runs(self) -> None:
        with patch.dict(
            os.environ,
            {"CELL_GENESIS_APP_CONTENTS": "/tmp/app"},
            clear=False,
        ), patch.object(QtCore.QTimer, "singleShot") as single_shot:
            os.environ.pop("CELL_GENESIS_GLASS_DIAGNOSTICS", None)
            self.editor._schedule_glass_diagnostic_burst("test")

        single_shot.assert_not_called()

    def test_glass_diagnostic_burst_can_be_enabled_for_debugging(self) -> None:
        with patch.dict(
            os.environ,
            {
                "CELL_GENESIS_APP_CONTENTS": "/tmp/app",
                "CELL_GENESIS_GLASS_DIAGNOSTICS": "1",
            },
            clear=False,
        ), patch.object(QtCore.QTimer, "singleShot") as single_shot:
            self.editor._schedule_glass_diagnostic_burst("test")

        self.assertEqual(single_shot.call_count, 5)

    def test_sequence_controls_install_glass_when_dataset_makes_them_visible(self) -> None:
        self.editor.volume_paths = [Path("t000.tif"), Path("t001.tif")]

        with patch.object(self.editor, "_sync_sequence_native_glass") as synchronize:
            self.editor._configure_sequence_controls()

        self.assertFalse(self.editor.sequence_controls.isHidden())
        synchronize.assert_called_once_with()

    def test_theme_refresh_recreates_visible_initializer_glass(self) -> None:
        self.editor.show()
        self.app.processEvents()

        with patch.object(self.editor, "_remove_initializer_overlay_glass") as remove_panels, patch.object(
            self.editor, "_remove_native_glass_controls"
        ) as remove_controls, patch.object(QtCore.QTimer, "singleShot") as single_shot:
            self.editor.refresh_native_glass_materials()

        remove_panels.assert_called_once_with()
        remove_controls.assert_called_once_with()
        single_shot.assert_called_once()

    def test_voxel_panel_keeps_fine_shape_opacity_label_readable(self) -> None:
        label = self.editor.fine_shape_opacity_title

        # The row was renamed when face fill and wireframe were split apart.
        self.assertEqual(label.text(), "Face fill")
        self.assertGreaterEqual(label.minimumWidth(), 132)

    def test_voxel_panel_places_advanced_after_auto_detection(self) -> None:
        layout = self.editor.voxel_display_scroll_contents.layout()

        auto_index = layout.indexOf(self.editor.auto_detection_overlay_section)
        advanced_index = layout.indexOf(self.editor.voxel_advanced_section)
        self.assertGreaterEqual(auto_index, 0)
        self.assertGreater(advanced_index, auto_index)

    def test_named_biohub_best_config_is_labeled_as_a_frozen_pipeline_frame(self) -> None:
        config = Path(self.settings_dir.name) / (
            "6bba_0c7fa718_Best_EXP036_Miss0_Extra44.82Pct_dropout.yaml"
        )
        config.write_text(
            "biohub_candidate_pipeline:\n  enabled: true\n",
            encoding="utf-8",
        )

        self.editor._set_auto_detect_config_path(config)

        self.assertIn("Biohub Best EXP036", self.editor.auto_config_status.text())
        self.assertIn("6bba_0c7fa718", self.editor.auto_config_status.text())
        self.assertEqual(self.editor.auto_detect_button.text(), "Load Best Pipeline Frame")

    def test_unified_density_profile_is_labeled_as_standalone_cell_lumen(self) -> None:
        config = Path(self.settings_dir.name) / "C_elegans_DensityAuto_Best.yaml"
        config.write_text(
            "unified_density_profile_yaml:\n"
            "  default_profile: concentrated\n"
            "profiles:\n"
            "  concentrated:\n"
            "    expanded_config:\n"
            "      cellType: ellipsoid\n"
            "      cell: {}\n"
            "      simulation: {}\n"
            "      prob: {}\n",
            encoding="utf-8",
        )

        self.editor._set_auto_detect_config_path(config)

        self.assertEqual(
            self.editor.auto_config_status.text(),
            "Cell Lumen C++ · current TIFF frame",
        )
        self.assertEqual(self.editor.auto_detect_button.text(), "Auto Detect(Cell Lumen)")

    def test_ce_experimental_wrapper_keeps_density_profiles_and_selects_top_level_fine_topology(self) -> None:
        config_root = (
            Path(__file__).resolve().parents[2]
            / "C++"
            / "config"
            / "C.elegans developing embryo"
            / "cell_Luminate_BestYaml"
        )
        base_path = config_root / "C_elegans_DensityAuto_Best.yaml"
        wrapper_path = (
            config_root
            / "C_elegans_FineTopologySafeGeometryFallback_EXPERIMENTAL_v1.yaml"
        )

        base = load_merged_yaml(base_path)
        merged = load_merged_yaml(wrapper_path)
        self.assertEqual(
            merged["unified_density_profile_yaml"],
            base["unified_density_profile_yaml"],
        )
        self.assertEqual(merged["profiles"], base["profiles"])
        self.assertNotIn("cell_lumen", merged)
        self.assertIn("fine_topology", merged)
        self.assertNotIn("fineTopologyPrototypeEnabled", merged)

        spec = fine_topology_prototype_spec(wrapper_path)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.name, "cell_lumen_multi_instance_fine_shape_v1")
        self.assertTrue(spec.multi_instance_enabled)
        self.assertTrue(spec.competitive_ownership_enabled)
        self.assertTrue(spec.reconciliation_diagnostic_only)
        self.assertFalse(spec.reconciliation_apply_enabled)
        self.assertTrue(spec.candidate_safe_geometry_fallback_enabled)
        self.assertAlmostEqual(spec.candidate_safe_geometry_fallback_scale, 0.60)
        self.assertTrue(spec.multi_instance_surface_continuous_bound_v3_enabled)

        # Recursive key selection must find the independent top-level mapping,
        # not a same-named field inside one CE density profile.
        self.editor._set_auto_detect_config_path(wrapper_path)
        self.assertEqual(
            self.editor.auto_detect_button.text(),
            "Auto Detect FineShape 3D",
        )

    def test_ce_grouped_shape_wrapper_preserves_raw_centers_in_studio(self) -> None:
        wrapper_path = (
            Path(__file__).resolve().parents[2]
            / "C++"
            / "config"
            / "C.elegans developing embryo"
            / "cell_Luminate_BestYaml"
            / "C_elegans_FineTopologyAdaptiveEvidenceGrouped_EXPERIMENTAL_v2.yaml"
        )

        spec = fine_topology_prototype_spec(wrapper_path)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertTrue(spec.reconciliation_enabled)
        self.assertFalse(spec.reconciliation_diagnostic_only)
        self.assertTrue(spec.reconciliation_apply_enabled)
        self.assertTrue(spec.candidate_adaptive_evidence_controller_enabled)
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_max_added_neighbor_overlap,
            1.0,
        )

    def test_ce_raw_intensity_completion_wrapper_is_explicit_and_gt_blind(self) -> None:
        wrapper_path = (
            Path(__file__).resolve().parents[2]
            / "C++"
            / "config"
            / "C.elegans developing embryo"
            / "cell_Luminate_BestYaml"
            / "C_elegans_FineTopologyRawIntensityCompletion_EXPERIMENTAL_v3.yaml"
        )

        spec = fine_topology_prototype_spec(wrapper_path)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertTrue(spec.candidate_raw_intensity_completion_enabled)
        self.assertAlmostEqual(spec.candidate_raw_intensity_completion_xy_sigma, 1.20)
        self.assertAlmostEqual(spec.candidate_raw_intensity_completion_z_sigma, 0.60)
        self.assertAlmostEqual(spec.candidate_raw_intensity_completion_prior_scale, 1.0)
        self.assertAlmostEqual(spec.candidate_raw_intensity_completion_shell_scale, 1.35)
        self.assertEqual(
            spec.candidate_raw_intensity_completion_close_radius_pixels,
            1,
        )

    def test_ce_axial_tail_trim_wrapper_is_explicit_and_gt_blind(self) -> None:
        wrapper_path = (
            Path(__file__).resolve().parents[2]
            / "C++"
            / "config"
            / "C.elegans developing embryo"
            / "cell_Luminate_BestYaml"
            / "C_elegans_FineTopologyRawIntensityCompletionAxialTailTrim_EXPERIMENTAL_v4.yaml"
        )

        spec = fine_topology_prototype_spec(wrapper_path)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertTrue(spec.candidate_raw_intensity_completion_enabled)
        self.assertTrue(spec.ownership_axial_tail_trim_enabled)

    def test_fine_topology_yaml_selects_the_opt_in_studio_mode(self) -> None:
        config = Path(self.settings_dir.name) / "A549_FineShape.yaml"
        config.write_text(
            "cellType: ellipsoid\n"
            "cell: {}\n"
            "simulation: {}\n"
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyPrototypeName: visual_best_v1\n"
            "  fineTopologySignalSigma: 1.0\n"
            "  fineTopologyBackgroundSigma: 12.0\n"
            "  fineTopologyHighPercentile: 97.0\n"
            "  fineTopologyLowPercentile: 92.0\n"
            "  fineTopologyMinFarLinearity: 1.4\n"
            "  fineTopologyConnectivityMode: six3d\n",
            encoding="utf-8",
        )

        self.editor._set_auto_detect_config_path(config)
        spec = fine_topology_prototype_spec(config)

        self.assertIsNotNone(spec)
        self.assertEqual(spec.name, "visual_best_v1")
        self.assertEqual(spec.background_sigma, 12.0)
        self.assertEqual(spec.min_far_linearity, 1.4)
        self.assertFalse(spec.v2_enabled)
        self.assertFalse(spec.use_viewer_voxel_spacing)
        self.assertFalse(spec.surface_enabled)
        self.assertEqual(spec.surface_step_size, 1)
        self.assertFalse(spec.surface_show_labels)
        self.assertFalse(spec.surface_wireframe_enabled)
        self.assertEqual(spec.surface_min_component_voxels, 0)
        self.assertFalse(spec.surface_subvoxel_enabled)
        self.assertEqual(spec.surface_z_upsample_factor, 1)
        self.assertEqual(spec.surface_subvoxel_interpolation_order, 1)
        self.assertEqual(spec.surface_body_smoothing_microns, 0.0)
        self.assertEqual(spec.surface_protrusion_smoothing_microns, 0.0)
        self.assertFalse(spec.surface_automatic_body_curvature_enabled)
        self.assertFalse(spec.multi_instance_surface_subvoxel_v2_enabled)
        self.assertEqual(spec.multi_instance_surface_z_upsample_factor, 4)
        self.assertEqual(spec.multi_instance_surface_interpolation_order, 1)
        self.assertAlmostEqual(spec.multi_instance_surface_smoothing_microns, 0.08)
        self.assertIn("Cell Lumen FineShape 3D", self.editor.auto_config_status.text())
        self.assertEqual(self.editor.auto_detect_button.text(), "Auto Detect FineShape 3D")
        self.assertFalse(self.editor.fine_shape_visibility_button.isEnabled())
        self.assertEqual(self.editor.fine_shape_visibility_button.text(), "OFF")
        self.assertEqual(self.editor.fine_shape_opacity.value(), 0.5)
        self.assertEqual(self.editor.fine_shape_opacity_slider.value(), 50)
        self.assertEqual(
            self.editor.fine_shape_surface_color_button.swatchColor().name().upper(),
            DEFAULT_FINE_SHAPE_SURFACE_COLOR,
        )
        self.assertTrue(self.editor.fine_shape_surface_color_button.isEnabled())

    def test_fine_topology_v2_and_triangle_surface_settings_are_explicitly_parsed(self) -> None:
        config = Path(self.settings_dir.name) / "A549_FineShape_v2.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyPrototypeName: anisotropic_mesh_v2\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyUseViewerVoxelSpacing: true\n"
            "  fineTopologyV2LocalDensityRadius: 3\n"
            "  fineTopologyV2MinLateralSupportVoxels: 4\n"
            "  fineTopologyV2StrongLocalMinHighVoxels: 5\n"
            "  fineTopologyV2StrongLocalMinHighFraction: 0.22\n"
            "  fineTopologyV2MaxWeakDistanceMicrons: 1.75\n"
            "  fineTopologyV2CrossZRadius: 4\n"
            "  fineTopologyV2CrossZMinOverlap: 0.31\n"
            "  fineTopologyV2CrossZMinHighVoxels: 6\n"
            "  fineTopologyV2CrossZMinHighFraction: 0.18\n"
            "  fineTopologyV2CrossZMinCorrelation: 0.52\n"
            "  fineTopologyV2CrossZMinAxialProfileFraction: 0.44\n"
            "  fineTopologyV2CrossZMaxCentroidShiftMicrons: 0.68\n"
            "  fineTopologyV2CrossZMinAreaRatio: 0.41\n"
            "  fineTopologyV2CrossZMaxAreaRatio: 2.4\n"
            "  fineTopologySurfaceEnabled: true\n"
            "  fineTopologySurfaceStepSize: 2\n"
            "  fineTopologySurfaceShowLabels: false\n"
            "  fineTopologySurfaceWireframeEnabled: true\n"
            "  fineTopologySurfaceMinComponentVoxels: 17\n"
            "  fineTopologySurfaceSubvoxelEnabled: true\n"
            "  fineTopologySurfaceZUpsampleFactor: 5\n"
            "  fineTopologySurfaceSubvoxelInterpolationOrder: 3\n"
            "  fineTopologySurfaceBodySmoothingMicrons: 0.42\n"
            "  fineTopologySurfaceProtrusionSmoothingMicrons: 0.16\n"
            "  fineTopologySurfaceAutomaticBodyCurvatureEnabled: true\n",
            encoding="utf-8",
        )

        spec = fine_topology_prototype_spec(config)

        self.assertIsNotNone(spec)
        self.assertEqual(spec.name, "anisotropic_mesh_v2")
        self.assertTrue(spec.v2_enabled)
        self.assertTrue(spec.use_viewer_voxel_spacing)
        self.assertEqual(spec.local_density_radius, 3)
        self.assertEqual(spec.min_lateral_support_voxels, 4)
        self.assertEqual(spec.strong_local_min_high_voxels, 5)
        self.assertAlmostEqual(spec.strong_local_min_high_fraction, 0.22)
        self.assertAlmostEqual(spec.max_weak_distance, 1.75)
        self.assertEqual(spec.cross_z_radius, 4)
        self.assertAlmostEqual(spec.cross_z_min_overlap, 0.31)
        self.assertEqual(spec.cross_z_min_high_voxels, 6)
        self.assertAlmostEqual(spec.cross_z_min_high_fraction, 0.18)
        self.assertAlmostEqual(spec.cross_z_min_correlation, 0.52)
        self.assertAlmostEqual(spec.cross_z_min_axial_profile_fraction, 0.44)
        self.assertAlmostEqual(spec.cross_z_max_centroid_shift, 0.68)
        self.assertAlmostEqual(spec.cross_z_min_area_ratio, 0.41)
        self.assertAlmostEqual(spec.cross_z_max_area_ratio, 2.4)
        self.assertTrue(spec.surface_enabled)
        self.assertEqual(spec.surface_step_size, 2)
        self.assertFalse(spec.surface_show_labels)
        self.assertTrue(spec.surface_wireframe_enabled)
        self.assertEqual(spec.surface_min_component_voxels, 17)
        self.assertTrue(spec.surface_subvoxel_enabled)
        self.assertEqual(spec.surface_z_upsample_factor, 5)
        self.assertEqual(spec.surface_subvoxel_interpolation_order, 3)
        self.assertAlmostEqual(spec.surface_body_smoothing_microns, 0.42)
        self.assertAlmostEqual(spec.surface_protrusion_smoothing_microns, 0.16)
        self.assertTrue(spec.surface_automatic_body_curvature_enabled)

    def test_irregular_support_sidecar_is_explicit_and_uses_cpp_output_path(self) -> None:
        config = Path(self.settings_dir.name) / "MDA_support.yaml"
        config.write_text(
            "cell_lumen:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologyCompetitiveOwnershipEnabled: true\n"
            "  fineTopologyIrregularSupportSidecarEnabled: true\n",
            encoding="utf-8",
        )
        spec = fine_topology_prototype_spec(config)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertTrue(spec.irregular_support_sidecar_enabled)
        self.editor._auto_detect_input_path = (
            Path(self.settings_dir.name) / "t005.tif"
        )
        csv_path = Path(self.settings_dir.name) / "cells.csv"
        arguments = self.editor._fine_topology_process_arguments(
            Path(self.settings_dir.name) / "multi.py",
            csv_path,
            Path(self.settings_dir.name) / "fine_shape",
            spec,
        )
        self.assertIn("--irregular-support-sidecar-enabled", arguments)
        sidecar_option = arguments.index("--irregular-support-sidecar")
        self.assertEqual(
            Path(arguments[sidecar_option + 1]),
            Path(self.settings_dir.name)
            / "fine_shape_masks"
            / "t005_irregular_support_v1.csv",
        )

        invalid = Path(self.settings_dir.name) / "MDA_support_invalid.yaml"
        invalid.write_text(
            "cell_lumen:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologyIrregularSupportSidecarEnabled: true\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "CompetitiveOwnership"):
            fine_topology_prototype_spec(invalid)

    def test_irregular_halo_and_evidence_only_surface_are_explicit(self) -> None:
        config = Path(self.settings_dir.name) / "MDA_halo_surface.yaml"
        config.write_text(
            "cell_lumen:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologyCompetitiveOwnershipEnabled: true\n"
            "  fineTopologyIrregularSupportHaloCompletionEnabled: true\n"
            "  fineTopologyCandidateRawIntensityCompletionXYSigma: 1.4\n"
            "  fineTopologyCandidateRawIntensityCompletionZSigma: 0.8\n"
            "  fineTopologyCandidateRawIntensityCompletionCloseRadiusPixels: 2\n"
            "  fineTopologySurfaceEnabled: true\n"
            "  fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled: true\n"
            "  fineTopologyMultiInstanceSurfaceContinuousBoundV3Enabled: true\n"
            "  fineTopologyMultiInstanceSurfaceEvidenceOnlyEnabled: true\n",
            encoding="utf-8",
        )
        spec = fine_topology_prototype_spec(config)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertTrue(spec.irregular_support_halo_completion_enabled)
        self.assertTrue(spec.multi_instance_surface_evidence_only_enabled)
        self.editor._auto_detect_input_path = (
            Path(self.settings_dir.name) / "t005.tif"
        )
        arguments = self.editor._fine_topology_process_arguments(
            Path(self.settings_dir.name) / "multi.py",
            Path(self.settings_dir.name) / "cells.csv",
            Path(self.settings_dir.name) / "fine_shape",
            spec,
        )
        self.assertIn("--irregular-support-halo-completion-enabled", arguments)
        self.assertEqual(
            arguments[
                arguments.index("--candidate-raw-intensity-completion-xy-sigma")
                + 1
            ],
            "1.4",
        )
        self.assertEqual(
            arguments[
                arguments.index("--candidate-raw-intensity-completion-z-sigma")
                + 1
            ],
            "0.8",
        )
        self.assertEqual(
            arguments[
                arguments.index(
                    "--candidate-raw-intensity-completion-close-radius-pixels"
                )
                + 1
            ],
            "2",
        )
        self.assertIn(
            "--surface-continuous-bound-v3-evidence-only-enabled",
            arguments,
        )

        invalid = Path(self.settings_dir.name) / "MDA_halo_surface_invalid.yaml"
        invalid.write_text(
            "cell_lumen:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologyCompetitiveOwnershipEnabled: true\n"
            "  fineTopologyMultiInstanceSurfaceEvidenceOnlyEnabled: true\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "requires.*ContinuousBoundV3"):
            fine_topology_prototype_spec(invalid)

    def test_multi_instance_fine_topology_forwards_center_body_and_reconciliation_settings(self) -> None:
        config = Path(self.settings_dir.name) / "Pavac_FineShape_multi.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologyCompetitiveOwnershipEnabled: true\n"
            "  fineTopologyCandidateReconciliationEnabled: true\n"
            "  fineTopologyCandidateReconciliationDiagnosticOnly: true\n"
            "  fineTopologyReconciliationMinEvidenceIoU: 0.81\n"
            "  fineTopologyReconciliationMinEvidenceContainment: 0.92\n"
            "  fineTopologyCenterBodyCloseRadiusPixels: 7\n"
            "  fineTopologyCenterBodyMinSliceArea: 31\n"
            "  fineTopologyCenterBodySeedTolerancePixels: 14.5\n"
            "  fineTopologyCenterBodyPropagationDilationPixels: 6\n"
            "  fineTopologyCenterBodyMinOverlap: 0.23\n"
            "  fineTopologyCenterBodyMinAreaRatio: 0.29\n"
            "  fineTopologyCenterBodyMaxAreaRatio: 2.75\n"
            "  fineTopologyCenterBodyMinAxialEvidenceFraction: 0.41\n"
            "  fineTopologyCandidateAxialSeedFallbackEnabled: true\n"
            "  fineTopologyCandidateAxialSeedFallbackFraction: 0.19\n"
            "  fineTopologyCandidateLocalEvidenceFallbackEnabled: true\n"
            "  fineTopologyCandidateLocalEvidenceRoiScale: 1.75\n"
            "  fineTopologyCandidateLocalEvidenceLowPercentile: 61.0\n"
            "  fineTopologyCandidateLocalEvidenceHighPercentile: 88.0\n"
            "  fineTopologyCandidateLocalEvidenceMinPositiveVoxels: 11\n"
            "  fineTopologyCandidateLocalEvidenceMinSliceAreaFraction: 0.14\n"
            "  fineTopologyCandidateAdaptiveEvidenceControllerEnabled: true\n"
            "  fineTopologyCandidateAdaptiveEvidenceTargetPriorOccupancy: 0.73\n"
            "  fineTopologyCandidateAdaptiveEvidenceMinOccupancyGain: 0.04\n"
            "  fineTopologyCandidateAdaptiveEvidenceMaxShellLeakage: 0.91\n"
            "  fineTopologyCandidateAdaptiveEvidenceMinInteriorContrastSupport: 0.07\n"
            "  fineTopologyCandidateAdaptiveEvidenceMaxAddedNeighborOverlap: 0.29\n"
            "  fineTopologyCandidateSafeGeometryFallbackEnabled: true\n"
            "  fineTopologyCandidateSafeGeometryFallbackScale: 0.57\n"
            "  fineTopologyCandidateRawIntensityCompletionEnabled: true\n"
            "  fineTopologyCandidateRawIntensityCompletionXYSigma: 1.3\n"
            "  fineTopologyCandidateRawIntensityCompletionZSigma: 0.7\n"
            "  fineTopologyCandidateRawIntensityCompletionPriorScale: 0.95\n"
            "  fineTopologyCandidateRawIntensityCompletionShellScale: 1.4\n"
            "  fineTopologyCandidateRawIntensityCompletionCloseRadiusPixels: 2\n"
            "  fineTopologyOwnershipAxialTailTrimEnabled: true\n",
            encoding="utf-8",
        )
        spec = fine_topology_prototype_spec(config)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.editor._auto_detect_input_path = Path(self.settings_dir.name) / "frame.tif"

        arguments = self.editor._fine_topology_process_arguments(
            Path(self.settings_dir.name) / "multi.py",
            Path(self.settings_dir.name) / "cells.csv",
            Path(self.settings_dir.name) / "fine_shape",
            spec,
        )

        def option_value(name: str) -> str:
            return arguments[arguments.index(name) + 1]

        self.assertIn("--multi-instance-enabled", arguments)
        self.assertIn("--competitive-ownership-enabled", arguments)
        self.assertIn("--reconciliation-enabled", arguments)
        self.assertIn("--reconciliation-diagnostic-only", arguments)
        self.assertEqual(option_value("--center-body-close-radius-pixels"), "7")
        self.assertEqual(option_value("--center-body-min-slice-area"), "31")
        self.assertEqual(option_value("--center-body-seed-tolerance-pixels"), "14.5")
        self.assertEqual(
            option_value("--center-body-propagation-dilation-pixels"),
            "6",
        )
        self.assertEqual(option_value("--center-body-min-overlap"), "0.23")
        self.assertEqual(option_value("--center-body-min-area-ratio"), "0.29")
        self.assertEqual(option_value("--center-body-max-area-ratio"), "2.75")
        self.assertEqual(
            option_value("--center-body-min-axial-evidence-fraction"),
            "0.41",
        )
        self.assertIn("--candidate-axial-seed-fallback-enabled", arguments)
        self.assertEqual(
            option_value("--candidate-axial-seed-fallback-fraction"),
            "0.19",
        )
        self.assertTrue(spec.candidate_local_evidence_fallback_enabled)
        self.assertAlmostEqual(spec.candidate_local_evidence_roi_scale, 1.75)
        self.assertAlmostEqual(spec.candidate_local_evidence_low_percentile, 61.0)
        self.assertAlmostEqual(spec.candidate_local_evidence_high_percentile, 88.0)
        self.assertEqual(spec.candidate_local_evidence_min_positive_voxels, 11)
        self.assertAlmostEqual(
            spec.candidate_local_evidence_min_slice_area_fraction,
            0.14,
        )
        self.assertIn("--candidate-local-evidence-fallback-enabled", arguments)
        self.assertEqual(
            option_value("--candidate-local-evidence-roi-scale"),
            "1.75",
        )
        self.assertEqual(
            option_value("--candidate-local-evidence-low-percentile"),
            "61.0",
        )
        self.assertEqual(
            option_value("--candidate-local-evidence-high-percentile"),
            "88.0",
        )
        self.assertEqual(
            option_value("--candidate-local-evidence-min-positive-voxels"),
            "11",
        )
        self.assertEqual(
            option_value("--candidate-local-evidence-min-slice-area-fraction"),
            "0.14",
        )
        self.assertTrue(spec.candidate_adaptive_evidence_controller_enabled)
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_target_prior_occupancy,
            0.73,
        )
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_min_occupancy_gain,
            0.04,
        )
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_max_shell_leakage,
            0.91,
        )
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_min_interior_contrast_support,
            0.07,
        )
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_max_added_neighbor_overlap,
            0.29,
        )
        self.assertIn(
            "--candidate-adaptive-evidence-controller-enabled",
            arguments,
        )
        self.assertEqual(
            option_value("--candidate-adaptive-evidence-target-prior-occupancy"),
            "0.73",
        )
        self.assertEqual(
            option_value("--candidate-adaptive-evidence-min-occupancy-gain"),
            "0.04",
        )
        self.assertEqual(
            option_value("--candidate-adaptive-evidence-max-shell-leakage"),
            "0.91",
        )
        self.assertEqual(
            option_value(
                "--candidate-adaptive-evidence-min-interior-contrast-support"
            ),
            "0.07",
        )
        self.assertEqual(
            option_value(
                "--candidate-adaptive-evidence-max-added-neighbor-overlap"
            ),
            "0.29",
        )
        self.assertTrue(spec.candidate_safe_geometry_fallback_enabled)
        self.assertAlmostEqual(spec.candidate_safe_geometry_fallback_scale, 0.57)
        self.assertIn("--candidate-safe-geometry-fallback-enabled", arguments)
        self.assertEqual(
            option_value("--candidate-safe-geometry-fallback-scale"),
            "0.57",
        )
        self.assertTrue(spec.candidate_raw_intensity_completion_enabled)
        self.assertIn(
            "--candidate-raw-intensity-completion-enabled",
            arguments,
        )
        self.assertEqual(
            option_value("--candidate-raw-intensity-completion-xy-sigma"),
            "1.3",
        )
        self.assertEqual(
            option_value("--candidate-raw-intensity-completion-z-sigma"),
            "0.7",
        )
        self.assertEqual(
            option_value("--candidate-raw-intensity-completion-prior-scale"),
            "0.95",
        )
        self.assertEqual(
            option_value("--candidate-raw-intensity-completion-shell-scale"),
            "1.4",
        )
        self.assertEqual(
            option_value(
                "--candidate-raw-intensity-completion-close-radius-pixels"
            ),
            "2",
        )
        self.assertTrue(spec.ownership_axial_tail_trim_enabled)
        self.assertIn("--ownership-axial-tail-trim-enabled", arguments)
        self.assertEqual(option_value("--reconciliation-min-evidence-iou"), "0.81")
        self.assertEqual(
            option_value("--reconciliation-min-evidence-containment"),
            "0.92",
        )

    def test_candidate_axial_seed_fallback_is_default_off_and_strictly_bounded(self) -> None:
        config = Path(self.settings_dir.name) / "Pavac_axial_fallback.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n",
            encoding="utf-8",
        )
        spec = fine_topology_prototype_spec(config)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertFalse(spec.candidate_axial_seed_fallback_enabled)

        for invalid in ("0.30", "0.31", ".nan"):
            with self.subTest(invalid=invalid):
                config.write_text(
                    "prob:\n"
                    "  fineTopologyPrototypeEnabled: true\n"
                    "  fineTopologyV2Enabled: true\n"
                    "  fineTopologyMultiInstanceEnabled: true\n"
                    "  fineTopologyCenterBodyMinAxialEvidenceFraction: 0.30\n"
                    "  fineTopologyCandidateAxialSeedFallbackEnabled: true\n"
                    f"  fineTopologyCandidateAxialSeedFallbackFraction: {invalid}\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(
                    ValueError,
                    "fineTopologyCandidateAxialSeedFallbackFraction",
                ):
                    fine_topology_prototype_spec(config)

    def test_candidate_safe_geometry_fallback_is_default_off_and_strictly_bounded(self) -> None:
        config = Path(self.settings_dir.name) / "safe_geometry_fallback.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n",
            encoding="utf-8",
        )
        spec = fine_topology_prototype_spec(config)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertFalse(spec.candidate_safe_geometry_fallback_enabled)
        self.assertAlmostEqual(spec.candidate_safe_geometry_fallback_scale, 0.60)

        for invalid in ("0", "-0.01", "1.01", ".nan"):
            with self.subTest(invalid=invalid):
                config.write_text(
                    "prob:\n"
                    "  fineTopologyPrototypeEnabled: true\n"
                    "  fineTopologyV2Enabled: true\n"
                    "  fineTopologyMultiInstanceEnabled: true\n"
                    "  fineTopologyCandidateSafeGeometryFallbackEnabled: true\n"
                    f"  fineTopologyCandidateSafeGeometryFallbackScale: {invalid}\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(
                    ValueError,
                    "fineTopologyCandidateSafeGeometryFallbackScale",
                ):
                    fine_topology_prototype_spec(config)

        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyCandidateSafeGeometryFallbackEnabled: true\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            ValueError,
            "fineTopologyCandidateSafeGeometryFallbackEnabled requires",
        ):
            fine_topology_prototype_spec(config)

    def test_raw_intensity_completion_is_default_off_and_requires_valid_shell(self) -> None:
        config = Path(self.settings_dir.name) / "raw_completion.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n",
            encoding="utf-8",
        )
        spec = fine_topology_prototype_spec(config)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertFalse(spec.candidate_raw_intensity_completion_enabled)
        self.assertFalse(spec.ownership_axial_tail_trim_enabled)

        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologyCandidateRawIntensityCompletionEnabled: true\n"
            "  fineTopologyCandidateRawIntensityCompletionPriorScale: 1.0\n"
            "  fineTopologyCandidateRawIntensityCompletionShellScale: 1.0\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "ShellScale"):
            fine_topology_prototype_spec(config)

        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyOwnershipAxialTailTrimEnabled: true\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "AxialTailTrimEnabled requires"):
            fine_topology_prototype_spec(config)

    def test_candidate_local_evidence_fallback_is_default_off_and_strictly_bounded(self) -> None:
        config = Path(self.settings_dir.name) / "local_evidence_fallback.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n",
            encoding="utf-8",
        )
        spec = fine_topology_prototype_spec(config)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertFalse(spec.candidate_local_evidence_fallback_enabled)
        self.assertAlmostEqual(spec.candidate_local_evidence_roi_scale, 1.50)
        self.assertAlmostEqual(spec.candidate_local_evidence_low_percentile, 65.0)
        self.assertAlmostEqual(spec.candidate_local_evidence_high_percentile, 90.0)
        self.assertEqual(spec.candidate_local_evidence_min_positive_voxels, 8)
        self.assertAlmostEqual(
            spec.candidate_local_evidence_min_slice_area_fraction,
            0.08,
        )

        invalid_settings = (
            ("fineTopologyCandidateLocalEvidenceRoiScale", "0.99"),
            ("fineTopologyCandidateLocalEvidenceRoiScale", ".nan"),
            ("fineTopologyCandidateLocalEvidenceHighPercentile", "101"),
            ("fineTopologyCandidateLocalEvidenceMinPositiveVoxels", "0"),
            ("fineTopologyCandidateLocalEvidenceMinPositiveVoxels", "1.5"),
            ("fineTopologyCandidateLocalEvidenceMinSliceAreaFraction", "-0.01"),
        )
        for setting_name, setting_value in invalid_settings:
            with self.subTest(setting_name=setting_name, setting_value=setting_value):
                config.write_text(
                    "prob:\n"
                    "  fineTopologyPrototypeEnabled: true\n"
                    "  fineTopologyV2Enabled: true\n"
                    "  fineTopologyMultiInstanceEnabled: true\n"
                    "  fineTopologyCandidateLocalEvidenceFallbackEnabled: true\n"
                    f"  {setting_name}: {setting_value}\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, setting_name):
                    fine_topology_prototype_spec(config)

        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyCandidateLocalEvidenceFallbackEnabled: true\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            ValueError,
            "fineTopologyCandidateLocalEvidenceFallbackEnabled requires",
        ):
            fine_topology_prototype_spec(config)

        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologyCandidateLocalEvidenceFallbackEnabled: true\n"
            "  fineTopologyCandidateLocalEvidenceLowPercentile: 90\n"
            "  fineTopologyCandidateLocalEvidenceHighPercentile: 90\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            ValueError,
            "fineTopologyCandidateLocalEvidenceLowPercentile",
        ):
            fine_topology_prototype_spec(config)

    def test_fine_topology_reconciliation_thresholds_must_be_finite_unit_intervals(self) -> None:
        config = Path(self.settings_dir.name) / "invalid_reconciliation_threshold.yaml"
        invalid_settings = (
            ("fineTopologyReconciliationMinEvidenceIoU", "-0.01"),
            ("fineTopologyReconciliationMinEvidenceIoU", "1.01"),
            ("fineTopologyReconciliationMinEvidenceContainment", ".nan"),
        )
        for setting_name, setting_value in invalid_settings:
            with self.subTest(setting_name=setting_name, setting_value=setting_value):
                config.write_text(
                    "prob:\n"
                    "  fineTopologyPrototypeEnabled: true\n"
                    "  fineTopologyV2Enabled: true\n"
                    "  fineTopologyMultiInstanceEnabled: true\n"
                    f"  {setting_name}: {setting_value}\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, setting_name):
                    fine_topology_prototype_spec(config)

    def test_candidate_adaptive_evidence_controller_is_default_off_and_bounded(self) -> None:
        config = Path(self.settings_dir.name) / "adaptive_evidence.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n",
            encoding="utf-8",
        )
        spec = fine_topology_prototype_spec(config)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertFalse(spec.candidate_adaptive_evidence_controller_enabled)
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_target_prior_occupancy,
            0.75,
        )
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_min_occupancy_gain,
            0.03,
        )
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_max_shell_leakage,
            0.95,
        )
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_min_interior_contrast_support,
            0.05,
        )
        self.assertAlmostEqual(
            spec.candidate_adaptive_evidence_max_added_neighbor_overlap,
            0.35,
        )

        invalid_settings = (
            ("fineTopologyCandidateAdaptiveEvidenceTargetPriorOccupancy", "0"),
            ("fineTopologyCandidateAdaptiveEvidenceMinOccupancyGain", ".nan"),
            ("fineTopologyCandidateAdaptiveEvidenceMaxShellLeakage", "1.01"),
            (
                "fineTopologyCandidateAdaptiveEvidenceMinInteriorContrastSupport",
                "-0.01",
            ),
            ("fineTopologyCandidateAdaptiveEvidenceMaxAddedNeighborOverlap", "-0.01"),
        )
        for setting_name, setting_value in invalid_settings:
            with self.subTest(setting_name=setting_name):
                config.write_text(
                    "prob:\n"
                    "  fineTopologyPrototypeEnabled: true\n"
                    "  fineTopologyV2Enabled: true\n"
                    "  fineTopologyMultiInstanceEnabled: true\n"
                    "  fineTopologyCandidateAdaptiveEvidenceControllerEnabled: true\n"
                    f"  {setting_name}: {setting_value}\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, setting_name):
                    fine_topology_prototype_spec(config)

        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyCandidateAdaptiveEvidenceControllerEnabled: true\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            ValueError,
            "fineTopologyCandidateAdaptiveEvidenceControllerEnabled requires",
        ):
            fine_topology_prototype_spec(config)

    def test_multi_instance_subvoxel_surface_v2_settings_are_separately_gated(self) -> None:
        config = Path(self.settings_dir.name) / "Pavac_surface_v2.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologySurfaceEnabled: true\n"
            "  fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled: true\n"
            "  fineTopologyMultiInstanceSurfaceZUpsampleFactor: 4\n"
            "  fineTopologyMultiInstanceSurfaceInterpolationOrder: 2\n"
            "  fineTopologyMultiInstanceSurfaceSmoothingMicrons: 0.09\n",
            encoding="utf-8",
        )

        spec = fine_topology_prototype_spec(config)

        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertTrue(spec.multi_instance_surface_subvoxel_v2_enabled)
        self.assertEqual(spec.multi_instance_surface_z_upsample_factor, 4)
        self.assertEqual(spec.multi_instance_surface_interpolation_order, 2)
        self.assertAlmostEqual(spec.multi_instance_surface_smoothing_microns, 0.09)
        # The A549 subvoxel switch remains independent and default-off.
        self.assertFalse(spec.surface_subvoxel_enabled)

    def test_multi_instance_subvoxel_surface_v2_requires_the_exact_gate_name(self) -> None:
        config = Path(self.settings_dir.name) / "Pavac_surface_v2_old_gate.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologySurfaceEnabled: true\n"
            # This former draft spelling remains an unknown key. It must not
            # silently activate experimental display geometry in old YAMLs.
            "  fineTopologyMultiInstanceSubvoxelSurfaceV2Enabled: true\n",
            encoding="utf-8",
        )

        spec = fine_topology_prototype_spec(config)

        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertFalse(spec.multi_instance_surface_subvoxel_v2_enabled)

    def test_multi_instance_subvoxel_surface_v2_parser_rejects_unsafe_values(self) -> None:
        config = Path(self.settings_dir.name) / "invalid_Pavac_surface_v2.yaml"
        invalid_settings = (
            ("fineTopologyMultiInstanceSurfaceZUpsampleFactor", "1"),
            ("fineTopologyMultiInstanceSurfaceZUpsampleFactor", "4.5"),
            ("fineTopologyMultiInstanceSurfaceZUpsampleFactor", "17"),
            ("fineTopologyMultiInstanceSurfaceInterpolationOrder", "0"),
            ("fineTopologyMultiInstanceSurfaceInterpolationOrder", "4"),
            ("fineTopologyMultiInstanceSurfaceSmoothingMicrons", "-0.01"),
            ("fineTopologyMultiInstanceSurfaceSmoothingMicrons", "0.51"),
            ("fineTopologyMultiInstanceSurfaceSmoothingMicrons", ".nan"),
        )
        for setting_name, setting_value in invalid_settings:
            with self.subTest(setting_name=setting_name, setting_value=setting_value):
                config.write_text(
                    "prob:\n"
                    "  fineTopologyPrototypeEnabled: true\n"
                    "  fineTopologyV2Enabled: true\n"
                    "  fineTopologyMultiInstanceEnabled: true\n"
                    "  fineTopologySurfaceEnabled: true\n"
                    f"  {setting_name}: {setting_value}\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, setting_name):
                    fine_topology_prototype_spec(config)

        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologySurfaceEnabled: true\n"
            "  fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled: true\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "requires fineTopologyMultiInstanceEnabled"):
            fine_topology_prototype_spec(config)

    def test_fine_topology_python_override_is_dependency_checked(self) -> None:
        runtime = Path(self.settings_dir.name) / "fine-shape-python"
        runtime.write_text("stub", encoding="utf-8")
        runtime.chmod(0o755)
        completed = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with (
            patch.dict(os.environ, {"CELL_GENESIS_FINE_TOPOLOGY_PYTHON": str(runtime)}),
            patch(
                "celluniverse_napari_app.editor.initial_state_tool.subprocess.run",
                return_value=completed,
            ) as probe,
        ):
            selected = discover_fine_topology_python()

        self.assertEqual(selected, runtime.resolve())
        self.assertEqual(probe.call_args.args[0][0], str(runtime.resolve()))
        self.assertIn("import cv2, numpy", probe.call_args.args[0])

    def test_fine_topology_script_prefers_the_bundled_runtime_resource(self) -> None:
        scripts_dir = Path(self.settings_dir.name) / "Contents/Resources/CellLumen/scripts"
        scripts_dir.mkdir(parents=True)
        prototype = scripts_dir / "prototype_a549_fine_shape.py"
        prototype.write_text("# bundled prototype\n", encoding="utf-8")

        with patch.dict(os.environ, {"CELL_GENESIS_FINE_TOPOLOGY_SCRIPT": ""}):
            selected = discover_fine_topology_script(scripts_dir)

        self.assertEqual(selected, prototype.resolve())

    def test_fine_topology_v2_script_uses_its_separate_bundled_resource(self) -> None:
        scripts_dir = Path(self.settings_dir.name) / "Contents/Resources/CellLumen/scripts"
        scripts_dir.mkdir(parents=True)
        v1_prototype = scripts_dir / "prototype_a549_fine_shape.py"
        v2_prototype = scripts_dir / "prototype_a549_fine_shape_v2.py"
        v1_prototype.write_text("# bundled v1 prototype\n", encoding="utf-8")
        v2_prototype.write_text("# bundled v2 prototype\n", encoding="utf-8")

        with patch.dict(os.environ, {"CELL_GENESIS_FINE_TOPOLOGY_SCRIPT": ""}):
            selected = discover_fine_topology_script(scripts_dir, v2_enabled=True)

        self.assertEqual(selected, v2_prototype.resolve())

    def test_fine_topology_script_override_precedes_the_bundled_resource(self) -> None:
        scripts_dir = Path(self.settings_dir.name) / "Contents/Resources/CellLumen/scripts"
        scripts_dir.mkdir(parents=True)
        (scripts_dir / "prototype_a549_fine_shape.py").write_text("# bundled\n", encoding="utf-8")
        override = Path(self.settings_dir.name) / "override_fine_shape.py"
        override.write_text("# override\n", encoding="utf-8")

        with patch.dict(os.environ, {"CELL_GENESIS_FINE_TOPOLOGY_SCRIPT": str(override)}):
            selected = discover_fine_topology_script(scripts_dir)

        self.assertEqual(selected, override.resolve())

    def test_fine_topology_failure_preserves_the_valid_body_csv(self) -> None:
        csv_path = Path(self.settings_dir.name) / "body.csv"
        csv_path.write_text("x,y,z\n1,2,3\n", encoding="utf-8")
        with patch.object(self.editor, "_complete_auto_detection_import") as complete:
            self.editor._complete_body_after_fine_topology_failure(
                csv_path,
                "prototype dependency unavailable",
            )

        complete.assert_called_once()
        self.assertEqual(complete.call_args.args[0], csv_path)
        self.assertIn("body detection succeeded", complete.call_args.kwargs["completion_detail"])
        self.assertIsNone(self.editor._fine_topology_mask_path)

    def test_fine_topology_layer_is_independent_and_visibility_can_toggle(self) -> None:
        from napari.components import Dims

        class FakeLayer:
            def __init__(self, data, name, **kwargs):
                self.data = data
                self.name = name
                self.visible = True
                self.mode = "pan_zoom"
                self.editable = True
                for key, value in kwargs.items():
                    setattr(self, key, value)

        class FakeLayers(dict):
            def remove(self, layer):
                self.pop(layer.name, None)

        class FakeViewer:
            def __init__(self):
                self.layers = FakeLayers()
                self.dims = Dims(ndim=3, ndisplay=3)

            def add_labels(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

        shape = (3, 8, 10)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[1, 2:6, 3:8] = 255
        mask_path = Path(self.settings_dir.name) / "union_mask.tif"
        tifffile.imwrite(mask_path, mask)
        self.editor.volume = np.zeros(shape, dtype=np.uint16)
        self.editor._close_approved = True
        self.editor.napari_viewer = FakeViewer()
        self.editor._raise_interaction_point_layers = lambda: None

        self.editor._load_fine_topology_layer(mask_path)

        self.assertIn(FINE_SHAPE_LAYER_NAME, self.editor.napari_viewer.layers)
        layer = self.editor.napari_viewer.layers[FINE_SHAPE_LAYER_NAME]
        self.assertEqual(set(np.unique(layer.data)), {0, 1})
        self.assertFalse(layer.editable)
        self.assertEqual(layer.opacity, 0.5)
        self.assertTrue(self.editor.fine_shape_visibility_button.isEnabled())
        self.assertEqual(self.editor.fine_shape_visibility_button.text(), "ON")

        self.editor.fine_shape_opacity_slider.setValue(34, emit=True)
        self.assertEqual(self.editor.fine_shape_opacity.value(), 0.34)
        self.assertEqual(layer.opacity, 0.34)
        self.editor.fine_shape_opacity.setValue(0.62)
        self.assertEqual(self.editor.fine_shape_opacity_slider.value(), 62)
        self.assertEqual(layer.opacity, 0.62)

        self.editor.toggle_fine_shape_visibility()
        self.assertFalse(layer.visible)
        self.assertEqual(self.editor.fine_shape_visibility_button.text(), "OFF")
        self.editor._clear_fine_topology_layer()
        self.assertNotIn(FINE_SHAPE_LAYER_NAME, self.editor.napari_viewer.layers)
        self.assertFalse(self.editor.fine_shape_visibility_button.isEnabled())

    def test_multi_instance_layer_preserves_integer_ids_and_uses_categorical_colors(self) -> None:
        class FakeLayer:
            def __init__(self, data, name, **kwargs):
                self.data = data
                self.name = name
                self.visible = True
                self.mode = "pan_zoom"
                self.editable = True
                for key, value in kwargs.items():
                    setattr(self, key, value)

        class FakeLayers(dict):
            def remove(self, layer):
                self.pop(layer.name, None)

        class FakeViewer:
            def __init__(self):
                self.layers = FakeLayers()

            def add_labels(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

        config = Path(self.settings_dir.name) / "Pavac_multi_labels.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologyCompetitiveOwnershipEnabled: true\n",
            encoding="utf-8",
        )
        shape = (5, 12, 15)
        instance_labels = np.zeros(shape, dtype=np.uint16)
        instance_labels[1:4, 2:7, 2:6] = 2
        instance_labels[1:4, 5:10, 8:13] = 400
        mask_path = Path(self.settings_dir.name) / "instance_labels.tif"
        tifffile.imwrite(mask_path, instance_labels)
        self.editor.volume = np.zeros(shape, dtype=np.uint16)
        self.editor._close_approved = True
        self.editor.napari_viewer = FakeViewer()
        self.editor._fine_topology_spec = fine_topology_prototype_spec(config)
        self.editor._raise_interaction_point_layers = lambda: None

        self.editor._load_fine_topology_layer(mask_path)

        layer = self.editor.napari_viewer.layers[FINE_SHAPE_LAYER_NAME]
        self.assertEqual(layer.data.dtype, np.uint16)
        self.assertEqual(set(np.unique(layer.data)), {0, 2, 400})
        self.assertEqual(layer.rendering, "iso_categorical")
        # Omitting the frozen single-cell color dictionary asks Napari to use
        # its categorical label colors, so every preserved ID is distinguishable.
        self.assertFalse(hasattr(layer, "color"))

    def test_multi_instance_layer_routes_explicit_surface_v2_settings(self) -> None:
        class FakeLayer:
            def __init__(self, data, name, **kwargs):
                self.data = data
                self.name = name
                self.visible = True
                self.mode = "pan_zoom"
                self.editable = True
                for key, value in kwargs.items():
                    setattr(self, key, value)

        class FakeLayers(dict):
            def remove(self, layer):
                self.pop(layer.name, None)

        class FakeViewer:
            def __init__(self):
                self.layers = FakeLayers()

            def add_labels(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

            def add_surface(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

        config = Path(self.settings_dir.name) / "Pavac_multi_surface_v2.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologySurfaceEnabled: true\n"
            "  fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled: true\n"
            "  fineTopologyMultiInstanceSurfaceZUpsampleFactor: 4\n"
            "  fineTopologyMultiInstanceSurfaceInterpolationOrder: 2\n"
            "  fineTopologyMultiInstanceSurfaceSmoothingMicrons: 0.07\n",
            encoding="utf-8",
        )
        labels = np.zeros((6, 15, 18), dtype=np.uint16)
        labels[1:5, 3:11, 4:12] = 7
        mask_path = Path(self.settings_dir.name) / "instance_labels.tif"
        tifffile.imwrite(mask_path, labels)
        self.editor.volume = np.zeros(labels.shape, dtype=np.uint16)
        self.editor._close_approved = True
        self.editor.voxel_z.setValue(0.65)
        self.editor.voxel_y.setValue(0.1625)
        self.editor.voxel_x.setValue(0.1625)
        self.editor.napari_viewer = FakeViewer()
        self.editor._fine_topology_spec = fine_topology_prototype_spec(config)
        self.editor._raise_interaction_point_layers = lambda: None

        with patch(
            "celluniverse_napari_app.editor.initial_state_tool."
            "build_fine_topology_instance_surface_mesh",
            wraps=build_fine_topology_instance_surface_mesh,
        ) as mesh_builder:
            self.editor._load_fine_topology_layer(mask_path)

        self.assertEqual(mesh_builder.call_count, 1)
        call = mesh_builder.call_args
        self.assertTrue(call.kwargs["subvoxel_enabled"])
        self.assertEqual(call.kwargs["z_upsample_factor"], 4)
        self.assertEqual(call.kwargs["interpolation_order"], 2)
        self.assertAlmostEqual(call.kwargs["smoothing_microns"], 0.07)
        surface = self.editor.napari_viewer.layers[FINE_SHAPE_SURFACE_LAYER_NAME]
        self.assertGreater(len(surface.data[0]), 0)
        self.assertFalse(
            self.editor.napari_viewer.layers[FINE_SHAPE_LAYER_NAME].visible
        )

    def test_dense_v3_surface_uses_compact_direct_fallback_after_memory_guard(self) -> None:
        class FakeLayer:
            def __init__(self, data, name, **kwargs):
                self.data = data
                self.name = name
                self.visible = True
                self.mode = "pan_zoom"
                self.editable = True
                for key, value in kwargs.items():
                    setattr(self, key, value)

        class FakeLayers(dict):
            def remove(self, layer):
                self.pop(layer.name, None)

        class FakeViewer:
            def __init__(self):
                self.layers = FakeLayers()

            def add_labels(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

            def add_surface(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

        config = Path(self.settings_dir.name) / "dense_v3.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologyMultiInstanceEnabled: true\n"
            "  fineTopologySurfaceEnabled: true\n"
            "  fineTopologyMultiInstanceSurfaceSubvoxelV2Enabled: true\n"
            "  fineTopologyMultiInstanceSurfaceContinuousBoundV3Enabled: true\n",
            encoding="utf-8",
        )
        labels = np.zeros((6, 16, 20), dtype=np.uint16)
        labels[1:5, 2:9, 2:8] = 2
        labels[1:5, 7:14, 11:18] = 9
        mask_path = Path(self.settings_dir.name) / "instance_labels.tif"
        tifffile.imwrite(mask_path, labels)
        mask_path.with_name("instance_surface_sources_v3.npz").write_bytes(b"stub")
        self.editor.volume = np.zeros(labels.shape, dtype=np.uint16)
        self.editor.napari_viewer = FakeViewer()
        self.editor._fine_topology_spec = fine_topology_prototype_spec(config)
        self.editor._raise_interaction_point_layers = lambda: None

        with patch(
            "celluniverse_napari_app.editor.initial_state_tool."
            "build_fine_topology_instance_continuous_bound_v3_surface_mesh",
            side_effect=ValueError(
                "FineShape V3 continuous ownership would exceed 768 MiB; reduce Z upsample"
            ),
        ), patch(
            "celluniverse_napari_app.editor.initial_state_tool."
            "build_fine_topology_instance_surface_mesh",
            wraps=build_fine_topology_instance_surface_mesh,
        ) as fallback:
            self.editor._load_fine_topology_layer(mask_path)

        self.assertEqual(fallback.call_count, 1)
        self.assertFalse(fallback.call_args.kwargs["subvoxel_enabled"])
        self.assertEqual(fallback.call_args.kwargs["z_upsample_factor"], 1)
        surface = self.editor.napari_viewer.layers[FINE_SHAPE_SURFACE_LAYER_NAME]
        self.assertEqual(set(np.unique(surface.data[2])), {2.0, 9.0})

    def test_per_instance_surface_mesh_keeps_touching_noncontiguous_labels_separate(self) -> None:
        labels = np.zeros((7, 12, 14), dtype=np.uint16)
        # The two cells share a complete face in the binary union. Meshing that
        # union once would erase their ownership interface and fuse the result.
        labels[1:6, 2:10, 2:5] = 2
        labels[1:6, 2:10, 5:9] = 9
        original = labels.copy()
        spacing = np.asarray((2.0, 0.5, 0.25), dtype=np.float32)

        mesh = build_fine_topology_instance_surface_mesh(
            labels,
            spacing,
            step_size=1,
        )

        self.assertEqual(mesh.method, "per_instance_direct_binary_marching_cubes")
        self.assertEqual(set(np.unique(mesh.values)), {2.0, 9.0})
        face_values = mesh.values[mesh.faces]
        self.assertTrue(np.all(face_values == face_values[:, :1]))
        self.assertEqual(set(np.unique(face_values[:, 0])), {2.0, 9.0})
        self.assertGreater(np.count_nonzero(face_values[:, 0] == 2.0), 0)
        self.assertGreater(np.count_nonzero(face_values[:, 0] == 9.0), 0)

        label_two_vertices = mesh.vertices[mesh.values == 2.0]
        label_nine_vertices = mesh.vertices[mesh.values == 9.0]
        expected_interface_x = 4.5 * float(spacing[2])
        self.assertAlmostEqual(
            float(label_two_vertices[:, 2].max()),
            expected_interface_x,
        )
        self.assertAlmostEqual(
            float(label_nine_vertices[:, 2].min()),
            expected_interface_x,
        )
        self.assertAlmostEqual(
            float(label_two_vertices[:, 0].min()),
            0.5 * float(spacing[0]),
        )
        np.testing.assert_array_equal(labels, original)

    def test_multi_instance_subvoxel_surface_v2_refines_each_label_without_mutating_ids(self) -> None:
        labels = np.zeros((8, 22, 26), dtype=np.uint16)
        z, y, x = np.indices(labels.shape)
        first = (
            np.square((z - 3.0) / 2.2)
            + np.square((y - 10.0) / 6.0)
            + np.square((x - 8.0) / 5.0)
            <= 1.0
        )
        second = (
            np.square((z - 3.5) / 2.4)
            + np.square((y - 11.0) / 6.0)
            + np.square((x - 17.0) / 5.0)
            <= 1.0
        )
        labels[first] = 3
        labels[second & ~first] = 11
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

        self.assertEqual(direct.method, "per_instance_direct_binary_marching_cubes")
        self.assertEqual(
            refined.method,
            "per_instance_subvoxel_signed_distance_marching_cubes",
        )
        self.assertEqual(refined.z_upsample_factor, 4)
        self.assertEqual(set(np.unique(refined.values)), {3.0, 11.0})
        refined_face_values = refined.values[refined.faces]
        self.assertTrue(np.all(refined_face_values == refined_face_values[:, :1]))
        self.assertEqual(set(np.unique(refined_face_values[:, 0])), {3.0, 11.0})
        self.assertTrue(np.isfinite(refined.vertices).all())
        self.assertTrue(np.isfinite(refined.values).all())
        self.assertGreater(
            len(np.unique(np.round(refined.vertices[:, 0], decimals=5))),
            len(np.unique(np.round(direct.vertices[:, 0], decimals=5))),
        )
        np.testing.assert_array_equal(labels, original)

    def test_fine_topology_triangle_surface_uses_physical_vertices_and_shared_controls(self) -> None:
        class FakeLayer:
            def __init__(self, data, name, **kwargs):
                self.data = data
                self.name = name
                self.visible = True
                self.mode = "pan_zoom"
                self.editable = True
                for key, value in kwargs.items():
                    setattr(self, key, value)

        class FakeLayers(dict):
            def remove(self, layer):
                self.pop(layer.name, None)

        class FakeViewer:
            def __init__(self):
                self.layers = FakeLayers()

            def add_labels(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

            def add_surface(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

        config = Path(self.settings_dir.name) / "A549_FineShape_mesh_v2.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologyV2Enabled: true\n"
            "  fineTopologySurfaceEnabled: true\n"
            "  fineTopologySurfaceStepSize: 1\n"
            "  fineTopologySurfaceShowLabels: false\n"
            "  fineTopologySurfaceWireframeEnabled: true\n"
            "  fineTopologySurfaceMinComponentVoxels: 10\n",
            encoding="utf-8",
        )
        shape = (7, 12, 14)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[1:6, 2:10, 3:12] = 255
        mask[0, 0, 0] = 255
        mask_path = Path(self.settings_dir.name) / "union_mask_mesh.tif"
        tifffile.imwrite(mask_path, mask)
        self.editor.volume = np.zeros(shape, dtype=np.uint16)
        self.editor._close_approved = True
        self.editor.voxel_z.setValue(2.0)
        self.editor.voxel_y.setValue(0.5)
        self.editor.voxel_x.setValue(0.25)
        self.editor.napari_viewer = FakeViewer()
        self.editor._fine_topology_spec = fine_topology_prototype_spec(config)
        self.editor._raise_interaction_point_layers = lambda: None

        with patch.object(
            self.editor,
            "_fine_shape_surface_colormap",
            return_value="test-purple-colormap",
        ):
            self.editor._load_fine_topology_layer(mask_path)

        layers = self.editor.napari_viewer.layers
        self.assertIn(FINE_SHAPE_LAYER_NAME, layers)
        self.assertIn(FINE_SHAPE_SURFACE_LAYER_NAME, layers)
        label_layer = layers[FINE_SHAPE_LAYER_NAME]
        surface_layer = layers[FINE_SHAPE_SURFACE_LAYER_NAME]
        vertices, faces, values = surface_layer.data
        self.assertEqual(vertices.ndim, 2)
        self.assertEqual(vertices.shape[1], 3)
        self.assertGreater(vertices.shape[0], 0)
        self.assertEqual(faces.ndim, 2)
        self.assertEqual(faces.shape[1], 3)
        self.assertGreater(faces.shape[0], 0)
        self.assertEqual(values.shape, (vertices.shape[0],))
        self.assertTrue(np.isfinite(vertices).all())
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(int(label_layer.data.sum()), (5 * 8 * 9) + 1)
        # Marching Cubes has already converted ZYX vertices to physical units.
        # A 4-voxel Z extent must therefore be visibly larger than the 8-voxel
        # Y or X extents under the deliberately anisotropic test calibration.
        physical_extent = np.ptp(vertices, axis=0)
        self.assertGreater(physical_extent[0], physical_extent[1])
        self.assertGreater(physical_extent[1], physical_extent[2])
        self.assertGreaterEqual(float(vertices.min()), 0.0)
        self.assertFalse(hasattr(surface_layer, "scale"))
        self.assertEqual(surface_layer.colormap, "test-purple-colormap")
        self.assertEqual(surface_layer.wireframe["visible"], True)
        # The cage takes its colour and opacity from the Edges row now, not
        # from the face fill it used to share, so this is the Edges swatch at
        # the Edges opacity rather than the FineShape one.
        np.testing.assert_allclose(
            surface_layer.wireframe["color"],
            np.asarray((0.13333334, 0.77254903, 0.36862746, 0.42)),
            atol=1e-6,
        )
        self.assertFalse(label_layer.visible)
        self.assertTrue(surface_layer.visible)
        self.assertEqual(surface_layer.opacity, 0.5)
        self.assertTrue(self.editor.fine_shape_surface_color_button.isEnabled())

        with patch.object(
            self.editor,
            "_fine_shape_surface_colormap",
            return_value="chosen-purple-colormap",
        ):
            self.editor._set_display_control_color("fine_shape", "#7C3AED")
        self.assertEqual(
            self.editor.fine_shape_surface_color_button.swatchColor().name().upper(),
            "#7C3AED",
        )
        self.assertEqual(surface_layer.colormap, "chosen-purple-colormap")
        # Faces fills the mesh and Edges draws the cage, so recolouring the
        # fill must leave the wireframe alone. It used to drag it along.
        np.testing.assert_allclose(
            surface_layer.wireframe["color"],
            np.asarray((0.13333334, 0.77254903, 0.36862746, 0.42)),
            atol=1e-6,
        )

        self.editor.fine_shape_opacity_slider.setValue(27, emit=True)
        self.assertEqual(label_layer.opacity, 0.27)
        self.assertEqual(surface_layer.opacity, 0.27)
        self.assertAlmostEqual(
            float(surface_layer.wireframe["color"][3]),
            0.42,
            msg="face fill opacity must not move the wireframe",
        )

        # The Edges row is what does move it.
        self.editor._set_display_control_color("segmentation", "#FF8800")
        np.testing.assert_allclose(
            surface_layer.wireframe["color"][:3],
            np.asarray((1.0, 136 / 255, 0.0)),
            atol=1e-6,
        )
        self.editor.segmentation_gt_opacity_slider.setValue(80, emit=True)
        self.assertAlmostEqual(float(surface_layer.wireframe["color"][3]), 0.80)

        self.editor.toggle_fine_shape_visibility()
        self.assertFalse(label_layer.visible)
        # Faces off no longer hides the surface. The Edges row draws its cage
        # from this same layer, so it stays on with the fill switched off and
        # only _mesh_faces_visible says which of the two is showing.
        self.assertFalse(self.editor._mesh_faces_visible)
        self.assertTrue(surface_layer.visible)
        self.assertEqual(self.editor.fine_shape_visibility_button.text(), "OFF")
        self.editor.toggle_fine_shape_visibility()
        self.assertFalse(label_layer.visible)
        self.assertTrue(surface_layer.visible)
        self.assertEqual(self.editor.fine_shape_visibility_button.text(), "ON")

        self.editor._clear_fine_topology_layer()
        self.assertNotIn(FINE_SHAPE_LAYER_NAME, layers)
        self.assertNotIn(FINE_SHAPE_SURFACE_LAYER_NAME, layers)
        self.assertFalse(self.editor.fine_shape_visibility_button.isEnabled())

    def test_subvoxel_surface_restores_automatic_body_curvature_without_mutating_masks(self) -> None:
        shape = (9, 49, 55)
        spacing = (1.0, 0.126, 0.126)
        z, y, x = np.indices(shape)
        center = np.asarray([4.0, 24.0, 27.0])
        radii = np.asarray([3.6, 18.0, 22.0])
        body = (
            np.square((z - center[0]) / radii[0])
            + np.square((y - center[1]) / radii[1])
            + np.square((x - center[2]) / radii[2])
            <= 1.0
        )
        protrusions = np.zeros(shape, dtype=bool)
        protrusions[3:6, 20:23, 45:53] = True
        union = body | protrusions
        original_union = union.copy()
        original_body = body.copy()
        original_protrusions = protrusions.copy()

        direct = build_fine_topology_surface_mesh(union, spacing)
        refined = build_fine_topology_surface_mesh(
            union,
            spacing,
            subvoxel_enabled=True,
            z_upsample_factor=4,
            interpolation_order=1,
            body_smoothing_microns=0.0,
            protrusion_smoothing_microns=0.0,
            automatic_body_curvature_enabled=True,
            body_mask=body,
            protrusion_mask=protrusions,
        )

        self.assertEqual(direct.method, "direct_binary_marching_cubes")
        self.assertEqual(
            refined.method,
            "subvoxel_automatic_body_plus_signed_distance",
        )
        self.assertTrue(refined.automatic_body_curvature_used)
        self.assertEqual(refined.z_upsample_factor, 4)
        self.assertGreater(refined.vertices.shape[0], direct.vertices.shape[0])
        self.assertGreater(refined.faces.shape[0], direct.faces.shape[0])
        self.assertTrue(np.isfinite(refined.vertices).all())
        self.assertTrue(np.isfinite(refined.values).all())

        direct_top = float(direct.vertices[:, 0].max())
        refined_top = float(refined.vertices[:, 0].max())
        direct_flat_fraction = float(
            np.mean(np.isclose(direct.vertices[:, 0], direct_top, atol=1e-5))
        )
        refined_flat_fraction = float(
            np.mean(np.isclose(refined.vertices[:, 0], refined_top, atol=1e-5))
        )
        # Direct Marching Cubes creates a broad half-slice cap.  The automatic
        # body fit produces a curved top with only the apex at maximum Z.
        self.assertGreater(direct_flat_fraction, 0.05)
        self.assertLess(refined_flat_fraction, direct_flat_fraction * 0.05)
        self.assertGreater(
            len(np.unique(np.round(refined.vertices[:, 0], decimals=4))),
            len(np.unique(np.round(direct.vertices[:, 0], decimals=4))) * 10,
        )
        # The branch remains outside the automatic ellipsoid, showing that the
        # refined path did not replace real protrusion evidence with a sphere.
        self.assertGreater(float(refined.vertices[:, 2].max()), 6.0)
        np.testing.assert_array_equal(union, original_union)
        np.testing.assert_array_equal(body, original_body)
        np.testing.assert_array_equal(protrusions, original_protrusions)
        self.assertTrue(self.editor.fine_shape_surface_color_button.isEnabled())

    def test_opt_in_subvoxel_layer_reads_body_and_protrusion_companions(self) -> None:
        class FakeLayer:
            def __init__(self, data, name, **kwargs):
                self.data = data
                self.name = name
                self.visible = True
                self.mode = "pan_zoom"
                self.editable = True
                for key, value in kwargs.items():
                    setattr(self, key, value)

        class FakeLayers(dict):
            def remove(self, layer):
                self.pop(layer.name, None)

        class FakeViewer:
            def __init__(self):
                self.layers = FakeLayers()

            def add_labels(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

            def add_surface(self, data, **kwargs):
                layer = FakeLayer(data, kwargs.pop("name"), **kwargs)
                self.layers[layer.name] = layer
                return layer

        config = Path(self.settings_dir.name) / "A549_FineShape_subvoxel.yaml"
        config.write_text(
            "prob:\n"
            "  fineTopologyPrototypeEnabled: true\n"
            "  fineTopologySurfaceEnabled: true\n"
            "  fineTopologySurfaceSubvoxelEnabled: true\n"
            "  fineTopologySurfaceZUpsampleFactor: 4\n"
            "  fineTopologySurfaceSubvoxelInterpolationOrder: 1\n"
            "  fineTopologySurfaceBodySmoothingMicrons: 0.2\n"
            "  fineTopologySurfaceProtrusionSmoothingMicrons: 0.1\n"
            "  fineTopologySurfaceAutomaticBodyCurvatureEnabled: true\n",
            encoding="utf-8",
        )
        shape = (9, 31, 35)
        z, y, x = np.indices(shape)
        body = (
            np.square((z - 4.0) / 3.4)
            + np.square((y - 15.0) / 10.0)
            + np.square((x - 17.0) / 12.0)
            <= 1.0
        )
        protrusions = np.zeros(shape, dtype=bool)
        protrusions[3:6, 14:17, 27:34] = True
        union = body | protrusions
        mask_path = Path(self.settings_dir.name) / "union_mask.tif"
        tifffile.imwrite(mask_path, union.astype(np.uint8) * 255)
        tifffile.imwrite(mask_path.with_name("body_mask.tif"), body.astype(np.uint8) * 255)
        tifffile.imwrite(
            mask_path.with_name("protrusion_mask.tif"),
            protrusions.astype(np.uint8) * 255,
        )
        self.editor.volume = np.zeros(shape, dtype=np.uint16)
        self.editor._close_approved = True
        self.editor.voxel_z.setValue(1.0)
        self.editor.voxel_y.setValue(0.126)
        self.editor.voxel_x.setValue(0.126)
        self.editor.napari_viewer = FakeViewer()
        self.editor._fine_topology_spec = fine_topology_prototype_spec(config)
        self.editor._raise_interaction_point_layers = lambda: None

        with patch(
            "celluniverse_napari_app.editor.initial_state_tool.build_fine_topology_surface_mesh",
            wraps=build_fine_topology_surface_mesh,
        ) as mesh_builder:
            self.editor._load_fine_topology_layer(mask_path)

        self.assertEqual(mesh_builder.call_count, 1)
        call = mesh_builder.call_args
        self.assertTrue(call.kwargs["subvoxel_enabled"])
        self.assertEqual(call.kwargs["z_upsample_factor"], 4)
        self.assertEqual(call.kwargs["interpolation_order"], 1)
        self.assertAlmostEqual(call.kwargs["body_smoothing_microns"], 0.2)
        self.assertAlmostEqual(call.kwargs["protrusion_smoothing_microns"], 0.1)
        self.assertTrue(call.kwargs["automatic_body_curvature_enabled"])
        np.testing.assert_array_equal(call.kwargs["body_mask"], body)
        np.testing.assert_array_equal(call.kwargs["protrusion_mask"], protrusions)
        surface_layer = self.editor.napari_viewer.layers[
            FINE_SHAPE_SURFACE_LAYER_NAME
        ]
        vertices, faces, _values = surface_layer.data
        self.assertGreater(len(vertices), 0)
        self.assertGreater(len(faces), 0)
        self.assertFalse(
            self.editor.napari_viewer.layers[FINE_SHAPE_LAYER_NAME].visible
        )

    def test_biophysics_profile_is_labeled_as_complete_constraints_pipeline(self) -> None:
        config = Path(self.settings_dir.name) / "C.elegans_BioPhysicsRule.yaml"
        config.write_text(
            "standalone_cell_lumen_biophysics:\n"
            "  enabled: true\n"
            "cellType: ellipsoid\ncell: {}\nsimulation: {}\nprob: {}\n",
            encoding="utf-8",
        )

        self.editor._set_auto_detect_config_path(config)

        self.assertIn("Biological and Physical Constraints", self.editor.auto_config_status.text())
        self.assertEqual(
            self.editor.auto_detect_button.text(),
            "Auto Detect + Biophysical Rules",
        )

    def _record_native_calibration(self, path: Path, scale: float) -> None:
        # Native geometry units come from the run, independently of the viewer.
        self.editor._auto_detect_csv = path
        self.editor._auto_process_output_text = (
            f"CSV output: {path}\nfinalImageShapeRefineEnabled: 0\n"
            f"[CellLumen Dataset] effective_z_scaling={scale}\n"
        )

    def test_biophysics_csv_is_imported_with_one_z_radius_conversion(self) -> None:
        output = Path(self.settings_dir.name) / "biophysics_t001.csv"
        output.write_text(
            "file,name,x,y,z,majorRadius,bRadius,minorRadius\n"
            "t001.tif,cell_a,188,250,16,13,13,56\n"
            "t001.tif,cell_b,387,155,16,13,13,56\n"
            "t001.tif,cell_c,562,268,16,13,13,56\n"
            "t001.tif,cell_d,381,369,16,13,13,56\n",
            encoding="utf-8",
        )
        self.editor.voxel_x.setValue(1.0)
        self.editor.voxel_y.setValue(1.0)
        self.editor.voxel_z.setValue(7.0)
        self._record_native_calibration(output, 7.0)

        imported = self.editor._import_auto_detect_csv(output)

        self.assertEqual(imported, 4)
        self.assertEqual(len(self.editor.cells), 4)
        self.assertTrue(all(cell.c == 8.0 for cell in self.editor.cells))

    @staticmethod
    def _physical_covariance_from_imported_cell(cell: ManualCell, z_scale: float) -> np.ndarray:
        physical_rotation = rotation_matrix(cell).astype(np.float64)
        physical_radii = np.asarray([cell.a, cell.b, cell.c * z_scale])
        return (
            physical_rotation
            @ np.diag(np.square(physical_radii))
            @ physical_rotation.T
        )

    def test_cell_lumen_general_xyz_pca_shape_survives_auto_import(self) -> None:
        output = Path(self.settings_dir.name) / "pca_detection.csv"
        physical_radii = np.asarray([20.0, 5.0, 12.0])
        physical_angles = (0.125, -0.25, np.pi / 4.0)
        output.write_text(
            "file,name,x,y,z,majorRadius,bRadius,minorRadius,theta_x,theta_y,theta_z\n"
            f"t000.tif,tilted,20,30,4,20,5,12,{physical_angles[0]},"
            f"{physical_angles[1]},{physical_angles[2]}\n",
            encoding="utf-8",
        )
        self.editor.voxel_x.setValue(0.1625)
        self.editor.voxel_y.setValue(0.1625)
        self.editor.voxel_z.setValue(0.65)
        self.assertEqual(self.editor.z_display_scale(), 4.0)
        self._record_native_calibration(output, 4.0)

        imported = self.editor._import_auto_detect_csv(output)
        self.editor._close_approved = True

        self.assertEqual(imported, 1)
        cell = self.editor.cells[0]
        physical_rotation = rotation_matrix_from_euler(*physical_angles)
        expected_covariance = (
            physical_rotation
            @ np.diag(np.square(physical_radii))
            @ physical_rotation.T
        )
        reconstructed = self._physical_covariance_from_imported_cell(cell, 4.0)
        np.testing.assert_allclose(reconstructed, expected_covariance, rtol=2e-6, atol=2e-5)
        recovered_radii = np.sqrt(np.linalg.eigvalsh(reconstructed)[::-1])
        np.testing.assert_allclose(recovered_radii, np.sort(physical_radii)[::-1], rtol=2e-6)

    def test_cell_lumen_xz_45_degree_long_axis_survives_auto_import(self) -> None:
        output = Path(self.settings_dir.name) / "xz_pca_detection.csv"
        output.write_text(
            "file,name,x,y,z,majorRadius,bRadius,minorRadius,theta_x,theta_y,theta_z\n"
            f"t000.tif,xz_tilted,20,30,4,20,5,5,0,{np.pi / 4.0},0\n",
            encoding="utf-8",
        )
        self.editor.voxel_x.setValue(1.0)
        self.editor.voxel_y.setValue(1.0)
        self.editor.voxel_z.setValue(4.0)
        self._record_native_calibration(output, 4.0)

        imported = self.editor._import_auto_detect_csv(output)
        self.editor._close_approved = True

        self.assertEqual(imported, 1)
        cell = self.editor.cells[0]
        reconstructed = self._physical_covariance_from_imported_cell(cell, 4.0)
        expected_rotation = rotation_matrix_from_euler(0.0, np.pi / 4.0, 0.0)
        expected_covariance = expected_rotation @ np.diag([400.0, 25.0, 25.0]) @ expected_rotation.T
        np.testing.assert_allclose(reconstructed, expected_covariance, rtol=2e-6, atol=2e-5)
        eigenvalues, eigenvectors = np.linalg.eigh(reconstructed)
        principal_axis = eigenvectors[:, int(np.argmax(eigenvalues))]
        self.assertGreater(abs(float(principal_axis @ expected_rotation[:, 0])), 0.999999)
        np.testing.assert_allclose(np.sqrt(np.sort(eigenvalues)[::-1]), [20.0, 5.0, 5.0], rtol=2e-6)
        self.assertGreater(float(np.linalg.det(rotation_matrix(cell))), 0.999999)

    def test_legacy_cell_lumen_csv_keeps_zero_rotation(self) -> None:
        output = Path(self.settings_dir.name) / "legacy_detection.csv"
        output.write_text(
            "file,name,x,y,z,majorRadius,bRadius,minorRadius\n"
            "t000.tif,axis_aligned,20,30,4,20,5,12\n",
            encoding="utf-8",
        )
        self.editor.voxel_x.setValue(1.0)
        self.editor.voxel_y.setValue(1.0)
        self.editor.voxel_z.setValue(4.0)
        self._record_native_calibration(output, 4.0)

        imported = self.editor._import_auto_detect_csv(output)
        self.editor._close_approved = True

        self.assertEqual(imported, 1)
        cell = self.editor.cells[0]
        self.assertEqual((cell.a, cell.b, cell.c), (20.0, 5.0, 3.0))
        self.assertEqual((cell.theta_x, cell.theta_y, cell.theta_z), (0.0, 0.0, 0.0))

    def test_pca_coordinate_conversion_handles_degenerate_and_nan_inputs(self) -> None:
        converted = physical_ellipsoid_to_raw_coordinates(
            10.0, 10.0, 10.0, 0.4, -0.2, 0.9, 4.0
        )
        cell = ManualCell(
            name="sphere",
            frame=0,
            category="mature",
            x=0.0,
            y=0.0,
            z=0.0,
            a=converted[0],
            b=converted[1],
            c=converted[2],
            theta_x=converted[3],
            theta_y=converted[4],
            theta_z=converted[5],
        )
        reconstructed = self._physical_covariance_from_imported_cell(cell, 4.0)
        np.testing.assert_allclose(reconstructed, np.eye(3) * 100.0, rtol=2e-6, atol=2e-5)

        fallback = physical_ellipsoid_to_raw_coordinates(
            10.0, 6.0, 8.0, float("nan"), 0.2, 0.3, 4.0
        )
        self.assertTrue(all(np.isfinite(fallback)))
        self.assertEqual(fallback, (10.0, 6.0, 2.0, 0.0, 0.0, 0.0))

    def test_rotated_long_ellipsoid_has_local_axis_direction_radius(self) -> None:
        cell = ManualCell(
            name="synthetic_45deg",
            frame=0,
            category="mature",
            x=0.0,
            y=0.0,
            z=0.0,
            a=20.0,
            b=5.0,
            c=5.0,
            theta_z=np.pi / 4.0,
        )
        world_right = np.asarray([1.0, 0.0, 0.0])
        local_direction = rotation_matrix(cell).T @ world_right
        directional_radius = 1.0 / np.sqrt(
            (local_direction[0] / cell.a) ** 2
            + (local_direction[1] / cell.b) ** 2
            + (local_direction[2] / cell.c) ** 2
        )

        # A world-X neighbor sees both the 20-pixel long axis and the 5-pixel
        # short axis after a 45-degree turn; treating A as world X would return
        # 20, while the rotation-aware physical radius is about 6.86.
        self.assertAlmostEqual(directional_radius, 6.859943, places=5)

    def test_full_initial_csv_keeps_editable_3d_data_and_algorithm_values(self) -> None:
        output = Path(self.settings_dir.name) / "initials"
        self.editor.output_dir.setText(str(output))
        self.editor.frame_spin.setValue(2)
        self.editor.voxel_x.setValue(1.0)
        self.editor.voxel_y.setValue(1.0)
        self.editor.voxel_z.setValue(7.0)
        self.editor.cells = [
            ManualCell(
                name="SPIMA_t002_cell_001",
                frame=2,
                category="mature",
                z=29.915234,
                y=107.302032,
                x=235.762650,
                a=18.855515,
                b=18.027359,
                c=4.658301,
                theta_z=12.5,
                finalized=True,
                notes="reviewed",
            )
        ]
        with patch.object(QtWidgets.QMessageBox, "information"):
            self.editor.save_csv()

        saved = list(output.glob("2_1cells_0div_*.csv"))
        self.assertEqual(len(saved), 1)
        csv_path = saved[0]
        with csv_path.open(newline="", encoding="utf-8") as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(float(row["z"]), 209.406638)
        self.assertEqual(float(row["cRadius"]), 32.608107)
        self.assertEqual(float(row["displayZ"]), 29.915234)
        self.assertEqual(float(row["displayCRadius"]), 4.658301)

        self.editor.cells = []
        self.editor.load_initial_csv(csv_path)
        restored = self.editor.cells[0]
        self.assertEqual(self.editor.frame_spin.value(), 2)
        self.assertAlmostEqual(restored.z, 29.915234)
        self.assertAlmostEqual(restored.c, 4.658301)
        self.assertAlmostEqual(restored.theta_z, 12.5)
        self.assertEqual(restored.notes, "reviewed")
        self.assertTrue(restored.finalized)

    def test_old_manual_shapes_csv_still_reopens_with_raw_z_radius(self) -> None:
        csv_path = Path(self.settings_dir.name) / "Initial_002_manual_shapes.csv"
        csv_path.write_text(
            "cellType,z,y,x,name,file,manualCategory,aRadius,bRadius,cRadius,theta_x,theta_y,theta_z,voxel_size_x,voxel_size_y,voxel_size_z,finalized,notes\n"
            "Cell type 1,29.5,107,235,cell_a,t002.tif,mature cell,18,17,4.5,0,0,9,1,1,7,1,old review\n",
            encoding="utf-8",
        )

        self.editor.load_initial_csv(csv_path)

        cell = self.editor.cells[0]
        self.assertEqual(self.editor.frame_spin.value(), 2)
        self.assertAlmostEqual(cell.z, 29.5)
        self.assertAlmostEqual(cell.c, 4.5)
        self.assertAlmostEqual(cell.theta_z, 9.0)
        self.assertEqual(self.editor.voxel_z.value(), 7.0)

    def test_annotation_centroids_and_unique_nearest_matches(self) -> None:
        mask = np.zeros((4, 8, 10), dtype=np.uint16)
        mask[1, 2, 3] = 11
        mask[1, 2, 4] = 11
        mask[2, 6, 8] = 22
        labels, centers = annotation_centroids_from_mask(mask)

        self.assertEqual(labels.tolist(), [11, 22])
        np.testing.assert_allclose(centers, [[1.0, 2.0, 3.5], [2.0, 6.0, 8.0]])
        detections = np.asarray(
            [
                [1.0, 2.0, 3.4],
                [1.0, 2.0, 3.6],
                [2.0, 6.0, 8.1],
            ],
            dtype=np.float32,
        )
        matches = unique_nearest_detection_matches(centers, detections, (7.0, 1.0, 1.0))
        self.assertEqual([item[0] for item in matches], [0, 1])
        self.assertEqual(len({item[1] for item in matches}), 2)

    def test_drosophila_annotation_filter_imports_only_one_detection_per_label(self) -> None:
        tra_dir = Path(self.settings_dir.name) / "TRA"
        tra_dir.mkdir()
        source = tra_dir / "man_track.txt"
        source.write_text("1 0 0 0\n", encoding="utf-8")
        mask = np.zeros((4, 8, 10), dtype=np.uint16)
        mask[1, 2, 3] = 11
        mask[2, 6, 8] = 22
        tifffile.imwrite(tra_dir / "man_track000.tif", mask)
        output = Path(self.settings_dir.name) / "detections.csv"
        output.write_text(
            "file,name,x,y,z,majorRadius,bRadius,minorRadius\n"
            "t000.tif,near_11,3.1,2,1,4,3,2\n"
            "t000.tif,duplicate_11,3.3,2,1,4,3,2\n"
            "t000.tif,near_22,8.1,6,2,4,3,2\n"
            "t000.tif,far_away,0,0,0,4,3,2\n",
            encoding="utf-8",
        )
        self.editor._set_annotation_source_path(source)
        self.editor.annotation_match_checkbox.setChecked(True)
        self.editor.voxel_x.setValue(1.0)
        self.editor.voxel_y.setValue(1.0)
        self.editor.voxel_z.setValue(7.0)
        self._record_native_calibration(output, 7.0)

        imported = self.editor._import_auto_detect_csv(output)

        self.assertEqual(imported, 2)
        self.assertEqual(self.editor._last_auto_import_total_rows, 4)
        self.assertEqual(self.editor._annotation_labels.tolist(), [11, 22])
        self.assertEqual({cell.name for cell in self.editor.cells}, {"near_11", "near_22"})
        self.assertTrue(all("nearest annotation label=" in cell.notes for cell in self.editor.cells))
        self.assertEqual(
            resolve_annotation_mask_path(source, 0),
            tra_dir / "man_track000.tif",
        )

    def test_drosophila_path_does_not_automatically_hide_unmatched_detections(self) -> None:
        self.editor.annotation_match_checkbox.setChecked(True)

        self.editor._configure_annotation_source_for_dataset(
            Path("Developing Drosophila Melanogaster embryo") / "01" / "t000.tif"
        )

        self.assertFalse(self.editor.annotation_match_checkbox.isChecked())

    def test_annotation_source_does_not_leak_into_future_sessions(self) -> None:
        source = Path(self.settings_dir.name) / "TRA" / "man_track.txt"
        self.editor._set_annotation_source_path(source)

        restored = InitialStateBuilder(settings=self.settings)
        try:
            self.assertEqual(restored.annotation_source_path.text(), "")
            self.assertFalse(restored.annotation_match_checkbox.isChecked())
            self.assertNotEqual(ANNOTATION_CENTER_LAYER_NAME, "manual cell centers")
        finally:
            restored.close()

    def test_closing_stops_an_active_auto_detection_process(self) -> None:
        process = QtCore.QProcess(self.editor)
        process.setProgram(sys.executable)
        process.setArguments(["-c", "import time; time.sleep(60)"])
        process.start()
        self.assertTrue(process.waitForStarted(3000))
        self.editor.auto_process = process

        self.editor._terminate_auto_detection()

        self.assertIsNone(self.editor.auto_process)
        self.assertEqual(process.state(), QtCore.QProcess.NotRunning)

    def test_crossed_biohub_best_sample_is_blocked_before_import(self) -> None:
        config = Path(self.settings_dir.name) / (
            "6bba_0e7c0d07_Best_EXP063_Miss0_Extra158.00Pct_geometry.yaml"
        )
        config.write_text(
            "biohub_candidate_pipeline:\n  enabled: true\n",
            encoding="utf-8",
        )
        self.editor.volume = object()
        self.editor.volume_path = Path(
            self.settings_dir.name
        ) / "6bba_0c7fa718_ZYX_uint16_lossless_deflate_t000.tif"
        self.editor.output_dir.setText(str(Path(self.settings_dir.name) / "output"))
        self.editor._set_auto_detect_config_path(config)

        temporary_result = Path(self.settings_dir.name) / "temporary_result"
        temporary_result.mkdir()
        pending_result = PendingAutoResult(
            path=temporary_result,
            dataset="6bba_0c7fa718",
            frame=0,
            output_type="cell_lumen",
            config_name=config.stem,
            source_tiff=str(self.editor.volume_path),
            created_at="2026-08-19T00:00:00+00:00",
        )
        with (
            patch(
                "celluniverse_napari_app.editor.initial_state_tool.create_transient_result",
                return_value=pending_result,
            ),
            patch.object(QtWidgets.QMessageBox, "critical") as critical,
        ):
            self.editor.run_auto_detect_cells()

        critical.assert_called_once()
        self.assertEqual(critical.call_args.args[1], "Biohub sample mismatch")
        self.assertEqual(self.editor.cells, [])

    def test_left_numeric_controls_use_wheel_safe_widgets(self) -> None:
        self.assertIsInstance(self.editor.frame_spin, WheelSafeSpinBox)
        self.assertIsInstance(self.editor.center_point_size, WheelSafeSpinBox)
        for spin in (
            self.editor.voxel_x,
            self.editor.voxel_y,
            self.editor.voxel_z,
            self.editor.ellipsoid_opacity,
            self.editor.fine_shape_opacity,
            self.editor.x_spin,
            self.editor.y_spin,
            self.editor.z_spin,
            self.editor.a_spin,
            self.editor.b_spin,
            self.editor.c_spin,
        ):
            self.assertIsInstance(spin, WheelSafeDoubleSpinBox)
        self.assertIsInstance(self.editor.ellipsoid_opacity_slider, MeasuredIntegerSlider)
        self.assertIsInstance(self.editor.fine_shape_opacity_slider, MeasuredIntegerSlider)
        self.assertIsInstance(self.editor.center_point_size_slider, MeasuredIntegerSlider)

    def test_shell_color_keeps_defaults_until_user_override(self) -> None:
        cell = ManualCell(
            name="cell",
            frame=0,
            category="mature",
            x=1.0,
            y=2.0,
            z=3.0,
            a=4.0,
            b=3.0,
            c=2.0,
        )
        default_color = self.editor._rgba_for_cell(cell, alpha=0.7)
        self.assertEqual(
            self.editor._rgba_for_ellipsoid_shell(cell, alpha=0.7),
            default_color,
        )
        self.assertEqual(
            self.editor.ellipsoid_shell_color_button.swatchColor().name().upper(),
            "#34D6C7",
        )

        with patch.object(
            QtWidgets.QColorDialog,
            "getColor",
            return_value=QtGui.QColor("#3366CC"),
        ):
            self.editor.choose_ellipsoid_shell_color()
        np.testing.assert_allclose(
            self.editor._rgba_for_ellipsoid_shell(cell, alpha=0.7),
            (0.2, 0.4, 0.8, 0.7),
        )
        self.assertEqual(
            self.editor.ellipsoid_shell_color_button.swatchColor().name().upper(),
            "#3366CC",
        )

        self.editor.reset_ellipsoid_shell_color()
        self.assertEqual(
            self.editor._rgba_for_ellipsoid_shell(cell, alpha=0.7),
            default_color,
        )

    def test_wheel_events_do_not_change_compact_display_numeric_values(self) -> None:
        # Hidden alien widgets need not have a laid-out scroll range. The old
        # native overlays initialized hidden siblings as a side effect.
        self.editor.set_control_panel_visible(True)
        self.editor.resize(1100, 420)
        self.editor.show()
        self.app.processEvents()
        scroll_bar = self.editor.controls_scroll.verticalScrollBar()
        self.assertGreater(scroll_bar.maximum(), 0)
        scroll_bar.setValue(0)

        spin_value = self.editor.voxel_z.value()
        spin_event = wheel_event(-120)
        QtWidgets.QApplication.sendEvent(self.editor.voxel_z, spin_event)
        self.app.processEvents()
        self.assertEqual(self.editor.voxel_z.value(), spin_value)
        self.assertEqual(scroll_bar.value(), 0)

        slider_value = self.editor.center_point_size_slider.value()
        previous_scroll = scroll_bar.value()
        slider_event = wheel_event(-120)
        QtWidgets.QApplication.sendEvent(self.editor.center_point_size_slider, slider_event)
        self.app.processEvents()
        self.assertEqual(self.editor.center_point_size_slider.value(), slider_value)
        self.assertEqual(scroll_bar.value(), previous_scroll)

    def test_control_sections_have_the_expected_order(self) -> None:
        self.assertEqual(tuple(self.editor.control_sections), self.EXPECTED_SECTION_KEYS)
        initially_collapsed = {"manual_cell", "selected_ellipsoid", "cell_list"}
        for key, section in self.editor.control_sections.items():
            self.assertIsInstance(section, CollapsibleSection)
            self.assertEqual(section.is_expanded(), key not in initially_collapsed)
            self.assertEqual(
                section.toggle_button.arrowType(),
                QtCore.Qt.RightArrow
                if key in initially_collapsed
                else QtCore.Qt.DownArrow,
            )

    def test_voxel_display_uses_four_compact_non_overlapping_rows(self) -> None:
        """The four-row design stays compact at supported panel widths."""
        self.editor.resize(1280, 820)
        self.editor.show()
        body = self.editor.voxel_display_overlay_body
        compact = self.editor.compact_display_controls
        grid = compact.layout()
        self.assertIsInstance(grid, QtWidgets.QGridLayout)
        toggles = (
            self.editor.ellipsoid_visibility_button,
            self.editor.fine_shape_visibility_button,
            self.editor.segmentation_visibility_button,
            self.editor.center_visibility_button,
        )
        swatches = (
            self.editor.ellipsoid_shell_color_button,
            self.editor.fine_shape_surface_color_button,
            self.editor.segmentation_gt_color_button,
            self.editor.center_point_color_button,
        )
        sliders = (
            self.editor.ellipsoid_opacity_slider,
            self.editor.fine_shape_opacity_slider,
            self.editor.segmentation_gt_opacity_slider,
            self.editor.center_point_size_slider,
        )
        self.assertTrue(all(isinstance(toggle, LiquidDisplayToggle) for toggle in toggles))
        self.assertTrue(all(isinstance(swatch, DisplayColorSwatchButton) for swatch in swatches))
        self.assertEqual(
            [label.text() for label in self.editor.compact_display_row_labels],
            # Faces fills the mesh, Edges draws the triangle cage. The old
            # Fine Shape / Segmentation names described neither.
            ["Shell", "Faces", "Edges", "Center Size"],
        )

        original_font = QtGui.QFont(body.font())
        original_panel_width = self.editor.voxel_display_panel.width()
        try:
            for panel_width in (480, 500, 640):
                self.editor.voxel_display_panel.setFixedWidth(panel_width)
                for point_size_delta in (0.0, 3.0):
                    font = QtGui.QFont(original_font)
                    base_size = font.pointSizeF()
                    if base_size <= 0:
                        base_size = 13.0
                    font.setPointSizeF(base_size + point_size_delta)
                    body.setFont(font)
                    body.layout().activate()
                    self.app.processEvents()
                    row_tops = [
                        slider.mapTo(compact, QtCore.QPoint(0, 0)).y()
                        for slider in sliders
                    ]
                    self.assertEqual(row_tops, sorted(row_tops))
                    self.assertTrue(
                        all(
                            later >= earlier + sliders[index].height()
                            for index, (earlier, later) in enumerate(
                                zip(row_tops, row_tops[1:])
                            )
                        )
                    )
        finally:
            body.setFont(original_font)
            self.editor.voxel_display_panel.setFixedWidth(original_panel_width)

        for swatch, slider in zip(swatches, sliders):
            self.assertEqual(
                swatch.swatchColor().name(),
                slider.accentColor().name(),
            )
            menu_labels = [action.text() for action in swatch.menu().actions()]
            self.assertIn("Custom color…", menu_labels)
            self.assertIn("Make current color default", menu_labels)

    def test_display_color_can_be_saved_as_next_session_default(self) -> None:
        self.editor._set_display_control_color("center", "#2468AC")
        self.editor._save_display_color_default("center")

        restored = InitialStateBuilder(settings=self.settings, workspace_id="color-test")
        try:
            self.assertEqual(restored._center_point_color_hex, "#2468AC")
            self.assertEqual(
                restored.center_point_color_button.swatchColor().name().upper(),
                "#2468AC",
            )
            self.assertEqual(
                restored.center_point_size_slider.accentColor().name().upper(),
                "#2468AC",
            )
        finally:
            restored._close_approved = True
            restored.close()

    def test_hidden_initializer_stops_recent_storage_polling(self) -> None:
        self.assertFalse(self.editor._recent_tiff_availability_timer.isActive())
        self.editor.show()
        self.app.processEvents()
        self.assertTrue(self.editor._recent_tiff_availability_timer.isActive())
        self.editor.hide()
        self.app.processEvents()
        self.assertFalse(self.editor._recent_tiff_availability_timer.isActive())

    def test_gallery_ring_geometry_is_lazy_and_bounded(self) -> None:
        self.editor.volume = np.zeros((8, 32, 32), dtype=np.uint16)
        self.editor._sequence_editable_cells_by_index = {
            index: [
                ManualCell(
                    name=f"cell-{index}",
                    frame=index,
                    category="mature",
                    x=12.0,
                    y=14.0,
                    z=3.0,
                    a=4.0,
                    b=3.0,
                    c=2.0,
                )
            ]
            for index in range(10)
        }
        self.editor._gallery_result_frame_indices = tuple(range(10))

        self.editor._prepare_gallery_ring_cache()
        self.assertEqual(self.editor._gallery_ring_cache_by_index, {})
        for index in range(10):
            self.editor._gallery_frame_ring_paths(index, self.editor._layer_scale())

        self.assertLessEqual(len(self.editor._gallery_ring_cache_by_index), 6)
        self.assertEqual(tuple(self.editor._gallery_ring_cache_by_index), tuple(range(4, 10)))

    def test_one_section_can_collapse_without_changing_the_others(self) -> None:
        target = self.editor.control_sections["frame_input"]
        other_states = {
            key: section.is_expanded()
            for key, section in self.editor.control_sections.items()
            if key != "frame_input"
        }

        target.toggle_button.click()
        self.assertFalse(target.is_expanded())
        self.assertTrue(target.body.isHidden())
        self.assertEqual(target.toggle_button.arrowType(), QtCore.Qt.RightArrow)
        self.assertEqual(target.toggle_button.toolTip(), "Expand Frame input")
        self.assertEqual(
            {
                key: section.is_expanded()
                for key, section in self.editor.control_sections.items()
                if key != "frame_input"
            },
            other_states,
        )

        target.toggle_button.click()
        self.assertTrue(target.is_expanded())
        self.assertFalse(target.body.isHidden())
        self.assertEqual(target.toggle_button.arrowType(), QtCore.Qt.DownArrow)
        self.assertEqual(target.toggle_button.toolTip(), "Collapse Frame input")

    def test_collapsing_a_section_keeps_its_numeric_values(self) -> None:
        section = self.editor.control_sections["frame_input"]
        self.editor.voxel_z.setValue(6.7)
        self.editor.center_point_size.setValue(7)

        section.set_expanded(False)
        self.assertTrue(section.body.isHidden())
        section.set_expanded(True)

        self.assertAlmostEqual(self.editor.voxel_z.value(), 6.7)
        self.assertEqual(self.editor.center_point_size.value(), 7)
        self.assertFalse(section.body.isHidden())

    def test_individual_section_collapse_reclaims_layout_height(self) -> None:
        self.editor.resize(1200, 700)
        self.editor.set_control_panel_visible(True)
        self.editor.show()
        self.app.processEvents()
        section = self.editor.control_sections["cell_list"]
        section.set_expanded(True)
        self.app.processEvents()
        scroll_bar = self.editor.controls_scroll.verticalScrollBar()
        expanded_height = section.height()
        expanded_scroll_maximum = scroll_bar.maximum()

        section.set_expanded(False)
        self.app.processEvents()

        self.assertLess(section.height(), expanded_height)
        self.assertLessEqual(section.height(), section.header.sizeHint().height() + 4)
        self.assertLessEqual(scroll_bar.maximum(), expanded_scroll_maximum)

    def test_all_sections_button_collapses_and_expands_every_section(self) -> None:
        self.assertEqual(self.editor.sections_toggle_button.arrowType(), QtCore.Qt.UpArrow)
        self.assertEqual(self.editor.sections_toggle_button.toolTip(), "Collapse all sections")

        self.editor.sections_toggle_button.click()
        self.assertTrue(all(not section.is_expanded() for section in self.editor.control_sections.values()))
        self.assertTrue(all(section.body.isHidden() for section in self.editor.control_sections.values()))
        self.assertEqual(self.editor.sections_toggle_button.arrowType(), QtCore.Qt.DownArrow)
        self.assertEqual(self.editor.sections_toggle_button.toolTip(), "Expand all sections")

        self.editor.sections_toggle_button.click()
        self.assertTrue(all(section.is_expanded() for section in self.editor.control_sections.values()))
        self.assertTrue(all(not section.body.isHidden() for section in self.editor.control_sections.values()))
        self.assertEqual(self.editor.sections_toggle_button.arrowType(), QtCore.Qt.UpArrow)
        self.assertEqual(self.editor.sections_toggle_button.toolTip(), "Collapse all sections")

    def test_long_workflow_instructions_are_not_present(self) -> None:
        label_texts = [label.text() for label in self.editor.findChildren(QtWidgets.QLabel)]
        self.assertFalse(any("Workflow:" in text for text in label_texts))
        self.assertFalse(any("3D controls:" in text for text in label_texts))

    def test_control_panel_toggle_is_a_small_floating_button(self) -> None:
        self.editor.resize(1200, 700)
        self.editor.show()
        self.app.processEvents()

        button = self.editor.control_panel_toggle_button
        self.assertIs(button.parentWidget(), self.editor)
        self.assertEqual(button.size(), QtCore.QSize(28, 28))
        self.assertEqual(button.sizePolicy().horizontalPolicy(), QtWidgets.QSizePolicy.Fixed)
        self.assertEqual(button.sizePolicy().verticalPolicy(), QtWidgets.QSizePolicy.Fixed)
        self.assertEqual(self.editor.layout().indexOf(button), -1)
        self.assertEqual(button.arrowType(), QtCore.Qt.RightArrow)
        self.assertEqual(button.toolTip(), "Show controls")
        self.assertEqual(button.accessibleName(), "Show controls")
        self.assertEqual(button.x(), 6)

        self.editor.toggle_control_panel()
        self.app.processEvents()
        self.assertTrue(self.editor._control_panel_visible)
        self.assertFalse(self.editor.control_panel.isHidden())
        self.assertEqual(button.arrowType(), QtCore.Qt.LeftArrow)
        self.assertEqual(button.toolTip(), "Hide controls")
        self.assertEqual(button.accessibleName(), "Hide controls")
        self.assertGreaterEqual(
            button.x(),
            self.editor.control_panel.geometry().right() - button.width() - 8,
        )
        self.assertLessEqual(
            button.geometry().right(),
            self.editor.control_panel.geometry().right(),
        )

        self.editor.toggle_control_panel()
        self.app.processEvents()
        self.assertFalse(self.editor._control_panel_visible)
        self.assertTrue(self.editor.control_panel.isHidden())
        self.assertEqual(button.arrowType(), QtCore.Qt.RightArrow)
        self.assertEqual(button.toolTip(), "Show controls")
        self.assertEqual(button.accessibleName(), "Show controls")

    def test_viewer_action_buttons_are_embedded_in_the_viewer_corner(self) -> None:
        self.editor.resize(1200, 700)
        self.editor.set_navigation_inset(60)
        self.editor.show()
        self.app.processEvents()

        camera_button = self.editor.workspace_camera_button
        overlay_button = self.editor.workspace_overlay_button
        tools_button = self.editor.workspace_napari_tools_button
        fullscreen_button = self.editor.workspace_fullscreen_button
        host = self.editor.viewer_host
        self.assertIsInstance(host, ViewerHostFrame)
        self.assertIsInstance(camera_button, CameraViewToolButton)
        self.assertIsInstance(tools_button, NapariToolsButton)
        self.assertIsInstance(fullscreen_button, FullscreenToolButton)
        for button in (camera_button, overlay_button, tools_button, fullscreen_button):
            self.assertIs(button.parentWidget(), host)
            self.assertEqual(button.size(), QtCore.QSize(30, 30))
            self.assertEqual(self.editor.workspace_layout.indexOf(button), -1)
            self.assertTrue(button.icon().isNull())
            self.assertTrue(button.isVisible())
            self.assertGreaterEqual(button.x(), 0)
            self.assertGreaterEqual(button.y(), 60)
            self.assertLessEqual(button.geometry().right(), host.width())
            self.assertLessEqual(button.geometry().bottom(), host.height())

        self.assertFalse(camera_button.isChecked())
        self.assertEqual(camera_button.toolTip(), "Rotate view (drag empty space); click a cell or axis tip to edit")
        self.assertEqual(camera_button.accessibleName(), camera_button.toolTip())
        self.assertFalse(tools_button.isChecked())
        self.assertEqual(tools_button.toolTip(), "Show napari tools")
        self.assertEqual(tools_button.accessibleName(), "Show napari tools")
        self.assertFalse(fullscreen_button.is_exit_mode())
        self.assertEqual(fullscreen_button.toolTip(), "Full screen")
        self.assertEqual(fullscreen_button.accessibleName(), "Full screen 3D view")
        # Even spacing along the row, read off the row itself rather than
        # from a hardcoded order. Naming the buttons meant every new one, the
        # diagnostic toggle included, broke this on arrival.
        row = sorted(
            (
                button
                for button in host.findChildren(QtWidgets.QToolButton)
                if button.parentWidget() is host
                and button.isVisible()
                and button.size() == QtCore.QSize(30, 30)
                and button.y() == camera_button.y()
                # The corner cluster only. A dimension toggle lives far away
                # on the other side of the same row.
                and button.x() >= camera_button.x()
            ),
            key=lambda button: button.x(),
        )
        self.assertIn(camera_button, row)
        self.assertIn(self.editor.diagnostic_mode_button, row)
        for left, right in zip(row, row[1:]):
            self.assertEqual(
                right.x() - left.geometry().right() - 1,
                6,
                f"{left.objectName()} to {right.objectName()}",
            )

    def test_camera_button_always_restores_view_mode(self) -> None:
        self.editor.set_interaction_mode("edit")
        self.assertFalse(self.editor.workspace_camera_button.isChecked())

        self.editor.workspace_camera_button.click()

        self.assertEqual(self.editor._interaction_mode, "view")
        self.assertTrue(self.editor._camera_rotation_forced)
        self.assertTrue(self.editor.workspace_camera_button.isChecked())
        self.assertTrue(self.editor.view_mode_button.isChecked())
        self.assertFalse(self.editor.edit_mode_button.isChecked())

        self.editor.edit_mode_button.click()
        self.assertEqual(self.editor._interaction_mode, "edit")
        self.assertFalse(self.editor._camera_rotation_forced)
        self.assertFalse(self.editor.workspace_camera_button.isChecked())

    def test_napari_tools_button_toggles_the_native_docks(self) -> None:
        controls_dock = QtWidgets.QDockWidget(self.editor)
        layers_dock = QtWidgets.QDockWidget(self.editor)
        controls_dock.hide()
        layers_dock.hide()
        with patch.object(
            self.editor,
            "_napari_native_docks",
            return_value=[controls_dock, layers_dock],
        ):
            self.editor.workspace_napari_tools_button.click()
            self.assertTrue(self.editor._napari_native_tools_visible)
            self.assertFalse(controls_dock.isHidden())
            self.assertFalse(layers_dock.isHidden())
            self.assertEqual(
                self.editor.workspace_napari_tools_button.toolTip(),
                "Hide napari tools",
            )

            self.editor.workspace_napari_tools_button.click()
            self.assertFalse(self.editor._napari_native_tools_visible)
            self.assertTrue(controls_dock.isHidden())
            self.assertTrue(layers_dock.isHidden())

    def test_gallery_ground_truth_uses_one_time_aware_points_layer(self) -> None:
        class FakeLayer:
            def __init__(self, data, **kwargs) -> None:
                self.data = np.asarray(data)
                for key, value in kwargs.items():
                    setattr(self, key, value)
                self.editable = True

        class FakeLayers(dict):
            def __iter__(self):
                return iter(self.values())

        class FakeViewer:
            def __init__(self) -> None:
                self.layers: FakeLayers = FakeLayers()

            def add_points(self, data, **kwargs):
                layer = FakeLayer(data, **kwargs)
                self.layers[kwargs["name"]] = layer
                return layer

        self.editor.voxel_x.setValue(0.4)
        self.editor.voxel_y.setValue(0.5)
        self.editor.voxel_z.setValue(1.6)
        viewer = FakeViewer()
        self.editor.napari_viewer = viewer
        points = np.asarray([[0, 2, 3, 4], [99, 5, 6, 7]], dtype=np.float32)

        self.editor._set_gallery_ground_truth(
            points,
            np.asarray([11, 12], dtype=np.uint64),
            Path("sample.geff"),
        )

        layer = viewer.layers[GALLERY_GT_LAYER_NAME]
        np.testing.assert_array_equal(layer.data, points)
        self.assertEqual(layer.scale, (1.0, 1.6, 0.5, 0.4))
        np.testing.assert_array_equal(layer.features["node_id"], [11, 12])
        self.assertFalse(layer.editable)

    def test_cells_csv_maps_physical_z_and_ellipsoid_radii_to_raw_tiff_space(self) -> None:
        csv_path = Path(self.settings_dir.name) / "cells.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "file",
                    "name",
                    "x",
                    "y",
                    "z",
                    "majorRadius",
                    "bRadius",
                    "minorRadius",
                    "theta_x",
                    "theta_y",
                    "theta_z",
                ),
            )
            writer.writeheader()
            writer.writerow(
                {
                    "file": "frame001.tif",
                    "name": "cell_1",
                    "x": 40,
                    "y": 30,
                    "z": 70,
                    "majorRadius": 12,
                    "bRadius": 8,
                    "minorRadius": 21,
                    "theta_x": 0,
                    "theta_y": 0,
                    "theta_z": 0,
                }
            )
            writer.writerow(
                {
                    "file": "not_in_sequence.tif",
                    "name": "ignored",
                    "x": 1,
                    "y": 2,
                    "z": 3,
                    "majorRadius": 4,
                    "bRadius": 4,
                    "minorRadius": 4,
                    "theta_x": 0,
                    "theta_y": 0,
                    "theta_z": 0,
                }
            )

        results = result_cells_from_csv_for_sequence(
            csv_path,
            [Path("frame001.tif"), Path("frame002.tif")],
            7.0,
        )

        self.assertEqual(len(results), 1)
        time_index, cell = results[0]
        self.assertEqual(time_index, 0)
        self.assertEqual(cell.name, "cell_1")
        self.assertAlmostEqual(cell.z, 10.0)
        self.assertAlmostEqual(cell.a, 12.0)
        self.assertAlmostEqual(cell.b, 8.0)
        self.assertAlmostEqual(cell.c, 3.0)

    def test_cells_csv_uses_the_same_editable_cells_as_cell_initializer(self) -> None:
        csv_path = Path(self.settings_dir.name) / "cells.csv"
        csv_path.write_text(
            "file,name,x,y,z,majorRadius,bRadius,minorRadius,theta_x,theta_y,theta_z\n"
            "frame001.tif,one,12,14,21,9,6,14,0,0,0\n"
            "frame002.tif,two,22,24,28,10,7,14,0,0,0\n",
            encoding="utf-8",
        )
        self.editor.volume_paths = [Path("frame001.tif"), Path("frame002.tif")]
        self.editor.voxel_x.setValue(1.0)
        self.editor.voxel_y.setValue(1.0)
        self.editor.voxel_z.setValue(7.0)
        self.editor.volume = np.zeros((33, 80, 90), dtype=np.uint16)
        self.editor._sequence_shape = self.editor.volume.shape

        with patch.object(self.editor, "_mark_initializer_dirty"), patch.object(
            self.editor,
            "_warm_gallery_playback_cache",
        ) as warm_all_frames:
            count = self.editor.load_gallery_result_cells_csv(csv_path)

            self.assertEqual(count, 2)
            self.assertEqual(self.editor._gallery_result_frame_indices, (0, 1))
            self.assertEqual([cell.name for cell in self.editor.cells], ["one"])
            self.assertEqual(self.editor.cell_list.count(), 1)

            self.editor.x_spin.setValue(18.0)
            self.assertAlmostEqual(self.editor.cells[0].x, 18.0)
            self.editor.set_sequence_index(1)
            self.assertEqual([cell.name for cell in self.editor.cells], ["two"])
            self.editor.x_spin.setValue(28.0)
            self.editor.set_sequence_index(0)
            self.assertEqual([cell.name for cell in self.editor.cells], ["one"])
            self.assertAlmostEqual(self.editor.cells[0].x, 18.0)
        warm_all_frames.assert_not_called()
        self.editor._mark_initializer_saved(clear_recovery_draft=False)

    def test_cells_csv_review_playback_only_visits_matched_frames(self) -> None:
        self.editor.volume_paths = [Path(f"frame{index:03d}.tif") for index in range(1, 9)]
        self.editor._gallery_result_frame_indices = (0, 2, 5)

        self.assertEqual(self.editor._next_sequence_playback_index(0), 2)
        self.assertEqual(self.editor._next_sequence_playback_index(3), 5)
        self.assertEqual(self.editor._next_sequence_playback_index(5), 0)

    def test_gallery_ground_truth_is_valid_in_real_napari_and_follows_preview(self) -> None:
        from napari.components import ViewerModel

        viewer = ViewerModel()
        self.editor.napari_viewer = viewer
        points = np.asarray([[0, 2, 3, 4], [1, 5, 6, 7]], dtype=np.float32)
        self.editor._set_gallery_ground_truth(
            points,
            np.asarray([21, 22], dtype=np.uint64),
            Path("sample.geff"),
        )

        layer = viewer.layers[GALLERY_GT_LAYER_NAME]
        self.assertEqual(layer.ndim, 4)
        self.assertEqual(layer.mode, "pan_zoom")
        self.assertFalse(layer.editable)

        self.editor._sequence_preview_visible = True
        self.editor._sequence_preview_frame_index = 1
        self.editor._sync_gallery_ground_truth_layer()
        np.testing.assert_array_equal(
            layer.data,
            np.asarray([[0, 5, 6, 7]], dtype=np.float32),
        )
        np.testing.assert_array_equal(layer.features["node_id"], [22])

        self.editor._sequence_preview_frame_index = 2
        self.editor._sync_gallery_ground_truth_layer()
        self.assertEqual(layer.data.shape, (0, 4))
        self.assertEqual(len(layer.features), 0)

        self.editor._sequence_preview_visible = False
        self.editor._sequence_preview_frame_index = None
        self.editor._sync_gallery_ground_truth_layer()
        np.testing.assert_array_equal(layer.data, points)

        self.editor._clear_gallery_ground_truth()
        self.assertEqual(self.editor._gallery_gt_points_tzyx.shape, (0, 4))
        self.assertIsNone(self.editor._gallery_gt_source)
        self.assertNotIn(GALLERY_GT_LAYER_NAME, viewer.layers)
        self.editor._sync_gallery_ground_truth_layer()
        self.assertNotIn(GALLERY_GT_LAYER_NAME, viewer.layers)

    def test_gallery_ground_truth_stays_above_volume_after_volume_rebuild(self) -> None:
        from napari.components import ViewerModel

        viewer = ViewerModel()
        self.editor.napari_viewer = viewer
        self.editor._set_gallery_ground_truth(
            np.asarray([[0, 2, 3, 4]], dtype=np.float32),
            np.asarray([21], dtype=np.uint64),
            Path("sample.geff"),
        )

        # Dataset refresh can recreate the image after GT was already loaded.
        # Interaction point ordering must put GT back over the volume.
        viewer.add_image(
            np.zeros((1, 8, 9, 10), dtype=np.uint16),
            name="real frame volume",
        )
        self.assertEqual(viewer.layers[-1].name, "real frame volume")

        self.editor._sync_gallery_ground_truth_layer()

        self.assertEqual(viewer.layers[-1].name, GALLERY_GT_LAYER_NAME)
        self.assertTrue(viewer.layers[GALLERY_GT_LAYER_NAME].visible)
        self.assertEqual(
            viewer.layers[GALLERY_GT_LAYER_NAME].blending,
            "translucent_no_depth",
        )

    def test_workspace_fullscreen_restores_previous_sidebar_state(self) -> None:
        self.editor.set_control_panel_visible(False)
        self.editor.set_workspace_fullscreen(True)
        self.assertTrue(self.editor._workspace_fullscreen)
        self.assertTrue(self.editor.control_panel.isHidden())
        self.assertTrue(self.editor.control_panel_toggle_button.isHidden())
        self.assertTrue(self.editor.workspace_fullscreen_button.is_exit_mode())
        self.assertEqual(self.editor.workspace_fullscreen_button.toolTip(), "Exit full screen")
        self.assertEqual(
            self.editor.workspace_fullscreen_button.accessibleName(),
            "Exit full screen 3D view",
        )

        escape = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier)
        self.assertTrue(self.editor.eventFilter(self.editor, escape))
        self.assertFalse(self.editor._workspace_fullscreen)
        self.assertFalse(self.editor._control_panel_visible)
        self.assertTrue(self.editor.control_panel.isHidden())
        self.assertFalse(self.editor.control_panel_toggle_button.isHidden())
        self.assertFalse(self.editor.workspace_fullscreen_button.is_exit_mode())
        self.assertEqual(self.editor.workspace_fullscreen_button.toolTip(), "Full screen")
        self.assertEqual(
            self.editor.workspace_fullscreen_button.accessibleName(),
            "Full screen 3D view",
        )

    def test_pending_auto_result_is_saved_only_after_keep_choice(self) -> None:
        output_root = Path(self.settings_dir.name) / "saved"
        self.settings.setValue("storage/output_root", str(output_root))
        temporary = Path(self.settings_dir.name) / "temporary_result"
        temporary.mkdir()
        (temporary / "mask.tif").write_bytes(b"mask")
        self.editor._pending_auto_result = PendingAutoResult(
            path=temporary,
            dataset="PAVAK_2026",
            frame=35,
            output_type="fine_shape",
            config_name="FineTopology_v3",
            source_tiff="/data/t035.tif",
            created_at="2026-08-14T12:00:00+00:00",
        )

        with patch.object(
            self.editor,
            "_ask_pending_auto_result_action",
            return_value="keep",
        ):
            self.assertTrue(
                self.editor._resolve_pending_auto_result("opening another frame")
            )

        saved = list((output_root / RESULTS_FOLDER_NAME).iterdir())
        self.assertEqual(len(saved), 1)
        self.assertIn("PAVAK_2026__f0035__fine_shape__FineTopology_v3", saved[0].name)
        self.assertFalse(temporary.exists())
        self.assertIsNone(self.editor._pending_auto_result)

    def test_pending_auto_result_cancel_keeps_temporary_files(self) -> None:
        temporary = Path(self.settings_dir.name) / "temporary_result"
        temporary.mkdir()
        self.editor._pending_auto_result = PendingAutoResult(
            path=temporary,
            dataset="embryo",
            frame=17,
            output_type="cell_lumen",
            config_name="default",
            source_tiff="/data/t017.tif",
            created_at="2026-08-14T12:00:00+00:00",
        )

        with patch.object(
            self.editor,
            "_ask_pending_auto_result_action",
            return_value="cancel",
        ):
            self.assertFalse(
                self.editor._resolve_pending_auto_result("opening another frame")
            )

        self.assertTrue(temporary.is_dir())
        self.assertIsNotNone(self.editor._pending_auto_result)
        self.editor._pending_auto_result = None

    def test_frame_change_stops_when_result_decision_is_cancelled(self) -> None:
        self.editor.volume_paths = [Path("t000.tif"), Path("t001.tif")]
        self.editor.current_volume_index = 0

        with patch.object(
            self.editor,
            "_resolve_pending_auto_result",
            return_value=False,
        ) as resolve:
            self.editor.set_sequence_index(1)

        resolve.assert_called_once_with("opening another frame")
        self.assertEqual(self.editor.current_volume_index, 0)
        self.assertEqual(self.editor.sequence_slider.value(), 0)


if __name__ == "__main__":
    unittest.main()


class VoxelPanelSpacingTests(unittest.TestCase):
    """The display rows must start at the top of the panel.

    Hiding a widget inside a QFormLayout does not give its row back, so the
    hidden legacy calibration rows kept reserving height and pushed the first
    visible row 56px down, under an empty band.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_editor(self):
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder

        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id=root.name)
        editor.resize(1200, 800)
        editor.show()
        self.app.processEvents()
        editor.voxel_display_panel.show()
        self.app.processEvents()
        return editor

    def tearDown(self) -> None:
        temp_dir = getattr(self, "temp_dir", None)
        if temp_dir is not None:
            temp_dir.cleanup()

    def test_no_empty_band_above_the_first_display_row(self) -> None:
        editor = self.make_editor()
        try:
            body = editor.voxel_display_overlay_body
            layout = body.layout()
            visible = [
                layout.itemAt(index)
                for index in range(layout.count())
                if layout.itemAt(index).widget() is not None
                and not layout.itemAt(index).widget().isHidden()
            ]
            self.assertTrue(visible, "the compact display rows must still be there")
            self.assertLess(
                visible[0].geometry().top(),
                12,
                "hidden form rows are reserving height above the first row again",
            )
        finally:
            editor.close()
            editor.deleteLater()

    def test_panel_has_no_title_row(self) -> None:
        editor = self.make_editor()
        try:
            titles = [
                label
                for label in editor.voxel_display_panel.findChildren(QtWidgets.QLabel)
                if label.text() == "Voxel and display"
            ]
            self.assertEqual(titles, [])
        finally:
            editor.close()
            editor.deleteLater()

    def test_taking_rows_keeps_the_calibration_widgets_alive(self) -> None:
        """takeRow, not removeRow. The calibration code still reads these."""

        editor = self.make_editor()
        try:
            editor.voxel_x.setValue(0.1625)
            editor.voxel_z.setValue(0.65)
            self.assertAlmostEqual(editor.voxel_x.value(), 0.1625, places=4)
            self.assertAlmostEqual(editor.voxel_z.value(), 0.65, places=4)
        finally:
            editor.close()
            editor.deleteLater()


class GroundTruthColumnGeneralityTests(unittest.TestCase):
    """Annotation files must not have to use one house spelling.

    Three ground truth files in one project folder named the same three things
    three different ways, and the reader insisted on file, x, y, z, so it could
    not open any of them.
    """

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.volumes = [Path(f"t{i:03d}.tif") for i in range(6)]

    def write(self, header: str, *rows: str) -> Path:
        path = Path(self.temp_dir.name) / "gt.csv"
        path.write_text("\n".join((header, *rows)) + "\n", encoding="utf-8")
        return path

    def test_folded_names_resolve_to_roles(self) -> None:
        from celluniverse_napari_app.editor.initial_state_tool import resolve_csv_columns

        columns = resolve_csv_columns(
            ["source_file", "gt_label", "X", "centroid_y", "z_raw_slice", "bbox_x_min"]
        )
        self.assertEqual(columns["file"], "source_file")
        self.assertEqual(columns["name"], "gt_label")
        self.assertEqual(columns["x"], "X")
        self.assertEqual(columns["y"], "centroid_y")
        self.assertEqual(columns["z"], "z_raw_slice")
        self.assertEqual(columns["bbox_x_min"], "bbox_x_min")

    def test_bbox_columns_are_not_mistaken_for_coordinates(self) -> None:
        from celluniverse_napari_app.editor.initial_state_tool import resolve_csv_columns

        columns = resolve_csv_columns(["file", "bbox_x_min", "bbox_x_max", "x", "y", "z"])
        self.assertEqual(columns["x"], "x")

    def test_a_centroid_only_ground_truth_loads(self) -> None:
        """The exact file that was refused: z_raw, no radii at all."""

        path = self.write(
            "file,frame,label_id,x,y,z_raw,z_interp,bbox_x_min,bbox_x_max,"
            "bbox_y_min,bbox_y_max,bbox_z_min,bbox_z_max",
            "t000.tif,0,1,189.0,251.0,17.0,119.0,187,191,249,253,16,18",
        )
        cells = result_cells_from_csv_for_sequence(path, self.volumes, 7.0)
        self.assertEqual(len(cells), 1)
        index, cell = cells[0]
        self.assertEqual(index, 0)
        self.assertEqual(cell.name, "1")
        self.assertAlmostEqual(cell.z, 17.0)
        # No ellipsoid in the file, so the bounding box supplies the extent.
        self.assertAlmostEqual(cell.a, 2.0)
        self.assertAlmostEqual(cell.c, 1.0)

    def test_a_prescaled_z_is_divided_back_out(self) -> None:
        path = self.write("frame,fixed_x,fixed_y,fixed_z_interp", "2,10.0,20.0,84.0")
        _index, cell = result_cells_from_csv_for_sequence(path, self.volumes, 7.0)[0]
        self.assertAlmostEqual(cell.z, 12.0)

    def test_a_frame_column_places_rows_without_any_file_column(self) -> None:
        path = self.write("frame,x,y,z", "3,1.0,2.0,4.0")
        self.assertEqual(result_cells_from_csv_for_sequence(path, self.volumes, 7.0)[0][0], 3)

    def test_a_full_ellipsoid_lineage_file_keeps_its_shapes(self) -> None:
        """The native physical output, which must not regress.

        minorRadius marks the file as physical, so z and the radii are
        divided back out of the display scale and the per cell shape survives
        instead of being flattened to a marker.
        """

        path = self.write(
            "file,name,x,y,z,majorRadius,bRadius,minorRadius,theta_x,theta_y,theta_z",
            "t001.tif,Cell type 1_1,192.048,225.175,112.331,47.4967,50,45,"
            "0.356275,1.18587,0.705235",
        )
        _index, cell = result_cells_from_csv_for_sequence(path, self.volumes, 7.0)[0]
        self.assertEqual(cell.name, "Cell type 1_1")
        self.assertAlmostEqual(cell.z, 112.331 / 7.0, places=3)
        self.assertAlmostEqual(cell.c, 45.0 / 7.0, places=3)
        self.assertGreater(cell.a, cell.c, "a flattened ellipsoid means the shape was lost")
        self.assertNotAlmostEqual(cell.theta_y, 0.0)

    def test_missing_coordinates_say_what_the_file_actually_has(self) -> None:
        path = self.write("file,alpha,beta", "t000.tif,1,2")
        with self.assertRaises(ValueError) as caught:
            result_cells_from_csv_for_sequence(path, self.volumes, 7.0)
        self.assertIn("alpha", str(caught.exception))
