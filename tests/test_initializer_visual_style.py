from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import (
    DatasetGammaSlider,
    DisplayColorSwatchButton,
    InitialStateBuilder,
    ManualCell,
    SequenceTimelineSlider,
)
from celluniverse_napari_app.ui.visual_style import visual_style_controller


class InitializerVisualStyleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.controller = visual_style_controller()
        self.controller.set_style("fancy")
        self.temp = tempfile.TemporaryDirectory()
        self.settings = QtCore.QSettings(str(Path(self.temp.name) / "settings.ini"), QtCore.QSettings.IniFormat)
        self.editor = InitialStateBuilder(settings=self.settings)

    def tearDown(self):
        self.editor._hide_busy_dialog()
        self.editor._close_approved = True
        self.editor.close()
        self.editor.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.controller.set_style("fancy")
        self.temp.cleanup()

    def test_live_switch_preserves_editing_controls_cells_and_dirty_state(self):
        self.editor.volume = np.zeros((3, 6, 6), dtype=np.uint16)
        self.editor.cells = [ManualCell("cell1", 0, "mature", 2.0, 3.0, 1.0)]
        self.editor._mark_initializer_saved()
        self.editor.cells[0].x = 3.5
        self.editor._manual_cell_edits_pending = True
        self.editor._initializer_dirty_pending = True
        before = self.editor._initializer_recovery_fingerprint()
        controls = self.editor.findChildren(QtWidgets.QAbstractButton)
        control_ids = [id(control) for control in controls]
        settings = {key: self.settings.value(key) for key in self.settings.allKeys()}
        csv_path = self.editor.output_dir.text()
        cells = self.editor.cells
        with patch.object(self.editor, "sync_napari") as sync, patch.object(self.editor, "_build_ui") as build:
            for style in ("minimal", "fancy", "minimal"):
                self.controller.set_style(style)
                self.assertIs(self.editor.cells, cells)
                self.assertEqual(self.editor._initializer_recovery_fingerprint(), before)
                self.assertTrue(self.editor._manual_cell_edits_pending)
                self.assertTrue(self.editor._initializer_dirty_pending)
                self.assertEqual(self.editor.output_dir.text(), csv_path)
                self.assertEqual([id(control) for control in self.editor.findChildren(QtWidgets.QAbstractButton)], control_ids)
            sync.assert_not_called()
            build.assert_not_called()
        self.assertEqual({key: self.settings.value(key) for key in self.settings.allKeys()}, settings)

    def test_minimal_stops_native_install_attempts_without_losing_fancy_styles(self):
        fancy_style = self.editor.overlay_save_widget.styleSheet()
        with patch("celluniverse_napari_app.editor.initial_state_tool.apply_macos_vibrancy") as native:
            self.controller.set_style("minimal")
            self.editor._install_voxel_display_native_glass(allow_hidden=True)
            self.editor._install_dataset_display_native_glass(allow_hidden=True)
            self.editor._install_native_glass_controls(allow_hidden=True)
            native.assert_not_called()
        self.assertIn("palette(window)", self.editor.overlay_save_widget.styleSheet())
        self.assertNotIn("rgba", self.editor.overlay_save_widget.styleSheet())
        self.controller.set_style("fancy")
        self.assertEqual(self.editor.overlay_save_widget.styleSheet(), fancy_style)

    def test_overlay_shadow_returns_after_switching_back_to_fancy(self):
        shadow = QtWidgets.QGraphicsDropShadowEffect(self.editor.voxel_display_panel)
        self.editor.voxel_display_panel.setGraphicsEffect(shadow)
        self.assertTrue(shadow.isEnabled())
        self.controller.set_style("minimal")
        self.assertFalse(shadow.isEnabled())
        self.controller.set_style("fancy")
        self.assertTrue(shadow.isEnabled())

    def test_timeline_and_gamma_keep_values_and_shortcuts_in_both_styles(self):
        timeline = SequenceTimelineSlider(self.editor)
        timeline.setRange(0, 2)
        timeline.set_frame_numbers([3, 7, 12])
        timeline.setValue(1)
        timeline.resize(400, 46)
        next_frame = QtTest.QSignalSpy(timeline.nextFrameRequested)
        gamma = DatasetGammaSlider(self.editor)
        gamma.setValue(1.25)
        gamma.resize(250, 43)
        changes = QtTest.QSignalSpy(gamma.valueChanged)
        for style in ("minimal", "fancy"):
            self.controller.set_style(style)
            self.assertEqual(timeline.bubble_text(), "7")
            self.assertEqual(timeline.displayed_frame_number(), 7)
            QtTest.QTest.keyClick(timeline, QtCore.Qt.Key_Right)
            QtTest.QTest.keyClick(gamma, QtCore.Qt.Key_Right)
            self.assertFalse(timeline.grab().isNull())
            self.assertFalse(gamma.grab().isNull())
        self.assertEqual(len(next_frame), 2)
        self.assertEqual(len(changes), 2)
        self.assertAlmostEqual(gamma.value(), 1.27)

    def test_flat_swatch_preserves_exact_scientific_color_and_menu_actions(self):
        swatch = self.editor.findChildren(DisplayColorSwatchButton)[0]
        color = QtGui.QColor("#34d6c7")
        swatch.setSwatchColor(color)
        menu = swatch.menu()
        actions = list(menu.actions())
        self.controller.set_style("minimal")
        image = swatch.grab().toImage()
        self.assertEqual(image.pixelColor(image.width() // 2, image.height() // 2).name(), color.name())
        self.assertEqual(swatch.swatchColor(), color)
        self.assertIs(swatch.menu(), menu)
        self.assertEqual(menu.actions(), actions)
        self.controller.set_style("fancy")
        self.assertEqual(swatch.swatchColor(), color)
        self.assertEqual(menu.actions(), actions)

    def test_running_progress_dialog_restyles_without_restart_or_cancel(self):
        self.controller.set_style("minimal")
        with patch("celluniverse_napari_app.editor.initial_state_tool.apply_macos_vibrancy", return_value=0) as native:
            self.editor._show_busy_dialog("Test run", "Reading data")
            native.assert_not_called()
        dialog = self.editor._busy_dialog
        indicator = self.editor._busy_loading_indicator
        indicator.setRange(0, 100)
        indicator.setValue(37)
        self.editor._set_busy_stage(2, "Building surfaces")
        cancel = self.editor._busy_cancel_button
        glass = dialog.findChild(QtWidgets.QFrame, "AutoDetectGlassPanel")
        with patch("celluniverse_napari_app.editor.initial_state_tool.apply_macos_vibrancy", return_value=0):
            for style in ("fancy", "minimal"):
                self.controller.set_style(style)
                self.assertIs(self.editor._busy_dialog, dialog)
                self.assertIs(self.editor._busy_loading_indicator, indicator)
                self.assertIs(self.editor._busy_cancel_button, cancel)
                self.assertEqual(indicator.progress_bar.value(), 37)
                self.assertEqual(self.editor._busy_stage_index, 2)
                self.assertEqual(self.editor._busy_status_label.text(), "Building surfaces")
        self.assertTrue(cancel.isEnabled())
        self.assertEqual(indicator.progress_bar.height(), 36)
        from celluniverse_napari_app.ui.theme import current_theme
        self.assertIn(current_theme().panel, glass.styleSheet())
        self.assertFalse(any("installation failed" in line for line in self.editor._auto_detect_log_lines))

    def test_detection_and_csv_sheet_follow_live_color_changes_without_saving(self):
        from celluniverse_napari_app.ui.theme import apply_theme, current_theme
        from celluniverse_napari_app.validation.theme_acceptance import contrast_ratio
        from celluniverse_napari_app.ui.dialog_glass import install_dialog_glass
        from celluniverse_napari_app.annotations.csv_save_confirmation import CsvSaveConfirmation
        install_dialog_glass(self.app)
        self.editor.volume = np.zeros((3, 6, 6), dtype=np.uint16)
        self.editor.cells = [ManualCell("cell1", 0, "mature", 2., 3., 1.)]
        self.editor.output_dir.setText(str(Path(self.temp.name) / "no files written"))
        self.editor._auto_ml_start = {"ml_requested": True, "summary": "ML execution pending", "details": "Model checkpoint details"}
        self.editor._show_busy_dialog("Test detection", "Reading TIFF")
        indicator = self.editor._busy_loading_indicator
        indicator.setRange(0, 100)
        indicator.setValue(37)
        self.editor._set_busy_stage(2, "Building surfaces")
        sheet = CsvSaveConfirmation(self.editor)
        sheet.show()
        filename = sheet.filename_edit.text()
        before = self.editor._working_frame_fingerprint(self.editor.cells)
        with patch.object(self.editor, "_save_working_csv") as writer:
            for color in ("dark", "light"):
                apply_theme(self.app, color)
                for style in ("fancy", "minimal"):
                    self.controller.set_style(style)
                    self.app.processEvents()
                    for text in (self.editor._busy_title_label, self.editor._busy_status_label,
                                 self.editor._busy_ml_summary, sheet.summary, sheet.note):
                        self.assertGreaterEqual(contrast_ratio(text.palette().color(QtGui.QPalette.WindowText), current_theme().panel), 7)
                        self.assertFalse(text.grab().isNull())
                    for log in (self.editor._busy_log_widget, self.editor._busy_ml_details):
                        self.assertGreaterEqual(contrast_ratio(log.palette().color(QtGui.QPalette.Text), log.palette().color(QtGui.QPalette.Base)), 7)
                    self.assertEqual(indicator.progress_bar.value(), 37)
                    self.assertEqual(sheet.filename_edit.text(), filename)
                    self.assertEqual(self.editor._working_frame_fingerprint(self.editor.cells), before)
                    self.assertFalse(self.editor._busy_dialog.testAttribute(QtCore.Qt.WA_TranslucentBackground))
                    self.assertFalse(sheet.testAttribute(QtCore.Qt.WA_TranslucentBackground))
            writer.assert_not_called()
        sheet.reject()
        sheet.deleteLater()
        self.assertFalse(Path(self.editor.output_dir.text()).exists())


if __name__ == "__main__":
    unittest.main()
