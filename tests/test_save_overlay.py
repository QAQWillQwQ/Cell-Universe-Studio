"""Overlay actions use the same frame, destination and save engine as the sidebar."""
import unittest
from unittest.mock import patch

import test_lineage_component_save as component_fixtures
import test_synced_lineage_save as fixtures
from qtpy import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.ui.glow_save_button import GlowSaveButton


class SaveOverlayTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)
    prepare = component_fixtures.LineageComponentSaveTests.prepare

    def assert_mirrored(self):
        e = self.editor
        for name in ("output_dir", "normal_save_button", "multi_frame_save_button",
                     "multi_frame_save_source_label", "multi_frame_save_description",
                     "lineage_repair_status", "lineage_repair_undo_button", "choose_output_button"):
            original, mirror = getattr(e, name), getattr(e, "overlay_" + name)
            self.assertEqual(original.text(), mirror.text(), name)
            self.assertEqual(original.isEnabled(), mirror.isEnabled(), name)
        self.assertEqual(e.normal_save_button_row.isHidden(), e.overlay_normal_save_button.isHidden())
        self.assertEqual(e.multi_frame_save_widget.isHidden(), e.overlay_multi_frame_save_widget.isHidden())

    def test_save_module_is_directly_after_demo_and_uses_glow_buttons(self):
        e = self.editor
        layout = e.auto_detection_overlay_section.body.layout()
        index = layout.indexOf(e.overlay_open_algorithm_demo_button)
        self.assertIs(layout.itemAt(index + 1).widget(), e.overlay_save_widget)
        for button in (e.normal_save_button, e.multi_frame_save_button,
                       e.overlay_normal_save_button, e.overlay_multi_frame_save_button):
            self.assertIsInstance(button, GlowSaveButton)
        self.assert_mirrored()

    def test_folder_changes_sync_both_directions_and_use_same_dataset_setting(self):
        e = self.editor
        e.output_dir.setText(str(self.root / "first"))
        self.assertEqual(e.overlay_output_dir.text(), e.output_dir.text())
        with patch.object(e, "_remember_dataset_output_dir") as remember:
            e.overlay_output_dir.selectAll()
            QtTest.QTest.keyClicks(e.overlay_output_dir, "new folder")
            self.assertEqual(e.output_dir.text(), "new folder")
            self.assertEqual(remember.call_args.args, ("new folder",))
        with patch("celluniverse_napari_app.editor.initial_state_tool.choose_directory", return_value=str(self.root / "chosen")):
            e.overlay_choose_output_button.click()
        self.assertEqual(e.output_dir.text(), str(self.root / "chosen"))
        self.assert_mirrored()

    def test_editing_middle_of_overlay_path_keeps_cursor_and_undo(self):
        e = self.editor
        e.output_dir.setText("C:/data/cells")
        e.overlay_output_dir.setCursorPosition(3)
        QtTest.QTest.keyClicks(e.overlay_output_dir, "new/")
        self.assertEqual(e.overlay_output_dir.text(), "C:/new/data/cells")
        self.assertEqual(e.overlay_output_dir.cursorPosition(), 7)
        self.assertTrue(e.overlay_output_dir.isUndoAvailable())

    def test_working_overlay_save_writes_only_active_frame(self):
        e = self.editor
        for frame in (1, 3):
            e.set_sequence_index(frame - 1)
            e._import_auto_detect_csv(self.write(f"detect{frame}.csv", [self.row(frame)]))
        e.output_dir.setText(str(self.root / "saved"))
        with patch.object(QtWidgets.QMessageBox, "information"):
            e.overlay_normal_save_button.click()
            self.assertFalse((self.root / "saved").exists())
            e._save_confirmation_dialog.save_button.click()
        saved = list((self.root / "saved").glob("*.csv"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(len(self.read(saved[0])[1]), 1)
        self.assertEqual(self.read(saved[0])[1][0]["file"], "t003.tif")
        self.assertEqual(len(e._working_cells_by_index[0]), 1)
        self.assert_mirrored()

    def test_gt_merge_and_unrelated_working_frames_stay_in_sync(self):
        self.prepare()
        e = self.editor
        self.assertIn("Merge frames 1–6", e.overlay_multi_frame_save_button.text())
        self.assert_mirrored()
        for frame in (1, 4, 6, 20, 21, 29):
            e.set_sequence_index(frame - 1)
            self.assert_mirrored()
            if frame in (21, 29):
                self.assertFalse(e.overlay_normal_save_button.isHidden())
            elif frame <= 6:
                self.assertIn("Merge frames 1–6", e.overlay_multi_frame_save_button.text())
                self.assertTrue(e.overlay_normal_save_button.isHidden())
        # Overlay GT action invokes the canonical handler once, not the Auto Detect save.
        e.set_sequence_index(3)
        other_source_before = self.secondary.read_bytes()
        with patch.object(QtWidgets.QMessageBox, "information"):
            e.overlay_multi_frame_save_button.click()
            dialog = e._save_confirmation_dialog
            dialog.mode.setCurrentIndex(1)
            dialog.save_button.click()
        self.assertFalse(self.primary.exists())
        self.assertEqual(len(self.read(e._gallery_result_source)[1]), 6)
        self.assertEqual(self.secondary.read_bytes(), other_source_before)
        self.assertEqual(len(e._working_cells_by_index[28]), 1)
        self.assert_mirrored()

    def test_undo_and_disabled_folder_mirror_without_another_undo_stack(self):
        self.prepare()
        self.assertFalse(self.editor.overlay_output_dir.isEnabled())
        self.assert_mirrored()
        before = len(self.editor._lineage_repair_undo_stack)
        self.assertGreater(before, 0)
        self.editor.overlay_lineage_repair_undo_button.click()
        self.assertEqual(len(self.editor._lineage_repair_undo_stack), before - 1)
        self.assert_mirrored()
