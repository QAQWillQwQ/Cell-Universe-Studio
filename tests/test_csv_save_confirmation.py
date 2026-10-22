"""A save chord opens a sheet; only its explicit save action can write files."""
import unittest
from unittest.mock import patch

from qtpy import QtCore, QtGui, QtTest, QtWidgets
import test_synced_lineage_save as fixtures
import test_lineage_component_save as components
from celluniverse_napari_app.csv_save_confirmation import CsvSaveConfirmation


class CsvSaveConfirmationTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)
    prepare = components.LineageComponentSaveTests.prepare

    def tearDown(self):
        dialog = getattr(self.editor, "_save_confirmation_dialog", None)
        if dialog is not None:
            dialog.reject()
        for dialog in self.editor.findChildren(CsvSaveConfirmation):
            dialog.reject()
        fixtures.SyncedLineageSaveTests.tearDown(self)

    def working(self):
        e = self.editor
        e.set_sequence_index(2)
        e._import_auto_detect_csv(self.write("detect.csv", [self.row(3)]))
        e.output_dir.setText(str(self.root / "saved"))
        return e

    def test_ctrl_and_command_s_open_without_writing_and_cancel_keeps_edits(self):
        e = self.working()
        original = e._working_frame_fingerprint(e.cells)
        for modifier in (QtCore.Qt.ControlModifier, QtCore.Qt.MetaModifier):
            with patch.object(e, "save_csv") as direct, patch.object(e, "_save_working_csv") as writer:
                self.assertTrue(e._handle_edit_key(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_S, modifier)))
                dialog = e._save_confirmation_dialog
                self.assertIsInstance(dialog, CsvSaveConfirmation)
                self.assertIn("3", dialog.summary.text())
                dialog.folder_edit.setText(str(self.root / "cancelled"))
                dialog.reject()
                writer.assert_not_called()
                direct.assert_not_called()
            self.assertEqual(e.output_dir.text(), str(self.root / "saved"))
            self.assertEqual(e._working_frame_fingerprint(e.cells), original)
            self.assertFalse((self.root / "saved").exists())
            self.assertFalse((self.root / "cancelled").exists())

    def test_real_shortcut_from_path_input_and_repeat_enter_do_not_write(self):
        e = self.working()
        e.show()
        e.activateWindow()
        e.output_dir.setFocus()
        self.app.processEvents()
        with patch.object(e, "_save_working_csv") as writer:
            QtTest.QTest.keyClick(e.output_dir, QtCore.Qt.Key_S, QtCore.Qt.ControlModifier)
            dialog = e._save_confirmation_dialog
            self.assertIsNotNone(dialog)
            self.app.processEvents()
            QtTest.QTest.keyClick(dialog.filename_edit, QtCore.Qt.Key_Return)
            QtTest.QTest.keyClick(dialog.filename_edit, QtCore.Qt.Key_S, QtCore.Qt.ControlModifier)
            self.app.sendEvent(dialog, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_S,
                                                     QtCore.Qt.ControlModifier, "s", True))
            self.assertIs(e._save_confirmation_dialog, dialog)
            self.assertTrue(dialog.isVisible())
            writer.assert_not_called()
            QtTest.QTest.keyClick(dialog, QtCore.Qt.Key_Escape)
            self.assertIsNone(e._save_confirmation_dialog)

    def test_manual_button_writes_exact_preview_filename_even_after_time_changes(self):
        e = self.working()
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        dialog.filename_edit.setText("frame3 chosen.csv")
        target = dialog._target()
        with patch.object(e, "_multi_frame_save_timestamp", return_value="later"), patch.object(QtWidgets.QMessageBox, "information"):
            dialog.save_button.click()
        self.assertIsNone(e._save_confirmation_dialog)
        self.assertEqual(list((self.root / "saved").glob("*.csv")), [target])
        self.assertEqual(self.read(target)[1][0]["file"], "t003.tif")

    def check_changed_context(self, change):
        e = self.working()
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        change(e)
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.save_button.click()
        self.assertIn("changed", warning.call_args.args[2])
        self.assertFalse((self.root / "saved").exists())
        dialog.reject()

    def test_changed_frame_blocks_stale_save(self):
        self.check_changed_context(lambda e: e.set_sequence_index(0))

    def test_changed_background_detection_blocks_stale_save(self):
        self.check_changed_context(lambda e: setattr(e.cells[0], "x", 99))

    def test_merge_preview_and_overwrite_keep_unrelated_sources_and_working_cells(self):
        self.prepare()
        e = self.editor
        originals = {path: path.read_bytes() for path in (self.secondary, self.unrelated)}
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        dialog.mode.setCurrentIndex(1)
        target = dialog._target()
        self.assertIn("f1~6", target.name)
        self.assertEqual(target.parent, self.primary.parent)
        self.assertFalse(dialog.folder_edit.isEnabled())
        with patch.object(e, "_multi_frame_save_timestamp", return_value="later"), patch.object(QtWidgets.QMessageBox, "information"):
            dialog.save_button.click()
        self.assertTrue(target.exists())
        self.assertFalse(self.primary.exists())
        self.assertEqual(len(self.read(target)[1]), 6)
        for path, before in originals.items():
            self.assertEqual(path.read_bytes(), before)
        self.assertEqual(len(e._working_cells_by_index[28]), 1)

    def test_save_new_lineage_preserves_all_original_csvs(self):
        self.prepare()
        e = self.editor
        originals = {path: path.read_bytes() for path in (self.primary, self.secondary, self.unrelated)}
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        dialog.folder_edit.setText(str(self.root / "export"))
        # Export to a newly chosen folder, not a source's original directory.
        target = dialog._target()
        with patch.object(QtWidgets.QMessageBox, "information"):
            dialog.save_button.click()
        self.assertTrue(target.exists())
        self.assertEqual(len(self.read(target)[1]), 6)
        for path, before in originals.items():
            self.assertEqual(path.read_bytes(), before)

    def test_read_only_gt_cannot_be_overwritten(self):
        self.prepare()
        e = self.editor
        with patch.object(e, "_read_only_gt_sources", return_value=[self.primary]):
            e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        self.assertFalse(dialog.mode.model().item(1).isEnabled())
        dialog.mode.setCurrentIndex(1)
        self.assertFalse(dialog.save_button.isEnabled())
        self.assertTrue(self.primary.exists())

    def test_existing_filename_requires_another_explicit_replace_choice(self):
        e = self.working()
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        target = dialog._target()
        target.parent.mkdir()
        target.write_text("keep this", encoding="utf-8")
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel):
            dialog.save_button.click()
        self.assertEqual(target.read_text(), "keep this")
        self.assertIs(e._save_confirmation_dialog, dialog)

    def test_detection_finishing_inside_replace_warning_cannot_change_saved_cells(self):
        e = self.working()
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        target = dialog._target()
        target.parent.mkdir()
        target.write_text("keep this", encoding="utf-8")
        def detector_finished(*args):
            e.cells[0].x = 101
            return QtWidgets.QMessageBox.Yes
        with patch.object(QtWidgets.QMessageBox, "warning", side_effect=detector_finished):
            dialog.save_button.click()
        self.assertEqual(target.read_text(), "keep this")
        self.assertIs(e._save_confirmation_dialog, dialog)

    def test_empty_frame_has_disabled_save_and_failed_write_keeps_dialog(self):
        e = self.editor
        e.show_save_confirmation()
        self.assertFalse(e._save_confirmation_dialog.save_button.isEnabled())
        e._save_confirmation_dialog.reject()
        e = self.working()
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        with patch.object(e, "_save_working_csv", side_effect=OSError("read only drive")), patch.object(QtWidgets.QMessageBox, "warning"):
            dialog.save_button.click()
        self.assertIs(e._save_confirmation_dialog, dialog)
        self.assertTrue(e.cells)
        self.assertFalse((self.root / "saved").exists())
