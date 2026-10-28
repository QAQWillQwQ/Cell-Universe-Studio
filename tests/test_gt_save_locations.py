"""The save sheet previews, confirms and remembers synchronized GT folders."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from qtpy import QtCore, QtWidgets
import test_synced_lineage_save as fixtures
from celluniverse_napari_app.annotations.csv_save_confirmation import CsvSaveConfirmation
from celluniverse_napari_app.annotations.gt_save_roots import (
    ROOTS_SETTING, load_relative_directory, load_roots, store_roots,
)
from celluniverse_napari_app.annotations.annotation_paths import dataset_output_key


class GTSaveLocationsTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    write = fixtures.SyncedLineageSaveTests.write
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)

    def tearDown(self):
        dialog = getattr(self.editor, "_save_confirmation_dialog", None)
        if dialog is not None:
            dialog.reject()
        for dialog in self.editor.findChildren(CsvSaveConfirmation):
            dialog.reject()
        inventory = getattr(self.editor, "_gt_inventory", None)
        if inventory is not None:
            inventory.timer.stop()
            inventory.watcher.blockSignals(True)
        # A source save schedules an asynchronous GT inventory refresh. Finish
        # that read-only work before this fixture destroys Qt signal owners.
        QtCore.QThreadPool.globalInstance().waitForDone(10000)
        self.app.processEvents()
        fixtures.SyncedLineageSaveTests.tearDown(self)

    def working(self):
        e = self.editor
        e.volume_source_path = self.root / "TIFF/PAVAK_2026/Pos1/SPIMA"
        e.set_sequence_index(2)
        e._import_auto_detect_csv(self.write("detect.csv", [self.row(3)]))
        e.output_dir.setText(str(self.root / "old_single_folder"))
        e.cells[0].x += 0.5
        e._mark_initializer_dirty(immediate=True)
        return e

    def roots(self):
        roots = (self.root / "first_gt_root", self.root / "second_gt_root")
        directories = (roots[0] / "Dr.Pavac's Datasets/Pos1/Human_Annotation",
                       roots[1] / "Dr.Pavac's Datasets/Pos1/Human_Anotation_pos1")
        for folder in directories:
            folder.mkdir(parents=True)
        return roots, directories

    def dialog(self):
        self.editor.show_save_confirmation()
        dialog = self.editor._save_confirmation_dialog
        self.assertIsInstance(dialog, CsvSaveConfirmation)
        return dialog

    def select_roots(self, dialog, roots):
        for root in roots:
            dialog.locations.roots.addItem(str(root))
        dialog.locations.enabled.setChecked(True)
        dialog.locations.changed.emit()

    def targets(self, dialog):
        with dialog._location_scope():
            return self.editor._gt_output_targets(dialog._target())

    def test_small_screen_keeps_save_and_cancel_outside_scroll_area(self):
        self.working()
        dialog = self.dialog()
        dialog.resize(500, 420)
        self.app.processEvents()
        self.assertFalse(dialog.scroll_area.isAncestorOf(dialog.save_button))
        self.assertFalse(dialog.scroll_area.isAncestorOf(dialog.cancel_button))
        self.assertTrue(dialog.save_button.isVisible())
        self.assertLess(dialog.save_button.geometry().bottom(), dialog.height())
        self.assertLess(dialog.cancel_button.geometry().bottom(), dialog.height())

    def test_csv_filename_rejects_windows_reserved_names_before_writing(self):
        self.working()
        dialog = self.dialog()
        for name in ("CON.csv", "nul.csv", "COM1.csv", "bad:name.csv", "bad?name.csv"):
            with self.subTest(name=name):
                dialog.filename_edit.setText(name)
                self.assertFalse(dialog.save_button.isEnabled())
        dialog.filename_edit.setText("🎞️f1~16✅pos1_Lineage.csv")
        self.assertTrue(dialog.save_button.isEnabled())

    def test_first_user_can_save_one_folder_without_configuring_roots(self):
        e = self.working()
        dialog = self.dialog()
        self.assertFalse(dialog.locations.enabled.isChecked())
        self.assertTrue(dialog.folder_edit.isEnabled())
        self.assertEqual(dialog.locations.directories(), ())
        target = dialog._target()
        with patch.object(QtWidgets.QMessageBox, "information"):
            dialog.save_button.click()
        self.assertTrue(target.exists())
        self.assertEqual(load_roots(e.settings), ())
        self.assertIsNone(e._save_confirmation_dialog)

    def test_preview_uses_each_existing_human_folder_and_does_not_write(self):
        e = self.working()
        roots, directories = self.roots()
        dialog = self.dialog()
        self.select_roots(dialog, roots)
        targets = self.targets(dialog)
        self.assertEqual(targets, tuple(folder / dialog.filename_edit.text() for folder in directories))
        self.assertIn("2 location(s)", dialog.target_label.text())
        for target in targets:
            self.assertIn(str(target), dialog.target_label.text())
            self.assertFalse(target.exists())
        self.assertFalse(dialog.folder_edit.isEnabled())
        self.assertEqual(load_roots(e.settings), ())

    def test_success_saves_identical_content_and_remembers_roots(self):
        e = self.working()
        roots, directories = self.roots()
        dialog = self.dialog()
        self.select_roots(dialog, roots)
        dialog.filename_edit.setText("frame3 reviewed.csv")
        targets = self.targets(dialog)
        with patch.object(QtWidgets.QMessageBox, "information"):
            dialog.save_button.click()
        self.assertIsNone(e._save_confirmation_dialog)
        self.assertTrue(all(path.exists() for path in targets))
        self.assertEqual(targets[0].read_bytes(), targets[1].read_bytes())
        self.assertEqual(self.read(targets[0])[1][0]["file"], "t003.tif")
        self.assertEqual(load_roots(e.settings), roots)
        self.assertEqual(e.output_dir.text(), str(directories[0]))
        self.assertFalse(hasattr(e, "_pending_gt_save_roots"))
        self.assertFalse(hasattr(e, "_approved_gt_save_targets"))

    def test_cancellation_keeps_settings_folders_and_manual_edits(self):
        e = self.working()
        before = e._working_frame_fingerprint(e.cells)
        roots, _directories = self.roots()
        dialog = self.dialog()
        self.select_roots(dialog, roots)
        targets = self.targets(dialog)
        dialog.reject()
        self.assertEqual(load_roots(e.settings), ())
        self.assertEqual(e.output_dir.text(), str(self.root / "old_single_folder"))
        self.assertEqual(e._working_frame_fingerprint(e.cells), before)
        self.assertTrue(e._manual_cell_edits_pending)
        self.assertTrue(all(not target.exists() for target in targets))

    def test_missing_root_disables_save_but_user_can_remove_it(self):
        self.working()
        roots, _directories = self.roots()
        missing = self.root / "disconnected_drive"
        dialog = self.dialog()
        self.select_roots(dialog, [*roots, missing])
        self.assertFalse(dialog.save_button.isEnabled())
        self.assertIn("not available", dialog.note.text())
        dialog.locations.roots.setCurrentRow(2)
        dialog.locations.remove_button.click()
        self.assertTrue(dialog.save_button.isEnabled())
        self.assertFalse(missing.exists())

    def test_explicit_relative_directory_is_previewed_and_remembered(self):
        e = self.working()
        roots, _directories = self.roots()
        dialog = self.dialog()
        self.select_roots(dialog, roots)
        relative = "Dr.Pavac's Datasets/Pos1/Human_Annotation/Unfinished"
        dialog.locations.relative.setText(relative)
        targets = self.targets(dialog)
        self.assertEqual(targets, tuple(root / relative / dialog.filename_edit.text() for root in roots))
        for target in targets:
            self.assertIn(str(target), dialog.target_label.text())
        with patch.object(QtWidgets.QMessageBox, "information"):
            dialog.save_button.click()
        self.assertTrue(all(path.exists() for path in targets))
        self.assertEqual(load_relative_directory(e.settings, e.volume_source_path), relative)

    def test_existing_mirror_requires_confirmation_and_cancel_writes_nothing(self):
        e = self.working()
        roots, _directories = self.roots()
        dialog = self.dialog()
        self.select_roots(dialog, roots)
        targets = self.targets(dialog)
        targets[1].write_bytes(b"existing other version")
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel) as warning:
            dialog.save_button.click()
        self.assertEqual(warning.call_count, 1)
        self.assertIn(str(targets[1]), warning.call_args.args[2])
        self.assertFalse(targets[0].exists())
        self.assertEqual(targets[1].read_bytes(), b"existing other version")
        self.assertEqual(load_roots(e.settings), ())
        self.assertIs(e._save_confirmation_dialog, dialog)
        self.assertTrue(e._manual_cell_edits_pending)

    def test_explicit_replace_confirmation_updates_all_mirrors(self):
        self.working()
        roots, _directories = self.roots()
        dialog = self.dialog()
        self.select_roots(dialog, roots)
        targets = self.targets(dialog)
        targets[1].write_bytes(b"existing other version")
        with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Yes), \
                patch.object(QtWidgets.QMessageBox, "information"):
            dialog.save_button.click()
        self.assertIsNone(self.editor._save_confirmation_dialog)
        self.assertEqual(targets[0].read_bytes(), targets[1].read_bytes())
        self.assertNotEqual(targets[1].read_bytes(), b"existing other version")

    def test_late_mirror_write_failure_rolls_back_and_does_not_remember_new_roots(self):
        e = self.working()
        roots, _directories = self.roots()
        dialog = self.dialog()
        self.select_roots(dialog, roots)
        targets = self.targets(dialog)
        from celluniverse_napari_app.annotations import gt_save_transaction
        original_replace = gt_save_transaction.os.replace

        def replace(source, destination):
            if Path(destination) == targets[1] and ".studio-sync-new-" in Path(source).name:
                raise OSError("second drive write failure")
            return original_replace(source, destination)

        with patch.object(gt_save_transaction.os, "replace", side_effect=replace), \
                patch.object(QtWidgets.QMessageBox, "warning") as warning, \
                patch.object(QtWidgets.QMessageBox, "information"):
            dialog.save_button.click()
        self.assertIn("second drive write failure", warning.call_args.args[2])
        self.assertTrue(all(not path.exists() for path in targets))
        self.assertEqual(load_roots(e.settings), ())
        self.assertIs(e._save_confirmation_dialog, dialog)
        self.assertTrue(e._manual_cell_edits_pending)
        self.assertFalse(hasattr(e, "_pending_gt_save_roots"))

    def test_changed_mirror_during_replace_confirmation_does_not_get_overwritten(self):
        e = self.working()
        roots, _directories = self.roots()
        dialog = self.dialog()
        self.select_roots(dialog, roots)
        targets = self.targets(dialog)
        targets[1].write_bytes(b"before confirmation")

        def external_edit(*_args):
            targets[1].write_bytes(b"concurrent other editor")
            return QtWidgets.QMessageBox.Yes

        with patch.object(QtWidgets.QMessageBox, "warning", side_effect=external_edit), \
                patch.object(QtWidgets.QMessageBox, "information"):
            dialog.save_button.click()
        self.assertFalse(targets[0].exists())
        self.assertEqual(targets[1].read_bytes(), b"concurrent other editor")
        self.assertIs(e._save_confirmation_dialog, dialog)
        self.assertEqual(load_roots(e.settings), ())

    def test_invalid_settings_still_allow_opening_save_to_repair_them(self):
        e = self.working()
        e.settings.setValue(ROOTS_SETTING, "not valid JSON")
        with patch.object(QtWidgets.QMessageBox, "warning"):
            dialog = self.dialog()
        self.assertFalse(dialog.save_button.isEnabled())
        self.assertTrue(dialog.locations.add_button.isEnabled())
        self.assertEqual(e.settings.value(ROOTS_SETTING), "not valid JSON")

    def test_invalid_saved_relative_mapping_does_not_crash_the_dialog(self):
        e = self.working()
        roots, _directories = self.roots()
        store_roots(e.settings, roots)
        key = dataset_output_key(e.volume_source_path) + "/sync_relative"
        e.settings.setValue(key, "../outside")
        with patch.object(QtWidgets.QMessageBox, "warning"):
            dialog = self.dialog()
        self.assertFalse(dialog.save_button.isEnabled())
        dialog.locations.relative.setText("Dr.Pavac's Datasets/Pos1/Human_Annotation")
        self.assertTrue(dialog.save_button.isEnabled())

    def test_disabling_sync_can_save_one_folder_despite_invalid_saved_mapping(self):
        e = self.working()
        roots, _directories = self.roots()
        store_roots(e.settings, roots)
        e.settings.setValue(dataset_output_key(e.volume_source_path) + "/sync_relative", "../outside")
        dialog = self.dialog()
        self.assertFalse(dialog.save_button.isEnabled())
        dialog.locations.enabled.setChecked(False)
        self.assertTrue(dialog.save_button.isEnabled())
        target = dialog._target()
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.save_button.click()
        warning.assert_not_called()
        self.assertTrue(target.exists())
        self.assertIsNone(e._save_confirmation_dialog)
        self.assertEqual(load_roots(e.settings), ())

    def test_gt_worker_finishing_after_editor_signal_deletion_does_not_abort(self):
        from celluniverse_napari_app.datasets.gt_availability import _Scan
        worker = _Scan(1, (), {})
        result = ({}, {}, set(), [])
        deleted_signal = SimpleNamespace(done=SimpleNamespace(emit=lambda *_args: (_ for _ in ()).throw(
            RuntimeError("wrapped C/C++ object of type _Signals has been deleted"))))
        worker.signals = deleted_signal
        with patch("celluniverse_napari_app.datasets.gt_availability.scan", return_value=result):
            worker.run()


if __name__ == "__main__":
    unittest.main()
