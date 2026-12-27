"""A save chord opens a sheet; only its explicit save action can write files."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from qtpy import QtCore, QtGui, QtTest, QtWidgets
import test_synced_lineage_save as fixtures
import test_lineage_component_save as components
from celluniverse_napari_app.annotations.csv_save_confirmation import CsvSaveConfirmation


class CsvSaveConfirmationTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)
    prepare = components.LineageComponentSaveTests.prepare

    def imported_frame40(self):
        from dataclasses import replace
        e = self.editor
        e.volume_paths = [self.root / "SPIMA_t040.tif"]
        e.volume_source_path = self.root / "pos1"
        source = self.write("40 pos1.csv", [self.row(40)])
        e.load_gallery_result_cells_csv(source)
        e.cells[0].x = 8
        e.cells[0].cell_labels = ("Diffuse Chromatin",)
        e.cells.append(replace(e.cells[0], name="extra", source_node_id="extra",
                               source_parent_id="", lineage_root_id="extra",
                               source_csv_row=-1, cell_labels=()))
        e._mark_initializer_dirty(immediate=True)
        with patch.object(e, "_multi_frame_save_timestamp", return_value="10252026.1000"):
            e.show_save_confirmation()
        return e, source, e._save_confirmation_dialog

    def test_single_gt_explicit_overwrite_renames_to_current_count_and_labels(self):
        e, source, dialog = self.imported_frame40()
        self.assertFalse(dialog.mode.isVisible())
        self.assertTrue(dialog.overwrite_button.isVisible())
        self.assertTrue(dialog.filename_edit.isEnabled())
        target = dialog._target()
        self.assertEqual(target.name, "40_2cells🧬1 pos1 10252026.1000.csv")
        self.assertEqual(target.parent, source.parent)
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.overwrite_button.click()
        warning.assert_not_called()
        self.assertFalse(source.exists())
        rows = self.read(target)[1]
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[0]["x"]), 8)
        self.assertEqual(e._gallery_result_source, target)
        self.assertFalse(e._modified_gallery_cells_by_index())
        self.assertFalse(e._manual_cell_edits_pending)

    def test_single_gt_save_new_preserves_original_and_cancel_writes_nothing(self):
        e, source, dialog = self.imported_frame40()
        original = source.read_bytes()
        target = dialog._target()
        dialog.reject()
        self.assertTrue(source.exists())
        self.assertFalse(target.exists())
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        self.assertEqual(dialog.mode.currentData(), "new")
        target = dialog._target()
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.save_button.click()
        warning.assert_not_called()
        self.assertEqual(source.read_bytes(), original)
        self.assertTrue(target.exists())

    def test_save_blocked_by_lineage_conflict_names_the_current_draft(self):
        source, dialog = self.lineage_file()
        e = self.editor
        original = source.read_bytes()
        target = dialog._target()
        e._sequence_editable_cells_by_index[1][0].source_parent_id = "Other"
        # Reopen after the edit so the dialog's change detector accepts it.
        dialog.reject()
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        target = dialog._target()
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.save_button.click()
        message = warning.call_args.args[2]
        self.assertIn("inconsistent parent IDs", message)
        self.assertIn(str(e._initializer_recovery_path()), message)
        draft = json.loads(e._initializer_recovery_path().read_bytes())
        self.assertEqual(draft["sequence_cells_by_index"]["1"][0]["source_parent_id"], "Other")
        self.assertEqual(source.read_bytes(), original)
        self.assertFalse(target.exists())
        self.assertTrue(e._manual_cell_edits_pending)
        dialog.reject()

    def test_failed_recovery_keeps_last_good_snapshot_and_retries_same_edit(self):
        e, source, dialog = self.imported_frame40()
        draft_path = e._initializer_recovery_path()
        previous = draft_path.read_bytes()
        previous_id = e._last_recovery_draft_fingerprint
        dialog.reject()
        e.cells[0].x = 13
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        with patch.object(e, "export_merged_lineage_csv", side_effect=ValueError("Blocked")), \
             patch.object(QtCore.QSaveFile, "open", return_value=False), \
             patch.object(e, "_log_napari_error"), \
             patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.save_button.click()
        self.assertIn("recovery copy also failed", warning.call_args.args[2])
        self.assertEqual(draft_path.read_bytes(), previous)
        self.assertEqual(e._last_recovery_draft_fingerprint, previous_id)
        self.assertTrue(e._initializer_dirty_pending)
        self.assertTrue(e._recovery_autosave_timer.isActive())
        with patch.object(e, "_initializer_recovery_payload", wraps=e._initializer_recovery_payload) as snapshot:
            self.assertTrue(e._flush_initializer_recovery_draft())
            snapshot.assert_called_once()
        self.assertEqual(json.loads(draft_path.read_bytes())["cells"][0]["x"], 13)
        self.assertFalse(e._recovery_write_error_fingerprint)
        self.assertFalse(e._initializer_dirty_pending)
        self.assertTrue(source.exists())
        dialog.reject()

    def test_new_manual_cell_does_not_copy_another_cells_prediction(self):
        from dataclasses import replace
        e = self.editor
        source = self.write("original.csv", [
            self.row(1, autoLineageEvidence="edge", autoLineageSource="run",
                     autoLineageReviewStatus="human_checked", autoLineageStatus="needs_review")
        ])
        e.load_gallery_result_cells_csv(source)
        e.cells.append(replace(e.cells[0], name="Manual_f1_1_1", source_node_id="Manual_f1_1_1",
                               source_csv_row=-1, source_template_csv_row=0, x=11))
        original, added = e._merged_lineage_rows()[1]
        self.assertEqual(original["autoLineageEvidence"], "edge")
        self.assertEqual(added["voxel_size_z"], "7")
        for field in ("autoLineageEvidence", "autoLineageReviewStatus", "autoLineageSource", "autoLineageStatus"):
            self.assertEqual(added[field], "")

    def test_single_gt_manual_rename_and_existing_target_protection(self):
        e, source, dialog = self.imported_frame40()
        before = source.read_bytes()
        target = source.with_name("40 reviewed.csv")
        target.write_text("unrelated file")
        dialog.filename_edit.setText(target.name)
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.overwrite_button.click()
        self.assertTrue(warning.called)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(target.read_text(), "unrelated file")
        dialog.filename_edit.setText("40 accepted.csv")
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.overwrite_button.click()
        warning.assert_not_called()
        self.assertFalse(source.exists())
        self.assertTrue(source.with_name("40 accepted.csv").exists())

    def test_single_gt_failed_source_removal_rolls_back_file_and_retains_edits(self):
        e, source, dialog = self.imported_frame40()
        before = source.read_bytes()
        target = dialog._target()
        original_unlink = Path.unlink
        def fail_source(path, *args, **kwargs):
            if path == source:
                raise OSError("source removal failed")
            return original_unlink(path, *args, **kwargs)
        with patch.object(Path, "unlink", fail_source), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.overwrite_button.click()
        self.assertTrue(warning.called)
        self.assertEqual(source.read_bytes(), before)
        self.assertFalse(target.exists())
        self.assertEqual(e._gallery_result_source, source)
        self.assertTrue(e._manual_cell_edits_pending)
        self.assertEqual(e.cells[0].x, 8)

    def test_single_gt_overwrite_renames_both_synchronized_sources(self):
        e, source, dialog = self.imported_frame40()
        roots = (self.root / "repoA", self.root / "repoB")
        for root in roots:
            (root / "pos1").mkdir(parents=True)
            (root / "pos1" / source.name).write_bytes(source.read_bytes())
            dialog.locations.roots.addItem(str(root))
        dialog.locations.relative.setText("pos1")
        dialog.locations.enabled.setChecked(True)
        target = dialog._target(overwrite=True)
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.overwrite_button.click()
        warning.assert_not_called()
        for root in roots:
            self.assertFalse((root / "pos1" / source.name).exists())
            self.assertEqual((root / "pos1" / target.name).read_bytes(), target.read_bytes())
        self.assertFalse(source.exists())

    def lineage_file(self):
        rows = []
        for frame in (1, 2, 3):
            row = self.row(frame, nodeId="Founder", parentId="", lineageRoot="Founder",
                           lineageColor="#ff8000", manualLineageLinked="1")
            row["name"] = "Founder"
            rows.append(row)
        source = self.write("old_f1~3_lineage.csv", rows)
        self.editor.load_gallery_result_cells_csv(source)
        self.editor.cells[0].x = 9
        self.editor._mark_initializer_dirty(immediate=True)
        with patch.object(self.editor, "_multi_frame_save_timestamp", return_value="10252026.1701"):
            self.editor.show_save_confirmation()
        return source, self.editor._save_confirmation_dialog

    def test_review_suggestion_and_manual_boundary_keep_all_80_frames(self):
        e = self.editor
        e.volume_source_path = self.root / "pos3"
        e.volume_paths = [self.root / f"SPIMA_t{i:03d}.tif" for i in range(1, 81)]
        source = self.write("annotation.csv", [self.row(i, note=f"keep {i}") for i in range(1, 81)])
        before = source.read_bytes()
        e.load_gallery_result_cells_csv(source)
        e.set_sequence_index(36)
        e.cells[0].x = 10
        e._mark_initializer_dirty(immediate=True)
        e.set_sequence_index(70)
        with patch.object(e, "_multi_frame_save_timestamp", return_value="11282026.0900"):
            e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        self.assertEqual(dialog.filename_edit.text(), "1~37✅38-80⚠️Pos3_11282026.0900.csv")
        dialog.review_end.setValue(0)
        self.assertEqual(dialog.filename_edit.text(), "1-80⚠️Pos3_11282026.0900.csv")
        dialog.review_end.setValue(80)
        self.assertEqual(dialog.filename_edit.text(), "1~80✅Pos3_11282026.0900.csv")
        dialog.review_end.setValue(45)
        target = dialog._target()
        self.assertEqual(target.name, "1~45✅46-80⚠️Pos3_11282026.0900.csv")
        self.assertFalse(target.exists())
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.save_button.click()
        warning.assert_not_called()
        self.assertEqual(source.read_bytes(), before)
        rows = self.read(target)[1]
        self.assertEqual([r["note"] for r in rows], [f"keep {i}" for i in range(1, 81)])
        self.assertEqual(float(rows[36]["x"]), 10)
        e.show_save_confirmation()
        self.assertEqual(e._save_confirmation_dialog.review_end.value(), 45)

    def test_linking_two_frames_does_not_mark_renamed_descendants_reviewed(self):
        e = self.editor
        rows = []
        for frame, node in enumerate(("A", "B", "B", "B"), 1):
            row = self.row(frame, nodeId=node, lineageRoot=node)
            row["name"] = node
            rows.append(row)
        e.load_gallery_result_cells_csv(self.write("tracks.csv", rows))
        e.synced_review_link(0, 0, 1, [0])
        self.assertIn(3, e._modified_gallery_cells_by_index())
        e.show_save_confirmation()
        self.assertEqual(e._save_confirmation_dialog.review_end.value(), 2)

    def test_gaps_and_unloaded_tiff_rows_are_saved_with_custom_name(self):
        e = self.editor
        source = self.write("sparse.csv", [self.row(i) for i in (1, 4, 8)])
        e.load_gallery_result_cells_csv(source)
        e.show_save_confirmation()
        dialog = e._save_confirmation_dialog
        self.assertEqual(dialog.frames, [1, 4, 8])
        self.assertEqual(dialog.review_end.value(), 0)
        dialog.review_end.setValue(4)
        dialog.filename_edit.setText("my reviewed cells.csv")
        dialog.review_end.setValue(1)
        self.assertEqual(dialog.filename_edit.text(), "my reviewed cells.csv")
        dialog.use_suggestion.click()
        self.assertTrue(dialog.filename_edit.text().startswith("1~1✅2-8⚠️"))
        dialog.filename_edit.setText("my reviewed cells.csv")
        target = dialog._target()
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.save_button.click()
        warning.assert_not_called()
        self.assertEqual([row["file"] for row in self.read(target)[1]], ["t001.tif", "t004.tif", "t008.tif"])

    def test_complete_lineage_file_overwrites_and_renames_without_extending_range(self):
        source, dialog = self.lineage_file()
        self.assertFalse(dialog.details[2])
        target = dialog._target(overwrite=True)
        self.assertEqual(target.name, "1~1✅2-3⚠️Pos0_10252026.1701.csv")
        self.assertNotEqual(target, source)
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.overwrite_button.click()
        warning.assert_not_called()
        self.assertFalse(source.exists())
        rows = self.read(target)[1]
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["nodeId"] for r in rows], ["Founder"] * 3)
        self.assertEqual(float(rows[0]["x"]), 9)
        self.assertEqual(self.editor._gallery_result_source, target)
        self.assertFalse(self.editor._manual_cell_edits_pending)

    def test_complete_lineage_file_save_new_keeps_original(self):
        source, dialog = self.lineage_file()
        original = source.read_bytes()
        dialog.folder_edit.setText(str(self.root / "export"))
        target = dialog._target(overwrite=False)
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.save_button.click()
        warning.assert_not_called()
        self.assertEqual(source.read_bytes(), original)
        self.assertTrue(target.exists())

    def test_complete_lineage_failed_rename_rolls_back_and_keeps_draft(self):
        source, dialog = self.lineage_file()
        original = source.read_bytes()
        target = dialog._target(overwrite=True)
        unlink = Path.unlink
        def fail_source(path, *args, **kwargs):
            if path == source:
                raise OSError("source removal failed")
            return unlink(path, *args, **kwargs)
        with patch.object(Path, "unlink", fail_source), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.overwrite_button.click()
        self.assertTrue(warning.called)
        self.assertEqual(source.read_bytes(), original)
        self.assertFalse(target.exists())
        self.assertTrue(self.editor._manual_cell_edits_pending)
        self.assertTrue(self.editor._initializer_recovery_path().exists())

    def test_both_actions_stay_side_by_side_outside_scroll_at_small_sizes(self):
        _source, dialog = self.lineage_file()
        for width in (440, 760):
            dialog.resize(width, 420)
            self.app.processEvents()
            left, right = dialog.save_button, dialog.overwrite_button
            self.assertEqual(left.y(), right.y())
            self.assertLess(left.geometry().right(), right.geometry().left())
            self.assertLessEqual(abs(left.width() - right.width()), 1)
            self.assertFalse(dialog.scroll_area.isAncestorOf(right))
            self.assertLess(right.geometry().bottom(), dialog.height())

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
        row = self.read(target)[1][0]
        self.assertEqual(row["file"], "SPIMA_t003.tif")
        self.assertEqual(row["datasetTiffFolder"], str(e.volume_paths[e.current_volume_index].parent.resolve()))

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
        target = dialog._target(overwrite=True)
        self.assertEqual(dialog.frames, list(range(1, 7)))
        self.assertEqual(target.parent, self.primary.parent)
        with patch.object(e, "_multi_frame_save_timestamp", return_value="later"), patch.object(QtWidgets.QMessageBox, "information"):
            dialog.overwrite_button.click()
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
        self.assertFalse(dialog.overwrite_button.isEnabled())
        self.assertTrue(dialog.save_button.isEnabled())
        self.assertTrue(self.primary.exists())

    def test_save_glass_and_both_buttons_follow_all_themes(self):
        import os
        from celluniverse_napari_app.ui.theme import apply_theme, current_theme
        from celluniverse_napari_app.ui.visual_style import apply_visual_style
        from celluniverse_napari_app.ui.dialog_glass import install_dialog_glass
        self.addCleanup(apply_theme, self.app, self.app.property("cellGenesisTheme") or "dark")
        self.addCleanup(apply_visual_style, self.app, self.app.property("cellGenesisVisualStyle") or "fancy")
        install_dialog_glass(self.app)
        _source, dialog = self.lineage_file()
        for style in ("fancy", "minimal"):
            for theme in ("dark", "light"):
                apply_visual_style(self.app, style)
                apply_theme(self.app, theme)
                self.app.processEvents()
                self.assertEqual(dialog.property("saveGlassEffect"), style == "fancy")
                self.assertFalse(dialog.testAttribute(QtCore.Qt.WA_TranslucentBackground))
                self.assertIn(current_theme().text, dialog.styleSheet())
                image = dialog.grab().toImage()
                self.assertFalse(image.isNull())
                root = os.environ.get("CELL_GENESIS_TEST_ROOT")
                if root:
                    image.save(str(Path(root) / f"save_dialog_{style}_{theme}.png"))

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
