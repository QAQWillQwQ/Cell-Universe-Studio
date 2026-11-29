"""CSV-first workflow through generation and the existing synchronized review."""
import csv
import json
import time
import unittest
from unittest.mock import patch

from PyQt5 import QtTest, QtWidgets

import test_lineage_creator as fixtures


class LineageCreatorWorkflowTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.LineageCreatorTests.setUpClass.__func__)
    setUp = fixtures.LineageCreatorTests.setUp
    tearDown = fixtures.LineageCreatorTests.tearDown
    csv = fixtures.LineageCreatorTests.csv

    def wait_until(self, predicate, description):
        deadline = time.monotonic() + 20
        while not predicate() and time.monotonic() < deadline:
            QtTest.QTest.qWait(20)
        self.assertTrue(predicate(), description)

    def selected_csv(self, name, frames, *, trusted=False):
        target = self.csv(name, frames)
        with target.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = list(reader)
        for row in rows:
            frame = int(row["file"][1:4])
            serial = int(row["nodeId"][-1])
            row["file"] = str(self.files[frame - 1])
            row["manualLineageLinked"] = str(int(trusted))
            if trusted:
                row["name"] = row["nodeId"] = row["lineageRoot"] = f"founder{serial}"
                row["lineageColor"] = "#ff4020" if serial == 0 else "#20b8ff"
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return target

    def select_continuous(self):
        paths = (self.selected_csv("Pos1_trusted.csv", (1, 2), trusted=True),
                 self.selected_csv("Pos1_f3.csv", (3,)))
        self.page.select_files(paths)
        self.wait_until(lambda: self.page.generate_button.isEnabled(), "Continuous CSV selection did not become ready")
        return paths

    def generate_and_wait(self):
        with patch.object(QtWidgets.QMessageBox, "warning") as warning, \
                patch.object(QtWidgets.QMessageBox, "information"):
            self.page.generate_lineage()
            self.assertIsNotNone(self.page._progress_dialog)
            self.assertTrue(self.page._progress_dialog.isVisible())
            self.wait_until(lambda: self.page.editor._synced_review_window is not None
                            and self.page.flow is not None and not self.page.flow.running,
                            "Generation did not open synchronized review")
            review = self.page.editor._synced_review_window
            self.wait_until(lambda: all(pane.centers is not None for pane in review.panes),
                            "Both panes did not receive image and cell layers")
            warning.assert_not_called()
        return review

    def test_csv_selection_then_generate_automatically_opens_adjacent_real_tiff_views(self):
        editor = self.page.editor
        with patch.object(editor, "load_tiff_paths", wraps=editor.load_tiff_paths) as load:
            paths = self.select_continuous()
            load.assert_not_called()
            self.assertFalse(editor.volume_paths)
            self.assertEqual(self.page._selection.anchor_frame, 2)
            self.assertEqual(self.page._selection.frames, (1, 2, 3))
            self.assertEqual(len(self.page._matches), 1)
            self.assertEqual(self.page.file_list.topLevelItemCount(), 2)
        originals = {path: path.read_bytes() for path in paths}
        review = self.generate_and_wait()
        self.assertEqual([pane.frame_index for pane in review.panes], [1, 2])
        self.assertEqual(len(review.panes), 2)
        self.assertTrue(all(pane.image is not None for pane in review.panes))
        self.assertTrue(all(pane.viewer.dims.ndisplay == 3 for pane in review.panes))
        self.assertTrue(review.move_mode.isChecked())
        self.assertTrue(self.page._baseline.is_file())
        self.assertTrue(self.page._manifest.is_file())
        self.assertEqual(editor._output_dataset_short_name(), "Pos1")
        for path, original in originals.items():
            self.assertEqual(path.read_bytes(), original)

    def test_missing_gt_frame_is_reported_without_opening_images_or_enabling_generation(self):
        paths = (self.selected_csv("Pos1_f1.csv", (1,), trusted=True),
                 self.selected_csv("Pos1_f3.csv", (3,)))
        with patch.object(self.page.editor, "load_tiff_paths") as load, \
                patch.object(QtWidgets.QMessageBox, "warning"):
            self.page.select_files(paths)
            self.wait_until(lambda: self.page._selection is not None and self.page.choose_button.isEnabled(),
                            "CSV gap was not inspected")
            self.assertEqual(self.page._selection.gaps, (2,))
            self.assertFalse(self.page.generate_button.isEnabled())
            self.assertIn("Missing GT frames: 2", self.page.ready_hint.text())
            self.page.generate_lineage()
            load.assert_not_called()
        self.assertIsNone(self.page.editor._synced_review_window)

    def test_new_gapped_selection_preserves_previous_candidate_recovery(self):
        self.select_continuous()
        self.generate_and_wait()
        baseline = self.page._baseline
        original = baseline.read_bytes()
        manifest = self.page._manifest.read_bytes()
        paths = (self.selected_csv("replacement_Pos1_f1.csv", (1,), trusted=True),
                 self.selected_csv("replacement_Pos1_f3.csv", (3,)))
        with patch.object(QtWidgets.QMessageBox, "warning"):
            self.page.select_files(paths)
            self.wait_until(lambda: self.page._selection is not None and self.page._selection.gaps == (2,)
                            and self.page.choose_button.isEnabled(),
                            "New CSV selection was not checked")
        self.assertEqual(self.page._baseline, baseline)
        self.assertEqual(self.page.editor._gallery_result_source, baseline)
        self.assertEqual(baseline.read_bytes(), original)
        self.assertEqual(self.page._manifest.read_bytes(), manifest)

    def test_cancel_rejects_candidate_callback_queued_after_worker_has_finished(self):
        self.select_continuous()
        self.generate_and_wait()
        self.wait_until(lambda: not self.page._building, "Previous generation did not finish")
        baseline = self.page._baseline
        original = baseline.read_bytes()
        manifest = self.page._manifest.read_bytes()
        proposal = self.page.flow.proposal
        # Reproduce the event-loop ordering where computation has ended, but
        # its queued result slot has not run when the user presses Cancel.
        self.page._building = True
        self.page._cancelled = False
        self.page.cancel_generation()
        self.page.flow._candidate_ready(proposal)
        self.assertEqual(self.page._baseline, baseline)
        self.assertEqual(self.page.editor._gallery_result_source, baseline)
        self.assertEqual(baseline.read_bytes(), original)
        self.assertEqual(self.page._manifest.read_bytes(), manifest)

    def test_changed_csv_after_selection_stops_before_tiff_read(self):
        paths = self.select_continuous()
        source = paths[0]
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
        rows[0]["x"] = str(float(rows[0]["x"]) + 1)
        with source.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with patch("celluniverse_napari_app.editor.initial_state_tool.read_volume") as read, \
                patch.object(QtWidgets.QMessageBox, "warning"):
            self.page.generate_lineage()
            self.wait_until(lambda: not self.page._building and not self.page.flow.running
                            and self.page.choose_button.isEnabled(), "Changed CSV was not rejected")
            read.assert_not_called()
        self.assertIn("changed", self.page.selection_summary.text().casefold())
        self.assertFalse(self.page.editor.volume_paths)
        self.assertIsNone(self.page._baseline)
        self.assertFalse(self.page._manifest.exists())

    def test_trusted_only_selection_does_not_start_a_meaningless_generation(self):
        source = self.selected_csv("Pos1_complete.csv", (1, 2, 3), trusted=True)
        self.page.select_files([source])
        self.wait_until(lambda: self.page._selection is not None and self.page.choose_button.isEnabled(),
                        "Trusted CSV selection was not checked")
        self.assertEqual(self.page._selection.anchor_frame, 3)
        self.assertFalse(self.page.generate_button.isEnabled())
        self.assertIn("already covers every selected frame", self.page.ready_hint.text())
        with patch.object(self.page.editor, "load_tiff_paths") as load:
            self.page.generate_lineage()
            load.assert_not_called()
        self.assertIsNone(self.page._baseline)

    def test_setup_tab_can_show_and_close_without_creating_the_hidden_workspace(self):
        self.page.show()
        self.page.prepare_native_glass_before_show()
        self.page.synchronize_native_glass_after_show()
        self.page._schedule_display_refresh()
        self.app.processEvents()
        self.assertTrue(self.page.prepare_for_application_close())
        self.page.close_editor()
        self.assertIsNone(self.page._editor)
        self.assertIsNone(self.page._flow)

    def test_expanded_settings_show_the_actual_image_and_object_label_controls(self):
        self.page.resize(1100, 850)
        self.page.show()
        self.page.advanced_button.setChecked(True)
        self.app.processEvents()
        self.assertTrue(self.page._parameters.isVisibleTo(self.page))
        self.assertTrue(self.page.flow.use_images.isVisibleTo(self.page))
        self.assertTrue(self.page.flow.follow_abnormal_objects.isVisibleTo(self.page))
        self.page.advanced_button.setChecked(False)
        self.assertFalse(self.page._parameters.isVisibleTo(self.page))

    def test_conflicting_frame_sources_do_not_silently_choose_a_version(self):
        source = self.selected_csv("Pos1_trusted.csv", (1, 2), trusted=True)
        other = self.selected_csv("Pos1_second_version_f2.csv", (2,))
        with patch.object(QtWidgets.QMessageBox, "warning"):
            self.page.select_files([source, other])
            self.wait_until(lambda: self.page.choose_button.isEnabled() and not self.page.flow.running,
                            "Overlapping CSV versions were not rejected")
        self.assertIsNone(self.page._selection)
        self.assertFalse(self.page.generate_button.isEnabled())
        self.assertIn("Overlapping CSV versions for frame(s) 2", self.page.selection_summary.text())
        self.assertFalse(self.page.editor.volume_paths)

    def test_stale_review_flags_require_the_user_to_confirm_the_prefix(self):
        source = self.selected_csv("Pos1_checked_lineage.csv", (1, 2), trusted=True)
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
        fields.append("autoLineageReviewStatus")
        for row in rows:
            row["autoLineageReviewStatus"] = "not_reviewed"
        with source.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        later = self.selected_csv("Pos1_f3.csv", (3,))
        self.page.select_files([source, later])
        self.wait_until(lambda: self.page._selection is not None and self.page.choose_button.isEnabled(),
                        "Conflicting review markers were not inspected")
        self.assertEqual(self.page._selection.anchor_frame, 2)
        self.assertFalse(self.page.generate_button.isEnabled())
        self.assertFalse(self.page.confirm_prefix.isHidden())
        with patch.object(self.page.editor, "load_tiff_paths") as load:
            self.page.generate_lineage()
            load.assert_not_called()
        self.page.confirm_prefix.setChecked(True)
        self.assertTrue(self.page.generate_button.isEnabled())
        self.assertTrue(self.page._selection.trusted_prefix_confirmed)
        self.page.confirm_prefix.setChecked(False)
        self.assertFalse(self.page.generate_button.isEnabled())

    def test_return_to_sync_review_preserves_the_users_frame_pair(self):
        fixtures.LineageCreatorTests.generate(self)
        review = self.page.editor._synced_review_window
        review.show_range(1)
        self.assertEqual(review.timeline.value(), 1)
        self.page.show_mode(0)
        self.page.show_mode(1)
        self.page.open_pair_review()
        self.assertEqual(review.timeline.value(), 1)
        self.page.show_pair((1, 2))
        self.assertEqual(review.timeline.value(), 0)

    def test_new_engine_review_recovers_without_reinterpreting_legacy_parameters(self):
        self.select_continuous()
        self.generate_and_wait()
        self.wait_until(lambda: not self.page._building, "Generation did not finish")
        report = json.loads(self.page._report.read_text())
        self.assertEqual(report["summary"]["algorithm_id"], "fixed_geometry_main_v1")
        target_cells = self.page.editor._sequence_editable_cells_by_index[2]
        self.assertTrue(target_cells)
        self.assertTrue(all(not cell.manual_lineage_linked for cell in target_cells))
        self.assertTrue(all(cell.lineage_color_rgb is not None for cell in target_cells))
        self.assertTrue(all(cell.lineage_color_mode == "family" for cell in target_cells))
        with self.page._baseline.open(newline="", encoding="utf-8-sig") as handle:
            target_rows = [row for row in csv.DictReader(handle) if "t003" in row["file"]]
        self.assertTrue(target_rows)
        self.assertTrue(all(row["autoLineageReviewStatus"] == "not_reviewed" for row in target_rows))
        self.assertTrue(all(row["manualLineageLinked"] == "0" for row in target_rows))
        before = self.page._baseline.read_bytes()
        self.page.flow.follow_abnormal_objects.setChecked(False)
        self.page._checkpoint()
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.page.restore_session()
            warning.assert_not_called()
        from celluniverse_napari_app.tracking.fixed_geometry_lineage import FixedLineageOptions
        self.assertIsInstance(self.page.flow.proposal.options, FixedLineageOptions)
        self.assertEqual(self.page._baseline.read_bytes(), before)
        self.assertTrue(self.page.flow.prepared_for_review_only)
        self.assertFalse(self.page.flow.generate_button.isEnabled())
        self.assertFalse(self.page.flow.follow_abnormal_objects.isChecked())
        self.assertTrue(all(not cell.manual_lineage_linked
                            for cell in self.page.editor._sequence_editable_cells_by_index[2]))

    def test_seeded_object_label_is_visible_recoverable_and_saves_without_changing_gt(self):
        source = self.selected_csv("Pos1_checked_lineage.csv", (1, 2), trusted=True)
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields, original_rows = reader.fieldnames, list(reader)
        fields.append("cellLabels")
        for row in original_rows:
            row["cellLabels"] = json.dumps(["Abnormal Spheroid"] if "t001" in row["file"]
                                           and row["nodeId"] == "founder0" else [])
        with source.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(original_rows)
        later = self.selected_csv("Pos1_f3.csv", (3,))
        originals = {path: path.read_bytes() for path in (source, later)}
        self.page.select_files([source, later])
        self.wait_until(lambda: self.page.generate_button.isEnabled(), "Marked source was not ready")
        review = self.generate_and_wait()
        self.wait_until(lambda: not self.page._building, "Generation did not finish")
        editor = self.page.editor
        for frame in range(3):
            self.assertIn("Abnormal Spheroid", editor._sequence_editable_cells_by_index[frame][0].cell_labels)
        for pane in review.panes:
            layer = pane.viewer.layers["Abnormal spheroid markers"]
            self.assertTrue(layer.visible)
            self.assertEqual(list(layer.text.values), ["?"])
        with self.page._baseline.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        # Earlier rows gain only the suggested label. Their existing lineage
        # and the exact imported geometry strings remain unchanged.
        for before, after in zip(original_rows, rows[:len(original_rows)]):
            self.assertTrue(all(after[key] == value for key, value in before.items() if key != "cellLabels"))
        editor.label_review_objects([(2, 0)], "Abnormal Spheroid", remove=True)
        payload = editor._initializer_recovery_payload()
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            editor._restore_initializer_recovery(payload)
            warning.assert_not_called()
        self.assertNotIn("Abnormal Spheroid", editor._sequence_editable_cells_by_index[2][0].cell_labels)
        from celluniverse_napari_app.annotations.csv_save_confirmation import CsvSaveConfirmation
        sheet = CsvSaveConfirmation(editor)
        sheet.folder_edit.setText(str(self.root))
        sheet.filename_edit.setText("reviewed objects.csv")
        try:
            with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
                sheet.save_button.click()
                warning.assert_not_called()
        finally:
            sheet.deleteLater()
        with (self.root / "reviewed objects.csv").open(newline="", encoding="utf-8-sig") as handle:
            saved = list(csv.DictReader(handle))
        marked = [row for row in saved if row["nodeId"] == "founder0"]
        self.assertEqual(len(marked), 3)
        self.assertEqual([json.loads(row["cellLabels"]) for row in marked],
                         [["Abnormal Spheroid"], ["Abnormal Spheroid"], []])
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
